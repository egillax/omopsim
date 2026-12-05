//! Optional compiled Athena vocabulary scattering index loaded directly from Parquet.
//!
//! When running under Tier-0 (`Vocab.core()`), `VocabIndex::empty()` incurs zero overhead.
//! When running under Tier-1 (`Vocab.athena(cache_dir)`), loads `_omopsim_leaf_index.parquet`
//! and `_omopsim_background_cloud.parquet` so clinical pathway anchors scatter into granular
//! real Athena SNOMED leaf descendants and the Zipf cloud draws real Athena conditions.

use std::fs::File;
use std::path::Path;

use arrow_array::{Array, Float64Array, Int32Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::biology::{
    EventSeverity, BG_COND_BASE_ID, COND_AFIB, COND_AMI, COND_ANXIETY, COND_ASTHMA, COND_CAD,
    COND_CHF, COND_CKD, COND_COPD, COND_COVID19, COND_DEMENTIA, COND_DEPRESSION, COND_DIAB_NEPHRO,
    COND_DIAB_NEURO, COND_DIAB_RETINO, COND_GIBLEED, COND_HTN, COND_HYPERLIPID, COND_INFLUENZA,
    COND_INSOMNIA, COND_LIVER, COND_MALIGNANCY, COND_NAUSEA, COND_OA, COND_PEPTIC_ULCER,
    COND_PNEUMONIA, COND_PVD, COND_RA, COND_SEPSIS, COND_STROKE, COND_T2DM,
    NEGATIVE_CONTROL_CONDITIONS,
};
use crate::rng::Pcg64;
use crate::spec::SimulationSpec;

const LEAF_INDEX_FILE: &str = "_omopsim_leaf_index.parquet";
const BG_CLOUD_FILE: &str = "_omopsim_background_cloud.parquet";
const DRUG_LEAF_INDEX_FILE: &str = "_omopsim_drug_leaf_index.parquet";
const NC_INDEX_FILE: &str = "_omopsim_nc_index.parquet";
const VOCABULARY_FILE: &str = "vocabulary.parquet";

#[derive(Clone, Debug)]
pub struct LeafTarget {
    pub concept_id: i32,
    pub sep: i32,
    pub icd10_id: i32,
    pub icd10_code: String,
    pub icd9_id: i32,
    pub icd9_code: String,
    pub raw_weight: f64,
    pub cum_weight: f64,
}

/// Classify default clinical care setting from a standard ICD-10-CM diagnosis block.
///
/// Uses vocabulary-version-independent ICD-10-CM acute-care categories so acute
/// inpatient/emergency conditions in a compiled Athena background cloud route to
/// authentic hospital or emergency encounters in Layer 2 instead of routine outpatient visits.
pub fn icd10_clinical_severity(icd10_code: &str) -> EventSeverity {
    let code = icd10_code.trim();
    if code.len() < 3 {
        return EventSeverity::AcuteOutpatient;
    }
    let p3 = &code[..3];
    if matches!(
        p3,
        "I26" // Pulmonary embolism
            | "I60" // Nontraumatic subarachnoid hemorrhage
            | "I61" // Nontraumatic intracerebral hemorrhage
            | "I62" // Other nontraumatic intracranial hemorrhage
            | "J93" // Pneumothorax
            | "K35" // Acute appendicitis
            | "K56" // Paralytic ileus and intestinal obstruction
            | "K85" // Acute pancreatitis
            | "N10" // Acute pyelonephritis
            | "N17" // Acute kidney failure (AKI)
            | "G45" // Transient cerebral ischemic attack (TIA)
    ) || code.starts_with("I20.0") // Unstable angina / preinfarction syndrome
        || code.starts_with("I44.2") // Complete atrioventricular block
        || code.starts_with("J96.0") // Acute respiratory failure
        || code.starts_with("J96.2") // Acute and chronic respiratory failure
        || code.starts_with("J96.9") // Respiratory failure, unspecified
        || code == "J96"
        || code.starts_with("K81.0") // Acute cholecystitis
        || code == "K81"
        || code.starts_with("L51.1") // Stevens-Johnson syndrome
        || code.starts_with("L51.2") // Toxic epidermal necrolysis
        || code.starts_with("M62.82") // Rhabdomyolysis
    {
        return EventSeverity::Inpatient;
    }
    if matches!(p3, "J90" | "J91") // Pleural effusion
        || code.starts_with("I82.4") // Acute deep vein thrombosis of lower extremity
        || code.starts_with("I82.5") // Chronic/other deep vein thrombosis of lower extremity
        || code.starts_with("I44.1") // Second-degree atrioventricular block
        || code.starts_with("E87.5") // Hyperkalemia
        || code.starts_with("E87.2") // Acidosis
    {
        return EventSeverity::Emergency;
    }
    EventSeverity::AcuteOutpatient
}

#[derive(Clone, Debug)]
pub struct BgTarget {
    pub concept_id: i32,
    pub icd10_id: i32,
    pub icd10_code: String,
    pub icd9_id: i32,
    pub icd9_code: String,
    pub severity: EventSeverity,
}

#[derive(Clone, Debug)]
pub struct DrugLeafTarget {
    pub drug_concept_id: i32,
    pub cum_weight: f64,
}

/// In-memory scattering index shared read-only across all Rayon worker threads.
#[derive(Clone, Debug, Default)]
pub struct VocabIndex {
    is_external_vocab: bool,
    vocabulary_version: Option<String>,
    leaves_by_anchor: FxHashMap<i32, Vec<LeafTarget>>,
    drug_leaves_by_ingredient: FxHashMap<i32, Vec<DrugLeafTarget>>,
    background_cloud: Vec<BgTarget>,
    bg_by_concept: FxHashMap<i32, usize>,
    nc_sources: FxHashMap<i32, BgTarget>,
    pathway_excluded: FxHashSet<i32>,
    bg_clusters: Vec<Vec<usize>>,
}

impl VocabIndex {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Load Tier-1 Athena scattering indices when `vocab_dir` is provided.
    ///
    /// Fails explicitly if an external vocabulary directory is missing the required
    /// compiled index files rather than silently falling back to Tier-0 custom IDs.
    pub fn load_optional(vocab_dir: Option<&Path>) -> Result<Self, String> {
        let Some(dir) = vocab_dir else {
            return Ok(Self::empty());
        };
        let mut idx = Self {
            is_external_vocab: true,
            ..Self::empty()
        };

        let leaf_path = dir.join(LEAF_INDEX_FILE);
        if !leaf_path.is_file() {
            return Err(format!(
                "Missing compiled Athena leaf index {}; run `omopsim vocab compile` first.",
                leaf_path.display()
            ));
        }
        idx.load_leaves(&leaf_path)?;

        let bg_path = dir.join(BG_CLOUD_FILE);
        if !bg_path.is_file() {
            return Err(format!(
                "Missing compiled Athena background cloud {}; run `omopsim vocab compile` first.",
                bg_path.display()
            ));
        }
        idx.load_background(&bg_path)?;

        let drug_path = dir.join(DRUG_LEAF_INDEX_FILE);
        if drug_path.is_file() {
            idx.load_drug_leaves(&drug_path)?;
        }

        let nc_path = dir.join(NC_INDEX_FILE);
        if nc_path.is_file() {
            idx.load_nc_sources(&nc_path)?;
        }

        let vocab_path = dir.join(VOCABULARY_FILE);
        if vocab_path.is_file() {
            idx.vocabulary_version = Self::read_vocab_version(&vocab_path).ok().flatten();
        }
        idx.build_bg_clusters();
        Ok(idx)
    }

    fn build_bg_clusters(&mut self) {
        let usable = if self.background_cloud.len() > 4 {
            self.background_cloud.len() - 4
        } else {
            self.background_cloud.len()
        };
        let mut clusters: Vec<Vec<usize>> = vec![Vec::new(); 32];
        let mut eligible: Vec<usize> = Vec::with_capacity(usable);
        let mut grp_counts = [0usize; 9];
        for (slot, bg) in self.background_cloud.iter().take(usable).enumerate() {
            if self.pathway_excluded.contains(&bg.concept_id)
                || self.nc_sources.contains_key(&bg.concept_id)
            {
                continue;
            }
            eligible.push(slot);
            let ch = bg
                .icd10_code
                .as_bytes()
                .first()
                .copied()
                .map(|b| b.to_ascii_uppercase())
                .unwrap_or(b'R');
            let (grp, base, width) = match ch {
                b'L' => (0, 0, 4),             // 0..4: Dermatology
                b'M' | b'S' | b'T' => (1, 4, 4), // 4..8: Ortho/MSK
                b'J' => (2, 8, 3),             // 8..11: ENT / Upper Resp
                b'H' => (3, 11, 3),            // 11..14: Ophth / Ear
                b'K' => (4, 14, 3),            // 14..17: Benign GI
                b'N' => (5, 17, 3),            // 17..20: Urology / GU
                b'D' | b'E' => (6, 20, 2),     // 20..22: Endocrine / Anemia
                b'G' | b'F' => (7, 22, 2),     // 22..24: Benign Neuro / Sleep
                _ => (8, 24, 8),               // 24..32: Symptoms / Vascular / Minor Inf
            };
            // Deterministic round-robin per chapter preserves priority ordering from
            // `_omopsim_background_cloud.parquet` so every cluster's core slots (0..3)
            // receive an even share of common outpatient conditions.
            let k = base + (grp_counts[grp] % width);
            grp_counts[grp] += 1;
            clusters[k].push(slot);
        }
        // Guarantee no cluster is starved on tiny custom Athena subsets
        if !eligible.is_empty() {
            for (k, cl) in clusters.iter_mut().enumerate() {
                if cl.is_empty() {
                    for (pos, &slot) in eligible.iter().enumerate() {
                        if pos % 32 == k {
                            cl.push(slot);
                        }
                    }
                    if cl.is_empty() {
                        cl.push(eligible[k % eligible.len()]);
                    }
                }
            }
        }
        self.bg_clusters = clusters;
    }

    fn read_vocab_version(path: &Path) -> Result<Option<String>, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| e.to_string())?
            .build()
            .map_err(|e| e.to_string())?;
        for batch_res in reader {
            let batch = batch_res.map_err(|e| e.to_string())?;
            let vids = batch
                .column_by_name("vocabulary_id")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>());
            let vvers = batch
                .column_by_name("vocabulary_version")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>());
            if let (Some(vids), Some(vvers)) = (vids, vvers) {
                for i in 0..batch.num_rows() {
                    if !vids.is_null(i)
                        && vids.value(i) == "None"
                        && !vvers.is_null(i)
                        && !vvers.value(i).trim().is_empty()
                    {
                        let trimmed: String = vvers.value(i).trim().chars().take(20).collect();
                        return Ok(Some(trimmed));
                    }
                }
            }
        }
        Ok(None)
    }

    fn load_leaves(&mut self, path: &Path) -> Result<(), String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("parquet batch error: {e}"))?;
            let anchors = batch
                .column_by_name("anchor_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column anchor_concept_id in leaf index")?;
            let leaves = batch
                .column_by_name("leaf_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column leaf_concept_id in leaf index")?;
            let icd10_ids = batch
                .column_by_name("icd10_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column icd10_concept_id in leaf index")?;
            let icd10_codes = batch
                .column_by_name("icd10_code")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing Utf8 column icd10_code in leaf index")?;
            let icd9_ids = batch
                .column_by_name("icd9_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column icd9_concept_id in leaf index")?;
            let icd9_codes = batch
                .column_by_name("icd9_code")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing Utf8 column icd9_code in leaf index")?;
            let weights = batch
                .column_by_name("weight")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing Float64 column weight in leaf index")?;
            let seps = batch
                .column_by_name("sep")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>());

            for i in 0..batch.num_rows() {
                if anchors.is_null(i) || leaves.is_null(i) {
                    continue;
                }
                let raw_w = if weights.is_null(i) { 1.0 } else { weights.value(i) };
                if !raw_w.is_finite() || raw_w <= 0.0 {
                    return Err(format!(
                        "invalid non-finite/non-positive weight {raw_w} in {}",
                        path.display()
                    ));
                }
                let w = raw_w.max(1e-6);
                let sep_val = match seps {
                    Some(col) if !col.is_null(i) => col.value(i),
                    _ => if leaves.value(i) == anchors.value(i) { 0 } else { 1 },
                };
                self.pathway_excluded.insert(anchors.value(i));
                self.pathway_excluded.insert(leaves.value(i));
                self.leaves_by_anchor
                    .entry(anchors.value(i))
                    .or_default()
                    .push(LeafTarget {
                        concept_id: leaves.value(i),
                        sep: sep_val,
                        icd10_id: if icd10_ids.is_null(i) { 0 } else { icd10_ids.value(i) },
                        icd10_code: if icd10_codes.is_null(i) {
                            String::new()
                        } else {
                            icd10_codes.value(i).to_string()
                        },
                        icd9_id: if icd9_ids.is_null(i) { 0 } else { icd9_ids.value(i) },
                        icd9_code: if icd9_codes.is_null(i) {
                            String::new()
                        } else {
                            icd9_codes.value(i).to_string()
                        },
                        raw_weight: w,
                        cum_weight: w,
                    });
            }
        }

        // Normalize weights into cumulative probabilities [0, 1] per anchor
        for list in self.leaves_by_anchor.values_mut() {
            let total: f64 = list.iter().map(|t| t.cum_weight).sum();
            let mut acc = 0.0;
            for t in list.iter_mut() {
                acc += t.cum_weight / total;
                t.cum_weight = acc;
            }
            if let Some(last) = list.last_mut() {
                last.cum_weight = 1.0;
            }
        }
        Ok(())
    }

    fn read_bg_targets(path: &Path) -> Result<Vec<BgTarget>, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

        let mut targets = Vec::new();
        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("parquet batch error: {e}"))?;
            let cids = batch
                .column_by_name("concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or_else(|| format!("missing Int32 column concept_id in {}", path.display()))?;
            let icd10_ids = batch
                .column_by_name("icd10_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or_else(|| {
                    format!("missing Int32 column icd10_concept_id in {}", path.display())
                })?;
            let icd10_codes = batch
                .column_by_name("icd10_code")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or_else(|| format!("missing Utf8 column icd10_code in {}", path.display()))?;
            let icd9_ids = batch
                .column_by_name("icd9_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>());
            let icd9_codes = batch
                .column_by_name("icd9_code")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>());

            for i in 0..batch.num_rows() {
                if cids.is_null(i) {
                    continue;
                }
                let icd10_code = if icd10_codes.is_null(i) {
                    String::new()
                } else {
                    icd10_codes.value(i).to_string()
                };
                let severity = icd10_clinical_severity(&icd10_code);
                targets.push(BgTarget {
                    concept_id: cids.value(i),
                    icd10_id: if icd10_ids.is_null(i) { 0 } else { icd10_ids.value(i) },
                    icd10_code,
                    icd9_id: match icd9_ids {
                        Some(col) if !col.is_null(i) => col.value(i),
                        _ => 0,
                    },
                    icd9_code: match icd9_codes {
                        Some(col) if !col.is_null(i) => col.value(i).to_string(),
                        _ => String::new(),
                    },
                    severity,
                });
            }
        }
        Ok(targets)
    }

    fn load_background(&mut self, path: &Path) -> Result<(), String> {
        for target in Self::read_bg_targets(path)? {
            let slot = self.background_cloud.len();
            self.bg_by_concept.entry(target.concept_id).or_insert(slot);
            self.background_cloud.push(target);
        }
        Ok(())
    }

    fn load_nc_sources(&mut self, path: &Path) -> Result<(), String> {
        for target in Self::read_bg_targets(path)? {
            self.nc_sources.insert(target.concept_id, target);
        }
        Ok(())
    }

    fn load_drug_leaves(&mut self, path: &Path) -> Result<(), String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("parquet batch error: {e}"))?;
            let ings = batch
                .column_by_name("ingredient_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column ingredient_concept_id in drug leaf index")?;
            let drugs = batch
                .column_by_name("drug_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column drug_concept_id in drug leaf index")?;
            let weights = batch
                .column_by_name("weight")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing Float64 column weight in drug leaf index")?;

            for i in 0..batch.num_rows() {
                if ings.is_null(i) || drugs.is_null(i) {
                    continue;
                }
                let raw_w = if weights.is_null(i) { 1.0 } else { weights.value(i) };
                if !raw_w.is_finite() || raw_w <= 0.0 {
                    return Err(format!(
                        "invalid non-finite/non-positive weight {raw_w} in {}",
                        path.display()
                    ));
                }
                self.drug_leaves_by_ingredient
                    .entry(ings.value(i))
                    .or_default()
                    .push(DrugLeafTarget {
                        drug_concept_id: drugs.value(i),
                        cum_weight: raw_w.max(1e-6),
                    });
            }
        }

        for list in self.drug_leaves_by_ingredient.values_mut() {
            let total: f64 = list.iter().map(|t| t.cum_weight).sum();
            let mut acc = 0.0;
            for t in list.iter_mut() {
                acc += t.cum_weight / total;
                t.cum_weight = acc;
            }
            if let Some(last) = list.last_mut() {
                last.cum_weight = 1.0;
            }
        }
        Ok(())
    }

    /// Whether an external Tier-1 vocabulary was loaded (disables Tier-0 custom fallback IDs).
    #[inline]
    pub fn is_external(&self) -> bool {
        self.is_external_vocab
    }

    /// Optional vocabulary version extracted from `vocabulary.parquet` (`<= 20` chars).
    #[inline]
    pub fn vocabulary_version(&self) -> Option<&str> {
        self.vocabulary_version.as_deref()
    }

    /// Number of real Athena background concepts available (0 in Tier-0 core).
    #[inline]
    pub fn background_len(&self) -> usize {
        self.background_cloud.len()
    }

    /// Standard concept ID stored at `background_cloud[slot]` (for Tier-1 collision filtering).
    #[inline]
    pub fn background_concept_id(&self, slot: usize) -> Option<i32> {
        self.background_cloud.get(slot).map(|t| t.concept_id)
    }

    /// Clinical care setting inferred from the ICD-10-CM category of `background_cloud[slot]`.
    #[inline]
    pub fn background_severity(&self, slot: usize) -> EventSeverity {
        self.background_cloud
            .get(slot)
            .map_or(EventSeverity::AcuteOutpatient, |t| t.severity)
    }

    /// Clinical care setting inferred for any SNOMED condition present in the background or NC index,
    /// with explicit fallback for acute/emergency safety endpoints outside the background cloud.
    #[inline]
    pub fn severity_for_concept(&self, concept_id: i32) -> EventSeverity {
        self.bg_by_concept
            .get(&concept_id)
            .and_then(|&slot| self.background_cloud.get(slot))
            .or_else(|| self.nc_sources.get(&concept_id))
            .map_or_else(
                || match concept_id {
                    432_791 => EventSeverity::Emergency,  // Angioedema
                    197_320 => EventSeverity::Inpatient,  // Acute kidney injury
                    _ => EventSeverity::AcuteOutpatient,
                },
                |t| t.severity,
            )
    }

    /// Return `true` when `cid` is a Layer-1 pathway anchor condition or any of its loaded Athena
    /// descendants (enforces `(Pathway + Descendants) ∩ (BG/Clusters) = ∅`).
    #[inline]
    pub fn is_pathway_or_descendant(&self, cid: i32) -> bool {
        if self.pathway_excluded.contains(&cid) {
            return true;
        }
        matches!(
            cid,
            COND_HTN
                | COND_T2DM
                | COND_DIAB_NEPHRO
                | COND_DIAB_RETINO
                | COND_DIAB_NEURO
                | COND_HYPERLIPID
                | COND_CKD
                | COND_CAD
                | COND_AMI
                | COND_CHF
                | COND_PVD
                | COND_AFIB
                | COND_STROKE
                | COND_OA
                | COND_PEPTIC_ULCER
                | COND_GIBLEED
                | COND_DEPRESSION
                | COND_ANXIETY
                | COND_INSOMNIA
                | COND_NAUSEA
                | COND_COPD
                | COND_ASTHMA
                | COND_INFLUENZA
                | COND_COVID19
                | COND_PNEUMONIA
                | COND_SEPSIS
                | COND_DEMENTIA
                | COND_MALIGNANCY
                | COND_LIVER
                | COND_RA
                | 4_245_975
                | 374_022
        )
    }

    /// Return the pre-partitioned Tier-1 background slots belonging to domain cluster `k in 0..32`.
    #[inline]
    pub fn cluster_slots(&self, k: usize) -> &[usize] {
        self.bg_clusters.get(k).map_or(&[], Vec::as_slice)
    }

    /// Resolve a benign acute ER chief-complaint condition from the head of Tier-1 symptom clusters
    /// (`bg_clusters[24..32]`), strictly excluding any active declarative safety effect or NC concept.
    pub fn resolve_er_chief_complaint(
        &self,
        spec: &SimulationSpec,
        seed_idx: usize,
        day: i32,
        icd_switch_day: i32,
    ) -> Option<(i32, i32, &str)> {
        if !self.is_external_vocab || self.background_cloud.is_empty() {
            return None;
        }
        // Keep strictly in the head of `background_cloud` (away from tail NC slots `len - 76..`)
        let head_limit = self.background_cloud.len().saturating_sub(80);
        for attempt in 0..16_usize {
            let k = 24 + ((seed_idx + attempt) % 8);
            let slots = self.cluster_slots(k);
            if slots.is_empty() {
                continue;
            }
            let pos = ((seed_idx / 8) + (attempt / 8)) % slots.len().min(3);
            let slot = slots[pos];
            if head_limit > 0 && slot >= head_limit {
                continue;
            }
            if let Some(target) = self.background_cloud.get(slot) {
                if target.severity == EventSeverity::Inpatient {
                    continue;
                }
            }
            let Some((cid, src_id, src_code)) = self.resolve_background_at(slot, day, icd_switch_day)
            else {
                continue;
            };
            if spec
                .clinical
                .effects
                .iter()
                .any(|e| e.outcome_concept_id == cid)
            {
                continue;
            }
            if let Some(ref custom_ncs) = spec.clinical.negative_control_concepts {
                if custom_ncs.contains(&cid) {
                    continue;
                }
            }
            return Some((cid, src_id, src_code));
        }
        None
    }

    /// Effective Zipf cloud support size for the active vocabulary.
    ///
    /// Under Tier-1 Athena with > 4 background concepts, reserves the trailing 4 slots strictly
    /// for reverse-miscoding mimics so background Zipf draws never collide with mimic codes.
    #[inline]
    pub fn effective_cloud_size(&self, requested: usize, core_max: usize) -> usize {
        if self.is_external_vocab {
            let usable = if self.background_cloud.len() > 4 {
                self.background_cloud.len() - 4
            } else {
                self.background_cloud.len()
            };
            requested.min(usable)
        } else {
            requested.min(core_max)
        }
    }

    /// Resolve the data-driven Negative Control concept catalogue (up to 60 concepts).
    ///
    /// - If `spec.clinical.negative_control_concepts` is explicitly provided, uses those IDs.
    /// - Otherwise starts with the 25 canonical `NEGATIVE_CONTROL_CONDITIONS` (preserving 100%
    ///   v0.1/M0-M3 backwards compatibility) and fills `25..n` deterministically from real
    ///   Athena non-mimic background concepts (Tier-1) or dedicated Tier-0 `omopsim_bg` slots
    ///   `BG_COND_BASE_ID + 1100..1135` (strictly disjoint from mimic slots `1190..1193`).
    pub fn resolve_negative_control_pool(&self, spec: &SimulationSpec) -> Vec<i32> {
        if let Some(ref custom) = spec.clinical.negative_control_concepts {
            return custom.clone();
        }
        let target_n = spec.clinical.negative_control_count;
        if target_n == 0 {
            return Vec::new();
        }
        let mut pool = Vec::with_capacity(target_n);
        for &cid in NEGATIVE_CONTROL_CONDITIONS.iter().take(target_n) {
            pool.push(cid);
        }
        if pool.len() < target_n {
            if self.is_external_vocab {
                let usable_len = self.background_cloud.len().saturating_sub(16);
                for bg in self.background_cloud[..usable_len].iter().rev() {
                    if pool.len() >= target_n {
                        break;
                    }
                    if !pool.contains(&bg.concept_id) && !self.is_pathway_or_descendant(bg.concept_id)
                    {
                        pool.push(bg.concept_id);
                    }
                }
            } else {
                let mut offset = 0_i32;
                while pool.len() < target_n && offset < 60 {
                    let cid = BG_COND_BASE_ID + 1100 + offset;
                    offset += 1;
                    if !pool.contains(&cid) {
                        pool.push(cid);
                    }
                }
            }
        }
        pool
    }

    /// Resolve a strictly era-gated ICD-9/ICD-10 source mapping for a Tier-1 negative control.
    ///
    /// Checks `_omopsim_nc_index.parquet` (core 25 NCs) first, then `_omopsim_background_cloud`
    /// (extended Tier-1 NCs > 25). Never leaks ICD-10 pre-transition or ICD-9 post-transition.
    #[inline]
    pub fn resolve_nc_source(&self, concept_id: i32, day: i32, icd_switch_day: i32) -> Option<(i32, &str)> {
        if !self.is_external_vocab {
            return None;
        }
        let target = self.nc_sources.get(&concept_id).or_else(|| {
            self.bg_by_concept
                .get(&concept_id)
                .and_then(|&slot| self.background_cloud.get(slot))
        })?;
        if day < icd_switch_day {
            if target.icd9_id != 0 && !target.icd9_code.is_empty() {
                return Some((target.icd9_id, target.icd9_code.as_str()));
            }
            return Some((0, "UNMAPPED"));
        }
        if target.icd10_id != 0 && !target.icd10_code.is_empty() {
            return Some((target.icd10_id, target.icd10_code.as_str()));
        }
        Some((0, "UNMAPPED"))
    }

    /// Resolve a Zipf background slot into a real Athena SNOMED concept + strictly era-gated ICD.
    #[inline]
    pub fn resolve_background_at(&self, slot: usize, day: i32, icd_switch_day: i32) -> Option<(i32, i32, &str)> {
        let target = self.background_cloud.get(slot)?;
        if day < icd_switch_day {
            if target.icd9_id != 0 && !target.icd9_code.is_empty() {
                return Some((target.concept_id, target.icd9_id, target.icd9_code.as_str()));
            }
            return Some((target.concept_id, 0, "UNMAPPED"));
        }
        if target.icd10_id != 0 && !target.icd10_code.is_empty() {
            return Some((target.concept_id, target.icd10_id, target.icd10_code.as_str()));
        }
        Some((target.concept_id, 0, "UNMAPPED"))
    }

    /// Scatter a clinical RxNorm ingredient into a single-ingredient Athena Clinical Drug.
    #[inline]
    pub fn scatter_drug(&self, ingredient_id: i32, rng: &mut Pcg64) -> Option<i32> {
        let list = self.drug_leaves_by_ingredient.get(&ingredient_id)?;
        if list.is_empty() {
            return None;
        }
        let u = rng.next_uniform_open01();
        let chosen = list.iter().find(|t| u <= t.cum_weight).unwrap_or(&list[list.len() - 1]);
        Some(chosen.drug_concept_id)
    }

    /// Resolve strictly era-gated source ICD mapping for a specific leaf concept at `day`.
    #[inline]
    pub fn resolve_leaf_source(
        &self,
        anchor_id: i32,
        leaf_cid: i32,
        day: i32,
        icd_switch_day: i32,
    ) -> Option<(i32, &str)> {
        let list = self.leaves_by_anchor.get(&anchor_id)?;
        let chosen = list.iter().find(|t| t.concept_id == leaf_cid)?;
        if day < icd_switch_day {
            if chosen.icd9_id != 0 && !chosen.icd9_code.is_empty() {
                Some((chosen.icd9_id, chosen.icd9_code.as_str()))
            } else {
                Some((0, ""))
            }
        } else if chosen.icd10_id != 0 && !chosen.icd10_code.is_empty() {
            Some((chosen.icd10_id, chosen.icd10_code.as_str()))
        } else {
            Some((0, ""))
        }
    }

    /// Scatter a pathway anchor condition into a weighted Athena leaf descendant,
    /// modulating depth weights via `coding_granularity` (`1.0` = default weights,
    /// `< 1.0` = coarser anchor-weighted, `> 1.0` = deeper granular leaves) and selecting
    /// ICD-9-CM vs ICD-10-CM strictly against `icd_switch_day`.
    #[inline]
    pub fn scatter_anchor<'a>(
        &'a self,
        anchor_id: i32,
        day: i32,
        icd_switch_day: i32,
        coding_granularity: f64,
        rng: &mut Pcg64,
    ) -> Option<(i32, i32, &'a str)> {
        let list = self.leaves_by_anchor.get(&anchor_id)?;
        if list.is_empty() {
            return None;
        }
        let u = rng.next_uniform_open01();
        let chosen = if (coding_granularity - 1.0).abs() < 1e-12 {
            list.iter()
                .find(|t| u <= t.cum_weight)
                .unwrap_or(&list[list.len() - 1])
        } else {
            let eff_w = |t: &LeafTarget| -> f64 {
                if t.sep <= 0 {
                    t.raw_weight
                } else {
                    t.raw_weight * coding_granularity.powi(t.sep)
                }
            };
            let total: f64 = list.iter().map(eff_w).sum();
            if total <= 0.0 || !total.is_finite() {
                &list[0]
            } else {
                let target = u * total;
                let mut acc = 0.0;
                let mut picked = &list[list.len() - 1];
                for t in list {
                    acc += eff_w(t);
                    if target <= acc {
                        picked = t;
                        break;
                    }
                }
                picked
            }
        };
        if day < icd_switch_day {
            if chosen.icd9_id != 0 && !chosen.icd9_code.is_empty() {
                Some((chosen.concept_id, chosen.icd9_id, chosen.icd9_code.as_str()))
            } else {
                Some((chosen.concept_id, 0, ""))
            }
        } else if chosen.icd10_id != 0 && !chosen.icd10_code.is_empty() {
            Some((chosen.concept_id, chosen.icd10_id, chosen.icd10_code.as_str()))
        } else {
            Some((chosen.concept_id, 0, ""))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icd10_clinical_severity_routes_acute_inpatient_emergency_and_outpatient() {
        for code in [
            "K35.8", "K85.9", "I26", "I61.9", "I62", "I60.9", "N17.9", "J96.00", "G45.9",
            "I20.0", "K81.0", "J93.9", "K56.6", "I44.2", "L51.2", "M62.82",
        ] {
            assert_eq!(
                icd10_clinical_severity(code),
                EventSeverity::Inpatient,
                "expected Inpatient for {code}"
            );
        }
        for code in ["I82.409", "I82.50", "J90", "J91", "I44.1", "E87.5", "E87.20"] {
            assert_eq!(
                icd10_clinical_severity(code),
                EventSeverity::Emergency,
                "expected Emergency for {code}"
            );
        }
        for code in ["", "R05", "K29.70", "K81.1", "J96.10", "M54.2", "H25.9", "L40.9"] {
            assert_eq!(
                icd10_clinical_severity(code),
                EventSeverity::AcuteOutpatient,
                "expected AcuteOutpatient for {code}"
            );
        }
    }
}
