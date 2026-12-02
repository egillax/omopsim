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
use rustc_hash::FxHashMap;

use crate::calendar::ymd_to_days;
use crate::rng::Pcg64;

const LEAF_INDEX_FILE: &str = "_omopsim_leaf_index.parquet";
const BG_CLOUD_FILE: &str = "_omopsim_background_cloud.parquet";

#[derive(Clone, Debug)]
pub struct LeafTarget {
    pub concept_id: i32,
    pub icd10_id: i32,
    pub icd10_code: String,
    pub icd9_id: i32,
    pub icd9_code: String,
    pub cum_weight: f64,
}

#[derive(Clone, Debug)]
pub struct BgTarget {
    pub concept_id: i32,
    pub icd10_id: i32,
    pub icd10_code: String,
}

/// In-memory scattering index shared read-only across all Rayon worker threads.
#[derive(Clone, Debug, Default)]
pub struct VocabIndex {
    leaves_by_anchor: FxHashMap<i32, Vec<LeafTarget>>,
    background_cloud: Vec<BgTarget>,
}

impl VocabIndex {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Load Tier-1 Athena scattering indices if present in `vocab_dir`.
    pub fn load_optional(vocab_dir: Option<&Path>) -> Result<Self, String> {
        let Some(dir) = vocab_dir else {
            return Ok(Self::empty());
        };
        let mut idx = Self::empty();

        let leaf_path = dir.join(LEAF_INDEX_FILE);
        if leaf_path.is_file() {
            idx.load_leaves(&leaf_path)?;
        }
        let bg_path = dir.join(BG_CLOUD_FILE);
        if bg_path.is_file() {
            idx.load_background(&bg_path)?;
        }
        Ok(idx)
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

            for i in 0..batch.num_rows() {
                let w = weights.value(i).max(1e-6);
                self.leaves_by_anchor
                    .entry(anchors.value(i))
                    .or_default()
                    .push(LeafTarget {
                        concept_id: leaves.value(i),
                        icd10_id: icd10_ids.value(i),
                        icd10_code: if icd10_codes.is_null(i) {
                            String::new()
                        } else {
                            icd10_codes.value(i).to_string()
                        },
                        icd9_id: icd9_ids.value(i),
                        icd9_code: if icd9_codes.is_null(i) {
                            String::new()
                        } else {
                            icd9_codes.value(i).to_string()
                        },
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

    fn load_background(&mut self, path: &Path) -> Result<(), String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("parquet batch error: {e}"))?;
            let cids = batch
                .column_by_name("concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column concept_id in background cloud")?;
            let icd10_ids = batch
                .column_by_name("icd10_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing Int32 column icd10_concept_id in background cloud")?;
            let icd10_codes = batch
                .column_by_name("icd10_code")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing Utf8 column icd10_code in background cloud")?;

            for i in 0..batch.num_rows() {
                self.background_cloud.push(BgTarget {
                    concept_id: cids.value(i),
                    icd10_id: icd10_ids.value(i),
                    icd10_code: if icd10_codes.is_null(i) {
                        String::new()
                    } else {
                        icd10_codes.value(i).to_string()
                    },
                });
            }
        }
        Ok(())
    }

    /// Number of real Athena background concepts available (0 in Tier-0 core).
    #[inline]
    pub fn background_len(&self) -> usize {
        self.background_cloud.len()
    }

    /// Resolve a Zipf background slot into a real Athena SNOMED concept + ICD-10-CM mapping.
    #[inline]
    pub fn resolve_background(&self, slot: usize) -> Option<(i32, i32, &str)> {
        if self.background_cloud.is_empty() {
            return None;
        }
        let target = &self.background_cloud[slot % self.background_cloud.len()];
        let code = if target.icd10_code.is_empty() {
            "ATHENA_BG"
        } else {
            target.icd10_code.as_str()
        };
        Some((target.concept_id, target.icd10_id, code))
    }

    /// Scatter a pathway anchor condition into a weighted Athena leaf descendant.
    #[inline]
    pub fn scatter_anchor<'a>(
        &'a self,
        anchor_id: i32,
        day: i32,
        rng: &mut Pcg64,
    ) -> Option<(i32, i32, &'a str)> {
        let list = self.leaves_by_anchor.get(&anchor_id)?;
        if list.is_empty() {
            return None;
        }
        let u = rng.next_uniform_open01();
        let chosen = list
            .iter()
            .find(|t| u <= t.cum_weight)
            .unwrap_or(&list[list.len() - 1]);
        let use_icd9 = day < ymd_to_days(2015, 10, 1);
        if use_icd9 && chosen.icd9_id != 0 {
            Some((chosen.concept_id, chosen.icd9_id, chosen.icd9_code.as_str()))
        } else if chosen.icd10_id != 0 {
            Some((chosen.concept_id, chosen.icd10_id, chosen.icd10_code.as_str()))
        } else if chosen.icd9_id != 0 {
            Some((chosen.concept_id, chosen.icd9_id, chosen.icd9_code.as_str()))
        } else {
            Some((chosen.concept_id, 0, ""))
        }
    }
}
