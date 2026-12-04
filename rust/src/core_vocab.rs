//! Embedded Tier-0 clean-room OMOP vocabulary Parquets (~75 KB total) for zero-dependency
//! standalone CLI generation and content-digest provenance.

use std::fs;
use std::path::Path;

use crate::sha256::Sha256;

macro_rules! include_core_vocab {
    ($file:literal) => {
        include_bytes!(concat!(env!("OMOPSIM_CORE_VOCAB_DIR"), "/", $file))
    };
}

/// All 9 OMOP CDM v5.4 vocabulary Parquet files embedded directly in the native engine.
pub const V54_CORE_VOCAB_FILES: &[(&str, &[u8])] = &[
    ("concept.parquet", include_core_vocab!("concept.parquet")),
    ("vocabulary.parquet", include_core_vocab!("vocabulary.parquet")),
    ("domain.parquet", include_core_vocab!("domain.parquet")),
    (
        "concept_class.parquet",
        include_core_vocab!("concept_class.parquet"),
    ),
    (
        "concept_relationship.parquet",
        include_core_vocab!("concept_relationship.parquet"),
    ),
    (
        "relationship.parquet",
        include_core_vocab!("relationship.parquet"),
    ),
    (
        "concept_synonym.parquet",
        include_core_vocab!("concept_synonym.parquet"),
    ),
    (
        "concept_ancestor.parquet",
        include_core_vocab!("concept_ancestor.parquet"),
    ),
    (
        "drug_strength.parquet",
        include_core_vocab!("drug_strength.parquet"),
    ),
];

/// Additional 3 OMOP CDM v5.5 vocabulary Parquet files.
pub const V55_EXTRA_CORE_VOCAB_FILES: &[(&str, &[u8])] = &[
    (
        "pack_content.parquet",
        include_core_vocab!("pack_content.parquet"),
    ),
    (
        "concept_metadata.parquet",
        include_core_vocab!("concept_metadata.parquet"),
    ),
    (
        "concept_relationship_metadata.parquet",
        include_core_vocab!("concept_relationship_metadata.parquet"),
    ),
];

/// Previously shipped Tier-0 core vocabulary SHA-256 digests accepted when loading legacy configs.
pub const LEGACY_CORE_VOCAB_SHA256S: &[&str] = &[
    "5c730930c584c55bbabc1b6e27e8df60734fe346e1c91544e6aad029fb9cbc94",
];

/// Return `true` when `digest` matches a previously shipped Tier-0 core vocabulary digest.
pub fn is_legacy_core_vocab_sha256(digest: &str) -> bool {
    LEGACY_CORE_VOCAB_SHA256S.contains(&digest)
}

/// Compute deterministic SHA-256 content digest across all 12 bundled Tier-0 Parquet files.
pub fn core_vocab_content_sha256() -> String {
    let mut all: Vec<(&str, &[u8])> = V54_CORE_VOCAB_FILES
        .iter()
        .chain(V55_EXTRA_CORE_VOCAB_FILES.iter())
        .copied()
        .collect();
    all.sort_unstable_by_key(|(name, _)| *name);
    let mut h = Sha256::new();
    for (name, bytes) in all {
        h.update(name.as_bytes());
        h.update(&[0u8]);
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }
    h.finalize_hex()
}

/// Write embedded Tier-0 vocabulary Parquet tables into `cdm_dir` for CDM v5.4 or v5.5.
pub fn write_embedded_core_vocab(cdm_dir: &Path, is_v55: bool) -> Result<(), String> {
    fs::create_dir_all(cdm_dir)
        .map_err(|e| format!("failed to create {}: {e}", cdm_dir.display()))?;
    for (name, bytes) in V54_CORE_VOCAB_FILES {
        let dst = cdm_dir.join(name);
        if dst.symlink_metadata().is_ok() {
            fs::remove_file(&dst)
                .map_err(|e| format!("failed to replace {name}: {e}"))?;
        }
        fs::write(&dst, bytes)
            .map_err(|e| format!("failed to write embedded {name}: {e}"))?;
    }
    if is_v55 {
        for (name, bytes) in V55_EXTRA_CORE_VOCAB_FILES {
            let dst = cdm_dir.join(name);
            if dst.symlink_metadata().is_ok() {
                fs::remove_file(&dst)
                    .map_err(|e| format!("failed to replace {name}: {e}"))?;
            }
            fs::write(&dst, bytes)
                .map_err(|e| format!("failed to write embedded {name}: {e}"))?;
        }
    } else {
        // Remove any stale v5.5-only vocab files when overwriting an output dir with v5.4
        for (name, _) in V55_EXTRA_CORE_VOCAB_FILES {
            let p = cdm_dir.join(name);
            if p.symlink_metadata().is_ok() {
                fs::remove_file(&p)
                    .map_err(|e| format!("failed to remove stale v5.5 vocab {name}: {e}"))?;
            }
        }
    }
    Ok(())
}

/// Hard-link (falling back to copy) compiled Tier-1 Athena vocabulary Parquets into `cdm_dir`.
pub fn copy_or_link_athena_vocab(
    vocab_dir: &Path,
    cdm_dir: &Path,
    is_v55: bool,
) -> Result<(), String> {
    fs::create_dir_all(cdm_dir)
        .map_err(|e| format!("failed to create {}: {e}", cdm_dir.display()))?;
    let mut names: Vec<&str> = V54_CORE_VOCAB_FILES.iter().map(|(n, _)| *n).collect();
    if is_v55 {
        names.extend(V55_EXTRA_CORE_VOCAB_FILES.iter().map(|(n, _)| *n));
    }
    for name in names {
        let src = vocab_dir.join(name);
        if !src.is_file() {
            if is_v55 && V55_EXTRA_CORE_VOCAB_FILES.iter().any(|(n, _)| *n == name) {
                if let Some((_, bytes)) =
                    V55_EXTRA_CORE_VOCAB_FILES.iter().find(|(n, _)| *n == name)
                {
                    let dst = cdm_dir.join(name);
                    if dst.symlink_metadata().is_ok() {
                        fs::remove_file(&dst)
                            .map_err(|e| format!("failed to replace fallback {name}: {e}"))?;
                    }
                    fs::write(&dst, bytes)
                        .map_err(|e| format!("failed to write fallback {name}: {e}"))?;
                    continue;
                }
            }
            return Err(format!("missing Athena vocabulary file: {}", src.display()));
        }
        let dst = cdm_dir.join(name);
        if dst.symlink_metadata().is_ok() {
            fs::remove_file(&dst)
                .map_err(|e| format!("failed to replace {}: {e}", dst.display()))?;
        }
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst)
                .map_err(|e| format!("failed to copy {} -> {}: {e}", src.display(), dst.display()))?;
        }
    }
    if !is_v55 {
        for (name, _) in V55_EXTRA_CORE_VOCAB_FILES {
            let stale = cdm_dir.join(name);
            if stale.symlink_metadata().is_ok() {
                fs::remove_file(&stale)
                    .map_err(|e| format!("failed to remove stale v5.5 vocab {name}: {e}"))?;
            }
        }
    }
    Ok(())
}

/// Compute content digest for a compiled Tier-1 Athena Parquet directory.
///
/// Hashes the Rust scattering indices plus vocabulary metadata so moving the cache directory
/// preserves the digest while modifying index contents changes it.
pub fn athena_dir_content_sha256(vocab_dir: &Path) -> Result<String, String> {
    let required_files = [
        "_omopsim_background_cloud.parquet",
        "_omopsim_leaf_index.parquet",
        "vocabulary.parquet",
    ];
    let optional_files = [
        "_omopsim_drug_leaf_index.parquet",
        "_omopsim_nc_index.parquet",
    ];
    let mut h = Sha256::new();
    for name in required_files {
        let path = vocab_dir.join(name);
        let bytes = fs::read(&path)
            .map_err(|e| format!("failed to read Athena vocab file {}: {e}", path.display()))?;
        h.update(name.as_bytes());
        h.update(&[0u8]);
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    for name in optional_files {
        let path = vocab_dir.join(name);
        if path.is_file() {
            let bytes = fs::read(&path)
                .map_err(|e| format!("failed to read Athena vocab file {}: {e}", path.display()))?;
            h.update(name.as_bytes());
            h.update(&[0u8]);
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(&bytes);
        }
    }
    Ok(h.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_core_vocab_is_nonempty_and_stable() {
        let d1 = core_vocab_content_sha256();
        let d2 = core_vocab_content_sha256();
        assert_eq!(d1.len(), 64);
        assert_eq!(d1, d2);
        for (name, bytes) in V54_CORE_VOCAB_FILES {
            assert!(bytes.len() > 100, "embedded {name} looks empty");
        }
    }
}
