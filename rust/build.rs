use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=OMOPSIM_CORE_VOCAB_DIR");

    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );

    let vocab_dir = if let Ok(explicit) = env::var("OMOPSIM_CORE_VOCAB_DIR") {
        PathBuf::from(explicit)
    } else {
        let staged = manifest_dir.join("vocab_core");
        if staged.join("concept.parquet").is_file() {
            staged
        } else {
            manifest_dir.join("../src/omopsim/vocab/_core")
        }
    };

    if !vocab_dir.join("concept.parquet").is_file() {
        panic!(
            "Could not locate bundled Tier-0 OMOP vocabulary directory (checked {}). \
             Set OMOPSIM_CORE_VOCAB_DIR or stage vocab_core/ inside the crate.",
            vocab_dir.display()
        );
    }

    let canonical = vocab_dir.canonicalize().unwrap_or(vocab_dir);
    // Normalize backslashes on Windows so `concat!(env!(...), "/file.parquet")` works everywhere
    let normalized = canonical.to_string_lossy().replace('\\', "/");
    println!("cargo:rustc-env=OMOPSIM_CORE_VOCAB_DIR={normalized}");
    println!("cargo:rerun-if-changed={normalized}");
}
