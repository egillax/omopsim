//! Standalone, Python-free native CLI binary (`omopsim-cli`) built directly on `omopsim-native`.
//!
//! Shares the exact same presets, canonical JSON/SHA-256 fingerprinting, embedded Tier-0
//! vocabulary Parquets, and chunk-parallel Rust engine as the Python bindings.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use _native::biology::BG_COND_MAX_COUNT;
use _native::core_vocab::{
    athena_dir_content_sha256, core_vocab_content_sha256, write_embedded_core_vocab,
    V54_CORE_VOCAB_FILES, V55_EXTRA_CORE_VOCAB_FILES,
};
use _native::presets::{
    bio_spec_sha256, default_simulation_spec, spec_canonical_json_and_sha256,
};
use _native::spec::{SimulationSpec, DEFAULT_DGP_VERSION};
use _native::vocab_index::VocabIndex;
use _native::writer::generate_to_parquet;

fn print_usage() {
    eprintln!(
        "omopsim-cli {} (standalone native OMOP CDM v5.4/v5.5 generator)\n\
         \n\
         USAGE:\n\
           omopsim-cli info\n\
           omopsim-cli generate --out <DIR> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --config <PATH>            Load a SimulationSpec JSON config file\n\
           --n <INT>                  Number of patients (default: 10000)\n\
           --site <PRESET>            Site preset: gp | claims | ehr | linked (default: gp)\n\
           --cdm-version <VER>        OMOP CDM version: 5.4 | 5.5 (default: 5.4)\n\
           --dgp-version <INT>        DGP version: 1 | 2 (default: {})\n\
           --seed <INT>               Deterministic master seed (default: 42)\n\
           --calendar-start <DATE>    ISO YYYY-MM-DD (default: 2016-01-01)\n\
           --calendar-end <DATE>      ISO YYYY-MM-DD (default: 2024-12-31)\n\
           --age-dist <NAME>          Age pyramid preset (default: general_adult)\n\
           --person-id-offset <INT>   Additive writer-only person_id offset (default: 0)\n\
           --background-cloud <INT>   Zipf background cloud size (default: 1500)\n\
           --athena-dir <DIR>         Use compiled Tier-1 Athena Parquet directory\n\
           --threads <INT>            Rayon worker threads (default: auto)\n\
           --no-oracle                Skip oracle/ sidecar generation\n\
           --out <DIR>                Output root directory (creates cdm/ and oracle/)",
        env!("CARGO_PKG_VERSION"),
        DEFAULT_DGP_VERSION,
    );
}

fn copy_or_link_athena_vocab(vocab_dir: &Path, cdm_dir: &Path, is_v55: bool) -> Result<(), String> {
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
                // Fall back to embedded empty v5.5 extra vocab stub if absent in an older Athena cache
                if let Some((_, bytes)) =
                    V55_EXTRA_CORE_VOCAB_FILES.iter().find(|(n, _)| *n == name)
                {
                    fs::write(cdm_dir.join(name), bytes)
                        .map_err(|e| format!("failed to write fallback {name}: {e}"))?;
                    continue;
                }
            }
            return Err(format!("missing Athena vocabulary file: {}", src.display()));
        }
        let dst = cdm_dir.join(name);
        if dst.exists() {
            fs::remove_file(&dst)
                .map_err(|e| format!("failed to replace {}: {e}", dst.display()))?;
        }
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst)
                .map_err(|e| format!("failed to copy {} -> {}: {e}", src.display(), dst.display()))?;
        }
    }
    Ok(())
}

fn run_generate(args: &[String]) -> Result<(), String> {
    let mut config_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut n: usize = 10_000;
    let mut site = "gp".to_string();
    let mut cdm_version = "5.4".to_string();
    let mut dgp_version = DEFAULT_DGP_VERSION;
    let mut seed: u64 = 42;
    let mut cal_start = "2016-01-01".to_string();
    let mut cal_end = "2024-12-31".to_string();
    let mut age_dist = "general_adult".to_string();
    let mut person_id_offset: i64 = 0;
    let mut bg_cloud: usize = 1_500;
    let mut athena_dir: Option<PathBuf> = None;
    let mut num_threads: Option<usize> = None;
    let mut write_oracle = true;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize, name: &str| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--config" => config_path = Some(PathBuf::from(next(&mut i, "--config")?)),
            "--out" | "-o" => out_dir = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--n" => {
                n = next(&mut i, "--n")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --n: {e}"))?;
            }
            "--site" => site = next(&mut i, "--site")?.to_string(),
            "--cdm-version" => cdm_version = next(&mut i, "--cdm-version")?.to_string(),
            "--dgp-version" => {
                dgp_version = next(&mut i, "--dgp-version")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --dgp-version: {e}"))?;
            }
            "--seed" => {
                seed = next(&mut i, "--seed")?
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--calendar-start" => cal_start = next(&mut i, "--calendar-start")?.to_string(),
            "--calendar-end" => cal_end = next(&mut i, "--calendar-end")?.to_string(),
            "--age-dist" => age_dist = next(&mut i, "--age-dist")?.to_string(),
            "--person-id-offset" => {
                person_id_offset = next(&mut i, "--person-id-offset")?
                    .parse::<i64>()
                    .map_err(|e| format!("invalid --person-id-offset: {e}"))?;
            }
            "--background-cloud" => {
                bg_cloud = next(&mut i, "--background-cloud")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --background-cloud: {e}"))?;
            }
            "--athena-dir" => athena_dir = Some(PathBuf::from(next(&mut i, "--athena-dir")?)),
            "--threads" => {
                num_threads = Some(
                    next(&mut i, "--threads")?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --threads: {e}"))?,
                );
            }
            "--oracle" => write_oracle = true,
            "--no-oracle" => write_oracle = false,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    let out = out_dir.ok_or_else(|| "required argument --out <DIR> was not provided".to_string())?;
    let mut spec = if let Some(cfg) = config_path {
        let raw = fs::read_to_string(&cfg)
            .map_err(|e| format!("failed to read config {}: {e}", cfg.display()))?;
        SimulationSpec::parse_and_validate(&raw)?
    } else {
        default_simulation_spec(
            n,
            &site,
            &cdm_version,
            dgp_version,
            seed,
            &cal_start,
            &cal_end,
            &age_dist,
            person_id_offset,
            bg_cloud,
        )?
    };

    if let Some(ref adir) = athena_dir {
        spec.vocab.tier = "athena".to_string();
        spec.vocab.path = Some(adir.to_string_lossy().into_owned());
        spec.vocab.content_sha256 = Some(athena_dir_content_sha256(adir)?);
    } else if spec.vocab.tier == "athena" {
        let adir = PathBuf::from(
            spec.vocab
                .path
                .as_deref()
                .ok_or_else(|| "vocab.tier='athena' requires vocab.path".to_string())?,
        );
        if spec.vocab.content_sha256.is_none() {
            spec.vocab.content_sha256 = Some(athena_dir_content_sha256(&adir)?);
        }
        athena_dir = Some(adir);
    } else if spec.vocab.content_sha256.is_none() {
        spec.vocab.content_sha256 = Some(core_vocab_content_sha256());
    }
    spec.validate()?;

    let (spec_json, digest) = spec_canonical_json_and_sha256(&spec)?;
    let vocab_ref = athena_dir.as_deref();
    let v_idx = VocabIndex::load_optional(vocab_ref)?;
    let eff_bg = v_idx.effective_cloud_size(spec.clinical.background_cloud_size, BG_COND_MAX_COUNT);
    let bio_digest = bio_spec_sha256(&spec, eff_bg)?;

    let stats = generate_to_parquet(
        &spec,
        &spec_json,
        &digest,
        &out,
        vocab_ref,
        write_oracle,
        num_threads,
    )?;

    let cdm_dir = out.join("cdm");
    if let Some(vdir) = vocab_ref {
        copy_or_link_athena_vocab(vdir, &cdm_dir, spec.is_cdm_v55())?;
    } else {
        write_embedded_core_vocab(&cdm_dir, spec.is_cdm_v55())?;
    }

    let total_rows = stats.persons
        + stats.observation_periods
        + stats.visits
        + stats.visit_details
        + stats.conditions
        + stats.condition_eras
        + stats.drugs
        + stats.drug_eras
        + stats.measurements
        + stats.observations
        + stats.procedures
        + stats.deaths
        + stats.payer_plan_periods;

    println!(
        "{}",
        serde_json::json!({
            "out_dir": out.to_string_lossy(),
            "cdm_version": spec.cdm_version,
            "dgp_version": spec.dgp_version,
            "spec_sha256": digest,
            "bio_spec_sha256": bio_digest,
            "persons": stats.persons,
            "total_clinical_rows": total_rows,
            "oracle": write_oracle,
        })
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::from(2);
    };

    let res = match cmd {
        "info" => {
            println!(
                "{}",
                serde_json::json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "default_dgp_version": DEFAULT_DGP_VERSION,
                    "core_vocab_sha256": core_vocab_content_sha256(),
                    "presets": ["gp", "claims", "ehr", "linked"],
                    "cdm_versions": ["5.4", "5.5"],
                })
            );
            Ok(())
        }
        "generate" => run_generate(&args[1..]),
        "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'; expected 'generate' or 'info'")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
