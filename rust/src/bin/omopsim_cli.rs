//! Standalone, Python-free native CLI binary (`omopsim-cli`) built directly on `omopsim-native`.
//!
//! Shares the exact same presets, canonical JSON/SHA-256 fingerprinting, embedded Tier-0
//! vocabulary Parquets, and chunk-parallel Rust engine as the Python bindings.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use _native::calendar::{days_to_ymd, parse_iso_date};
use _native::oracle::{evaluate_risk_batch, OracleRiskResult};
use _native::oracle_prep::prepare_oracle_cohort_from_parquet;
use _native::pipeline::{engine_info_json, finalize_and_generate, load_spec_from_config_file};
use _native::presets::default_simulation_spec;
use _native::spec::DEFAULT_DGP_VERSION;
use _native::writer::writer_props;
use arrow_array::{
    Array, ArrayRef, Date32Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;

fn print_usage() {
    eprintln!(
        "omopsim-cli {} (standalone native OMOP CDM v5.4/v5.5 generator)\n\
         \n\
         USAGE:\n\
           omopsim-cli info\n\
           omopsim-cli generate --out <DIR> [OPTIONS]\n\
           omopsim-cli oracle --oracle-dir <DIR> --cohort <CSV|PARQUET> --outcome <STR> [OPTIONS]\n\
         \n\
         GENERATE OPTIONS:\n\
           --config <PATH>            Load a SimulationSpec JSON config file\n\
           --n <INT>                  Number of patients (default: 10000)\n\
           --site <PRESET>            Site preset: gp | claims | ehr | linked (default: gp)\n\
           --cdm-version <VER>        OMOP CDM version: 5.4 | 5.5 (default: 5.4)\n\
           --dgp-version <INT>        DGP version: 1 | 2 | 3 (default: {})\n\
           --seed <INT>               Deterministic master seed (default: 42)\n\
           --calendar-start <DATE>    ISO YYYY-MM-DD (default: 2016-01-01)\n\
           --calendar-end <DATE>      ISO YYYY-MM-DD (default: 2024-12-31)\n\
           --age-dist <NAME>          Age pyramid preset (default: general_adult)\n\
           --person-id-offset <INT>   Additive writer-only person_id offset (default: 0)\n\
           --allow-int64-keys         Opt into 64-bit primary keys and person_id > 2^31-1\n\
           --background-cloud <INT>   Zipf background cloud size (default: 1500)\n\
           --athena-dir <DIR>         Use compiled Tier-1 Athena Parquet directory\n\
           --threads <INT>            Rayon worker threads (default: auto)\n\
           --no-oracle                Skip oracle/ sidecar generation\n\
           --out <DIR>                Output root directory (creates cdm/ and oracle/)\n\
         \n\
         ORACLE OPTIONS:\n\
           --oracle-dir <DIR>         Path to oracle/ directory (or dataset root containing oracle/)\n\
           --cohort <CSV|PARQUET>     Cohort table with person_id/subject_id and cohort_start_date/index_date\n\
           --outcome <STR>            Target outcome (gi_bleed, stroke, ami, death, negative_control:k, custom_tco:name)\n\
           --horizon <DAYS>           Forward risk horizon in days (default: 365)\n\
           --intervention <STR>       Counterfactual intervention or 'observed' (default: observed)\n\
           --peer-intervention <STR>  Optional peer intervention to disambiguate 'none'\n\
           --out <CSV|PARQUET>        Output file path (defaults to CSV on stdout)",
        env!("CARGO_PKG_VERSION"),
        DEFAULT_DGP_VERSION,
    );
}

fn write_oracle_csv<W: Write>(
    w: &mut W,
    pids: &[i64],
    idxs: &[i32],
    res: &OracleRiskResult,
) -> Result<(), String> {
    writeln!(
        w,
        "person_id,cohort_start_date,true_risk,true_risk_se,true_survival,true_competing_death_risk,true_annual_hazard"
    )
    .map_err(|e| format!("write error: {e}"))?;
    for k in 0..pids.len() {
        writeln!(
            w,
            "{},{},{:.17},{:.17},{:.17},{:.17},{:.17}",
            pids[k],
            fmt_iso_day(idxs[k]),
            res.true_risk[k],
            res.true_risk_se[k],
            res.true_survival[k],
            res.true_competing_death_risk[k],
            res.true_annual_hazard[k],
        )
        .map_err(|e| format!("write error: {e}"))?;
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
    let mut allow_int64_keys = false;
    let mut bg_cloud: usize = 1_500;
    let mut athena_dir: Option<PathBuf> = None;
    let mut num_threads: Option<usize> = None;
    let mut write_oracle = true;
    let mut spec_flags_passed: Vec<&str> = Vec::new();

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
                spec_flags_passed.push("--n");
                n = next(&mut i, "--n")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --n: {e}"))?;
            }
            "--site" => {
                spec_flags_passed.push("--site");
                site = next(&mut i, "--site")?.to_string();
            }
            "--cdm-version" => {
                spec_flags_passed.push("--cdm-version");
                cdm_version = next(&mut i, "--cdm-version")?.to_string();
            }
            "--dgp-version" => {
                spec_flags_passed.push("--dgp-version");
                dgp_version = next(&mut i, "--dgp-version")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --dgp-version: {e}"))?;
            }
            "--seed" => {
                spec_flags_passed.push("--seed");
                seed = next(&mut i, "--seed")?
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--calendar-start" => {
                spec_flags_passed.push("--calendar-start");
                cal_start = next(&mut i, "--calendar-start")?.to_string();
            }
            "--calendar-end" => {
                spec_flags_passed.push("--calendar-end");
                cal_end = next(&mut i, "--calendar-end")?.to_string();
            }
            "--age-dist" => {
                spec_flags_passed.push("--age-dist");
                age_dist = next(&mut i, "--age-dist")?.to_string();
            }
            "--person-id-offset" => {
                spec_flags_passed.push("--person-id-offset");
                person_id_offset = next(&mut i, "--person-id-offset")?
                    .parse::<i64>()
                    .map_err(|e| format!("invalid --person-id-offset: {e}"))?;
            }
            "--allow-int64-keys" => {
                spec_flags_passed.push("--allow-int64-keys");
                allow_int64_keys = true;
            }
            "--background-cloud" => {
                spec_flags_passed.push("--background-cloud");
                bg_cloud = next(&mut i, "--background-cloud")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --background-cloud: {e}"))?;
            }
            "--athena-dir" => {
                spec_flags_passed.push("--athena-dir");
                athena_dir = Some(PathBuf::from(next(&mut i, "--athena-dir")?));
            }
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
    let spec = if let Some(cfg) = config_path {
        if !spec_flags_passed.is_empty() {
            return Err(format!(
                "cannot combine --config with spec override flag(s): {}",
                spec_flags_passed.join(", ")
            ));
        }
        load_spec_from_config_file(&cfg)?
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
            allow_int64_keys,
        )?
    };

    let summary = finalize_and_generate(
        spec,
        &out,
        athena_dir,
        write_oracle,
        allow_int64_keys,
        num_threads,
    )?;
    let json = serde_json::to_string(&summary)
        .map_err(|e| format!("failed to serialize summary JSON: {e}"))?;
    println!("{json}");
    Ok(())
}

/// Parse a single RFC-4180 CSV line supporting quoted fields with embedded commas and `""` escapes.
fn parse_csv_row(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    let mut field_started = false;
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == ',' {
            fields.push(cur);
            cur = String::new();
            field_started = false;
        } else if ch == '"' && !field_started {
            in_quotes = true;
            field_started = true;
        } else if ch.is_whitespace() && !field_started {
            // Skip leading unquoted whitespace before a quoted or bare field
            continue;
        } else {
            cur.push(ch);
            field_started = true;
        }
    }
    if in_quotes {
        return Err("unterminated quoted CSV field".to_string());
    }
    fields.push(cur);
    Ok(fields)
}

fn find_col_ci<'a>(batch: &'a RecordBatch, candidates: &[&str]) -> Option<&'a ArrayRef> {
    let schema = batch.schema();
    for (idx, field) in schema.fields().iter().enumerate() {
        let name = field.name();
        if candidates.iter().any(|c| name.eq_ignore_ascii_case(c)) {
            return Some(batch.column(idx));
        }
    }
    None
}

fn read_cohort_file(path: &Path) -> Result<(Vec<i64>, Vec<i32>), String> {
    let is_parquet = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("parquet"));
    if is_parquet {
        let file = File::open(path)
            .map_err(|e| format!("failed to open cohort parquet {}: {e}", path.display()))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read cohort parquet {}: {e}", path.display()))?;
        let schema = builder.schema().clone();
        let has_pid = schema
            .fields()
            .iter()
            .any(|f| {
                let n = f.name().to_ascii_lowercase();
                n == "person_id" || n == "subject_id"
            });
        if !has_pid {
            return Err("cohort parquet requires 'person_id' or 'subject_id' column".to_string());
        }
        let has_date = schema
            .fields()
            .iter()
            .any(|f| {
                let n = f.name().to_ascii_lowercase();
                n == "cohort_start_date" || n == "index_date"
            });
        if !has_date {
            return Err(
                "cohort parquet requires 'cohort_start_date' or 'index_date' column".to_string(),
            );
        }
        let reader = builder
            .build()
            .map_err(|e| format!("failed to build parquet reader: {e}"))?;
        let mut pids = Vec::new();
        let mut idxs = Vec::new();
        let mut global_row: usize = 0;
        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("cohort parquet read error: {e}"))?;
            let pid_col = find_col_ci(&batch, &["person_id", "subject_id"])
                .ok_or("cohort parquet requires 'person_id' or 'subject_id' column")?;
            let date_col = find_col_ci(&batch, &["cohort_start_date", "index_date"])
                .ok_or("cohort parquet requires 'cohort_start_date' or 'index_date' column")?;
            for r in 0..batch.num_rows() {
                global_row += 1;
                if pid_col.is_null(r) {
                    return Err(format!(
                        "cohort parquet row {global_row} has NULL person_id/subject_id"
                    ));
                }
                if date_col.is_null(r) {
                    return Err(format!(
                        "cohort parquet row {global_row} has NULL cohort_start_date/index_date"
                    ));
                }
                let pid = if let Some(a) = pid_col.as_any().downcast_ref::<Int64Array>() {
                    a.value(r)
                } else if let Some(a) = pid_col.as_any().downcast_ref::<Int32Array>() {
                    i64::from(a.value(r))
                } else {
                    return Err("cohort person_id column must be Int64 or Int32".to_string());
                };
                let day = if let Some(a) = date_col.as_any().downcast_ref::<Date32Array>() {
                    a.value(r)
                } else if let Some(a) = date_col.as_any().downcast_ref::<Int32Array>() {
                    a.value(r)
                } else if let Some(a) = date_col.as_any().downcast_ref::<StringArray>() {
                    parse_iso_date(a.value(r).trim())?
                } else {
                    return Err(
                        "cohort date column must be Date32, Int32 epoch day, or ISO Utf8"
                            .to_string(),
                    );
                };
                pids.push(pid);
                idxs.push(day);
            }
        }
        return Ok((pids, idxs));
    }

    // CSV input (strips optional UTF-8 BOM and handles RFC-4180 quoted fields)
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read cohort CSV {}: {e}", path.display()))?;
    let stripped = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let mut lines = stripped.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next().ok_or("cohort CSV is empty")?;
    let headers: Vec<String> = parse_csv_row(header_line)
        .map_err(|e| format!("malformed CSV header: {e}"))?
        .into_iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let pid_idx = headers
        .iter()
        .position(|h| h == "person_id" || h == "subject_id")
        .ok_or("cohort CSV requires 'person_id' or 'subject_id' header")?;
    let date_idx = headers
        .iter()
        .position(|h| h == "cohort_start_date" || h == "index_date")
        .ok_or("cohort CSV requires 'cohort_start_date' or 'index_date' header")?;

    let mut pids = Vec::new();
    let mut idxs = Vec::new();
    for (line_no, line) in lines.enumerate() {
        let fields = parse_csv_row(line)
            .map_err(|e| format!("malformed CSV row {}: {e}", line_no + 2))?;
        if fields.len() <= pid_idx || fields.len() <= date_idx {
            return Err(format!("malformed CSV row {}", line_no + 2));
        }
        let pid_str = fields[pid_idx].trim();
        let date_str = fields[date_idx].trim();
        let pid: i64 = pid_str
            .parse()
            .map_err(|e| format!("invalid person_id '{pid_str}' on row {}: {e}", line_no + 2))?;
        let day = if let Ok(d) = date_str.parse::<i32>() {
            d
        } else {
            parse_iso_date(date_str)?
        };
        pids.push(pid);
        idxs.push(day);
    }
    Ok((pids, idxs))
}

fn fmt_iso_day(day: i32) -> String {
    let (y, m, d) = days_to_ymd(day);
    format!("{y:04}-{m:02}-{d:02}")
}

fn run_oracle(args: &[String]) -> Result<(), String> {
    let mut oracle_dir: Option<PathBuf> = None;
    let mut cohort_path: Option<PathBuf> = None;
    let mut outcome: Option<String> = None;
    let mut horizon: f64 = 365.0;
    let mut intervention = "observed".to_string();
    let mut peer_intervention: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;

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
            "--oracle-dir" => oracle_dir = Some(PathBuf::from(next(&mut i, "--oracle-dir")?)),
            "--cohort" => cohort_path = Some(PathBuf::from(next(&mut i, "--cohort")?)),
            "--outcome" => outcome = Some(next(&mut i, "--outcome")?.to_string()),
            "--horizon" | "--horizon-days" => {
                horizon = next(&mut i, "--horizon")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --horizon: {e}"))?;
            }
            "--intervention" => intervention = next(&mut i, "--intervention")?.to_string(),
            "--peer-intervention" => {
                peer_intervention = Some(next(&mut i, "--peer-intervention")?.to_string())
            }
            "--out" | "-o" => out_path = Some(PathBuf::from(next(&mut i, "--out")?)),
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    let raw_dir =
        oracle_dir.ok_or_else(|| "required argument --oracle-dir <DIR> was not provided".to_string())?;
    let eff_oracle_dir = if raw_dir.join("oracle_metadata.parquet").is_file() {
        raw_dir
    } else if raw_dir.join("oracle").join("oracle_metadata.parquet").is_file() {
        raw_dir.join("oracle")
    } else if raw_dir
        .join("parquet")
        .join("oracle")
        .join("oracle_metadata.parquet")
        .is_file()
    {
        raw_dir.join("parquet").join("oracle")
    } else {
        return Err(format!(
            "oracle_metadata.parquet not found under {}",
            raw_dir.display()
        ));
    };
    let cpath = cohort_path
        .ok_or_else(|| "required argument --cohort <CSV|PARQUET> was not provided".to_string())?;
    let outcome_str =
        outcome.ok_or_else(|| "required argument --outcome <STR> was not provided".to_string())?;

    let (pids, idxs) = read_cohort_file(&cpath)?;
    let (meta, norm_outcome, cohort) =
        prepare_oracle_cohort_from_parquet(&eff_oracle_dir, &pids, &idxs, &outcome_str)?;
    let view = cohort.as_view();
    let res = evaluate_risk_batch(
        &meta.spec,
        &view,
        &norm_outcome,
        horizon,
        &intervention,
        peer_intervention.as_deref(),
    )?;

    if let Some(out) = out_path {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let is_parquet = out
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("parquet"));
        if is_parquet {
            let schema = Arc::new(Schema::new(vec![
                Field::new("person_id", DataType::Int64, false),
                Field::new("cohort_start_date", DataType::Date32, false),
                Field::new("true_risk", DataType::Float64, false),
                Field::new("true_risk_se", DataType::Float64, false),
                Field::new("true_survival", DataType::Float64, false),
                Field::new("true_competing_death_risk", DataType::Float64, false),
                Field::new("true_annual_hazard", DataType::Float64, false),
            ]));
            let cols: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from(pids)),
                Arc::new(Date32Array::from(idxs)),
                Arc::new(Float64Array::from(res.true_risk)),
                Arc::new(Float64Array::from(res.true_risk_se)),
                Arc::new(Float64Array::from(res.true_survival)),
                Arc::new(Float64Array::from(res.true_competing_death_risk)),
                Arc::new(Float64Array::from(res.true_annual_hazard)),
            ];
            let batch = RecordBatch::try_new(schema.clone(), cols)
                .map_err(|e| format!("failed to build output batch: {e}"))?;
            let f = File::create(&out)
                .map_err(|e| format!("failed to create {}: {e}", out.display()))?;
            let mut writer = ArrowWriter::try_new(f, schema, Some(writer_props()))
                .map_err(|e| format!("failed to init parquet writer: {e}"))?;
            writer
                .write(&batch)
                .map_err(|e| format!("failed writing parquet output: {e}"))?;
            writer
                .close()
                .map_err(|e| format!("failed closing parquet output: {e}"))?;
        } else {
            let f = File::create(&out)
                .map_err(|e| format!("failed to create {}: {e}", out.display()))?;
            let mut w = BufWriter::new(f);
            write_oracle_csv(&mut w, &pids, &idxs, &res)?;
        }
    } else {
        let stdout = io::stdout();
        let mut w = BufWriter::new(stdout.lock());
        write_oracle_csv(&mut w, &pids, &idxs, &res)?;
    }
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
            println!("{}", engine_info_json("cli"));
            Ok(())
        }
        "generate" => run_generate(&args[1..]),
        "oracle" => run_oracle(&args[1..]),
        "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'; expected 'generate', 'oracle', or 'info'")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
