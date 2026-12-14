test_that("omopsimInfo and omopsimGenerate work for DuckDB, Parquet, CDM 5.5, spaces, and 64-bit seeds", {
  info <- omopsimInfo()
  expect_identical(info$backend, "extendr")
  expect_equal(info$default_dgp_version, 3L)
  expect_true(all(c("gp", "claims", "ehr", "linked") %in% info$presets))
  expect_true(all(c("5.4", "5.5") %in% info$cdm_versions))

  td <- tempfile("omopsimR_gen_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  # DuckDB generation (with spaces in outDir) + print + oracle isolation
  ds <- omopsimGenerate(
    outDir = file.path(td, "my study dir"),
    n = 150L,
    site = "gp",
    cdmVersion = "5.4",
    seed = 42L,
    format = "duckdb",
    threads = 2L
  )
  expect_s3_class(ds, "omopsim_dataset")
  expect_equal(ds$persons, 150)
  expect_true(file.exists(ds$db_path))
  expect_output(print(ds), "<omopsim_dataset>")

  # Oracle tables from dataset, Parquet dir, and DuckDB file agree with main.condition_occurrence
  orc_ds <- omopsimOracleTables(ds)
  orc_pq <- omopsimOracleTables(ds$parquet_dir)
  orc_db <- omopsimOracleTables(ds$db_path)
  expect_equal(nrow(orc_ds$oracle_person), 150L)
  expect_equal(orc_ds$oracle_metadata$spec_sha256[1], ds$spec_sha256)
  expect_equal(orc_ds$oracle_metadata$dgp_version[1], 3L)
  expect_equal(names(orc_ds), names(orc_pq))
  expect_true("oracle_coded_event" %in% names(orc_db))

  dcon <- omopsimR:::.duckdb_connect(dbdir = ds$db_path, read_only = TRUE)
  on.exit(if (DBI::dbIsValid(dcon)) DBI::dbDisconnect(dcon, shutdown = TRUE), add = TRUE, after = FALSE)
  cond_n <- as.integer(DBI::dbGetQuery(dcon, "SELECT COUNT(*) AS n FROM main.condition_occurrence")$n[1])
  expect_equal(nrow(orc_ds$oracle_coded_event), cond_n)
  expect_equal(nrow(orc_db$oracle_coded_event), cond_n)
  DBI::dbDisconnect(dcon, shutdown = TRUE)

  # CDM v5.5 Parquet generation includes v5.5 metadata vocabulary tables
  ds55 <- omopsimGenerate(
    outDir = file.path(td, "cdm55"),
    n = 40L,
    site = "ehr",
    cdmVersion = "5.5",
    seed = 7L,
    format = "parquet",
    threads = 1L
  )
  expect_equal(ds55$cdm_version, "5.5")
  expect_true(file.exists(file.path(ds55$parquet_dir, "cdm", "concept_metadata.parquet")))

  # 64-bit seeds (> 2^31 - 1): numeric and character match; > 2^53 - 1 double rejected
  ds_num <- omopsimGenerate(outDir = file.path(td, "s_num"), n = 30L, seed = 3000000001, format = "parquet", threads = 1L)
  ds_chr <- omopsimGenerate(outDir = file.path(td, "s_chr"), n = 30L, seed = "3000000001", format = "parquet", threads = 1L)
  expect_equal(ds_num$spec_sha256, ds_chr$spec_sha256)
  expect_error(
    omopsimGenerate(outDir = file.path(td, "bad_seed"), n = 10L, seed = 9007199254740992, format = "parquet"),
    "exceeds exact IEEE-754 double precision"
  )

  # oracle = FALSE errors cleanly in omopsimOracleTables; auto tempdir cleans up on failure
  ds_no_orc <- omopsimGenerate(outDir = file.path(td, "no_orc"), n = 25L, oracle = FALSE, format = "duckdb", threads = 1L)
  expect_error(omopsimOracleTables(ds_no_orc), "No oracle tables found")
  expect_error(omopsimOracleTables(ds_no_orc$db_path), "No oracle tables found")
  expect_error(omopsimOracleTables(ds_no_orc$parquet_dir), "No oracle tables found")

  before_dirs <- list.files(tempdir(), pattern = "^omopsimR_", full.names = TRUE)
  expect_error(
    omopsimGenerate(outDir = NULL, n = 20L, ageDist = "not_a_real_age_dist", format = "parquet"),
    "unknown population\\.age_dist"
  )
  after_dirs <- list.files(tempdir(), pattern = "^omopsimR_", full.names = TRUE)
  expect_equal(setdiff(after_dirs, before_dirs), character(0))
})

test_that("omopsimLoadParquetToDuckdb validates identifiers, supports views, and honors overwrite = FALSE", {
  td <- tempfile("omopsimR_ddb_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(outDir = file.path(td, "base"), n = 40L, seed = 11L, format = "parquet", threads = 1L)

  # Schema identifier & distinctness validation
  expect_error(
    omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "b1.duckdb"), resultsSchema = "results; DROP TABLE person"),
    "Invalid SQL identifier"
  )
  expect_error(
    omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "b2.duckdb"), cdmSchema = "1bad"),
    "Invalid SQL identifier"
  )
  expect_error(
    omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "b3.duckdb"), oracleSchema = "main"),
    "must be distinct"
  )

  # Materialized tables vs views
  ddb_tbl <- omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "tables.duckdb"), materialize = TRUE)
  ddb_vw <- omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "views.duckdb"), materialize = FALSE)

  con_t <- omopsimR:::.duckdb_connect(dbdir = ddb_tbl, read_only = TRUE)
  on.exit(if (DBI::dbIsValid(con_t)) DBI::dbDisconnect(con_t, shutdown = TRUE), add = TRUE, after = FALSE)
  t_type <- DBI::dbGetQuery(con_t, "SELECT table_type FROM information_schema.tables WHERE table_schema = 'main' AND table_name = 'person'")$table_type[1]
  expect_equal(t_type, "BASE TABLE")
  expect_equal(as.integer(DBI::dbGetQuery(con_t, "SELECT COUNT(*) AS n FROM main.person")$n[1]), 40L)
  DBI::dbDisconnect(con_t, shutdown = TRUE)

  con_v <- omopsimR:::.duckdb_connect(dbdir = ddb_vw, read_only = TRUE)
  on.exit(if (DBI::dbIsValid(con_v)) DBI::dbDisconnect(con_v, shutdown = TRUE), add = TRUE, after = FALSE)
  v_type <- DBI::dbGetQuery(con_v, "SELECT table_type FROM information_schema.tables WHERE table_schema = 'main' AND table_name = 'person'")$table_type[1]
  expect_equal(v_type, "VIEW")
  expect_equal(as.integer(DBI::dbGetQuery(con_v, "SELECT COUNT(*) AS n FROM main.person")$n[1]), 40L)
  DBI::dbDisconnect(con_v, shutdown = TRUE)

  # overwrite = FALSE refuses to clobber existing database
  expect_error(omopsimLoadParquetToDuckdb(ds$parquet_dir, ddb_tbl, overwrite = FALSE), "overwrite = FALSE")

  # Malicious parquet filename inside cdm/ is rejected before touching DuckDB
  evil_pq <- file.path(ds$parquet_dir, "cdm", "evil; DROP TABLE person.parquet")
  file.copy(file.path(ds$parquet_dir, "cdm", "person.parquet"), evil_pq)
  expect_error(omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "b4.duckdb")), "Invalid SQL identifier")
})

test_that("omopsimNetwork handles independent, coupled, order-independence, and configPath round-trip", {
  td <- tempfile("omopsimR_net_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  sites <- c("eu_gp", "us_commercial_claims", "hospital_ehr")

  # Independent mode in DuckDB: non-overlapping person_ids, distinct sources, exact Python seed parity
  net_ind <- omopsimNetwork(
    outDir = file.path(td, "ind"),
    sites = sites,
    nPerSite = 80L,
    mode = "independent",
    format = "duckdb",
    seed = 42L,
    threads = 2L
  )
  expect_s3_class(net_ind, "omopsim_network")
  expect_equal(names(net_ind$sites), sites)
  expect_true(file.exists(net_ind$manifest_path))
  expect_output(print(net_ind), "<omopsim_network>")
  expect_equal(net_ind$manifest$sites[["eu_gp"]]$seed, "4409653975017894336")
  expect_equal(net_ind$manifest$sites[["hospital_ehr"]]$seed, "7066384113496593094")

  orc_pids <- numeric(0)
  sources <- character(0)
  for (sid in sites) {
    ds <- net_ind$sites[[sid]]
    expect_s3_class(ds, "omopsim_dataset")
    expect_true(file.exists(ds$db_path))
    orc_pids <- c(orc_pids, omopsimOracleTables(ds)$oracle_person$person_id)
    con <- omopsimR:::.duckdb_connect(dbdir = ds$db_path, read_only = TRUE)
    src <- tryCatch(
      DBI::dbGetQuery(con, "SELECT cdm_source_name FROM main.cdm_source")$cdm_source_name[1],
      finally = DBI::dbDisconnect(con, shutdown = TRUE)
    )
    sources <- c(sources, src)
  }
  expect_equal(length(unique(orc_pids)), 240L)
  expect_equal(length(unique(sources)), 3L)

  # Order-independence: reversed site list yields identical spec_sha256, seeds, and offsets
  net_rev <- omopsimNetwork(
    outDir = file.path(td, "rev"),
    sites = c("hospital_ehr", "eu_gp"),
    nPerSite = 80L,
    mode = "independent",
    format = "parquet",
    seed = 42L,
    threads = 1L
  )
  net_fwd <- omopsimNetwork(
    outDir = file.path(td, "fwd"),
    sites = c("eu_gp", "hospital_ehr"),
    nPerSite = 80L,
    mode = "independent",
    format = "parquet",
    seed = 42L,
    threads = 1L
  )
  for (sid in c("eu_gp", "hospital_ehr")) {
    expect_equal(net_fwd$sites[[sid]]$spec_sha256, net_rev$sites[[sid]]$spec_sha256)
    expect_equal(net_fwd$manifest$sites[[sid]]$seed, net_rev$manifest$sites[[sid]]$seed)
    expect_equal(net_fwd$manifest$sites[[sid]]$person_id_offset, net_rev$manifest$sites[[sid]]$person_id_offset)
  }

  # Coupled mode: shared Layer-1 biological population across sites
  net_cpl <- omopsimNetwork(
    outDir = file.path(td, "cpl"),
    sites = c("eu_gp", "hospital_ehr"),
    nPerSite = 60L,
    mode = "coupled",
    format = "parquet",
    seed = 42L,
    threads = 1L
  )
  expect_equal(
    net_cpl$sites[["eu_gp"]]$bio_spec_sha256,
    net_cpl$sites[["hospital_ehr"]]$bio_spec_sha256
  )
  expect_equal(
    omopsimOracleTables(net_cpl$sites[["eu_gp"]])$oracle_person,
    omopsimOracleTables(net_cpl$sites[["hospital_ehr"]])$oracle_person
  )

  # configPath round-trip using Rust-emitted study.json + override rejection
  cfg_path <- file.path(net_fwd$root_dir, "eu_gp", "study.json")
  ds_cfg <- omopsimGenerate(outDir = file.path(td, "from_cfg"), configPath = cfg_path, format = "parquet", threads = 1L)
  expect_equal(ds_cfg$spec_sha256, net_fwd$sites[["eu_gp"]]$spec_sha256)
  expect_error(
    omopsimGenerate(outDir = file.path(td, "bad_c1"), configPath = cfg_path, athenaDir = td, format = "parquet"),
    "Cannot combine `configPath` with `athenaDir`"
  )
  expect_error(
    omopsimGenerate(outDir = file.path(td, "bad_c2"), configPath = cfg_path, allowInt64Keys = TRUE, format = "parquet"),
    "Cannot combine `configPath` with `allowInt64Keys"
  )
})

test_that("oracle risk, structural HR, marginal effect, POSIXct dates, and > 2^53 keys work cleanly", {
  td <- tempfile("omopsimR_oracle_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(outDir = file.path(td, "gp"), n = 200L, site = "gp", seed = 42L, format = "parquet", threads = 2L)
  orc <- omopsimOracleTables(ds)
  alive <- orc$oracle_person[is.na(orc$oracle_person$true_death_date) | orc$oracle_person$true_death_date > as.Date("2018-06-15"), ]
  pids <- head(alive$person_id, 15L)

  cohort <- data.frame(
    person_id = pids,
    cohort_start_date = as.Date("2018-06-15") + seq_along(pids) * 7L,
    stringsAsFactors = FALSE
  )

  # Observed competing-risk invariants
  res_obs <- omopsimEvaluateOracleRisk(ds, cohort, outcome = "gi_bleed", horizonDays = 365, threads = 2L)
  expect_equal(nrow(res_obs), nrow(cohort))
  expect_s3_class(res_obs$cohort_start_date, "Date")
  expect_equal(res_obs$cohort_start_date, cohort$cohort_start_date)
  expect_true(all(abs(res_obs$true_risk + res_obs$true_survival + res_obs$true_competing_death_risk - 1) < 1e-9))

  # Accepts subject_id / ISO string dates and direct oracle/ path
  cohort_alt <- data.frame(subject_id = pids, index_date = format(cohort$cohort_start_date, "%Y-%m-%d"), stringsAsFactors = FALSE)
  res_path <- omopsimEvaluateOracleRisk(file.path(ds$parquet_dir, "oracle"), cohort_alt, outcome = "gi_bleed", horizonDays = 365, threads = 1L)
  expect_lt(max(abs(res_obs$true_risk - res_path$true_risk)), 1e-12)

  # Counterfactual ordering & peerIntervention disambiguation
  res_cel <- omopsimEvaluateOracleRisk(ds, cohort, outcome = "gi_bleed", horizonDays = 365, intervention = "celecoxib", threads = 1L)
  res_ns <- omopsimEvaluateOracleRisk(ds, cohort, outcome = "gi_bleed", horizonDays = 365, intervention = "non_selective_nsaid", threads = 1L)
  res_none <- omopsimEvaluateOracleRisk(
    ds, cohort, outcome = "gi_bleed", horizonDays = 365,
    intervention = "none", peerIntervention = "celecoxib", threads = 1L
  )
  expect_true(all(res_none$true_risk < res_cel$true_risk & res_cel$true_risk < res_ns$true_risk))

  # Non-UTC POSIXct preserves local calendar date (Europe/Amsterdam 00:30 CEST != UTC date)
  cohort_d <- data.frame(person_id = head(pids, 5L), cohort_start_date = rep(as.Date("2018-06-15"), 5L))
  cohort_tz <- data.frame(
    person_id = head(pids, 5L),
    cohort_start_date = rep(as.POSIXct("2018-06-15 00:30:00", tz = "Europe/Amsterdam"), 5L)
  )
  res_d <- omopsimEvaluateOracleRisk(ds, cohort_d, outcome = "gi_bleed", horizonDays = 365, threads = 1L)
  res_tz <- omopsimEvaluateOracleRisk(ds, cohort_tz, outcome = "gi_bleed", horizonDays = 365, threads = 1L)
  expect_equal(res_tz$cohort_start_date, rep(as.Date("2018-06-15"), 5L))
  expect_lt(max(abs(res_tz$true_risk - res_d$true_risk)), 1e-12)

  # 0-row cohort returns typed empty data.frame
  empty <- omopsimEvaluateOracleRisk(
    ds, data.frame(person_id = integer(0), cohort_start_date = as.Date(character(0))), outcome = "gi_bleed"
  )
  expect_equal(nrow(empty), 0L)
  expect_s3_class(empty$cohort_start_date, "Date")

  # Exact structural HR & cohort marginal causal effect
  expect_equal(omopsimTrueHr(ds, "gi_bleed", "celecoxib", "non_selective_nsaid"), exp(-0.35), tolerance = 1e-12)
  expect_equal(omopsimTrueHr(ds, "stroke", "doac", "warfarin"), exp(-0.10), tolerance = 1e-12)

  me <- omopsimMarginalEffect(
    ds, cohort, outcome = "gi_bleed",
    treat1 = "celecoxib", treat0 = "non_selective_nsaid", horizonDays = 365, threads = 2L
  )
  expect_identical(me$outcome, "gi_bleed")
  expect_true(all(c("n_alive_at_index", "marginal_rd", "marginal_rr", "rmst_diff", "pseudo_true_marginal_cox_hr") %in% names(me)))
  expect_true(is.finite(me$marginal_rd) && me$marginal_rd < 0)

  # allowInt64Keys + person_id > 2^53 + u64::MAX seed preserved losslessly
  ds_i64 <- omopsimGenerate(
    outDir = file.path(td, "i64"),
    n = 10L,
    site = "gp",
    seed = "18446744073709551615",
    personIdOffset = "9007199254740992",
    allowInt64Keys = TRUE,
    format = "duckdb",
    threads = 1L
  )
  expect_identical(omopsimOracleTables(ds_i64)$oracle_metadata$seed[1], "18446744073709551615")
  expect_identical(omopsimOracleTables(ds_i64$db_path)$oracle_metadata$seed[1], "18446744073709551615")

  big_ids <- c("9007199254740993", "9007199254740994", "9007199254740995")
  res_big <- omopsimEvaluateOracleRisk(
    ds_i64,
    data.frame(person_id = big_ids, cohort_start_date = as.Date("2018-06-15"), stringsAsFactors = FALSE),
    outcome = "gi_bleed", horizonDays = 365, threads = 1L
  )
  expect_identical(res_big$person_id, big_ids)
  expect_true(all(is.finite(res_big$true_risk)))

  # Loud errors on bad outcome or > 2^53 numeric cohort person_id
  expect_error(omopsimEvaluateOracleRisk(ds, cohort_d, outcome = "not_a_real_outcome"), "unsupported oracle outcome")
  expect_error(
    omopsimEvaluateOracleRisk(ds_i64, data.frame(person_id = 9007199254740993, cohort_start_date = as.Date("2018-06-15")), outcome = "gi_bleed"),
    "exceed exact IEEE-754 double precision"
  )
})

test_that("omopsimConnectionDetails handles hyphenated, spaced, and reserved-keyword DuckDB filenames", {
  expect_equal(omopsimR:::.quote_duckdb_catalog("select"), '"select"')
  expect_equal(omopsimR:::.quote_duckdb_catalog('a"b'), '"a""b"')

  if (requireNamespace("DatabaseConnector", quietly = TRUE)) {
    td <- tempfile("omopsimR_dc_")
    on.exit(unlink(td, recursive = TRUE), add = TRUE)

    cases <- list(
      list(file = "gp-10k.duckdb", expected = '"gp-10k"'),
      list(file = "my gp 10k.duckdb", expected = '"my gp 10k"'),
      list(file = "select.duckdb", expected = '"select"')
    )
    for (i in seq_along(cases)) {
      ds <- omopsimGenerate(
        outDir = file.path(td, paste0("case_", i)),
        n = 35L,
        site = "gp",
        seed = 20L + i,
        format = "duckdb",
        dbPath = file.path(td, cases[[i]]$file),
        threads = 1L
      )
      hades <- omopsimConnectionDetails(ds)
      expect_equal(hades$qualifiedCdmDatabaseSchema, paste0(cases[[i]]$expected, ".main"))
      expect_equal(hades$qualifiedResultsDatabaseSchema, paste0(cases[[i]]$expected, ".results"))

      con <- DatabaseConnector::connect(hades$connectionDetails)
      cnt <- tryCatch(
        DatabaseConnector::querySql(con, sprintf("SELECT COUNT(*) AS N FROM %s.person", hades$qualifiedCdmDatabaseSchema)),
        finally = DatabaseConnector::disconnect(con)
      )
      expect_equal(as.integer(cnt$N[1]), 35L)
    }
  }
})

test_that("declarative clinical.effects work through configPath, omopsimTrueHr, and omopsimMarginalEffect", {
  td <- tempfile("omopsimR_eff_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  # Build a canonical config via a tiny baseline run, then inject LEGEND-HTN drug effects
  ds_base <- omopsimGenerate(
    outDir = file.path(td, "base"),
    n = 40L,
    site = "ehr",
    seed = 2019L,
    format = "parquet",
    threads = 1L
  )
  spec_json <- omopsimOracleTables(ds_base)$oracle_metadata$spec_json[1]
  spec <- jsonlite::fromJSON(spec_json, simplifyVector = FALSE)
  spec$population$n <- 80L
  spec$clinical$effects <- list(
    list(ingredient_concept_id = 974166L, outcome_concept_id = 312327L, log_hr = log(0.84)),
    list(ingredient_concept_id = 974166L, outcome_concept_id = 316139L, log_hr = log(0.83))
  )
  cfg_path <- file.path(td, "legend_htn.json")
  writeLines(jsonlite::toJSON(spec, auto_unbox = TRUE, null = "null", digits = NA), cfg_path)

  ds <- omopsimGenerate(
    outDir = file.path(td, "legend"),
    configPath = cfg_path,
    format = "parquet",
    threads = 1L
  )
  expect_equal(omopsimTrueHr(ds, "ami", "hydrochlorothiazide", "lisinopril"), 0.84, tolerance = 1e-12)
  expect_equal(omopsimTrueHr(ds, "chf", "hctz", "acei"), 0.83, tolerance = 1e-12)
  expect_equal(omopsimTrueHr(ds, "ami", "lisinopril", "losartan"), 1.0, tolerance = 1e-12)

  coh <- data.frame(
    person_id = 1:40,
    cohort_start_date = rep(as.Date("2018-01-01"), 40)
  )
  me <- omopsimMarginalEffect(
    ds, coh,
    outcome = "ami",
    treat1 = "hydrochlorothiazide",
    treat0 = "lisinopril",
    horizonDays = 1095,
    threads = 1L
  )
  expect_lt(me$marginal_rd, 0)
  expect_gt(me$pseudo_true_marginal_cox_hr, 0.78)
  expect_lt(me$pseudo_true_marginal_cox_hr, 0.90)

  # First-class native R `effects` API (zero JSON surgery!) on both omopsimGenerate & omopsimNetwork
  eff_df <- data.frame(
    drug = c("hydrochlorothiazide", "hydrochlorothiazide", "lisinopril", "hydrochlorothiazide"),
    outcome = c("ami", "hypokalemia", "cough", "death"),
    hr = c(0.84, 2.80, 1.35, 0.85),
    baseline_annual_rate = c(NA_real_, 0.015, 0.020, NA_real_),
    stringsAsFactors = FALSE
  )
  ds_nat <- omopsimGenerate(
    outDir = file.path(td, "native_eff"),
    n = 80L,
    site = "ehr",
    seed = 2020L,
    format = "parquet",
    threads = 1L,
    effects = eff_df
  )
  expect_equal(omopsimTrueHr(ds_nat, "ami", "hydrochlorothiazide", "lisinopril"), 0.84, tolerance = 1e-12)
  expect_equal(omopsimTrueHr(ds_nat, "hypokalemia", "hydrochlorothiazide", "lisinopril"), 2.80, tolerance = 1e-12)
  expect_equal(omopsimTrueHr(ds_nat, "cough", "hydrochlorothiazide", "lisinopril"), 1.0 / 1.35, tolerance = 1e-12)
  expect_error(
    omopsimTrueHr(ds_nat, 0L, "hydrochlorothiazide", "lisinopril"),
    "all-cause 'death'"
  )
  me_death_0 <- omopsimMarginalEffect(
    ds_nat, coh,
    outcome = 0L,
    treat1 = "hydrochlorothiazide",
    treat0 = "lisinopril",
    horizonDays = 1095,
    threads = 1L
  )
  me_death_str <- omopsimMarginalEffect(
    ds_nat, coh,
    outcome = "death",
    treat1 = "hydrochlorothiazide",
    treat0 = "lisinopril",
    horizonDays = 1095,
    threads = 1L
  )
  expect_equal(me_death_0$marginal_rd, me_death_str$marginal_rd, tolerance = 1e-12)
  expect_lt(me_death_0$marginal_rd, 0)

  me_hypok <- omopsimMarginalEffect(
    ds_nat, coh,
    outcome = "hypokalemia",
    treat1 = "hydrochlorothiazide",
    treat0 = "lisinopril",
    horizonDays = 1095,
    threads = 1L
  )
  expect_gt(me_hypok$marginal_rd, 0)
  expect_gt(me_hypok$pseudo_true_marginal_cox_hr, 2.3)

  net_eff <- omopsimNetwork(
    outDir = file.path(td, "net_eff"),
    sites = c("eu_gp", "hospital_ehr"),
    nPerSite = 40L,
    format = "parquet",
    seed = 2021L,
    threads = 1L,
    effects = list(
      list(drug = "hydrochlorothiazide", outcome = "ami", hr = 0.84),
      list(drug = "hydrochlorothiazide", outcome = "hypokalemia", hr = 2.80, baseline_annual_rate = 0.015)
    )
  )
  expect_equal(omopsimTrueHr(net_eff$sites$eu_gp, "ami", "hydrochlorothiazide", "lisinopril"), 0.84, tolerance = 1e-12)
  expect_equal(omopsimTrueHr(net_eff$sites$hospital_ehr, "hypokalemia", "hydrochlorothiazide", "lisinopril"), 2.80, tolerance = 1e-12)

  net_opts <- omopsimNetwork(
    outDir = file.path(td, "net_opts"),
    sites = c("eu_gp", "hospital_ehr"),
    nPerSite = 25L,
    mode = "coupled",
    format = "parquet",
    seed = 2022L,
    threads = 1L,
    negativeControlCount = 60L,
    misclassification = TRUE,
    unmeasuredConfounding = 0.0
  )
  expect_identical(net_opts$sites$eu_gp$bio_spec_sha256, net_opts$sites$hospital_ehr$bio_spec_sha256)
  expect_false(identical(net_opts$sites$eu_gp$spec_sha256, net_opts$sites$hospital_ehr$spec_sha256))
  cfg_txt <- paste(readLines(file.path(td, "net_opts", "eu_gp", "study.json")), collapse = "\n")
  expect_match(cfg_txt, "\"negative_control_count\":\\s*60")
  expect_match(cfg_txt, "\"unmeasured_confounding\":\\s*0\\.0")
  expect_match(cfg_txt, "\"enabled\":\\s*true")
})
