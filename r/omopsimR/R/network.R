.network_archetype_defs <- function() {
  list(
    eu_gp = list(
      age_dist = "eu_gp",
      age_shift_years = 0.0,
      latent_shift = c(0.0, 0.0, 0.0, 0.0, 0.0),
      site = list(
        name = "gp",
        cdm_source_name = "omopsim_eu_gp",
        observation_mode = "registration",
        median_obs_years = 7.5,
        lab_value_completeness = 0.82,
        inpatient_death_capture = 0.90,
        outpatient_death_capture = 0.82,
        discharge_coding_lag_days = 14.0,
        ltfu_frailty_slope = 0.10,
        baseline_hazard_multiplier = 1.0,
        staggered_entry_fraction = 0.25,
        icd_transition_date = NULL,
        coding_granularity = 0.55
      )
    ),
    us_commercial_claims = list(
      age_dist = "us_adult",
      age_shift_years = 0.0,
      latent_shift = c(-0.20, -0.15, 0.0, 0.0, -0.25),
      site = list(
        name = "claims",
        cdm_source_name = "omopsim_us_commercial_claims",
        observation_mode = "enrollment",
        median_obs_years = 2.8,
        lab_value_completeness = 0.25,
        inpatient_death_capture = 0.72,
        outpatient_death_capture = 0.12,
        discharge_coding_lag_days = 2.0,
        ltfu_frailty_slope = 0.25,
        baseline_hazard_multiplier = 1.0,
        staggered_entry_fraction = 0.40,
        icd_transition_date = "2015-10-01",
        coding_granularity = 0.85
      )
    ),
    us_medicare_claims = list(
      age_dist = "elderly_medicare",
      age_shift_years = 0.0,
      latent_shift = c(0.20, 0.25, 0.05, 0.10, 0.30),
      site = list(
        name = "claims",
        cdm_source_name = "omopsim_us_medicare_claims",
        observation_mode = "enrollment",
        median_obs_years = 4.5,
        lab_value_completeness = 0.30,
        inpatient_death_capture = 0.92,
        outpatient_death_capture = 0.88,
        discharge_coding_lag_days = 2.0,
        ltfu_frailty_slope = 0.25,
        baseline_hazard_multiplier = 1.0,
        staggered_entry_fraction = 0.20,
        icd_transition_date = "2015-10-01",
        coding_granularity = 0.90
      )
    ),
    hospital_ehr = list(
      age_dist = "general_adult",
      age_shift_years = 0.0,
      latent_shift = c(0.30, 0.35, 0.15, 0.20, 0.40),
      site = list(
        name = "ehr",
        cdm_source_name = "omopsim_hospital_ehr",
        observation_mode = "open_world_encounter",
        median_obs_years = 4.0,
        lab_value_completeness = 0.96,
        inpatient_death_capture = 0.96,
        outpatient_death_capture = 0.22,
        discharge_coding_lag_days = 0.0,
        ltfu_frailty_slope = 0.35,
        baseline_hazard_multiplier = 1.0,
        staggered_entry_fraction = 0.30,
        icd_transition_date = NULL,
        coding_granularity = 1.40
      )
    ),
    nordic_linked = list(
      age_dist = "eu_gp",
      age_shift_years = 0.0,
      latent_shift = c(-0.05, -0.05, -0.05, -0.05, -0.05),
      site = list(
        name = "linked",
        cdm_source_name = "omopsim_nordic_linked",
        observation_mode = "linked_registry",
        median_obs_years = 8.5,
        lab_value_completeness = 0.94,
        inpatient_death_capture = 0.99,
        outpatient_death_capture = 0.99,
        discharge_coding_lag_days = 3.0,
        ltfu_frailty_slope = 0.05,
        baseline_hazard_multiplier = 1.0,
        staggered_entry_fraction = 0.15,
        icd_transition_date = NULL,
        coding_granularity = 1.10
      )
    )
  )
}

.as_json_int <- function(val, label) {
  if (!is.numeric(val) || length(val) != 1L || !is.finite(val) || val < 0 || val != floor(val)) {
    stop(label, " must be a non-negative integer scalar.", call. = FALSE)
  }
  if (val <= 2147483647) {
    as.integer(val)
  } else {
    round(as.numeric(val))
  }
}

.write_canonical_json <- function(obj, path) {
  old_opt <- options(scipen = 999)
  on.exit(options(old_opt), add = TRUE)
  txt <- jsonlite::toJSON(obj, auto_unbox = TRUE, null = "null", pretty = TRUE, digits = NA)
  writeLines(txt, con = path, useBytes = TRUE)
  invisible(path)
}

.build_site_spec <- function(
    archetype_def,
    n,
    seed,
    person_id_offset,
    mode,
    cdm_version,
    dgp_version,
    calendar_start,
    calendar_end,
    background_cloud) {
  if (mode == "coupled") {
    age_dist <- "general_adult"
    age_shift <- 0.0
    latent_shift <- c(0.0, 0.0, 0.0, 0.0, 0.0)
  } else {
    age_dist <- archetype_def$age_dist
    age_shift <- archetype_def$age_shift_years
    latent_shift <- archetype_def$latent_shift
  }

  site_cfg <- archetype_def$site
  site_cfg$calendar_shocks <- list()
  site_cfg$quirks <- list(
    drop_unit_concept_id = FALSE,
    drop_reference_ranges = FALSE,
    drop_death_table = FALSE,
    truncate_lookback_days = NULL,
    day0_outcome_leakage_prob = 0.0
  )
  site_cfg$misclassification <- list(
    enabled = FALSE,
    rule_out_fp_per_visit_prob = 0.0,
    reverse_miscode_prob = 0.0,
    ascertainment_scale = 1.0
  )

  list(
    schema_version = 1L,
    dgp_version = .as_json_int(dgp_version, "dgpVersion"),
    cdm_version = cdm_version,
    seed = .as_json_int(seed, "seed"),
    chunk_size = 8192L,
    allow_int64_keys = FALSE,
    population = list(
      n = .as_json_int(n, "nPerSite"),
      calendar_start = calendar_start,
      calendar_end = calendar_end,
      age_dist = age_dist,
      female_fraction = 0.51,
      deprivation_std = 1.0,
      age_shift_years = age_shift,
      latent_shift = as.numeric(latent_shift),
      person_id_offset = .as_json_int(person_id_offset, "person_id_offset")
    ),
    clinical = list(
      model = "general_population",
      unmeasured_confounding = 0.5,
      negative_control_count = 25L,
      background_cloud_size = .as_json_int(background_cloud, "backgroundCloud"),
      baseline_hazard_multiplier = 1.0,
      chronic_recognition_lag_days = 0.0,
      calendar_shocks = list(),
      overrides = list()
    ),
    site = site_cfg,
    vocab = list(
      tier = "core",
      path = NULL,
      content_sha256 = NULL
    )
  )
}

#' Generate a federated multi-site synthetic OMOP CDM network with zero Python dependencies
#'
#' Generates a realistic heterogeneous OHDSI database network across canonical
#' site archetypes (`"eu_gp"`, `"us_commercial_claims"`, `"us_medicare_claims"`,
#' `"hospital_ehr"`, `"nordic_linked"`) using the standalone Rust `omopsim-cli`
#' binary.
#'
#' In `"independent"` mode, each site receives its own archetype case-mix
#' (`age_dist`, `latent_shift`), observation lens (`staggered_entry_fraction`,
#' `icd_transition_date`, `coding_granularity`, completeness, death capture),
#' deterministic site seed, and strictly non-overlapping `person_id_offset`.
#'
#' In `"coupled"` mode, all sites share the exact same Layer-1 biological
#' population (`oracle_person`, `oracle_disease_onset`, `oracle_treatment`,
#' `bio_spec_sha256`) while projecting through distinct Layer-2 site observation
#' lenses.
#'
#' @param outDir Root directory for the generated network (defaults to a temp directory).
#' @param sites Character vector of canonical site archetypes to generate.
#' @param nPerSite Positive integer count of patients per site (or numeric vector
#'   matching `length(sites)` in `"independent"` mode).
#' @param mode Network coupling mode: `"independent"` (default) or `"coupled"`.
#' @param format Output format per site: `"duckdb"` (default), `"parquet"`, or `"sqlite"`.
#' @param cdmVersion Target OMOP CDM version: `"5.4"` or `"5.5"`.
#' @param dgpVersion DGP reproducibility version (`1` or `2`).
#' @param seed Deterministic 64-bit master seed.
#' @param calendarStart Study start date (`YYYY-MM-DD`).
#' @param calendarEnd Study end date (`YYYY-MM-DD`).
#' @param backgroundCloud Zipf background concept cloud size.
#' @param oracle Whether to generate each site's isolated `oracle/` sidecar.
#' @param initAchillesTables Pre-create lowercase `achilles_*` tables per site.
#' @param cliPath Optional explicit path to `omopsim-cli`.
#' @return An S3 `omopsim_network` object containing `$root_dir`, `$mode`, `$sites`
#'   (named list of `omopsim_dataset`), and `$manifest`.
#' @export
omopsimNetwork <- function(
    outDir = NULL,
    sites = c("eu_gp", "us_commercial_claims", "us_medicare_claims", "hospital_ehr", "nordic_linked"),
    nPerSite = 1000L,
    mode = c("independent", "coupled"),
    format = c("duckdb", "parquet", "sqlite"),
    cdmVersion = c("5.4", "5.5"),
    dgpVersion = 2L,
    seed = 42L,
    calendarStart = "2016-01-01",
    calendarEnd = "2024-12-31",
    backgroundCloud = 1500L,
    oracle = TRUE,
    initAchillesTables = TRUE,
    cliPath = NULL) {
  mode <- match.arg(mode)
  format <- match.arg(format)
  cdmVersion <- match.arg(cdmVersion)

  archetypes <- .network_archetype_defs()
  valid_sites <- names(archetypes)
  if (!is.character(sites) || length(sites) == 0L || anyNA(sites)) {
    stop("`sites` must be a non-empty character vector of site archetypes.", call. = FALSE)
  }
  if (anyDuplicated(sites) > 0L) {
    stop("`sites` cannot contain duplicate site names.", call. = FALSE)
  }
  unknown <- setdiff(sites, valid_sites)
  if (length(unknown) > 0L) {
    stop(
      "Unknown site archetype(s): ", paste(unknown, collapse = ", "),
      ". Expected subset of: ", paste(valid_sites, collapse = ", "),
      call. = FALSE
    )
  }

  if (!is.numeric(nPerSite) || anyNA(nPerSite) || any(!is.finite(nPerSite)) || any(nPerSite < 1)) {
    stop("`nPerSite` must contain positive integer value(s).", call. = FALSE)
  }
  if (length(nPerSite) == 1L) {
    site_counts <- rep(.as_json_int(nPerSite, "nPerSite"), length(sites))
    names(site_counts) <- sites
  } else if (length(nPerSite) == length(sites)) {
    if (!is.null(names(nPerSite)) && all(sites %in% names(nPerSite))) {
      site_counts <- vapply(
        sites,
        function(s) .as_json_int(nPerSite[[s]], "nPerSite"),
        numeric(1)
      )
    } else {
      site_counts <- vapply(nPerSite, function(v) .as_json_int(v, "nPerSite"), numeric(1))
      names(site_counts) <- sites
    }
  } else {
    stop("`nPerSite` must have length 1 or length(sites).", call. = FALSE)
  }
  if (mode == "coupled" && length(unique(as.numeric(site_counts))) > 1L) {
    stop("`mode = 'coupled'` requires an identical patient count across all sites.", call. = FALSE)
  }

  base_seed <- .as_json_int(seed, "seed")
  dgp_ver <- .as_json_int(dgpVersion, "dgpVersion")
  bg_cloud <- .as_json_int(backgroundCloud, "backgroundCloud")
  bin <- omopsimCliPath(cliPath)

  if (is.null(outDir)) {
    outDir <- tempfile(pattern = "omopsimR_net_")
  }
  dir.create(outDir, recursive = TRUE, showWarnings = FALSE)
  root_norm <- normalizePath(outDir, mustWork = TRUE)

  site_results <- list()
  manifest_sites <- list()
  running_offset <- 0

  for (idx in seq_along(sites)) {
    sid <- sites[[idx]]
    arch <- archetypes[[sid]]
    n_site <- site_counts[[sid]]
    site_seed <- if (mode == "coupled") base_seed else (base_seed + (idx - 1L) * 1009)
    site_offset <- if (mode == "coupled") 0 else running_offset

    siteDir <- file.path(root_norm, sid)
    dir.create(siteDir, recursive = TRUE, showWarnings = FALSE)
    cfgPath <- file.path(siteDir, "study.json")

    spec_obj <- .build_site_spec(
      archetype_def = arch,
      n = n_site,
      seed = site_seed,
      person_id_offset = site_offset,
      mode = mode,
      cdm_version = cdmVersion,
      dgp_version = dgp_ver,
      calendar_start = calendarStart,
      calendar_end = calendarEnd,
      background_cloud = bg_cloud
    )
    .write_canonical_json(spec_obj, cfgPath)

    ds <- omopsimGenerate(
      outDir = siteDir,
      configPath = cfgPath,
      format = format,
      oracle = oracle,
      initAchillesTables = initAchillesTables,
      cliPath = bin
    )
    site_results[[sid]] <- ds

    manifest_sites[[sid]] <- list(
      site_id = sid,
      archetype = sid,
      dir = sid,
      parquet_dir = file.path(sid, "parquet"),
      oracle_dir = if (isTRUE(oracle)) file.path(sid, "parquet", "oracle") else NULL,
      db_path = if (!is.null(ds$db_path)) file.path(sid, basename(ds$db_path)) else NULL,
      cdm_source_name = arch$site$cdm_source_name,
      persons = as.integer(ds$persons),
      person_id_offset = .as_json_int(site_offset, "person_id_offset"),
      seed = .as_json_int(site_seed, "seed"),
      spec_sha256 = ds$spec_sha256,
      bio_spec_sha256 = ds$bio_spec_sha256
    )

    if (mode == "independent") {
      running_offset <- running_offset + as.numeric(n_site)
    }
  }

  manifest <- list(
    manifest_version = 1L,
    schema_version = 1L,
    mode = mode,
    population_mode = mode,
    format = format,
    cdm_version = cdmVersion,
    dgp_version = dgp_ver,
    seed = base_seed,
    calendar_start = calendarStart,
    calendar_end = calendarEnd,
    oracle_included = isTRUE(oracle),
    root_dir = root_norm,
    superpopulation_params = NULL,
    sites = manifest_sites
  )
  manifestPath <- file.path(root_norm, "network_manifest.json")
  .write_canonical_json(manifest, manifestPath)

  structure(
    list(
      root_dir = root_norm,
      mode = mode,
      format = format,
      sites = site_results,
      manifest = manifest,
      manifest_path = normalizePath(manifestPath, mustWork = TRUE)
    ),
    class = "omopsim_network"
  )
}

#' @export
print.omopsim_network <- function(x, ...) {
  total_persons <- sum(vapply(x$sites, function(s) as.numeric(s$persons), numeric(1)))
  cat(sprintf(
    "<omopsim_network> mode=%s | %d sites | %s total persons | format=%s\n",
    x$mode,
    length(x$sites),
    format(total_persons, big.mark = ","),
    x$format
  ))
  cat("  root_dir: ", x$root_dir, "\n", sep = "")
  for (sid in names(x$sites)) {
    ds <- x$sites[[sid]]
    src <- x$manifest$sites[[sid]]$cdm_source_name
    cat(sprintf(
      "  - %-22s | %s persons | source=%s | bio=%s...\n",
      sid,
      format(ds$persons, big.mark = ","),
      src,
      substr(ds$bio_spec_sha256, 1, 12)
    ))
  }
  invisible(x)
}
