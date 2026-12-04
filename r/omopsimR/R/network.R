# Pure-R exact unsigned 64-bit integer arithmetic (4 x 16-bit little-endian limbs)
# matching Python `omopsim.network._derive_site_seed` (FNV-1a 64-bit + SplitMix64).
.u64_from_dec <- function(s) {
  limbs <- integer(4L)
  digits <- as.integer(strsplit(s, "", fixed = TRUE)[[1L]])
  for (d in digits) {
    carry <- d
    for (i in 1:4) {
      v <- limbs[i] * 10L + carry
      limbs[i] <- v %% 65536L
      carry <- v %/% 65536L
    }
  }
  limbs
}

.u64_to_dec <- function(x) {
  limbs <- as.integer(x)
  if (all(limbs == 0L)) {
    return("0")
  }
  chars <- character(0)
  while (any(limbs != 0L)) {
    rem <- 0L
    for (i in 4:1) {
      v <- rem * 65536L + limbs[i]
      limbs[i] <- v %/% 10L
      rem <- v %% 10L
    }
    chars <- c(as.character(rem), chars)
  }
  paste(chars, collapse = "")
}

.u64_from_hex <- function(h) {
  h <- sub("^0[xX]", "", h)
  pad <- max(0L, 16L - nchar(h))
  if (pad > 0L) {
    h <- paste0(paste(rep("0", pad), collapse = ""), h)
  }
  c(
    strtoi(substr(h, 13L, 16L), 16L),
    strtoi(substr(h, 9L, 12L), 16L),
    strtoi(substr(h, 5L, 8L), 16L),
    strtoi(substr(h, 1L, 4L), 16L)
  )
}

.u64_add <- function(a, b) {
  out <- integer(4L)
  carry <- 0L
  for (i in 1:4) {
    v <- a[i] + b[i] + carry
    out[i] <- v %% 65536L
    carry <- v %/% 65536L
  }
  out
}

.u64_xor <- function(a, b) {
  bitwXor(a, b)
}

.u64_shr <- function(a, k) {
  ws <- k %/% 16L
  bs <- k %% 16L
  out <- integer(4L)
  for (i in 1:4) {
    src <- i + ws
    if (src <= 4L) {
      lo <- bitwShiftR(a[src], bs)
      hi <- if (bs > 0L && src + 1L <= 4L) {
        bitwAnd(bitwShiftL(a[src + 1L], 16L - bs), 65535L)
      } else {
        0L
      }
      out[i] <- bitwOr(lo, hi)
    }
  }
  out
}

.u64_mul <- function(a, b) {
  ad <- as.numeric(a)
  bd <- as.numeric(b)
  acc <- numeric(4L)
  for (i in 1:4) {
    for (j in 1:(5L - i)) {
      acc[i + j - 1L] <- acc[i + j - 1L] + ad[i] * bd[j]
    }
  }
  out <- integer(4L)
  carry <- 0
  for (i in 1:4) {
    v <- acc[i] + carry
    out[i] <- as.integer(v %% 65536)
    carry <- floor(v / 65536)
  }
  out
}

.fnv1a_64 <- function(str) {
  h <- .u64_from_hex("CBF29CE484222325")
  prime <- .u64_from_hex("00000100000001B3")
  bytes <- as.integer(charToRaw(enc2utf8(str)))
  for (b in bytes) {
    h[1L] <- bitwXor(h[1L], b)
    h <- .u64_mul(h, prime)
  }
  h
}

.splitmix64 <- function(z) {
  c1 <- .u64_from_hex("9E3779B97F4A7C15")
  m1 <- .u64_from_hex("BF58476D1CE4E5B9")
  m2 <- .u64_from_hex("94D049BB133111EB")
  z <- .u64_add(z, c1)
  z <- .u64_mul(.u64_xor(z, .u64_shr(z, 30L)), m1)
  z <- .u64_mul(.u64_xor(z, .u64_shr(z, 27L)), m2)
  .u64_xor(z, .u64_shr(z, 31L))
}

.derive_site_seed_u64 <- function(network_seed_dec, site_id) {
  s_u64 <- .u64_from_dec(network_seed_dec)
  site_hash <- .fnv1a_64(site_id)
  mixed <- .u64_xor(.splitmix64(s_u64), site_hash)
  .u64_to_dec(.splitmix64(mixed))
}

.json_uint <- function(val, label, max_str = "18446744073709551615", allow_zero = TRUE) {
  if (inherits(val, "omopsim_json_uint")) {
    s <- unclass(val)
    return(structure(.format_uint64(s, label, max_str = max_str, allow_zero = allow_zero), class = "omopsim_json_uint"))
  }
  structure(
    .format_uint64(val, label, max_str = max_str, allow_zero = allow_zero),
    class = "omopsim_json_uint"
  )
}

.unwrap_json_uint <- function(obj) {
  if (inherits(obj, "omopsim_json_uint")) {
    s <- unclass(obj)
    if (.dec_str_le(s, "2147483647")) {
      return(as.integer(s))
    }
    if (.dec_str_le(s, "9007199254740991")) {
      return(as.numeric(s))
    }
    return(s)
  }
  if (is.list(obj)) {
    res <- lapply(obj, .unwrap_json_uint)
    names(res) <- names(obj)
    return(res)
  }
  obj
}

.serialize_canonical_json <- function(obj, indent = 0L) {
  pad <- paste(rep("  ", indent), collapse = "")
  child_pad <- paste(rep("  ", indent + 1L), collapse = "")

  if (is.null(obj)) {
    return("null")
  }
  if (inherits(obj, "omopsim_json_uint")) {
    s <- unclass(obj)
    if (!is.character(s) || length(s) != 1L || !grepl("^[0-9]+$", s)) {
      stop("Invalid exact JSON integer token: ", paste(deparse(s), collapse = ""), call. = FALSE)
    }
    return(s)
  }
  if (is.list(obj)) {
    nms <- names(obj)
    if (!is.null(nms)) {
      if (length(obj) == 0L) {
        return("{}")
      }
      entries <- vapply(
        seq_along(obj),
        function(i) {
          k <- as.character(jsonlite::toJSON(nms[[i]], auto_unbox = TRUE))
          v <- .serialize_canonical_json(obj[[i]], indent + 1L)
          paste0(child_pad, k, ": ", v)
        },
        character(1)
      )
      return(paste0("{\n", paste(entries, collapse = ",\n"), "\n", pad, "}"))
    }
    if (length(obj) == 0L) {
      return("[]")
    }
    elems <- vapply(
      obj,
      function(el) paste0(child_pad, .serialize_canonical_json(el, indent + 1L)),
      character(1)
    )
    return(paste0("[\n", paste(elems, collapse = ",\n"), "\n", pad, "]"))
  }

  is_asis <- inherits(obj, "AsIs")
  if (is_asis) {
    obj <- unclass(obj)
  }
  if (length(obj) == 1L && !is_asis) {
    if (is.na(obj)) {
      return("null")
    }
    if (is.logical(obj)) {
      return(if (isTRUE(obj)) "true" else "false")
    }
    if (is.integer(obj)) {
      return(as.character(obj))
    }
    if (is.numeric(obj)) {
      if (!is.finite(obj)) {
        stop("Cannot serialize non-finite numeric value to JSON.", call. = FALSE)
      }
      return(as.character(jsonlite::toJSON(obj, auto_unbox = TRUE, digits = NA)))
    }
    if (is.character(obj)) {
      return(as.character(jsonlite::toJSON(obj, auto_unbox = TRUE)))
    }
    stop("Unsupported scalar type for canonical JSON serialization: ", class(obj)[1L], call. = FALSE)
  }

  if (length(obj) == 0L) {
    return("[]")
  }
  elems <- vapply(
    seq_along(obj),
    function(i) .serialize_canonical_json(obj[[i]], indent + 1L),
    character(1)
  )
  paste0("[", paste(elems, collapse = ", "), "]")
}

.write_canonical_json <- function(obj, path) {
  txt <- .serialize_canonical_json(obj, indent = 0L)
  writeLines(txt, con = path, useBytes = TRUE)
  invisible(path)
}

.network_archetype_defs <- function() {
  list(
    eu_gp = list(
      age_dist = "eu_gp",
      v3_age_dist = "eu_gp",
      v3_prescribing_shift = c(-0.25, -0.35, -0.20, -0.45),
      v3_unmeasured_confounding = 0.45,
      v3_capture_race_ethnicity = FALSE,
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
      v3_age_dist = "us_commercial",
      v3_prescribing_shift = c(0.35, 0.45, 0.15, 0.50),
      v3_unmeasured_confounding = 0.65,
      v3_capture_race_ethnicity = TRUE,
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
      v3_age_dist = "elderly_medicare",
      v3_prescribing_shift = c(0.20, 0.25, 0.25, 0.10),
      v3_unmeasured_confounding = 0.55,
      v3_capture_race_ethnicity = TRUE,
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
      v3_age_dist = "general_adult",
      v3_prescribing_shift = c(0.10, 0.30, 0.35, 0.25),
      v3_unmeasured_confounding = 0.70,
      v3_capture_race_ethnicity = TRUE,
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
      v3_age_dist = "eu_gp",
      v3_prescribing_shift = c(-0.15, -0.10, -0.30, -0.20),
      v3_unmeasured_confounding = 0.35,
      v3_capture_race_ethnicity = FALSE,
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
    background_cloud,
    allow_int64_keys = FALSE,
    athena_dir = NULL) {
  is_v3 <- as.integer(dgp_version) >= 3L
  if (mode == "coupled") {
    age_dist <- "general_adult"
    age_shift <- 0.0
    latent_shift <- c(0.0, 0.0, 0.0, 0.0, 0.0)
  } else {
    age_dist <- if (is_v3) archetype_def$v3_age_dist else archetype_def$age_dist
    age_shift <- archetype_def$age_shift_years
    latent_shift <- archetype_def$latent_shift
  }

  site_cfg <- archetype_def$site
  if (is_v3) {
    site_cfg$capture_race_ethnicity <- isTRUE(archetype_def$v3_capture_race_ethnicity)
  }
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

  clinical_cfg <- list(
    model = "general_population",
    unmeasured_confounding = if (is_v3 && mode != "coupled") archetype_def$v3_unmeasured_confounding else 0.5,
    negative_control_count = .json_uint(25L, "negative_control_count", allow_zero = TRUE),
    background_cloud_size = .json_uint(background_cloud, "backgroundCloud", allow_zero = TRUE),
    baseline_hazard_multiplier = 1.0,
    chronic_recognition_lag_days = 0.0,
    calendar_shocks = list(),
    overrides = list()
  )
  if (is_v3 && mode != "coupled") {
    clinical_cfg$prescribing_shift <- as.numeric(archetype_def$v3_prescribing_shift)
  }

  list(
    schema_version = .json_uint(1L, "schema_version"),
    dgp_version = .json_uint(dgp_version, "dgpVersion", max_str = "4294967295", allow_zero = FALSE),
    cdm_version = cdm_version,
    seed = .json_uint(seed, "seed", max_str = "18446744073709551615", allow_zero = TRUE),
    chunk_size = .json_uint(8192L, "chunk_size", allow_zero = FALSE),
    allow_int64_keys = isTRUE(allow_int64_keys),
    population = list(
      n = .json_uint(n, "nPerSite", allow_zero = FALSE),
      calendar_start = calendar_start,
      calendar_end = calendar_end,
      age_dist = age_dist,
      female_fraction = 0.51,
      deprivation_std = 1.0,
      age_shift_years = age_shift,
      latent_shift = as.numeric(latent_shift),
      person_id_offset = .json_uint(person_id_offset, "person_id_offset", max_str = "9223372036854775807", allow_zero = TRUE)
    ),
    clinical = clinical_cfg,
    site = site_cfg,
    vocab = if (is.null(athena_dir)) {
      list(tier = "core", path = NULL, content_sha256 = NULL)
    } else {
      list(tier = "athena", path = athena_dir, content_sha256 = NULL)
    }
  )
}

#' Generate a federated multi-site synthetic OMOP CDM network in-process
#'
#' Generates a heterogeneous multi-site synthetic OMOP CDM database network across
#' canonical site archetypes (`"eu_gp"`, `"us_commercial_claims"`,
#' `"us_medicare_claims"`, `"hospital_ehr"`, `"nordic_linked"`) directly in-process
#' via the embedded native Rust engine.
#'
#' In `"independent"` mode, each site receives its own archetype case-mix
#' (`age_dist`, `latent_shift`), observation lens (`staggered_entry_fraction`,
#' `icd_transition_date`, `coding_granularity`, completeness, death capture),
#' order-independent deterministic 64-bit site seed (matching Python
#' `NetworkSimulation`'s FNV-1a 64-bit + SplitMix64 derivation bit-for-bit), and
#' strictly non-overlapping, order-independent `person_id_offset`.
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
#' @param dgpVersion Data generating process reproducibility version (`1`, `2`, or `3`).
#' @param seed Deterministic 64-bit master seed (numeric up to `2^53 - 1`, `bit64::integer64`,
#'   or non-negative base-10 digit string up to `2^64 - 1`).
#' @param calendarStart Study start date (`YYYY-MM-DD`).
#' @param calendarEnd Study end date (`YYYY-MM-DD`).
#' @param backgroundCloud Zipf background concept cloud size.
#' @param athenaDir Optional compiled Tier-1 Athena Parquet directory shared across sites.
#' @param oracle Whether to generate each site's isolated `oracle/` sidecar.
#' @param threads Optional Rayon worker thread count per site.
#' @param initAchillesTables Pre-create lowercase `achilles_*` tables per site.
#' @return An S3 `omopsim_network` object containing `$root_dir`, `$mode`, `$sites`
#'   (named list of `omopsim_dataset`), and `$manifest`.
#' @examples
#' out <- tempfile("omopsim_net_")
#' net <- omopsimNetwork(
#'   outDir = out,
#'   sites = c("eu_gp", "hospital_ehr"),
#'   nPerSite = 25L,
#'   format = "parquet",
#'   threads = 1L
#' )
#' print(net)
#' unlink(out, recursive = TRUE)
#' @export
omopsimNetwork <- function(
    outDir = NULL,
    sites = c("eu_gp", "us_commercial_claims", "us_medicare_claims", "hospital_ehr", "nordic_linked"),
    nPerSite = 1000L,
    mode = c("independent", "coupled"),
    format = c("duckdb", "parquet", "sqlite"),
    cdmVersion = c("5.4", "5.5"),
    dgpVersion = 3L,
    seed = 42L,
    calendarStart = "2016-01-01",
    calendarEnd = "2024-12-31",
    backgroundCloud = 1500L,
    athenaDir = NULL,
    oracle = TRUE,
    threads = NULL,
    initAchillesTables = TRUE) {
  mode <- match.arg(mode)
  format <- match.arg(format)
  cdmVersion <- match.arg(cdmVersion)
  oracle <- .validate_scalar_flag(oracle, "oracle")
  initAchillesTables <- .validate_scalar_flag(initAchillesTables, "initAchillesTables")
  cal_start <- .validate_iso_date(calendarStart, "calendarStart")
  cal_end <- .validate_iso_date(calendarEnd, "calendarEnd")
  if (as.Date(cal_start) >= as.Date(cal_end)) {
    stop("`calendarStart` must precede `calendarEnd`.", call. = FALSE)
  }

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

  if (length(nPerSite) == 1L) {
    n_dec <- .format_uint64(nPerSite, "nPerSite", allow_zero = FALSE)
    site_counts <- rep(n_dec, length(sites))
    names(site_counts) <- sites
  } else if (length(nPerSite) == length(sites)) {
    if (!is.null(names(nPerSite)) && all(sites %in% names(nPerSite))) {
      site_counts <- vapply(
        sites,
        function(s) .format_uint64(nPerSite[[s]], "nPerSite", allow_zero = FALSE),
        character(1)
      )
    } else {
      site_counts <- vapply(
        seq_along(sites),
        function(i) .format_uint64(nPerSite[[i]], "nPerSite", allow_zero = FALSE),
        character(1)
      )
      names(site_counts) <- sites
    }
  } else {
    stop("`nPerSite` must have length 1 or length(sites).", call. = FALSE)
  }
  if (mode == "coupled" && length(unique(site_counts)) > 1L) {
    stop("`mode = 'coupled'` requires an identical patient count across all sites.", call. = FALSE)
  }

  base_seed_dec <- .format_uint64(seed, "seed", max_str = "18446744073709551615", allow_zero = TRUE)
  dgp_ver_dec <- .format_uint64(dgpVersion, "dgpVersion", max_str = "4294967295", allow_zero = FALSE)
  bg_cloud_dec <- .format_uint64(backgroundCloud, "backgroundCloud", allow_zero = TRUE)
  athena_norm <- if (!is.null(athenaDir)) {
    normalizePath(.validate_path_scalar(athenaDir, "athenaDir"), mustWork = TRUE)
  } else {
    NULL
  }

  # Order-independent offsets matching Python `NetworkSimulation.build_simulations()`.
  site_offsets <- character(length(sites))
  names(site_offsets) <- sites
  if (mode == "coupled") {
    site_offsets[] <- "0"
  } else {
    sorted_sites <- sort(sites, method = "radix")
    max_n <- max(as.numeric(site_counts))
    stride <- max(1000000, 10^ceiling(log10(max_n + 1)))
    for (s_idx in seq_along(sorted_sites)) {
      sid <- sorted_sites[[s_idx]]
      site_offsets[[sid]] <- sprintf("%.0f", (s_idx - 1) * stride)
    }
  }

  auto_out_dir <- is.null(outDir)
  if (auto_out_dir) {
    outDir <- tempfile(pattern = "omopsimR_net_")
  } else {
    outDir <- .validate_path_scalar(outDir, "outDir")
  }
  succeeded <- FALSE
  if (auto_out_dir) {
    on.exit(if (!succeeded) unlink(outDir, recursive = TRUE, force = TRUE), add = TRUE)
  }

  dir.create(outDir, recursive = TRUE, showWarnings = FALSE)
  root_norm <- normalizePath(outDir, mustWork = TRUE)

  site_results <- list()
  manifest_sites_json <- list()

  for (sid in sites) {
    arch <- archetypes[[sid]]
    n_site_dec <- site_counts[[sid]]
    site_seed_dec <- if (mode == "coupled") base_seed_dec else .derive_site_seed_u64(base_seed_dec, sid)
    site_offset_dec <- site_offsets[[sid]]
    needs_int64 <- (as.numeric(site_offset_dec) + as.numeric(n_site_dec)) > 2147483647

    siteDir <- file.path(root_norm, sid)
    dir.create(siteDir, recursive = TRUE, showWarnings = FALSE)
    cfgPath <- file.path(siteDir, "study.json")

    spec_obj <- .build_site_spec(
      archetype_def = arch,
      n = n_site_dec,
      seed = site_seed_dec,
      person_id_offset = site_offset_dec,
      mode = mode,
      cdm_version = cdmVersion,
      dgp_version = dgp_ver_dec,
      calendar_start = cal_start,
      calendar_end = cal_end,
      background_cloud = bg_cloud_dec,
      allow_int64_keys = needs_int64,
      athena_dir = athena_norm
    )
    .write_canonical_json(spec_obj, cfgPath)

    ds <- omopsimGenerate(
      outDir = siteDir,
      configPath = cfgPath,
      format = format,
      oracle = oracle,
      threads = threads,
      initAchillesTables = initAchillesTables
    )
    site_results[[sid]] <- ds

    manifest_sites_json[[sid]] <- list(
      site_id = sid,
      archetype = sid,
      dir = sid,
      parquet_dir = file.path(sid, "parquet"),
      oracle_dir = if (isTRUE(oracle)) file.path(sid, "parquet", "oracle") else NULL,
      db_path = if (!is.null(ds$db_path)) file.path(sid, basename(ds$db_path)) else NULL,
      cdm_source_name = arch$site$cdm_source_name,
      persons = .json_uint(ds$persons, "persons"),
      person_id_offset = .json_uint(site_offset_dec, "person_id_offset", max_str = "9223372036854775807"),
      seed = .json_uint(site_seed_dec, "seed", max_str = "18446744073709551615"),
      spec_sha256 = ds$spec_sha256,
      bio_spec_sha256 = ds$bio_spec_sha256
    )
  }

  manifest_json <- list(
    manifest_version = .json_uint(1L, "manifest_version"),
    schema_version = .json_uint(1L, "schema_version"),
    mode = mode,
    population_mode = mode,
    format = format,
    cdm_version = cdmVersion,
    dgp_version = .json_uint(dgp_ver_dec, "dgpVersion", max_str = "4294967295", allow_zero = FALSE),
    seed = .json_uint(base_seed_dec, "seed", max_str = "18446744073709551615"),
    calendar_start = cal_start,
    calendar_end = cal_end,
    oracle_included = isTRUE(oracle),
    root_dir = root_norm,
    superpopulation_params = NULL,
    sites = manifest_sites_json
  )
  manifestPath <- file.path(root_norm, "network_manifest.json")
  .write_canonical_json(manifest_json, manifestPath)

  res <- structure(
    list(
      root_dir = root_norm,
      mode = mode,
      format = format,
      sites = site_results,
      manifest = .unwrap_json_uint(manifest_json),
      manifest_path = normalizePath(manifestPath, mustWork = TRUE)
    ),
    class = "omopsim_network"
  )
  succeeded <- TRUE
  res
}

#' Print an `omopsim_network` summary
#'
#' @param x An `omopsim_network` object returned by [omopsimNetwork()].
#' @param ... Additional arguments (ignored).
#' @return Invisibly returns `x`.
#' @examples
#' out <- tempfile("omopsim_netpr_")
#' net <- omopsimNetwork(
#'   outDir = out,
#'   sites = c("eu_gp", "hospital_ehr"),
#'   nPerSite = 20L,
#'   format = "parquet",
#'   threads = 1L
#' )
#' print(net)
#' unlink(out, recursive = TRUE)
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
