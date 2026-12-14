#' Generate a federated multi-site synthetic OMOP CDM network in-process
#'
#' Generates a heterogeneous multi-site synthetic OMOP CDM database network across
#' canonical site archetypes (`"eu_gp"`, `"us_commercial_claims"`,
#' `"us_medicare_claims"`, `"hospital_ehr"`, `"nordic_linked"`) directly in-process
#' via the embedded native Rust engine.
#'
#' In `"independent"` mode, each site receives its own archetype case-mix,
#' observation lens, order-independent deterministic 64-bit site seed, and
#' non-overlapping `person_id_offset`. In `"coupled"` mode, all sites share the
#' exact same Layer-1 biological population while projecting through distinct
#' Layer-2 site observation lenses.
#'
#' @param outDir Root directory for the generated network (defaults to a temp directory).
#' @param sites Character vector of canonical site archetypes to generate.
#' @param nPerSite Positive integer count of patients per site (or numeric vector
#'   matching `length(sites)` in `"independent"` mode).
#' @param mode Network coupling mode: `"independent"` (default) or `"coupled"`.
#' @param format Output format per site: `"duckdb"` (default) or `"parquet"`.
#' @param cdmVersion Target OMOP CDM version: `"5.4"` or `"5.5"`.
#' @param seed Deterministic 64-bit master seed (numeric up to `2^53 - 1`, `integer64`,
#'   or non-negative base-10 digit string up to `2^64 - 1`).
#' @param calendarStart Study start date (`YYYY-MM-DD`).
#' @param calendarEnd Study end date (`YYYY-MM-DD`).
#' @param backgroundCloud Zipf background concept cloud size.
#' @param athenaDir Optional compiled Tier-1 Athena Parquet directory shared across sites.
#' @param oracle Whether to generate each site's isolated `oracle/` sidecar.
#' @param threads Optional Rayon worker thread count per site.
#' @param effects Optional declarative drug-to-outcome causal effects (`data.frame` or list of
#'   lists with `drug`/`ingredient_concept_id`, `outcome`/`outcome_concept_id`, `hr`/`log_hr`,
#'   and optional `baseline_annual_rate`) applied consistently across all sites.
#' @param negativeControlCount Non-negative integer count of exact-null negative-control
#'   outcomes generated per site (default `25L`).
#' @param misclassification Logical; whether to enable realistic per-archetype Layer-2
#'   coding misclassification (rule-out false positives, reverse miscoding, imperfect
#'   ascertainment; default `FALSE`).
#' @param unmeasuredConfounding Optional non-negative numeric override for Layer-1
#'   unmeasured confounding (`NULL` keeps canonical archetype defaults / `0.5` in coupled mode).
#' @return An S3 `omopsim_network` object containing `$root_dir`, `$mode`, `$format`,
#'   `$sites` (named list of `omopsim_dataset`), `$manifest`, and `$manifest_path`.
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
    format = c("duckdb", "parquet"),
    cdmVersion = c("5.4", "5.5"),
    seed = 42L,
    calendarStart = "2016-01-01",
    calendarEnd = "2024-12-31",
    backgroundCloud = 1500L,
    athenaDir = NULL,
    oracle = TRUE,
    threads = NULL,
    effects = NULL,
    negativeControlCount = 25L,
    misclassification = FALSE,
    unmeasuredConfounding = NULL) {
  mode <- match.arg(mode)
  format <- match.arg(format)
  cdmVersion <- match.arg(cdmVersion)
  oracle <- .validate_scalar_flag(oracle, "oracle")
  misclassification <- .validate_scalar_flag(misclassification, "misclassification")
  nc_int <- .as_pos_int(negativeControlCount, "negativeControlCount", allow_zero = TRUE)
  uc_num <- if (is.null(unmeasuredConfounding)) {
    NULL
  } else {
    if (!is.numeric(unmeasuredConfounding) || length(unmeasuredConfounding) != 1L ||
        !is.finite(unmeasuredConfounding) || unmeasuredConfounding < 0) {
      stop("`unmeasuredConfounding` must be NULL or a finite non-negative numeric scalar.", call. = FALSE)
    }
    as.numeric(unmeasuredConfounding)
  }
  effects_json <- .normalize_effects_json(effects)
  if (!is.character(sites) || length(sites) == 0L || anyNA(sites)) {
    stop("`sites` must be a non-empty character vector of site archetypes.", call. = FALSE)
  }

  counts <- if (length(nPerSite) == 1L) {
    rep(.as_pos_int(nPerSite, "nPerSite"), length(sites))
  } else if (length(nPerSite) == length(sites)) {
    ordered <- if (!is.null(names(nPerSite)) && all(sites %in% names(nPerSite))) nPerSite[sites] else nPerSite
    vapply(seq_along(sites), function(i) .as_pos_int(ordered[[i]], "nPerSite"), integer(1))
  } else {
    stop("`nPerSite` must have length 1 or length(sites).", call. = FALSE)
  }

  seed_str <- .as_int64_str(seed, "seed")
  bg_int <- .as_pos_int(backgroundCloud, "backgroundCloud", allow_zero = TRUE)
  cal_start <- .validate_non_empty_scalar_chr(calendarStart, "calendarStart")
  cal_end <- .validate_non_empty_scalar_chr(calendarEnd, "calendarEnd")
  athena_norm <- if (!is.null(athenaDir)) {
    normalizePath(.validate_path_scalar(athenaDir, "athenaDir"), mustWork = TRUE)
  } else {
    NULL
  }
  threads_int <- if (!is.null(threads)) .as_pos_int(threads, "threads") else NULL

  auto_out_dir <- is.null(outDir)
  outDir <- if (auto_out_dir) tempfile(pattern = "omopsimR_net_") else .validate_path_scalar(outDir, "outDir")
  succeeded <- FALSE
  if (auto_out_dir) {
    on.exit(if (!succeeded) unlink(outDir, recursive = TRUE, force = TRUE), add = TRUE)
  }

  raw <- rust_generate_network(
    root_dir = outDir, sites = sites, counts = counts, mode = mode, format = format,
    cdm_version = cdmVersion, seed_str = seed_str, cal_start = cal_start, cal_end = cal_end,
    bg_cloud = bg_int, athena_dir = athena_norm, write_oracle = oracle, threads = threads_int,
    effects_json = effects_json,
    negative_control_count = nc_int,
    misclassification = misclassification,
    unmeasured_confounding = uc_num
  )

  root_norm <- normalizePath(outDir, mustWork = TRUE)
  site_results <- list()
  for (sid in names(raw$sites)) {
    s <- raw$sites[[sid]]
    site_dir <- normalizePath(file.path(root_norm, sid), mustWork = TRUE)
    pq_dir <- normalizePath(file.path(site_dir, "parquet"), mustWork = TRUE)
    resolved_db <- if (format == "duckdb") {
      omopsimLoadParquetToDuckdb(pq_dir, file.path(site_dir, "omopsim.duckdb"),
                                 materialize = TRUE, includeOracle = oracle, overwrite = TRUE)
    } else {
      NULL
    }
    site_results[[sid]] <- structure(
      list(
        out_dir = site_dir, parquet_dir = pq_dir, db_path = resolved_db, format = format,
        cdm_version = raw$cdm_version, dgp_version = raw$dgp_version,
        spec_sha256 = s$spec_sha256, bio_spec_sha256 = s$bio_spec_sha256,
        persons = s$persons, total_clinical_rows = s$total_clinical_rows,
        cdm_schema = "main", results_schema = "results", oracle_schema = if (oracle) "oracle" else NULL
      ),
      class = "omopsim_dataset"
    )
  }

  res <- structure(
    list(
      root_dir = root_norm,
      mode = raw$mode,
      format = raw$format,
      sites = site_results,
      manifest = raw,
      manifest_path = normalizePath(file.path(root_norm, "network_manifest.json"), mustWork = TRUE)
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
    x$mode, length(x$sites), format(total_persons, big.mark = ","), x$format
  ))
  cat("  root_dir: ", x$root_dir, "\n", sep = "")
  for (sid in names(x$sites)) {
    ds <- x$sites[[sid]]
    cat(sprintf(
      "  - %-22s | %s persons | source=%s | bio=%s...\n",
      sid, format(ds$persons, big.mark = ","),
      x$manifest$sites[[sid]]$cdm_source_name, substr(ds$bio_spec_sha256, 1, 12)
    ))
  }
  invisible(x)
}
