.resolve_oracle_dir <- function(x) {
  candidates <- character(0)
  if (inherits(x, "omopsim_dataset")) {
    if (!is.null(x$oracle_dir) && is.character(x$oracle_dir) && length(x$oracle_dir) == 1L && nzchar(x$oracle_dir)) {
      candidates <- c(candidates, x$oracle_dir, file.path(x$oracle_dir, "oracle"))
    }
    if (!is.null(x$parquet_dir) && is.character(x$parquet_dir) && length(x$parquet_dir) == 1L && nzchar(x$parquet_dir)) {
      candidates <- c(candidates, file.path(x$parquet_dir, "oracle"), x$parquet_dir)
    }
    if (!is.null(x$out_dir) && is.character(x$out_dir) && length(x$out_dir) == 1L && nzchar(x$out_dir)) {
      candidates <- c(
        candidates,
        file.path(x$out_dir, "oracle"),
        file.path(x$out_dir, "parquet", "oracle")
      )
    }
  } else if (is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)) {
    candidates <- c(
      x,
      file.path(x, "oracle"),
      file.path(x, "parquet", "oracle")
    )
  } else {
    stop(
      "Expected an `omopsim_dataset` object or a character path to an `oracle/` directory or dataset root.",
      call. = FALSE
    )
  }

  for (cand in unique(candidates)) {
    if (dir.exists(cand) && file.exists(file.path(cand, "oracle_metadata.parquet"))) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  stop(
    "Could not locate `oracle_metadata.parquet` under the supplied `omopsim` dataset/path. ",
    "Ensure the dataset was generated with `oracle = TRUE`.",
    call. = FALSE
  )
}

.signed_dec_fits <- function(s_vec, max_pos_str, max_neg_abs_str) {
  if (length(s_vec) == 0L) {
    return(TRUE)
  }
  for (s in s_vec) {
    if (is.na(s) || !grepl("^-?[0-9]+$", s)) {
      return(FALSE)
    }
    if (startsWith(s, "-")) {
      mag <- sub("^0+([0-9])", "\\1", substr(s, 2L, nchar(s)))
      if (!.dec_str_le(mag, max_neg_abs_str)) {
        return(FALSE)
      }
    } else {
      mag <- sub("^0+([0-9])", "\\1", s)
      if (!.dec_str_le(mag, max_pos_str)) {
        return(FALSE)
      }
    }
  }
  TRUE
}

.restore_oracle_person_id <- function(pid_chr, pid_kind) {
  pid_chr <- trimws(as.character(pid_chr))
  if (identical(pid_kind, "integer64")) {
    if (requireNamespace("bit64", quietly = TRUE)) {
      return(bit64::as.integer64(pid_chr))
    }
    return(pid_chr)
  }
  if (identical(pid_kind, "character")) {
    return(pid_chr)
  }
  if (length(pid_chr) == 0L) {
    return(integer(0))
  }
  if (.signed_dec_fits(pid_chr, "2147483647", "2147483647")) {
    return(as.integer(pid_chr))
  }
  if (.signed_dec_fits(pid_chr, "9007199254740991", "9007199254740991")) {
    return(as.numeric(pid_chr))
  }
  pid_chr
}

.format_cohort_for_cli <- function(cohort) {
  if (!is.data.frame(cohort)) {
    stop("`cohort` must be a data.frame with `person_id`/`subject_id` and `cohort_start_date`/`index_date`.", call. = FALSE)
  }

  col_names_low <- tolower(names(cohort))
  pid_pos <- match(c("person_id", "subject_id"), col_names_low)
  pid_pos <- pid_pos[!is.na(pid_pos)]
  if (length(pid_pos) == 0L) {
    stop("`cohort` must contain a `person_id` or `subject_id` column.", call. = FALSE)
  }
  date_pos <- match(c("cohort_start_date", "index_date"), col_names_low)
  date_pos <- date_pos[!is.na(date_pos)]
  if (length(date_pos) == 0L) {
    stop("`cohort` must contain a `cohort_start_date` or `index_date` column.", call. = FALSE)
  }

  raw_pid <- cohort[[pid_pos[1L]]]
  raw_date <- cohort[[date_pos[1L]]]

  pid_kind <- if (inherits(raw_pid, "integer64")) {
    "integer64"
  } else if (is.integer(raw_pid)) {
    "integer"
  } else if (is.numeric(raw_pid)) {
    "numeric"
  } else if (is.character(raw_pid) || is.factor(raw_pid)) {
    "character"
  } else {
    stop("`cohort` person_id/subject_id column must be integer, numeric, integer64, or integer string.", call. = FALSE)
  }

  if (nrow(cohort) == 0L) {
    return(list(
      df = data.frame(
        person_id = character(0),
        cohort_start_date = character(0),
        stringsAsFactors = FALSE
      ),
      pid_kind = pid_kind
    ))
  }

  if (anyNA(raw_pid)) {
    stop("`cohort` person_id/subject_id column cannot contain NA values.", call. = FALSE)
  }
  if (anyNA(raw_date)) {
    stop("`cohort` cohort_start_date/index_date column cannot contain NA values.", call. = FALSE)
  }

  if (pid_kind == "integer64") {
    if (!requireNamespace("bit64", quietly = TRUE)) {
      stop("Package `bit64` is required to format integer64 `person_id` values.", call. = FALSE)
    }
    pid_str <- as.character(raw_pid)
  } else if (pid_kind == "integer") {
    pid_str <- as.character(raw_pid)
  } else if (pid_kind == "numeric") {
    if (any(!is.finite(raw_pid)) || any(raw_pid != floor(raw_pid))) {
      stop("`cohort` person_id/subject_id column must contain integer values.", call. = FALSE)
    }
    if (any(abs(raw_pid) > 9007199254740991)) {
      stop(
        "`cohort` numeric person_id values exceed exact IEEE-754 double precision (2^53 - 1); ",
        "pass `person_id` as character or bit64::integer64 instead.",
        call. = FALSE
      )
    }
    pid_str <- sprintf("%.0f", as.numeric(raw_pid))
  } else {
    pid_str <- trimws(as.character(raw_pid))
    if (any(!grepl("^-?[0-9]+$", pid_str))) {
      stop("`cohort` person_id/subject_id column must contain integer values.", call. = FALSE)
    }
    if (!.signed_dec_fits(pid_str, "9223372036854775807", "9223372036854775808")) {
      stop("`cohort` person_id/subject_id values exceed signed 64-bit integer range.", call. = FALSE)
    }
  }

  if (inherits(raw_date, "Date")) {
    date_str <- format(raw_date, "%Y-%m-%d")
  } else if (inherits(raw_date, "POSIXt")) {
    # Format directly to preserve the POSIXt timezone rather than shifting via UTC as.Date().
    date_str <- format(raw_date, "%Y-%m-%d")
  } else if (is.character(raw_date) || is.factor(raw_date)) {
    d_chr <- trimws(as.character(raw_date))
    parsed <- as.Date(d_chr, format = "%Y-%m-%d")
    if (anyNA(parsed) || any(format(parsed, "%Y-%m-%d") != d_chr)) {
      stop("`cohort` cohort_start_date/index_date character values must be valid ISO 'YYYY-MM-DD' dates.", call. = FALSE)
    }
    date_str <- format(parsed, "%Y-%m-%d")
  } else {
    stop("`cohort` cohort_start_date/index_date column must be a Date, POSIXt, or ISO 'YYYY-MM-DD' character vector.", call. = FALSE)
  }

  list(
    df = data.frame(
      person_id = pid_str,
      cohort_start_date = date_str,
      stringsAsFactors = FALSE
    ),
    pid_kind = pid_kind
  )
}

#' Evaluate exact forward-conditioned analytical oracle risk with zero Python dependencies
#'
#' Invokes the standalone Rust `omopsim-cli oracle` evaluator directly against an
#' `oracle/` Parquet directory to compute exact cause-specific cumulative incidence
#' (`true_risk`), Monte Carlo standard error (`true_risk_se`), event-free survival
#' (`true_survival`), competing mortality risk (`true_competing_death_risk`), and
#' annual hazard (`true_annual_hazard`) conditioned strictly on history
#' `<= cohort_start_date`.
#'
#' Preserves timezone-local calendar dates for `POSIXt` inputs and lossless 64-bit
#' `person_id` precision (returning `integer` when numeric/integer inputs fit in
#' 32-bit integers, `bit64::integer64` for `integer64` inputs, and exact `character`
#' for `character` inputs or values exceeding `2^53 - 1`).
#'
#' @param x An `omopsim_dataset` returned by `omopsimGenerate()`, or a character
#'   path to an `oracle/` directory or dataset root containing `oracle/`.
#' @param cohort A `data.frame` containing `person_id` (or `subject_id`) and
#'   `cohort_start_date` (or `index_date`) as `Date`, `POSIXt`, or ISO `YYYY-MM-DD` strings.
#' @param outcome Target outcome name or standard OMOP `concept_id`
#'   (e.g., `"gi_bleed"`, `"stroke"`, `"ami"`, `"chf"`, `"ckd"`, `"dementia"`,
#'   `"sepsis"`, `"nausea"`, `"death"`, `"negative_control:0"`,
#'   or `"custom_tco:<name>"`).
#' @param horizonDays Positive numeric forward prediction horizon in days (default `365`).
#' @param intervention `"observed"` (default) or a sustained counterfactual
#'   intervention (e.g., `"celecoxib"`, `"non_selective_nsaid"`, `"no_nsaid"`,
#'   `"doac"`, `"warfarin"`, `"no_anticoag"`, `"omeprazole"`, `"no_ppi"`,
#'   `"custom_target"`, `"custom_comparator"`, or `"none"`).
#' @param peerIntervention Optional peer intervention string used to disambiguate
#'   `intervention = "none"`.
#' @param cliPath Optional explicit path to the `omopsim-cli` executable.
#' @return A `data.frame` with columns `person_id`, `cohort_start_date` (`Date`),
#'   `true_risk`, `true_risk_se`, `true_survival`, `true_competing_death_risk`,
#'   and `true_annual_hazard`.
#' @export
omopsimEvaluateOracleRisk <- function(
    x,
    cohort,
    outcome,
    horizonDays = 365,
    intervention = "observed",
    peerIntervention = NULL,
    cliPath = NULL) {
  oracle_dir <- .resolve_oracle_dir(x)
  formatted <- .format_cohort_for_cli(cohort)
  cohort_df <- formatted$df

  if (inherits(outcome, "integer64") && length(outcome) == 1L && !is.na(outcome)) {
    outcome_str <- .format_uint64(outcome, "outcome", max_str = "9223372036854775807", allow_zero = FALSE)
  } else if (is.numeric(outcome) && length(outcome) == 1L && is.finite(outcome) && outcome == floor(outcome) && outcome > 0) {
    outcome_str <- .format_uint64(outcome, "outcome", max_str = "9223372036854775807", allow_zero = FALSE)
  } else if (is.character(outcome) && length(outcome) == 1L && !is.na(outcome) && nzchar(trimws(outcome))) {
    outcome_str <- trimws(outcome)
  } else {
    stop("`outcome` must be a non-empty character string or positive integer concept_id.", call. = FALSE)
  }

  if (!is.numeric(horizonDays) || length(horizonDays) != 1L || !is.finite(horizonDays) || horizonDays <= 0) {
    stop("`horizonDays` must be a finite positive numeric scalar.", call. = FALSE)
  }
  intervention_str <- .validate_non_empty_scalar_chr(intervention, "intervention")
  peer_str <- NULL
  if (!is.null(peerIntervention)) {
    peer_str <- .validate_non_empty_scalar_chr(peerIntervention, "peerIntervention")
  }

  if (is.null(cliPath)) {
    start_days <- if (nrow(cohort_df) == 0L) {
      integer(0)
    } else {
      as.integer(as.Date(cohort_df$cohort_start_date, format = "%Y-%m-%d"))
    }
    raw <- rust_evaluate_oracle_risk(
      oracle_dir = oracle_dir,
      person_ids = cohort_df$person_id,
      start_days = start_days,
      outcome = outcome_str,
      horizon_days = as.numeric(horizonDays),
      intervention = intervention_str,
      peer_intervention = peer_str
    )
    res <- data.frame(
      person_id = .restore_oracle_person_id(raw$person_id, formatted$pid_kind),
      cohort_start_date = as.Date(raw$start_day, origin = "1970-01-01"),
      true_risk = as.numeric(raw$true_risk),
      true_risk_se = as.numeric(raw$true_risk_se),
      true_survival = as.numeric(raw$true_survival),
      true_competing_death_risk = as.numeric(raw$true_competing_death_risk),
      true_annual_hazard = as.numeric(raw$true_annual_hazard),
      stringsAsFactors = FALSE
    )
    return(res)
  }

  in_csv <- tempfile(pattern = "omopsim_cohort_", fileext = ".csv")
  out_csv <- tempfile(pattern = "omopsim_oracle_", fileext = ".csv")
  on.exit(unlink(c(in_csv, out_csv), force = TRUE), add = TRUE)

  utils::write.csv(cohort_df, file = in_csv, row.names = FALSE, quote = FALSE)

  bin <- omopsimCliPath(cliPath)
  args <- c(
    "oracle",
    "--oracle-dir", oracle_dir,
    "--cohort", in_csv,
    "--outcome", outcome_str,
    "--horizon", format(as.numeric(horizonDays), scientific = FALSE, digits = 15, trim = TRUE),
    "--intervention", intervention_str,
    "--out", out_csv
  )
  if (!is.null(peer_str)) {
    args <- c(args, "--peer-intervention", peer_str)
  }

  .run_omopsim_cli(bin, args = args, action = "oracle")
  if (!file.exists(out_csv)) {
    stop("omopsim-cli oracle completed without writing output file: ", out_csv, call. = FALSE)
  }

  col_classes <- c(
    person_id = "character",
    cohort_start_date = "character",
    true_risk = "numeric",
    true_risk_se = "numeric",
    true_survival = "numeric",
    true_competing_death_risk = "numeric",
    true_annual_hazard = "numeric"
  )
  res <- utils::read.csv(out_csv, colClasses = col_classes, stringsAsFactors = FALSE)
  res$person_id <- .restore_oracle_person_id(res$person_id, formatted$pid_kind)
  if (nrow(res) == 0L) {
    res$cohort_start_date <- as.Date(character(0))
    for (col in c(
      "true_risk",
      "true_risk_se",
      "true_survival",
      "true_competing_death_risk",
      "true_annual_hazard"
    )) {
      res[[col]] <- numeric(0)
    }
  } else {
    res$cohort_start_date <- as.Date(res$cohort_start_date, format = "%Y-%m-%d")
  }
  res
}

#' Evaluate exact closed-form structural hazard ratio (`true_hr`) in-process
#'
#' Calls the embedded native Rust oracle engine directly to return the exact
#' constant structural hazard ratio comparing sustained intervention `treat1`
#' versus `treat0` for `outcome`. Errors loudly if non-proportional hazards or
#' heterogeneous treatment effects are enabled for that pathway.
#'
#' @param x An `omopsim_dataset` returned by `omopsimGenerate()`, or a path to an
#'   `oracle/` directory or dataset root.
#' @param outcome Target outcome name or standard OMOP `concept_id`.
#' @param treat1 Target intervention string (e.g., `"celecoxib"`, `"doac"`).
#' @param treat0 Comparator intervention string (e.g., `"non_selective_nsaid"`, `"warfarin"`).
#' @return Numeric scalar structural hazard ratio.
#' @export
omopsimTrueHr <- function(x, outcome, treat1, treat0) {
  oracle_dir <- .resolve_oracle_dir(x)
  if (inherits(outcome, "integer64") && length(outcome) == 1L && !is.na(outcome)) {
    outcome_str <- .format_uint64(outcome, "outcome", max_str = "9223372036854775807", allow_zero = FALSE)
  } else if (is.numeric(outcome) && length(outcome) == 1L && is.finite(outcome) && outcome == floor(outcome) && outcome > 0) {
    outcome_str <- .format_uint64(outcome, "outcome", max_str = "9223372036854775807", allow_zero = FALSE)
  } else if (is.character(outcome) && length(outcome) == 1L && !is.na(outcome) && nzchar(trimws(outcome))) {
    outcome_str <- trimws(outcome)
  } else {
    stop("`outcome` must be a non-empty character string or positive integer concept_id.", call. = FALSE)
  }
  t1 <- .validate_non_empty_scalar_chr(treat1, "treat1")
  t0 <- .validate_non_empty_scalar_chr(treat0, "treat0")
  rust_true_hr(oracle_dir = oracle_dir, outcome = outcome_str, treat_1 = t1, treat_0 = t0)
}

#' Evaluate cohort marginal causal effects in-process via native Rust
#'
#' Computes counterfactual cohort-level marginal risk difference (`marginal_rd`),
#' risk ratio (`marginal_rr`), restricted mean survival time difference (`rmst_diff`),
#' and pseudo-true marginal Cox hazard ratio directly in-process via `extendr`.
#'
#' @param x An `omopsim_dataset` returned by `omopsimGenerate()`, or a path to an
#'   `oracle/` directory or dataset root.
#' @param cohort A `data.frame` containing `person_id`/`subject_id` and
#'   `cohort_start_date`/`index_date`.
#' @param outcome Target outcome name or standard OMOP `concept_id`.
#' @param treat1 Target intervention string (e.g., `"celecoxib"`).
#' @param treat0 Comparator intervention string (e.g., `"non_selective_nsaid"`).
#' @param horizonDays Positive numeric forward horizon in days (default `365`).
#' @return Named list of marginal causal effect summaries.
#' @export
omopsimMarginalEffect <- function(x, cohort, outcome, treat1, treat0, horizonDays = 365) {
  oracle_dir <- .resolve_oracle_dir(x)
  formatted <- .format_cohort_for_cli(cohort)
  cohort_df <- formatted$df
  if (inherits(outcome, "integer64") && length(outcome) == 1L && !is.na(outcome)) {
    outcome_str <- .format_uint64(outcome, "outcome", max_str = "9223372036854775807", allow_zero = FALSE)
  } else if (is.numeric(outcome) && length(outcome) == 1L && is.finite(outcome) && outcome == floor(outcome) && outcome > 0) {
    outcome_str <- .format_uint64(outcome, "outcome", max_str = "9223372036854775807", allow_zero = FALSE)
  } else if (is.character(outcome) && length(outcome) == 1L && !is.na(outcome) && nzchar(trimws(outcome))) {
    outcome_str <- trimws(outcome)
  } else {
    stop("`outcome` must be a non-empty character string or positive integer concept_id.", call. = FALSE)
  }
  if (!is.numeric(horizonDays) || length(horizonDays) != 1L || !is.finite(horizonDays) || horizonDays <= 0) {
    stop("`horizonDays` must be a finite positive numeric scalar.", call. = FALSE)
  }
  t1 <- .validate_non_empty_scalar_chr(treat1, "treat1")
  t0 <- .validate_non_empty_scalar_chr(treat0, "treat0")
  start_days <- if (nrow(cohort_df) == 0L) {
    integer(0)
  } else {
    as.integer(as.Date(cohort_df$cohort_start_date, format = "%Y-%m-%d"))
  }
  rust_marginal_effect(
    oracle_dir = oracle_dir,
    person_ids = cohort_df$person_id,
    start_days = start_days,
    outcome = outcome_str,
    treat_1 = t1,
    treat_0 = t0,
    horizon_days = as.numeric(horizonDays)
  )
}
