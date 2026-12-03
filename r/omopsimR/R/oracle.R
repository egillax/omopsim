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

  if (nrow(cohort) == 0L) {
    return(data.frame(
      person_id = character(0),
      cohort_start_date = character(0),
      stringsAsFactors = FALSE
    ))
  }

  if (anyNA(raw_pid)) {
    stop("`cohort` person_id/subject_id column cannot contain NA values.", call. = FALSE)
  }
  if (anyNA(raw_date)) {
    stop("`cohort` cohort_start_date/index_date column cannot contain NA values.", call. = FALSE)
  }

  if (inherits(raw_pid, "integer64")) {
    pid_str <- as.character(raw_pid)
  } else if (is.integer(raw_pid)) {
    pid_str <- as.character(raw_pid)
  } else if (is.numeric(raw_pid)) {
    if (any(!is.finite(raw_pid)) || any(raw_pid != floor(raw_pid))) {
      stop("`cohort` person_id/subject_id column must contain integer values.", call. = FALSE)
    }
    pid_str <- sprintf("%.0f", as.numeric(raw_pid))
  } else if (is.character(raw_pid) || is.factor(raw_pid)) {
    pid_str <- trimws(as.character(raw_pid))
    if (any(!grepl("^-?[0-9]+$", pid_str))) {
      stop("`cohort` person_id/subject_id column must contain integer values.", call. = FALSE)
    }
  } else {
    stop("`cohort` person_id/subject_id column must be integer, numeric, or integer string.", call. = FALSE)
  }

  if (inherits(raw_date, "Date")) {
    date_str <- format(raw_date, "%Y-%m-%d")
  } else if (inherits(raw_date, "POSIXt")) {
    date_str <- format(as.Date(raw_date), "%Y-%m-%d")
  } else if (is.character(raw_date) || is.factor(raw_date)) {
    d_chr <- trimws(as.character(raw_date))
    parsed <- as.Date(d_chr, format = "%Y-%m-%d")
    if (anyNA(parsed) || any(format(parsed, "%Y-%m-%d") != d_chr)) {
      stop("`cohort` cohort_start_date/index_date character values must be valid ISO 'YYYY-MM-DD' dates.", call. = FALSE)
    }
    date_str <- format(parsed, "%Y-%m-%d")
  } else {
    stop("`cohort` cohort_start_date/index_date column must be a Date or ISO 'YYYY-MM-DD' character vector.", call. = FALSE)
  }

  data.frame(
    person_id = pid_str,
    cohort_start_date = date_str,
    stringsAsFactors = FALSE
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
#' @param x An `omopsim_dataset` returned by `omopsimGenerate()`, or a character
#'   path to an `oracle/` directory or dataset root containing `oracle/`.
#' @param cohort A `data.frame` containing `person_id` (or `subject_id`) and
#'   `cohort_start_date` (or `index_date`) as `Date` or ISO `YYYY-MM-DD` strings.
#' @param outcome Target outcome name or standard OMOP `concept_id`
#'   (e.g., `"gi_bleed"`, `"stroke"`, `"ami"`, `"death"`, `"negative_control:0"`,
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
  cohort_df <- .format_cohort_for_cli(cohort)

  if (is.numeric(outcome) && length(outcome) == 1L && is.finite(outcome) && outcome == floor(outcome) && outcome > 0) {
    outcome_str <- sprintf("%.0f", as.numeric(outcome))
  } else if (is.character(outcome) && length(outcome) == 1L && !is.na(outcome) && nzchar(trimws(outcome))) {
    outcome_str <- trimws(outcome)
  } else {
    stop("`outcome` must be a non-empty character string or positive integer concept_id.", call. = FALSE)
  }

  if (!is.numeric(horizonDays) || length(horizonDays) != 1L || !is.finite(horizonDays) || horizonDays <= 0) {
    stop("`horizonDays` must be a finite positive numeric scalar.", call. = FALSE)
  }
  if (!is.character(intervention) || length(intervention) != 1L || is.na(intervention) || !nzchar(trimws(intervention))) {
    stop("`intervention` must be a non-empty character scalar.", call. = FALSE)
  }
  if (!is.null(peerIntervention)) {
    if (!is.character(peerIntervention) || length(peerIntervention) != 1L || is.na(peerIntervention) || !nzchar(trimws(peerIntervention))) {
      stop("`peerIntervention` must be NULL or a non-empty character scalar.", call. = FALSE)
    }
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
    "--intervention", trimws(intervention),
    "--out", out_csv
  )
  if (!is.null(peerIntervention)) {
    args <- c(args, "--peer-intervention", trimws(peerIntervention))
  }

  out <- suppressWarnings(system2(bin, args = args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    stop("omopsim-cli oracle failed:\n", paste(out, collapse = "\n"), call. = FALSE)
  }
  if (!file.exists(out_csv)) {
    stop("omopsim-cli oracle completed without writing output file: ", out_csv, call. = FALSE)
  }

  res <- utils::read.csv(out_csv, stringsAsFactors = FALSE)
  if (nrow(res) == 0L) {
    res$person_id <- integer(0)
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
