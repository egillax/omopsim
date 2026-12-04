\name{omopsimMarginalEffect}
\alias{omopsimMarginalEffect}
\title{Evaluate cohort marginal causal effects in-process via native Rust}
\usage{
omopsimMarginalEffect(x, cohort, outcome, treat1, treat0, horizonDays = 365)
}
\arguments{
\item{x}{An \code{omopsim_dataset} returned by \code{omopsimGenerate()}, or a path to an
\code{oracle/} directory or dataset root.}

\item{cohort}{A \code{data.frame} containing \code{person_id}/\code{subject_id} and
\code{cohort_start_date}/\code{index_date}.}

\item{outcome}{Target outcome name or standard OMOP \code{concept_id}.}

\item{treat1}{Target intervention string (e.g., \code{"celecoxib"}).}

\item{treat0}{Comparator intervention string (e.g., \code{"non_selective_nsaid"}).}

\item{horizonDays}{Positive numeric forward horizon in days (default \code{365}).}
}
\value{
Named list of marginal causal effect summaries (\code{marginal_rd}, \code{marginal_rr},
\code{rmst_diff}, \code{pseudo_true_marginal_cox_hr}, etc.).
}
\description{
Computes counterfactual cohort-level marginal causal effects directly in-process
via the embedded native Rust engine.
}
