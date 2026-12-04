\name{omopsimTrueHr}
\alias{omopsimTrueHr}
\title{Evaluate exact closed-form structural hazard ratio (`true_hr`) in-process}
\usage{
omopsimTrueHr(x, outcome, treat1, treat0)
}
\arguments{
\item{x}{An \code{omopsim_dataset} returned by \code{omopsimGenerate()}, or a path to an
\code{oracle/} directory or dataset root.}

\item{outcome}{Target outcome name or standard OMOP \code{concept_id}.}

\item{treat1}{Target intervention string (e.g., \code{"celecoxib"}, \code{"doac"}).}

\item{treat0}{Comparator intervention string (e.g., \code{"non_selective_nsaid"}, \code{"warfarin"}).}
}
\value{
Numeric scalar structural hazard ratio.
}
\description{
Calls the embedded native Rust oracle engine directly to return the exact
constant structural hazard ratio comparing sustained intervention \code{treat1}
versus \code{treat0} for \code{outcome}.
}
