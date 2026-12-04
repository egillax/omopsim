# omopsimR

Zero-Python R interface powered directly by the embedded native Rust `omopsim` engine (via `extendr`) for generating deterministic synthetic Observational Medical Outcomes Partnership (OMOP) Common Data Model (CDM) v5.4 and v5.5 databases in DuckDB and Parquet with an isolated biological and counterfactual oracle schema.

## Installation

### From a GitHub Release source tarball (recommended; offline vendored Rust crates)

Requires a Rust toolchain (`rustc >= 1.85.0` and `cargo`).

```r
install.packages(
  "https://github.com/egillax/omopsim/releases/latest/download/omopsimR_0.1.0.tar.gz",
  repos = NULL,
  type = "source"
)
```

### From a local monorepo checkout

```bash
git clone https://github.com/egillax/omopsim.git
cd omopsim
NOT_CRAN=true R CMD INSTALL --no-multiarch r/omopsimR
```

## Quick Start

```r
library(omopsimR)

# Verify embedded native Rust engine
omopsimInfo()

# Generate a 1,000-patient synthetic OMOP CDM v5.4 DuckDB database
ds <- omopsimGenerate(n = 1000L, site = "gp", seed = 42L, format = "duckdb")
print(ds)

# Connect with OHDSI HADES (DatabaseConnector)
hades <- omopsimConnectionDetails(ds)

# Or wrap directly with DARWIN EU (CDMConnector)
con <- DBI::dbConnect(duckdb::duckdb(dbdir = ds$db_path))
cdm <- CDMConnector::cdmFromCon(con, cdmSchema = "main", writeSchema = "results")

# Evaluate analytical ground-truth hazard ratio, individual risks, and marginal causal effects
omopsimTrueHr(ds, outcome = "gi_bleed", treat1 = "celecoxib", treat0 = "non_selective_nsaid")

cohort <- data.frame(person_id = 1:50, cohort_start_date = as.Date("2018-01-01"))
risk <- omopsimEvaluateOracleRisk(ds, cohort, outcome = "gi_bleed", horizonDays = 365)
me <- omopsimMarginalEffect(
  ds, cohort,
  outcome = "gi_bleed",
  treat1 = "celecoxib",
  treat0 = "non_selective_nsaid",
  horizonDays = 365
)
```

See the full documentation at <https://egillax.github.io/omopsim/docs.html>.
