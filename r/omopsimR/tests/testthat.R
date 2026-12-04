library(testthat)
library(omopsimR)

if (!nzchar(Sys.getenv("RAYON_NUM_THREADS", unset = ""))) {
  Sys.setenv(RAYON_NUM_THREADS = "2")
}

test_check("omopsimR")
