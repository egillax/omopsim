"""Computable phenotype evaluation benchmark suite against Layer-1 biological truth.

Evaluates broad vs specific chronic (T2DM) and acute (AMI) computable phenotypes on an
EHR site with realistic Layer-2 coding misclassification and 60-day chronic recognition
lag using ``OracleHandle.evaluate_phenotype()`` across ``person_prevalent``,
``person_incident``, and ``episode`` modes.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import omopsim as osim
from benchmarks._common import (
    PINNED_DGP_VERSION,
    SeedMetric,
    SuiteSummary,
    normalize_seeds,
    summarize_seed_metrics,
)
from omopsim.oracle import PhenotypeMetrics

_T2DM_CID: int = 201_826
_AMI_CID: int = 312_327

__all__ = ["run_phenotype_bench"]


def _opt_float(value: float | None) -> float:
    return float("nan") if value is None else float(value)


def _record_pheno_metrics(
    metrics: dict[str, float],
    meta: dict[str, Any],
    *,
    prefix: str,
    overall: PhenotypeMetrics,
    include_specificity: bool,
) -> None:
    metrics[f"{prefix}_sensitivity"] = _opt_float(overall.sensitivity)
    if include_specificity:
        metrics[f"{prefix}_specificity"] = _opt_float(overall.specificity)
    metrics[f"{prefix}_ppv"] = _opt_float(overall.ppv)
    metrics[f"{prefix}_f1"] = _opt_float(overall.f1)
    metrics[f"{prefix}_median_onset_lag_days"] = _opt_float(overall.lag.p50)
    metrics[f"{prefix}_unobserved_true_cases"] = float(overall.unobserved_true_cases)

    meta[f"{prefix}_tp"] = overall.tp
    meta[f"{prefix}_fp"] = overall.fp
    meta[f"{prefix}_fn"] = overall.fn


def _run_single_seed(
    seed: int,
    n: int,
    *,
    chronic_recognition_lag_days: float,
    incident_calendar: tuple[str, str],
) -> SeedMetric:
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(
            chronic_recognition_lag_days=chronic_recognition_lag_days,
        ),
        site=osim.SiteProfile.preset("ehr").with_misclassification(
            osim.MisclassificationProfile.realistic("ehr")
        ),
        dgp_version=PINNED_DGP_VERSION,
        seed=seed,
    )

    metrics: dict[str, float] = {}
    meta: dict[str, Any] = {}

    with sim.generate(oracle=True) as run:
        assert run.oracle is not None
        dgp_ver = run.oracle.dgp_version()
        fingerprint = run.fingerprint
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            # T2DM computable phenotypes: broad (>=1 code) vs specific (>=2 codes >=30d apart)
            t2dm_broad = con.sql(
                f"""
                SELECT
                    person_id,
                    MIN(condition_start_date) AS cohort_start_date
                FROM condition_occurrence
                WHERE condition_concept_id = {_T2DM_CID}
                GROUP BY person_id
                """
            ).to_arrow_table()
            t2dm_specific = con.sql(
                f"""
                SELECT
                    person_id,
                    MIN(condition_start_date) AS cohort_start_date
                FROM condition_occurrence
                WHERE condition_concept_id = {_T2DM_CID}
                GROUP BY person_id
                HAVING COUNT(*) >= 2
                   AND DATE_DIFF('day', MIN(condition_start_date), MAX(condition_start_date)) >= 30
                """
            ).to_arrow_table()

            # Acute AMI phenotypes: any visit vs inpatient/ER-to-inpatient visit
            ami_any = con.sql(
                f"""
                SELECT
                    person_id,
                    condition_start_date AS cohort_start_date
                FROM condition_occurrence
                WHERE condition_concept_id = {_AMI_CID}
                """
            ).to_arrow_table()
            ami_inpatient = con.sql(
                f"""
                SELECT
                    c.person_id,
                    c.condition_start_date AS cohort_start_date
                FROM condition_occurrence c
                JOIN visit_occurrence v ON v.visit_occurrence_id = c.visit_occurrence_id
                WHERE c.condition_concept_id = {_AMI_CID}
                  AND v.visit_concept_id IN (9201, 262)
                """
            ).to_arrow_table()
        finally:
            con.close()

        # T2DM person_prevalent
        rep_t2dm_broad_prev = run.oracle.evaluate_phenotype(
            t2dm_broad, "t2dm", mode="person_prevalent", bootstrap_samples=0, seed=seed
        )
        rep_t2dm_spec_prev = run.oracle.evaluate_phenotype(
            t2dm_specific, "t2dm", mode="person_prevalent", bootstrap_samples=0, seed=seed
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="t2dm_broad_prevalent",
            overall=rep_t2dm_broad_prev.overall,
            include_specificity=True,
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="t2dm_specific_prevalent",
            overall=rep_t2dm_spec_prev.overall,
            include_specificity=True,
        )

        # T2DM person_incident (tolerant to 60-day chronic recognition lag)
        rep_t2dm_broad_inc = run.oracle.evaluate_phenotype(
            t2dm_broad,
            "t2dm",
            mode="person_incident",
            calendar=incident_calendar,
            index_window_days=(-30, 180),
            bootstrap_samples=0,
            seed=seed,
        )
        rep_t2dm_spec_inc = run.oracle.evaluate_phenotype(
            t2dm_specific,
            "t2dm",
            mode="person_incident",
            calendar=incident_calendar,
            index_window_days=(-30, 180),
            bootstrap_samples=0,
            seed=seed,
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="t2dm_broad_incident",
            overall=rep_t2dm_broad_inc.overall,
            include_specificity=True,
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="t2dm_specific_incident",
            overall=rep_t2dm_spec_inc.overall,
            include_specificity=True,
        )

        # AMI person_prevalent & episode modes
        rep_ami_any_prev = run.oracle.evaluate_phenotype(
            ami_any, "ami", mode="person_prevalent", bootstrap_samples=0, seed=seed
        )
        rep_ami_ip_prev = run.oracle.evaluate_phenotype(
            ami_inpatient, "ami", mode="person_prevalent", bootstrap_samples=0, seed=seed
        )
        rep_ami_any_ep = run.oracle.evaluate_phenotype(
            ami_any,
            "ami",
            mode="episode",
            index_window_days=(-30, 90),
            bootstrap_samples=0,
            seed=seed,
        )
        rep_ami_ip_ep = run.oracle.evaluate_phenotype(
            ami_inpatient,
            "ami",
            mode="episode",
            index_window_days=(-30, 90),
            bootstrap_samples=0,
            seed=seed,
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="ami_any_prevalent",
            overall=rep_ami_any_prev.overall,
            include_specificity=True,
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="ami_inpatient_prevalent",
            overall=rep_ami_ip_prev.overall,
            include_specificity=True,
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="ami_any_episode",
            overall=rep_ami_any_ep.overall,
            include_specificity=False,
        )
        _record_pheno_metrics(
            metrics,
            meta,
            prefix="ami_inpatient_episode",
            overall=rep_ami_ip_ep.overall,
            include_specificity=False,
        )

    return SeedMetric(
        seed=seed,
        n=n,
        fingerprint=fingerprint,
        dgp_version=dgp_ver,
        metrics=metrics,
        metadata=meta,
    )


def run_phenotype_bench(
    seeds: Sequence[int] = (1, 2, 3),
    n: int = 3_000,
    *,
    chronic_recognition_lag_days: float = 60.0,
    incident_calendar: tuple[str, str] = ("2018-01-01", "2023-12-31"),
) -> SuiteSummary:
    """Run the computable phenotype validation benchmark suite across repeated seeds.

    Args:
        seeds: Non-empty sequence of deterministic simulation seeds.
        n: Synthetic EHR population size per seed.
        chronic_recognition_lag_days: Mean exponential lag between latent chronic onset
            and clinical recognition (default ``60.0``).
        incident_calendar: Evaluation calendar window for ``person_incident`` mode.

    Returns:
        Aggregated :class:`SuiteSummary` pinned to ``dgp_version = 2``.
    """
    norm_seeds = normalize_seeds(seeds)
    t0 = time.perf_counter()
    per_seed = tuple(
        _run_single_seed(
            s,
            n,
            chronic_recognition_lag_days=chronic_recognition_lag_days,
            incident_calendar=incident_calendar,
        )
        for s in norm_seeds
    )
    elapsed = time.perf_counter() - t0
    return SuiteSummary(
        suite="phenotype",
        description=(
            "Computable phenotype accuracy (EHR site, realistic misclassification, "
            "60d chronic recognition lag): T2DM (>=1 code vs >=2 codes >=30d apart) and "
            "AMI (any visit vs inpatient) evaluated via OracleHandle.evaluate_phenotype()."
        ),
        dgp_version=PINNED_DGP_VERSION,
        n=n,
        seeds=norm_seeds,
        summary=summarize_seed_metrics(per_seed),
        per_seed=per_seed,
        elapsed_seconds=elapsed,
        config={
            "site": "ehr",
            "misclassification": "realistic(ehr)",
            "chronic_recognition_lag_days": chronic_recognition_lag_days,
            "incident_calendar": list(incident_calendar),
        },
    )
