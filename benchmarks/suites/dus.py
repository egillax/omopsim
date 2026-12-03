"""Drug Utilization Study (DUS) benchmark suite for persistence and class switching.

Generates realistic longitudinal drug-utilization dynamics (class switching, dose
titration, stockpiling, and refill-gap noise) on a ``claims`` site pinned to
``dgp_version = 2``, and benchmarks observed OMOP CDM estimators against exact
``OracleHandle.true_drug_utilization()`` Layer-1 ground truth:

1. 30-day vs 90-day permissible refill-gap persistence estimators at 180d and 365d
   (for Lisinopril and Metformin) built from ``drug_exposure`` + ``concept_ancestor``.
2. Observed ACEi->ARB (Lisinopril -> Losartan) and Warfarin->DOAC (Warfarin -> Apixaban)
   class-switch rate estimators built from ``drug_era``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import duckdb

import omopsim as osim
from benchmarks._common import (
    PINNED_DGP_VERSION,
    SeedMetric,
    SuiteSummary,
    normalize_seeds,
    summarize_seed_metrics,
)

_PERSISTENCE_DRUGS: tuple[tuple[str, int], ...] = (
    ("lisinopril", 1_308_216),
    ("metformin", 1_503_297),
)

_SWITCH_PAIRS: tuple[tuple[str, int, int], ...] = (
    ("acei_to_arb", 1_308_216, 1_367_500),
    ("warfarin_to_doac", 1_310_149, 43_013_024),
)

__all__ = ["run_dus_bench"]


def _observed_gap_persistence(
    con: duckdb.DuckDBPyConnection,
    *,
    ingredient_id: int,
    gaps: tuple[int, ...] = (30, 90),
    washout_days: int = 90,
) -> dict[int, tuple[float, float, int]]:
    """Estimate 180d and 365d persistence under permissible refill gaps from CDM fills.

    Restricts to incident initiators with at least ``washout_days`` of prior continuous
    enrollment before their first observed dispensing, halts refill chaining at the
    containing observation period end (``s_k > obs_end``), and caps ``run_end`` at
    ``obs_end`` so disconnected multi-spell claims are never bridged.

    Returns a mapping ``gap_days -> (p180, p365, n_initiators)``.
    """
    rows = con.execute(
        f"""
        WITH ing_fills AS (
            SELECT
                de.person_id::BIGINT AS person_id,
                DATE_DIFF('day', DATE '1970-01-01', de.drug_exposure_start_date)::INTEGER
                    AS start_day,
                DATE_DIFF('day', DATE '1970-01-01', de.drug_exposure_end_date)::INTEGER
                    AS end_day,
                DATE_DIFF('day', DATE '1970-01-01', op.observation_period_start_date)::INTEGER
                    AS obs_start_day,
                DATE_DIFF('day', DATE '1970-01-01', op.observation_period_end_date)::INTEGER
                    AS obs_end_day
            FROM drug_exposure de
            JOIN concept_ancestor ca
              ON ca.descendant_concept_id = de.drug_concept_id
             AND ca.ancestor_concept_id = {ingredient_id}
            JOIN observation_period op
              ON op.person_id = de.person_id
             AND de.drug_exposure_start_date BETWEEN op.observation_period_start_date
                                                 AND op.observation_period_end_date
        )
        SELECT person_id, start_day, end_day, obs_start_day, obs_end_day
        FROM ing_fills
        ORDER BY person_id, start_day, end_day
        """
    ).fetchall()

    fills_by_pid: dict[int, list[tuple[int, int, int, int]]] = {}
    for pid_raw, s_raw, e_raw, obs_s_raw, obs_e_raw in rows:
        fills_by_pid.setdefault(int(pid_raw), []).append(
            (int(s_raw), int(e_raw), int(obs_s_raw), int(obs_e_raw))
        )

    incident_fills: list[list[tuple[int, int, int, int]]] = [
        fills for fills in fills_by_pid.values() if fills[0][0] - fills[0][2] >= washout_days
    ]
    n_init = len(incident_fills)
    results: dict[int, tuple[float, float, int]] = {}
    for gap_days in gaps:
        p180_num = 0
        p180_den = 0
        p365_num = 0
        p365_den = 0
        for fills in incident_fills:
            t0, raw_end, _, obs_end = fills[0]
            run_end = min(raw_end, obs_end)
            for s_k, e_k, _, _ in fills[1:]:
                if s_k > obs_end:
                    break
                if s_k <= run_end + gap_days:
                    capped_e = min(e_k, obs_end)
                    if capped_e > run_end:
                        run_end = capped_e
                else:
                    break
            dur = max(1, run_end - t0 + 1)
            pot = max(1, obs_end - t0 + 1)
            if pot >= 180:
                p180_den += 1
                if dur >= 180:
                    p180_num += 1
            if pot >= 365:
                p365_den += 1
                if dur >= 365:
                    p365_num += 1

        p180 = float(p180_num) / float(p180_den) if p180_den > 0 else float("nan")
        p365 = float(p365_num) / float(p365_den) if p365_den > 0 else float("nan")
        results[gap_days] = (p180, p365, n_init)

    return results


def _observed_switch_rate(
    con: duckdb.DuckDBPyConnection,
    *,
    from_ingredient_id: int,
    to_ingredient_id: int,
) -> tuple[float, int, int]:
    """Estimate observed class-switch proportion from CDM ``drug_era``.

    Requires index-drug discontinuation followed by target-drug initiation within the
    switch window ``[from_stop - 30d, from_stop + 90d]`` so concurrent incidental
    background dispensings (e.g. background Losartan) do not inflate switch rates.
    """
    row = con.execute(
        f"""
        WITH from_init AS (
            SELECT
                person_id,
                MIN(drug_era_start_date) AS from_start,
                MAX(drug_era_end_date) AS from_stop
            FROM drug_era
            WHERE drug_concept_id = {from_ingredient_id}
            GROUP BY person_id
        ),
        switched AS (
            SELECT DISTINCT f.person_id
            FROM from_init f
            JOIN drug_era de
              ON de.person_id = f.person_id
             AND de.drug_concept_id = {to_ingredient_id}
             AND de.drug_era_start_date > f.from_start
             AND de.drug_era_start_date >= f.from_stop - INTERVAL '30 DAY'
             AND de.drug_era_start_date <= f.from_stop + INTERVAL '90 DAY'
        )
        SELECT
            COUNT(*)::BIGINT AS n_elig,
            COUNT(s.person_id)::BIGINT AS n_sw
        FROM from_init f
        LEFT JOIN switched s ON s.person_id = f.person_id
        """
    ).fetchone()
    assert row is not None
    n_elig = int(row[0])
    n_sw = int(row[1])
    rate = float(n_sw) / float(n_elig) if n_elig > 0 else float("nan")
    return rate, n_elig, n_sw


def _run_single_seed(seed: int, n: int) -> SeedMetric:
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(
            drug_utilization=osim.DrugUtilizationConfig.realistic(),
        ),
        site=osim.SiteProfile.preset("claims"),
        dgp_version=PINNED_DGP_VERSION,
        seed=seed,
    )

    metrics: dict[str, float] = {}
    meta: dict[str, Any] = {}

    with sim.generate(oracle=True) as run:
        assert run.oracle is not None
        dgp_ver = run.oracle.dgp_version()
        fingerprint = run.fingerprint

        ing_ids = tuple(cid for _, cid in _PERSISTENCE_DRUGS)
        truth = run.oracle.true_drug_utilization(ingredient_concept_ids=ing_ids)
        truth_by_ing = {row.ingredient_concept_id: row for row in truth.by_ingredient}
        truth_by_sw = {sw.name: sw for sw in truth.switches}

        con = run.to_duckdb(":memory:", materialize=False)
        try:
            for drug_name, ing_id in _PERSISTENCE_DRUGS:
                t_row = truth_by_ing[ing_id]
                obs = _observed_gap_persistence(con, ingredient_id=ing_id, gaps=(30, 90))
                obs30_180, obs30_365, n_obs = obs[30]
                obs90_180, obs90_365, _ = obs[90]

                metrics[f"{drug_name}_true_persist_180d"] = t_row.proportion_persistent_180d
                metrics[f"{drug_name}_obs_gap30_persist_180d"] = obs30_180
                metrics[f"{drug_name}_obs_gap90_persist_180d"] = obs90_180
                metrics[f"{drug_name}_gap30_bias_180d"] = (
                    obs30_180 - t_row.proportion_persistent_180d
                )
                metrics[f"{drug_name}_gap90_bias_180d"] = (
                    obs90_180 - t_row.proportion_persistent_180d
                )

                metrics[f"{drug_name}_true_persist_365d"] = t_row.proportion_persistent_365d
                metrics[f"{drug_name}_obs_gap30_persist_365d"] = obs30_365
                metrics[f"{drug_name}_obs_gap90_persist_365d"] = obs90_365
                metrics[f"{drug_name}_gap30_bias_365d"] = (
                    obs30_365 - t_row.proportion_persistent_365d
                )
                metrics[f"{drug_name}_gap90_bias_365d"] = (
                    obs90_365 - t_row.proportion_persistent_365d
                )

                meta[f"{drug_name}_true_initiators"] = t_row.n_initiators
                meta[f"{drug_name}_obs_initiators"] = n_obs

            for sw_name, from_id, to_id in _SWITCH_PAIRS:
                sw_truth = truth_by_sw[sw_name]
                obs_rate, obs_elig, obs_sw = _observed_switch_rate(
                    con, from_ingredient_id=from_id, to_ingredient_id=to_id
                )
                metrics[f"{sw_name}_true_switch_rate"] = sw_truth.switch_rate
                metrics[f"{sw_name}_obs_switch_rate"] = obs_rate
                metrics[f"{sw_name}_switch_rate_bias"] = obs_rate - sw_truth.switch_rate
                meta[f"{sw_name}_true_eligible"] = sw_truth.n_eligible
                meta[f"{sw_name}_obs_eligible"] = obs_elig
                meta[f"{sw_name}_obs_switched"] = obs_sw
        finally:
            con.close()

    return SeedMetric(
        seed=seed,
        n=n,
        fingerprint=fingerprint,
        dgp_version=dgp_ver,
        metrics=metrics,
        metadata=meta,
    )


def run_dus_bench(
    seeds: Sequence[int] = (1, 2, 3),
    n: int = 3_000,
) -> SuiteSummary:
    """Run the Drug Utilization Study (DUS) benchmark suite across repeated seeds.

    Args:
        seeds: Non-empty sequence of deterministic simulation seeds.
        n: Synthetic claims population size per seed.

    Returns:
        Aggregated :class:`SuiteSummary` pinned to ``dgp_version = 2``.
    """
    norm_seeds = normalize_seeds(seeds)
    t0 = time.perf_counter()
    per_seed = tuple(_run_single_seed(s, n) for s in norm_seeds)
    elapsed = time.perf_counter() - t0
    return SuiteSummary(
        suite="dus",
        description=(
            "Drug Utilization Study (claims site, DrugUtilizationConfig.realistic()): "
            "observed 30d vs 90d refill-gap 180d/365d persistence and ACEi->ARB / "
            "Warfarin->DOAC switch rates vs exact OracleHandle.true_drug_utilization()."
        ),
        dgp_version=PINNED_DGP_VERSION,
        n=n,
        seeds=norm_seeds,
        summary=summarize_seed_metrics(per_seed),
        per_seed=per_seed,
        elapsed_seconds=elapsed,
        config={
            "site": "claims",
            "drug_utilization": "realistic",
            "refill_gaps_days": [30, 90],
            "persistence_horizons_days": [180, 365],
            "switches": ["acei_to_arb", "warfarin_to_doac"],
        },
    )
