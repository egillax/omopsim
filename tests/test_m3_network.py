"""M3B tests: multi-site federated networks, archetypes, Shapley transportability, and CLI."""

from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy.optimize import minimize
from scipy.special import expit

import omopsim as osim
from omopsim._cli import main as cli_main
from omopsim._errors import SpecificationError
from omopsim.io import ACHILLES_TABLES, ORACLE_TABLES
from omopsim.network import (
    SITE_ARCHETYPES,
    NetworkRun,
    NetworkSimulation,
    NetworkSite,
    ShapleyDecomposition,
    TransportabilityReport,
    _derive_site_seed,
)
from omopsim.validate import validate_parquet


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC handling ties via average ranks."""
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_true) - n_pos)
    assert n_pos > 0 and n_neg > 0, f"Degenerate outcome labels: n_pos={n_pos}, n_neg={n_neg}"

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j + 1)  # 1-based average rank
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[pos]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _extract_prediction_dataset(run: osim.SimulationRun) -> tuple[np.ndarray, np.ndarray]:
    """Extract observable OMOP CDM features at 2020-01-01 and 4-year acute/inpatient/death label."""
    con = run.to_duckdb(":memory:", materialize=False)
    try:
        tbl = con.sql(
            """
            WITH eligible AS (
                SELECT DISTINCT
                    p.person_id,
                    (2020 - p.year_of_birth) / 10.0 AS age_decades,
                    CASE WHEN p.gender_concept_id = 8532 THEN 1.0 ELSE 0.0 END AS is_female
                FROM main.person p
                JOIN main.observation_period op
                  ON op.person_id = p.person_id
                WHERE op.observation_period_start_date <= DATE '2020-01-01'
                  AND op.observation_period_end_date >= DATE '2020-01-01'
            ),
            prior_cond AS (
                SELECT
                    person_id,
                    MAX(CASE WHEN condition_concept_id = 320128 THEN 1.0 ELSE 0.0 END) AS prior_htn,
                    MAX(CASE WHEN condition_concept_id = 201826 THEN 1.0 ELSE 0.0 END) AS prior_t2dm
                FROM main.condition_occurrence
                WHERE condition_start_date <= DATE '2020-01-01'
                GROUP BY person_id
            ),
            prior_visits AS (
                SELECT
                    person_id,
                    LN(1.0 + COUNT(*)::DOUBLE) AS log_prior_visits
                FROM main.visit_occurrence
                WHERE visit_start_date <= DATE '2020-01-01'
                GROUP BY person_id
            ),
            prior_labs AS (
                SELECT
                    person_id,
                    MAX(CASE WHEN value_as_number IS NOT NULL THEN 1.0 ELSE 0.0 END) AS has_lab_val
                FROM main.measurement
                WHERE measurement_date <= DATE '2020-01-01'
                GROUP BY person_id
            ),
            future_event AS (
                SELECT person_id, 1 AS y
                FROM (
                    SELECT person_id
                    FROM main.visit_occurrence
                    WHERE visit_concept_id = 9201
                      AND visit_start_date > DATE '2020-01-01'
                      AND visit_start_date <= DATE '2023-12-31'
                    UNION
                    SELECT person_id
                    FROM main.condition_occurrence
                    WHERE condition_concept_id IN (312327, 443454, 192671, 255848, 132797)
                      AND condition_start_date > DATE '2020-01-01'
                      AND condition_start_date <= DATE '2023-12-31'
                    UNION
                    SELECT person_id
                    FROM main.death
                    WHERE death_date > DATE '2020-01-01'
                      AND death_date <= DATE '2023-12-31'
                )
            )
            SELECT
                e.age_decades,
                e.is_female,
                COALESCE(pc.prior_htn, 0.0) AS prior_htn,
                COALESCE(pc.prior_t2dm, 0.0) AS prior_t2dm,
                COALESCE(pv.log_prior_visits, 0.0) AS log_prior_visits,
                COALESCE(pl.has_lab_val, 0.0) AS has_lab_val,
                COALESCE(fe.y, 0) AS y
            FROM eligible e
            LEFT JOIN prior_cond pc ON pc.person_id = e.person_id
            LEFT JOIN prior_visits pv ON pv.person_id = e.person_id
            LEFT JOIN prior_labs pl ON pl.person_id = e.person_id
            LEFT JOIN future_event fe ON fe.person_id = e.person_id
            ORDER BY e.person_id
            """
        ).to_arrow_table()
    finally:
        con.close()

    n = tbl.num_rows
    assert n >= 100, f"Too few eligible patients at index date: {n}"
    x = np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            tbl["age_decades"].to_numpy().astype(np.float64),
            tbl["is_female"].to_numpy().astype(np.float64),
            tbl["prior_htn"].to_numpy().astype(np.float64),
            tbl["prior_t2dm"].to_numpy().astype(np.float64),
            tbl["log_prior_visits"].to_numpy().astype(np.float64),
            tbl["has_lab_val"].to_numpy().astype(np.float64),
        ]
    )
    y = tbl["y"].to_numpy().astype(np.float64)
    return x, y


def _fit_logistic_regression(x: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """Fit L2-regularized logistic regression coefficients using BFGS."""

    def loss_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        logits = x @ beta
        probs = expit(logits)
        # Numerically stable negative log-likelihood + L2 penalty (excluding intercept)
        nll = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        reg = 0.5 * l2 * float(np.dot(beta[1:], beta[1:]))
        grad = (x.T @ (probs - y)) / len(y)
        grad[1:] += l2 * beta[1:]
        return nll + reg, grad

    res = minimize(
        loss_and_grad,
        x0=np.zeros(x.shape[1], dtype=np.float64),
        jac=True,
        method="BFGS",
    )
    assert res.success or res.nit > 0
    return np.asarray(res.x, dtype=np.float64)


def test_top_level_network_exports() -> None:
    """Public top-level package re-exports all M3B network classes and constants."""
    assert osim.SITE_ARCHETYPES == SITE_ARCHETYPES
    assert osim.NetworkSite is NetworkSite
    assert osim.NetworkSimulation is NetworkSimulation
    assert osim.NetworkRun is NetworkRun
    assert osim.ShapleyDecomposition is ShapleyDecomposition
    assert osim.TransportabilityReport is TransportabilityReport


def test_archetype_definitions_misclassification_and_icd_override() -> None:
    """Verify every canonical archetype's Layer-1/Layer-2 settings and option overrides."""
    eu = NetworkSite.archetype("eu_gp", n=250)
    assert eu.site_id == "eu_gp"
    assert eu.population.age_dist == "eu_gp"
    assert eu.population.latent_shift == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert eu.site.cdm_source_name == "omopsim_eu_gp"
    assert eu.site.median_obs_years == pytest.approx(7.5)
    assert eu.site.lab_value_completeness == pytest.approx(0.82)
    assert eu.site.discharge_coding_lag_days == pytest.approx(14.0)
    assert eu.site.staggered_entry_fraction == pytest.approx(0.25)
    assert eu.site.coding_granularity == pytest.approx(0.55)
    assert eu.site.icd_transition_date is None
    assert eu.site.misclassification.enabled is False

    comm = NetworkSite.archetype("us_commercial_claims", n=250)
    assert comm.population.age_dist == "us_commercial"
    assert (
        NetworkSite.archetype("us_commercial_claims", n=250, dgp_version=2).population.age_dist
        == "us_adult"
    )
    assert comm.population.latent_shift == (-0.20, -0.15, 0.0, 0.0, -0.25)
    assert comm.site.cdm_source_name == "omopsim_us_commercial_claims"
    assert comm.site.icd_transition_date == "2015-10-01"
    assert comm.site.inpatient_death_capture == pytest.approx(0.72)
    assert comm.site.outpatient_death_capture == pytest.approx(0.12)
    assert comm.site.staggered_entry_fraction == pytest.approx(0.40)
    assert comm.site.coding_granularity == pytest.approx(0.85)

    med = NetworkSite.archetype("us_medicare_claims", n=250)
    assert med.population.age_dist == "elderly_medicare"
    assert med.population.latent_shift == (0.20, 0.25, 0.05, 0.10, 0.30)
    assert med.site.cdm_source_name == "omopsim_us_medicare_claims"
    assert med.site.icd_transition_date == "2015-10-01"
    assert med.site.inpatient_death_capture == pytest.approx(0.92)
    assert med.site.outpatient_death_capture == pytest.approx(0.88)
    assert med.site.coding_granularity == pytest.approx(0.90)

    ehr = NetworkSite.archetype("hospital_ehr", n=250)
    assert ehr.population.age_dist == "general_adult"
    assert ehr.population.latent_shift == (0.30, 0.35, 0.15, 0.20, 0.40)
    assert ehr.site.cdm_source_name == "omopsim_hospital_ehr"
    assert ehr.site.lab_value_completeness == pytest.approx(0.96)
    assert ehr.site.inpatient_death_capture == pytest.approx(0.96)
    assert ehr.site.outpatient_death_capture == pytest.approx(0.22)
    assert ehr.site.coding_granularity == pytest.approx(1.40)

    nordic = NetworkSite.archetype("nordic_linked", n=250)
    assert nordic.population.age_dist == "eu_gp"
    assert nordic.population.latent_shift == (-0.05, -0.05, -0.05, -0.05, -0.05)
    assert nordic.site.cdm_source_name == "omopsim_nordic_linked"
    assert nordic.site.median_obs_years == pytest.approx(8.5)
    assert nordic.site.inpatient_death_capture == pytest.approx(0.99)
    assert nordic.site.outpatient_death_capture == pytest.approx(0.99)
    assert nordic.site.coding_granularity == pytest.approx(1.10)

    # Misclassification toggle and explicit icd_transition_date override apply to any archetype
    expected_mc_preset = {
        "eu_gp": "gp",
        "us_commercial_claims": "claims",
        "us_medicare_claims": "claims",
        "hospital_ehr": "ehr",
        "nordic_linked": "linked",
    }
    for arch in SITE_ARCHETYPES:
        s = NetworkSite.archetype(
            arch,
            n=100,
            misclassification=True,
            icd_transition_date="2018-04-01",
        )
        assert s.site.icd_transition_date == "2018-04-01"
        assert s.site.misclassification == osim.MisclassificationProfile.realistic(
            expected_mc_preset[arch]  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("cdm_version", ["5.4", "5.5"])
def test_all_five_archetypes_pass_dqd_v54_and_v55(
    tmp_path: Path,
    cdm_version: str,
) -> None:
    """All five site archetypes pass validate_parquet 100% under both CDM v5.4 and v5.5."""
    net = NetworkSimulation.default_network(
        n_per_site=200,
        calendar=("2014-01-01", "2020-12-31"),
        background_cloud_size=50,
        negative_control_count=5,
        cdm_version=cdm_version,  # type: ignore[arg-type]
        dgp_version=2,
        seed=1001,
    )
    out = tmp_path / f"net_v{cdm_version}"
    with net.generate(out, oracle=True) as nrun:
        assert nrun.site_ids == SITE_ARCHETYPES
        assert nrun.manifest_path.is_file()
        for sid in SITE_ARCHETYPES:
            report = validate_parquet(nrun[sid].parquet_dir)
            assert report.passed, f"Site {sid} failed CDM v{cdm_version}: {report.failed_checks()}"


def test_independent_mode_order_invariance_and_non_overlapping_ids(tmp_path: Path) -> None:
    """Reordering sites yields identical seeds, offsets, fingerprints, and byte-identical person."""
    seeds = [_derive_site_seed(42, sid) for sid in SITE_ARCHETYPES]
    assert len(set(seeds)) == len(SITE_ARCHETYPES)
    assert all(0 <= s < (1 << 64) for s in seeds)
    assert _derive_site_seed(42, "eu_gp") == _derive_site_seed(42, "eu_gp")
    assert _derive_site_seed(42, "eu_gp") != _derive_site_seed(43, "eu_gp")

    ordered_sites = tuple(
        NetworkSite.archetype(
            arch,
            n=150,
            background_cloud_size=40,
            negative_control_count=5,
        )
        for arch in SITE_ARCHETYPES
    )
    reversed_sites = tuple(reversed(ordered_sites))

    net_a = NetworkSimulation(sites=ordered_sites, population_mode="independent", seed=2026)
    net_b = NetworkSimulation(sites=reversed_sites, population_mode="independent", seed=2026)

    sims_a = net_a.build_simulations()
    sims_b = net_b.build_simulations()
    for sid in SITE_ARCHETYPES:
        assert sims_a[sid].seed == sims_b[sid].seed
        assert sims_a[sid].population.person_id_offset == sims_b[sid].population.person_id_offset
        assert sims_a[sid].fingerprint() == sims_b[sid].fingerprint()

    dir_a = tmp_path / "order_a"
    dir_b = tmp_path / "order_b"
    with (
        net_a.generate(dir_a, oracle=True) as run_a,
        net_b.generate(dir_b, oracle=True) as run_b,
    ):
        all_oracle_pids: set[int] = set()
        all_cdm_pids: set[int] = set()
        total_cdm_persons = 0
        for sid in SITE_ARCHETYPES:
            bytes_a = (run_a[sid].parquet_dir / "cdm" / "person.parquet").read_bytes()
            bytes_b = (run_b[sid].parquet_dir / "cdm" / "person.parquet").read_bytes()
            assert bytes_a == bytes_b, f"person.parquet bytes differed after reordering for {sid}"

            op_tbl = pq.read_table(run_a[sid].parquet_dir / "oracle" / "oracle_person.parquet")
            oracle_pids = set(op_tbl["person_id"].to_pylist())
            assert len(oracle_pids) == 150
            assert all_oracle_pids.isdisjoint(oracle_pids), f"Overlapping oracle IDs at {sid}"
            all_oracle_pids.update(oracle_pids)

            p_tbl = pq.read_table(run_a[sid].parquet_dir / "cdm" / "person.parquet")
            site_pids = set(p_tbl["person_id"].to_pylist())
            assert 0 < len(site_pids) <= 150
            assert site_pids.issubset(oracle_pids)
            assert all_cdm_pids.isdisjoint(site_pids), f"Overlapping CDM person_ids at {sid}"
            all_cdm_pids.update(site_pids)
            total_cdm_persons += len(site_pids)
        assert len(all_oracle_pids) == 150 * len(SITE_ARCHETYPES)
        assert len(all_cdm_pids) == total_cdm_persons


def test_coupled_mode_shared_biology_and_mismatch_rejection(tmp_path: Path) -> None:
    """Coupled mode guarantees identical bio_spec_sha256 & oracle_person and rejects drift."""
    net = NetworkSimulation.default_network(
        n_per_site=200,
        population_mode="coupled",
        background_cloud_size=40,
        negative_control_count=5,
        seed=55,
    )
    sims = net.build_simulations()
    bio_hashes = {sim.bio_spec_sha256() for sim in sims.values()}
    assert len(bio_hashes) == 1
    assert all(sim.seed == 55 for sim in sims.values())
    assert all(sim.population.person_id_offset == 0 for sim in sims.values())

    with net.generate(tmp_path / "coupled", oracle=True) as nrun:
        ref_oracle_bytes = (
            nrun["eu_gp"].parquet_dir / "oracle" / "oracle_person.parquet"
        ).read_bytes()
        ref_oracle_tbl = pq.read_table(
            nrun["eu_gp"].parquet_dir / "oracle" / "oracle_person.parquet"
        )
        for sid in SITE_ARCHETYPES[1:]:
            cur_path = nrun[sid].parquet_dir / "oracle" / "oracle_person.parquet"
            assert cur_path.read_bytes() == ref_oracle_bytes
            assert pq.read_table(cur_path).equals(ref_oracle_tbl)

        # Verify distinct Layer-2 site lenses actually produce different CDM projections
        claims_meas = pq.read_table(
            nrun["us_commercial_claims"].parquet_dir / "cdm" / "measurement.parquet"
        )
        ehr_meas = pq.read_table(nrun["hospital_ehr"].parquet_dir / "cdm" / "measurement.parquet")
        claims_non_null = 1.0 - claims_meas["value_as_number"].null_count / max(
            1, claims_meas.num_rows
        )
        ehr_non_null = 1.0 - ehr_meas["value_as_number"].null_count / max(1, ehr_meas.num_rows)
        assert ehr_non_null > claims_non_null + 0.3

    # Passing a site with modified latent_shift MUST raise SpecificationError naming site_id
    bad_latent_sites = (
        net.sites[0],
        replace(
            net.sites[1],
            population=replace(net.sites[1].population, latent_shift=(0.5, 0.0, 0.0, 0.0, 0.0)),
        ),
    )
    with pytest.raises(SpecificationError, match=net.sites[1].site_id):
        NetworkSimulation(sites=bad_latent_sites, population_mode="coupled", seed=55)

    # Passing a site with modified baseline_hazard_multiplier MUST raise SpecificationError
    bad_bio_sites = (
        net.sites[0],
        replace(
            net.sites[1],
            clinical=replace(net.sites[1].clinical, baseline_hazard_multiplier=1.5),
        ),
    )
    with pytest.raises(SpecificationError, match=net.sites[1].site_id):
        NetworkSimulation(sites=bad_bio_sites, population_mode="coupled", seed=55)


def test_random_effects_network_and_manifest_persistence(tmp_path: Path) -> None:
    """random_effects draws distinct per-site log-HRs and persists superpopulation_params."""
    net = NetworkSimulation.random_effects(
        k=6,
        pathway="oa_nsaid_gibleed",
        mu=-0.35,
        tau2=0.09,
        n_per_site=120,
        background_cloud_size=30,
        negative_control_count=5,
        seed=77,
    )
    assert len(net.sites) == 6
    assert [s.site_id for s in net.sites] == [f"site_{i:02d}" for i in range(1, 7)]
    assert net.superpopulation_params is not None
    assert net.superpopulation_params["pathway"] == "oa_nsaid_gibleed"
    assert net.superpopulation_params["mu"] == pytest.approx(-0.35)
    assert net.superpopulation_params["tau2"] == pytest.approx(0.09)
    assert net.superpopulation_params["k"] == 6

    site_log_hrs = net.superpopulation_params["site_log_hrs"]
    assert len(site_log_hrs) == 6
    assert len(set(site_log_hrs.values())) == 6

    for site in net.sites:
        ov = [o for o in site.clinical.overrides if o.pathway == "oa_nsaid_gibleed"]
        assert len(ov) == 1
        assert ov[0].true_log_hr == pytest.approx(site_log_hrs[site.site_id])

    with net.generate(tmp_path / "re_net", oracle=True) as nrun:
        manifest_disk = json.loads(nrun.manifest_path.read_text(encoding="utf-8"))
        assert manifest_disk["superpopulation_params"] == net.superpopulation_params
        assert manifest_disk["population_mode"] == "independent"
        assert set(manifest_disk["sites"].keys()) == set(site_log_hrs.keys())
        for sid, expected_log_hr in site_log_hrs.items():
            oracle = nrun[sid].oracle
            assert oracle is not None
            true_hr = oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")
            assert true_hr == pytest.approx(math.exp(expected_log_hr), rel=1e-10)

        if importlib.util.find_spec("omopsim.oracle.network") is not None:
            net_oracle = nrun.oracle
            assert net_oracle is not None
            reopened = type(net_oracle).from_directory(nrun.root_dir)
            assert set(reopened.site_ids) == set(site_log_hrs.keys())
            assert reopened.superpopulation_params == net.superpopulation_params

    # tau2 == 0.0 gives homogeneous log-HRs equal to mu
    homog = NetworkSimulation.random_effects(
        k=3,
        pathway="afib_stroke",
        mu=-0.20,
        tau2=0.0,
        n_per_site=50,
        seed=11,
    )
    assert homog.superpopulation_params is not None
    assert all(
        v == pytest.approx(-0.20) for v in homog.superpopulation_params["site_log_hrs"].values()
    )


def test_hybrid_and_shapley_transportability_decomposition_logistic_model(tmp_path: Path) -> None:
    """Fit logistic regression on eu_gp and verify exact 3-player Shapley efficiency to < 1e-12."""
    net = NetworkSimulation.default_network(
        n_per_site=1_200,
        archetypes=("eu_gp", "hospital_ehr"),
        calendar=("2016-01-01", "2024-12-31"),
        background_cloud_size=40,
        negative_control_count=0,
        dgp_version=2,
        seed=314,
    )

    # Verify hybrid() accepts both site_id strings and explicit spec objects
    hyb_str = net.hybrid(population="eu_gp", biology="eu_gp", lens="hospital_ehr", seed=314)
    hyb_obj = net.hybrid(
        population=net.sites[0].population,
        biology=net.sites[0].clinical,
        lens=net.sites[1].site,
        seed=314,
    )
    assert hyb_str.fingerprint() == hyb_obj.fingerprint()
    assert (
        hyb_str.bio_spec_sha256()
        == net.hybrid(population="eu_gp", biology="eu_gp", lens="eu_gp", seed=314).bio_spec_sha256()
    )
    with pytest.raises(SpecificationError, match="Unknown population site_id"):
        net.hybrid(population="missing_site", biology="eu_gp", lens="eu_gp")

    # Fit fixed L2-regularized logistic regression on source site (eu_gp)
    train_sim = net.hybrid(population="eu_gp", biology="eu_gp", lens="eu_gp", seed=999)
    with train_sim.generate(oracle=False) as train_run:
        x_train, y_train = _extract_prediction_dataset(train_run)
    beta = _fit_logistic_regression(x_train, y_train, l2=1e-2)

    def evaluate_fn(run: osim.SimulationRun) -> dict[str, float]:
        x, y = _extract_prediction_dataset(run)
        p = np.clip(expit(x @ beta), 1e-12, 1.0 - 1e-12)
        brier = float(np.mean((p - y) ** 2))
        log_loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        auroc = _compute_auroc(y, p)
        obs = float(np.sum(y))
        assert obs > 0.0
        cal_eo = float(np.sum(p)) / obs
        return {
            "brier": brier,
            "log_loss": log_loss,
            "auroc": auroc,
            "calibration_eo": cal_eo,
        }

    report = net.decompose_transportability(
        "eu_gp",
        "hospital_ehr",
        evaluate_fn,
        seed=2025,
        out_dir=tmp_path / "corners",
        oracle=False,
    )
    assert report.source_site == "eu_gp"
    assert report.target_site == "hospital_ehr"
    assert len(report.corners) == 8
    assert len(report.sequential_path) == 4
    assert [c for c, _ in report.sequential_path] == [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (1, 1, 1),
    ]

    for metric_name in ("brier", "log_loss", "auroc", "calibration_eo"):
        dec = report[metric_name]
        # Exact 3-player Shapley efficiency axiom: phi_P + phi_B + phi_L == target - source
        shapley_sum = dec.phi_population + dec.phi_biology + dec.phi_lens
        assert abs(shapley_sum - (dec.target_value - dec.source_value)) < 1e-12
        assert abs(dec.total_shift - (dec.target_value - dec.source_value)) < 1e-12

        # Sequential telescoping path also sums exactly to target - source
        seq_sum = dec.sequential_population + dec.sequential_biology + dec.sequential_lens
        assert abs(seq_sum - (dec.target_value - dec.source_value)) < 1e-12

        # Identical ClinicalModel across default eu_gp and hospital_ehr => exact zero biology shift
        assert abs(dec.phi_biology) < 1e-12
        assert abs(dec.sequential_biology) < 1e-12

    # Sanity check: population case-mix & lens shifts actually move calibration / Brier
    assert abs(report["brier"].phi_population) > 1e-4
    assert abs(report["calibration_eo"].phi_lens) > 1e-4

    # JSON serialization of report works cleanly
    serialized = json.dumps(report.to_dict())
    parsed = json.loads(serialized)
    assert set(parsed["corners"].keys()) == {"000", "100", "010", "001", "110", "101", "011", "111"}

    # Now add a Layer-1 clinical biology shift and confirm all three players are non-zero & exact
    shifted_target = replace(
        net.sites[1],
        clinical=replace(net.sites[1].clinical, baseline_hazard_multiplier=1.6),
    )
    net_3way = NetworkSimulation(sites=(net.sites[0], shifted_target), seed=314)
    report_3way = net_3way.decompose_transportability(
        "eu_gp",
        "hospital_ehr",
        evaluate_fn,
        seed=2025,
        oracle=False,
    )
    for metric_name in ("brier", "log_loss", "auroc", "calibration_eo"):
        dec = report_3way[metric_name]
        shapley_sum = dec.phi_population + dec.phi_biology + dec.phi_lens
        assert abs(shapley_sum - (dec.target_value - dec.source_value)) < 1e-12
    assert abs(report_3way["brier"].phi_biology) > 1e-4


def test_network_config_roundtrip_json_and_toml(tmp_path: Path) -> None:
    """NetworkSimulation round-trips identically through JSON, TOML, and dict configs."""
    net_default = NetworkSimulation.default_network(
        n_per_site=120,
        archetypes=("eu_gp", "us_commercial_claims", "nordic_linked"),
        misclassification=True,
        background_cloud_size=30,
        negative_control_count=5,
        cdm_version="5.5",
        seed=88,
    )
    json_path = net_default.to_config(tmp_path / "network.json")
    toml_path = net_default.to_config(tmp_path / "network.toml")

    from_json = NetworkSimulation.from_config(json_path)
    from_toml = NetworkSimulation.from_config(toml_path)
    from_dict = NetworkSimulation.from_config(net_default.to_config_dict())

    assert from_json == net_default
    assert from_toml == net_default
    assert from_dict == net_default

    # Also verify random_effects (overrides + superpopulation_params) round-trips through JSON/TOML
    net_re = NetworkSimulation.random_effects(
        k=4,
        pathway="oa_nsaid_gibleed",
        mu=-0.30,
        tau2=0.05,
        n_per_site=100,
        seed=99,
    )
    re_json = net_re.to_config(tmp_path / "re.json")
    re_toml = net_re.to_config(tmp_path / "re.toml")
    assert NetworkSimulation.from_config(re_json) == net_re
    assert NetworkSimulation.from_config(re_toml) == net_re

    # Archetype shorthand config entry also loads cleanly
    shorthand = {
        "schema_version": 1,
        "population_mode": "independent",
        "seed": 7,
        "sites": [
            {"archetype": "eu_gp", "n": 100},
            {
                "archetype": "hospital_ehr",
                "site_id": "ehr_west",
                "n": 100,
                "misclassification": True,
            },
        ],
    }
    loaded_short = NetworkSimulation.from_config(shorthand)
    assert [s.site_id for s in loaded_short.sites] == ["eu_gp", "ehr_west"]
    assert loaded_short.sites[1].site.misclassification.enabled is True


def test_cli_network_generate_with_duckdb_and_sqlite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI `omopsim network generate` emits Parquet, DuckDB, SQLite, Achilles, and JSON summary."""
    out_dir = tmp_path / "cli_net"
    rc = cli_main(
        [
            "network",
            "generate",
            "--out",
            str(out_dir),
            "--n-per-site",
            "100",
            "--mode",
            "independent",
            "--sites",
            "eu_gp,hospital_ehr",
            "--calendar-start",
            "2017-01-01",
            "--calendar-end",
            "2022-12-31",
            "--cdm-version",
            "5.4",
            "--dgp-version",
            "2",
            "--seed",
            "123",
            "--misclassification",
            "--duckdb",
            "--sqlite",
            "--achilles",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert Path(summary["manifest_path"]).is_file()
    assert set(summary["sites"].keys()) == {"eu_gp", "hospital_ehr"}
    assert summary["population_mode"] == "independent"
    assert summary["seed"] == 123

    manifest = json.loads((out_dir / "network_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["sites"].keys()) == {"eu_gp", "hospital_ehr"}

    for sid in ("eu_gp", "hospital_ehr"):
        site_info = summary["sites"][sid]
        expected_cdm_n = manifest["sites"][sid]["row_counts"]["person"]
        assert manifest["sites"][sid]["n_persons"] == 100
        assert 0 < expected_cdm_n <= 100
        assert site_info["n_persons"] == expected_cdm_n
        ddb_path = Path(site_info["duckdb_path"])
        sq_path = Path(site_info["sqlite_path"])
        orc_sq_path = out_dir / sid / f"{sid}_oracle.sqlite"
        assert ddb_path.is_file()
        assert sq_path.is_file()
        assert orc_sq_path.is_file()

        con_ddb = duckdb.connect(str(ddb_path), read_only=True)
        try:
            cnt = con_ddb.execute("SELECT COUNT(*) FROM main.person").fetchone()
            assert cnt is not None and cnt[0] == expected_cdm_n
            ach = con_ddb.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'results'"
            ).fetchall()
            assert set(ACHILLES_TABLES).issubset({row[0] for row in ach})
        finally:
            con_ddb.close()

        con_sq = sqlite3.connect(str(sq_path))
        try:
            sq_tables = {
                row[0]
                for row in con_sq.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert set(ACHILLES_TABLES).issubset(sq_tables)
            assert sq_tables.isdisjoint(set(ORACLE_TABLES))
            sq_cnt = con_sq.execute("SELECT COUNT(*) FROM person").fetchone()
            assert sq_cnt is not None and sq_cnt[0] == expected_cdm_n
        finally:
            con_sq.close()

    # Also test --config TOML + --no-oracle via CLI
    cfg_net = NetworkSimulation.default_network(
        n_per_site=80,
        archetypes=("nordic_linked",),
        background_cloud_size=20,
        negative_control_count=0,
        seed=555,
    )
    cfg_toml = cfg_net.to_config(tmp_path / "net_cfg.toml")
    out_cfg = tmp_path / "cli_cfg_net"
    rc_cfg = cli_main(
        [
            "network",
            "generate",
            "--config",
            str(cfg_toml),
            "--out",
            str(out_cfg),
            "--no-oracle",
        ]
    )
    assert rc_cfg == 0
    cfg_summary = json.loads(capsys.readouterr().out)
    assert set(cfg_summary["sites"].keys()) == {"nordic_linked"}
    assert not (out_cfg / "nordic_linked" / "oracle").exists()


def test_network_validation_guards(tmp_path: Path) -> None:
    """Validate error guards across NetworkSite, NetworkSimulation, and random_effects."""
    base = NetworkSite.archetype("eu_gp", n=50, background_cloud_size=10, negative_control_count=0)

    with pytest.raises(SpecificationError):
        NetworkSite(
            site_id="bad id with spaces",
            population=base.population,
            clinical=base.clinical,
            site=base.site,
        )
    with pytest.raises(SpecificationError):
        NetworkSite(
            site_id="-leading-dash",
            population=base.population,
            clinical=base.clinical,
            site=base.site,
        )
    with pytest.raises(SpecificationError):
        NetworkSite.archetype("unknown_archetype")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError):
        NetworkSimulation(sites=())
    with pytest.raises(SpecificationError, match="Duplicate site_id"):
        NetworkSimulation(sites=(base, base))

    # Explicit overlapping person_id ranges must fail loudly in independent mode
    s1 = replace(base, site_id="site_a", person_id_offset=0)
    s2 = replace(base, site_id="site_b", person_id_offset=25)
    with pytest.raises(SpecificationError, match="Overlapping person_id ranges"):
        NetworkSimulation(sites=(s1, s2), population_mode="independent")

    # Random-effects validation
    with pytest.raises(SpecificationError):
        NetworkSimulation.random_effects(k=1)
    with pytest.raises(SpecificationError):
        NetworkSimulation.random_effects(k=3, tau2=-0.01)
    with pytest.raises(SpecificationError):
        NetworkSimulation.random_effects(k=3, mu=12.0)
    with pytest.raises(SpecificationError):
        NetworkSimulation.random_effects(k=3, pathway="cardiometabolic_renal")  # type: ignore[arg-type]

    # overwrite=False refuses existing network output and oracle=False gives nrun.oracle is None
    net = NetworkSimulation(sites=(base,), seed=10)
    out = tmp_path / "no_overwrite"
    with net.generate(out, oracle=False) as nrun:
        assert nrun.oracle is None
    with pytest.raises(FileExistsError):
        net.generate(out, oracle=False, overwrite=False)
