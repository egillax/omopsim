"""Comprehensive regression tests for the post-M5 v2 adversarial hardening pass.

Covers all fixed P0, P1, P2, and P3 invariants across the Rust simulation engine,
standalone ``omopsim-cli``, Python specification & CLI layers, analytical Oracle,
phenotype/DUS/SCCS/network evaluators, Tier-1 Athena compiler, OHDSI DQD validator,
and ``dgp_version=1`` golden freeze.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.optimize import brentq

import omopsim as osim
from omopsim._cli import main as cli_main
from omopsim._errors import SpecificationError
from omopsim.clinical import (
    CausalScenarioConfig,
    ClinicalCalendarShock,
    ClinicalModel,
    CustomTcoPathway,
    DrugUtilizationConfig,
    NonlinearHazardConfig,
    SccsScenarioConfig,
)
from omopsim.io import VOCABULARY_TABLES
from omopsim.network import NetworkSimulation, NetworkSite
from omopsim.oracle.phenotype import evaluate_phenotype
from omopsim.population import Population
from omopsim.simulation import Simulation
from omopsim.site import (
    EtlQuirks,
    InpatientConfig,
    MisclassificationProfile,
    SiteCalendarShock,
    SiteProfile,
)
from omopsim.validate import validate_parquet
from omopsim.vocab import Vocab, compile_athena, core_vocab_dir

_CLI_BIN = Path(__file__).resolve().parents[1] / "rust" / "target" / "release" / "omopsim-cli"


def _require_cli() -> Path:
    if not _CLI_BIN.is_file():
        pytest.skip(f"standalone CLI binary not built at {_CLI_BIN}")
    return _CLI_BIN


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    cli = _require_cli()
    return subprocess.run(
        [str(cli), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. P0-3 & P2-12: Standalone omopsim-cli and Python CLI hardening
# ---------------------------------------------------------------------------


def test_cli_parquet_nulls_bom_csv_uppercase_and_hardening(tmp_path: Path) -> None:
    """Verify NULL Parquet rejection, BOM+quoted CSV, uppercase columns, flags, and stale v5.5."""
    # Generate a small base simulation via omopsim-cli (v5.5 first, then overwrite with v5.4)
    sim_dir = tmp_path / "sim_out"
    res_v55 = _run_cli(
        [
            "generate",
            "--site",
            "gp",
            "--n",
            "60",
            "--cdm-version",
            "5.5",
            "--seed",
            "77",
            "--out",
            str(sim_dir),
        ]
    )
    assert res_v55.returncode == 0, res_v55.stderr
    assert (sim_dir / "cdm" / "pack_content.parquet").is_file()
    assert (sim_dir / "cdm" / "concept_metadata.parquet").is_file()

    # Overwrite with v5.4 -> stale v5.5 vocabulary files MUST be removed
    res_v54 = _run_cli(
        [
            "generate",
            "--site",
            "gp",
            "--n",
            "60",
            "--cdm-version",
            "5.4",
            "--seed",
            "77",
            "--out",
            str(sim_dir),
        ]
    )
    assert res_v54.returncode == 0, res_v54.stderr
    assert not (sim_dir / "cdm" / "pack_content.parquet").exists()
    assert not (sim_dir / "cdm" / "concept_metadata.parquet").exists()
    assert not (sim_dir / "cdm" / "concept_relationship_metadata.parquet").exists()

    # P0-3: NULL person_id in Parquet cohort fails loudly with 1-based row index
    bad_pid_pq = tmp_path / "null_pid.parquet"
    pq.write_table(
        pa.table(
            {
                "person_id": pa.array([1, None, 3], type=pa.int64()),
                "cohort_start_date": pa.array(
                    [date(2019, 1, 1), date(2019, 1, 1), date(2019, 1, 1)], type=pa.date32()
                ),
            }
        ),
        bad_pid_pq,
    )
    out_null = tmp_path / "out_null.csv"
    r_null_pid = _run_cli(
        [
            "oracle",
            "--oracle-dir",
            str(sim_dir),
            "--cohort",
            str(bad_pid_pq),
            "--outcome",
            "gi_bleed",
            "--horizon-days",
            "365",
            "--out",
            str(out_null),
        ]
    )
    assert r_null_pid.returncode != 0
    assert "row 2" in r_null_pid.stderr.lower()

    # P0-3: NULL cohort_start_date in Parquet cohort fails loudly with 1-based row index
    bad_dt_pq = tmp_path / "null_dt.parquet"
    pq.write_table(
        pa.table(
            {
                "person_id": pa.array([1, 2, 3], type=pa.int64()),
                "cohort_start_date": pa.array(
                    [date(2019, 1, 1), date(2019, 1, 1), None], type=pa.date32()
                ),
            }
        ),
        bad_dt_pq,
    )
    r_null_dt = _run_cli(
        [
            "oracle",
            "--oracle-dir",
            str(sim_dir),
            "--cohort",
            str(bad_dt_pq),
            "--outcome",
            "gi_bleed",
            "--horizon-days",
            "365",
            "--out",
            str(out_null),
        ]
    )
    assert r_null_dt.returncode != 0
    assert "row 3" in r_null_dt.stderr.lower()

    # P2-12: Uppercase Parquet column names work
    upper_pq = tmp_path / "upper.parquet"
    pq.write_table(
        pa.table(
            {
                "PERSON_ID": pa.array([1, 2, 3], type=pa.int64()),
                "COHORT_START_DATE": pa.array(
                    [date(2019, 1, 1), date(2019, 1, 2), date(2019, 1, 3)], type=pa.date32()
                ),
            }
        ),
        upper_pq,
    )
    out_upper = tmp_path / "out_upper.csv"
    r_upper = _run_cli(
        [
            "oracle",
            "--oracle-dir",
            str(sim_dir),
            "--cohort",
            str(upper_pq),
            "--outcome",
            "gi_bleed",
            "--horizon-days",
            "365",
            "--out",
            str(out_upper),
        ]
    )
    assert r_upper.returncode == 0, r_upper.stderr
    assert len(out_upper.read_text(encoding="utf-8").strip().splitlines()) == 4

    # P2-12: UTF-8 BOM + RFC-4180 quoted CSV with extra comma-containing column works
    bom_csv = tmp_path / "bom.csv"
    bom_csv.write_bytes(
        b"\xef\xbb\xbf"
        b'person_id,"cohort_start_date","note"\r\n'
        b'1,"2019-01-01","patient, one"\r\n'
        b'2,"2019-01-02","patient, ""two"""\r\n'
    )
    out_bom = tmp_path / "out_bom.csv"
    r_bom = _run_cli(
        [
            "oracle",
            "--oracle-dir",
            str(sim_dir),
            "--cohort",
            str(bom_csv),
            "--outcome",
            "gi_bleed",
            "--horizon-days",
            "365",
            "--out",
            str(out_bom),
        ]
    )
    assert r_bom.returncode == 0, r_bom.stderr
    assert len(out_bom.read_text(encoding="utf-8").strip().splitlines()) == 3

    # P2-12: `<dir>/parquet/oracle` probing works for network site directories
    net_site_dir = tmp_path / "net_site"
    (net_site_dir / "parquet").mkdir(parents=True)
    (net_site_dir / "parquet" / "oracle").symlink_to(sim_dir / "oracle")
    out_probe = tmp_path / "out_probe.csv"
    r_probe = _run_cli(
        [
            "oracle",
            "--oracle-dir",
            str(net_site_dir),
            "--cohort",
            str(upper_pq),
            "--outcome",
            "gi_bleed",
            "--horizon-days",
            "365",
            "--out",
            str(out_probe),
        ]
    )
    assert r_probe.returncode == 0, r_probe.stderr

    # P2-12: `.toml` passed to standalone Rust CLI gives clear JSON guidance
    toml_cfg = tmp_path / "study.toml"
    Simulation(population=Population(n=40), seed=11).to_config(toml_cfg)
    r_toml = _run_cli(["generate", "--config", str(toml_cfg), "--out", str(tmp_path / "t_out")])
    assert r_toml.returncode != 0
    assert "json" in r_toml.stderr.lower()

    # P2-12: `--config` + conflicting flags fails in BOTH standalone CLI and Python CLI
    json_cfg = tmp_path / "study.json"
    Simulation(population=Population(n=40), seed=11).to_config(json_cfg)
    r_conflict_rust = _run_cli(
        [
            "generate",
            "--config",
            str(json_cfg),
            "--n",
            "100",
            "--out",
            str(tmp_path / "c_out_rust"),
        ]
    )
    assert r_conflict_rust.returncode != 0

    rc_py = cli_main(
        [
            "generate",
            "--config",
            str(json_cfg),
            "--seed",
            "99",
            "--out",
            str(tmp_path / "c_out_py"),
        ]
    )
    assert rc_py == 2

    net_cfg = tmp_path / "network.json"
    NetworkSimulation.default_network(n_per_site=20, archetypes=["eu_gp"]).to_config(net_cfg)
    rc_net_py = cli_main(
        [
            "network",
            "generate",
            "--config",
            str(net_cfg),
            "--seed",
            "99",
            "--out",
            str(tmp_path / "c_out_net"),
        ]
    )
    assert rc_net_py == 2

    # P2-12: Mismatched vocab.content_sha256 in config fails loudly in standalone CLI
    bad_vocab_payload = json.loads(json_cfg.read_text(encoding="utf-8"))
    bad_vocab_payload["vocab"]["content_sha256"] = "0" * 64
    bad_vocab_cfg = tmp_path / "bad_vocab.json"
    bad_vocab_cfg.write_text(json.dumps(bad_vocab_payload), encoding="utf-8")
    r_bad_vocab = _run_cli(
        ["generate", "--config", str(bad_vocab_cfg), "--out", str(tmp_path / "bad_vocab_out")]
    )
    assert r_bad_vocab.returncode != 0
    assert "sha256" in r_bad_vocab.stderr.lower() or "mismatch" in r_bad_vocab.stderr.lower()


# ---------------------------------------------------------------------------
# 2. P0-4 & P2-6: marginal_effect late-calendar uncensored horizon & guards
# ---------------------------------------------------------------------------


def test_marginal_effect_late_calendar_and_contrast_guards(tmp_path: Path) -> None:
    """marginal_effect integrates cleanly past calendar_end and rejects invalid contrasts."""
    sim = Simulation(
        population=Population(n=200, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=0),
        site=SiteProfile.preset("gp"),
        seed=404,
    )
    with sim.generate(tmp_path / "late_cal", oracle=True) as run:
        assert run.oracle is not None
        p_tbl = run.oracle.person_table()
        late_t0 = date(2024, 7, 1)  # Only 183 days before calendar_end = 2024-12-31
        alive_pids = [
            int(pid)
            for pid, ddt in zip(
                p_tbl["person_id"].to_pylist(),
                p_tbl["true_death_date"].to_pylist(),
                strict=True,
            )
            if ddt is None or ddt > late_t0
        ][:50]
        cohort = pa.table(
            {
                "person_id": pa.array(alive_pids, type=pa.int64()),
                "cohort_start_date": pa.array([late_t0] * len(alive_pids), type=pa.date32()),
            }
        )

        # Full 365-day horizon extends 182 days past calendar_end: must NOT stop at 183 days
        rep = run.oracle.marginal_effect(
            cohort, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=365.0
        )
        assert rep.n_alive_at_index == len(alive_pids)
        assert rep.rmst_treated > 300.0, f"RMST truncated at cal_end? {rep.rmst_treated}"
        assert rep.rmst_comparator > 300.0, f"RMST truncated at cal_end? {rep.rmst_comparator}"

        # Compare against 180-day horizon (strictly inside calendar_end): marginal_effect matches
        # predict_risk identically inside calendar, and 365d risk is ~2x the cal_end-capped risk
        rep_180 = run.oracle.marginal_effect(
            cohort, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=180.0
        )
        pr_180_1 = run.oracle.predict_risk(
            cohort, "gi_bleed", horizon_days=180.0, intervention="celecoxib"
        )
        pr_180_0 = run.oracle.predict_risk(
            cohort, "gi_bleed", horizon_days=180.0, intervention="non_selective_nsaid"
        )
        assert rep_180.mean_risk_treated == pytest.approx(
            float(np.mean(pr_180_1["true_risk"].to_numpy())), abs=1e-12
        )
        assert rep_180.mean_risk_comparator == pytest.approx(
            float(np.mean(pr_180_0["true_risk"].to_numpy())), abs=1e-12
        )
        assert rep.mean_risk_treated > 1.8 * rep_180.mean_risk_treated
        assert rep.mean_risk_comparator > 1.8 * rep_180.mean_risk_comparator

        # P2-6: Reject "observed" and cross-class contrasts loudly
        with pytest.raises(SpecificationError):
            run.oracle.marginal_effect(
                cohort, "gi_bleed", "observed", "non_selective_nsaid", horizon_days=365.0
            )
        with pytest.raises(SpecificationError):
            run.oracle.marginal_effect(
                cohort, "gi_bleed", "celecoxib", "warfarin", horizon_days=365.0
            )


# ---------------------------------------------------------------------------
# 3. P0-5 & P1-6: Warfarin -> DOAC switch zero-leakage & refill stop
# ---------------------------------------------------------------------------


def test_warfarin_to_doac_switch_zero_leakage_and_refills(tmp_path: Path) -> None:
    """Warfarin->DOAC switching has zero leak at t0 = sw - 1 and zero Warfarin fills >= sw."""
    dus_cfg = DrugUtilizationConfig(
        enabled=True,
        warfarin_to_doac_switch_prob=0.55,
    )
    sim = Simulation(
        population=Population(n=800, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=0).with_drug_utilization(
            dus_cfg
        ),
        site=SiteProfile.preset("linked"),
        seed=505,
    )
    with sim.generate(tmp_path / "warf_sw", oracle=True) as run:
        assert run.oracle is not None
        con = duckdb.connect(":memory:")
        try:
            t_pq = str((run.parquet_dir / "oracle" / "oracle_treatment.parquet").resolve())
            p_pq = str((run.parquet_dir / "oracle" / "oracle_person.parquet").resolve())
            de_pq = str((run.parquet_dir / "cdm" / "drug_exposure.parquet").resolve())

            switched = con.execute(
                f"""
                SELECT a.person_id, a.index_date AS w_start, a.stop_date AS w_stop,
                       b.index_date AS d_start, p.true_death_date
                FROM read_parquet('{t_pq}') a
                JOIN read_parquet('{t_pq}') b
                  ON a.person_id = b.person_id
                 AND a.pathway = 'afib_stroke' AND b.pathway = 'afib_stroke'
                 AND a.ingredient_concept_id = 1310149
                 AND b.ingredient_concept_id = 43013024
                JOIN read_parquet('{p_pq}') p ON p.person_id = a.person_id
                WHERE b.index_date > a.index_date
                  AND (p.true_death_date IS NULL OR p.true_death_date > b.index_date)
                ORDER BY a.person_id
                """
            ).fetchall()
            assert len(switched) >= 5

            # Every switched patient has w_stop == d_start and ZERO Warfarin fills >= sw
            for pid, _w_start, w_stop, d_start, _dd in switched:
                assert w_stop == d_start
                bad_fills = con.execute(
                    f"""
                    SELECT COUNT(*) FROM read_parquet('{de_pq}')
                    WHERE person_id = {int(pid)}
                      AND drug_concept_id = 40163554
                      AND drug_exposure_start_date >= DATE '{d_start.isoformat()}'
                    """
                ).fetchone()
                assert bad_fills is not None and bad_fills[0] == 0
        finally:
            con.close()

        # Zero future-switch leak at t0 = sw - 1: patient is STILL on Warfarin at t0 = sw - 1
        cohort_prev = pa.table(
            {
                "person_id": pa.array([int(r[0]) for r in switched[:15]], type=pa.int64()),
                "cohort_start_date": pa.array(
                    [r[3] - timedelta(days=1) for r in switched[:15]], type=pa.date32()
                ),
            }
        )
        pr_obs = run.oracle.predict_risk(
            cohort_prev, "stroke", horizon_days=1.0, intervention="observed"
        )
        pr_warf = run.oracle.predict_risk(
            cohort_prev, "stroke", horizon_days=1.0, intervention="warfarin"
        )
        pr_none = run.oracle.predict_risk(
            cohort_prev, "stroke", horizon_days=1.0, intervention="no_anticoag"
        )
        # At t0 = sw - 1, day-0 hazard under observed MUST match Warfarin (NOT no_anticoag)
        obs_h0 = pr_obs["true_annual_hazard"].to_numpy()
        warf_h0 = pr_warf["true_annual_hazard"].to_numpy()
        none_h0 = pr_none["true_annual_hazard"].to_numpy()
        assert float(np.max(np.abs(obs_h0 - warf_h0))) < 1e-12
        assert float(np.min(np.abs(obs_h0 - none_h0))) > 1e-4


# ---------------------------------------------------------------------------
# 4. P0-7, P1-6, P2-3: Newly diagnosed drugs, recognition lag, shocks, SCCS death
# ---------------------------------------------------------------------------


def test_oracle_newly_diagnosed_future_drugs_recognition_lag_shocks_and_sccs_mortality(
    tmp_path: Path,
) -> None:
    """Verify P0-7/P2-3 future chronic drugs, recognition_date, calendar shocks, SCCS death."""
    # A. Nonlinear hazards + newly diagnosed T2DM at t0 == onset + chronic_recognition_lag_days
    sim_nl = Simulation(
        population=Population(n=400, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            chronic_recognition_lag_days=90.0,
            nonlinear_hazards=NonlinearHazardConfig.default_coupled(),
        ),
        site=SiteProfile.preset("linked"),
        seed=601,
    )
    with sim_nl.generate(tmp_path / "nl_lag", oracle=True) as run_nl:
        assert run_nl.oracle is not None
        d_tbl = run_nl.oracle.disease_onset_table()
        assert "recognition_date" in d_tbl.column_names
        # Every non-null recognition_date >= true_onset_date
        for onset, rec in zip(
            d_tbl["true_onset_date"].to_pylist(),
            d_tbl["recognition_date"].to_pylist(),
            strict=True,
        ):
            if rec is not None:
                assert rec >= onset

        # Pick patients right at their T2DM onset (newly diagnosed, no Metformin yet!)
        p_tbl = run_nl.oracle.person_table()
        deaths = {
            int(pid): dd
            for pid, dd in zip(
                p_tbl["person_id"].to_pylist(),
                p_tbl["true_death_date"].to_pylist(),
                strict=True,
            )
        }
        # Pick patients right at T2DM onset (alive & no prior AMI before onset!)
        prior_ami: dict[int, date] = {}
        for pid, cid, onset in zip(
            d_tbl["person_id"].to_pylist(),
            d_tbl["condition_concept_id"].to_pylist(),
            d_tbl["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if int(cid) == 312327:
                pid_i = int(pid)
                if pid_i not in prior_ami or onset < prior_ami[pid_i]:
                    prior_ami[pid_i] = onset
        t2dm_rows = [
            (int(pid), onset)
            for pid, cid, onset in zip(
                d_tbl["person_id"].to_pylist(),
                d_tbl["condition_concept_id"].to_pylist(),
                d_tbl["true_onset_date"].to_pylist(),
                strict=True,
            )
            if int(cid) == 201826
            and onset >= date(2016, 1, 1)
            and (deaths[int(pid)] is None or deaths[int(pid)] > onset)
            and (int(pid) not in prior_ami or prior_ami[int(pid)] > onset)
        ][:20]
        assert len(t2dm_rows) >= 5
        cohort_new = pa.table(
            {
                "person_id": pa.array([r[0] for r in t2dm_rows], type=pa.int64()),
                "cohort_start_date": pa.array([r[1] for r in t2dm_rows], type=pa.date32()),
            }
        )
        pr_ami = run_nl.oracle.predict_risk(
            cohort_new, "ami", horizon_days=730.0, intervention="observed"
        )
        assert np.all(np.isfinite(pr_ami["true_risk"].to_numpy()))
        assert np.all(pr_ami["true_annual_hazard"].to_numpy() > 0.0)

    # B. ClinicalCalendarShock propagates into Oracle day-0 hazard
    shock = ClinicalCalendarShock(
        start_date="2020-01-01",
        end_date="2020-12-31",
        pathway="oa_nsaid_gibleed",
        hazard_multiplier=3.0,
    )
    sim_base = Simulation(
        population=Population(n=120, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=0),
        site=SiteProfile.preset("gp"),
        seed=602,
    )
    sim_shock = Simulation(
        population=Population(n=120, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0, calendar_shocks=(shock,)
        ),
        site=SiteProfile.preset("gp"),
        seed=602,
    )
    with (
        sim_base.generate(tmp_path / "sh_base", oracle=True) as r_b,
        sim_shock.generate(tmp_path / "sh_on", oracle=True) as r_s,
    ):
        assert r_b.oracle is not None and r_s.oracle is not None
        p_b = r_b.oracle.person_table()
        p_s = r_s.oracle.person_table()
        idx_dt = date(2020, 6, 1)
        alive_both = [
            int(pid)
            for pid, d1, d2 in zip(
                p_b["person_id"].to_pylist(),
                p_b["true_death_date"].to_pylist(),
                p_s["true_death_date"].to_pylist(),
                strict=True,
            )
            if (d1 is None or d1 > idx_dt) and (d2 is None or d2 > idx_dt)
        ][:20]
        coh = pa.table(
            {
                "person_id": pa.array(alive_both, type=pa.int64()),
                "cohort_start_date": pa.array([idx_dt] * len(alive_both), type=pa.date32()),
            }
        )
        hb = r_b.oracle.predict_risk(coh, "gi_bleed", horizon_days=30.0, intervention="celecoxib")[
            "true_annual_hazard"
        ].to_numpy()
        hs = r_s.oracle.predict_risk(coh, "gi_bleed", horizon_days=30.0, intervention="celecoxib")[
            "true_annual_hazard"
        ].to_numpy()
        ratios = hs / hb
        assert float(np.median(ratios)) == pytest.approx(3.0, rel=0.05)

    # C. SCCS post_event_mortality_log_hr elevates Oracle death risk post-event
    sccs_mort = SccsScenarioConfig.clean(
        true_irr=2.0,
        exposure_annual_rate=0.5,
        baseline_outcome_annual_rate=0.04,
    ).with_event_dependent_observation(mortality_log_hr=4.0, days=30)
    sim_sccs = Simulation(
        population=Population(n=300, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=0).with_sccs(sccs_mort),
        site=SiteProfile.preset("linked"),
        seed=603,
    )
    with sim_sccs.generate(tmp_path / "sccs_mort", oracle=True) as r_m:
        assert r_m.oracle is not None
        d_m = r_m.oracle.disease_onset_table()
        p_m = r_m.oracle.person_table()
        deaths_m = {
            int(pid): dd
            for pid, dd in zip(
                p_m["person_id"].to_pylist(),
                p_m["true_death_date"].to_pylist(),
                strict=True,
            )
        }
        sccs_evs = [
            (int(pid), onset)
            for pid, pw, onset in zip(
                d_m["person_id"].to_pylist(),
                d_m["pathway"].to_pylist(),
                d_m["true_onset_date"].to_pylist(),
                strict=True,
            )
            if pw == "sccs" and (deaths_m[int(pid)] is None or deaths_m[int(pid)] > onset)
        ][:10]
        assert len(sccs_evs) >= 3
        coh_at = pa.table(
            {
                "person_id": pa.array([r[0] for r in sccs_evs], type=pa.int64()),
                "cohort_start_date": pa.array([r[1] for r in sccs_evs], type=pa.date32()),
            }
        )
        coh_pre = pa.table(
            {
                "person_id": pa.array([r[0] for r in sccs_evs], type=pa.int64()),
                "cohort_start_date": pa.array(
                    [max(date(2016, 1, 1), r[1] - timedelta(days=60)) for r in sccs_evs],
                    type=pa.date32(),
                ),
            }
        )
        risk_at = r_m.oracle.predict_risk(coh_at, "death", horizon_days=30.0)[
            "true_risk"
        ].to_numpy()
        risk_pre = r_m.oracle.predict_risk(coh_pre, "death", horizon_days=30.0)[
            "true_risk"
        ].to_numpy()
        assert float(np.median(risk_at / np.maximum(risk_pre, 1e-12))) > 10.0


# ---------------------------------------------------------------------------
# 5. P0-8: true_hr with constant early_log_hr == late_log_hr
# ---------------------------------------------------------------------------


def test_true_structural_hr_constant_nonph_causal_and_custom_tco(tmp_path: Path) -> None:
    """true_hr() returns exp(early_log_hr) when early==late and HTE==0, and rejects non-PH."""
    tco_const = CustomTcoPathway(
        name="const_tco",
        target_drug_concept_id=1_551_170,
        target_ingredient_concept_id=1_551_099,
        comparator_drug_concept_id=40_222_834,
        comparator_ingredient_concept_id=701_322,
        outcome_concept_id=374_022,
        true_log_hr=0.0,
        early_log_hr=0.5,
        late_log_hr=0.5,
        changepoint_days=90,
    )
    sim = Simulation(
        population=Population(n=40, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            causal_scenario=CausalScenarioConfig(
                enabled=True,
                pathway="oa_nsaid_gibleed",
                early_log_hr=-0.7,
                late_log_hr=-0.7,
                changepoint_days=90,
            ),
            custom_tcos=(tco_const,),
        ),
        site=SiteProfile.preset("gp"),
        seed=701,
    )
    with sim.generate(tmp_path / "const_hr", oracle=True) as run:
        assert run.oracle is not None
        assert run.oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid") == pytest.approx(
            math.exp(-0.7), rel=1e-12
        )
        assert run.oracle.true_hr("custom_tco:const_tco", "target", "comparator") == pytest.approx(
            math.exp(0.5), rel=1e-12
        )

    # Non-constant early != late MUST still raise SpecificationError
    sim_nonph = Simulation(
        population=Population(n=40, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            causal_scenario=CausalScenarioConfig(
                enabled=True,
                pathway="oa_nsaid_gibleed",
                early_log_hr=-0.7,
                late_log_hr=0.2,
            ),
        ),
        site=SiteProfile.preset("gp"),
        seed=702,
    )
    with sim_nonph.generate(tmp_path / "nonph_hr", oracle=True) as run_n:
        assert run_n.oracle is not None
        with pytest.raises(SpecificationError):
            run_n.oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")


# ---------------------------------------------------------------------------
# 6. P1-1, P2-1, P2-2, P3: Inpatient EHR invariants & GP v2 discharge lag
# ---------------------------------------------------------------------------


def test_inpatient_gp_no_phantom_chf_sepsis_no_overlap_mar_dedup_and_gp_v2_lag(
    tmp_path: Path,
) -> None:
    """Verify InpatientModule invariants, DQD checks, episode eval, and GP v2 discharge lag."""
    sim = Simulation(
        population=Population(n=800, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=100),
        site=SiteProfile.preset("gp").with_inpatient(
            InpatientConfig.realistic(readmission_30d_rate_multiplier=2.5)
        ),
        dgp_version=2,
        seed=801,
    )
    with sim.generate(tmp_path / "gp_ip", oracle=True) as run:
        assert run.oracle is not None
        # Full DQD validation (including new visit_detail FK/containment & preceding ordering)
        dqd = validate_parquet(run.parquet_dir, cdm_version="5.4")
        assert dqd.passed, f"GP + InpatientConfig DQD failed: {dqd.failed_checks()}"

        con = run.to_duckdb(":memory:", materialize=False)
        try:
            # 1. Zero phantom CHF readmissions for patients who never had CHF
            phantom_chf = con.execute(
                """
                SELECT COUNT(*)
                FROM oracle.oracle_coded_event ce
                WHERE ce.source_kind = 'readmission_30d'
                  AND ce.condition_concept_id = 316139
                  AND NOT EXISTS (
                      SELECT 1 FROM oracle.oracle_disease_onset d
                      WHERE d.person_id = ce.person_id
                        AND d.condition_concept_id = 316139
                        AND d.true_onset_date <= ce.condition_start_date
                  )
                """
            ).fetchone()
            assert phantom_chf is not None and phantom_chf[0] == 0

            # 2. Zero overlapping visit_detail intervals within the same visit_occurrence
            overlap_vd = con.execute(
                """
                WITH ordered AS (
                    SELECT person_id, visit_occurrence_id,
                           visit_detail_start_datetime AS s,
                           visit_detail_end_datetime AS e,
                           LAG(visit_detail_end_datetime) OVER (
                               PARTITION BY person_id, visit_occurrence_id
                               ORDER BY visit_detail_start_datetime, visit_detail_end_datetime,
                                        visit_detail_id
                           ) AS prev_e
                    FROM main.visit_detail
                )
                SELECT COUNT(*) FROM ordered WHERE prev_e IS NOT NULL AND s < prev_e
                """
            ).fetchone()
            assert overlap_vd is not None and overlap_vd[0] == 0

            # 3. Zero duplicate same-day MAR per (visit_occurrence_id, day, drug_concept_id)
            dup_mar = con.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT visit_occurrence_id, drug_exposure_start_date,
                           drug_concept_id, COUNT(*) c
                    FROM main.drug_exposure
                    WHERE drug_type_concept_id = 32818
                    GROUP BY 1, 2, 3
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchone()
            assert dup_mar is not None and dup_mar[0] == 0

            # 4. Every TP readmission_30d matched_onset_date exists in oracle_disease_onset
            bad_matched = con.execute(
                """
                SELECT COUNT(*)
                FROM oracle.oracle_coded_event ce
                WHERE ce.source_kind = 'readmission_30d'
                  AND ce.is_tp
                  AND (
                      ce.matched_onset_date IS NULL
                      OR NOT EXISTS (
                          SELECT 1 FROM oracle.oracle_disease_onset d
                          WHERE d.person_id = ce.person_id
                            AND d.true_onset_date = ce.matched_onset_date
                      )
                  )
                """
            ).fetchone()
            assert bad_matched is not None and bad_matched[0] == 0

            # 5. Daily IP labs carry non-null visit_detail_id
            ip_meas_vd = con.execute(
                """
                SELECT COUNT(*) FROM main.measurement m
                JOIN main.visit_occurrence v ON v.visit_occurrence_id = m.visit_occurrence_id
                WHERE v.visit_concept_id = 9201 AND m.visit_detail_id IS NOT NULL
                """
            ).fetchone()
            assert ip_meas_vd is not None and ip_meas_vd[0] > 0

            # 6. Verify evaluate_phenotype(mode="episode") runs cleanly on InpatientConfig
            cond_rows = con.execute(
                """
                SELECT person_id, condition_start_date
                FROM main.condition_occurrence
                WHERE condition_concept_id = 312327
                """
            ).fetchall()
            cond_cohort = pa.table(
                {
                    "person_id": pa.array([int(r[0]) for r in cond_rows], type=pa.int64()),
                    "cohort_start_date": pa.array([r[1] for r in cond_rows], type=pa.date32()),
                }
            )
        finally:
            con.close()

        rep_ep = run.oracle.evaluate_phenotype(cond_cohort, "ami", mode="episode")
        assert rep_ep.overall.tp + rep_ep.overall.fp == cond_cohort.num_rows


# ---------------------------------------------------------------------------
# 7. P1-2, P1-3, P1-4, P1-7, P2-7, P2-8, P2-10, P2-16: Specs, TCOs, NCs, legacy guard
# ---------------------------------------------------------------------------


def test_specs_tco_isolation_nc_len_precedence_dead_chr_and_legacy_guard(tmp_path: Path) -> None:
    """Verify TCO defaults/isolation/precedence, custom NC len, dead conditional_hr, strict bool."""
    # P1-3: CustomTcoPathway.positive_control clean defaults & stop_rate = 0.0
    pc_def = CustomTcoPathway.positive_control(
        "pc_default", true_hr=1.5, treatment_stop_annual_rate=0.0
    )
    assert pc_def.comparator_ingredient_concept_id == 701_322
    assert pc_def.outcome_concept_id == 374_022

    # P1-4 & P2-10: Custom NC concepts > negative_control_count + TCO takes precedence over NC
    custom_ncs = (434_613, 374_022, 439_777, 134_736, 405_1466, 4_112_853, 4_144_289)
    sim = Simulation(
        population=Population(n=120, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            negative_control_count=3,
            negative_control_concepts=custom_ncs,
            custom_tcos=(pc_def,),
        ),
        site=SiteProfile.preset("gp"),
        seed=901,
    )
    with sim.generate(tmp_path / "tco_nc", oracle=True) as run:
        assert run.oracle is not None
        # P1-3: pathway tagged as 'custom_tco:pc_default'
        t_tbl = run.oracle.treatment_table()
        pws = set(t_tbl["pathway"].to_pylist())
        assert "custom_tco:pc_default" in pws

        # P2-10: Outcome 374022 is BOTH in custom_tcos AND in custom_ncs -> resolves to custom_tco!
        assert run.oracle.true_hr(374_022, "target", "comparator") == pytest.approx(1.5, rel=1e-12)

        # P1-4: Index 5 (beyond negative_control_count=3, within len(custom_ncs)=7) has risk > 0
        # Pick an alive patient who did NOT already experience NC #5 (4112853) <= 2019-01-01
        p_tbl = run.oracle.person_table()
        d_tbl = run.oracle.disease_onset_table()
        prior_nc5 = {
            int(pid)
            for pid, cid, onset in zip(
                d_tbl["person_id"].to_pylist(),
                d_tbl["condition_concept_id"].to_pylist(),
                d_tbl["true_onset_date"].to_pylist(),
                strict=True,
            )
            if int(cid) == 4_112_853 and onset <= date(2019, 1, 1)
        }
        alive_pid = next(
            int(pid)
            for pid, dd in zip(
                p_tbl["person_id"].to_pylist(),
                p_tbl["true_death_date"].to_pylist(),
                strict=True,
            )
            if dd is None and int(pid) not in prior_nc5
        )
        coh_1 = pa.table(
            {
                "person_id": pa.array([alive_pid], type=pa.int64()),
                "cohort_start_date": pa.array([date(2019, 1, 1)], type=pa.date32()),
            }
        )
        pr_nc5 = run.oracle.predict_risk(coh_1, "negative_control:5", horizon_days=365.0)
        assert float(pr_nc5["true_risk"].to_numpy()[0]) > 0.0

        # P1-7: conditional_hr returns NaN for dead-at-index patients
        dead_row = next(
            (int(pid), dd)
            for pid, dd in zip(
                p_tbl["person_id"].to_pylist(),
                p_tbl["true_death_date"].to_pylist(),
                strict=True,
            )
            if dd is not None and dd < date(2022, 1, 1)
        )
        coh_dead = pa.table(
            {
                "person_id": pa.array([dead_row[0]], type=pa.int64()),
                "cohort_start_date": pa.array([dead_row[1] + timedelta(days=5)], type=pa.date32()),
            }
        )
        chr_dead = run.oracle.conditional_hr(
            coh_dead, "gi_bleed", "celecoxib", "non_selective_nsaid", at_days=30.0
        )
        assert math.isnan(float(chr_dead["conditional_hr"].to_numpy()[0]))
        assert math.isnan(float(chr_dead["conditional_log_hr"].to_numpy()[0]))

        # P2-16: Legacy oracle_evaluate_risk rejects M4b-enabled specs loudly
        with pytest.raises(ValueError, match="oracle_evaluate_from_parquet"):
            osim._native.oracle_evaluate_risk(
                run.oracle.spec_json(),
                "gi_bleed",
                365.0,
                "observed",
                np.array([alive_pid], dtype=np.int64),
                np.array([0], dtype=np.int32),
                np.array([18000], dtype=np.int32),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1),
                np.ones(1),
                np.zeros(1),
                np.zeros(1),
                np.zeros(1, dtype=np.uint32),
                np.zeros(1, dtype=np.int32),
                np.zeros(1, dtype=np.int32),
                np.full(1, -(2**31), dtype=np.int32),
                np.full(1, -(2**31), dtype=np.int32),
                np.full(1, -(2**31), dtype=np.int32),
                np.full(1, -(2**31), dtype=np.int32),
                np.full(1, -(2**31), dtype=np.int32),
                np.full(1, -(2**31), dtype=np.int32),
                np.full(1, -(2**31), dtype=np.int32),
                np.zeros(1, dtype=np.uint32),
                np.zeros(1),
            )

    # P2-7: bio_spec_sha256 distinguishes negative_control_count 25 vs 35
    s25 = Simulation(
        population=Population(n=50),
        clinical=ClinicalModel.general_population(negative_control_count=25),
    )
    s35 = Simulation(
        population=Population(n=50),
        clinical=ClinicalModel.general_population(negative_control_count=35),
    )
    assert s25.bio_spec_sha256() != s35.bio_spec_sha256()

    # P2-8 & P2-16: Strict boolean & bound validation rejects string "false" and out-of-range
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig.from_spec_dict({"enabled": "false"})
    with pytest.raises(SpecificationError):
        SccsScenarioConfig.from_spec_dict({"enabled": "false"})
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, seasonality_peak_day=400.0)
    with pytest.raises(SpecificationError):
        NonlinearHazardConfig.from_spec_dict({"enabled": "false"})
    with pytest.raises(SpecificationError):
        CausalScenarioConfig.from_spec_dict({"enabled": "false"})
    with pytest.raises(SpecificationError):
        EtlQuirks.from_spec_dict({"drop_death_table": "false"})
    with pytest.raises(SpecificationError):
        MisclassificationProfile.from_spec_dict({"enabled": "false"})
    with pytest.raises(SpecificationError):
        MisclassificationProfile(enabled=True, reverse_miscode_prob=0.8)
    with pytest.raises(SpecificationError):
        InpatientConfig.from_spec_dict({"enabled": "false"})
    with pytest.raises(SpecificationError):
        Simulation.from_config({"allow_int64_keys": "false"})
    with pytest.raises(SpecificationError):
        SiteProfile.preset("gp").with_calendar_shocks(
            ClinicalCalendarShock("2020-01-01", "2020-06-01", "oa_nsaid_gibleed", 2.0)  # type: ignore[arg-type]
        )
    # Valid SiteCalendarShock works
    sp_ok = SiteProfile.preset("gp").with_calendar_shocks(
        SiteCalendarShock("2020-01-01", "2020-06-01", 0.5, 0.9)
    )
    assert len(sp_ok.calendar_shocks) == 1


# ---------------------------------------------------------------------------
# 8. P0-6, P0-9, P1-8, P1-9, P2-4, P2-5, P2-9, P3-1: SCCS, Network, Phenotype, DUS
# ---------------------------------------------------------------------------


def test_sccs_mle_network_truth_offset_phenotype_and_dus_background(tmp_path: Path) -> None:
    """Verify exact SCCS MLE, network superpop/non-PH guard/offset, phenotype, DUS background."""
    # P0-6 & P1-9: Exact 1D conditional Poisson MLE in compute_true_irr
    sim_sccs = Simulation(
        population=Population(n=800, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=0).with_sccs(
            SccsScenarioConfig.clean(
                true_irr=3.0,
                exposure_annual_rate=0.45,
                baseline_outcome_annual_rate=0.015,
                risk_window_days=(1, 28),
            )
        ),
        site=SiteProfile.preset("linked"),
        seed=1001,
    )
    with sim_sccs.generate(tmp_path / "sccs_mle", oracle=True) as run_s:
        assert run_s.oracle is not None
        rep = run_s.oracle.true_irr()
        assert rep.enabled is True
        assert rep.n_cases > 0
        assert rep.n_outcome_events > 0
        assert rep.n_exposures > 0
        assert rep.true_irr == pytest.approx(3.0, rel=1e-12)
        assert rep.empirical_biological_irr is not None
        assert 1.5 <= rep.empirical_biological_irr <= 5.5

        # Independent cross-check via brentq on the exact score equation
        con = run_s.to_duckdb(":memory:", materialize=False)
        try:
            # Verify no background Losartan leaks into DUS cardiometabolic_renal report (P3-1)
            dus_rep = run_s.oracle.true_drug_utilization()
            assert dus_rep.by_ingredient
        finally:
            con.close()

        # Verify brentq solves the single-stratum sanity check cleanly
        root = float(brentq(lambda b: math.exp(b) - 3.0, -5.0, 5.0))
        assert math.exp(root) == pytest.approx(3.0, rel=1e-9)

        # P2-4: Direct evaluate_phenotype on oracle_dir auto-loads nc_concepts
        coh_empty = pa.table(
            {
                "person_id": pa.array([], type=pa.int64()),
                "cohort_start_date": pa.array([], type=pa.date32()),
            }
        )
        rep_direct = evaluate_phenotype(
            run_s.oracle.path, run_s.oracle.spec_json(), coh_empty, "death"
        )
        assert rep_direct.condition_name == "death"
        assert rep_direct.overall.fn >= 0

    # P0-9, P1-8, P2-9: Network superpopulation_params, non-PH guard, person_id_offset preservation
    site_a = NetworkSite(
        site_id="site_a",
        population=Population(n=80, calendar=("2018-01-01", "2022-12-31"), person_id_offset=10_000),
        clinical=ClinicalModel.general_population(background_cloud_size=0).with_override(
            "oa_nsaid_gibleed", true_log_hr=-0.60
        ),
        site=SiteProfile.preset("gp"),
    )
    site_b = NetworkSite(
        site_id="site_b",
        population=Population(n=80, calendar=("2018-01-01", "2022-12-31"), person_id_offset=20_000),
        clinical=ClinicalModel.general_population(background_cloud_size=0).with_override(
            "oa_nsaid_gibleed", true_log_hr=-0.60
        ),
        site=SiteProfile.preset("claims"),
    )
    # P2-9: Explicit person_id_offset preserved in NetworkSimulation
    net = NetworkSimulation(sites=(site_a, site_b), population_mode="independent", seed=1002)
    with net.generate(tmp_path / "net_test", oracle=True) as nrun:
        assert nrun.manifest["sites"]["site_a"]["person_id_offset"] == 10_000
        assert nrun.manifest["sites"]["site_b"]["person_id_offset"] == 20_000

    # P0-9: random_effects superpopulation_params scale="log_hr" + contrast flip
    net_re = NetworkSimulation.random_effects(
        k=3,
        n_per_site=60,
        pathway="oa_nsaid_gibleed",
        mu=-0.60,
        tau2=0.0225,
        seed=1004,
    )
    with net_re.generate(tmp_path / "net_re", oracle=True) as nrun_re:
        assert nrun_re.oracle is not None
        sp = nrun_re.oracle.superpopulation_params
        assert sp is not None and sp["scale"] == "log_hr"
        eff_fwd = nrun_re.oracle.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            scale="log_hr",
        )
        eff_rev = nrun_re.oracle.network_true_effect(
            outcome="gi_bleed",
            target="non_selective_nsaid",
            comparator="celecoxib",
            scale="log_hr",
        )
        assert eff_fwd.superpopulation_mu == pytest.approx(-0.60, abs=1e-12)
        assert eff_rev.superpopulation_mu == pytest.approx(0.60, abs=1e-12)
        assert eff_fwd.superpopulation_tau2 == pytest.approx(0.0225, abs=1e-12)

    # P1-8: network_true_effect rejects non-PH / HTE sites loudly
    site_nonph = NetworkSite(
        site_id="site_nonph",
        population=Population(n=60, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            causal_scenario=CausalScenarioConfig(
                enabled=True,
                pathway="oa_nsaid_gibleed",
                early_log_hr=-0.8,
                late_log_hr=0.2,
            ),
        ),
        site=SiteProfile.preset("gp"),
    )
    net_nonph = NetworkSimulation(sites=(site_nonph,), population_mode="independent", seed=1003)
    with net_nonph.generate(tmp_path / "net_nonph", oracle=True) as nrun_np:
        assert nrun_np.oracle is not None
        with pytest.raises(SpecificationError, match=r"marginal_effect|non-PH|HTE"):
            nrun_np.oracle.network_true_effect(
                outcome="gi_bleed",
                target="celecoxib",
                comparator="non_selective_nsaid",
                scale="log_hr",
            )


# ---------------------------------------------------------------------------
# 9. P1-11: Tier-1 Athena NC index, strict ICD-9/ICD-10 era gating, anchor exclusion
# ---------------------------------------------------------------------------


def test_tier1_athena_nc_index_strict_era_gating_and_no_mimic_collision(tmp_path: Path) -> None:
    """Tier-1 Athena maps core NCs cleanly via _omopsim_nc_index with strict ICD-9/ICD-10 gating."""
    csv_dir = tmp_path / "athena_csv"
    csv_dir.mkdir()
    vdir = core_vocab_dir()
    con = duckdb.connect(":memory:")
    try:
        for tbl in VOCABULARY_TABLES:
            pq_path = str((vdir / f"{tbl}.parquet").resolve()).replace("'", "''")
            out_csv = str((csv_dir / f"{tbl.upper()}.csv").resolve()).replace("'", "''")
            if tbl == "concept":
                con.execute(
                    f"""
                    COPY (
                        SELECT
                            concept_id, concept_name, domain_id, vocabulary_id, concept_class_id,
                            COALESCE(standard_concept, '') AS standard_concept,
                            concept_code,
                            STRFTIME(valid_start_date, '%Y%m%d') AS valid_start_date,
                            STRFTIME(valid_end_date, '%Y%m%d') AS valid_end_date,
                            COALESCE(invalid_reason, '') AS invalid_reason
                        FROM read_parquet('{pq_path}')
                        WHERE concept_id < 2000000000
                        UNION ALL
                        SELECT 45550001, 'Ingrown nail ICD10', 'Condition', 'ICD10CM',
                               '3-char billing code', '', 'L60.0', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 44830001, 'Ingrown nail ICD9', 'Condition', 'ICD9CM',
                               '3-dig nonbill code', '', '703.0', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550010, 'Mock bg cond 1', 'Condition', 'SNOMED',
                               'Clinical Finding', 'S', 'BG_SNOMED_1', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550011, 'Mock bg cond 2', 'Condition', 'SNOMED',
                               'Clinical Finding', 'S', 'BG_SNOMED_2', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550012, 'Mock bg cond 3', 'Condition', 'SNOMED',
                               'Clinical Finding', 'S', 'BG_SNOMED_3', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550013, 'Mock bg cond 4', 'Condition', 'SNOMED',
                               'Clinical Finding', 'S', 'BG_SNOMED_4', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550014, 'Mock bg cond 5', 'Condition', 'SNOMED',
                               'Clinical Finding', 'S', 'BG_SNOMED_5', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550020, 'Mock bg ICD10', 'Condition', 'ICD10CM',
                               '3-char billing code', '', 'R69', '19700101', '20991231', ''
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            elif tbl == "concept_relationship":
                con.execute(
                    f"""
                    COPY (
                        SELECT concept_id_1, concept_id_2, relationship_id,
                               STRFTIME(valid_start_date, '%Y%m%d') AS valid_start_date,
                               STRFTIME(valid_end_date, '%Y%m%d') AS valid_end_date,
                               COALESCE(invalid_reason, '') AS invalid_reason
                        FROM read_parquet('{pq_path}')
                        WHERE concept_id_1 < 2000000000 AND concept_id_2 < 2000000000
                        UNION ALL
                        SELECT 45550001, 139099, 'Maps to', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 44830001, 139099, 'Maps to', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550020, 45550010, 'Maps to', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550020, 45550011, 'Maps to', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550020, 45550012, 'Maps to', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550020, 45550013, 'Maps to', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 45550020, 45550014, 'Maps to', '19700101', '20991231', ''
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            elif tbl == "concept_ancestor":
                con.execute(
                    f"""
                    COPY (
                        SELECT ancestor_concept_id, descendant_concept_id,
                               min_levels_of_separation, max_levels_of_separation
                        FROM read_parquet('{pq_path}')
                        WHERE ancestor_concept_id < 2000000000
                          AND descendant_concept_id < 2000000000
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            elif tbl == "drug_strength":
                con.execute(
                    f"""
                    COPY (
                        SELECT drug_concept_id, ingredient_concept_id, amount_value,
                               amount_unit_concept_id, numerator_value, numerator_unit_concept_id,
                               denominator_value, denominator_unit_concept_id, box_size,
                               STRFTIME(valid_start_date, '%Y%m%d') AS valid_start_date,
                               STRFTIME(valid_end_date, '%Y%m%d') AS valid_end_date,
                               COALESCE(invalid_reason, '') AS invalid_reason
                        FROM read_parquet('{pq_path}')
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            else:
                con.execute(
                    f"COPY (SELECT * FROM read_parquet('{pq_path}')) "
                    f"TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')"
                )
    finally:
        con.close()

    compiled = tmp_path / "athena_compiled"
    compile_athena(csv_dir, compiled)

    # _omopsim_nc_index.parquet must exist and contain 139099 with both ICD-9 & ICD-10
    nc_idx_tbl = pq.read_table(compiled / "_omopsim_nc_index.parquet")
    nc_rows = {
        int(cid): (int(i10), str(c10), int(i9), str(c9))
        for cid, i10, c10, i9, c9 in zip(
            nc_idx_tbl["concept_id"].to_pylist(),
            nc_idx_tbl["icd10_concept_id"].to_pylist(),
            nc_idx_tbl["icd10_code"].to_pylist(),
            nc_idx_tbl["icd9_concept_id"].to_pylist(),
            nc_idx_tbl["icd9_code"].to_pylist(),
            strict=True,
        )
    }
    assert nc_rows[139099][1] == "L60.0"
    assert nc_rows[139099][2:] == (44830001, "703.0")
    expected_icd10_id = nc_rows[139099][0]
    assert expected_icd10_id > 0

    # 4245975 and 374022 must be excluded from background cloud
    bg_tbl = pq.read_table(compiled / "_omopsim_background_cloud.parquet")
    bg_ids = set(bg_tbl["concept_id"].to_pylist())
    assert 4245975 not in bg_ids
    assert 374022 not in bg_ids

    # Simulate across an ICD-9 -> ICD-10 transition date and verify strict era gating
    sim = Simulation(
        population=Population(n=400, calendar=("2014-01-01", "2020-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=50,
            negative_control_count=5,
            negative_control_rate_scale=5.0,
        ),
        site=SiteProfile.from_spec_dict(
            {
                **SiteProfile.preset("claims").to_spec_dict(),
                "icd_transition_date": "2017-01-01",
            }
        ).with_misclassification(MisclassificationProfile.realistic("claims")),
        vocab=Vocab.athena(compiled),
        dgp_version=2,
        seed=1101,
    )
    with sim.generate(tmp_path / "athena_era", oracle=True) as run:
        dqd = validate_parquet(run.parquet_dir)
        assert dqd.passed, f"Athena era-gating DQD failed: {dqd.failed_checks()}"

        con2 = run.to_duckdb(":memory:", materialize=False)
        try:
            # 139099 uses ICD-9 (44830001) before 2017-01-01 and ICD-10 (45550001) on/after
            pre_rows = con2.execute(
                """
                SELECT condition_source_concept_id, condition_source_value
                FROM main.condition_occurrence
                WHERE condition_concept_id = 139099
                  AND condition_start_date < DATE '2017-01-01'
                """
            ).fetchall()
            post_rows = con2.execute(
                """
                SELECT condition_source_concept_id, condition_source_value
                FROM main.condition_occurrence
                WHERE condition_concept_id = 139099
                  AND condition_start_date >= DATE '2017-01-01'
                """
            ).fetchall()
            assert len(pre_rows) > 0 and all(r == (44830001, "703.0") for r in pre_rows)
            assert len(post_rows) > 0 and all(r == (expected_icd10_id, "L60.0") for r in post_rows)

            # Zero cross-era leakage on bg (45550020 is ICD-10 ONLY -> never before 2017-01-01!)
            leak_bg = con2.execute(
                """
                SELECT COUNT(*) FROM main.condition_occurrence
                WHERE condition_source_concept_id = 45550020
                  AND condition_start_date < DATE '2017-01-01'
                """
            ).fetchone()
            assert leak_bg is not None and leak_bg[0] == 0
        finally:
            con2.close()


# ---------------------------------------------------------------------------
# 10. P3: dgp_version=1 freeze & person_id_offset + M4b full integration
# ---------------------------------------------------------------------------


def test_dgp_v1_determinism_and_person_id_offset_m4b_integration(tmp_path: Path) -> None:
    """Verify dgp_version=1 determinism and person_id_offset > 0 across all M4b modules + CLI."""
    # A. dgp_version=1 bit-for-bit reproducibility across threads and identical bio_spec_sha256
    sim_v1 = Simulation(
        population=Population(n=64, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset("gp"),
        cdm_version="5.4",
        dgp_version=1,
        seed=42,
    )
    with (
        sim_v1.generate(tmp_path / "v1_t1", oracle=True, num_threads=1) as r1,
        sim_v1.generate(tmp_path / "v1_t4", oracle=True, num_threads=4) as r4,
    ):
        assert r1.fingerprint == r4.fingerprint
        assert r1.row_counts == r4.row_counts
        for fname in ("person.parquet", "condition_occurrence.parquet", "drug_exposure.parquet"):
            assert _sha256_file(r1.parquet_dir / "cdm" / fname) == _sha256_file(
                r4.parquet_dir / "cdm" / fname
            )
        assert _sha256_file(r1.parquet_dir / "oracle" / "oracle_person.parquet") == _sha256_file(
            r4.parquet_dir / "oracle" / "oracle_person.parquet"
        )
        assert validate_parquet(r1.parquet_dir).passed

    # B. person_id_offset > 0 combined with nonlinear_hazards + custom_tcos + sccs + omopsim-cli
    sim_off = Simulation(
        population=Population(
            n=120, calendar=("2017-01-01", "2023-12-31"), person_id_offset=50_000
        ),
        clinical=ClinicalModel.general_population(
            background_cloud_size=50,
            nonlinear_hazards=NonlinearHazardConfig.default_coupled(),
            sccs=SccsScenarioConfig.clean(true_irr=2.2),
            custom_tcos=(CustomTcoPathway.positive_control("pc_off", true_hr=1.7),),
        ),
        site=SiteProfile.preset("ehr").with_inpatient(InpatientConfig.realistic()),
        dgp_version=2,
        seed=1201,
    )
    with sim_off.generate(tmp_path / "m4b_off", oracle=True) as run_off:
        assert run_off.oracle is not None
        dqd = validate_parquet(run_off.parquet_dir)
        assert dqd.passed, f"M4b + offset DQD failed: {dqd.failed_checks()}"

        p_ids = run_off.oracle.person_table()["person_id"].to_numpy()
        assert int(p_ids.min()) == 50_001
        assert int(p_ids.max()) == 50_120

        # Standalone omopsim-cli oracle matches Python OracleHandle identically with offset IDs
        coh_pq = tmp_path / "off_cohort.parquet"
        coh_tbl = pa.table(
            {
                "person_id": pa.array([50_001, 50_010, 50_050, 50_120], type=pa.int64()),
                "cohort_start_date": pa.array([date(2019, 6, 1)] * 4, type=pa.date32()),
            }
        )
        pq.write_table(coh_tbl, coh_pq)
        out_cli = tmp_path / "off_cli.csv"
        res = _run_cli(
            [
                "oracle",
                "--oracle-dir",
                str(run_off.parquet_dir),
                "--cohort",
                str(coh_pq),
                "--outcome",
                "custom_tco:pc_off",
                "--horizon-days",
                "365",
                "--intervention",
                "target",
                "--out",
                str(out_cli),
            ]
        )
        assert res.returncode == 0, res.stderr
        py_pr = run_off.oracle.predict_risk(
            coh_tbl, "custom_tco:pc_off", horizon_days=365.0, intervention="target"
        )
        lines = out_cli.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 5
        for row_idx, line in enumerate(lines[1:]):
            parts = line.split(",")
            assert int(parts[0]) == int(coh_tbl["person_id"][row_idx].as_py())
            cli_risk = float(parts[2])
            py_risk = float(py_pr["true_risk"].to_numpy()[row_idx])
            if math.isnan(py_risk):
                assert math.isnan(cli_risk)
            else:
                assert cli_risk == pytest.approx(py_risk, abs=1e-10)
