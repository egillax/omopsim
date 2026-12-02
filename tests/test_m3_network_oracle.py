"""M3C tests: NetworkOracleHandle, finite-network dispersion, and random-effects tau^2."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import omopsim as osim
from omopsim._errors import SpecificationError
from omopsim.clinical import ClinicalModel
from omopsim.oracle import (
    NetworkEffectReport,
    NetworkOracleHandle,
    OracleHandle,
    SiteEffectSummary,
)
from omopsim.population import Population
from omopsim.site import SiteProfile


def _build_three_site_network(
    root: Path,
) -> tuple[dict[str, OracleHandle], dict[str, dict[str, list[object]]]]:
    """Generate a 3-site heterogeneous network (eu_gp, us_medicare, hospital_ehr) via Simulation."""
    specs = {
        "eu_gp": osim.Simulation(
            population=Population(
                n=400,
                calendar=("2016-01-01", "2024-12-31"),
                age_dist="eu_gp",
                latent_shift=(0.0, 0.0, 0.0, 0.0, 0.0),
                person_id_offset=0,
            ),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0, negative_control_count=2
            ).with_override("oa_nsaid_gibleed", true_log_hr=-0.30),
            site=replace(
                SiteProfile.preset("gp", cdm_source_name="omopsim_eu_gp"),
                name="eu_gp",
                staggered_entry_fraction=0.15,
            ),
            dgp_version=2,
            seed=101,
        ),
        "us_medicare": osim.Simulation(
            population=Population(
                n=500,
                calendar=("2016-01-01", "2024-12-31"),
                age_dist="elderly_medicare",
                latent_shift=(0.45, 0.40, 0.15, 0.20, 0.35),
                person_id_offset=10_000,
            ),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0, negative_control_count=2
            ).with_override("oa_nsaid_gibleed", true_log_hr=-0.45),
            site=replace(
                SiteProfile.preset("claims", cdm_source_name="omopsim_us_medicare"),
                name="us_medicare",
                staggered_entry_fraction=0.25,
            ),
            dgp_version=2,
            seed=202,
        ),
        "hospital_ehr": osim.Simulation(
            population=Population(
                n=300,
                calendar=("2016-01-01", "2024-12-31"),
                age_dist="general_adult",
                latent_shift=(0.35, 0.30, 0.10, 0.35, 0.30),
                person_id_offset=20_000,
            ),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0, negative_control_count=2
            ).with_override("oa_nsaid_gibleed", true_log_hr=-0.20),
            site=replace(
                SiteProfile.preset("ehr", cdm_source_name="omopsim_hospital_ehr"),
                name="hospital_ehr",
                staggered_entry_fraction=0.30,
            ),
            dgp_version=2,
            seed=303,
        ),
    }

    handles: dict[str, OracleHandle] = {}
    cohorts: dict[str, dict[str, list[object]]] = {}
    cohort_sizes = {"eu_gp": 120, "us_medicare": 200, "hospital_ehr": 80}

    for sid, sim in specs.items():
        site_dir = root / sid
        sim.generate(site_dir, oracle=True).close()
        h = OracleHandle.open(site_dir)
        handles[sid] = h

        p_tbl = h.person_table()
        pids = p_tbl["person_id"].to_pylist()
        deaths = p_tbl["true_death_date"].to_pylist()
        alive_pids = [
            int(pid)
            for pid, ddt in zip(pids, deaths, strict=True)
            if ddt is None or str(ddt) > "2018-01-01"
        ][: cohort_sizes[sid]]
        cohorts[sid] = {
            "person_id": alive_pids,
            "cohort_start_date": ["2018-01-01"] * len(alive_pids),
        }

    return handles, cohorts


def _manual_dl_tau2(effects: list[float], ses: list[float]) -> float:
    inv_v = [1.0 / (s * s) for s in ses]
    sw = sum(inv_v)
    sw2 = sum(w * w for w in inv_v)
    theta_fe = sum(w * e for w, e in zip(inv_v, effects, strict=True)) / sw
    q = sum(w * (e - theta_fe) ** 2 for w, e in zip(inv_v, effects, strict=True))
    c = sw - sw2 / sw
    return max(0.0, (q - (len(effects) - 1)) / c)


def test_network_oracle_heterogeneous_three_sites_all_scales_and_weightings(tmp_path: Path) -> None:
    """Verify exact RD, RR, log-RR, log-HR, weightings, finite dispersion, DL tau^2, and epi."""
    handles, cohorts = _build_three_site_network(tmp_path)
    net = NetworkOracleHandle(handles)

    assert net.site_ids == ("eu_gp", "us_medicare", "hospital_ehr")
    assert len(net) == 3
    assert "eu_gp" in net
    assert net["eu_gp"] == handles["eu_gp"]
    assert net.superpopulation_params is None

    # Pre-compute reference per-site counterfactual arrays directly from OracleHandle
    ref_cf: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for sid, h in handles.items():
        cf = h.counterfactuals(
            cohorts[sid], "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=365.0
        )
        r1 = cf["risk_1"].to_numpy()
        r0 = cf["risk_0"].to_numpy()
        lhr = math.log(h.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid"))
        ref_cf[sid] = (r1, r0, lhr)

    # 1. Check all four scales under cohort_size weighting
    for scale in ("risk_difference", "risk_ratio", "log_risk_ratio", "log_hr"):
        report = net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=cohorts,
            horizon_days=365.0,
            scale=scale,
            weighting="cohort_size",
        )
        assert isinstance(report, NetworkEffectReport)
        assert report.n_sites == 3
        assert report.scale == scale
        assert report.weighting == "cohort_size"
        assert report.superpopulation_mu is None
        assert report.superpopulation_tau2 is None

        # Must serialize cleanly to strict JSON (no NaN/Inf)
        payload = report.to_dict()
        dumped = json.dumps(payload, allow_nan=False)
        assert isinstance(dumped, str) and len(payload["per_site"]) == 3

        manual_effects: list[float] = []
        manual_ses: list[float] = []
        manual_ns: list[int] = []
        for s_sum in report.per_site:
            assert isinstance(s_sum, SiteEffectSummary)
            r1, r0, lhr = ref_cf[s_sum.site_id]
            n = len(r1)
            r1_bar = float(np.mean(r1))
            r0_bar = float(np.mean(r0))
            assert s_sum.n_cohort == n
            assert s_sum.mean_risk_treated == pytest.approx(r1_bar, abs=1e-12)
            assert s_sum.mean_risk_comparator == pytest.approx(r0_bar, abs=1e-12)
            assert s_sum.structural_log_hr == pytest.approx(lhr, abs=1e-12)
            assert s_sum.bio_spec_sha256 == handles[s_sum.site_id].bio_spec_sha256()

            if scale == "risk_difference":
                eff = r1_bar - r0_bar
                se = float(np.std(r1 - r0, ddof=1) / math.sqrt(n))
            elif scale == "risk_ratio":
                eff = r1_bar / r0_bar
                se = float(np.std((r1 - eff * r0) / r0_bar, ddof=1) / math.sqrt(n))
            elif scale == "log_risk_ratio":
                eff = math.log(r1_bar / r0_bar)
                se = float(np.std((r1 / r1_bar) - (r0 / r0_bar), ddof=1) / math.sqrt(n))
            else:
                eff = lhr
                se = 0.0

            assert s_sum.effect == pytest.approx(eff, abs=1e-12)
            assert s_sum.se_mc == pytest.approx(se, abs=1e-12)
            manual_effects.append(eff)
            manual_ses.append(se)
            manual_ns.append(n)

        total_n = sum(manual_ns)
        assert report.total_cohort_n == total_n
        ws = [n / total_n for n in manual_ns]
        mu_w = sum(w * e for w, e in zip(ws, manual_effects, strict=True))
        disp_w = sum(w * (e - mu_w) ** 2 for w, e in zip(ws, manual_effects, strict=True))
        s2 = float(np.var(manual_effects, ddof=1))

        assert sum(s.weight for s in report.per_site) == pytest.approx(1.0, abs=1e-12)
        assert report.finite_weighted_mean == pytest.approx(mu_w, abs=1e-12)
        assert report.finite_weighted_dispersion == pytest.approx(disp_w, abs=1e-12)
        assert report.sample_variance == pytest.approx(s2, abs=1e-12)

        if scale == "log_hr":
            assert report.der_simonian_laird_tau2 is None
        else:
            assert report.der_simonian_laird_tau2 == pytest.approx(
                _manual_dl_tau2(manual_effects, manual_ses), abs=1e-12
            )

    # 2. Check all weighting schemes on risk_difference to < 1e-12
    rd_effects = [float(np.mean(ref_cf[s][0]) - np.mean(ref_cf[s][1])) for s in net.site_ids]
    rd_ses = [
        float(np.std(ref_cf[s][0] - ref_cf[s][1], ddof=1) / math.sqrt(len(ref_cf[s][0])))
        for s in net.site_ids
    ]

    # equal weighting
    rep_eq = net.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        cohorts_by_site=cohorts,
        scale="risk_difference",
        weighting="equal",
    )
    w_eq = [1.0 / 3.0] * 3
    mu_eq = sum(w * e for w, e in zip(w_eq, rd_effects, strict=True))
    disp_eq = sum(w * (e - mu_eq) ** 2 for w, e in zip(w_eq, rd_effects, strict=True))
    assert rep_eq.finite_weighted_mean == pytest.approx(mu_eq, abs=1e-12)
    assert rep_eq.finite_weighted_dispersion == pytest.approx(disp_eq, abs=1e-12)
    assert rep_eq.finite_weighted_dispersion == pytest.approx(
        rep_eq.sample_variance * (2.0 / 3.0), abs=1e-12
    )

    # inverse_variance weighting
    rep_iv = net.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        cohorts_by_site=cohorts,
        scale="risk_difference",
        weighting="inverse_variance",
    )
    raw_iv = [1.0 / max(se * se, 1e-12) for se in rd_ses]
    w_iv = [w / sum(raw_iv) for w in raw_iv]
    mu_iv = sum(w * e for w, e in zip(w_iv, rd_effects, strict=True))
    disp_iv = sum(w * (e - mu_iv) ** 2 for w, e in zip(w_iv, rd_effects, strict=True))
    assert rep_iv.finite_weighted_mean == pytest.approx(mu_iv, abs=1e-12)
    assert rep_iv.finite_weighted_dispersion == pytest.approx(disp_iv, abs=1e-12)
    for s_sum, exp_w in zip(rep_iv.per_site, w_iv, strict=True):
        assert s_sum.weight == pytest.approx(exp_w, abs=1e-12)

    # custom weights
    custom_w = {"eu_gp": 5.0, "us_medicare": 3.0, "hospital_ehr": 2.0}
    rep_cust = net.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        cohorts_by_site=cohorts,
        scale="risk_difference",
        weights=custom_w,
    )
    assert rep_cust.weighting == "custom"
    w_cust = [0.5, 0.3, 0.2]
    mu_cust = sum(w * e for w, e in zip(w_cust, rd_effects, strict=True))
    disp_cust = sum(w * (e - mu_cust) ** 2 for w, e in zip(w_cust, rd_effects, strict=True))
    assert rep_cust.finite_weighted_mean == pytest.approx(mu_cust, abs=1e-12)
    assert rep_cust.finite_weighted_dispersion == pytest.approx(disp_cust, abs=1e-12)

    # Structural log_hr without cohorts uses oracle_person counts + inverse_variance fallback
    rep_struct = net.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        scale="log_hr",
        weighting="inverse_variance",
    )
    assert rep_struct.total_cohort_n == 400 + 500 + 300
    assert all(
        s.mean_risk_treated is None and s.mean_risk_comparator is None for s in rep_struct.per_site
    )
    assert [s.weight for s in rep_struct.per_site] == pytest.approx(
        [400 / 1200, 500 / 1200, 300 / 1200], abs=1e-12
    )

    # All-cause death has structural_log_hr=None on risk_difference and fails on scale="log_hr"
    rep_death = net.network_true_effect(
        outcome="death",
        target="celecoxib",
        comparator="non_selective_nsaid",
        cohorts_by_site=cohorts,
        scale="risk_difference",
    )
    assert all(s.structural_log_hr is None for s in rep_death.per_site)
    with pytest.raises(SpecificationError):
        net.network_true_effect(
            outcome="death",
            target="celecoxib",
            comparator="non_selective_nsaid",
            scale="log_hr",
        )

    # 3. Verify network_true_incidence and network_true_prevalence
    inc_by_site = net.network_true_incidence("ami", by_year=False)
    prev_by_site = net.network_true_prevalence("t2dm", dates=["2020-01-01"])
    assert set(inc_by_site) == {"eu_gp", "us_medicare", "hospital_ehr"}
    assert set(prev_by_site) == {"eu_gp", "us_medicare", "hospital_ehr"}
    for sid in net.site_ids:
        assert isinstance(inc_by_site[sid], pa.Table)
        assert isinstance(prev_by_site[sid], pa.Table)
        assert "incidence_rate_per_1000_py" in inc_by_site[sid].column_names
        assert "prevalence" in prev_by_site[sid].column_names
    # Medicare (older + higher cardiometabolic shift) should exceed EU GP T2DM prevalence
    prev_gp = float(prev_by_site["eu_gp"]["prevalence"].to_pylist()[0])
    prev_mdcr = float(prev_by_site["us_medicare"]["prevalence"].to_pylist()[0])
    assert prev_mdcr > prev_gp


def test_network_oracle_from_directory_manifest_and_autodiscovery(tmp_path: Path) -> None:
    """from_directory loads manifest-backed networks (with superpopulation) and raw directories."""
    net_dir = tmp_path / "net_auto"
    net_dir.mkdir()

    for idx, (sid, lhr) in enumerate([("site_a", -0.25), ("site_b", -0.45)]):
        osim.Simulation(
            population=Population(n=80, calendar=("2018-01-01", "2022-12-31")),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0, negative_control_count=0
            ).with_override("oa_nsaid_gibleed", true_log_hr=lhr),
            site=SiteProfile.preset("gp", cdm_source_name=f"src_{sid}"),
            dgp_version=2,
            seed=500 + idx,
        ).generate(net_dir / sid, oracle=True).close()

    # Auto-discovery without network_manifest.json
    auto_oracle = NetworkOracleHandle.from_directory(net_dir)
    assert auto_oracle.site_ids == ("site_a", "site_b")
    assert auto_oracle.superpopulation_params is None
    rep_auto = auto_oracle.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        scale="log_hr",
        weighting="equal",
    )
    assert rep_auto.finite_weighted_mean == pytest.approx(-0.35, abs=1e-12)
    assert rep_auto.superpopulation_mu is None
    assert rep_auto.superpopulation_tau2 is None

    # Manifest-backed loading with superpopulation_params
    manifest = {
        "schema_version": 1,
        "mode": "independent",
        "superpopulation_params": {
            "pathway": "oa_nsaid_gibleed",
            "mu": -0.35,
            "tau2": 0.02,
        },
        "sites": {
            "site_a": {"path": "site_a"},
            "site_b": {"dir": "site_b"},
        },
    }
    (net_dir / "network_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    man_oracle = NetworkOracleHandle.from_directory(net_dir)
    assert man_oracle.site_ids == ("site_a", "site_b")
    assert man_oracle.superpopulation_params == {
        "pathway": "oa_nsaid_gibleed",
        "mu": -0.35,
        "tau2": 0.02,
    }
    rep_man = man_oracle.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        scale="log_hr",
    )
    assert rep_man.superpopulation_mu == pytest.approx(-0.35, abs=1e-12)
    assert rep_man.superpopulation_tau2 == pytest.approx(0.02, abs=1e-12)

    # Unrelated outcome must NOT inherit oa_nsaid_gibleed superpopulation params
    rep_stroke = man_oracle.network_true_effect(
        outcome="stroke",
        target="doac",
        comparator="warfarin",
        scale="log_hr",
    )
    assert rep_stroke.superpopulation_mu is None
    assert rep_stroke.superpopulation_tau2 is None

    # Missing directory and empty directory raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        NetworkOracleHandle.from_directory(tmp_path / "does_not_exist")
    empty_dir = tmp_path / "empty_net"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        NetworkOracleHandle.from_directory(empty_dir)

    # Malformed manifest raises SpecificationError
    bad_dir = tmp_path / "bad_manifest"
    bad_dir.mkdir()
    (bad_dir / "network_manifest.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(SpecificationError):
        NetworkOracleHandle.from_directory(bad_dir)


def test_ten_site_random_effects_superpopulation_recovery(tmp_path: Path) -> None:
    """10-site random-effects simulation (mu=-0.35, tau2=0.04) recovers exact per-site log-HRs."""
    mu_true = -0.35
    tau2_true = 0.04
    tau_true = math.sqrt(tau2_true)

    # Draw 10 site random effects from N(mu_true, tau2_true) with standardized sample variance tau2
    rng = np.random.default_rng(202604)
    z = rng.standard_normal(10)
    z = (z - float(np.mean(z))) / float(np.std(z, ddof=1))
    site_log_hrs = [float(mu_true + tau_true * zi) for zi in z]
    assert float(np.var(site_log_hrs, ddof=1)) == pytest.approx(tau2_true, abs=1e-12)

    net_dir = tmp_path / "re_10sites"
    net_dir.mkdir()
    manifest_sites: dict[str, dict[str, str]] = {}

    for idx, theta_s in enumerate(site_log_hrs):
        sid = f"re_site_{idx:02d}"
        site_dir = net_dir / sid
        osim.Simulation(
            population=Population(
                n=60,
                calendar=("2018-01-01", "2022-12-31"),
                person_id_offset=idx * 1_000,
            ),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0, negative_control_count=0
            ).with_override("oa_nsaid_gibleed", true_log_hr=theta_s),
            site=SiteProfile.preset("gp", cdm_source_name=f"omopsim_{sid}"),
            dgp_version=2,
            seed=9000 + idx,
        ).generate(site_dir, oracle=True).close()
        manifest_sites[sid] = {"path": sid}

    manifest = {
        "schema_version": 1,
        "mode": "independent",
        "superpopulation_params": {
            "pathway": "oa_nsaid_gibleed",
            "mu": mu_true,
            "tau2": tau2_true,
        },
        "sites": manifest_sites,
    }
    (net_dir / "network_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    net = NetworkOracleHandle.from_directory(net_dir)
    assert len(net) == 10

    report = net.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        scale="log_hr",
        weighting="equal",
    )
    assert report.n_sites == 10
    assert report.superpopulation_mu == pytest.approx(-0.35, abs=1e-12)
    assert report.superpopulation_tau2 == pytest.approx(0.04, abs=1e-12)
    assert report.sample_variance == pytest.approx(tau2_true, abs=1e-12)
    # Finite dispersion = ((K - 1) / K) * sample_variance under equal weights
    assert report.finite_weighted_dispersion == pytest.approx(0.9 * tau2_true, abs=1e-12)
    assert report.finite_weighted_mean == pytest.approx(mu_true, abs=1e-12)
    assert report.der_simonian_laird_tau2 is None

    for s_sum, expected_lhr in zip(report.per_site, site_log_hrs, strict=True):
        assert s_sum.effect == pytest.approx(expected_lhr, abs=1e-12)
        assert s_sum.structural_log_hr == pytest.approx(expected_lhr, abs=1e-12)
        assert s_sum.se_mc == 0.0


def test_network_oracle_validation_errors(tmp_path: Path) -> None:
    """Verify loud SpecificationError guards on invalid handles, args, cohorts, and r0 == 0."""
    # Empty handles
    with pytest.raises(SpecificationError):
        NetworkOracleHandle({})

    # Non-OracleHandle value
    with pytest.raises(SpecificationError):
        NetworkOracleHandle({"bad": "not_a_handle"})  # type: ignore[dict-item]

    # Build a small 2-site network for method-level validation
    handles: dict[str, OracleHandle] = {}
    for idx, sid in enumerate(("s1", "s2")):
        d = tmp_path / sid
        osim.Simulation(
            population=Population(n=80, calendar=("2018-01-01", "2020-12-31")),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0, negative_control_count=0
            ),
            site=SiteProfile.preset("gp", cdm_source_name=f"src_{sid}"),
            dgp_version=2,
            seed=700 + idx,
        ).generate(d, oracle=True).close()
        handles[sid] = OracleHandle.open(d)

    net = NetworkOracleHandle(handles)
    valid_cohorts = {
        "s1": {"person_id": [1, 2, 3, 4, 5], "cohort_start_date": ["2019-01-01"] * 5},
        "s2": {"person_id": [1, 2, 3, 4, 5], "cohort_start_date": ["2019-01-01"] * 5},
    }

    # Unknown site ID in cohorts_by_site
    with pytest.raises(SpecificationError, match="Unknown site_id"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site={"unknown_site": valid_cohorts["s1"]},
        )

    # Invalid scale
    with pytest.raises(SpecificationError, match="Invalid scale"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=valid_cohorts,
            scale="odds_ratio",  # type: ignore[arg-type]
        )

    # Invalid weighting
    with pytest.raises(SpecificationError, match="Invalid weighting"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=valid_cohorts,
            weighting="random",  # type: ignore[arg-type]
        )

    # Missing cohorts_by_site for non-log_hr scale
    with pytest.raises(SpecificationError, match="cohorts_by_site is required"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            scale="risk_difference",
        )

    # Non-positive horizon_days
    with pytest.raises(SpecificationError, match="horizon_days"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=valid_cohorts,
            horizon_days=0.0,
        )

    # Invalid custom weights (negative, missing site, unknown site)
    with pytest.raises(SpecificationError):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=valid_cohorts,
            weights={"s1": -1.0, "s2": 1.0},
        )
    with pytest.raises(SpecificationError):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=valid_cohorts,
            weights={"s1": 1.0},
        )
    with pytest.raises(SpecificationError):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=valid_cohorts,
            weights={"s1": 1.0, "s2": 1.0, "bogus": 1.0},
        )

    # Skipping one empty cohort succeeds, all empty cohorts raises SpecificationError
    empty_coh = {"person_id": [], "cohort_start_date": []}
    rep_partial = net.network_true_effect(
        outcome="gi_bleed",
        target="celecoxib",
        comparator="non_selective_nsaid",
        cohorts_by_site={"s1": valid_cohorts["s1"], "s2": empty_coh},
        scale="risk_difference",
    )
    assert rep_partial.n_sites == 1
    assert rep_partial.sample_variance is None
    assert rep_partial.der_simonian_laird_tau2 is None

    with pytest.raises(SpecificationError, match="empty"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site={"s1": empty_coh, "s2": empty_coh},
            scale="risk_difference",
        )

    # Zero comparator risk (r0 == 0 at calendar_end -> zero remaining follow-up) fails loudly
    zero_risk_cohorts = {
        "s1": {"person_id": [1, 2, 3], "cohort_start_date": ["2020-12-31"] * 3},
        "s2": {"person_id": [1, 2, 3], "cohort_start_date": ["2020-12-31"] * 3},
    }
    with pytest.raises(SpecificationError, match="risk_ratio is undefined"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=zero_risk_cohorts,
            scale="risk_ratio",
        )
    with pytest.raises(SpecificationError, match="log_risk_ratio is undefined"):
        net.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=zero_risk_cohorts,
            scale="log_risk_ratio",
        )
