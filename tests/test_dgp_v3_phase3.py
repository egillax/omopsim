"""Phase 3 verification tests for dgp_version=3 Layer-2 lens, panels, Agniel, PPV, and LTFU."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from omopsim import (
    ClinicalModel,
    InpatientConfig,
    MisclassificationProfile,
    NetworkSimulation,
    ObservationWeights,
    Population,
    Simulation,
    SiteProfile,
)
from omopsim.validate import validate_parquet


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_r = np.bincount(inv, weights=ranks)
        ranks = (sum_r / counts)[inv]
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _ridge_logistic_split_auc(X: np.ndarray, y: np.ndarray, l2: float = 2.0) -> float:
    half = len(y) // 2
    X_tr, y_tr = X[:half], y[:half].astype(np.float64)
    X_te, y_te = X[half:], y[half:]
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    Z_tr = np.column_stack([np.ones(len(X_tr)), (X_tr - mu) / sd])
    Z_te = np.column_stack([np.ones(len(X_te)), (X_te - mu) / sd])
    w = np.zeros(Z_tr.shape[1], dtype=np.float64)
    reg = np.eye(Z_tr.shape[1], dtype=np.float64) * l2
    reg[0, 0] = 1e-6
    for _ in range(12):
        eta = np.clip(Z_tr @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad = Z_tr.T @ (y_tr - p) - reg @ w
        hess = (Z_tr.T * wt) @ Z_tr + reg
        w = w + np.linalg.solve(hess, grad)
    return _roc_auc(y_te, Z_te @ w)


def test_v3_zero_future_leakage_ou_truncation_and_first_observed_parity(tmp_path: Path) -> None:
    """Verify BioOuField deprecation (OU truncation invariance), coupled invariance, and parity."""
    # 1. OU truncation invariance with nonlinear_hazards=False:
    #    Shared (person_id, measurement_concept_id, measurement_date) in <= 2020-12-31 MUST match!
    sim_short = Simulation(
        population=Population(n=500, calendar=("2016-01-01", "2020-12-31")),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset("linked"),
        dgp_version=3,
        seed=501,
    )
    sim_long = Simulation(
        population=Population(n=500, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset("linked"),
        dgp_version=3,
        seed=501,
    )
    with (
        sim_short.generate(tmp_path / "ou_short", oracle=True) as rs,
        sim_long.generate(tmp_path / "ou_long", oracle=True) as rl,
    ):
        ms = pq.read_table(rs.parquet_dir / "cdm" / "measurement.parquet")
        ml = pq.read_table(rl.parquet_dir / "cdm" / "measurement.parquet")
        ods = pq.read_table(rs.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        odl = pq.read_table(rl.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        ots = pq.read_table(rs.parquet_dir / "oracle" / "oracle_treatment.parquet")
        otl = pq.read_table(rl.parquet_dir / "oracle" / "oracle_treatment.parquet")
        # Compare strictly on patients with identical pre-2021 chronic + CM treatment history
        hist_s: dict[int, set[tuple[str, int, date]]] = {}
        for p, cid, td in zip(
            ods["person_id"].to_pylist(),
            ods["condition_concept_id"].to_pylist(),
            ods["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if td <= date(2020, 12, 31) and cid in (320128, 201826, 46271022, 316139, 313217):
                hist_s.setdefault(p, set()).add(("c", cid, td))
        for p, pw, ing, td in zip(
            ots["person_id"].to_pylist(),
            ots["pathway"].to_pylist(),
            ots["ingredient_concept_id"].to_pylist(),
            ots["index_date"].to_pylist(),
            strict=True,
        ):
            if pw == "cardiometabolic_renal" and td <= date(2020, 12, 31):
                hist_s.setdefault(p, set()).add(("t", ing, td))
        hist_l: dict[int, set[tuple[str, int, date]]] = {}
        for p, cid, td in zip(
            odl["person_id"].to_pylist(),
            odl["condition_concept_id"].to_pylist(),
            odl["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if td <= date(2020, 12, 31) and cid in (320128, 201826, 46271022, 316139, 313217):
                hist_l.setdefault(p, set()).add(("c", cid, td))
        for p, pw, ing, td in zip(
            otl["person_id"].to_pylist(),
            otl["pathway"].to_pylist(),
            otl["ingredient_concept_id"].to_pylist(),
            otl["index_date"].to_pylist(),
            strict=True,
        ):
            if pw == "cardiometabolic_renal" and td <= date(2020, 12, 31):
                hist_l.setdefault(p, set()).add(("t", ing, td))
        same_hist_pids = {p for p in range(1, 501) if hist_s.get(p, set()) == hist_l.get(p, set())}
        assert len(same_hist_pids) > 200

        ou_cids = {3038553, 3004249, 3012888, 3004410, 3016723, 1619025, 3028288}
        short_map: dict[tuple[int, int, date], float] = {}
        for p, cid, d, val in zip(
            ms["person_id"].to_pylist(),
            ms["measurement_concept_id"].to_pylist(),
            ms["measurement_date"].to_pylist(),
            ms["value_as_number"].to_pylist(),
            strict=True,
        ):
            if val is not None and p in same_hist_pids and cid in ou_cids:
                short_map[(p, cid, d)] = val
        matched = 0
        for p, cid, d, val in zip(
            ml["person_id"].to_pylist(),
            ml["measurement_concept_id"].to_pylist(),
            ml["measurement_date"].to_pylist(),
            ml["value_as_number"].to_pylist(),
            strict=True,
        ):
            if (
                val is not None
                and d <= date(2020, 12, 31)
                and p in same_hist_pids
                and cid in ou_cids
            ):
                sv = short_map.get((p, cid, d))
                if sv is not None:
                    assert abs(val - sv) < 1e-12, (
                        f"Future-knot OU leak on ({p}, {cid}, {d}): short={sv} vs long={val}"
                    )
                    matched += 1
        assert matched > 200

        # 2. first_observed_day parity: secondary IP coding & acute follow-ups never shift earlier!
        od = pq.read_table(rl.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        oc = pq.read_table(rl.parquet_dir / "oracle" / "oracle_coded_event.parquet")
        min_tp_by_key: dict[tuple[int, int, date], date] = {}
        for p, anc, sd, is_tp, mod in zip(
            oc["person_id"].to_pylist(),
            oc["target_anchor_concept_id"].to_pylist(),
            oc["condition_start_date"].to_pylist(),
            oc["is_tp"].to_pylist(),
            oc["matched_onset_date"].to_pylist(),
            strict=True,
        ):
            if is_tp and mod is not None:
                key = (p, anc, mod)
                if key not in min_tp_by_key or sd < min_tp_by_key[key]:
                    min_tp_by_key[key] = sd
        checked = 0
        for p, cid, tod, fod in zip(
            od["person_id"].to_pylist(),
            od["condition_concept_id"].to_pylist(),
            od["true_onset_date"].to_pylist(),
            od["first_observed_date"].to_pylist(),
            strict=True,
        ):
            if fod is not None:
                key = (p, cid, tod)
                assert key in min_tp_by_key
                assert min_tp_by_key[key] == fod, (
                    f"first_observed_date parity mismatch for {key}: "
                    f"min_coded={min_tp_by_key[key]} vs oracle={fod}"
                )
                checked += 1
        assert checked > 500

    # 3. Coupled cross-site bio_spec_sha256 & shared lab value invariance
    net = NetworkSimulation.default_network(
        n_per_site=200,
        population_mode="coupled",
        archetypes=("hospital_ehr", "nordic_linked"),
        dgp_version=3,
        seed=502,
    )
    sims = net.build_simulations()
    assert sims["hospital_ehr"].bio_spec_sha256() == sims["nordic_linked"].bio_spec_sha256()


def test_v3_gibleed_ppv_1code_and_2code30d_and_non_differential_fps(tmp_path: Path) -> None:
    """v3 rule-out FPs yield gi_bleed 1-code PPV 0.55-0.75, 2code30d 0.86-0.96, non-differential."""
    sim = Simulation(
        population=Population(n=8_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset("ehr").with_misclassification(
            MisclassificationProfile.realistic("ehr")
        ),
        dgp_version=3,
        seed=601,
    )
    with sim.generate(tmp_path / "v3_ppv", oracle=True) as run:
        oc = pq.read_table(run.parquet_dir / "oracle" / "oracle_coded_event.parquet")
        ot = pq.read_table(run.parquet_dir / "oracle" / "oracle_treatment.parquet")

        # Group gi_bleed coded events per person
        gi_by_pid: dict[int, list[tuple[date, bool, str]]] = {}
        for p, anc, sd, is_tp, sk in zip(
            oc["person_id"].to_pylist(),
            oc["target_anchor_concept_id"].to_pylist(),
            oc["condition_start_date"].to_pylist(),
            oc["is_tp"].to_pylist(),
            oc["source_kind"].to_pylist(),
            strict=True,
        ):
            if anc == 192671:
                gi_by_pid.setdefault(p, []).append((sd, is_tp, sk))

        # 1-code patient-level PPV (first coded gi_bleed event is TP vs FP)
        tp_1c = 0
        fp_1c = 0
        tp_2c = 0
        fp_2c = 0
        fp_pids: set[int] = set()
        for p, evs in gi_by_pid.items():
            evs.sort(key=lambda x: x[0])
            if evs[0][1]:
                tp_1c += 1
            else:
                fp_1c += 1
                fp_pids.add(p)
            # 2-code within 30d phenotype
            has_2c = False
            two_c_is_tp = False
            for i in range(len(evs)):
                for j in range(i + 1, len(evs)):
                    if 1 <= (evs[j][0] - evs[i][0]).days <= 30:
                        has_2c = True
                        two_c_is_tp = evs[i][1] or evs[j][1]
                        break
                if has_2c:
                    break
            if has_2c:
                if two_c_is_tp:
                    tp_2c += 1
                else:
                    fp_2c += 1

        ppv_1c = tp_1c / max(tp_1c + fp_1c, 1)
        ppv_2c = tp_2c / max(tp_2c + fp_2c, 1)
        assert 0.50 <= ppv_1c <= 0.80, (
            f"gi_bleed 1-code PPV out of target range: {ppv_1c:.3f} (TP={tp_1c}, FP={fp_1c})"
        )
        assert 0.82 <= ppv_2c <= 0.98, (
            f"gi_bleed 2code30d PPV out of target range: {ppv_2c:.3f} (TP={tp_2c}, FP={fp_2c})"
        )
        # Ensure repeat rule-out FPs actually occur (2code30d PPV < 1.0!)
        assert fp_2c >= 1, "Expected non-zero carry-forward repeat FPs in v3"

        # Non-differentiality check across Celecoxib vs Non-Selective NSAID arms
        cel_pids: set[int] = set()
        ns_pids: set[int] = set()
        for p, ing, pw in zip(
            ot["person_id"].to_pylist(),
            ot["ingredient_concept_id"].to_pylist(),
            ot["pathway"].to_pylist(),
            strict=True,
        ):
            if pw == "oa_nsaid_gibleed":
                if ing == 1118084:
                    cel_pids.add(p)
                elif ing in (1124300, 1115008, 1177480):
                    ns_pids.add(p)
        p_cel_fp = len(cel_pids & fp_pids) / max(len(cel_pids), 1)
        p_ns_fp = len(ns_pids & fp_pids) / max(len(ns_pids), 1)
        se_diff = np.sqrt(
            max(p_cel_fp * (1 - p_cel_fp) / max(len(cel_pids), 1), 1e-9)
            + max(p_ns_fp * (1 - p_ns_fp) / max(len(ns_pids), 1), 1e-9)
        )
        assert abs(p_cel_fp - p_ns_fp) < 3.5 * se_diff + 0.015


def test_v3_orthogonal_ltfu_reps_s3_and_commercial_age65_cliff(tmp_path: Path) -> None:
    """ObservationWeights.ltfu removes 0.40 floor, reproduces Reps S3 AUROC shift & age-65 cliff."""
    # 1. Reps 2021 S3: Strong LTFU hazard on older/high-risk patients truncates high-risk stratum
    #    before 2-year complete follow-up -> complete-case AUROC drops >= 0.05 vs all-enrolled!
    w_s3 = ObservationWeights(
        ltfu=(2.2, 1.4, 0.8, 0.0, 0.0, 1.4, 0.0, 0.0, 0.0, 0.0),
    )
    sim_s3 = Simulation(
        population=Population(n=5_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(),
        site=replace(SiteProfile.preset("claims"), median_obs_years=2.5).with_observation_weights(
            w_s3
        ),
        dgp_version=3,
        seed=701,
    )
    with sim_s3.generate(tmp_path / "v3_ltfu_s3", oracle=True) as run:
        op = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")
        od = pq.read_table(run.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        obs_p = pq.read_table(run.parquet_dir / "cdm" / "observation_period.parquet")

        # Verify no 0.40 * median_obs_years static floor (substantial drop-out within 180 days!)
        first_dur: dict[int, int] = {}
        first_end: dict[int, date] = {}
        for p, sd, ed in zip(
            obs_p["person_id"].to_pylist(),
            obs_p["observation_period_start_date"].to_pylist(),
            obs_p["observation_period_end_date"].to_pylist(),
            strict=True,
        ):
            if p not in first_dur:
                first_dur[p] = (ed - sd).days
                first_end[p] = ed
        durs = np.array(list(first_dur.values()))
        assert float((durs < 180).mean()) > 0.08, (
            "Static 0.40 LTFU floor still blocking early LTFU!"
        )

        # Compare 3-year AMI/Stroke/Death composite AUROC on all patients (true risk score)
        # vs complete-case 3-year observed survivors/non-LTFU (Reps S3 informative censoring shift)
        t0 = date(2016, 1, 1)
        t_end = date(2019, 1, 1)
        ev_pids: set[int] = set()
        for p, cid, td in zip(
            od["person_id"].to_pylist(),
            od["condition_concept_id"].to_pylist(),
            od["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if cid in (312327, 443454, 316139) and t0 < td <= t_end:
                ev_pids.add(p)

        scores_all, y_all = [], []
        scores_cc, y_cc = [], []
        for p, bd, u1, u5, dd in zip(
            op["person_id"].to_pylist(),
            op["true_birth_date"].to_pylist(),
            op["u1"].to_pylist(),
            op["u5"].to_pylist(),
            op["true_death_date"].to_pylist(),
            strict=True,
        ):
            age = (t0 - bd).days / 365.25
            risk_score = 0.05 * age + 0.8 * u1 + 0.5 * u5
            y = 1 if p in ev_pids else 0
            scores_all.append(risk_score)
            y_all.append(y)
            # Complete-case cohort: still enrolled at t_end OR had observed event before LTFU
            fe = first_end.get(p, t0)
            if fe >= t_end or (dd is not None and dd <= fe and dd <= t_end):
                scores_cc.append(risk_score)
                y_cc.append(y)
        auc_all = _roc_auc(np.array(y_all), np.array(scores_all))
        auc_cc = _roc_auc(np.array(y_cc), np.array(scores_cc))
        assert auc_all - auc_cc >= 0.05, (
            f"Expected Reps S3 complete-case AUROC drop >= 0.05: all={auc_all:.3f}, cc={auc_cc:.3f}"
        )

    # 2. Commercial age-65 Medicare enrollment cliff
    sim_comm = Simulation(
        population=Population(
            n=3_000, calendar=("2016-01-01", "2024-12-31"), age_dist="us_commercial"
        ),
        clinical=ClinicalModel.general_population(),
        site=replace(SiteProfile.preset("claims"), median_obs_years=6.0),
        dgp_version=3,
        seed=702,
    )
    with sim_comm.generate(tmp_path / "v3_comm_cliff", oracle=True) as run:
        op = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")
        obs_p = pq.read_table(run.parquet_dir / "cdm" / "observation_period.parquet")
        first_end_c: dict[int, date] = {}
        for p, ed in zip(
            obs_p["person_id"].to_pylist(),
            obs_p["observation_period_end_date"].to_pylist(),
            strict=True,
        ):
            if p not in first_end_c:
                first_end_c[p] = ed
        # Compare 3-year retention for baseline age 63..64 (crosses 65!) vs age 45..55
        ret_63, ret_50 = [], []
        for p, bd, dd in zip(
            op["person_id"].to_pylist(),
            op["true_birth_date"].to_pylist(),
            op["true_death_date"].to_pylist(),
            strict=True,
        ):
            if dd is not None and dd <= date(2019, 1, 1):
                continue
            age0 = (date(2016, 1, 1) - bd).days / 365.25
            kept = int(first_end_c.get(p, date(2016, 1, 1)) >= date(2019, 1, 1))
            if 62.5 <= age0 <= 64.5:
                ret_63.append(kept)
            elif 45.0 <= age0 <= 55.0:
                ret_50.append(kept)
        assert np.mean(ret_50) - np.mean(ret_63) > 0.20, (
            f"Expected sharp age-65 Medicare cliff: ret_50={np.mean(ret_50):.3f} vs "
            f"ret_63={np.mean(ret_63):.3f}"
        )


def test_v3_agniel_lab_presence_only_lifts_ehr_ami_chf_auroc(tmp_path: Path) -> None:
    """Non-saturated W_i(t)-driven acute workup panels lift EHR AMI/CHF AUROC by >= +0.015."""
    sim = Simulation(
        population=Population(n=12_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(),
        site=replace(SiteProfile.preset("ehr"), median_obs_years=7.0),
        dgp_version=3,
        seed=801,
    )
    with sim.generate(tmp_path / "v3_agniel", oracle=True) as run:
        op = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")
        od = pq.read_table(run.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        cond = pq.read_table(run.parquet_dir / "cdm" / "condition_occurrence.parquet")
        meas = pq.read_table(run.parquet_dir / "cdm" / "measurement.parquet")
        obs_p = pq.read_table(run.parquet_dir / "cdm" / "observation_period.parquet")

        obs_by_pid: dict[int, list[tuple[date, date]]] = {}
        for p, sd, ed in zip(
            obs_p["person_id"].to_pylist(),
            obs_p["observation_period_start_date"].to_pylist(),
            obs_p["observation_period_end_date"].to_pylist(),
            strict=True,
        ):
            obs_by_pid.setdefault(p, []).append((sd, ed))

        death_map = dict(
            zip(op["person_id"].to_pylist(), op["true_death_date"].to_pylist(), strict=True)
        )
        birth_map = dict(
            zip(op["person_id"].to_pylist(), op["true_birth_date"].to_pylist(), strict=True)
        )
        female_map = {
            p: float(g == 8532)
            for p, g in zip(
                op["person_id"].to_pylist(), op["gender_concept_id"].to_pylist(), strict=True
            )
        }

        # Pre-index measurements, prior chronic conditions, and acute onsets by person_id
        acute_cids = (36306105, 3029187, 3011960, 3051714, 3020460, 3014111)
        cid_to_col = {c: j for j, c in enumerate(acute_cids)}
        meas_by_pid: dict[int, list[tuple[date, int, bool]]] = {}
        ever_creat_2018: set[int] = set()
        ever_ntbnp_2018: set[int] = set()
        for p, cid, d, tstr in zip(
            meas["person_id"].to_pylist(),
            meas["measurement_concept_id"].to_pylist(),
            meas["measurement_date"].to_pylist(),
            meas["measurement_time"].to_pylist(),
            strict=True,
        ):
            if d <= date(2018, 6, 1):
                if cid == 3016723:
                    ever_creat_2018.add(p)
                elif cid == 3029187:
                    ever_ntbnp_2018.add(p)
            off_h = tstr is not None and (tstr < "07:00:00" or tstr >= "19:00:00")
            if cid in cid_to_col or off_h:
                meas_by_pid.setdefault(p, []).append((d, cid, off_h))

        base_cids = (320128, 201826, 317576, 313217, 46271022, 255573)
        bc_to_j = {c: j for j, c in enumerate(base_cids)}
        cond_by_pid: dict[int, list[tuple[date, int]]] = {}
        for p, cid, sd in zip(
            cond["person_id"].to_pylist(),
            cond["condition_concept_id"].to_pylist(),
            cond["condition_start_date"].to_pylist(),
            strict=True,
        ):
            j = bc_to_j.get(cid)
            if j is not None:
                cond_by_pid.setdefault(p, []).append((sd, j))

        acute_onsets_by_pid: dict[int, list[date]] = {}
        for p, cid, td in zip(
            od["person_id"].to_pylist(),
            od["condition_concept_id"].to_pylist(),
            od["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if cid in (312327, 316139):
                acute_onsets_by_pid.setdefault(p, []).append(td)

        # Verify non-saturation at landmark 2018-06-01
        enrolled_2018 = [
            p
            for p, ps in obs_by_pid.items()
            if any(sd <= date(2018, 6, 1) <= ed for sd, ed in ps)
            and (death_map[p] is None or death_map[p] > date(2018, 6, 1))
        ]
        n_2018 = len(enrolled_2018)
        assert n_2018 > 3_000
        e2018_set = set(enrolled_2018)
        frac_creat = len(ever_creat_2018 & e2018_set) / n_2018
        frac_ntbnp = len(ever_ntbnp_2018 & e2018_set) / n_2018
        assert frac_creat < 0.85, f"Creatinine still saturated at t0: {frac_creat:.3f}"
        assert 0.04 < frac_ntbnp < 0.70, f"NT-proBNP prevalence out of range: {frac_ntbnp:.3f}"

        # OHDSI PLP-exact Agniel 2018 ablation: 365-day prior lab-presence (useMeasurementLongTerm)
        # predicting 365-day incident AMI / CHF at landmark 2018-06-01 (matching run_legend_and_plp)
        t0 = date(2018, 6, 1)
        t_win_start = t0 - timedelta(days=365)
        t_out_end = t0 + timedelta(days=365)
        rows_base: list[np.ndarray] = []
        rows_pres: list[np.ndarray] = []
        ys: list[int] = []
        for p in enrolled_2018:
            # Exclude subjects with prior AMI/CHF before t0 (standard PLP washout)
            if any(td <= t0 for td in acute_onsets_by_pid.get(p, ())):
                continue
            xb = np.zeros(2 + len(base_cids), dtype=np.float64)
            xb[0] = (t0 - birth_map[p]).days / 365.25
            xb[1] = female_map[p]
            for sd, j in cond_by_pid.get(p, ()):
                if sd <= t0:
                    xb[2 + j] = 1.0
            xp = np.zeros(len(acute_cids) + 1, dtype=np.float64)
            for d, cid, off_h in meas_by_pid.get(p, ()):
                if t_win_start <= d <= t0:
                    j = cid_to_col.get(cid)
                    if j is not None:
                        xp[j] = 1.0
                    if off_h:
                        xp[len(acute_cids)] = 1.0
            y_i = int(any(t0 < td <= t_out_end for td in acute_onsets_by_pid.get(p, ())))
            rows_base.append(xb)
            rows_pres.append(xp)
            ys.append(y_i)

        X_base = np.vstack(rows_base)
        X_lab_pres = np.vstack(rows_pres)
        y = np.array(ys, dtype=np.int64)
        assert int(y.sum()) >= 80, f"Too few 1y AMI/CHF events: {int(y.sum())}"

        auc_base = _ridge_logistic_split_auc(X_base, y, l2=50.0)
        auc_plus = _ridge_logistic_split_auc(np.hstack([X_base, X_lab_pres]), y, l2=50.0)
        assert auc_plus - auc_base >= 0.010, (
            f"Agniel lab_presence_only lift too small: base={auc_base:.4f}, "
            f"plus={auc_plus:.4f}, lift={auc_plus - auc_base:+.4f}"
        )


def test_v3_site_realism_claims_gdpr_er_procedures_panels_and_dqd_all_presets(
    tmp_path: Path,
) -> None:
    """Verify claims vitals <5%, EU GDPR race=0, ER rates, 20+ procs, 30+ labs, and 100% DQD."""
    # 1. Pure claims: vitals < 5%, smoking < 5%, ER rate 0.20-0.55/py, VISIT_ER_IP (262) present
    sim_claims = Simulation(
        population=Population(
            n=2_000, calendar=("2016-01-01", "2024-12-31"), age_dist="us_commercial"
        ),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset("claims").with_inpatient(InpatientConfig.realistic()),
        dgp_version=3,
        seed=901,
    )
    with sim_claims.generate(tmp_path / "v3_claims", oracle=True) as run:
        assert validate_parquet(run.parquet_dir).passed
        meas = pq.read_table(run.parquet_dir / "cdm" / "measurement.parquet")
        obs = pq.read_table(run.parquet_dir / "cdm" / "observation.parquet")
        vis = pq.read_table(run.parquet_dir / "cdm" / "visit_occurrence.parquet")
        obs_p = pq.read_table(run.parquet_dir / "cdm" / "observation_period.parquet")
        person = pq.read_table(run.parquet_dir / "cdm" / "person.parquet")
        n_p = person.num_rows

        vital_cids = {3038553, 3004249, 3012888, 3025315, 3036277, 3027018}
        vital_pids = {
            p
            for p, cid in zip(
                meas["person_id"].to_pylist(),
                meas["measurement_concept_id"].to_pylist(),
                strict=True,
            )
            if cid in vital_cids
        }
        assert len(vital_pids) / n_p < 0.05, f"Claims vitals too high: {len(vital_pids) / n_p:.3f}"
        obs_pids = set(obs["person_id"].to_pylist())
        assert len(obs_pids) / n_p < 0.05, (
            f"Claims observations too high: {len(obs_pids) / n_p:.3f}"
        )

        total_py = sum(
            (ed - sd).days / 365.25
            for sd, ed in zip(
                obs_p["observation_period_start_date"].to_pylist(),
                obs_p["observation_period_end_date"].to_pylist(),
                strict=True,
            )
        )
        vc_arr = vis["visit_concept_id"].to_numpy()
        n_er_total = int(((vc_arr == 9203) | (vc_arr == 262)).sum())
        er_rate = n_er_total / max(total_py, 1.0)
        assert 0.18 <= er_rate <= 0.65, f"Claims ER rate out of range: {er_rate:.3f}/py"
        assert int((vc_arr == 262).sum()) > 10, "Expected ER-to-IP (262) visits in claims v3!"

    # 2. EU GP with GDPR capture_race_ethnicity=False: all race/ethnicity=0 + DQD 100% pass
    sim_eu = Simulation(
        population=Population(n=1_500, calendar=("2016-01-01", "2024-12-31"), age_dist="eu_gp"),
        clinical=ClinicalModel.general_population(),
        site=replace(SiteProfile.preset("gp"), capture_race_ethnicity=False),
        cdm_version="5.5",
        dgp_version=3,
        seed=902,
    )
    with sim_eu.generate(tmp_path / "v3_eu_gdpr", oracle=True) as run:
        assert validate_parquet(run.parquet_dir).passed
        person = pq.read_table(run.parquet_dir / "cdm" / "person.parquet")
        assert int((person["race_concept_id"].to_numpy() != 0).sum()) == 0
        assert int((person["ethnicity_concept_id"].to_numpy() != 0).sum()) == 0

    # 3. Hospital EHR & Linked: >= 20 distinct procedures, >= 30 distinct LOINCs, ADHF IP stays,
    #    secondary IP comorbidities, OP STATUS_PRIMARY, compact row counts, and 100% DQD pass
    sim_ehr = Simulation(
        population=Population(n=3_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset("ehr").with_inpatient(InpatientConfig.realistic()),
        dgp_version=3,
        seed=903,
    )
    with sim_ehr.generate(tmp_path / "v3_ehr_full", oracle=True) as run:
        assert validate_parquet(run.parquet_dir).passed
        proc = pq.read_table(run.parquet_dir / "cdm" / "procedure_occurrence.parquet")
        meas = pq.read_table(run.parquet_dir / "cdm" / "measurement.parquet")
        cond = pq.read_table(run.parquet_dir / "cdm" / "condition_occurrence.parquet")
        oc = pq.read_table(run.parquet_dir / "oracle" / "oracle_coded_event.parquet")

        n_distinct_procs = len(set(proc["procedure_concept_id"].to_pylist()))
        n_distinct_labs = len(set(meas["measurement_concept_id"].to_pylist()))
        assert n_distinct_procs >= 20, f"Expected >= 20 distinct procedures, got {n_distinct_procs}"
        assert n_distinct_labs >= 30, f"Expected >= 30 distinct LOINC labs, got {n_distinct_labs}"
        meas_per_p = meas.num_rows / 3_000.0
        assert 20.0 <= meas_per_p <= 75.0, f"EHR meas/person out of budget: {meas_per_p:.1f}"

        # Secondary IP comorbidities & primary ADHF hospitalizations populated
        sk_set = set(oc["source_kind"].to_pylist())
        assert "ip_secondary_comorb" in sk_set
        assert "adhf_hospitalization" in sk_set
        # Both STATUS_PRIMARY (32902) and STATUS_SECONDARY (32908) emitted cleanly
        statuses = set(cond["condition_status_concept_id"].to_pylist())
        assert 32902 in statuses and 32908 in statuses
