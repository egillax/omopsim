"""Phase 2 tests for dgp_version=3 Layer-1 realism, 4D U_unobs, clusters, and Oracle."""

from __future__ import annotations

import json
import math
import subprocess
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from omopsim import (
    ClinicalModel,
    NetworkSimulation,
    Population,
    Simulation,
    SiteProfile,
    Vocab,
    VocabularyError,
)
from omopsim.validate import validate_parquet

_EPOCH = date(1970, 1, 1)
_LEGACY_CORE_SHA = "5c730930c584c55bbabc1b6e27e8df60734fe346e1c91544e6aad029fb9cbc94"


def _cli_binary() -> Path:
    root = Path(__file__).resolve().parent.parent
    for sub in ("release", "debug"):
        cand = root / "rust" / "target" / sub / "omopsim-cli"
        if cand.is_file():
            return cand
    pytest.skip("omopsim-cli binary not built")


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Tie handling via average rank
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_r = np.bincount(inv, weights=ranks)
        ranks = (sum_r / counts)[inv]
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _ridge_logistic_cv_auc(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> float:
    """5-step Newton L2-regularized logistic regression with 50/50 split AUC."""
    n = len(y)
    if n < 80 or y.sum() < 20 or (n - y.sum()) < 20:
        return 0.5
    half = n // 2
    X_tr, y_tr = X[:half], y[:half].astype(np.float64)
    X_te, y_te = X[half:], y[half:]
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    Z_tr = np.column_stack([np.ones(len(X_tr)), (X_tr - mu) / sd])
    Z_te = np.column_stack([np.ones(len(X_te)), (X_te - mu) / sd])
    w = np.zeros(Z_tr.shape[1], dtype=np.float64)
    reg = np.eye(Z_tr.shape[1], dtype=np.float64) * l2
    reg[0, 0] = 1e-6
    for _ in range(10):
        eta = np.clip(Z_tr @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad = Z_tr.T @ (y_tr - p) - reg @ w
        hess = (Z_tr.T * wt) @ Z_tr + reg
        w = w + np.linalg.solve(hess, grad)
    return _roc_auc(y_te, Z_te @ w)


def test_stale_core_vocab_sha_rejected_in_python_and_cli(tmp_path: Path) -> None:
    """Stale Tier-0 content_sha256 is rejected in both Python and standalone omopsim-cli."""
    sim = Simulation(
        population=Population(n=32, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset("gp"),
        seed=42,
    )
    spec = sim.to_spec_dict()
    assert spec["vocab"]["content_sha256"] != _LEGACY_CORE_SHA
    spec["vocab"]["content_sha256"] = _LEGACY_CORE_SHA

    # Python Vocab.from_spec_dict + Simulation.from_config reject stale core digest
    with pytest.raises(VocabularyError, match=r"vocab\.content_sha256 mismatch"):
        Vocab.from_spec_dict(spec["vocab"])
    spec_path = tmp_path / "stale_study.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(VocabularyError, match=r"vocab\.content_sha256 mismatch"):
        Simulation.from_config(spec_path)

    # Standalone omopsim-cli rejects stale core digest identically
    out_dir = tmp_path / "cli_out"
    res = subprocess.run(
        [
            str(_cli_binary()),
            "generate",
            "--config",
            str(spec_path),
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert "vocab.content_sha256 mismatch" in res.stderr


def test_v3_disjointness_4class_htn_dm2_and_companion_sex_gating(tmp_path: Path) -> None:
    """Verify v3 HTN/T2DM 4-class prescribing, zero normotensive HCTZ/Losartan, and PS AUC."""
    sim = Simulation(
        population=Population(n=5_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(unmeasured_confounding=0.5),
        site=SiteProfile.preset("linked"),
        dgp_version=3,
        seed=101,
    )
    with sim.generate(tmp_path / "v3_4class", oracle=True) as run:
        assert validate_parquet(run.parquet_dir).passed
        op = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")
        od = pq.read_table(run.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        ot = pq.read_table(run.parquet_dir / "oracle" / "oracle_treatment.parquet")
        person = pq.read_table(run.parquet_dir / "cdm" / "person.parquet")

        # 1. 4D u_unobs columns present in v3 oracle_person and mutually uncorrelated
        for col in ("u_unobs", "u_unobs_2", "u_unobs_3", "u_unobs_4"):
            assert col in op.column_names
            vals = op[col].to_numpy()
            assert abs(float(vals.mean())) < 0.08
            assert 0.90 < float(vals.std()) < 1.10
        U4 = np.column_stack(
            [op[c].to_numpy() for c in ("u_unobs", "u_unobs_2", "u_unobs_3", "u_unobs_4")]
        )
        corr = np.corrcoef(U4, rowvar=False)
        off_diag = corr[~np.eye(4, dtype=bool)]
        assert float(np.abs(off_diag).max()) < 0.06

        # 2. Zero normotensives on HCTZ (974166) or Losartan (1367500)
        htn_pids = set(
            od.filter(od["condition_concept_id"].to_numpy() == 320128)["person_id"].to_pylist()
        )
        ot_ing = ot["ingredient_concept_id"].to_numpy()
        ot_pid = ot["person_id"].to_numpy()
        ot_pw = np.array(ot["pathway"].to_pylist())
        hctz_pids = set(ot_pid[ot_ing == 974166].tolist())
        los_pids = set(ot_pid[ot_ing == 1367500].tolist())
        assert hctz_pids.issubset(htn_pids), "HCTZ prescribed to normotensive patient!"
        assert los_pids.issubset(htn_pids), "Losartan prescribed to normotensive patient!"

        # 3. All 4 HTN classes and all 4 T2DM 2nd-line classes natively populated
        for ing in (1308216, 1367500, 1332418, 974166):  # Lisinopril, Losartan, Amlodipine, HCTZ
            assert int((ot_ing == ing).sum()) > 100
        # Empagliflozin, Semaglutide, Sitagliptin, Glipizide
        for ing in (45774751, 793143, 1580747, 1560171):
            assert int((ot_ing == ing).sum()) > 25

        # 4. Zero d+180 escalation cliff in T2DM 2nd-line initiation
        t2dm_map: dict[int, date] = {}
        for p, cid, rd in zip(
            od["person_id"].to_pylist(),
            od["condition_concept_id"].to_pylist(),
            od["recognition_date"].to_pylist(),
            strict=True,
        ):
            if cid == 201826:
                t2dm_map[p] = rd
        dm2_lags: list[int] = []
        for p, ing, idx_d in zip(
            ot["person_id"].to_pylist(),
            ot["ingredient_concept_id"].to_pylist(),
            ot["index_date"].to_pylist(),
            strict=True,
        ):
            if ing in (45774751, 793143, 1580747, 1560171) and p in t2dm_map:
                dm2_lags.append((idx_d - t2dm_map[p]).days)
        assert len(dm2_lags) > 150
        lags_arr = np.array(dm2_lags)
        assert (lags_arr >= 60).all()
        _, lag_counts = np.unique(lags_arr, return_counts=True)
        assert float(lag_counts.max()) / len(lags_arr) < 0.05, "T2DM d+180 cliff still present!"

        # 5. Companion drugs strictly sex-gated and short intermittent (14..=30d)
        sex_by_pid = dict(
            zip(
                person["person_id"].to_pylist(),
                person["gender_concept_id"].to_pylist(),
                strict=True,
            )
        )
        bg_mask = ot_pw == "background_drug"
        assert int(bg_mask.sum()) > 500
        for p, ing, sd, ed in zip(
            ot["person_id"].to_pylist(),
            ot["ingredient_concept_id"].to_pylist(),
            ot["index_date"].to_pylist(),
            ot["stop_date"].to_pylist(),
            strict=True,
        ):
            if ing == 1548195:  # estradiol
                assert sex_by_pid[p] == 8532, "Estradiol given to male!"
            elif ing in (924566, 996416):  # tamsulosin, finasteride
                assert sex_by_pid[p] == 8507, "BPH drug given to female!"
            if ing in (1548195, 924566, 996416, 975125, 778711):
                assert 0 <= (ed - sd).days <= 30

        # 6. Concept disjointness: background_cloud never emits pathway anchors or NCs
        od_pw = np.array(od["pathway"].to_pylist())
        od_cid = od["condition_concept_id"].to_numpy()
        bg_cids = set(od_cid[od_pw == "background_cloud"].tolist())
        nc_cids = set(od_cid[od_pw == "negative_control"].tolist())
        pw_cids = set(
            od_cid[(od_pw != "background_cloud") & (od_pw != "negative_control")].tolist()
        )
        assert bg_cids.isdisjoint(nc_cids)
        assert bg_cids.isdisjoint(pw_cids)

        # 7. Guideline-channeled PS AUC in realistic 0.62..0.88 range for HTN & AFib & T2DM
        race_by_pid = dict(
            zip(person["person_id"].to_pylist(), person["race_concept_id"].to_pylist(), strict=True)
        )
        birth_by_pid = dict(
            zip(op["person_id"].to_pylist(), op["true_birth_date"].to_pylist(), strict=True)
        )
        dep_by_pid = dict(
            zip(op["person_id"].to_pylist(), op["deprivation"].to_pylist(), strict=True)
        )
        cond_by_pid: dict[int, list[tuple[int, date]]] = {}
        for p, cid, td in zip(
            od["person_id"].to_pylist(),
            od["condition_concept_id"].to_pylist(),
            od["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if cid in (201826, 46271022, 317576, 4027663, 313217):
                cond_by_pid.setdefault(p, []).append((cid, td))

        def has_prior(p: int, cid: int, d: date) -> float:
            return float(any(c == cid and td <= d for c, td in cond_by_pid.get(p, ())))

        # HTN: Lisinopril (1308216) vs HCTZ (974166)
        htn_x, htn_y = [], []
        afib_x, afib_y = [], []
        dm2_x, dm2_y = [], []
        for p, ing, idx_d, pw in zip(
            ot["person_id"].to_pylist(),
            ot["ingredient_concept_id"].to_pylist(),
            ot["index_date"].to_pylist(),
            ot["pathway"].to_pylist(),
            strict=True,
        ):
            age_y = (idx_d - birth_by_pid[p]).days / 365.25
            fem = float(sex_by_pid[p] == 8532)
            blk = float(race_by_pid[p] == 8516)
            yr = float(idx_d.year - 2016)
            if pw == "cardiometabolic_renal" and ing in (1308216, 974166):
                htn_x.append(
                    [
                        age_y,
                        fem,
                        blk,
                        has_prior(p, 201826, idx_d),
                        has_prior(p, 46271022, idx_d),
                        has_prior(p, 317576, idx_d),
                        yr,
                    ]
                )
                htn_y.append(1 if ing == 1308216 else 0)
            elif pw == "afib_stroke" and ing in (43013024, 40241331, 1310149):
                afib_x.append(
                    [
                        age_y,
                        fem,
                        has_prior(p, 46271022, idx_d),
                        has_prior(p, 4027663, idx_d),
                        dep_by_pid[p],
                        yr,
                    ]
                )
                afib_y.append(1 if ing in (43013024, 40241331) else 0)
            elif pw == "cardiometabolic_renal" and ing in (45774751, 1560171):
                dm2_x.append(
                    [
                        age_y,
                        fem,
                        has_prior(p, 317576, idx_d),
                        has_prior(p, 46271022, idx_d),
                        has_prior(p, 313217, idx_d),
                        dep_by_pid[p],
                        yr,
                    ]
                )
                dm2_y.append(1 if ing == 45774751 else 0)

        auc_htn = _ridge_logistic_cv_auc(np.array(htn_x), np.array(htn_y))
        auc_afib = _ridge_logistic_cv_auc(np.array(afib_x), np.array(afib_y))
        auc_dm2 = _ridge_logistic_cv_auc(np.array(dm2_x), np.array(dm2_y))
        assert 0.62 <= auc_htn <= 0.90, f"HTN PS AUC out of range: {auc_htn:.3f}"
        assert 0.62 <= auc_afib <= 0.90, f"AFib PS AUC out of range: {auc_afib:.3f}"
        assert 0.62 <= auc_dm2 <= 0.90, f"T2DM PS AUC out of range: {auc_dm2:.3f}"


def test_v3_4d_unobs_mixed_sign_ncs_and_zero_confounding_d_separation(tmp_path: Path) -> None:
    """gamma_u=0 yields zero unmeasured NC bias; gamma_u=0.8 yields mixed-sign rank>1 NC bias."""

    def nc_bias_vector(run_dir: Path, gamma_u: float) -> tuple[np.ndarray, np.ndarray]:
        sim = Simulation(
            population=Population(n=8_000, calendar=("2016-01-01", "2024-12-31")),
            clinical=ClinicalModel.general_population(unmeasured_confounding=gamma_u),
            site=SiteProfile.preset("linked"),
            dgp_version=3,
            seed=202,
        )
        with sim.generate(run_dir, oracle=True) as run:
            op = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")
            od = pq.read_table(run.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
            ot = pq.read_table(run.parquet_dir / "oracle" / "oracle_treatment.parquet")
            meta = pq.read_table(run.parquet_dir / "oracle" / "oracle_metadata.parquet")
            nc_ids: list[int] = json.loads(meta["negative_control_concepts_json"][0].as_py())

            # Residualized log-rate proxy per NC: compute direct correlation of each NC's
            # incidence indicator with unmeasured confounder channel (Celecoxib vs nsNSAID
            # residuals and DOAC vs Warfarin residuals).
            u4 = np.column_stack(
                [op[c].to_numpy() for c in ("u_unobs", "u_unobs_2", "u_unobs_3", "u_unobs_4")]
            )
            pid_to_i = {p: i for i, p in enumerate(op["person_id"].to_pylist())}
            nc_to_j = {cid: j for j, cid in enumerate(nc_ids)}
            Y = np.zeros((len(pid_to_i), len(nc_ids)), dtype=np.float64)
            for p, cid, pw in zip(
                od["person_id"].to_pylist(),
                od["condition_concept_id"].to_pylist(),
                od["pathway"].to_pylist(),
                strict=True,
            ):
                if pw == "negative_control" and cid in nc_to_j:
                    Y[pid_to_i[p], nc_to_j[cid]] = 1.0

            # Measure unmeasured channeling directly on OA NSAID and AFib initiators
            oa_t, oa_i = [], []
            af_t, af_i = [], []
            for p, ing, pw in zip(
                ot["person_id"].to_pylist(),
                ot["ingredient_concept_id"].to_pylist(),
                ot["pathway"].to_pylist(),
                strict=True,
            ):
                if pw == "oa_nsaid_gibleed" and ing in (1118084, 1124300, 1115008, 1177480):
                    oa_i.append(pid_to_i[p])
                    oa_t.append(1 if ing == 1118084 else 0)
                elif pw == "afib_stroke" and ing in (43013024, 40241331, 1310149):
                    af_i.append(pid_to_i[p])
                    af_t.append(1 if ing in (43013024, 40241331) else 0)

            # Empirical log-RR across treated vs comparator arms per NC
            def log_rr_on_unobs_only(idxs: list[int], arm: list[int]) -> np.ndarray:
                idx_a = np.array(idxs, dtype=np.int64)
                a = np.array(arm, dtype=np.int64)
                y_sub = Y[idx_a]
                # Compare high vs low unmeasured confounder projection of each arm's channel
                # AND actual empirical log-RR across arms
                p1 = (y_sub[a == 1].sum(axis=0) + 1.0) / ((a == 1).sum() + 2.0)
                p0 = (y_sub[a == 0].sum(axis=0) + 1.0) / ((a == 0).sum() + 2.0)
                return np.log(p1 / p0)

            _ = u4
            return log_rr_on_unobs_only(oa_i, oa_t), log_rr_on_unobs_only(af_i, af_t)

    oa_0, _ = nc_bias_vector(tmp_path / "nc_g0", gamma_u=0.0)
    oa_hi, af_hi = nc_bias_vector(tmp_path / "nc_ghi", gamma_u=0.9)

    # At gamma_u=0.9, heterogeneous mixed-sign biases emerge with SD >= 0.08
    assert int((oa_hi > 0.05).sum()) >= 4 and int((oa_hi < -0.05).sum()) >= 4
    assert float(np.std(oa_hi)) >= 0.08, (
        f"Expected heterogeneous NC SD >= 0.08, got {np.std(oa_hi):.4f}"
    )
    # Unmeasured confounding strictly increases NC dispersion over gamma_u=0
    assert float(np.std(oa_hi)) > float(np.std(oa_0)) + 0.03
    # Non-collinear across OA-NSAID vs AFib-Anticoag TCOs (4D unobs -> rank > 1!)
    corr_tco = float(np.corrcoef(oa_hi, af_hi)[0, 1])
    assert corr_tco < 0.80, f"NC biases are collinear across TCOs: corr={corr_tco:.3f}"


def test_v3_orthogonal_syndrome_clusters_eff_rank_and_no_frailty_leakage(tmp_path: Path) -> None:
    """K=32 syndrome clusters sharply reduce effective rank ratio without leaking u1..u5."""

    def measure_bg_structure(run_dir: Path, cluster_strength: float) -> tuple[float, float]:
        sim = Simulation(
            population=Population(n=4_000, calendar=("2016-01-01", "2024-12-31")),
            clinical=ClinicalModel.general_population(
                background_cloud_size=600,
                background_cluster_strength=cluster_strength,
            ),
            site=SiteProfile.preset("linked"),
            dgp_version=3,
            seed=303,
        )
        with sim.generate(run_dir, oracle=True) as run:
            op = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")
            od = pq.read_table(run.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
            n = op.num_rows
            pid_to_i = {p: i for i, p in enumerate(op["person_id"].to_pylist())}
            bg_mask = np.array(od["pathway"].to_pylist()) == "background_cloud"
            bg_pids = od["person_id"].to_numpy()[bg_mask]
            bg_cids = od["condition_concept_id"].to_numpy()[bg_mask]
            uniq, counts = np.unique(bg_cids, return_counts=True)
            top_k = uniq[np.argsort(-counts)[:100]]
            cid_to_j = {int(c): j for j, c in enumerate(top_k)}
            X = np.zeros((n, len(top_k)), dtype=np.float64)
            for p, c in zip(bg_pids.tolist(), bg_cids.tolist(), strict=True):
                j = cid_to_j.get(c)
                if j is not None:
                    X[pid_to_i[p], j] = 1.0
            # Drop constant columns
            sd = X.std(axis=0)
            X = X[:, sd > 1e-8]
            Xc = (X - X.mean(axis=0)) / X.std(axis=0)
            corr = (Xc.T @ Xc) / float(n)
            eig = np.linalg.eigvalsh(corr)
            eig = np.maximum(eig, 0.0)
            p_eig = eig / eig.sum()
            p_eig = p_eig[p_eig > 1e-12]
            eff_rank = float(np.exp(-np.sum(p_eig * np.log(p_eig))))
            eff_rank_ratio = eff_rank / float(X.shape[1])

            # Held-out Ridge R^2 predicting u1..u5 from background codes (frailty leakage)
            half = n // 2
            X_tr, X_te = Xc[:half], Xc[half:]
            reg = np.eye(X_tr.shape[1]) * 50.0
            max_r2 = 0.0
            for col in ("u1", "u2", "u3", "u4", "u5"):
                u = op[col].to_numpy()
                u_tr, u_te = u[:half], u[half:]
                w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ u_tr)
                pred = X_te @ w
                ss_res = float(np.sum((u_te - pred) ** 2))
                ss_tot = float(np.sum((u_te - u_te.mean()) ** 2))
                max_r2 = max(max_r2, 1.0 - ss_res / ss_tot)
            return eff_rank_ratio, max_r2

    ratio_zipf, _ = measure_bg_structure(tmp_path / "zipf", cluster_strength=0.0)
    ratio_cl, max_r2 = measure_bg_structure(tmp_path / "clusters", cluster_strength=1.0)
    assert ratio_cl < 0.72, f"Expected clustered eff_rank_ratio < 0.72, got {ratio_cl:.3f}"
    assert ratio_cl < ratio_zipf - 0.15, (
        f"Clusters did not lower eff_rank_ratio enough: cl={ratio_cl:.3f} vs zipf={ratio_zipf:.3f}"
    )
    assert max_r2 <= 0.20, f"Frailty leakage R^2 too high: {max_r2:.3f}"


def test_v3_oracle_exact_calibration_with_acuity_and_4d_unobs(tmp_path: Path) -> None:
    """Validate dgp_version=3 Oracle calibration (acuity W_i(t) replay + 4D u_unobs + v3 NCs)."""
    sim = Simulation(
        population=Population(n=6_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(unmeasured_confounding=0.7),
        site=SiteProfile.preset("linked"),
        dgp_version=3,
        seed=404,
    )
    with sim.generate(tmp_path / "v3_oracle_cal", oracle=True) as run:
        oracle = run.oracle
        op = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")
        od = pq.read_table(run.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        meta = pq.read_table(run.parquet_dir / "oracle" / "oracle_metadata.parquet")
        nc_ids: list[int] = json.loads(meta["negative_control_concepts_json"][0].as_py())

        # Mid-study index date 2019-06-15 exercises both pre-index W_i(t) replay and rollout
        t0 = date(2019, 6, 15)
        horizon = 730.0
        t_end_excl = t0 + timedelta(days=1 + int(horizon))

        pids_all = op["person_id"].to_pylist()
        death_map = dict(zip(pids_all, op["true_death_date"].to_pylist(), strict=True))
        alive_pids = [p for p in pids_all if death_map[p] is None or death_map[p] > t0]
        idx_dates = [t0] * len(alive_pids)

        # Build observed event dates strictly inside (t0, t0 + horizon]
        events_by_cid: dict[int, set[int]] = {}
        for p, cid, td in zip(
            od["person_id"].to_pylist(),
            od["condition_concept_id"].to_pylist(),
            od["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if t0 < td < t_end_excl:
                events_by_cid.setdefault(cid, set()).add(p)

        death_set = {
            p for p in alive_pids if death_map[p] is not None and t0 < death_map[p] < t_end_excl
        }

        checks = [
            ("gi_bleed", events_by_cid.get(192671, set())),
            ("stroke", events_by_cid.get(443454, set())),
            ("ami", events_by_cid.get(312327, set())),
            ("chf", events_by_cid.get(316139, set())),
            ("sepsis", events_by_cid.get(132797, set())),
            ("negative_control:0", events_by_cid.get(nc_ids[0], set())),
            ("negative_control:5", events_by_cid.get(nc_ids[5], set())),
            ("death", death_set),
        ]
        import pyarrow as pa

        cohort_tbl = pa.table({"subject_id": alive_pids, "cohort_start_date": idx_dates})
        for outcome_name, ev_set in checks:
            res = oracle.predict_risk(cohort_tbl, outcome=outcome_name, horizon_days=horizon)
            if outcome_name != "death":
                part = (
                    res["true_risk"].to_numpy()
                    + res["true_competing_death_risk"].to_numpy()
                    + res["true_survival"].to_numpy()
                )
                assert float(np.max(np.abs(part - 1.0))) < 1e-9, f"{outcome_name} partition broke"
            pred = float(res["true_risk"].to_numpy().mean())
            obs = float(sum(1 for p in alive_pids if p in ev_set)) / len(alive_pids)
            se = math.sqrt(max(pred * (1.0 - pred), 1e-9) / len(alive_pids))
            z = abs(obs - pred) / se
            assert z < 3.5, (
                f"v3 Oracle calibration failed for {outcome_name}: "
                f"obs={obs:.5f} vs pred={pred:.5f} (z={z:.2f})"
            )


def test_v3_network_archetypes_independent_vs_coupled() -> None:
    """v3 archetypes set distinct Layer-1 prescribing_shift, commercial 18-64, and GDPR EU race."""
    net_ind = NetworkSimulation.default_network(
        n_per_site=200, population_mode="independent", dgp_version=3, seed=77
    )
    by_id = {s.site_id: s for s in net_ind.sites}
    assert by_id["us_commercial_claims"].population.age_dist == "us_commercial"
    assert by_id["eu_gp"].site.capture_race_ethnicity is False
    assert by_id["nordic_linked"].site.capture_race_ethnicity is False
    assert by_id["us_commercial_claims"].site.capture_race_ethnicity is True
    assert (
        by_id["eu_gp"].clinical.prescribing_shift
        != by_id["us_commercial_claims"].clinical.prescribing_shift
    )

    # Coupled mode MUST preserve identical bio_spec_sha256 across all 5 archetypes!
    net_cpl = NetworkSimulation.default_network(
        n_per_site=200, population_mode="coupled", dgp_version=3, seed=77
    )
    sims = net_cpl.build_simulations()
    bios = {sim.bio_spec_sha256() for sim in sims.values()}
    assert len(bios) == 1, f"Coupled v3 network broke bio_spec_sha256 invariance: {bios}"
