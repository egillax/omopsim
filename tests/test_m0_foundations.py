"""M0 Foundations tests: dgp_version, substream RNG, layer separation, offsets, configs, CLI."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._cli import main as cli_main
from omopsim.clinical import ClinicalModel
from omopsim.population import Population
from omopsim.site import EtlQuirks, SiteProfile


def test_dgp_v2_substream_isolation_for_nc_and_background_cloud(tmp_path: Path) -> None:
    """In dgp_version=2, changing NC count or bg cloud size leaves clinical biology fixed."""
    pop = Population(n=300, calendar=("2016-01-01", "2024-12-31"))
    site = SiteProfile.preset("gp")

    d_base = tmp_path / "base"
    d_mut = tmp_path / "mut"
    osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            negative_control_count=0, background_cloud_size=0
        ),
        site=site,
        dgp_version=2,
        seed=42,
    ).generate(d_base, oracle=True).close()

    osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            negative_control_count=25, background_cloud_size=1_200
        ),
        site=site,
        dgp_version=2,
        seed=42,
    ).generate(d_mut, oracle=True).close()

    # Exact bit-for-bit oracle_person (demographics, copula, death dates, IVs)
    assert pq.read_table(d_base / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(d_mut / "oracle" / "oracle_person.parquet")
    )

    con = duckdb.connect(":memory:")
    try:
        for tbl, where_sql in (
            (
                "oracle/oracle_disease_onset.parquet",
                "pathway NOT IN ('negative_control', 'background_cloud')",
            ),
            (
                "oracle/oracle_treatment.parquet",
                "1 = 1",
            ),
        ):
            p1 = str((d_base / tbl).resolve()).replace("'", "''")
            p2 = str((d_mut / tbl).resolve()).replace("'", "''")
            rows1 = con.execute(
                f"SELECT * FROM read_parquet('{p1}') WHERE {where_sql} ORDER BY ALL"
            ).fetchall()
            rows2 = con.execute(
                f"SELECT * FROM read_parquet('{p2}') WHERE {where_sql} ORDER BY ALL"
            ).fetchall()
            assert len(rows1) > 0
            assert rows1 == rows2

        # Observed clinical conditions (excluding NC & BG concepts) must also be identical!
        c1 = str((d_base / "cdm" / "condition_occurrence.parquet").resolve()).replace("'", "''")
        c2 = str((d_mut / "cdm" / "condition_occurrence.parquet").resolve()).replace("'", "''")
        q = (
            "SELECT person_id, condition_concept_id, condition_start_date, condition_end_date, "
            "condition_status_concept_id "
            "FROM read_parquet('{p}') "
            "WHERE condition_concept_id < 2000000000 "
            "  AND condition_concept_id NOT IN ("
            "    139099,40568467,374375,81151,373478,134438,257007,4002650,81878,194133,"
            "    260139,380094,140673,436070,318800,75860,376382,318736,81902,379019,"
            "    372328,133141,139900,440358,195562"
            "  ) "
            "ORDER BY ALL"
        )
        assert con.execute(q.format(p=c1)).fetchall() == con.execute(q.format(p=c2)).fetchall()
    finally:
        con.close()


def test_person_id_offset_and_oracle_invariance(tmp_path: Path) -> None:
    """person_id_offset shifts emitted IDs while keeping biology, bio_sha256, and Oracle exact."""
    offset = 1_000_000
    s0 = osim.Simulation(
        population=Population(n=150, calendar=("2016-01-01", "2024-12-31"), person_id_offset=0),
        clinical=ClinicalModel.general_population(background_cloud_size=0),
        site=SiteProfile.preset("gp"),
        cdm_version="5.5",
        seed=77,
    )
    s1 = osim.Simulation(
        population=Population(
            n=150, calendar=("2016-01-01", "2024-12-31"), person_id_offset=offset
        ),
        clinical=ClinicalModel.general_population(background_cloud_size=0),
        site=SiteProfile.preset("gp"),
        cdm_version="5.5",
        seed=77,
    )
    assert s0.bio_spec_sha256() == s1.bio_spec_sha256()

    d0, d1 = tmp_path / "off0", tmp_path / "off1"
    with s0.generate(d0, oracle=True) as r0, s1.generate(d1, oracle=True) as r1:
        rep = osim.validate_parquet(d1)
        assert rep.passed, f"Offset CDM failed validation: {rep.failed_checks()}"
        p0 = pq.read_table(d0 / "cdm" / "person.parquet")["person_id"].to_numpy()
        p1 = pq.read_table(d1 / "cdm" / "person.parquet")["person_id"].to_numpy()
        np.testing.assert_array_equal(p1, p0 + offset)

        assert r0.oracle is not None and r1.oracle is not None
        assert r1.oracle.dgp_version() == 2
        assert r1.oracle.bio_spec_sha256() == s1.bio_spec_sha256()
        assert r1.oracle.vocab_content_sha256() == osim.Vocab.core().content_sha256()

        c0 = {"person_id": [1, 2, 10, 50], "cohort_start_date": ["2019-01-01"] * 4}
        c1 = {
            "person_id": [1 + offset, 2 + offset, 10 + offset, 50 + offset],
            "cohort_start_date": ["2019-01-01"] * 4,
        }
        for outcome in ("death", "ami", "stroke", "gi_bleed"):
            o0 = r0.oracle.predict_risk(c0, outcome, horizon_days=730)["true_risk"].to_numpy()
            o1 = r1.oracle.predict_risk(c1, outcome, horizon_days=730)["true_risk"].to_numpy()
            np.testing.assert_allclose(o1, o0, rtol=0.0, atol=0.0)


def test_layer_separation_and_int32_guard(tmp_path: Path) -> None:
    """Layer-1 multiplier lives on ClinicalModel; site shim warns; int32 PK guard rejects."""
    with pytest.warns(DeprecationWarning, match="baseline_hazard_multiplier"):
        site_dep = dataclasses.replace(SiteProfile.preset("gp"), baseline_hazard_multiplier=1.5)

    sim_clin = osim.Simulation(
        population=Population(n=80),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0, baseline_hazard_multiplier=1.5
        ),
        site=SiteProfile.preset("gp"),
        seed=12,
    )
    sim_site_dep = osim.Simulation(
        population=Population(n=80),
        clinical=ClinicalModel.general_population(background_cloud_size=0),
        site=site_dep,
        seed=12,
    )
    assert sim_clin.bio_spec_sha256() == sim_site_dep.bio_spec_sha256()

    d_c, d_s = tmp_path / "clin_mult", tmp_path / "site_mult"
    sim_clin.generate(d_c, oracle=True).close()
    sim_site_dep.generate(d_s, oracle=True).close()
    assert pq.read_table(d_c / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(d_s / "oracle" / "oracle_person.parquet")
    )

    # Conflicting multipliers must fail loudly
    with pytest.raises(osim.SpecificationError, match="Conflicting baseline_hazard_multiplier"):
        osim.Simulation(
            clinical=ClinicalModel.general_population(baseline_hazard_multiplier=2.0),
            site=site_dep,
        )

    # bio_spec_sha256 stays invariant across pure observation lenses, changes on biology shift
    s_gp = osim.Simulation(site=SiteProfile.preset("gp"), seed=9)
    s_claims = osim.Simulation(site=SiteProfile.preset("claims"), seed=9)
    s_shift = osim.Simulation(
        clinical=ClinicalModel.general_population(baseline_hazard_multiplier=1.25),
        site=SiteProfile.preset("gp"),
        seed=9,
    )
    assert s_gp.bio_spec_sha256() == s_claims.bio_spec_sha256()
    assert s_gp.bio_spec_sha256() != s_shift.bio_spec_sha256()

    # int32 person_id guard rejects overflow unless allow_int64_keys=True
    with pytest.raises(osim.SpecificationError, match="int32"):
        osim.Simulation(
            population=Population(n=10, person_id_offset=2_147_483_640),
            allow_int64_keys=False,
        )
    s_i64 = osim.Simulation(
        population=Population(n=10, person_id_offset=2_147_483_640),
        allow_int64_keys=True,
    )
    assert s_i64.allow_int64_keys is True


def test_config_roundtrip_json_toml_and_standalone_cli_parity(tmp_path: Path) -> None:
    """JSON/TOML study configs round-trip cleanly and match standalone omopsim-cli byte-for-byte."""
    sim = osim.Simulation(
        population=Population(
            n=200,
            calendar=("2016-01-01", "2024-12-31"),
            age_dist="eu_gp",
            female_fraction=0.53,
            person_id_offset=500,
        ),
        clinical=ClinicalModel.general_population(
            unmeasured_confounding=0.35,
            negative_control_count=10,
            background_cloud_size=250,
            baseline_hazard_multiplier=1.15,
        ).with_override("oa_nsaid_gibleed", prevalence_multiplier=1.2, true_log_hr=-0.5),
        site=SiteProfile.preset("claims", cdm_source_name="my_claims").with_quirks(
            EtlQuirks(drop_reference_ranges=True, truncate_lookback_days=730)
        ),
        cdm_version="5.5",
        dgp_version=2,
        seed=123,
    )

    json_cfg = sim.to_config(tmp_path / "study.json")
    toml_cfg = sim.to_config(tmp_path / "study.toml")
    sim_from_json = osim.Simulation.from_config(json_cfg)
    sim_from_toml = osim.Simulation.from_config(toml_cfg)
    assert sim_from_json.fingerprint() == sim.fingerprint()
    assert sim_from_toml.fingerprint() == sim.fingerprint()

    # Compact researcher-authored TOML config with `site = "ehr"` shorthand
    short_toml = tmp_path / "short.toml"
    short_toml.write_text(
        'cdm_version = "5.5"\ndgp_version = 2\nseed = 7\nsite = "ehr"\n[population]\nn = 50\n',
        encoding="utf-8",
    )
    sim_short = osim.Simulation.from_config(short_toml)
    assert sim_short.site.name == "ehr" and sim_short.population.n == 50

    # Python CLI `--config` generates identically
    py_out = tmp_path / "py_out"
    assert cli_main(["generate", "--config", str(toml_cfg), "--out", str(py_out)]) == 0

    # Standalone zero-Python `omopsim-cli` matches Python spec_sha256 & oracle_person identically!
    exe_name = "omopsim-cli.exe" if os.name == "nt" else "omopsim-cli"
    env_cli = os.environ.get("OMOPSIM_CLI")
    cli_bin = (
        Path(env_cli)
        if env_cli
        else Path(__file__).resolve().parents[1] / "rust" / "target" / "release" / exe_name
    )
    if cli_bin.is_file():
        rust_out = tmp_path / "rust_out"
        proc = subprocess.run(
            [str(cli_bin), "generate", "--config", str(json_cfg), "--out", str(rust_out)],
            check=True,
            capture_output=True,
            text=True,
        )
        summary = json.loads(proc.stdout)
        assert summary["spec_sha256"] == sim.fingerprint()
        assert summary["bio_spec_sha256"] == sim.bio_spec_sha256()
        assert pq.read_table(py_out / "oracle" / "oracle_person.parquet").equals(
            pq.read_table(rust_out / "oracle" / "oracle_person.parquet")
        )
        assert pq.read_table(py_out / "cdm" / "condition_occurrence.parquet").equals(
            pq.read_table(rust_out / "cdm" / "condition_occurrence.parquet")
        )
        # Clean (no-quirks) standalone CLI output passes full OMOP v5.5 validation!
        clean_cfg = osim.Simulation(
            population=Population(n=80),
            site=SiteProfile.preset("gp"),
            cdm_version="5.5",
            seed=7,
        ).to_config(tmp_path / "clean.json")
        rust_clean = tmp_path / "rust_clean"
        subprocess.run(
            [str(cli_bin), "generate", "--config", str(clean_cfg), "--out", str(rust_clean)],
            check=True,
            capture_output=True,
            text=True,
        )
        rep_clean = osim.validate_parquet(rust_clean)
        assert rep_clean.passed, f"CLI output failed validation: {rep_clean.failed_checks()}"


def test_vocab_content_sha256_is_path_invariant_and_content_sensitive(tmp_path: Path) -> None:
    """Moving an Athena cache keeps vocab content_sha256 unchanged; mutating content changes it."""
    spec = importlib.util.spec_from_file_location(
        "_mock_ath_helper_m0", Path(__file__).parent / "test_m3_athena_and_postgres.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    zp = tmp_path / "ath.zip"
    mod._build_mock_athena_zip(zp)
    dir_a = tmp_path / "cache_a"
    dir_b = tmp_path / "cache_b"
    osim.compile_athena(zp, dir_a)
    shutil.copytree(dir_a, dir_b)

    sha_a = osim.Vocab.athena(dir_a).content_sha256()
    sha_b = osim.Vocab.athena(dir_b).content_sha256()
    assert sha_a is not None and len(sha_a) == 64
    assert sha_a == sha_b

    # Mutate _omopsim_leaf_index.parquet -> digest must change
    (dir_b / "_omopsim_leaf_index.parquet").write_bytes(b"corrupted")
    assert osim.Vocab.athena(dir_b).content_sha256() != sha_a


def test_dgp_v1_legacy_and_v2_oracle_calibration(tmp_path: Path) -> None:
    """Both dgp_version=1 (frozen v0.1) and dgp_version=2 calibrate against the Rust Oracle."""
    for dgp_v in (1, 2):
        sim = osim.Simulation(
            population=Population(n=2_000, calendar=("2016-01-01", "2024-12-31")),
            clinical=ClinicalModel.general_population(background_cloud_size=0),
            site=SiteProfile.preset("gp"),
            dgp_version=dgp_v,
            seed=42,
        )
        with sim.generate(tmp_path / f"v{dgp_v}", oracle=True) as run:
            assert run.oracle is not None
            assert run.oracle.dgp_version() == dgp_v
            con = run.to_duckdb(":memory:", materialize=False)
            try:
                alive = con.execute(
                    """
                    SELECT person_id,
                           CASE WHEN true_death_date IS NOT NULL
                                     AND true_death_date <= DATE '2020-12-31'
                                THEN 1 ELSE 0 END AS y_death
                    FROM oracle.oracle_person
                    WHERE true_death_date IS NULL OR true_death_date > DATE '2018-12-31'
                    ORDER BY person_id
                    """
                ).fetchnumpy()
            finally:
                con.close()
            c = {
                "person_id": alive["person_id"],
                "cohort_start_date": ["2018-12-31"] * len(alive["person_id"]),
            }
            pr = run.oracle.predict_risk(c, "death", horizon_days=730)["true_risk"].to_numpy()
            emp = float(alive["y_death"].mean())
            orc = float(pr.mean())
            se = float(np.sqrt(max(orc * (1.0 - orc), 1e-9) / len(pr)))
            assert abs(emp - orc) < 3.5 * se, f"v{dgp_v} drift: emp={emp:.5f}, orc={orc:.5f}"
