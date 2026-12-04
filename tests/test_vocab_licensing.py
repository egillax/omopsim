from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq

from omopsim.io import V55_EXTRA_VOCABULARY_TABLES, VOCABULARY_TABLES
from omopsim.vocab import core_vocab_dir


def _load_build_core_vocab() -> Any:  # noqa: ANN401
    script = Path(__file__).resolve().parent.parent / "tools" / "build_core_vocab.py"
    spec = importlib.util.spec_from_file_location("_build_core_vocab", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_FORBIDDEN_VOCABS = frozenset(
    {
        "ATC",
        "CPT4",
        "MedDRA",
        "NDC",
        "Multum",
        "FDB",
        "Read",
        "GPI",
        "ETC",
        "GCN_SEQNO",
        "OXMIS",
    }
)


def _open_core_vocab_duckdb() -> duckdb.DuckDBPyConnection:
    vdir = core_vocab_dir()
    con = duckdb.connect(":memory:")
    for tbl in (*VOCABULARY_TABLES, *V55_EXTRA_VOCABULARY_TABLES):
        path = str((vdir / f"{tbl}.parquet").resolve()).replace("'", "''")
        con.execute(f"CREATE VIEW {tbl} AS SELECT * FROM read_parquet('{path}')")
    return con


def test_core_vocab_files_notice_and_bundle_freshness() -> None:
    vdir = core_vocab_dir()
    expected_tables = _load_build_core_vocab().build_core_vocab_tables()
    for tbl, expected in expected_tables.items():
        pq_path = vdir / f"{tbl}.parquet"
        assert pq_path.is_file(), f"Missing bundled core vocab Parquet: {pq_path}"
        on_disk = pq.read_table(pq_path)
        assert on_disk.schema.equals(expected.schema), f"Schema drift on bundled {tbl}.parquet"
        assert on_disk.equals(expected), f"Data drift on bundled {tbl}.parquet"

    notice = Path(__file__).resolve().parent.parent / "NOTICE"
    text = notice.read_text(encoding="utf-8")
    assert "Regenstrief Institute" in text
    assert "LOINC" in text
    assert "UCUM" in text
    assert "v5.5" in text


def test_core_vocab_contains_no_forbidden_proprietary_vocabularies() -> None:
    con = _open_core_vocab_duckdb()
    try:
        vocabs = {
            r[0] for r in con.execute("SELECT DISTINCT vocabulary_id FROM concept").fetchall()
        }
        assert vocabs.isdisjoint(_FORBIDDEN_VOCABS)

        # Clean-room SNOMED rows must never embed raw SNOMED CT numeric codes or verbatim labels
        raw_snomed_codes = con.execute(
            """
            SELECT COUNT(*) FROM concept
            WHERE vocabulary_id = 'SNOMED'
              AND NOT starts_with(concept_code, 'CORE_')
            """
        ).fetchone()
        assert raw_snomed_codes is not None and raw_snomed_codes[0] == 0

        non_synthetic_snomed_names = con.execute(
            """
            SELECT COUNT(*) FROM concept
            WHERE vocabulary_id = 'SNOMED'
              AND NOT starts_with(concept_name, 'Synthetic ')
            """
        ).fetchone()
        assert non_synthetic_snomed_names is not None and non_synthetic_snomed_names[0] == 0

        # Synthetic 2B+ background concepts must NOT be mislabeled as SNOMED
        bg_as_snomed = con.execute(
            """
            SELECT COUNT(*) FROM concept
            WHERE concept_id >= 2000000000 AND vocabulary_id = 'SNOMED'
            """
        ).fetchone()
        assert bg_as_snomed is not None and bg_as_snomed[0] == 0

        # CDM v5.4 (756265) and v5.5 (902984) match Athena 2026-10b with standard_concept = 'S'
        cdm_std = con.execute(
            """
            SELECT COUNT(*) FROM concept
            WHERE concept_id IN (756265, 902984) AND standard_concept = 'S'
            """
        ).fetchone()
        assert cdm_std is not None and cdm_std[0] == 2

        # Race-free CKD-EPI 2021 eGFR (1619025, LOINC 98979-8) & hs-Troponin I (36306105)
        modern_labs = con.execute(
            """
            SELECT COUNT(*) FROM concept
            WHERE (concept_id = 1619025 AND concept_code = '98979-8' AND standard_concept = 'S')
               OR (concept_id = 36306105 AND concept_code = '89579-7' AND standard_concept = 'S')
            """
        ).fetchone()
        assert modern_labs is not None and modern_labs[0] == 2

        # v5.5 concept_metadata.concept_id must be NOT NULL per OMOP CDM v5.5 DDL
        cm_schema = pq.read_schema(core_vocab_dir() / "concept_metadata.parquet")
        assert cm_schema.field("concept_id").nullable is False
    finally:
        con.close()


def test_core_vocab_zero_dangling_keys_including_metadata_tables() -> None:
    con = _open_core_vocab_duckdb()
    try:
        for sql in (
            """
            SELECT COUNT(*) FROM concept_ancestor ca
            LEFT JOIN concept c ON c.concept_id = ca.ancestor_concept_id
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM concept_ancestor ca
            LEFT JOIN concept c ON c.concept_id = ca.descendant_concept_id
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM concept_relationship cr
            LEFT JOIN concept c ON c.concept_id = cr.concept_id_1
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM concept_relationship cr
            LEFT JOIN concept c ON c.concept_id = cr.concept_id_2
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM drug_strength ds
            LEFT JOIN concept c ON c.concept_id = ds.drug_concept_id
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM drug_strength ds
            LEFT JOIN concept c ON c.concept_id = ds.ingredient_concept_id
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM vocabulary v
            LEFT JOIN concept c ON c.concept_id = v.vocabulary_concept_id
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM domain d
            LEFT JOIN concept c ON c.concept_id = d.domain_concept_id
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM concept_class cc
            LEFT JOIN concept c ON c.concept_id = cc.concept_class_concept_id
            WHERE c.concept_id IS NULL
            """,
            """
            SELECT COUNT(*) FROM relationship r
            LEFT JOIN concept c ON c.concept_id = r.relationship_concept_id
            WHERE c.concept_id IS NULL
            """,
        ):
            row = con.execute(sql).fetchone()
            assert row is not None and row[0] == 0, f"Dangling key check failed: {sql}"
    finally:
        con.close()


def test_core_vocab_satisfies_prognos_featureextraction_and_dcsi_contracts() -> None:
    con = _open_core_vocab_duckdb()
    try:
        # 1. vocabulary_id = 'None' present with non-null version <= 20 chars (OMOP varchar(20))
        vnone = con.execute(
            """
            SELECT vocabulary_version FROM vocabulary
            WHERE vocabulary_id = 'None'
            """
        ).fetchone()
        assert vnone is not None and vnone[0] is not None and len(vnone[0]) <= 20

        # 2. Condition groups under 441840 (Clinical finding) with min_levels_of_separation > 2
        cond_groups = con.execute(
            """
            SELECT COUNT(*) FROM concept_ancestor ca
            JOIN concept g ON g.concept_id = ca.descendant_concept_id
            WHERE ca.ancestor_concept_id = 441840
              AND ca.min_levels_of_separation > 2
              AND g.domain_id = 'Condition'
            """
        ).fetchone()
        assert cond_groups is not None and cond_groups[0] >= 30

        # 3. Drug groups via public-domain RxNorm Ingredients (no WHO ATC in Tier-0)
        ing_groups = con.execute(
            """
            SELECT COUNT(DISTINCT ca.ancestor_concept_id) FROM concept_ancestor ca
            JOIN concept g ON g.concept_id = ca.ancestor_concept_id
            WHERE g.standard_concept = 'S' AND g.domain_id = 'Drug'
              AND g.concept_class_id = 'Ingredient'
            """
        ).fetchone()
        assert ing_groups is not None and ing_groups[0] >= 30

        # 4. FeatureExtraction DomainConcept inpatient Visit concept_ancestor rows (Athena exact)
        ip_visit_anc = con.execute(
            """
            SELECT COUNT(*) FROM concept_ancestor
            WHERE ancestor_concept_id = 9201 AND descendant_concept_id IN (9201, 32037)
            """
        ).fetchone()
        assert ip_visit_anc is not None and ip_visit_anc[0] == 2

        # 5. Exact Athena DCSI ICD9CM '250.4' -> SNOMED 192279 -> concept_ancestor -> 443731
        dcsi_exact_2504 = con.execute(
            """
            SELECT COUNT(*) FROM concept_relationship cr
            JOIN concept src ON src.concept_id = cr.concept_id_1
            JOIN concept_ancestor ca ON ca.ancestor_concept_id = cr.concept_id_2
            WHERE cr.relationship_id = 'Maps to'
              AND src.vocabulary_id = 'ICD9CM'
              AND src.concept_code = '250.4'
              AND cr.concept_id_2 = 192279
              AND ca.descendant_concept_id = 443731
            """
        ).fetchone()
        assert dcsi_exact_2504 is not None and dcsi_exact_2504[0] == 1
    finally:
        con.close()
