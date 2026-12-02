from __future__ import annotations

from pathlib import Path

import duckdb

from omopsim.io import VOCABULARY_TABLES
from omopsim.vocab import core_vocab_dir

_FORBIDDEN_VOCABS = frozenset(
    {"CPT4", "MedDRA", "NDC", "Multum", "FDB", "Read", "GPI", "ETC", "GCN_SEQNO", "OXMIS"}
)


def _open_core_vocab_duckdb() -> duckdb.DuckDBPyConnection:
    vdir = core_vocab_dir()
    con = duckdb.connect(":memory:")
    for tbl in VOCABULARY_TABLES:
        path = str((vdir / f"{tbl}.parquet").resolve()).replace("'", "''")
        con.execute(f"CREATE VIEW {tbl} AS SELECT * FROM read_parquet('{path}')")
    return con


def test_core_vocab_files_and_notice_exist() -> None:
    vdir = core_vocab_dir()
    for tbl in VOCABULARY_TABLES:
        assert (vdir / f"{tbl}.parquet").is_file()

    notice = Path(__file__).resolve().parent.parent / "NOTICE"
    text = notice.read_text(encoding="utf-8")
    assert "Regenstrief Institute" in text
    assert "LOINC" in text
    assert "UCUM" in text


def test_core_vocab_contains_no_forbidden_proprietary_vocabularies() -> None:
    con = _open_core_vocab_duckdb()
    try:
        vocabs = {
            r[0] for r in con.execute("SELECT DISTINCT vocabulary_id FROM concept").fetchall()
        }
        assert vocabs.isdisjoint(_FORBIDDEN_VOCABS)

        # Clean-room SNOMED rows must never embed raw proprietary SNOMED CT numeric codes
        raw_snomed_codes = con.execute(
            """
            SELECT COUNT(*) FROM concept
            WHERE vocabulary_id = 'SNOMED'
              AND NOT starts_with(concept_code, 'CORE_')
            """
        ).fetchone()
        assert raw_snomed_codes is not None and raw_snomed_codes[0] == 0
    finally:
        con.close()


def test_core_vocab_zero_dangling_keys() -> None:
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
        ):
            row = con.execute(sql).fetchone()
            assert row is not None and row[0] == 0
    finally:
        con.close()


def test_core_vocab_satisfies_prognos_ancestors_and_dcsi_contracts() -> None:
    con = _open_core_vocab_duckdb()
    try:
        # 1. vocabulary_id = 'None' present with non-null version
        vnone = con.execute(
            """
            SELECT COUNT(*) FROM vocabulary
            WHERE vocabulary_id = 'None' AND vocabulary_version IS NOT NULL
            """
        ).fetchone()
        assert vnone is not None and vnone[0] == 1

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

        # 3. Drug groups (both ATC length 1/3/4/5 and RxNorm Ingredients)
        atc_groups = con.execute(
            """
            SELECT COUNT(DISTINCT ca.ancestor_concept_id) FROM concept_ancestor ca
            JOIN concept g ON g.concept_id = ca.ancestor_concept_id
            WHERE g.vocabulary_id = 'ATC' AND LENGTH(g.concept_code) IN (1, 3, 4, 5)
            """
        ).fetchone()
        ing_groups = con.execute(
            """
            SELECT COUNT(DISTINCT ca.ancestor_concept_id) FROM concept_ancestor ca
            JOIN concept g ON g.concept_id = ca.ancestor_concept_id
            WHERE g.standard_concept = 'S' AND g.domain_id = 'Drug'
              AND g.concept_class_id = 'Ingredient'
            """
        ).fetchone()
        assert atc_groups is not None and atc_groups[0] >= 20
        assert ing_groups is not None and ing_groups[0] >= 25

        # 4. DCSI ICD9CM -> SNOMED Maps to links covering diabetic complications
        dcsi_targets = con.execute(
            """
            SELECT COUNT(DISTINCT tgt.concept_id) FROM concept_relationship cr
            JOIN concept src ON src.concept_id = cr.concept_id_1
            JOIN concept tgt ON tgt.concept_id = cr.concept_id_2
            WHERE cr.relationship_id = 'Maps to'
              AND src.vocabulary_id = 'ICD9CM'
              AND tgt.vocabulary_id = 'SNOMED'
              AND (
                src.concept_code LIKE '250.4%' OR src.concept_code LIKE '250.5%'
                OR src.concept_code LIKE '250.6%' OR src.concept_code LIKE '585%'
                OR src.concept_code LIKE '410%' OR src.concept_code LIKE '428%'
                OR src.concept_code LIKE '434%' OR src.concept_code LIKE '443.9'
              )
            """
        ).fetchone()
        assert dcsi_targets is not None and dcsi_targets[0] >= 8
    finally:
        con.close()
