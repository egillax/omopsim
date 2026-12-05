from __future__ import annotations

import zipfile
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim.io import VOCABULARY_TABLES
from omopsim.vocab import (
    BACKGROUND_CLOUD_FILENAME,
    DRUG_LEAF_INDEX_FILENAME,
    LEAF_INDEX_FILENAME,
    PATHWAY_DRUG_INGREDIENTS,
    CompiledAthenaSummary,
    compile_athena,
    core_vocab_dir,
    export_athena_compile_sql,
)

# Synthetic concept IDs for mock Athena drug/condition/ICD tests (below 2B custom threshold)
_METFORMIN_ING = 1503297
_SITAGLIPTIN_ING = 1580747

_MET_CD_EXTRA = 40_100_001  # Single-ingredient Clinical Drug (< core 40164929)
_MET_CD_EXTRA_2 = 40_200_001  # Single-ingredient Clinical Drug (higher ID)
_MET_QCD = 40_100_002  # Single-ingredient Quant Clinical Drug
_MET_CDC = 40_100_003  # Single-ingredient Clinical Drug Comp
_MET_SITA_COMBO = 40_100_004  # Multi-ingredient combo (MUST BE EXCLUDED when drug_strength present)
_MET_INVALID = 40_100_005  # Invalid Clinical Drug (MUST BE EXCLUDED)
_MET_BRANDED = 40_100_006  # Branded Drug class (MUST BE EXCLUDED)
_MET_RXE = 40_100_007  # RxNorm Extension vocab (MUST BE EXCLUDED)
_MET_NO_DS = 40_100_008  # Clinical Drug missing from drug_strength (MUST BE EXCLUDED)

# Multi-depth condition leaves under T2DM (201826)
_T2DM_SEP1 = 40_200_011
_T2DM_SEP2 = 40_200_012
_T2DM_SEP3 = 40_200_013
_T2DM_SEP4 = 40_200_014  # sep > 3 -> MUST BE EXCLUDED

# Background conditions + ICD-9 / ICD-10 test codes
_BG_DUAL = 40_300_001  # Valid non-obstetric ICD-10 + ICD-9
_BG_OBS_ICD9 = 40_300_002  # Only obstetric 648.01 + valid 728.87 -> must pick 728.87
_BG_CONG_ICD9 = 40_300_003  # Only congenital 759.9 -> icd9_code must be ""
_BG_PERI_ICD9 = 40_300_004  # Only perinatal 765.19 -> icd9_code must be ""
_BG_V22_ICD9 = 40_300_005  # Only antenatal V22.1 -> icd9_code must be ""
_BG_LEX_ICD9 = 40_300_006  # Non-6xx code with maternal/pregnancy name -> icd9_code must be ""

_ICD10_VALID = 40_400_001
_ICD9_VALID = 40_400_002
_ICD9_OBS = 40_400_003
_ICD9_VALID_2 = 40_400_004
_ICD9_CONG = 40_400_005
_ICD9_PERI = 40_400_006
_ICD9_V22 = 40_400_007
_ICD9_LEX = 40_400_008
_ICD10_OBS = 40_400_009


def _write_mock_athena_csvs(
    dst_dir: Path,
    *,
    include_drug_strength: bool = True,
) -> None:
    """Write a rich mock Athena CSV directory with drug products, combo pills, and ICD-9 codes."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    vdir = core_vocab_dir()
    con = duckdb.connect(":memory:")
    try:
        for tbl in VOCABULARY_TABLES:
            if tbl == "drug_strength" and not include_drug_strength:
                continue
            pq_path = str((vdir / f"{tbl}.parquet").resolve()).replace("'", "''")

            if tbl == "concept":
                rows = con.execute(
                    f"""
                    SELECT
                        concept_id, concept_name, domain_id, vocabulary_id, concept_class_id,
                        COALESCE(standard_concept, '') AS standard_concept,
                        concept_code,
                        STRFTIME(valid_start_date, '%Y%m%d') AS valid_start_date,
                        STRFTIME(valid_end_date, '%Y%m%d') AS valid_end_date,
                        COALESCE(invalid_reason, '') AS invalid_reason
                    FROM read_parquet('{pq_path}')
                    WHERE concept_id < 2000000000
                    """
                ).fetchall()
                extra = [
                    # Second ingredient for combo pill
                    (
                        _SITAGLIPTIN_ING,
                        "sitagliptin",
                        "Drug",
                        "RxNorm",
                        "Ingredient",
                        "S",
                        "593411",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # Single-ingredient Metformin products across all 3 allowed classes
                    (
                        _MET_CD_EXTRA,
                        "metformin hydrochloride 1000 MG Oral Tablet",
                        "Drug",
                        "RxNorm",
                        "Clinical Drug",
                        "S",
                        "MOCK_MET_1000",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_CD_EXTRA_2,
                        "metformin hydrochloride 850 MG Oral Tablet",
                        "Drug",
                        "RxNorm",
                        "Clinical Drug",
                        "S",
                        "MOCK_MET_850",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_QCD,
                        "60 ML metformin hydrochloride 100 MG/ML Oral Solution",
                        "Drug",
                        "RxNorm",
                        "Quant Clinical Drug",
                        "S",
                        "MOCK_MET_QCD",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_CDC,
                        "metformin hydrochloride 1000 MG",
                        "Drug",
                        "RxNorm",
                        "Clinical Drug Comp",
                        "S",
                        "MOCK_MET_CDC",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # Combo drug (Metformin + Sitagliptin) -> must be excluded via drug_strength
                    (
                        _MET_SITA_COMBO,
                        "metformin hydrochloride 500 MG / sitagliptin 50 MG Oral Tablet",
                        "Drug",
                        "RxNorm",
                        "Clinical Drug",
                        "S",
                        "MOCK_MET_SITA",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # Invalid, Branded, RxNorm Extension, and missing-drug_strength drugs
                    (
                        _MET_INVALID,
                        "metformin hydrochloride 250 MG Deprecated Tablet",
                        "Drug",
                        "RxNorm",
                        "Clinical Drug",
                        "S",
                        "MOCK_MET_INV",
                        "19700101",
                        "20200101",
                        "D",
                    ),
                    (
                        _MET_BRANDED,
                        "metformin hydrochloride 500 MG Oral Tablet [Glucophage]",
                        "Drug",
                        "RxNorm",
                        "Branded Drug",
                        "S",
                        "MOCK_MET_BR",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_RXE,
                        "metformin hydrochloride 500 MG Oral Tablet RxE",
                        "Drug",
                        "RxNorm Extension",
                        "Clinical Drug",
                        "S",
                        "MOCK_MET_RXE",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_NO_DS,
                        "metformin hydrochloride 625 MG Oral Tablet",
                        "Drug",
                        "RxNorm",
                        "Clinical Drug",
                        "S",
                        "MOCK_MET_NODS",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # Multi-depth condition leaves under T2DM (sep=1, 2, 3, and excluded sep=4)
                    (
                        _T2DM_SEP1,
                        "Type 2 diabetes mellitus depth 1",
                        "Condition",
                        "SNOMED",
                        "Disorder",
                        "S",
                        "MOCK_SEP1",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _T2DM_SEP2,
                        "Type 2 diabetes mellitus depth 2",
                        "Condition",
                        "SNOMED",
                        "Disorder",
                        "S",
                        "MOCK_SEP2",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _T2DM_SEP3,
                        "Type 2 diabetes mellitus depth 3",
                        "Condition",
                        "SNOMED",
                        "Disorder",
                        "S",
                        "MOCK_SEP3",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _T2DM_SEP4,
                        "Type 2 diabetes mellitus depth 4",
                        "Condition",
                        "SNOMED",
                        "Disorder",
                        "S",
                        "MOCK_SEP4",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # Background SNOMED conditions
                    (
                        _BG_DUAL,
                        "Essential tremor background condition",
                        "Condition",
                        "SNOMED",
                        "Disorder",
                        "S",
                        "MOCK_BG_1",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _BG_OBS_ICD9,
                        "Muscle weakness background condition",
                        "Condition",
                        "SNOMED",
                        "Clinical Finding",
                        "S",
                        "MOCK_BG_2",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _BG_CONG_ICD9,
                        "Benign skin tag background condition",
                        "Condition",
                        "SNOMED",
                        "Disorder",
                        "S",
                        "MOCK_BG_3",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _BG_PERI_ICD9,
                        "Mild xerosis background condition",
                        "Condition",
                        "SNOMED",
                        "Disorder",
                        "S",
                        "MOCK_BG_4",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _BG_V22_ICD9,
                        "Simple fatigue background condition",
                        "Condition",
                        "SNOMED",
                        "Clinical Finding",
                        "S",
                        "MOCK_BG_5",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _BG_LEX_ICD9,
                        "General malaise background condition",
                        "Condition",
                        "SNOMED",
                        "Clinical Finding",
                        "S",
                        "MOCK_BG_6",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # ICD-10-CM and ICD-9-CM source codes (valid + obstetric/perinatal/congenital)
                    (
                        _ICD10_VALID,
                        "Tremor, unspecified",
                        "Condition",
                        "ICD10CM",
                        "4-char billing code",
                        "",
                        "R25.1",
                        "20151001",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD9_VALID,
                        "Essential and other specified forms of tremor",
                        "Condition",
                        "ICD9CM",
                        "4-dig billing code",
                        "",
                        "333.1",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD9_OBS,
                        "Diabetes mellitus complicating pregnancy",
                        "Condition",
                        "ICD9CM",
                        "5-dig billing code",
                        "",
                        "648.01",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD9_VALID_2,
                        "Muscle weakness (generalized)",
                        "Condition",
                        "ICD9CM",
                        "5-dig billing code",
                        "",
                        "728.87",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD9_CONG,
                        "Congenital anomaly, unspecified",
                        "Condition",
                        "ICD9CM",
                        "4-dig billing code",
                        "",
                        "759.9",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD9_PERI,
                        "Other preterm infant",
                        "Condition",
                        "ICD9CM",
                        "5-dig billing code",
                        "",
                        "765.19",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD9_V22,
                        "Supervision of other normal pregnancy",
                        "Condition",
                        "ICD9CM",
                        "4-dig billing code",
                        "",
                        "V22.1",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD9_LEX,
                        "Maternal malaise during pregnancy",
                        "Condition",
                        "ICD9CM",
                        "4-dig billing code",
                        "",
                        "780.79",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _ICD10_OBS,
                        "Pre-existing condition complicating pregnancy",
                        "Condition",
                        "ICD10CM",
                        "5-char billing code",
                        "",
                        "O99.89",
                        "20151001",
                        "20991231",
                        "",
                    ),
                ]
                header = (
                    "concept_id\tconcept_name\tdomain_id\tvocabulary_id\tconcept_class_id\t"
                    "standard_concept\tconcept_code\tvalid_start_date\tvalid_end_date\t"
                    "invalid_reason\n"
                )
                lines = [header] + ["\t".join(str(x) for x in r) + "\n" for r in (*rows, *extra)]
                (dst_dir / "CONCEPT.csv").write_text("".join(lines), encoding="utf-8")

            elif tbl == "concept_ancestor":
                rows = con.execute(
                    f"""
                    SELECT ancestor_concept_id, descendant_concept_id,
                           min_levels_of_separation, max_levels_of_separation
                    FROM read_parquet('{pq_path}')
                    WHERE ancestor_concept_id < 2000000000
                      AND descendant_concept_id < 2000000000
                    """
                ).fetchall()
                extra_anc = [
                    # Drug descendants under Metformin (1503297)
                    (_METFORMIN_ING, _MET_CD_EXTRA, 1, 1),
                    (_METFORMIN_ING, _MET_CD_EXTRA_2, 1, 1),
                    (_METFORMIN_ING, _MET_QCD, 1, 1),
                    (_METFORMIN_ING, _MET_CDC, 1, 1),
                    (_METFORMIN_ING, _MET_SITA_COMBO, 1, 1),
                    (_SITAGLIPTIN_ING, _MET_SITA_COMBO, 1, 1),
                    (_METFORMIN_ING, _MET_INVALID, 1, 1),
                    (_METFORMIN_ING, _MET_BRANDED, 2, 2),
                    (_METFORMIN_ING, _MET_RXE, 1, 1),
                    (_METFORMIN_ING, _MET_NO_DS, 1, 1),
                    # Multi-depth condition descendants under T2DM (201826)
                    (201826, _T2DM_SEP1, 1, 1),
                    (201826, _T2DM_SEP2, 2, 2),
                    (201826, _T2DM_SEP3, 3, 3),
                    (201826, _T2DM_SEP4, 4, 4),
                    (_T2DM_SEP1, _T2DM_SEP1, 0, 0),
                    (_T2DM_SEP2, _T2DM_SEP2, 0, 0),
                    (_T2DM_SEP3, _T2DM_SEP3, 0, 0),
                    (_T2DM_SEP4, _T2DM_SEP4, 0, 0),
                ]
                for bg_id in (
                    _BG_DUAL,
                    _BG_OBS_ICD9,
                    _BG_CONG_ICD9,
                    _BG_PERI_ICD9,
                    _BG_V22_ICD9,
                    _BG_LEX_ICD9,
                ):
                    extra_anc.append((bg_id, bg_id, 0, 0))
                    extra_anc.append((441840, bg_id, 4, 4))
                header = (
                    "ancestor_concept_id\tdescendant_concept_id\t"
                    "min_levels_of_separation\tmax_levels_of_separation\n"
                )
                lines = [header] + [
                    "\t".join(str(x) for x in r) + "\n" for r in (*rows, *extra_anc)
                ]
                (dst_dir / "CONCEPT_ANCESTOR.csv").write_text("".join(lines), encoding="utf-8")

            elif tbl == "concept_relationship":
                rows = con.execute(
                    f"""
                    SELECT concept_id_1, concept_id_2, relationship_id,
                           STRFTIME(valid_start_date, '%Y%m%d'),
                           STRFTIME(valid_end_date, '%Y%m%d'),
                           COALESCE(invalid_reason, '')
                    FROM read_parquet('{pq_path}')
                    WHERE concept_id_1 < 2000000000
                      AND concept_id_2 < 2000000000
                    """
                ).fetchall()
                extra_rel = [
                    (_ICD10_VALID, _BG_DUAL, "Maps to", "20151001", "20991231", ""),
                    (_ICD9_VALID, _BG_DUAL, "Maps to", "19700101", "20991231", ""),
                    # _BG_OBS_ICD9 has both obstetric 648.01 + valid 728.87 and obstetric O99.89
                    (_ICD9_OBS, _BG_OBS_ICD9, "Maps to", "19700101", "20991231", ""),
                    (_ICD9_VALID_2, _BG_OBS_ICD9, "Maps to", "19700101", "20991231", ""),
                    (_ICD10_OBS, _BG_OBS_ICD9, "Maps to", "20151001", "20991231", ""),
                    # Filtered-only ICD-9 codes (must produce empty icd9_code / 0 icd9_concept_id)
                    (_ICD9_CONG, _BG_CONG_ICD9, "Maps to", "19700101", "20991231", ""),
                    (_ICD9_PERI, _BG_PERI_ICD9, "Maps to", "19700101", "20991231", ""),
                    (_ICD9_V22, _BG_V22_ICD9, "Maps to", "19700101", "20991231", ""),
                    (_ICD9_LEX, _BG_LEX_ICD9, "Maps to", "19700101", "20991231", ""),
                ]
                header = (
                    "concept_id_1\tconcept_id_2\trelationship_id\t"
                    "valid_start_date\tvalid_end_date\tinvalid_reason\n"
                )
                lines = [header] + [
                    "\t".join(str(x) for x in r) + "\n" for r in (*rows, *extra_rel)
                ]
                (dst_dir / "CONCEPT_RELATIONSHIP.csv").write_text("".join(lines), encoding="utf-8")

            elif tbl == "drug_strength":
                rows = con.execute(
                    f"""
                    SELECT
                        drug_concept_id, ingredient_concept_id,
                        COALESCE(CAST(amount_value AS VARCHAR), ''),
                        COALESCE(CAST(amount_unit_concept_id AS VARCHAR), ''),
                        COALESCE(CAST(numerator_value AS VARCHAR), ''),
                        COALESCE(CAST(numerator_unit_concept_id AS VARCHAR), ''),
                        COALESCE(CAST(denominator_value AS VARCHAR), ''),
                        COALESCE(CAST(denominator_unit_concept_id AS VARCHAR), ''),
                        COALESCE(CAST(box_size AS VARCHAR), ''),
                        STRFTIME(valid_start_date, '%Y%m%d'),
                        STRFTIME(valid_end_date, '%Y%m%d'),
                        COALESCE(invalid_reason, '')
                    FROM read_parquet('{pq_path}')
                    """
                ).fetchall()
                extra_ds = [
                    # Single-ingredient Metformin products
                    (
                        _MET_CD_EXTRA,
                        _METFORMIN_ING,
                        "1000.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_CD_EXTRA_2,
                        _METFORMIN_ING,
                        "850.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_QCD,
                        _METFORMIN_ING,
                        "",
                        "",
                        "6000.0",
                        "8576",
                        "60.0",
                        "8587",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_CDC,
                        _METFORMIN_ING,
                        "1000.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # 2-ingredient combo pill (Metformin + Sitagliptin) -> MUST BE EXCLUDED
                    (
                        _MET_SITA_COMBO,
                        _METFORMIN_ING,
                        "500.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_SITA_COMBO,
                        _SITAGLIPTIN_ING,
                        "50.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    # Single-ingredient entries for drugs filtered by concept metadata
                    (
                        _MET_INVALID,
                        _METFORMIN_ING,
                        "250.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_BRANDED,
                        _METFORMIN_ING,
                        "500.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                    (
                        _MET_RXE,
                        _METFORMIN_ING,
                        "500.0",
                        "8576",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "19700101",
                        "20991231",
                        "",
                    ),
                ]
                header = (
                    "drug_concept_id\tingredient_concept_id\tamount_value\tamount_unit_concept_id\t"
                    "numerator_value\tnumerator_unit_concept_id\tdenominator_value\t"
                    "denominator_unit_concept_id\tbox_size\tvalid_start_date\tvalid_end_date\t"
                    "invalid_reason\n"
                )
                lines = [header] + ["\t".join(str(x) for x in r) + "\n" for r in (*rows, *extra_ds)]
                (dst_dir / "DRUG_STRENGTH.csv").write_text("".join(lines), encoding="utf-8")

            else:
                cols_info = con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet('{pq_path}')"
                ).fetchall()
                col_names = [c[0] for c in cols_info]
                select_exprs = [
                    f"STRFTIME({cname}, '%Y%m%d')"
                    if ctype == "DATE"
                    else f"COALESCE(CAST({cname} AS VARCHAR), '')"
                    for cname, ctype, *_ in cols_info
                ]
                rows = con.execute(
                    f"SELECT {', '.join(select_exprs)} FROM read_parquet('{pq_path}')"
                ).fetchall()
                header = "\t".join(col_names) + "\n"
                lines = [header] + ["\t".join(str(x) for x in r) + "\n" for r in rows]
                (dst_dir / f"{tbl.upper()}.csv").write_text("".join(lines), encoding="utf-8")
    finally:
        con.close()


def _zip_directory(src_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for csv_file in sorted(src_dir.glob("*.csv")):
            zf.write(csv_file, arcname=csv_file.name)


def test_pathway_drug_ingredients_matches_core_vocab() -> None:
    assert len(PATHWAY_DRUG_INGREDIENTS) == 65
    assert len(set(PATHWAY_DRUG_INGREDIENTS)) == 65
    c_path = str((core_vocab_dir() / "concept.parquet").resolve()).replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(
            f"SELECT concept_id FROM read_parquet('{c_path}') "
            "WHERE domain_id = 'Drug' AND concept_class_id = 'Ingredient' "
            "AND standard_concept = 'S'"
        ).fetchall()
    finally:
        con.close()
    assert set(PATHWAY_DRUG_INGREDIENTS) == {int(r[0]) for r in rows}
    assert DRUG_LEAF_INDEX_FILENAME == "_omopsim_drug_leaf_index.parquet"
    # Backwards compatibility: CompiledAthenaSummary can still be constructed without the new field
    compat = CompiledAthenaSummary(
        out_dir=Path("/tmp/x"),
        concept_count=1,
        ancestor_count=2,
        relationship_count=3,
        leaf_mappings_count=4,
        background_concepts_count=5,
    )
    assert compat.drug_leaf_mappings_count == 0


def test_drug_leaf_scattering_excludes_combos_and_ranks_classes(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csvs"
    _write_mock_athena_csvs(csv_dir, include_drug_strength=True)
    zip_path = tmp_path / "athena_m2c.zip"
    _zip_directory(csv_dir, zip_path)

    out_dir = tmp_path / "compiled"
    summary = compile_athena(zip_path, out_dir)
    drug_path = out_dir / DRUG_LEAF_INDEX_FILENAME
    assert drug_path.is_file()

    drug_tbl = pq.read_table(drug_path)
    assert summary.drug_leaf_mappings_count == drug_tbl.num_rows
    assert [(f.name, f.type) for f in drug_tbl.schema] == [
        ("ingredient_concept_id", pa.int32()),
        ("drug_concept_id", pa.int32()),
        ("weight", pa.float64()),
    ]

    # All 34 clinical ingredients should be covered
    covered = set(drug_tbl["ingredient_concept_id"].to_pylist())
    assert covered == set(PATHWAY_DRUG_INGREDIENTS)

    # Inspect Metformin (1503297) leaves in emitted order
    met_rows = [
        (drug_id, w)
        for ing_id, drug_id, w in zip(
            drug_tbl["ingredient_concept_id"].to_pylist(),
            drug_tbl["drug_concept_id"].to_pylist(),
            drug_tbl["weight"].to_pylist(),
            strict=True,
        )
        if ing_id == _METFORMIN_ING
    ]
    met_ids = [r[0] for r in met_rows]
    # Expected deterministic ordering under RxNorm adult dose-form tiering:
    # Tier 0 standard Oral Tablets (sorted by concept_class_id, concept_name length, concept_id):
    # core Metformin 500 MG (40164929, len 28), _MET_CD_EXTRA_2 (40200001, len 42),
    # _MET_CD_EXTRA (40100001, len 43).
    # Tier 2 Oral Solution (_MET_QCD) and Tier 3 dose-form-less Comp (_MET_CDC) are excluded
    # whenever Tier 0 standard oral solid formulations exist.
    assert met_ids == [40164929, _MET_CD_EXTRA_2, _MET_CD_EXTRA]
    assert _MET_QCD not in met_ids
    assert _MET_CDC not in met_ids

    # Strictly excluded: combo pill, deprecated, branded, RxNorm Extension, missing drug_strength
    all_drug_ids = set(drug_tbl["drug_concept_id"].to_pylist())
    for forbidden in (_MET_SITA_COMBO, _MET_INVALID, _MET_BRANDED, _MET_RXE, _MET_NO_DS):
        assert forbidden not in all_drug_ids

    # Weights strictly follow 4 / (1 + rn) for best-tier adult formulations
    expected_weights = [4.0 / (1.0 + rn) for rn in range(1, len(met_rows) + 1)]
    assert [r[1] for r in met_rows] == pytest.approx(expected_weights)

    # Verify max_drug_leaves_per_ingredient cap keeps top-2 Oral Tablets for Metformin
    capped_dir = tmp_path / "compiled_cap2"
    capped_summary = compile_athena(zip_path, capped_dir, max_drug_leaves_per_ingredient=2)
    capped_tbl = pq.read_table(capped_dir / DRUG_LEAF_INDEX_FILENAME)
    assert capped_summary.drug_leaf_mappings_count == capped_tbl.num_rows
    met_capped = [
        drug_id
        for ing_id, drug_id in zip(
            capped_tbl["ingredient_concept_id"].to_pylist(),
            capped_tbl["drug_concept_id"].to_pylist(),
            strict=True,
        )
        if ing_id == _METFORMIN_ING
    ]
    assert met_capped == [40164929, _MET_CD_EXTRA_2]


def test_drug_leaf_fallback_when_drug_strength_omitted(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csvs_no_ds"
    _write_mock_athena_csvs(csv_dir, include_drug_strength=False)

    out_dir = tmp_path / "compiled_no_ds"
    summary = compile_athena(csv_dir, out_dir)
    assert pq.read_table(out_dir / "drug_strength.parquet").num_rows == 0

    drug_tbl = pq.read_table(out_dir / DRUG_LEAF_INDEX_FILENAME)
    assert summary.drug_leaf_mappings_count == drug_tbl.num_rows
    assert set(drug_tbl["ingredient_concept_id"].to_pylist()) == set(PATHWAY_DRUG_INGREDIENTS)
    # Without drug_strength, _MET_NO_DS (valid active RxNorm Clinical Drug) is allowed
    assert _MET_NO_DS in set(drug_tbl["drug_concept_id"].to_pylist())
    # Metadata filters (invalid/Branded/RxNorm Extension) still apply
    all_ids = set(drug_tbl["drug_concept_id"].to_pylist())
    assert _MET_INVALID not in all_ids
    assert _MET_BRANDED not in all_ids
    assert _MET_RXE not in all_ids


def test_leaf_index_sep_and_background_icd9_filtering(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csvs"
    _write_mock_athena_csvs(csv_dir, include_drug_strength=True)
    out_dir = tmp_path / "compiled"
    compile_athena(csv_dir, out_dir)

    # 1. Verify _omopsim_leaf_index.parquet schema & `sep` column values
    leaf_tbl = pq.read_table(out_dir / LEAF_INDEX_FILENAME)
    assert [(f.name, f.type) for f in leaf_tbl.schema] == [
        ("anchor_concept_id", pa.int32()),
        ("leaf_concept_id", pa.int32()),
        ("icd10_concept_id", pa.int32()),
        ("icd10_code", pa.string()),
        ("icd9_concept_id", pa.int32()),
        ("icd9_code", pa.string()),
        ("weight", pa.float64()),
        ("sep", pa.int32()),
    ]
    t2dm_seps = {
        leaf_id: (sep, w)
        for anchor_id, leaf_id, sep, w in zip(
            leaf_tbl["anchor_concept_id"].to_pylist(),
            leaf_tbl["leaf_concept_id"].to_pylist(),
            leaf_tbl["sep"].to_pylist(),
            leaf_tbl["weight"].to_pylist(),
            strict=True,
        )
        if anchor_id == 201826
    }
    assert t2dm_seps[201826] == pytest.approx((0, 6.0))
    # Unmapped sep > 0 SNOMED leaves receive 0.05 / (1 + sep) so ICD-10-billable leaves dominate
    assert t2dm_seps[_T2DM_SEP1] == pytest.approx((1, 0.05 / 2.0))
    assert t2dm_seps[_T2DM_SEP2] == pytest.approx((2, 0.05 / 3.0))
    assert t2dm_seps[_T2DM_SEP3] == pytest.approx((3, 0.05 / 4.0))
    assert _T2DM_SEP4 not in t2dm_seps
    assert all(0 <= s <= 3 for s in leaf_tbl["sep"].to_pylist())

    # 2. Verify _omopsim_background_cloud.parquet schema & ICD-9-CM source filtering
    bg_tbl = pq.read_table(out_dir / BACKGROUND_CLOUD_FILENAME)
    assert [(f.name, f.type) for f in bg_tbl.schema] == [
        ("concept_id", pa.int32()),
        ("icd10_concept_id", pa.int32()),
        ("icd10_code", pa.string()),
        ("icd9_concept_id", pa.int32()),
        ("icd9_code", pa.string()),
    ]
    bg_map = {
        cid: (i10_id, i10_code, i9_id, i9_code)
        for cid, i10_id, i10_code, i9_id, i9_code in zip(
            bg_tbl["concept_id"].to_pylist(),
            bg_tbl["icd10_concept_id"].to_pylist(),
            bg_tbl["icd10_code"].to_pylist(),
            bg_tbl["icd9_concept_id"].to_pylist(),
            bg_tbl["icd9_code"].to_pylist(),
            strict=True,
        )
    }
    assert bg_map[_BG_DUAL] == (_ICD10_VALID, "R25.1", _ICD9_VALID, "333.1")
    # Obstetric 648.01 & O99.89 rejected; valid 728.87 kept
    assert bg_map[_BG_OBS_ICD9] == (0, "", _ICD9_VALID_2, "728.87")
    # Congenital 759.9, perinatal 765.19, antenatal V22.1, and maternal-named 780.79 rejected
    assert bg_map[_BG_CONG_ICD9] == (0, "", 0, "")
    assert bg_map[_BG_PERI_ICD9] == (0, "", 0, "")
    assert bg_map[_BG_V22_ICD9] == (0, "", 0, "")
    assert bg_map[_BG_LEX_ICD9] == (0, "", 0, "")

    all_icd9 = set(bg_tbl["icd9_code"].to_pylist())
    for forbidden_code in ("648.01", "759.9", "765.19", "V22.1", "780.79"):
        assert forbidden_code not in all_icd9
    assert "O99.89" not in set(bg_tbl["icd10_code"].to_pylist())


def test_export_athena_compile_sql_parity_and_validation(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csvs"
    _write_mock_athena_csvs(csv_dir, include_drug_strength=True)

    out_compile = tmp_path / "out_compile"
    out_sql = tmp_path / "out_sql"
    out_sql.mkdir(parents=True, exist_ok=True)

    compile_athena(
        csv_dir,
        out_compile,
        max_leaves_per_anchor=16,
        max_background_concepts=500,
        max_drug_leaves_per_ingredient=4,
    )
    sql_script = export_athena_compile_sql(
        csv_dir,
        out_sql,
        max_leaves_per_anchor=16,
        max_background_concepts=500,
        max_drug_leaves_per_ingredient=4,
    )
    assert sql_script.count("COPY (") == 16
    assert DRUG_LEAF_INDEX_FILENAME in sql_script
    assert "_omopsim_nc_index.parquet" in sql_script

    con = duckdb.connect(":memory:")
    try:
        con.execute(sql_script)
    finally:
        con.close()

    expected_files = [
        *(f"{tbl}.parquet" for tbl in VOCABULARY_TABLES),
        LEAF_INDEX_FILENAME,
        BACKGROUND_CLOUD_FILENAME,
        DRUG_LEAF_INDEX_FILENAME,
        "_omopsim_nc_index.parquet",
    ]
    for fname in expected_files:
        t_compile = pq.read_table(out_compile / fname)
        t_sql = pq.read_table(out_sql / fname)
        assert t_compile.equals(t_sql), f"Mismatch in {fname} between compile_athena and SQL"

    # Non-existent template path emits valid standalone SQL without touching disk
    template_sql = export_athena_compile_sql(
        tmp_path / "template_athena_dir",
        tmp_path / "template_out_dir",
    )
    assert "CONCEPT.csv" in template_sql
    assert "DRUG_STRENGTH.csv" in template_sql
    assert DRUG_LEAF_INDEX_FILENAME in template_sql

    # Validation guards
    zip_path = tmp_path / "archive.zip"
    _zip_directory(csv_dir, zip_path)
    with pytest.raises(osim.VocabularyError):
        export_athena_compile_sql(zip_path, out_sql)
    with pytest.raises(osim.VocabularyError):
        compile_athena(csv_dir, tmp_path / "bad_cap", max_drug_leaves_per_ingredient=0)
    with pytest.raises(osim.VocabularyError):
        export_athena_compile_sql(csv_dir, out_sql, max_drug_leaves_per_ingredient=0)
    with pytest.raises(osim.VocabularyError):
        compile_athena(csv_dir, tmp_path / "bad_bool", max_drug_leaves_per_ingredient=True)
