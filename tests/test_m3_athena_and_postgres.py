from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._cli import main as cli_main
from omopsim.io import VOCABULARY_TABLES, load_parquet_into_postgresql
from omopsim.io._postgres import create_table_ddl, index_ddl_statements
from omopsim.vocab import core_vocab_dir
from omopsim.vocab._athena import BACKGROUND_CLOUD_FILENAME, LEAF_INDEX_FILENAME


def _build_mock_athena_zip(zip_path: Path) -> None:
    """Build a realistic tab-delimited Athena .zip archive with extra granular leaf SNOMED codes."""
    vdir = core_vocab_dir()
    con = duckdb.connect(":memory:")
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for tbl in VOCABULARY_TABLES:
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
                    extra_concepts = [
                        # Granular T2DM leaf descendants + mapped ICD-10-CM source codes
                        (
                            4193704,
                            "Type 2 diabetes mellitus without complication leaf",
                            "Condition",
                            "SNOMED",
                            "Clinical Finding",
                            "S",
                            "ATH_LEAF_1",
                            "19700101",
                            "20991231",
                            "",
                        ),
                        (
                            4099651,
                            "Hyperglycemia due to type 2 diabetes mellitus leaf",
                            "Condition",
                            "SNOMED",
                            "Clinical Finding",
                            "S",
                            "ATH_LEAF_2",
                            "19700101",
                            "20991231",
                            "",
                        ),
                        (
                            35206888,
                            "Type 2 diabetes mellitus with hyperglycemia",
                            "Condition",
                            "ICD10CM",
                            "5-char billing code",
                            "",
                            "E11.65",
                            "20151001",
                            "20991231",
                            "",
                        ),
                        # Granular GI bleed leaf descendant + ICD-10-CM
                        (
                            4318535,
                            "Upper gastrointestinal hemorrhage leaf",
                            "Condition",
                            "SNOMED",
                            "Clinical Finding",
                            "S",
                            "ATH_LEAF_3",
                            "19700101",
                            "20991231",
                            "",
                        ),
                        (
                            35208467,
                            "Hematemesis",
                            "Condition",
                            "ICD10CM",
                            "4-char billing code",
                            "",
                            "K92.0",
                            "20151001",
                            "20991231",
                            "",
                        ),
                        # Pregnancy leaf under T2DM (must be excluded from leaf scattering!)
                        (
                            40_009_001,
                            "Type 2 diabetes mellitus in pregnancy",
                            "Condition",
                            "SNOMED",
                            "Clinical Finding",
                            "S",
                            "ATH_PREG_1",
                            "19700101",
                            "20991231",
                            "",
                        ),
                        # Negative-control descendant under OA (must be excluded from OA leaves!)
                        (
                            40_009_002,
                            "Osteoarthritis with ingrowing nail overlap",
                            "Condition",
                            "SNOMED",
                            "Clinical Finding",
                            "S",
                            "ATH_NC_OVL",
                            "19700101",
                            "20991231",
                            "",
                        ),
                        # Broad parent ancestor of T2DM (must be excluded from background cloud!)
                        (
                            40_009_003,
                            "Endocrine disorder parent of diabetes",
                            "Condition",
                            "SNOMED",
                            "Clinical Finding",
                            "S",
                            "ATH_PARENT_1",
                            "19700101",
                            "20991231",
                            "",
                        ),
                        # Non-obstetric SNOMED leaf whose ONLY ICD mappings are obstetric
                        # (real Athena 2026-10b pattern: 4063043 <- O24.13 / 648.01)
                        (
                            4063043,
                            "Pre-existing type 2 diabetes mellitus",
                            "Condition",
                            "SNOMED",
                            "Clinical Finding",
                            "S",
                            "ATH_LEAF_PREEX",
                            "19700101",
                            "20991231",
                            "",
                        ),
                        (
                            45582458,
                            "Pre-existing type 2 diabetes mellitus, in the puerperium",
                            "Condition",
                            "ICD10CM",
                            "6-char billing code",
                            "",
                            "O24.13",
                            "20151001",
                            "20991231",
                            "",
                        ),
                        (
                            44830001,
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
                            45589999,
                            "Congenital malformation, unspecified",
                            "Condition",
                            "ICD10CM",
                            "4-char billing code",
                            "",
                            "Q89.9",
                            "20151001",
                            "20991231",
                            "",
                        ),
                    ]
                    # 40 realistic Athena SNOMED background conditions
                    for idx in range(40):
                        extra_concepts.append(
                            (
                                40_000_001 + idx,
                                f"Athena background condition {idx + 1}",
                                "Condition",
                                "SNOMED",
                                "Clinical Finding",
                                "S",
                                f"ATH_BG_{idx + 1:03d}",
                                "19700101",
                                "20991231",
                                "",
                            )
                        )
                    header = (
                        "concept_id\tconcept_name\tdomain_id\tvocabulary_id\tconcept_class_id\t"
                        "standard_concept\tconcept_code\tvalid_start_date\tvalid_end_date\t"
                        "invalid_reason\n"
                    )
                    lines = [header] + ["\t".join(str(x) for x in r) + "\n" for r in rows]
                    lines.extend("\t".join(str(x) for x in r) + "\n" for r in extra_concepts)
                    zf.writestr("CONCEPT.csv", "".join(lines))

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
                        (201826, 4193704, 1, 1),
                        (201820, 4193704, 2, 2),
                        (441840, 4193704, 5, 5),
                        (4193704, 4193704, 0, 0),
                        (201826, 4099651, 1, 1),
                        (201820, 4099651, 2, 2),
                        (441840, 4099651, 5, 5),
                        (4099651, 4099651, 0, 0),
                        (192671, 4318535, 1, 1),
                        (441840, 4318535, 4, 4),
                        (4318535, 4318535, 0, 0),
                        (201826, 40_009_001, 1, 1),
                        (40_009_001, 40_009_001, 0, 0),
                        (80180, 40_009_002, 1, 1),
                        (139099, 40_009_002, 1, 1),
                        (40_009_002, 40_009_002, 0, 0),
                        (40_009_003, 201826, 1, 1),
                        (40_009_003, 40_009_003, 0, 0),
                        (201826, 4063043, 1, 1),
                        (4063043, 4063043, 0, 0),
                    ]
                    for idx in range(40):
                        cid = 40_000_001 + idx
                        extra_anc.append((cid, cid, 0, 0))
                        extra_anc.append((441840, cid, 4, 4))
                    header = (
                        "ancestor_concept_id\tdescendant_concept_id\t"
                        "min_levels_of_separation\tmax_levels_of_separation\n"
                    )
                    lines = [header] + ["\t".join(str(x) for x in r) + "\n" for r in rows]
                    lines.extend("\t".join(str(x) for x in r) + "\n" for r in extra_anc)
                    zf.writestr("CONCEPT_ANCESTOR.csv", "".join(lines))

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
                        (35206888, 4099651, "Maps to", "20151001", "20991231", ""),
                        (35208467, 4318535, "Maps to", "20151001", "20991231", ""),
                        (45582458, 4063043, "Maps to", "20151001", "20991231", ""),
                        (44830001, 4063043, "Maps to", "19700101", "20991231", ""),
                        (45589999, 40_000_001, "Maps to", "20151001", "20991231", ""),
                    ]
                    header = (
                        "concept_id_1\tconcept_id_2\trelationship_id\t"
                        "valid_start_date\tvalid_end_date\tinvalid_reason\n"
                    )
                    lines = [header] + ["\t".join(str(x) for x in r) + "\n" for r in rows]
                    lines.extend("\t".join(str(x) for x in r) + "\n" for r in extra_rel)
                    zf.writestr("CONCEPT_RELATIONSHIP.csv", "".join(lines))

                else:
                    cols_info = con.execute(
                        f"DESCRIBE SELECT * FROM read_parquet('{pq_path}')"
                    ).fetchall()
                    col_names = [c[0] for c in cols_info]
                    select_exprs = []
                    for cname, ctype, *_ in cols_info:
                        if ctype == "DATE":
                            select_exprs.append(f"STRFTIME({cname}, '%Y%m%d')")
                        else:
                            select_exprs.append(f"COALESCE(CAST({cname} AS VARCHAR), '')")
                    rows = con.execute(
                        f"SELECT {', '.join(select_exprs)} FROM read_parquet('{pq_path}')"
                    ).fetchall()
                    header = "\t".join(col_names) + "\n"
                    lines = [header] + ["\t".join(str(x) for x in r) + "\n" for r in rows]
                    zf.writestr(f"{tbl.upper()}.csv", "".join(lines))
    finally:
        con.close()


def test_athena_compile_and_granular_leaf_scattering_e2e(tmp_path: Path) -> None:
    zip_path = tmp_path / "athena_mock.zip"
    _build_mock_athena_zip(zip_path)

    cache_dir = tmp_path / "athena_cache"
    assert cli_main(["vocab", "compile", str(zip_path), "-o", str(cache_dir)]) == 0
    for tbl in VOCABULARY_TABLES:
        assert (cache_dir / f"{tbl}.parquet").is_file()
    assert (cache_dir / LEAF_INDEX_FILENAME).is_file()
    assert (cache_dir / BACKGROUND_CLOUD_FILENAME).is_file()
    # Verify Tier-1 filters: no pregnancy/NC leaves, no pathway ancestors, no O/P/Q or obstetric ICD
    leaf_tbl = pq.read_table(cache_dir / LEAF_INDEX_FILENAME)
    bg_tbl = pq.read_table(cache_dir / BACKGROUND_CLOUD_FILENAME)
    leaf_ids = set(leaf_tbl["leaf_concept_id"].to_pylist())
    bg_ids = set(bg_tbl["concept_id"].to_pylist())
    assert 40_009_001 not in leaf_ids, "Pregnancy leaf leaked into Tier-1 leaf index"
    assert 40_009_002 not in leaf_ids, "NC-overlapping leaf leaked into Tier-1 leaf index"
    assert 40_009_003 not in bg_ids, "Pathway parent ancestor leaked into Tier-1 background cloud"
    assert "O24.13" not in set(leaf_tbl["icd10_code"].to_pylist())
    assert "648.01" not in set(leaf_tbl["icd9_code"].to_pylist())
    assert "Q89.9" not in set(bg_tbl["icd10_code"].to_pylist())

    pop = osim.Population(n=1_000, calendar=("2016-01-01", "2024-12-31"))
    clin = osim.ClinicalModel.general_population(background_cloud_size=40)
    site = osim.SiteProfile.preset("gp")

    core_dir = tmp_path / "run_core"
    athena_dir = tmp_path / "run_athena"
    osim.Simulation(
        population=pop, clinical=clin, site=site, vocab=osim.Vocab.core(), seed=42
    ).generate(core_dir, oracle=True)
    osim.Simulation(
        population=pop, clinical=clin, site=site, vocab=osim.Vocab.athena(cache_dir), seed=42
    ).generate(athena_dir, oracle=True)

    # 1. Full OMOP v5.4 validation passes with 0 dangling concept FKs on Athena build
    report = osim.validate_parquet(athena_dir)
    assert report.passed, f"Athena CDM validation failed: {report.failed_checks()}"

    # 2. Layer-1 oracle_person is bit-for-bit identical between Tier-0 core and Tier-1 Athena
    assert pq.read_table(core_dir / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(athena_dir / "oracle" / "oracle_person.parquet")
    )

    # 3. Granular Athena leaf concepts & real background concepts emitted in condition_occurrence
    con = duckdb.connect(":memory:")
    try:
        co_path = str((athena_dir / "cdm" / "condition_occurrence.parquet").resolve()).replace(
            "'", "''"
        )
        ca_path = str((athena_dir / "cdm" / "concept_ancestor.parquet").resolve()).replace(
            "'", "''"
        )

        leaf_hits = con.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{co_path}')
            WHERE condition_concept_id IN (4193704, 4099651, 4318535)
            """
        ).fetchone()
        assert leaf_hits is not None and leaf_hits[0] > 30

        # Ancestor rollup still maps all scattered T2DM leaves back to 201826
        rolled_up = con.execute(
            f"""
            SELECT COUNT(DISTINCT co.condition_concept_id)
            FROM read_parquet('{co_path}') co
            JOIN read_parquet('{ca_path}') ca
              ON ca.descendant_concept_id = co.condition_concept_id
            WHERE ca.ancestor_concept_id = 201826
            """
        ).fetchone()
        assert rolled_up is not None and rolled_up[0] >= 2

        # Real Athena background cloud (40000001..40000040) used instead of Tier-0 >= 2B range
        bg_athena = con.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{co_path}')
            WHERE condition_concept_id BETWEEN 40000001 AND 40000040
            """
        ).fetchone()
        bg_custom = con.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{co_path}')
            WHERE condition_concept_id >= 2000000000
            """
        ).fetchone()
        assert bg_athena is not None and bg_athena[0] > 100
        assert bg_custom is not None and bg_custom[0] == 0
    finally:
        con.close()


def test_athena_compile_rejects_missing_csvs(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_athena"
    empty_dir.mkdir()
    with pytest.raises(osim.VocabularyError):
        osim.compile_athena(empty_dir, tmp_path / "out")


def test_athena_background_clinical_tiering_and_exclusions(tmp_path: Path) -> None:
    """Tier-1 Athena ranks common adult ICD-10 conditions before moderate/tail and blocks leaks."""
    zip_path = tmp_path / "athena_tiered.zip"
    _build_mock_athena_zip(zip_path)

    # Append clinical tiering + forbidden sex/transplant/external-cause rows to the mock archive
    src_dir = tmp_path / "athena_tiered_src"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(src_dir)

    extra_concepts = [
        # Tier 0 common adult outpatient conditions (with HIGH concept_ids to prove priority wins!)
        (
            40_500_001,
            "Cough",
            "Condition",
            "SNOMED",
            "Clinical Finding",
            "S",
            "T0_COUGH",
            "19700101",
            "20991231",
            "",
        ),
        (
            40_500_002,
            "Gastritis",
            "Condition",
            "SNOMED",
            "Disorder",
            "S",
            "T0_GAST",
            "19700101",
            "20991231",
            "",
        ),
        (
            40_500_011,
            "Cough",
            "Condition",
            "ICD10CM",
            "3-char billing code",
            "",
            "R05",
            "20151001",
            "20991231",
            "",
        ),
        (
            40_500_012,
            "Gastritis, unspecified",
            "Condition",
            "ICD10CM",
            "5-char billing code",
            "",
            "K29.70",
            "20151001",
            "20991231",
            "",
        ),
        # Tier 1 moderate-prevalence adult condition
        (
            40_500_003,
            "Pulmonary embolism",
            "Condition",
            "SNOMED",
            "Disorder",
            "S",
            "T1_PE",
            "19700101",
            "20991231",
            "",
        ),
        (
            40_500_013,
            "Other pulmonary embolism",
            "Condition",
            "ICD10CM",
            "6-char billing code",
            "",
            "I26.99",
            "20151001",
            "20991231",
            "",
        ),
        # Forbidden background conditions (LOW concept_ids that previously polluted pos 0..3!)
        (
            76_744,
            "Azoospermia",
            "Condition",
            "SNOMED",
            "Disorder",
            "S",
            "BAD_AZOO",
            "19700101",
            "20991231",
            "",
        ),
        (
            25_698,
            "Complication of transplanted pancreas",
            "Condition",
            "SNOMED",
            "Disorder",
            "S",
            "BAD_TXP",
            "19700101",
            "20991231",
            "",
        ),
        (
            40_500_021,
            "Benign hypertrophy of organ",
            "Condition",
            "SNOMED",
            "Disorder",
            "S",
            "BAD_N40",
            "19700101",
            "20991231",
            "",
        ),
        (
            40_500_022,
            "Benign prostatic hyperplasia",
            "Condition",
            "ICD10CM",
            "5-char billing code",
            "",
            "N40.0",
            "20151001",
            "20991231",
            "",
        ),
        (
            40_500_023,
            "Pedestrian injured in collision",
            "Condition",
            "SNOMED",
            "Disorder",
            "S",
            "BAD_V01",
            "19700101",
            "20991231",
            "",
        ),
        (
            40_500_024,
            "Pedestrian injured in collision with pedal cycle",
            "Condition",
            "ICD10CM",
            "5-char billing code",
            "",
            "V01.00",
            "20151001",
            "20991231",
            "",
        ),
        # Transplant leaf under Hyperlipidemia (432867) -> must be excluded from leaf scattering!
        (
            40_482_885,
            "Posttransplant hyperlipidemia",
            "Condition",
            "SNOMED",
            "Disorder",
            "S",
            "BAD_TXLEAF",
            "19700101",
            "20991231",
            "",
        ),
    ]
    with (src_dir / "CONCEPT.csv").open("a", encoding="utf-8") as fh:
        for row in extra_concepts:
            fh.write("\t".join(str(x) for x in row) + "\n")

    extra_rels = [
        (40_500_011, 40_500_001, "Maps to", "20151001", "20991231", ""),
        (40_500_012, 40_500_002, "Maps to", "20151001", "20991231", ""),
        (40_500_013, 40_500_003, "Maps to", "20151001", "20991231", ""),
        (40_500_022, 40_500_021, "Maps to", "20151001", "20991231", ""),
        (40_500_024, 40_500_023, "Maps to", "20151001", "20991231", ""),
    ]
    with (src_dir / "CONCEPT_RELATIONSHIP.csv").open("a", encoding="utf-8") as fh:
        for row in extra_rels:
            fh.write("\t".join(str(x) for x in row) + "\n")

    extra_anc = [
        (432867, 40_482_885, 1, 1),
        (40_482_885, 40_482_885, 0, 0),
    ]
    with (src_dir / "CONCEPT_ANCESTOR.csv").open("a", encoding="utf-8") as fh:
        for row in extra_anc:
            fh.write("\t".join(str(x) for x in row) + "\n")

    out_dir = tmp_path / "athena_tiered_out"
    osim.compile_athena(src_dir, out_dir)

    bg_ids = pq.read_table(out_dir / BACKGROUND_CLOUD_FILENAME)["concept_id"].to_pylist()
    leaf_ids = set(pq.read_table(out_dir / LEAF_INDEX_FILENAME)["leaf_concept_id"].to_pylist())

    # Forbidden concepts excluded from background cloud & transplant leaf excluded from leaf index
    for forbidden in (76_744, 25_698, 40_500_021, 40_500_023):
        assert forbidden not in bg_ids, (
            f"Forbidden concept {forbidden} leaked into background cloud"
        )
    assert 40_482_885 not in leaf_ids, "Transplant leaf leaked into pathway leaf index"

    # Priority ordering: Tier 0 (Cough, Gastritis) < Tier 1 (PE) < Tier 2 (generic background)
    pos_cough = bg_ids.index(40_500_001)
    pos_gast = bg_ids.index(40_500_002)
    pos_pe = bg_ids.index(40_500_003)
    pos_generic = bg_ids.index(40_000_002)
    assert max(pos_cough, pos_gast) < pos_pe < pos_generic

    # ICD-10-CM acuity routing: PE (I26.99) routes to IP/ER-IP visits with visit_detail,
    # while outpatient codes (R05, K29.70) stay on OP visits and DQD + Layer-1 oracle hold.
    pop = osim.Population(n=1_500, calendar=("2016-01-01", "2024-12-31"))
    clin = osim.ClinicalModel.general_population(background_cloud_size=45)
    site = osim.SiteProfile.preset("ehr").with_inpatient(osim.InpatientConfig.realistic())
    core_run = osim.Simulation(
        population=pop, clinical=clin, site=site, vocab=osim.Vocab.core(), seed=77
    ).generate(tmp_path / "run_core_acuity", oracle=True)
    ath_run = osim.Simulation(
        population=pop, clinical=clin, site=site, vocab=osim.Vocab.athena(out_dir), seed=77
    ).generate(tmp_path / "run_ath_acuity", oracle=True)

    report = osim.validate_parquet(ath_run.parquet_dir)
    assert report.passed, f"Athena inpatient acuity DQD failed: {report.failed_checks()}"
    assert pq.read_table(core_run.parquet_dir / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(ath_run.parquet_dir / "oracle" / "oracle_person.parquet")
    )

    con = ath_run.to_duckdb(":memory:", materialize=False)
    try:
        pe_visits = dict(
            con.execute(
                """
                SELECT v.visit_concept_id, COUNT(*)
                FROM condition_occurrence co
                JOIN visit_occurrence v ON v.visit_occurrence_id = co.visit_occurrence_id
                WHERE co.condition_concept_id = 40500003
                GROUP BY 1
                """
            ).fetchall()
        )
        pe_total = sum(pe_visits.values())
        assert pe_total >= 20
        assert set(pe_visits.keys()) <= {9201, 262}, f"PE leaked to non-IP visits: {pe_visits}"
        pe_missing_vd = con.execute(
            """
            SELECT COUNT(*) FROM condition_occurrence
            WHERE condition_concept_id = 40500003 AND visit_detail_id IS NULL
            """
        ).fetchone()
        assert pe_missing_vd is not None and pe_missing_vd[0] == 0

        op_visits = dict(
            con.execute(
                """
                SELECT v.visit_concept_id, COUNT(*)
                FROM condition_occurrence co
                JOIN visit_occurrence v ON v.visit_occurrence_id = co.visit_occurrence_id
                WHERE co.condition_concept_id IN (40500001, 40500002)
                GROUP BY 1
                """
            ).fetchall()
        )
        assert sum(op_visits.values()) >= 40
        assert 9202 in op_visits
        assert set(op_visits.keys()) <= {9202, 9203}, (
            f"Outpatient/ER symptom codes leaked onto inpatient visits: {op_visits}"
        )
        # Baseline treat-and-release ER visits (9203) should carry benign acute chief complaints
        er_counts = con.execute(
            """
            SELECT
                COUNT(DISTINCT v.visit_occurrence_id) AS total_er,
                COUNT(DISTINCT co.visit_occurrence_id) AS coded_er
            FROM visit_occurrence v
            LEFT JOIN condition_occurrence co
              ON co.visit_occurrence_id = v.visit_occurrence_id
            WHERE v.visit_concept_id = 9203
            """
        ).fetchone()
        assert er_counts is not None and er_counts[0] >= 20
        assert er_counts[1] / er_counts[0] >= 0.90, f"Too many uncoded ER visits: {er_counts}"
    finally:
        con.close()


@dataclass
class _FakeAdbcCursor:
    statements: list[str] = field(default_factory=list)
    ingested: list[tuple[str, str, int]] = field(default_factory=list)

    def execute(self, sql: str) -> None:
        self.statements.append(sql)

    def adbc_ingest(
        self,
        table_name: str,
        data: pa.RecordBatchReader,
        *,
        mode: str = "append",
        db_schema_name: str = "public",
    ) -> None:
        assert mode == "append"
        total = sum(batch.num_rows for batch in data)
        self.ingested.append((db_schema_name, table_name, total))

    def __enter__(self) -> _FakeAdbcCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None


@dataclass
class _FakeAdbcConn:
    cursor_obj: _FakeAdbcCursor = field(default_factory=_FakeAdbcCursor)
    committed: bool = False
    closed: bool = False

    def cursor(self) -> _FakeAdbcCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.committed = True

    def close(self) -> None:
        self.closed = True


def test_postgresql_ddl_and_streaming_adbc_loader(tmp_path: Path) -> None:
    # 1. Pure DDL mapping check
    schema = pa.schema(
        [
            pa.field("person_id", pa.int64(), nullable=False),
            pa.field("gender_concept_id", pa.int32(), nullable=False),
            pa.field("value_as_number", pa.float64(), nullable=True),
            pa.field("event_date", pa.date32(), nullable=False),
            pa.field("event_datetime", pa.timestamp("us"), nullable=True),
            pa.field("source_value", pa.string(), nullable=True),
        ]
    )
    ddl = create_table_ddl(schema, "cdm.sample")
    assert '"person_id" BIGINT NOT NULL' in ddl
    assert '"gender_concept_id" INTEGER NOT NULL' in ddl
    assert '"value_as_number" DOUBLE PRECISION' in ddl
    assert '"event_date" DATE NOT NULL' in ddl
    assert '"event_datetime" TIMESTAMP' in ddl
    assert '"source_value" TEXT' in ddl
    assert len(index_ddl_statements("cdm", include_vocab=True)) >= 10

    # 2. Full streaming ingest through fake ADBC driver
    sim_dir = tmp_path / "pg_sim"
    osim.Simulation(population=osim.Population(n=80), seed=11).generate(sim_dir, oracle=True)

    fake_conn = _FakeAdbcConn()

    class _FakeDriver:
        @staticmethod
        def connect(url: str) -> _FakeAdbcConn:
            assert url == "postgresql://tester@localhost:5432/omop"
            return fake_conn

    counts = load_parquet_into_postgresql(
        sim_dir,
        "postgresql://tester@localhost:5432/omop",
        cdm_schema="cdm",
        oracle_schema="oracle",
        cohort_schema="results",
        create_indexes=True,
        dbapi_module=_FakeDriver,
    )
    assert fake_conn.committed and fake_conn.closed
    assert counts["cdm.person"] == 80
    assert counts["oracle.oracle_person"] == 80
    assert counts["results.cohort"] == 0
    assert counts["cdm.concept"] > 1_000
    assert any('CREATE SCHEMA IF NOT EXISTS "cdm"' in s for s in fake_conn.cursor_obj.statements)
    assert any(
        'CREATE SCHEMA IF NOT EXISTS "results"' in s for s in fake_conn.cursor_obj.statements
    )
    assert any('CREATE SCHEMA IF NOT EXISTS "oracle"' in s for s in fake_conn.cursor_obj.statements)
    assert any(
        'CREATE INDEX IF NOT EXISTS "idx_person_id"' in s for s in fake_conn.cursor_obj.statements
    )
    # Reserved SQL keyword `offset` in `note_nlp` must be strictly double-quoted
    assert any('"offset" TEXT' in s for s in fake_conn.cursor_obj.statements)

    # 3. Schema collision guard
    with pytest.raises(osim.SpecificationError):
        load_parquet_into_postgresql(
            sim_dir,
            "postgresql://tester@localhost:5432/omop",
            cdm_schema="cdm",
            oracle_schema="cdm",
            dbapi_module=_FakeDriver,
        )
