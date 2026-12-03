"""Structural, referential, temporal, and OHDSI SQL contract validation for OMOP CDM v5.4/v5.5."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import duckdb

from omopsim._errors import SpecificationError
from omopsim.io import (
    OMOP_CDM_VERSIONS,
    V55_EXTRA_VOCABULARY_TABLES,
    CdmVersion,
    load_parquet_into_duckdb,
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

_V55_REQUIRED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("cdm_source", "cdm_release_identifier"),
    ("measurement", "value_as_source_concept_id"),
    ("observation", "value_as_date"),
    ("observation", "unit_source_concept_id"),
    ("observation", "value_as_source_concept_id"),
    ("specimen", "visit_occurrence_id"),
    ("specimen", "visit_detail_id"),
)


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    """Outcome of a single OMOP CDM v5.4/v5.5 contract invariant check."""

    name: str
    passed: bool
    violations: int = 0
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Aggregate result of running ``omopsim`` structural and temporal validators."""

    checks: tuple[ValidationCheck, ...]

    @property
    def passed(self) -> bool:
        """Return ``True`` if every check in this report passed."""
        return all(check.passed for check in self.checks)

    def failed_checks(self) -> tuple[ValidationCheck, ...]:
        """Return all checks that failed."""
        return tuple(c for c in self.checks if not c.passed)


def _scalar_int(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    row = con.execute(sql).fetchone()
    if row is None or row[0] is None:
        return 0
    return int(row[0])


def validate_duckdb(
    con: duckdb.DuckDBPyConnection,
    *,
    cdm_schema: str = "main",
    cdm_version: CdmVersion | None = None,
    expect_numeric_measurements: bool = True,
) -> ValidationReport:
    """Run the full OMOP CDM v5.4/v5.5 structural, FK, temporal, and OHDSI contract suite."""
    if not _IDENT_RE.match(cdm_schema):
        raise SpecificationError(f"Invalid SQL identifier for cdm_schema: {cdm_schema!r}")
    s = f'"{cdm_schema}"'
    checks: list[ValidationCheck] = []

    if cdm_version is None:
        row = con.execute(f"SELECT cdm_version FROM {s}.cdm_source LIMIT 1").fetchone()
        raw_ver = str(row[0]).lstrip("v") if row is not None and row[0] is not None else "5.4"
        expected_ver: CdmVersion = "5.5" if raw_ver == "5.5" else "5.4"
    else:
        if cdm_version not in OMOP_CDM_VERSIONS:
            raise SpecificationError(
                f"Unsupported cdm_version {cdm_version!r}; expected '5.4' or '5.5'"
            )
        expected_ver = cdm_version
    ver_str, ver_cid = OMOP_CDM_VERSIONS[expected_ver]

    # 1. cdm_source & vocabulary('None') provenance + varchar(20) vocabulary_version + FK
    cdm_src_ok = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.cdm_source cs
        JOIN {s}.concept c ON c.concept_id = cs.cdm_version_concept_id
        WHERE cs.cdm_version = '{ver_str}'
          AND cs.cdm_version_concept_id = {ver_cid}
          AND LENGTH(TRIM(cs.cdm_source_name)) > 0
          AND LENGTH(cs.vocabulary_version) BETWEEN 1 AND 20
        """,
    )
    vocab_none_ok = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.vocabulary
        WHERE vocabulary_id = 'None'
          AND vocabulary_version IS NOT NULL
          AND LENGTH(vocabulary_version) <= 20
        """,
    )
    checks.append(
        ValidationCheck(
            name=f"cdm_source_v{expected_ver.replace('.', '')}_provenance",
            passed=(cdm_src_ok == 1 and vocab_none_ok == 1),
            violations=int(cdm_src_ok != 1) + int(vocab_none_ok != 1),
            detail=(
                f"version={ver_str}, cdm_source_ok={cdm_src_ok}, vocabulary_none_ok={vocab_none_ok}"
            ),
        )
    )

    if expected_ver == "5.5":
        present_tables = {
            str(r[0]).lower()
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_catalog = current_database() "
                "  AND LOWER(table_schema) = LOWER(?)",
                [cdm_schema],
            ).fetchall()
        }
        missing_tables = [t for t in V55_EXTRA_VOCABULARY_TABLES if t not in present_tables]
        present_cols = {
            (str(r[0]).lower(), str(r[1]).lower())
            for r in con.execute(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_catalog = current_database() "
                "  AND LOWER(table_schema) = LOWER(?)",
                [cdm_schema],
            ).fetchall()
        }
        missing_cols = [
            f"{t}.{c}" for (t, c) in _V55_REQUIRED_COLUMNS if (t, c) not in present_cols
        ]
        n_miss = len(missing_tables) + len(missing_cols)
        checks.append(
            ValidationCheck(
                name="cdm_v55_schema_additions",
                passed=(n_miss == 0),
                violations=n_miss,
                detail=f"missing_tables={missing_tables}, missing_cols={missing_cols}",
            )
        )

    # 2. Non-empty population & valid non-null gender_concept_id
    person_count = _scalar_int(con, f"SELECT COUNT(*) FROM {s}.person")
    checks.append(
        ValidationCheck(
            name="non_empty_population",
            passed=(person_count > 0),
            violations=int(person_count == 0),
            detail=f"person_count={person_count}",
        )
    )
    bad_gender = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.person
        WHERE gender_concept_id IS NULL OR gender_concept_id NOT IN (8507, 8532)
        """,
    )
    checks.append(
        ValidationCheck(
            name="valid_gender_concepts",
            passed=(bad_gender == 0),
            violations=bad_gender,
        )
    )

    # 3. Observation periods: no orphans, every person covered, non-overlapping
    orphan_op = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.observation_period op
        LEFT JOIN {s}.person p ON p.person_id = op.person_id
        WHERE p.person_id IS NULL
        """,
    )
    uncovered_persons = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.person p
        LEFT JOIN (SELECT DISTINCT person_id FROM {s}.observation_period) op
          ON op.person_id = p.person_id
        WHERE op.person_id IS NULL
        """,
    )
    checks.append(
        ValidationCheck(
            name="observation_period_coverage",
            passed=(orphan_op == 0 and uncovered_persons == 0),
            violations=orphan_op + uncovered_persons,
            detail=f"orphan_op={orphan_op}, uncovered_persons={uncovered_persons}",
        )
    )

    overlap_op = _scalar_int(
        con,
        f"""
        WITH ordered AS (
            SELECT person_id,
                   observation_period_start_date AS s_date,
                   LAG(observation_period_end_date) OVER (
                       PARTITION BY person_id ORDER BY observation_period_start_date
                   ) AS prev_end
            FROM {s}.observation_period
        )
        SELECT COUNT(*) FROM ordered WHERE prev_end IS NOT NULL AND s_date <= prev_end
        """,
    )
    checks.append(
        ValidationCheck(
            name="non_overlapping_observation_periods",
            passed=(overlap_op == 0),
            violations=overlap_op,
        )
    )

    # 4. Birth <= obs_start <= obs_end & events/deaths strictly inside observation_period
    bad_birth_obs = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.observation_period op
        JOIN {s}.person p ON p.person_id = op.person_id
        WHERE CAST(p.birth_datetime AS DATE) > op.observation_period_start_date
           OR op.observation_period_start_date > op.observation_period_end_date
        """,
    )
    checks.append(
        ValidationCheck(
            name="temporal_birth_obs_order",
            passed=(bad_birth_obs == 0),
            violations=bad_birth_obs,
        )
    )

    outside_obs = 0
    for tbl, scol, ecol in (
        ("visit_occurrence", "visit_start_date", "visit_end_date"),
        ("condition_occurrence", "condition_start_date", "condition_end_date"),
        # Nominal 30/90-day Rx dispenses legitimately extend past observation_period_end_date;
        # the fill/prescription start date must strictly occur during observation.
        ("drug_exposure", "drug_exposure_start_date", "drug_exposure_start_date"),
        ("measurement", "measurement_date", "measurement_date"),
        ("observation", "observation_date", "observation_date"),
        ("procedure_occurrence", "procedure_date", "procedure_end_date"),
        ("death", "death_date", "death_date"),
    ):
        outside_obs += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            WHERE NOT EXISTS (
                SELECT 1 FROM {s}.observation_period op
                WHERE op.person_id = t.person_id
                  AND t.{scol} >= op.observation_period_start_date
                  AND COALESCE(t.{ecol}, t.{scol}) <= op.observation_period_end_date
            )
            """,
        )
    checks.append(
        ValidationCheck(
            name="events_within_observation_period",
            passed=(outside_obs == 0),
            violations=outside_obs,
        )
    )

    # 5. Zero dangling visit_occurrence_id, visit_detail, person, provider, care_site FKs
    dangling_visits = 0
    for tbl in (
        "visit_detail",
        "condition_occurrence",
        "drug_exposure",
        "measurement",
        "observation",
        "procedure_occurrence",
    ):
        dangling_visits += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            LEFT JOIN {s}.visit_occurrence v
              ON v.visit_occurrence_id = t.visit_occurrence_id
             AND v.person_id = t.person_id
            WHERE t.visit_occurrence_id IS NOT NULL AND v.visit_occurrence_id IS NULL
            """,
        )
    dangling_vdet = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.visit_detail vd
        JOIN {s}.visit_occurrence v ON v.visit_occurrence_id = vd.visit_occurrence_id
        WHERE vd.person_id <> v.person_id
           OR vd.visit_detail_start_date < v.visit_start_date
           OR vd.visit_detail_end_date > v.visit_end_date
           OR (
               vd.visit_detail_start_datetime IS NOT NULL
               AND v.visit_start_datetime IS NOT NULL
               AND vd.visit_detail_start_datetime < v.visit_start_datetime
           )
           OR (
               vd.visit_detail_end_datetime IS NOT NULL
               AND v.visit_end_datetime IS NOT NULL
               AND vd.visit_detail_end_datetime > v.visit_end_datetime
           )
        """,
    )
    dangling_event_vdet = 0
    for tbl in (
        "condition_occurrence",
        "drug_exposure",
        "measurement",
        "observation",
        "procedure_occurrence",
    ):
        dangling_event_vdet += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            LEFT JOIN {s}.visit_detail vd
              ON vd.visit_detail_id = t.visit_detail_id
             AND vd.person_id = t.person_id
             AND (
                 t.visit_occurrence_id IS NULL
                 OR vd.visit_occurrence_id = t.visit_occurrence_id
             )
            WHERE t.visit_detail_id IS NOT NULL AND vd.visit_detail_id IS NULL
            """,
        )
    out_of_vdet_events = 0
    for tbl, dcol in (
        ("drug_exposure", "drug_exposure_start_date"),
        ("condition_occurrence", "condition_start_date"),
        ("measurement", "measurement_date"),
    ):
        out_of_vdet_events += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            JOIN {s}.visit_detail vd
              ON vd.visit_detail_id = t.visit_detail_id
             AND vd.person_id = t.person_id
            WHERE t.{dcol} < vd.visit_detail_start_date
               OR t.{dcol} > vd.visit_detail_end_date
            """,
        )
    dangling_prov_cs = 0
    for tbl in (
        "person",
        "visit_occurrence",
        "visit_detail",
        "condition_occurrence",
        "drug_exposure",
        "measurement",
        "observation",
        "procedure_occurrence",
    ):
        dangling_prov_cs += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            LEFT JOIN {s}.provider pr ON pr.provider_id = t.provider_id
            WHERE t.provider_id IS NOT NULL AND pr.provider_id IS NULL
            """,
        )
    for tbl in ("person", "visit_occurrence", "visit_detail", "provider"):
        dangling_prov_cs += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            LEFT JOIN {s}.care_site cs ON cs.care_site_id = t.care_site_id
            WHERE t.care_site_id IS NOT NULL AND cs.care_site_id IS NULL
            """,
        )
    for tbl in ("person", "care_site"):
        dangling_prov_cs += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            LEFT JOIN {s}.location loc ON loc.location_id = t.location_id
            WHERE t.location_id IS NOT NULL AND loc.location_id IS NULL
            """,
        )
    checks.append(
        ValidationCheck(
            name="no_dangling_visit_fks",
            passed=(
                dangling_visits == 0
                and dangling_vdet == 0
                and dangling_event_vdet == 0
                and out_of_vdet_events == 0
                and dangling_prov_cs == 0
            ),
            violations=(
                dangling_visits
                + dangling_vdet
                + dangling_event_vdet
                + out_of_vdet_events
                + dangling_prov_cs
            ),
            detail=(
                f"dangling_visits={dangling_visits}, bad_vdet_dates={dangling_vdet}, "
                f"dangling_event_vdet={dangling_event_vdet}, "
                f"out_of_vdet_events={out_of_vdet_events}, dangling_prov_cs={dangling_prov_cs}"
            ),
        )
    )

    # 5b. Chronological preceding_visit_occurrence_id & preceding_visit_detail_id
    #     (LEFT JOIN catches dangling predecessors, self-loops, cross-person & backward links)
    backward_vo = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.visit_occurrence v
        LEFT JOIN {s}.visit_occurrence p
          ON p.visit_occurrence_id = v.preceding_visit_occurrence_id
        WHERE v.preceding_visit_occurrence_id IS NOT NULL
          AND (
              v.preceding_visit_occurrence_id = v.visit_occurrence_id
              OR p.visit_occurrence_id IS NULL
              OR p.person_id <> v.person_id
              OR p.visit_start_date > v.visit_start_date
              OR (
                  p.visit_start_datetime IS NOT NULL
                  AND v.visit_start_datetime IS NOT NULL
                  AND p.visit_start_datetime > v.visit_start_datetime
              )
          )
        """,
    )
    backward_vd = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.visit_detail vd
        LEFT JOIN {s}.visit_detail p
          ON p.visit_detail_id = vd.preceding_visit_detail_id
        WHERE vd.preceding_visit_detail_id IS NOT NULL
          AND (
              vd.preceding_visit_detail_id = vd.visit_detail_id
              OR p.visit_detail_id IS NULL
              OR p.person_id <> vd.person_id
              OR p.visit_detail_start_date > vd.visit_detail_start_date
              OR (
                  p.visit_detail_start_datetime IS NOT NULL
                  AND vd.visit_detail_start_datetime IS NOT NULL
                  AND p.visit_detail_start_datetime > vd.visit_detail_start_datetime
              )
          )
        """,
    )
    checks.append(
        ValidationCheck(
            name="chronological_preceding_visits",
            passed=(backward_vo == 0 and backward_vd == 0),
            violations=backward_vo + backward_vd,
            detail=f"backward_vo={backward_vo}, backward_vd={backward_vd}",
        )
    )

    # 5c. Encounter-level date AND timestamp containment for ALL visit-linked clinical events
    out_of_visit_meas = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.measurement m
        JOIN {s}.visit_occurrence v ON v.visit_occurrence_id = m.visit_occurrence_id
        WHERE m.measurement_date < v.visit_start_date
           OR m.measurement_date > v.visit_end_date
           OR (
               m.measurement_datetime IS NOT NULL
               AND v.visit_start_datetime IS NOT NULL
               AND v.visit_end_datetime IS NOT NULL
               AND (
                   m.measurement_datetime < v.visit_start_datetime
                   OR m.measurement_datetime > v.visit_end_datetime
               )
           )
        """,
    )
    out_of_visit_events = 0
    for tbl, scol, ecol, sdt_col, edt_col in (
        (
            "condition_occurrence",
            "condition_start_date",
            "condition_end_date",
            "condition_start_datetime",
            "condition_end_datetime",
        ),
        (
            "drug_exposure",
            "drug_exposure_start_date",
            "drug_exposure_start_date",
            "drug_exposure_start_datetime",
            "drug_exposure_start_datetime",
        ),
        (
            "observation",
            "observation_date",
            "observation_date",
            "observation_datetime",
            "observation_datetime",
        ),
        (
            "procedure_occurrence",
            "procedure_date",
            "procedure_end_date",
            "procedure_datetime",
            "procedure_end_datetime",
        ),
    ):
        out_of_visit_events += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            JOIN {s}.visit_occurrence v ON v.visit_occurrence_id = t.visit_occurrence_id
            WHERE t.{scol} < v.visit_start_date
               OR COALESCE(t.{ecol}, t.{scol}) > v.visit_end_date
               OR (
                   t.{sdt_col} IS NOT NULL
                   AND v.visit_start_datetime IS NOT NULL
                   AND v.visit_end_datetime IS NOT NULL
                   AND (
                       t.{sdt_col} < v.visit_start_datetime
                       OR t.{sdt_col} > v.visit_end_datetime
                   )
               )
               OR (
                   t.{edt_col} IS NOT NULL
                   AND v.visit_start_datetime IS NOT NULL
                   AND v.visit_end_datetime IS NOT NULL
                   AND (
                       t.{edt_col} < v.visit_start_datetime
                       OR t.{edt_col} > v.visit_end_datetime
                       OR (t.{sdt_col} IS NOT NULL AND t.{edt_col} < t.{sdt_col})
                   )
               )
            """,
        )
    checks.append(
        ValidationCheck(
            name="events_within_linked_visit",
            passed=(out_of_visit_meas == 0 and out_of_visit_events == 0),
            violations=out_of_visit_meas + out_of_visit_events,
            detail=(
                f"out_of_visit_meas={out_of_visit_meas}, out_of_visit_events={out_of_visit_events}"
            ),
        )
    )

    # 5d. Primary key uniqueness across core clinical and vocabulary tables
    dup_pks = 0
    for tbl, pk in (
        ("person", "person_id"),
        ("observation_period", "observation_period_id"),
        ("visit_occurrence", "visit_occurrence_id"),
        ("visit_detail", "visit_detail_id"),
        ("condition_occurrence", "condition_occurrence_id"),
        ("drug_exposure", "drug_exposure_id"),
        ("measurement", "measurement_id"),
        ("observation", "observation_id"),
        ("procedure_occurrence", "procedure_occurrence_id"),
        ("condition_era", "condition_era_id"),
        ("drug_era", "drug_era_id"),
        ("death", "person_id"),
        ("provider", "provider_id"),
        ("care_site", "care_site_id"),
        ("location", "location_id"),
        ("concept", "concept_id"),
    ):
        dup_pks += _scalar_int(
            con,
            f"SELECT COUNT(*) - COUNT(DISTINCT {pk}) FROM {s}.{tbl}",
        )
    checks.append(
        ValidationCheck(
            name="primary_key_uniqueness",
            passed=(dup_pks == 0),
            violations=dup_pks,
        )
    )

    # 6. Zero dangling concept FKs across clinical tables and vocab graphs
    dangling_concepts = 0
    for tbl, col in (
        ("person", "gender_concept_id"),
        ("person", "race_concept_id"),
        ("person", "ethnicity_concept_id"),
        ("observation_period", "period_type_concept_id"),
        ("death", "death_type_concept_id"),
        ("visit_occurrence", "visit_concept_id"),
        ("visit_occurrence", "visit_type_concept_id"),
        ("visit_detail", "visit_detail_concept_id"),
        ("visit_detail", "visit_detail_type_concept_id"),
        ("condition_occurrence", "condition_concept_id"),
        ("condition_occurrence", "condition_source_concept_id"),
        ("condition_occurrence", "condition_type_concept_id"),
        ("condition_occurrence", "condition_status_concept_id"),
        ("condition_era", "condition_concept_id"),
        ("drug_exposure", "drug_concept_id"),
        ("drug_exposure", "drug_source_concept_id"),
        ("drug_exposure", "drug_type_concept_id"),
        ("drug_era", "drug_concept_id"),
        ("measurement", "measurement_concept_id"),
        ("measurement", "measurement_type_concept_id"),
        ("measurement", "unit_concept_id"),
        ("observation", "observation_concept_id"),
        ("observation", "observation_type_concept_id"),
        ("observation", "value_as_concept_id"),
        ("procedure_occurrence", "procedure_concept_id"),
        ("procedure_occurrence", "procedure_type_concept_id"),
        ("provider", "specialty_concept_id"),
        ("care_site", "place_of_service_concept_id"),
        ("concept_ancestor", "ancestor_concept_id"),
        ("concept_ancestor", "descendant_concept_id"),
        ("concept_relationship", "concept_id_1"),
        ("concept_relationship", "concept_id_2"),
    ):
        dangling_concepts += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            LEFT JOIN {s}.concept c ON c.concept_id = t.{col}
            WHERE t.{col} IS NOT NULL AND t.{col} <> 0 AND c.concept_id IS NULL
            """,
        )
    checks.append(
        ValidationCheck(
            name="no_dangling_concept_fks",
            passed=(dangling_concepts == 0),
            violations=dangling_concepts,
        )
    )

    # 6b. Standard-concept validity (OHDSI DQD isStandardValidConcept) on target concept columns
    non_standard_concepts = 0
    for tbl, col in (
        ("person", "gender_concept_id"),
        ("person", "race_concept_id"),
        ("person", "ethnicity_concept_id"),
        ("observation_period", "period_type_concept_id"),
        ("death", "death_type_concept_id"),
        ("visit_occurrence", "visit_concept_id"),
        ("visit_occurrence", "visit_type_concept_id"),
        ("visit_detail", "visit_detail_concept_id"),
        ("visit_detail", "visit_detail_type_concept_id"),
        ("condition_occurrence", "condition_concept_id"),
        ("condition_occurrence", "condition_type_concept_id"),
        ("condition_era", "condition_concept_id"),
        ("drug_exposure", "drug_concept_id"),
        ("drug_exposure", "drug_type_concept_id"),
        ("drug_era", "drug_concept_id"),
        ("measurement", "measurement_concept_id"),
        ("measurement", "measurement_type_concept_id"),
        ("observation", "observation_concept_id"),
        ("observation", "observation_type_concept_id"),
        ("procedure_occurrence", "procedure_concept_id"),
        ("procedure_occurrence", "procedure_type_concept_id"),
    ):
        non_standard_concepts += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            JOIN {s}.concept c ON c.concept_id = t.{col}
            WHERE t.{col} IS NOT NULL
              AND t.{col} <> 0
              AND (COALESCE(c.standard_concept, '') <> 'S' OR c.invalid_reason IS NOT NULL)
            """,
        )
    checks.append(
        ValidationCheck(
            name="standard_concepts_valid",
            passed=(non_standard_concepts == 0),
            violations=non_standard_concepts,
        )
    )

    # 6c. Domain conformance (OHDSI DQD conformsToDomain) on target clinical concept columns
    domain_mismatches = 0
    for tbl, col, expected_domain in (
        ("condition_occurrence", "condition_concept_id", "Condition"),
        ("condition_era", "condition_concept_id", "Condition"),
        ("drug_exposure", "drug_concept_id", "Drug"),
        ("drug_era", "drug_concept_id", "Drug"),
        ("measurement", "measurement_concept_id", "Measurement"),
        ("observation", "observation_concept_id", "Observation"),
        ("procedure_occurrence", "procedure_concept_id", "Procedure"),
        ("visit_occurrence", "visit_concept_id", "Visit"),
        ("visit_detail", "visit_detail_concept_id", "Visit"),
        ("person", "gender_concept_id", "Gender"),
        ("person", "race_concept_id", "Race"),
        ("person", "ethnicity_concept_id", "Ethnicity"),
    ):
        domain_mismatches += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            JOIN {s}.concept c ON c.concept_id = t.{col}
            WHERE t.{col} IS NOT NULL
              AND t.{col} <> 0
              AND COALESCE(c.domain_id, '') <> '{expected_domain}'
            """,
        )
    checks.append(
        ValidationCheck(
            name="domain_conformance_valid",
            passed=(domain_mismatches == 0),
            violations=domain_mismatches,
        )
    )

    # 7. Event temporal ordering & post-death check across ALL clinical tables
    bad_event_dates = 0
    for tbl, scol, ecol in (
        ("visit_occurrence", "visit_start_date", "visit_end_date"),
        ("visit_detail", "visit_detail_start_date", "visit_detail_end_date"),
        ("condition_occurrence", "condition_start_date", "condition_end_date"),
        ("condition_era", "condition_era_start_date", "condition_era_end_date"),
        ("drug_exposure", "drug_exposure_start_date", "drug_exposure_end_date"),
        ("drug_era", "drug_era_start_date", "drug_era_end_date"),
        ("procedure_occurrence", "procedure_date", "procedure_end_date"),
    ):
        bad_event_dates += _scalar_int(
            con,
            f"SELECT COUNT(*) FROM {s}.{tbl} WHERE {ecol} IS NOT NULL AND {scol} > {ecol}",
        )
    post_death = 0
    for tbl, scol, ecol in (
        ("visit_occurrence", "visit_start_date", "visit_end_date"),
        ("visit_detail", "visit_detail_start_date", "visit_detail_end_date"),
        ("condition_occurrence", "condition_start_date", "condition_end_date"),
        ("condition_era", "condition_era_start_date", "condition_era_end_date"),
        ("drug_exposure", "drug_exposure_start_date", "drug_exposure_start_date"),
        ("drug_era", "drug_era_start_date", "drug_era_start_date"),
        ("measurement", "measurement_date", "measurement_date"),
        ("observation", "observation_date", "observation_date"),
        ("procedure_occurrence", "procedure_date", "procedure_end_date"),
    ):
        post_death += _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.{tbl} t
            JOIN {s}.death d ON d.person_id = t.person_id
            WHERE t.{scol} > d.death_date
               OR COALESCE(t.{ecol}, t.{scol}) > d.death_date
            """,
        )
    checks.append(
        ValidationCheck(
            name="temporal_event_and_death_order",
            passed=(bad_event_dates == 0 and post_death == 0),
            violations=bad_event_dates + post_death,
            detail=f"bad_event_dates={bad_event_dates}, post_death={post_death}",
        )
    )

    # 7b. OHDSI DQD plausibleAfterDeath: drug_exposure / drug_era end dates <= death_date + 60d
    drug_exp_after_death_60 = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.drug_exposure t
        JOIN {s}.death d ON d.person_id = t.person_id
        WHERE t.drug_exposure_end_date IS NOT NULL
          AND DATE_DIFF('day', d.death_date, t.drug_exposure_end_date) > 60
        """,
    )
    drug_era_after_death_60 = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.drug_era t
        JOIN {s}.death d ON d.person_id = t.person_id
        WHERE t.drug_era_end_date IS NOT NULL
          AND DATE_DIFF('day', d.death_date, t.drug_era_end_date) > 60
        """,
    )
    checks.append(
        ValidationCheck(
            name="plausible_after_death",
            passed=(drug_exp_after_death_60 == 0 and drug_era_after_death_60 == 0),
            violations=drug_exp_after_death_60 + drug_era_after_death_60,
            detail=(
                f"drug_exposure_end_gt_death_plus_60={drug_exp_after_death_60}, "
                f"drug_era_end_gt_death_plus_60={drug_era_after_death_60}"
            ),
        )
    )

    # 8. Numeric measurements carry valid units/ranges; NULL values carry NULL ranges
    null_meas_with_ranges = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.measurement
        WHERE value_as_number IS NULL
          AND (range_low IS NOT NULL OR range_high IS NOT NULL)
        """,
    )
    bad_numeric_meas = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.measurement
        WHERE value_as_number IS NOT NULL
          AND (
              unit_concept_id IS NULL
              OR unit_concept_id = 0
              OR range_low IS NULL
              OR range_high IS NULL
              OR range_low >= range_high
          )
        """,
    )
    if expect_numeric_measurements:
        good_meas = _scalar_int(
            con,
            f"""
            SELECT COUNT(*) FROM {s}.measurement
            WHERE value_as_number IS NOT NULL
              AND unit_concept_id IS NOT NULL AND unit_concept_id <> 0
              AND range_low IS NOT NULL AND range_high IS NOT NULL
              AND range_low < range_high
            """,
        )
        checks.append(
            ValidationCheck(
                name="numeric_measurements_with_ranges",
                passed=(good_meas > 0 and bad_numeric_meas == 0 and null_meas_with_ranges == 0),
                violations=int(good_meas == 0) + bad_numeric_meas + null_meas_with_ranges,
                detail=(
                    f"valid_numeric_measurements={good_meas}, "
                    f"bad_numeric_meas={bad_numeric_meas}, "
                    f"null_meas_with_ranges={null_meas_with_ranges}"
                ),
            )
        )
    else:
        checks.append(
            ValidationCheck(
                name="null_measurements_no_ranges",
                passed=(null_meas_with_ranges == 0 and bad_numeric_meas == 0),
                violations=null_meas_with_ranges + bad_numeric_meas,
                detail=(
                    f"null_meas_with_ranges={null_meas_with_ranges}, "
                    f"bad_numeric_meas={bad_numeric_meas}"
                ),
            )
        )

    # 9. OHDSI / prognos vocab contracts (condition groups, RxNorm drug groups, DCSI ICD9CM->SNOMED)
    cond_groups = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.concept_ancestor ca
        JOIN {s}.concept g ON g.concept_id = ca.descendant_concept_id
        WHERE ca.ancestor_concept_id = 441840
          AND ca.min_levels_of_separation > 2
          AND g.domain_id = 'Condition'
        """,
    )
    drug_groups = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.concept_ancestor ca
        JOIN {s}.concept g ON g.concept_id = ca.ancestor_concept_id
        WHERE g.standard_concept = 'S'
          AND g.domain_id = 'Drug'
          AND g.concept_class_id = 'Ingredient'
        """,
    )
    dcsi_maps = _scalar_int(
        con,
        f"""
        SELECT COUNT(*) FROM {s}.concept_relationship cr
        JOIN {s}.concept src ON src.concept_id = cr.concept_id_1
        JOIN {s}.concept tgt ON tgt.concept_id = cr.concept_id_2
        WHERE cr.relationship_id = 'Maps to'
          AND src.vocabulary_id = 'ICD9CM'
          AND tgt.vocabulary_id = 'SNOMED'
        """,
    )
    checks.append(
        ValidationCheck(
            name="ohdsi_vocab_contracts",
            passed=(cond_groups > 0 and drug_groups > 0 and dcsi_maps > 0),
            violations=int(cond_groups == 0) + int(drug_groups == 0) + int(dcsi_maps == 0),
            detail=f"cond_groups={cond_groups}, drug_groups={drug_groups}, dcsi_maps={dcsi_maps}",
        )
    )

    return ValidationReport(checks=tuple(checks))


def validate_parquet(
    parquet_root: str | Path,
    *,
    cdm_version: CdmVersion | None = None,
    expect_numeric_measurements: bool = True,
) -> ValidationReport:
    """Validate an ``omopsim`` Parquet output directory via zero-copy DuckDB views."""
    con = load_parquet_into_duckdb(Path(parquet_root), ":memory:", materialize=False)
    try:
        return validate_duckdb(
            con,
            cdm_schema="main",
            cdm_version=cdm_version,
            expect_numeric_measurements=expect_numeric_measurements,
        )
    finally:
        con.close()
