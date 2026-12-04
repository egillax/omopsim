"""Layer-1 drug-utilization, persistence, and class-switching ground-truth queries.

Evaluates exact biological persistence durations, 90/180/365-day true persistence
proportions, latent adherence PDC, and longitudinal class-switching / add-on rates
strictly from Layer-1 ``oracle_treatment.parquet``, ``oracle_person.parquet``, and
``oracle_metadata.parquet`` via DuckDB SQL (never touching ``cdm/``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq

from omopsim._errors import SpecificationError
from omopsim._spec import sql_path as _sql_path
from omopsim.clinical import DrugUtilizationConfig
from omopsim.oracle.epi import _parse_spec_calendar

_MAX_INT32: int = 2_147_483_647

# Canonical Layer-1 ingredient concept IDs aligned with `rust/src/biology.rs`
ING_LISINOPRIL: int = 1_308_216
ING_LOSARTAN: int = 1_367_500
ING_WARFARIN: int = 1_310_149
ING_APIXABAN: int = 43_013_024
ING_METFORMIN: int = 1_503_297
ING_GLIPIZIDE: int = 1_560_171
ING_EMPAGLIFLOZIN: int = 45_774_751

_SWITCH_SPECS: tuple[tuple[str, str, int, tuple[int, ...], bool], ...] = (
    ("acei_to_arb", "cardiometabolic_renal", ING_LISINOPRIL, (ING_LOSARTAN,), True),
    ("warfarin_to_doac", "afib_stroke", ING_WARFARIN, (ING_APIXABAN,), True),
    (
        "t2dm_second_line_addon",
        "cardiometabolic_renal",
        ING_METFORMIN,
        (ING_GLIPIZIDE, ING_EMPAGLIFLOZIN),
        False,
    ),
)

__all__ = [
    "DrugUtilizationTruthReport",
    "IngredientPersistenceTruth",
    "SwitchTruthSummary",
    "compute_true_drug_utilization",
]


@dataclass(frozen=True, slots=True)
class IngredientPersistenceTruth:
    """Exact Layer-1 persistence and latent adherence summary for one drug ingredient."""

    ingredient_concept_id: int
    n_initiators: int
    mean_true_duration_days: float
    median_true_duration_days: float
    proportion_persistent_90d: float
    proportion_persistent_180d: float
    proportion_persistent_365d: float
    mean_adherence_pdc: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this per-ingredient persistence summary to a plain dictionary."""
        return {
            "ingredient_concept_id": self.ingredient_concept_id,
            "n_initiators": self.n_initiators,
            "mean_true_duration_days": self.mean_true_duration_days,
            "median_true_duration_days": self.median_true_duration_days,
            "proportion_persistent_90d": self.proportion_persistent_90d,
            "proportion_persistent_180d": self.proportion_persistent_180d,
            "proportion_persistent_365d": self.proportion_persistent_365d,
            "mean_adherence_pdc": self.mean_adherence_pdc,
        }


@dataclass(frozen=True, slots=True)
class SwitchTruthSummary:
    """Exact Layer-1 longitudinal class-switching or add-on summary.

    For ``"t2dm_second_line_addon"``, ``n_switched`` counts metformin initiators who
    receive either glipizide (``1560171``) or empagliflozin (``45774751``), with
    ``to_ingredient_id`` reporting ``1560171`` as the primary index concept.
    """

    name: str
    from_ingredient_id: int
    to_ingredient_id: int
    n_eligible: int
    n_switched: int
    switch_rate: float
    median_days_to_switch: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this switch summary to a plain dictionary."""
        return {
            "name": self.name,
            "from_ingredient_id": self.from_ingredient_id,
            "to_ingredient_id": self.to_ingredient_id,
            "n_eligible": self.n_eligible,
            "n_switched": self.n_switched,
            "switch_rate": self.switch_rate,
            "median_days_to_switch": self.median_days_to_switch,
        }


@dataclass(frozen=True, slots=True)
class DrugUtilizationTruthReport:
    """Layer-1 drug-utilization, persistence, switching, and titration ground truth.

    Attributes:
        dus_enabled: Whether longitudinal drug-utilization dynamics were enabled.
        by_ingredient: Per-ingredient persistence truth across active clinical pathways
            (excluding incidental ``pathway = 'background'`` dispensings such as
            background Losartan). Durations count inclusive calendar days
            ``[index_date, min(stop_date, cal_end, true_death_date)]`` aligned with
            ``potential_days`` and Layer-2 dispensing bounds.
        switches: Exact biological class-switching and add-on summaries.
        n_titrated_metformin_expected_prob: Configured Layer-2 Metformin dose-titration
            probability parameter from ``DrugUtilizationConfig`` (``0.0`` when disabled),
            not an observed CDM titration count.
        n_titrated_statin_expected_prob: Configured Layer-2 Atorvastatin dose-titration
            probability parameter from ``DrugUtilizationConfig`` (``0.0`` when disabled),
            not an observed CDM titration count.
    """

    dus_enabled: bool
    by_ingredient: tuple[IngredientPersistenceTruth, ...]
    switches: tuple[SwitchTruthSummary, ...]
    n_titrated_metformin_expected_prob: float
    n_titrated_statin_expected_prob: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete drug-utilization truth report to a plain dictionary."""
        return {
            "dus_enabled": self.dus_enabled,
            "by_ingredient": [row.to_dict() for row in self.by_ingredient],
            "switches": [sw.to_dict() for sw in self.switches],
            "n_titrated_metformin_expected_prob": self.n_titrated_metformin_expected_prob,
            "n_titrated_statin_expected_prob": self.n_titrated_statin_expected_prob,
        }


def _validate_ingredient_filter(
    ingredient_concept_ids: Sequence[int] | None,
) -> tuple[int, ...] | None:
    if ingredient_concept_ids is None:
        return None
    if isinstance(ingredient_concept_ids, (str, bytes)):
        raise SpecificationError(
            "ingredient_concept_ids must be a sequence of positive integer concept IDs, "
            f"got {type(ingredient_concept_ids).__name__}"
        )
    out: list[int] = []
    seen: set[int] = set()
    for cid in ingredient_concept_ids:
        if isinstance(cid, bool) or not isinstance(cid, int) or not (1 <= cid <= _MAX_INT32):
            raise SpecificationError(
                f"Each ingredient_concept_id must be an int in 1..={_MAX_INT32}, got {cid!r}"
            )
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return tuple(out)


def _read_metadata_spec(oracle_dir: Path) -> tuple[str, DrugUtilizationConfig]:
    meta_path = oracle_dir / "oracle_metadata.parquet"
    if not meta_path.is_file():
        raise FileNotFoundError(f"oracle_metadata.parquet not found in {oracle_dir}")
    meta = pq.read_table(meta_path, columns=["spec_json"])
    if meta.num_rows == 0:
        raise SpecificationError(f"oracle_metadata.parquet in {oracle_dir} is empty")
    spec_json = str(meta.column("spec_json").to_pylist()[0])
    try:
        payload = json.loads(spec_json)
        raw_dus = (payload.get("clinical") or {}).get("drug_utilization") or {}
        dus_cfg = DrugUtilizationConfig.from_spec_dict(raw_dus)
    except SpecificationError:
        raise
    except Exception as exc:
        raise SpecificationError(
            f"Unable to parse clinical.drug_utilization from oracle spec_json: {exc}"
        ) from exc
    return spec_json, dus_cfg


def _ratio_or_nan(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return float("nan")
    return float(numerator) / float(denominator)


def compute_true_drug_utilization(
    oracle_dir: Path,
    *,
    ingredient_concept_ids: Sequence[int] | None = None,
) -> DrugUtilizationTruthReport:
    """Compute exact Layer-1 drug persistence, switching, and titration ground truth.

    Queries strictly Layer-1 Parquet tables (``oracle_treatment.parquet``,
    ``oracle_person.parquet``, and ``oracle_metadata.parquet``) via DuckDB SQL
    without inspecting any Layer-2 ``cdm/`` tables.

    Args:
        oracle_dir: Path to the simulation ``oracle/`` directory.
        ingredient_concept_ids: Optional sequence of standard RxNorm ingredient
            ``concept_id``s to include in ``by_ingredient``. When ``None`` (default),
            evaluates all active clinical-pathway ingredients observed in
            ``oracle_treatment.parquet`` (excluding incidental ``pathway = 'background'``
            rows so pathway persistence such as ACEi->ARB Losartan is uncontaminated).

    Returns:
        A :class:`DrugUtilizationTruthReport` containing per-ingredient inclusive-day
        persistence metrics, exact biological switching/add-on summaries, and the
        configured Layer-2 dose-titration probability parameters.

    Raises:
        FileNotFoundError: If required oracle Parquet files are missing.
        SpecificationError: If metadata or filter arguments are invalid.
    """
    filtered_ids = _validate_ingredient_filter(ingredient_concept_ids)
    spec_json, dus_cfg = _read_metadata_spec(oracle_dir)
    _, cal_end = _parse_spec_calendar(spec_json)
    cal_end_iso = cal_end.isoformat()

    person_path = oracle_dir / "oracle_person.parquet"
    treatment_path = oracle_dir / "oracle_treatment.parquet"
    if not person_path.is_file():
        raise FileNotFoundError(f"oracle_person.parquet not found in {oracle_dir}")
    if not treatment_path.is_file():
        raise FileNotFoundError(f"oracle_treatment.parquet not found in {oracle_dir}")

    p_sql = _sql_path(person_path)
    t_sql = _sql_path(treatment_path)

    con = duckdb.connect(":memory:")
    try:
        by_ingredient: list[IngredientPersistenceTruth] = []
        if filtered_ids is None or len(filtered_ids) > 0:
            where_filters = ["t.pathway NOT IN ('background', 'background_drug')"]
            if filtered_ids is not None:
                where_filters.append(
                    "t.ingredient_concept_id IN ("
                    + ", ".join(str(cid) for cid in filtered_ids)
                    + ")"
                )
            where_clause = "WHERE " + " AND ".join(where_filters)
            pers_sql = f"""
            WITH first_episodes AS (
                SELECT
                    t.person_id,
                    t.pathway,
                    t.ingredient_concept_id,
                    t.index_date,
                    t.stop_date,
                    ROW_NUMBER() OVER (
                        PARTITION BY t.person_id, t.ingredient_concept_id
                        ORDER BY t.index_date ASC, t.stop_date DESC
                    ) AS rn
                FROM read_parquet({t_sql}) t
                {where_clause}
            ),
            warfarin_switches AS (
                SELECT DISTINCT
                    person_id,
                    index_date AS switch_date
                FROM read_parquet({t_sql})
                WHERE pathway = 'afib_stroke'
                  AND ingredient_concept_id = {ING_APIXABAN}
            ),
            initiators AS (
                SELECT
                    fe.person_id,
                    fe.ingredient_concept_id,
                    GREATEST(
                        1,
                        DATE_DIFF(
                            'day',
                            fe.index_date,
                            LEAST(
                                CASE
                                    WHEN fe.pathway = 'afib_stroke'
                                     AND fe.ingredient_concept_id = {ING_WARFARIN}
                                     AND ws.person_id IS NOT NULL
                                    THEN CAST(fe.stop_date - INTERVAL '1 DAY' AS DATE)
                                    ELSE fe.stop_date
                                END,
                                DATE '{cal_end_iso}',
                                COALESCE(p.true_death_date, DATE '{cal_end_iso}')
                            )
                        ) + 1
                    )::DOUBLE AS duration_days,
                    (
                        DATE_DIFF(
                            'day',
                            fe.index_date,
                            LEAST(
                                DATE '{cal_end_iso}',
                                COALESCE(p.true_death_date, DATE '{cal_end_iso}')
                            )
                        ) + 1
                    )::INTEGER AS potential_days,
                    p.adherence_pdc::DOUBLE AS adherence_pdc
                FROM first_episodes fe
                JOIN read_parquet({p_sql}) p
                  ON p.person_id = fe.person_id
                LEFT JOIN warfarin_switches ws
                  ON ws.person_id = fe.person_id
                 AND ws.switch_date = fe.stop_date
                WHERE fe.rn = 1
            )
            SELECT
                ingredient_concept_id::INTEGER AS ingredient_concept_id,
                COUNT(*)::BIGINT AS n_initiators,
                AVG(duration_days ORDER BY person_id)::DOUBLE AS mean_true_duration_days,
                MEDIAN(duration_days)::DOUBLE AS median_true_duration_days,
                SUM(
                    CASE WHEN potential_days >= 90 AND duration_days >= 90 THEN 1 ELSE 0 END
                )::BIGINT AS p90_num,
                SUM(CASE WHEN potential_days >= 90 THEN 1 ELSE 0 END)::BIGINT AS p90_den,
                SUM(
                    CASE WHEN potential_days >= 180 AND duration_days >= 180 THEN 1 ELSE 0 END
                )::BIGINT AS p180_num,
                SUM(CASE WHEN potential_days >= 180 THEN 1 ELSE 0 END)::BIGINT AS p180_den,
                SUM(
                    CASE WHEN potential_days >= 365 AND duration_days >= 365 THEN 1 ELSE 0 END
                )::BIGINT AS p365_num,
                SUM(CASE WHEN potential_days >= 365 THEN 1 ELSE 0 END)::BIGINT AS p365_den,
                AVG(adherence_pdc ORDER BY person_id)::DOUBLE AS mean_adherence_pdc
            FROM initiators
            GROUP BY ingredient_concept_id
            ORDER BY ingredient_concept_id ASC
            """
            rows = con.execute(pers_sql).fetchall()
            for row in rows:
                (
                    ing_id,
                    n_init,
                    mean_dur,
                    med_dur,
                    p90_num,
                    p90_den,
                    p180_num,
                    p180_den,
                    p365_num,
                    p365_den,
                    mean_pdc,
                ) = row
                by_ingredient.append(
                    IngredientPersistenceTruth(
                        ingredient_concept_id=int(ing_id),
                        n_initiators=int(n_init),
                        mean_true_duration_days=float(mean_dur),
                        median_true_duration_days=float(med_dur),
                        proportion_persistent_90d=_ratio_or_nan(int(p90_num), int(p90_den)),
                        proportion_persistent_180d=_ratio_or_nan(int(p180_num), int(p180_den)),
                        proportion_persistent_365d=_ratio_or_nan(int(p365_num), int(p365_den)),
                        mean_adherence_pdc=float(mean_pdc),
                    )
                )

        switches: list[SwitchTruthSummary] = []
        for sw_name, pathway, from_id, to_ids, require_stop in _SWITCH_SPECS:
            to_ids_sql = ", ".join(str(cid) for cid in to_ids)
            stop_cond = "AND t.index_date >= f.from_stop_date" if require_stop else ""
            sw_sql = f"""
            WITH from_ep AS (
                SELECT
                    person_id,
                    index_date AS from_index_date,
                    stop_date AS from_stop_date
                FROM read_parquet({t_sql})
                WHERE pathway = '{pathway}'
                  AND ingredient_concept_id = {from_id}
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY person_id
                    ORDER BY index_date ASC, stop_date DESC
                ) = 1
            ),
            to_ep AS (
                SELECT
                    f.person_id,
                    MIN(t.index_date) AS first_to_date
                FROM from_ep f
                JOIN read_parquet({t_sql}) t
                  ON t.person_id = f.person_id
                 AND t.pathway = '{pathway}'
                 AND t.ingredient_concept_id IN ({to_ids_sql})
                 AND t.index_date > f.from_index_date
                 {stop_cond}
                GROUP BY f.person_id
            )
            SELECT
                COUNT(*)::BIGINT AS n_eligible,
                COUNT(te.person_id)::BIGINT AS n_switched,
                MEDIAN(
                    CASE
                        WHEN te.first_to_date IS NOT NULL
                        THEN DATE_DIFF('day', f.from_index_date, te.first_to_date)::DOUBLE
                        ELSE NULL
                    END
                )::DOUBLE AS median_days_to_switch
            FROM from_ep f
            LEFT JOIN to_ep te ON te.person_id = f.person_id
            """
            sw_row = con.execute(sw_sql).fetchone()
            assert sw_row is not None
            n_elig = int(sw_row[0])
            n_sw = int(sw_row[1])
            raw_med = sw_row[2]
            med_days = (
                None
                if n_sw == 0 or raw_med is None or not math.isfinite(float(raw_med))
                else float(raw_med)
            )
            sw_rate = float(n_sw) / float(n_elig) if n_elig > 0 else 0.0
            switches.append(
                SwitchTruthSummary(
                    name=sw_name,
                    from_ingredient_id=from_id,
                    to_ingredient_id=to_ids[0],
                    n_eligible=n_elig,
                    n_switched=n_sw,
                    switch_rate=sw_rate,
                    median_days_to_switch=med_days,
                )
            )
    finally:
        con.close()

    return DrugUtilizationTruthReport(
        dus_enabled=bool(dus_cfg.enabled),
        by_ingredient=tuple(by_ingredient),
        switches=tuple(switches),
        n_titrated_metformin_expected_prob=(
            float(dus_cfg.metformin_titration_prob) if dus_cfg.enabled else 0.0
        ),
        n_titrated_statin_expected_prob=(
            float(dus_cfg.statin_titration_prob) if dus_cfg.enabled else 0.0
        ),
    )
