"""Analytical ground-truth oracle sidecar and on-demand exact risk/counterfactual evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from omopsim._errors import SpecificationError
from omopsim._rust import native as _native_mod

_EPOCH = date(1970, 1, 1)


def _sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def _normalize_cohort_table(cohort: pa.Table | dict[str, Any]) -> pa.Table:
    """Normalize a cohort input into a 2-column Arrow table `(person_id, cohort_start_date)`."""
    if isinstance(cohort, dict):
        tbl = pa.table(cohort)
    elif isinstance(cohort, pa.Table):
        tbl = cohort
    else:
        raise SpecificationError(
            f"cohort must be a pyarrow.Table or dict, got {type(cohort).__name__}"
        )

    names = set(tbl.column_names)
    if "person_id" in names:
        pid_col = tbl["person_id"].cast(pa.int64())
    elif "subject_id" in names:
        pid_col = tbl["subject_id"].cast(pa.int64())
    else:
        raise SpecificationError("cohort must contain a 'person_id' or 'subject_id' column")

    if "cohort_start_date" in names:
        raw_dates = tbl["cohort_start_date"]
    elif "index_date" in names:
        raw_dates = tbl["index_date"]
    else:
        raise SpecificationError("cohort must contain a 'cohort_start_date' or 'index_date' column")

    if pa.types.is_string(raw_dates.type) or pa.types.is_large_string(raw_dates.type):
        parsed_dates: list[date] = []
        for raw_val in raw_dates.to_pylist():
            if not isinstance(raw_val, str):
                raise SpecificationError("cohort_start_date cannot contain null values")
            parsed_dates.append(date.fromisoformat(raw_val))
        date_col = pa.array(parsed_dates, type=pa.date32())
    else:
        date_col = raw_dates.cast(pa.date32())

    return pa.table(
        {
            "row_idx": pa.array(range(tbl.num_rows), type=pa.int64()),
            "person_id": pid_col,
            "cohort_start_date": date_col,
        }
    )


@dataclass(frozen=True, slots=True)
class OracleHandle:
    """Handle to an isolated ``oracle/`` directory with exact Rust risk evaluation.

    Evaluates exact cause-specific cumulative incidence ``p*(x, h)``, event-free survival
    ``S*(x, h)``, competing mortality risk, and potential-outcome counterfactuals
    ``Y(1)`` vs ``Y(0)`` on demand using the exact same Rust hazard kernels that generated
    the synthetic population.
    """

    path: Path
    spec_sha256: str

    @classmethod
    def open(cls, path: str | Path) -> OracleHandle:
        """Open an existing ``oracle/`` Parquet directory (or simulation root containing one)."""
        root = Path(path)
        oracle_dir = root / "oracle" if (root / "oracle").is_dir() else root
        meta_path = oracle_dir / "oracle_metadata.parquet"
        if not meta_path.is_file():
            raise FileNotFoundError(f"oracle_metadata.parquet not found in {oracle_dir}")
        meta = pq.read_table(meta_path)
        sha = str(meta.column("spec_sha256").to_pylist()[0])
        return cls(path=oracle_dir, spec_sha256=sha)

    def spec_json(self) -> str:
        """Return the canonical JSON ``SimulationSpec`` stored in ``oracle_metadata``."""
        meta = pq.read_table(self.path / "oracle_metadata.parquet")
        return str(meta.column("spec_json").to_pylist()[0])

    def person_table(self) -> pa.Table:
        """Read ``oracle_person.parquet`` as a PyArrow table."""
        return pq.read_table(self.path / "oracle_person.parquet")

    def disease_onset_table(self) -> pa.Table:
        """Read ``oracle_disease_onset.parquet`` as a PyArrow table."""
        return pq.read_table(self.path / "oracle_disease_onset.parquet")

    def treatment_table(self) -> pa.Table:
        """Read ``oracle_treatment.parquet`` as a PyArrow table."""
        return pq.read_table(self.path / "oracle_treatment.parquet")

    def _prepare_cohort_features(
        self, cohort: pa.Table | dict[str, Any]
    ) -> tuple[pa.Table, dict[str, NDArray[Any]]]:
        """Join cohort entries against oracle Parquet tables into contiguous NumPy arrays."""
        norm = _normalize_cohort_table(cohort)
        con = duckdb.connect(":memory:")
        try:
            con.register("_cohort_in", norm)
            p_path = _sql_path(self.path / "oracle_person.parquet")
            d_path = _sql_path(self.path / "oracle_disease_onset.parquet")
            t_path = _sql_path(self.path / "oracle_treatment.parquet")

            joined = con.sql(
                f"""
                WITH cond_flags AS (
                    SELECT
                        person_id,
                        MAX(
                            CASE WHEN condition_concept_id = 4027663 THEN 1 ELSE 0 END
                        ) AS has_ulcer,
                        MAX(CASE WHEN condition_concept_id = 313217 THEN 1 ELSE 0 END) AS has_afib,
                        MAX(CASE WHEN condition_concept_id = 320128 THEN 1 ELSE 0 END) AS has_htn,
                        MAX(CASE WHEN condition_concept_id = 317576 THEN 1 ELSE 0 END) AS has_cad
                    FROM read_parquet({d_path})
                    GROUP BY person_id
                ),
                treat_flags AS (
                    SELECT
                        person_id,
                        MAX(CASE
                            WHEN ingredient_concept_id = 1118084 THEN 2
                            WHEN ingredient_concept_id IN (1124300, 1115008, 1177480) THEN 1
                            ELSE 0
                        END) AS nsaid_arm,
                        MAX(CASE
                            WHEN ingredient_concept_id IN (43013024, 40241331) THEN 2
                            WHEN ingredient_concept_id = 1310149 THEN 1
                            ELSE 0
                        END) AS anticoag_arm
                    FROM read_parquet({t_path})
                    GROUP BY person_id
                )
                SELECT
                    c.row_idx,
                    c.person_id,
                    c.cohort_start_date,
                    DATE_DIFF('day', DATE '1970-01-01', p.true_birth_date)::INTEGER AS birth_day,
                    DATE_DIFF('day', DATE '1970-01-01', c.cohort_start_date)::INTEGER AS index_day,
                    p.u1, p.u2, p.u3, p.u4, p.u5,
                    p.u_unobs,
                    p.care_seeking,
                    COALESCE(cf.has_ulcer, 0)::UTINYINT AS has_ulcer,
                    COALESCE(cf.has_afib, 0)::UTINYINT AS has_afib,
                    COALESCE(cf.has_htn, 0)::UTINYINT AS has_htn,
                    COALESCE(cf.has_cad, 0)::UTINYINT AS has_cad,
                    COALESCE(tf.nsaid_arm, 0)::INTEGER AS nsaid_arm,
                    COALESCE(tf.anticoag_arm, 0)::INTEGER AS anticoag_arm
                FROM _cohort_in c
                JOIN read_parquet({p_path}) p ON p.person_id = c.person_id
                LEFT JOIN cond_flags cf ON cf.person_id = c.person_id
                LEFT JOIN treat_flags tf ON tf.person_id = c.person_id
                ORDER BY c.row_idx
                """
            ).to_arrow_table()
        finally:
            con.close()

        if joined.num_rows != norm.num_rows:
            missing = norm.num_rows - joined.num_rows
            raise SpecificationError(
                f"{missing} cohort person_id(s) were not found in oracle_person.parquet"
            )

        arrays: dict[str, NDArray[Any]] = {
            "birth_days": np.ascontiguousarray(joined["birth_day"].to_numpy(), dtype=np.int32),
            "index_days": np.ascontiguousarray(joined["index_day"].to_numpy(), dtype=np.int32),
            "u1": np.ascontiguousarray(joined["u1"].to_numpy(), dtype=np.float64),
            "u2": np.ascontiguousarray(joined["u2"].to_numpy(), dtype=np.float64),
            "u3": np.ascontiguousarray(joined["u3"].to_numpy(), dtype=np.float64),
            "u4": np.ascontiguousarray(joined["u4"].to_numpy(), dtype=np.float64),
            "u5": np.ascontiguousarray(joined["u5"].to_numpy(), dtype=np.float64),
            "u_unobs": np.ascontiguousarray(joined["u_unobs"].to_numpy(), dtype=np.float64),
            "care_seeking": np.ascontiguousarray(
                joined["care_seeking"].to_numpy(), dtype=np.float64
            ),
            "has_ulcer": np.ascontiguousarray(joined["has_ulcer"].to_numpy(), dtype=np.uint8),
            "has_afib": np.ascontiguousarray(joined["has_afib"].to_numpy(), dtype=np.uint8),
            "has_htn": np.ascontiguousarray(joined["has_htn"].to_numpy(), dtype=np.uint8),
            "has_cad": np.ascontiguousarray(joined["has_cad"].to_numpy(), dtype=np.uint8),
            "nsaid_arm": np.ascontiguousarray(joined["nsaid_arm"].to_numpy(), dtype=np.int32),
            "anticoag_arm": np.ascontiguousarray(joined["anticoag_arm"].to_numpy(), dtype=np.int32),
        }
        return joined, arrays

    def predict_risk(
        self,
        cohort: pa.Table | dict[str, Any],
        outcome: str,
        *,
        horizon_days: float = 365.0,
        intervention: str = "observed",
    ) -> pa.Table:
        """Compute exact analytical cause-specific risk and survival for every cohort row.

        Args:
            cohort: Table or dict with ``(person_id | subject_id, cohort_start_date | index_date)``.
            outcome: Target outcome (``"gi_bleed"``, ``"stroke"``, ``"ami"``, ``"death"``,
                ``"negative_control:<0..24>"``, or a standard concept ID string).
            horizon_days: Prediction horizon in days (default ``365.0``).
            intervention: ``"observed"`` (factual treatment state) or a counterfactual
                intervention (e.g. ``"celecoxib"``, ``"non_selective_nsaid"``, ``"doac"``,
                ``"warfarin"``, ``"none"``).

        Returns:
            PyArrow table with ``person_id``, ``cohort_start_date``, ``true_risk``,
            ``true_survival``, ``true_competing_death_risk``, and ``true_annual_hazard``.
        """
        joined, arr = self._prepare_cohort_features(cohort)
        spec_json = self.spec_json()
        try:
            risk, surv, death_risk, rate = _native_mod().oracle_evaluate_risk(
                spec_json,
                outcome,
                float(horizon_days),
                intervention,
                arr["birth_days"],
                arr["index_days"],
                arr["u1"],
                arr["u2"],
                arr["u3"],
                arr["u4"],
                arr["u5"],
                arr["u_unobs"],
                arr["care_seeking"],
                arr["has_ulcer"],
                arr["has_afib"],
                arr["has_htn"],
                arr["has_cad"],
                arr["nsaid_arm"],
                arr["anticoag_arm"],
            )
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

        return pa.table(
            {
                "person_id": joined["person_id"],
                "cohort_start_date": joined["cohort_start_date"],
                "true_risk": pa.array(risk, type=pa.float64()),
                "true_survival": pa.array(surv, type=pa.float64()),
                "true_competing_death_risk": pa.array(death_risk, type=pa.float64()),
                "true_annual_hazard": pa.array(rate, type=pa.float64()),
            }
        )

    def counterfactuals(
        self,
        cohort: pa.Table | dict[str, Any],
        outcome: str,
        treat_1: str,
        treat_0: str,
        *,
        horizon_days: float = 365.0,
    ) -> pa.Table:
        """Evaluate exact per-patient potential outcomes ``do(A=treat_1)`` vs ``do(A=treat_0)``."""
        joined, arr = self._prepare_cohort_features(cohort)
        spec_json = self.spec_json()
        try:
            r1, s1, _, _ = _native_mod().oracle_evaluate_risk(
                spec_json,
                outcome,
                float(horizon_days),
                treat_1,
                arr["birth_days"],
                arr["index_days"],
                arr["u1"],
                arr["u2"],
                arr["u3"],
                arr["u4"],
                arr["u5"],
                arr["u_unobs"],
                arr["care_seeking"],
                arr["has_ulcer"],
                arr["has_afib"],
                arr["has_htn"],
                arr["has_cad"],
                arr["nsaid_arm"],
                arr["anticoag_arm"],
            )
            r0, s0, _, _ = _native_mod().oracle_evaluate_risk(
                spec_json,
                outcome,
                float(horizon_days),
                treat_0,
                arr["birth_days"],
                arr["index_days"],
                arr["u1"],
                arr["u2"],
                arr["u3"],
                arr["u4"],
                arr["u5"],
                arr["u_unobs"],
                arr["care_seeking"],
                arr["has_ulcer"],
                arr["has_afib"],
                arr["has_htn"],
                arr["has_cad"],
                arr["nsaid_arm"],
                arr["anticoag_arm"],
            )
            hr = _native_mod().oracle_structural_hr(spec_json, outcome, treat_1, treat_0)
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

        cate = r1 - r0
        return pa.table(
            {
                "person_id": joined["person_id"],
                "cohort_start_date": joined["cohort_start_date"],
                "risk_1": pa.array(r1, type=pa.float64()),
                "risk_0": pa.array(r0, type=pa.float64()),
                "cate": pa.array(cate, type=pa.float64()),
                "survival_1": pa.array(s1, type=pa.float64()),
                "survival_0": pa.array(s0, type=pa.float64()),
                "true_hr": pa.array(np.full(len(r1), hr, dtype=np.float64), type=pa.float64()),
            }
        )

    def true_hr(self, outcome: str, treat_1: str, treat_0: str) -> float:
        """Return the exact structural hazard ratio ``HR(treat_1 vs treat_0)`` for ``outcome``."""
        try:
            return float(
                _native_mod().oracle_structural_hr(self.spec_json(), outcome, treat_1, treat_0)
            )
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc
