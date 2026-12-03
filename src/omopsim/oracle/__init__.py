"""Analytical ground-truth oracle sidecar and on-demand exact risk/counterfactual evaluator."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from omopsim._errors import SpecificationError
from omopsim._rust import native as _native_mod
from omopsim.oracle.dus import (
    DrugUtilizationTruthReport,
    IngredientPersistenceTruth,
    SwitchTruthSummary,
    compute_true_drug_utilization,
)
from omopsim.oracle.epi import (
    CONDITION_ALIASES,
    ResolvedCondition,
    compute_true_incidence,
    compute_true_prevalence,
    resolve_condition,
)
from omopsim.oracle.epi import (
    NEGATIVE_CONTROL_IDS as _NEGATIVE_CONTROL_IDS,
)
from omopsim.oracle.network import (
    NetworkEffectReport,
    NetworkOracleHandle,
    SiteEffectSummary,
)
from omopsim.oracle.phenotype import (
    ConfidenceInterval,
    LagSummary,
    PhenotypeEvaluationReport,
    PhenotypeMetrics,
    PhenotypeMode,
    evaluate_phenotype,
)
from omopsim.oracle.sccs import SccsTruthReport, compute_true_irr

_EPOCH = date(1970, 1, 1)
_NO_DAY = -(2**31)
_PRIMARY_OUTCOME_CIDS: frozenset[int] = frozenset(
    {192671, 443454, 312327, 316139, 46271022, 4182210, 132797, 31967}
)

__all__ = [
    "CONDITION_ALIASES",
    "ConfidenceInterval",
    "DrugUtilizationTruthReport",
    "IngredientPersistenceTruth",
    "LagSummary",
    "MarginalEffectReport",
    "NetworkEffectReport",
    "NetworkOracleHandle",
    "OracleHandle",
    "PhenotypeEvaluationReport",
    "PhenotypeMetrics",
    "PhenotypeMode",
    "ResolvedCondition",
    "SccsTruthReport",
    "SiteEffectSummary",
    "SwitchTruthSummary",
    "compute_true_drug_utilization",
    "compute_true_irr",
    "resolve_condition",
]


def _sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def _resolve_target_nc_concept_id(
    outcome: int | str,
    nc_concepts: Sequence[int] = _NEGATIVE_CONTROL_IDS,
) -> int:
    """Return the standard concept_id if `outcome` targets a negative control, else -1."""
    if isinstance(outcome, bool):
        return -1
    if isinstance(outcome, int):
        return outcome if outcome in nc_concepts else -1
    low = outcome.strip().lower()
    if low.startswith("negative_control:"):
        try:
            idx = int(low.split(":", 1)[1])
        except ValueError:
            return -1
        if 0 <= idx < len(nc_concepts):
            return int(nc_concepts[idx])
        return -1
    try:
        cid = int(low)
    except ValueError:
        return -1
    return cid if cid in nc_concepts else -1


def _normalize_cohort_table(cohort: pa.Table | dict[str, Any]) -> pa.Table:
    """Normalize a cohort input into `(row_idx, person_id, cohort_start_date)`."""
    if isinstance(cohort, dict):
        try:
            tbl = pa.table(cohort)
        except Exception as exc:
            raise SpecificationError(f"invalid cohort dictionary: {exc}") from exc
    elif isinstance(cohort, pa.Table):
        tbl = cohort
    else:
        raise SpecificationError(
            f"cohort must be a pyarrow.Table or dict, got {type(cohort).__name__}"
        )

    names = set(tbl.column_names)
    try:
        if "person_id" in names:
            pid_col = tbl["person_id"].cast(pa.int64())
        elif "subject_id" in names:
            pid_col = tbl["subject_id"].cast(pa.int64())
        else:
            raise SpecificationError("cohort must contain a 'person_id' or 'subject_id' column")
    except SpecificationError:
        raise
    except Exception as exc:
        raise SpecificationError(f"invalid person_id/subject_id column: {exc}") from exc

    if pid_col.null_count > 0:
        raise SpecificationError("cohort person_id/subject_id column cannot contain null values")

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
            try:
                parsed_dates.append(date.fromisoformat(raw_val))
            except ValueError as exc:
                raise SpecificationError(
                    f"invalid ISO date in cohort_start_date: {raw_val!r}"
                ) from exc
        date_col = pa.array(parsed_dates, type=pa.date32())
    else:
        try:
            date_col = raw_dates.cast(pa.date32())
        except Exception as exc:
            raise SpecificationError(f"invalid cohort_start_date column: {exc}") from exc
        if date_col.null_count > 0:
            raise SpecificationError("cohort_start_date cannot contain null values")

    return pa.table(
        {
            "row_idx": pa.array(range(tbl.num_rows), type=pa.int64()),
            "person_id": pid_col,
            "cohort_start_date": date_col,
        }
    )


@dataclass(frozen=True, slots=True)
class MarginalEffectReport:
    """Cohort-level marginal causal estimands over ``[0, horizon_days]``.

    Computed by averaging exact individual potential-outcome curves across all
    cohort entries alive at index under sustained ``do(treat_1)`` vs ``do(treat_0)``,
    including restricted mean event-free survival time (RMST) and the exact
    Struthers-Kalbfleisch / Lin-Wei pseudo-true marginal Cox hazard ratio.
    """

    outcome: str
    treat_1: str
    treat_0: str
    horizon_days: float
    n_alive_at_index: int
    mean_risk_treated: float
    mean_risk_comparator: float
    marginal_rd: float
    marginal_rr: float
    marginal_log_rr: float
    rmst_treated: float
    rmst_comparator: float
    rmst_diff: float
    pseudo_true_marginal_cox_hr: float
    pseudo_true_marginal_log_hr: float


def _extract_cohort_arrays(
    cohort: pa.Table | dict[str, Any],
) -> tuple[pa.Table, NDArray[np.int64], NDArray[np.int32]]:
    """Normalize cohort input and return ``(table, person_ids_i64, index_days_i32)``."""
    norm = _normalize_cohort_table(cohort)
    pids = np.ascontiguousarray(norm["person_id"].to_numpy(), dtype=np.int64)
    idx_days = np.ascontiguousarray(
        norm["cohort_start_date"].cast(pa.int32()).to_numpy(), dtype=np.int32
    )
    return norm, pids, idx_days


@dataclass(frozen=True, slots=True)
class OracleHandle:
    """Handle to an isolated ``oracle/`` directory with exact Rust risk evaluation.

    Evaluates exact cause-specific cumulative incidence ``p*(x, h)``, event-free survival
    ``S*(x, h)``, competing mortality risk, and potential-outcome counterfactuals
    ``Y(1)`` vs ``Y(0)`` conditioned strictly on history ``<= cohort_start_date`` using the
    exact same Rust hazard kernels that generated the synthetic population.
    """

    path: Path
    spec_sha256: str
    _nc_concepts_cache: tuple[int, ...] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    _custom_tco_outcome_ids_cache: frozenset[int] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    @classmethod
    def open(cls, path: str | Path) -> OracleHandle:
        """Open an existing ``oracle/`` Parquet directory (or simulation root containing one)."""
        root = Path(path)
        oracle_dir = root / "oracle" if (root / "oracle").is_dir() else root
        meta_path = oracle_dir / "oracle_metadata.parquet"
        if not meta_path.is_file():
            raise FileNotFoundError(f"oracle_metadata.parquet not found in {oracle_dir}")
        meta = pq.read_table(meta_path)
        if meta.num_rows == 0 or "spec_sha256" not in meta.column_names:
            raise SpecificationError(f"oracle_metadata.parquet in {oracle_dir} is empty or invalid")
        sha = str(meta.column("spec_sha256").to_pylist()[0])
        # Guard against mismatched cdm/ vs oracle/ directories when opening a simulation root
        cdm_src = oracle_dir.parent / "cdm" / "cdm_source.parquet"
        if cdm_src.is_file():
            src_tbl = pq.read_table(cdm_src, columns=["source_description"])
            descs = src_tbl.column("source_description").to_pylist()
            if descs and isinstance(descs[0], str) and "sha256=" in descs[0]:
                if f"sha256={sha}" not in descs[0]:
                    raise SpecificationError(
                        f"Mismatched cdm/ and oracle/ directories under {oracle_dir.parent}: "
                        f"oracle sha256={sha} does not match cdm_source.source_description"
                    )
        return cls(path=oracle_dir, spec_sha256=sha)

    def spec_json(self) -> str:
        """Return the canonical JSON ``SimulationSpec`` stored in ``oracle_metadata``."""
        meta = pq.read_table(self.path / "oracle_metadata.parquet")
        if meta.num_rows == 0 or "spec_json" not in meta.column_names:
            raise SpecificationError(f"oracle_metadata.parquet in {self.path} is empty or invalid")
        return str(meta.column("spec_json").to_pylist()[0])

    def dgp_version(self) -> int:
        """Return the DGP version recorded in ``oracle_metadata`` (defaults to ``1`` on v0.1)."""
        meta = pq.read_table(self.path / "oracle_metadata.parquet")
        if meta.num_rows == 0 or "dgp_version" not in meta.column_names:
            return 1
        val = meta.column("dgp_version").to_pylist()[0]
        return 1 if val is None else int(val)

    def bio_spec_sha256(self) -> str | None:
        """Return the Layer-1 biological-only SHA-256 recorded in ``oracle_metadata``."""
        meta = pq.read_table(self.path / "oracle_metadata.parquet")
        if meta.num_rows == 0 or "bio_spec_sha256" not in meta.column_names:
            return None
        return str(meta.column("bio_spec_sha256").to_pylist()[0])

    def vocab_content_sha256(self) -> str | None:
        """Return the vocabulary content SHA-256 recorded in ``oracle_metadata``."""
        meta = pq.read_table(self.path / "oracle_metadata.parquet")
        if meta.num_rows == 0 or "vocab_content_sha256" not in meta.column_names:
            return None
        return str(meta.column("vocab_content_sha256").to_pylist()[0])

    def negative_control_concepts(self) -> tuple[int, ...]:
        """Return the resolved negative-control ``concept_id`` tuple for this simulation.

        Reads and caches ``negative_control_concepts_json`` from
        ``oracle_metadata.parquet``. Falls back gracefully to the 25 legacy
        :data:`~omopsim.oracle.epi.NEGATIVE_CONTROL_IDS` when the column is absent in
        pre-M4a outputs.
        """
        if self._nc_concepts_cache is not None:
            return self._nc_concepts_cache
        meta = pq.read_table(self.path / "oracle_metadata.parquet")
        result: tuple[int, ...]
        if meta.num_rows > 0 and "negative_control_concepts_json" in meta.column_names:
            raw = meta.column("negative_control_concepts_json").to_pylist()[0]
            if isinstance(raw, str) and raw.strip():
                try:
                    parsed = json.loads(raw)
                except Exception as exc:
                    raise SpecificationError(
                        f"Invalid negative_control_concepts_json in {self.path}: {exc}"
                    ) from exc
                if not isinstance(parsed, list):
                    raise SpecificationError(
                        f"negative_control_concepts_json in {self.path} must be a JSON list"
                    )
                result = tuple(int(x) for x in parsed)
            else:
                result = tuple(_NEGATIVE_CONTROL_IDS)
        else:
            result = tuple(_NEGATIVE_CONTROL_IDS)
        object.__setattr__(self, "_nc_concepts_cache", result)
        return result

    def _custom_tco_outcome_ids(self) -> frozenset[int]:
        """Return cached set of ``outcome_concept_id`` values declared in ``custom_tcos``."""
        if self._custom_tco_outcome_ids_cache is not None:
            return self._custom_tco_outcome_ids_cache
        try:
            spec = json.loads(self.spec_json())
        except Exception:
            spec = {}
        raw_tcos = spec.get("clinical", {}).get("custom_tcos", ()) if isinstance(spec, dict) else ()
        cids: set[int] = set()
        if isinstance(raw_tcos, list):
            for tco in raw_tcos:
                if isinstance(tco, dict) and isinstance(tco.get("outcome_concept_id"), int):
                    cids.add(int(tco["outcome_concept_id"]))
        frozen = frozenset(cids)
        object.__setattr__(self, "_custom_tco_outcome_ids_cache", frozen)
        return frozen

    def _normalize_native_outcome(self, outcome: int | str) -> str:
        """Map dynamic negative-control concept IDs to ``negative_control:<idx>``.

        Primary outcomes and declarative ``custom_tcos`` take precedence over
        ``negative_control_concepts`` to match Rust ``oracle_prep.rs``.
        """
        if isinstance(outcome, bool):
            raise SpecificationError(f"outcome must be a str or int concept_id, got {outcome!r}")
        if isinstance(outcome, int):
            if (
                outcome not in _PRIMARY_OUTCOME_CIDS
                and outcome not in self._custom_tco_outcome_ids()
            ):
                nc_pool = self.negative_control_concepts()
                try:
                    idx = nc_pool.index(outcome)
                    return f"negative_control:{idx}"
                except ValueError:
                    pass
            return str(outcome)
        if not isinstance(outcome, str):
            raise SpecificationError(
                f"outcome must be a str or int concept_id, got {type(outcome).__name__}"
            )
        low = outcome.strip().lower()
        if low.isascii() and low.isdigit():
            cid = int(low)
            if cid not in _PRIMARY_OUTCOME_CIDS and cid not in self._custom_tco_outcome_ids():
                nc_pool = self.negative_control_concepts()
                try:
                    idx = nc_pool.index(cid)
                    return f"negative_control:{idx}"
                except ValueError:
                    pass
        return outcome

    def person_table(self) -> pa.Table:
        """Read ``oracle_person.parquet`` as a PyArrow table."""
        return pq.read_table(self.path / "oracle_person.parquet")

    def disease_onset_table(self) -> pa.Table:
        """Read ``oracle_disease_onset.parquet`` as a PyArrow table."""
        return pq.read_table(self.path / "oracle_disease_onset.parquet")

    def treatment_table(self) -> pa.Table:
        """Read ``oracle_treatment.parquet`` as a PyArrow table."""
        return pq.read_table(self.path / "oracle_treatment.parquet")

    def coded_event_table(self) -> pa.Table | None:
        """Read ``oracle_coded_event.parquet`` if present in ``oracle/``, else ``None``."""
        coded_path = self.path / "oracle_coded_event.parquet"
        if not coded_path.is_file():
            return None
        return pq.read_table(coded_path)

    def _prepare_cohort_features(
        self,
        cohort: pa.Table | dict[str, Any],
        outcome: int | str,
    ) -> tuple[pa.Table, dict[str, NDArray[Any]]]:
        """Join cohort entries strictly against `<= cohort_start_date` oracle state."""
        norm = _normalize_cohort_table(cohort)
        target_nc_cid = _resolve_target_nc_concept_id(outcome, self.negative_control_concepts())

        con = duckdb.connect(":memory:")
        try:
            con.register("_cohort_in", norm)
            p_path = _sql_path(self.path / "oracle_person.parquet")
            d_path = _sql_path(self.path / "oracle_disease_onset.parquet")
            t_path = _sql_path(self.path / "oracle_treatment.parquet")

            joined = con.sql(
                f"""
                WITH cond_at_idx AS (
                    SELECT
                        c.row_idx,
                        MAX(CASE WHEN d.condition_concept_id = 320128
                                 THEN 1 ELSE 0 END) AS has_htn,
                        MAX(CASE WHEN d.condition_concept_id = 432867
                                 THEN 1 ELSE 0 END) AS has_lipid,
                        MAX(CASE WHEN d.condition_concept_id = 201826
                                 THEN 1 ELSE 0 END) AS has_t2dm,
                        MAX(CASE WHEN d.condition_concept_id = 46271022
                                 THEN 1 ELSE 0 END) AS has_ckd,
                        MAX(CASE WHEN d.condition_concept_id = 317576
                                 THEN 1 ELSE 0 END) AS has_cad,
                        MAX(CASE WHEN d.condition_concept_id = 313217
                                 THEN 1 ELSE 0 END) AS has_afib,
                        MAX(CASE WHEN d.condition_concept_id = 4027663
                                 THEN 1 ELSE 0 END) AS has_ulcer,
                        MAX(CASE WHEN d.condition_concept_id = 80180
                                 THEN 1 ELSE 0 END) AS has_oa,
                        MAX(CASE WHEN d.condition_concept_id = 255573
                                 THEN 1 ELSE 0 END) AS has_copd,
                        MAX(CASE WHEN d.condition_concept_id = 316139
                                 THEN 1 ELSE 0 END) AS has_chf,
                        MAX(CASE WHEN d.condition_concept_id = 443392
                                 THEN 1 ELSE 0 END) AS has_malig,
                        MAX(CASE WHEN d.condition_concept_id = 4182210
                                 THEN 1 ELSE 0 END) AS has_dementia,
                        MAX(CASE WHEN d.condition_concept_id = 312327
                                 THEN 1 ELSE 0 END) AS has_ami,
                        MAX(CASE WHEN d.condition_concept_id = 443454
                                 THEN 1 ELSE 0 END) AS has_stroke,
                        MAX(CASE WHEN d.condition_concept_id = {target_nc_cid}
                                 THEN 1 ELSE 0 END) AS has_prior_nc,
                        MAX(CASE WHEN d.condition_concept_id = 192671
                                 THEN DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)
                                 ELSE NULL END) AS last_gi_day,
                        MAX(CASE WHEN d.condition_concept_id = 312327
                                 THEN DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)
                                 ELSE NULL END) AS last_ami_day,
                        MAX(CASE WHEN d.condition_concept_id = 443454
                                 THEN DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)
                                 ELSE NULL END) AS last_stroke_day,
                        MAX(CASE WHEN d.condition_concept_id = 132797
                                 THEN DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)
                                 ELSE NULL END) AS last_sepsis_day,
                        MAX(CASE WHEN d.condition_concept_id = 37311061
                                 THEN DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)
                                 ELSE NULL END) AS last_covid_day,
                        MAX(CASE WHEN d.condition_concept_id = 4266367
                                 THEN DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)
                                 ELSE NULL END) AS last_flu_day,
                        MAX(CASE WHEN d.condition_concept_id = 255848
                                 THEN DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)
                                 ELSE NULL END) AS last_pneum_day,
                        LEAST(
                            SUM(CASE WHEN d.condition_concept_id = 192671 THEN 1 ELSE 0 END),
                            255
                        )::INTEGER AS prior_gi_count,
                        LEAST(
                            SUM(CASE WHEN d.condition_concept_id = 4266367 THEN 1 ELSE 0 END),
                            255
                        )::INTEGER AS prior_flu_count,
                        LEAST(
                            SUM(CASE WHEN d.condition_concept_id = 37311061 THEN 1 ELSE 0 END),
                            255
                        )::INTEGER AS prior_covid_count,
                        LEAST(
                            SUM(CASE WHEN d.condition_concept_id = 255848 THEN 1 ELSE 0 END),
                            255
                        )::INTEGER AS prior_pneum_count,
                        SUM(CASE
                            WHEN d.condition_concept_id IN (4266367, 37311061)
                            THEN EXP(
                                -0.14 * CAST(
                                    DATE_DIFF('day', d.true_onset_date, c.cohort_start_date)
                                    AS DOUBLE
                                )
                            )
                            ELSE 0.0
                        END)::DOUBLE AS hawkes_trigger_sum
                    FROM _cohort_in c
                    LEFT JOIN read_parquet({d_path}) d
                      ON d.person_id = c.person_id
                     AND d.true_onset_date <= c.cohort_start_date
                    GROUP BY c.row_idx
                ),
                treat_at_idx AS (
                    SELECT
                        c.row_idx,
                        MAX(CASE
                            WHEN t.ingredient_concept_id IN (1118084, 1124300, 1115008, 1177480)
                            THEN 1 ELSE 0
                        END) AS ever_nsaid,
                        MAX(CASE
                            WHEN t.stop_date > c.cohort_start_date
                             AND t.ingredient_concept_id = 1118084 THEN 2
                            WHEN t.stop_date > c.cohort_start_date
                             AND t.ingredient_concept_id IN (1124300, 1115008, 1177480) THEN 1
                            ELSE 0
                        END) AS nsaid_arm,
                        MAX(CASE
                            WHEN t.stop_date > c.cohort_start_date
                             AND t.ingredient_concept_id IN (43013024, 40241331) THEN 2
                            WHEN t.stop_date > c.cohort_start_date
                             AND t.ingredient_concept_id = 1310149 THEN 1
                            ELSE 0
                        END) AS anticoag_arm,
                        MAX(CASE
                            WHEN t.stop_date > c.cohort_start_date
                             AND t.ingredient_concept_id = 923645 THEN 1
                            ELSE 0
                        END) AS on_ppi
                    FROM _cohort_in c
                    LEFT JOIN read_parquet({t_path}) t
                      ON t.person_id = c.person_id
                     AND t.index_date <= c.cohort_start_date
                    GROUP BY c.row_idx
                )
                SELECT
                    c.row_idx,
                    c.person_id,
                    c.cohort_start_date,
                    DATE_DIFF('day', DATE '1970-01-01', p.true_birth_date)::INTEGER AS birth_day,
                    DATE_DIFF('day', DATE '1970-01-01', c.cohort_start_date)::INTEGER AS index_day,
                    p.u1, p.u2, p.u3, p.u4, p.u5,
                    p.u_unobs,
                    p.deprivation,
                    p.care_seeking,
                    p.adherence_pdc,
                    p.provider_iv AS provider_iv_nsaid,
                    p.provider_iv_anticoag,
                    (
                        (CASE WHEN p.gender_concept_id = 8532 THEN 1 ELSE 0 END)
                        | (CASE
                             WHEN p.true_death_date IS NOT NULL
                              AND p.true_death_date <= c.cohort_start_date THEN 2
                             ELSE 0
                           END)
                        | (COALESCE(cf.has_htn, 0) * 4)
                        | (COALESCE(cf.has_lipid, 0) * 8)
                        | (COALESCE(cf.has_t2dm, 0) * 16)
                        | (COALESCE(cf.has_ckd, 0) * 32)
                        | (COALESCE(cf.has_cad, 0) * 64)
                        | (COALESCE(cf.has_afib, 0) * 128)
                        | (COALESCE(cf.has_ulcer, 0) * 256)
                        | (COALESCE(cf.has_oa, 0) * 512)
                        | (COALESCE(cf.has_copd, 0) * 1024)
                        | (COALESCE(cf.has_chf, 0) * 2048)
                        | (COALESCE(cf.has_malig, 0) * 4096)
                        | (COALESCE(cf.has_dementia, 0) * 8192)
                        | (COALESCE(cf.has_ami, 0) * 16384)
                        | (COALESCE(cf.has_stroke, 0) * 32768)
                        | (COALESCE(tf.ever_nsaid, 0) * 65536)
                        | (COALESCE(tf.on_ppi, 0) * 131072)
                        | (COALESCE(cf.has_prior_nc, 0) * 262144)
                    )::UINTEGER AS state_flags,
                    COALESCE(tf.nsaid_arm, 0)::INTEGER AS nsaid_arm,
                    COALESCE(tf.anticoag_arm, 0)::INTEGER AS anticoag_arm,
                    COALESCE(cf.last_gi_day, {_NO_DAY})::INTEGER AS last_gi_day,
                    COALESCE(cf.last_ami_day, {_NO_DAY})::INTEGER AS last_ami_day,
                    COALESCE(cf.last_stroke_day, {_NO_DAY})::INTEGER AS last_stroke_day,
                    COALESCE(cf.last_sepsis_day, {_NO_DAY})::INTEGER AS last_sepsis_day,
                    COALESCE(cf.last_covid_day, {_NO_DAY})::INTEGER AS last_covid_day,
                    COALESCE(cf.last_flu_day, {_NO_DAY})::INTEGER AS last_flu_day,
                    COALESCE(cf.last_pneum_day, {_NO_DAY})::INTEGER AS last_pneum_day,
                    (
                        (COALESCE(cf.prior_gi_count, 0) & 255)
                        | ((COALESCE(cf.prior_flu_count, 0) & 255) * 256)
                        | ((COALESCE(cf.prior_covid_count, 0) & 255) * 65536)
                        | ((COALESCE(cf.prior_pneum_count, 0) & 255) * 16777216)
                    )::UINTEGER AS prior_counts,
                    COALESCE(cf.hawkes_trigger_sum, 0.0)::DOUBLE AS hawkes_trigger_sum
                FROM _cohort_in c
                JOIN read_parquet({p_path}) p ON p.person_id = c.person_id
                LEFT JOIN cond_at_idx cf ON cf.row_idx = c.row_idx
                LEFT JOIN treat_at_idx tf ON tf.row_idx = c.row_idx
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
            "person_ids": np.ascontiguousarray(joined["person_id"].to_numpy(), dtype=np.int64),
            "birth_days": np.ascontiguousarray(joined["birth_day"].to_numpy(), dtype=np.int32),
            "index_days": np.ascontiguousarray(joined["index_day"].to_numpy(), dtype=np.int32),
            "u1": np.ascontiguousarray(joined["u1"].to_numpy(), dtype=np.float64),
            "u2": np.ascontiguousarray(joined["u2"].to_numpy(), dtype=np.float64),
            "u3": np.ascontiguousarray(joined["u3"].to_numpy(), dtype=np.float64),
            "u4": np.ascontiguousarray(joined["u4"].to_numpy(), dtype=np.float64),
            "u5": np.ascontiguousarray(joined["u5"].to_numpy(), dtype=np.float64),
            "u_unobs": np.ascontiguousarray(joined["u_unobs"].to_numpy(), dtype=np.float64),
            "deprivation": np.ascontiguousarray(joined["deprivation"].to_numpy(), dtype=np.float64),
            "care_seeking": np.ascontiguousarray(
                joined["care_seeking"].to_numpy(), dtype=np.float64
            ),
            "adherence_pdc": np.ascontiguousarray(
                joined["adherence_pdc"].to_numpy(), dtype=np.float64
            ),
            "provider_iv_nsaid": np.ascontiguousarray(
                joined["provider_iv_nsaid"].to_numpy(), dtype=np.float64
            ),
            "provider_iv_anticoag": np.ascontiguousarray(
                joined["provider_iv_anticoag"].to_numpy(), dtype=np.float64
            ),
            "state_flags": np.ascontiguousarray(joined["state_flags"].to_numpy(), dtype=np.uint32),
            "nsaid_arm": np.ascontiguousarray(joined["nsaid_arm"].to_numpy(), dtype=np.int32),
            "anticoag_arm": np.ascontiguousarray(joined["anticoag_arm"].to_numpy(), dtype=np.int32),
            "last_gi_days": np.ascontiguousarray(joined["last_gi_day"].to_numpy(), dtype=np.int32),
            "last_ami_days": np.ascontiguousarray(
                joined["last_ami_day"].to_numpy(), dtype=np.int32
            ),
            "last_stroke_days": np.ascontiguousarray(
                joined["last_stroke_day"].to_numpy(), dtype=np.int32
            ),
            "last_sepsis_days": np.ascontiguousarray(
                joined["last_sepsis_day"].to_numpy(), dtype=np.int32
            ),
            "last_covid_days": np.ascontiguousarray(
                joined["last_covid_day"].to_numpy(), dtype=np.int32
            ),
            "last_flu_days": np.ascontiguousarray(
                joined["last_flu_day"].to_numpy(), dtype=np.int32
            ),
            "last_pneum_days": np.ascontiguousarray(
                joined["last_pneum_day"].to_numpy(), dtype=np.int32
            ),
            "prior_counts": np.ascontiguousarray(
                joined["prior_counts"].to_numpy(), dtype=np.uint32
            ),
            "hawkes_trigger_sum": np.ascontiguousarray(
                joined["hawkes_trigger_sum"].to_numpy(), dtype=np.float64
            ),
        }
        return joined, arrays

    def _call_native_risk(
        self,
        spec_json: str,
        outcome: str,
        horizon_days: float,
        intervention: str,
        arr: dict[str, NDArray[Any]],
        *,
        peer_intervention: str | None = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        return _native_mod().oracle_evaluate_risk(
            spec_json,
            outcome,
            float(horizon_days),
            intervention,
            arr["person_ids"],
            arr["birth_days"],
            arr["index_days"],
            arr["u1"],
            arr["u2"],
            arr["u3"],
            arr["u4"],
            arr["u5"],
            arr["u_unobs"],
            arr["deprivation"],
            arr["care_seeking"],
            arr["adherence_pdc"],
            arr["provider_iv_nsaid"],
            arr["provider_iv_anticoag"],
            arr["state_flags"],
            arr["nsaid_arm"],
            arr["anticoag_arm"],
            arr["last_gi_days"],
            arr["last_ami_days"],
            arr["last_stroke_days"],
            arr["last_sepsis_days"],
            arr["last_covid_days"],
            arr["last_flu_days"],
            arr["last_pneum_days"],
            arr["prior_counts"],
            arr["hawkes_trigger_sum"],
            peer_intervention,
        )

    def predict_risk(
        self,
        cohort: pa.Table | dict[str, Any],
        outcome: int | str,
        *,
        horizon_days: float = 365.0,
        intervention: str = "observed",
    ) -> pa.Table:
        """Compute Rao-Blackwellized forward-conditioned risk and survival for every cohort row.

        Integrates competing-risk hazards with 16-point adaptive Gauss-Legendre quadrature
        conditioned strictly on history ``<= cohort_start_date`` and averaged across 128
        Rao-Blackwellized forward trajectories (with sample Monte Carlo standard error
        reported in ``true_risk_se``). Counterfactual interventions hold other medication
        classes at their natural/baseline process (controlled direct effect).

        Args:
            cohort: Table or dict with ``(person_id | subject_id, cohort_start_date | index_date)``.
            outcome: Target outcome (``"gi_bleed"``, ``"stroke"``, ``"ami"``, ``"death"``,
                ``"negative_control:<idx>"``, or a standard concept ID int/string).
            horizon_days: Prediction horizon in days (default ``365.0``), covering the
                forward window
                ``(cohort_start_date, min(cohort_start_date + horizon_days, cal_end)]``.
            intervention: ``"observed"`` (factual history at index) or a sustained
                counterfactual intervention (``"celecoxib"``, ``"non_selective_nsaid"``,
                ``"no_nsaid"``, ``"doac"``, ``"warfarin"``, ``"no_anticoag"``,
                ``"omeprazole"``, ``"no_ppi"``, ``"none"``).

        Returns:
            PyArrow table with ``person_id``, ``cohort_start_date``, ``true_risk``,
            ``true_risk_se``, ``true_survival``, ``true_competing_death_risk``,
            and ``true_annual_hazard``.
        """
        native_outcome = self._normalize_native_outcome(outcome)
        norm, pids, idx_days = _extract_cohort_arrays(cohort)
        try:
            risk, risk_se, surv, death_risk, rate = _native_mod().oracle_evaluate_from_parquet(
                str(self.path),
                native_outcome,
                float(horizon_days),
                intervention,
                pids,
                idx_days,
                None,
            )
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

        return pa.table(
            {
                "person_id": norm["person_id"],
                "cohort_start_date": norm["cohort_start_date"],
                "true_risk": pa.array(risk, type=pa.float64()),
                "true_risk_se": pa.array(risk_se, type=pa.float64()),
                "true_survival": pa.array(surv, type=pa.float64()),
                "true_competing_death_risk": pa.array(death_risk, type=pa.float64()),
                "true_annual_hazard": pa.array(rate, type=pa.float64()),
            }
        )

    def counterfactuals(
        self,
        cohort: pa.Table | dict[str, Any],
        outcome: int | str,
        treat_1: str,
        treat_0: str,
        *,
        horizon_days: float = 365.0,
    ) -> pa.Table:
        """Evaluate exact per-patient potential outcomes ``do(A=treat_1)`` vs ``do(A=treat_0)``."""
        native_outcome = self._normalize_native_outcome(outcome)
        norm, pids, idx_days = _extract_cohort_arrays(cohort)
        oracle_dir_str = str(self.path)
        is_death = native_outcome.strip().lower() in {"death", "all_cause_death", "mortality"}
        try:
            if is_death:
                # Validate contrast class compatibility (rejects cross-class / observed)
                _native_mod().oracle_structural_hr_from_parquet(
                    oracle_dir_str, "negative_control:0", treat_1, treat_0
                )
                hr = float("nan")
            else:
                try:
                    hr = float(
                        _native_mod().oracle_structural_hr_from_parquet(
                            oracle_dir_str, native_outcome, treat_1, treat_0
                        )
                    )
                except ValueError as exc:
                    msg = str(exc)
                    if (
                        "non-proportional hazards" in msg
                        or "heterogeneous treatment effects" in msg
                    ):
                        hr = float("nan")
                    else:
                        raise
            r1, _, s1, _, _ = _native_mod().oracle_evaluate_from_parquet(
                oracle_dir_str,
                native_outcome,
                float(horizon_days),
                treat_1,
                pids,
                idx_days,
                treat_0,
            )
            r0, _, s0, _, _ = _native_mod().oracle_evaluate_from_parquet(
                oracle_dir_str,
                native_outcome,
                float(horizon_days),
                treat_0,
                pids,
                idx_days,
                treat_1,
            )
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

        cate = r1 - r0
        return pa.table(
            {
                "person_id": norm["person_id"],
                "cohort_start_date": norm["cohort_start_date"],
                "risk_1": pa.array(r1, type=pa.float64()),
                "risk_0": pa.array(r0, type=pa.float64()),
                "cate": pa.array(cate, type=pa.float64()),
                "survival_1": pa.array(s1, type=pa.float64()),
                "survival_0": pa.array(s0, type=pa.float64()),
                "true_hr": pa.array(np.full(len(r1), hr, dtype=np.float64), type=pa.float64()),
            }
        )

    def true_hr(self, outcome: int | str, treat_1: str, treat_0: str) -> float:
        """Return the exact constant structural HR ``HR(treat_1 vs treat_0)`` for ``outcome``.

        Raises :class:`SpecificationError` for all-cause death, invalid/cross-class contrasts,
        and any pathway configured with non-proportional hazards or heterogeneous treatment
        effects (use :meth:`conditional_hr` or :meth:`marginal_effect` instead).
        """
        native_outcome = self._normalize_native_outcome(outcome)
        try:
            return float(
                _native_mod().oracle_structural_hr_from_parquet(
                    str(self.path), native_outcome, treat_1, treat_0
                )
            )
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

    def conditional_hr(
        self,
        cohort: pa.Table | dict[str, Any],
        outcome: int | str,
        treat_1: str,
        treat_0: str,
        *,
        at_days: float = 30.0,
    ) -> pa.Table:
        """Evaluate exact per-patient conditional cause-specific ``HR_i(t_0 + at_days | X_i)``.

        Supports proportional hazards, non-PH piecewise changepoints, HTE modifiers, and
        declarative ``custom_tco:<name>`` pathways.
        """
        native_outcome = self._normalize_native_outcome(outcome)
        norm, pids, idx_days = _extract_cohort_arrays(cohort)
        try:
            hr_arr, log_hr_arr = _native_mod().oracle_conditional_hr_from_parquet(
                str(self.path),
                native_outcome,
                treat_1,
                treat_0,
                float(at_days),
                pids,
                idx_days,
            )
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

        return pa.table(
            {
                "person_id": norm["person_id"],
                "cohort_start_date": norm["cohort_start_date"],
                "at_days": pa.array(np.full(len(hr_arr), float(at_days), dtype=np.float64)),
                "conditional_hr": pa.array(hr_arr, type=pa.float64()),
                "conditional_log_hr": pa.array(log_hr_arr, type=pa.float64()),
            }
        )

    def marginal_effect(
        self,
        cohort: pa.Table | dict[str, Any],
        outcome: int | str,
        treat_1: str,
        treat_0: str,
        *,
        horizon_days: float = 365.0,
    ) -> MarginalEffectReport:
        """Compute cohort-level marginal causal estimands over ``[0, horizon_days]``.

        Returns exact marginal risk difference (RD), risk ratio (RR), restricted mean
        event-free survival time (RMST), and the Struthers-Kalbfleisch / Lin-Wei
        pseudo-true marginal Cox hazard ratio.
        """
        native_outcome = self._normalize_native_outcome(outcome)
        _, pids, idx_days = _extract_cohort_arrays(cohort)
        try:
            res = _native_mod().oracle_marginal_effect_from_parquet(
                str(self.path),
                native_outcome,
                treat_1,
                treat_0,
                float(horizon_days),
                pids,
                idx_days,
            )
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

        return MarginalEffectReport(
            outcome=str(outcome),
            treat_1=treat_1,
            treat_0=treat_0,
            horizon_days=float(res["horizon_days"]),
            n_alive_at_index=round(res["n_alive_at_index"]),
            mean_risk_treated=float(res["mean_risk_treated"]),
            mean_risk_comparator=float(res["mean_risk_comparator"]),
            marginal_rd=float(res["marginal_rd"]),
            marginal_rr=float(res["marginal_rr"]),
            marginal_log_rr=float(res["marginal_log_rr"]),
            rmst_treated=float(res["rmst_treated"]),
            rmst_comparator=float(res["rmst_comparator"]),
            rmst_diff=float(res["rmst_diff"]),
            pseudo_true_marginal_cox_hr=float(res["pseudo_true_marginal_cox_hr"]),
            pseudo_true_marginal_log_hr=float(res["pseudo_true_marginal_log_hr"]),
        )

    def true_incidence(
        self,
        condition: int | str,
        *,
        calendar: tuple[str, str] | None = None,
        by_year: bool = True,
        stratify_by: Sequence[Literal["sex", "age_group"]] = (),
        min_age: int | None = None,
        max_age: int | None = None,
        washout_days: int = 0,
        first_ever: bool = True,
    ) -> pa.Table:
        """Compute exact Layer-1 biological incidence rates and 95% Poisson CIs.

        Evaluates exact true biological incidence strictly from Layer-1
        ``oracle_person.parquet`` and ``oracle_disease_onset.parquet``, independent of
        any Layer-2 site observation lens.

        Args:
            condition: Standard OMOP integer ``condition_concept_id`` or canonical
                string alias (e.g., ``"ami"``, ``"stroke"``, ``"gi_bleed"``,
                ``"t2dm"``, ``"afib"``, ``"htn"``, ``"ckd"``, ``"chf"``, ``"cad"``,
                ``"copd"``, ``"dementia"``, ``"pneumonia"``, ``"sepsis"``, ``"oa"``,
                ``"depression"``, ``"malignancy"``, ``"death"``, or
                ``"negative_control:<0..24>"``).
            calendar: Optional inclusive ``(start_date, end_date)`` ISO-8601 window.
                Defaults to the simulation's ``(calendar_start, calendar_end)``.
            by_year: When ``True`` (default), splits ``calendar`` into annual
                Jan 1 - Dec 31 intervals clipped to ``calendar``; when ``False``,
                evaluates a single interval ``calendar``.
            stratify_by: Optional sequence of stratification dimensions from
                ``{"sex", "age_group"}``.
            min_age: Optional inclusive minimum completed age in years at interval start.
            max_age: Optional inclusive maximum completed age in years at interval start.
            washout_days: Non-negative prior lookback exclusion window in days before
                each interval start when ``first_ever=False``.
            first_ever: When ``True`` (default), excludes persons with any prior true
                onset before interval start (ignored for ``"death"``).

        Returns:
            PyArrow table with columns ``[interval_start, interval_end, *strata,
            persons_at_risk, person_years, events, incidence_rate_per_1000_py,
            ci_lower_per_1000_py, ci_upper_per_1000_py]``.
        """
        return compute_true_incidence(
            self.path,
            self.spec_json(),
            condition,
            calendar=calendar,
            by_year=by_year,
            stratify_by=stratify_by,
            min_age=min_age,
            max_age=max_age,
            washout_days=washout_days,
            first_ever=first_ever,
            nc_concepts=self.negative_control_concepts(),
        )

    def true_prevalence(
        self,
        condition: int | str,
        *,
        dates: Sequence[str] | None = None,
        stratify_by: Sequence[Literal["sex", "age_group"]] = (),
        min_age: int | None = None,
        max_age: int | None = None,
    ) -> pa.Table:
        """Compute exact Layer-1 biological point prevalence and 95% Wilson CIs.

        Evaluates exact true point prevalence strictly from Layer-1
        ``oracle_person.parquet`` and ``oracle_disease_onset.parquet`` on each
        index date, independent of any Layer-2 site observation lens.

        Args:
            condition: Standard OMOP integer ``condition_concept_id`` or canonical
                string alias (``"death"`` is rejected as point prevalence is
                undefined for death).
            dates: Optional sequence of ISO-8601 ``YYYY-MM-DD`` dates. Defaults to
                Jan 1 of each full calendar year in the study window.
            stratify_by: Optional sequence of stratification dimensions from
                ``{"sex", "age_group"}``.
            min_age: Optional inclusive minimum completed age in years at each index date.
            max_age: Optional inclusive maximum completed age in years at each index date.

        Returns:
            PyArrow table with columns ``[index_date, *strata, denominator, cases,
            prevalence, ci_lower, ci_upper]``.
        """
        return compute_true_prevalence(
            self.path,
            self.spec_json(),
            condition,
            dates=dates,
            stratify_by=stratify_by,
            min_age=min_age,
            max_age=max_age,
            nc_concepts=self.negative_control_concepts(),
        )

    def evaluate_phenotype(
        self,
        cohort: pa.Table | dict[str, Any],
        true_condition: int | str,
        *,
        mode: Literal["person_prevalent", "person_incident", "episode"] = "person_prevalent",
        population: pa.Table | Sequence[int] | None = None,
        calendar: tuple[str, str] | None = None,
        index_window_days: tuple[int, int] = (-30, 90),
        stratify_by: Sequence[Literal["sex", "age_group"]] = (),
        bootstrap_samples: int = 200,
        seed: int = 42,
    ) -> PhenotypeEvaluationReport:
        """Evaluate a phenotype cohort against Layer-1 biological oracle truth.

        Supports three complementary evaluation modes:

        - ``"person_prevalent"``: Person-level classification across ``population``
          (or all simulated persons) with exact Wilson 95% CIs for sensitivity,
          specificity, PPV, and NPV and bootstrap 95% CI for F1.
        - ``"person_incident"``: Person-level incident classification among persons
          alive and disease-free at ``calendar`` start with ``index_window_days``
          matching (out-of-window entries count as both FP and FN).
        - ``"episode"``: Deterministic greedy 1-to-1 per-person episode matching with
          person-clustered bootstrap 95% CIs for sensitivity, PPV, and F1.

        Args:
            cohort: Table or dict with ``(person_id | subject_id,
                cohort_start_date | index_date)``.
            true_condition: Standard OMOP integer ``condition_concept_id`` or
                canonical string alias (e.g., ``"ami"``, ``"stroke"``, ``"gi_bleed"``,
                ``"t2dm"``, ``"afib"``, ``"pneumonia"``, ``"death"``, or
                ``"negative_control:<0..24>"``).
            mode: Evaluation mode (``"person_prevalent"``, ``"person_incident"``, or
                ``"episode"``).
            population: Optional evaluation denominator as a PyArrow table
                (``person_id`` or ``subject_id`` column) or sequence of integer
                ``person_id``s. Defaults to all persons in ``oracle_person.parquet``.
            calendar: Optional inclusive ``(start_date, end_date)`` ISO-8601 window.
                Defaults to the simulation's ``(calendar_start, calendar_end)``.
            index_window_days: Inclusive ``(lo, hi)`` signed day tolerance
                ``lo <= (cohort_start_date - true_onset_date).days <= hi`` for
                ``"person_incident"`` and ``"episode"`` modes.
            stratify_by: Optional sequence of stratification dimensions from
                ``{"sex", "age_group"}`` evaluated at ``calendar`` start date.
            bootstrap_samples: Number of bootstrap resamples for F1 CI (person modes)
                and person-clustered sensitivity/PPV/F1 CIs (episode mode).
            seed: Non-negative integer seed for ``numpy.random.default_rng``.

        Returns:
            A :class:`PhenotypeEvaluationReport` containing overall and per-stratum
            metrics, lag distributions, and unobserved true case counts.
        """
        nc_pool = self.negative_control_concepts()
        resolved = resolve_condition(true_condition, nc_concepts=nc_pool)
        eval_condition: int | str = (
            resolved.concept_id
            if (
                not resolved.is_death
                and resolved.concept_id is not None
                and isinstance(true_condition, str)
                and true_condition.strip().lower().startswith("negative_control:")
            )
            else true_condition
        )
        report = evaluate_phenotype(
            self.path,
            self.spec_json(),
            cohort,
            eval_condition,
            mode=mode,
            population=population,
            calendar=calendar,
            index_window_days=index_window_days,
            stratify_by=stratify_by,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        if not resolved.is_death and resolved.concept_id is not None:
            if resolved.label.startswith("negative_control:"):
                if report.condition_name != resolved.label:
                    report = replace(report, condition_name=resolved.label)
            elif resolved.concept_id in nc_pool and report.condition_name == str(
                resolved.concept_id
            ):
                nc_idx = nc_pool.index(resolved.concept_id)
                report = replace(report, condition_name=f"negative_control:{nc_idx}")
        return report

    def true_drug_utilization(
        self,
        *,
        ingredient_concept_ids: Sequence[int] | None = None,
    ) -> DrugUtilizationTruthReport:
        """Compute exact Layer-1 drug persistence, switching, and titration ground truth.

        Args:
            ingredient_concept_ids: Optional sequence of standard RxNorm ingredient
                ``concept_id``s to include in ``by_ingredient``. Defaults to all
                ingredients observed in ``oracle_treatment.parquet``.

        Returns:
            A :class:`DrugUtilizationTruthReport` derived strictly from Layer-1 oracle
            Parquet tables.
        """
        return compute_true_drug_utilization(
            self.path,
            ingredient_concept_ids=ingredient_concept_ids,
        )

    def true_irr(
        self,
        *,
        risk_window_days: tuple[int, int] | None = None,
    ) -> SccsTruthReport:
        """Compute exact Layer-1 forward-causal SCCS ground-truth IRR and diagnostics.

        Args:
            risk_window_days: Optional inclusive ``(start_day, end_day)`` relative to
                each exposure start date. Defaults to the configured SCCS risk window.

        Returns:
            An :class:`SccsTruthReport` containing exact structural ``true_irr``,
            active assumption violations, and Layer-1 biological case/exposure counts.
        """
        return compute_true_irr(
            self.path,
            risk_window_days=risk_window_days,
        )
