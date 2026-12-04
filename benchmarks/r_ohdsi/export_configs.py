"""Export canonical ``dgp_version=3`` SimulationSpec JSON configs for R OHDSI/DARWIN EU runs.

The exported JSON files match the Python benchmark suites (``causal``, ``plp``, ``sccs``,
``dus``) and are consumed directly by ``omopsimR::omopsimGenerate(configPath = ...)`` with
zero Python runtime dependency during R execution.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from benchmarks._common import PINNED_DGP_VERSION
from benchmarks.suites.causal import (
    _PC_COMPARATOR_DRUG,
    _PC_COMPARATOR_ING,
    _PC_NAME,
    _PC_OUTCOME_CID,
    _PC_TARGET_DRUG,
    _PC_TARGET_ING,
    _PC_TRUE_HR,
)

import omopsim as osim


def export_ohdsi_configs(out_dir: Path, *, n: int = 25_000, seed: int = 1) -> dict[str, Path]:
    """Write the 5 canonical ``SimulationSpec`` JSON configs into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    pc_tco = osim.CustomTcoPathway.positive_control(
        _PC_NAME,
        true_hr=_PC_TRUE_HR,
        target_drug_concept_id=_PC_TARGET_DRUG,
        target_ingredient_concept_id=_PC_TARGET_ING,
        comparator_drug_concept_id=_PC_COMPARATOR_DRUG,
        comparator_ingredient_concept_id=_PC_COMPARATOR_ING,
        outcome_concept_id=_PC_OUTCOME_CID,
    )

    clean_sccs = osim.SccsScenarioConfig.clean(
        true_irr=2.5,
        exposure_annual_rate=0.60,
        baseline_outcome_annual_rate=0.015,
        risk_window_days=(1, 28),
    )
    defer_sccs = clean_sccs.with_event_deferral(days=14, rr=0.10)

    specs: dict[str, osim.Simulation] = {
        "causal_gp": osim.Simulation(
            population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
            clinical=(
                osim.ClinicalModel.general_population(
                    unmeasured_confounding=0.0,
                    baseline_hazard_multiplier=2.5,
                    negative_control_count=15,
                    negative_control_rate_scale=6.0,
                    custom_tcos=(pc_tco,),
                ).with_override("oa_nsaid_gibleed", prevalence_multiplier=3.0)
            ),
            site=osim.SiteProfile.preset("gp"),
            dgp_version=PINNED_DGP_VERSION,
            seed=seed,
        ),
        "plp_ehr": osim.Simulation(
            population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
            clinical=osim.ClinicalModel.general_population(
                nonlinear_hazards=osim.NonlinearHazardConfig.default_coupled(),
            ),
            site=osim.SiteProfile.preset("ehr"),
            dgp_version=PINNED_DGP_VERSION,
            seed=seed,
        ),
        "sccs_clean": osim.Simulation(
            population=osim.Population(n=n, calendar=("2018-01-01", "2023-12-31")),
            clinical=osim.ClinicalModel.general_population(sccs=clean_sccs),
            site=osim.SiteProfile.preset("linked"),
            dgp_version=PINNED_DGP_VERSION,
            seed=seed,
        ),
        "sccs_deferral": osim.Simulation(
            population=osim.Population(n=n, calendar=("2018-01-01", "2023-12-31")),
            clinical=osim.ClinicalModel.general_population(sccs=defer_sccs),
            site=osim.SiteProfile.preset("linked"),
            dgp_version=PINNED_DGP_VERSION,
            seed=seed,
        ),
        "dus_claims": osim.Simulation(
            population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
            clinical=osim.ClinicalModel.general_population(
                drug_utilization=osim.DrugUtilizationConfig.realistic(),
            ),
            site=osim.SiteProfile.preset("claims"),
            dgp_version=PINNED_DGP_VERSION,
            seed=seed,
        ),
    }

    written: dict[str, Path] = {}
    for name, sim in specs.items():
        path = out_dir / f"{name}.json"
        path.write_text(sim.to_spec_json() + "\n", encoding="utf-8")
        written[name] = path
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to export canonical SimulationSpec JSON files."""
    parser = argparse.ArgumentParser(
        description="Export canonical dgp_version=3 SimulationSpec JSON configs for R OHDSI runs."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONs.")
    parser.add_argument(
        "--n", type=int, default=25_000, help="Patients per scenario (default 25000)."
    )
    parser.add_argument("--seed", type=int, default=1, help="Master seed (default 1).")
    args = parser.parse_args(argv)
    written = export_ohdsi_configs(args.out_dir, n=args.n, seed=args.seed)
    for name, path in written.items():
        print(f"Wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
