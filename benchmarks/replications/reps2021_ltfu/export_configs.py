"""Export canonical Tier-1 Athena ``dgp_version=2`` configs for the Reps et al. (2021) LTFU study.

Generates three paired Layer-2 censoring regimes over the EXACT same Layer-1 biological
population (identical ``bio_spec_sha256``):

1. ``low_ltfu_mcar``: Long enrollment (``median_obs_years=6.0``), non-informative LTFU
   (``ltfu_frailty_slope=0.0``).
2. ``high_ltfu_mcar``: Short claims-like enrollment (``median_obs_years=1.8``), heavy
   completely-at-random LTFU (``ltfu_frailty_slope=0.0``).
3. ``high_ltfu_informative``: Short enrollment (``median_obs_years=1.8``), strong
   frailty/comorbidity-driven informative LTFU (``ltfu_frailty_slope=1.0``).

All three configs use a real compiled Tier-1 Athena vocabulary bundle for granular
SNOMED condition leaf scattering, RxNorm clinical drug leaf scattering, and real Athena
background concepts.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from benchmarks._common import PINNED_DGP_VERSION

import omopsim as osim


def export_reps2021_configs(
    out_dir: Path,
    *,
    athena_dir: Path,
    n: int = 50_000,
    seed: int = 1,
    background_cloud_size: int = 1_500,
) -> dict[str, Path]:
    """Write the three paired Tier-1 Athena ``SimulationSpec`` JSON files into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = osim.Vocab.athena(athena_dir)
    population = osim.Population(n=n, calendar=("2016-01-01", "2024-12-31"))
    clinical = osim.ClinicalModel.general_population(
        baseline_hazard_multiplier=1.5,
        background_cloud_size=background_cloud_size,
        negative_control_count=0,
        nonlinear_hazards=osim.NonlinearHazardConfig.default_coupled(),
    )

    # Use enrollment mode across all three regimes so only LTFU rate & informativity vary
    base_site = replace(
        osim.SiteProfile.preset("claims"),
        lab_value_completeness=0.80,
        inpatient_death_capture=0.90,
        outpatient_death_capture=0.80,
    )

    regimes: dict[str, osim.SiteProfile] = {
        "low_ltfu_mcar": replace(
            base_site,
            name="low_ltfu_mcar",
            cdm_source_name="omopsim_reps2021_low_ltfu_mcar",
            median_obs_years=6.0,
            ltfu_frailty_slope=0.0,
        ),
        "high_ltfu_mcar": replace(
            base_site,
            name="high_ltfu_mcar",
            cdm_source_name="omopsim_reps2021_high_ltfu_mcar",
            median_obs_years=1.8,
            ltfu_frailty_slope=0.0,
        ),
        "high_ltfu_informative": replace(
            base_site,
            name="high_ltfu_informative",
            cdm_source_name="omopsim_reps2021_high_ltfu_informative",
            median_obs_years=1.8,
            ltfu_frailty_slope=1.0,
        ),
    }

    written: dict[str, Path] = {}
    bio_hashes: set[str] = set()
    for name, site in regimes.items():
        sim = osim.Simulation(
            population=population,
            clinical=clinical,
            site=site,
            vocab=vocab,
            dgp_version=PINNED_DGP_VERSION,
            seed=seed,
        )
        bio_hashes.add(sim.bio_spec_sha256())
        path = out_dir / f"{name}.json"
        path.write_text(sim.to_spec_json() + "\n", encoding="utf-8")
        written[name] = path

    if len(bio_hashes) != 1:
        raise RuntimeError(f"Expected identical bio_spec_sha256 across regimes, got {bio_hashes}")
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to export Tier-1 Athena configs for Reps et al. (2021)."""
    parser = argparse.ArgumentParser(
        description="Export paired Tier-1 Athena dgp_version=2 configs for Reps et al. (2021) LTFU."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONs.")
    parser.add_argument(
        "--athena-dir",
        type=Path,
        required=True,
        help="Path to compiled Tier-1 Athena Parquet directory.",
    )
    parser.add_argument(
        "--n", type=int, default=50_000, help="Population size per regime (default 50000)."
    )
    parser.add_argument("--seed", type=int, default=1, help="Master seed (default 1).")
    parser.add_argument(
        "--background-cloud",
        type=int,
        default=1_500,
        help="Athena SNOMED background concept cloud size (default 1500).",
    )
    args = parser.parse_args(argv)
    written = export_reps2021_configs(
        args.out_dir,
        athena_dir=args.athena_dir,
        n=args.n,
        seed=args.seed,
        background_cloud_size=args.background_cloud,
    )
    for name, path in written.items():
        print(f"Wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
