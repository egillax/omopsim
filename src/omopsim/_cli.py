"""Command-line interface for ``omopsim``."""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
from collections.abc import Sequence
from pathlib import Path

from omopsim import _native
from omopsim._errors import OmopsimError
from omopsim._spec import DEFAULT_DGP_VERSION, DgpVersion
from omopsim.clinical import ClinicalModel
from omopsim.io import CdmVersion
from omopsim.population import Population
from omopsim.simulation import Simulation
from omopsim.site import SitePresetName, SiteProfile
from omopsim.validate import validate_parquet
from omopsim.vocab import Vocab, compile_athena


def _python_version() -> str:
    try:
        return importlib.metadata.version("omopsim")
    except importlib.metadata.PackageNotFoundError:
        return _native.native_version()


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``omopsim`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="omopsim",
        description="Fast, deterministic synthetic OMOP CDM v5.4 / v5.5 generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print omopsim Python and Rust engine versions.")

    spec_cmd = sub.add_parser(
        "inspect-spec",
        help="Print the canonical JSON specification for a preset.",
    )
    spec_cmd.add_argument(
        "--profile",
        choices=("gp", "claims", "ehr", "linked"),
        default="gp",
        help="SiteProfile preset name.",
    )
    spec_cmd.add_argument("--n", type=int, default=10_000, help="Number of patients.")
    spec_cmd.add_argument(
        "--cdm-version",
        choices=("5.4", "5.5"),
        default="5.4",
        help="Target OMOP CDM schema version.",
    )
    spec_cmd.add_argument(
        "--dgp-version",
        type=int,
        choices=(1, 2),
        default=DEFAULT_DGP_VERSION,
        help="DGP reproducibility version (1=frozen v0.1, 2=substream RNG).",
    )
    spec_cmd.add_argument("--seed", type=int, default=42, help="Master deterministic seed.")

    gen_cmd = sub.add_parser(
        "generate",
        help="Generate a synthetic OMOP CDM v5.4/v5.5 Parquet directory (and optional DuckDB).",
    )
    gen_cmd.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional shareable .json or .toml study config file (overrides preset flags).",
    )
    gen_cmd.add_argument(
        "--profile",
        choices=("gp", "claims", "ehr", "linked"),
        default="gp",
        help="SiteProfile preset name.",
    )
    gen_cmd.add_argument("--n", type=int, default=10_000, help="Number of patients.")
    gen_cmd.add_argument(
        "--cdm-version",
        choices=("5.4", "5.5"),
        default="5.4",
        help="Target OMOP CDM schema version.",
    )
    gen_cmd.add_argument(
        "--dgp-version",
        type=int,
        choices=(1, 2),
        default=DEFAULT_DGP_VERSION,
        help="DGP reproducibility version (1=frozen v0.1, 2=substream RNG).",
    )
    gen_cmd.add_argument("--seed", type=int, default=42, help="Master deterministic seed.")
    gen_cmd.add_argument(
        "--person-id-offset",
        type=int,
        default=0,
        help="Optional writer-only additive offset on emitted person_id values.",
    )
    gen_cmd.add_argument(
        "--background-cloud",
        type=int,
        default=1_500,
        help="Target Zipf background concept cloud size.",
    )
    gen_cmd.add_argument("--out", type=Path, required=True, help="Output Parquet directory.")
    gen_cmd.add_argument(
        "--duckdb",
        type=Path,
        default=None,
        help="Optional DuckDB file path to materialize after generation.",
    )
    gen_cmd.add_argument(
        "--vocab-athena",
        type=Path,
        default=None,
        help="Optional compiled Tier-1 Athena Parquet vocabulary directory.",
    )
    gen_cmd.add_argument(
        "--no-oracle", action="store_true", help="Disable oracle.* sidecar output."
    )
    gen_cmd.add_argument("--threads", type=int, default=None, help="Optional Rayon thread count.")

    val_cmd = sub.add_parser(
        "validate",
        help="Validate an omopsim Parquet directory against OMOP CDM v5.4/v5.5 contracts.",
    )
    val_cmd.add_argument("path", type=Path, help="Path to generated Parquet output directory.")

    vocab_cmd = sub.add_parser("vocab", help="Manage and compile OMOP vocabulary caches.")
    vocab_sub = vocab_cmd.add_subparsers(dest="vocab_command", required=True)
    comp_cmd = vocab_sub.add_parser(
        "compile",
        help="Compile a downloaded Athena .zip archive or CSV directory into Parquet.",
    )
    comp_cmd.add_argument("source", type=Path, help="Path to Athena .zip file or CSV directory.")
    comp_cmd.add_argument(
        "-o",
        "--out",
        type=Path,
        required=True,
        help="Output directory for compiled Athena Parquet cache.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``omopsim`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "version":
            print(f"omopsim {_python_version()} (native={_native.native_version()})")
            return 0
        if args.command == "inspect-spec":
            profile: SitePresetName = args.profile
            spec_ver: CdmVersion = args.cdm_version
            dgp_ver: DgpVersion = args.dgp_version
            sim = Simulation(
                population=Population(n=args.n),
                site=SiteProfile.preset(profile),
                cdm_version=spec_ver,
                dgp_version=dgp_ver,
                seed=args.seed,
            )
            print(sim.to_spec_json())
            return 0
        if args.command == "generate":
            if args.config is not None:
                sim = Simulation.from_config(args.config)
            else:
                gen_profile: SitePresetName = args.profile
                gen_ver: CdmVersion = args.cdm_version
                gen_dgp: DgpVersion = args.dgp_version
                vocab = (
                    Vocab.core() if args.vocab_athena is None else Vocab.athena(args.vocab_athena)
                )
                sim = Simulation(
                    population=Population(n=args.n, person_id_offset=args.person_id_offset),
                    clinical=ClinicalModel.general_population(
                        background_cloud_size=args.background_cloud
                    ),
                    site=SiteProfile.preset(gen_profile),
                    vocab=vocab,
                    cdm_version=gen_ver,
                    dgp_version=gen_dgp,
                    seed=args.seed,
                )
            with sim.generate(
                args.out,
                oracle=not args.no_oracle,
                num_threads=args.threads,
            ) as run:
                if args.duckdb is not None:
                    con = run.to_duckdb(args.duckdb, materialize=True)
                    con.close()
                total_rows = sum(run.row_counts.values())
                print(
                    f"Generated {run.row_counts['person']} persons "
                    f"({total_rows:,} clinical rows) to {run.parquet_dir}"
                )
            return 0
        if args.command == "validate":
            report = validate_parquet(args.path)
            for chk in report.checks:
                status = "PASS" if chk.passed else "FAIL"
                print(f"[{status}] {chk.name} (violations={chk.violations}) {chk.detail}".rstrip())
            return 0 if report.passed else 1
        if args.command == "vocab" and args.vocab_command == "compile":
            summary = compile_athena(args.source, args.out)
            print(
                f"Compiled Athena vocabulary to {summary.out_dir}: "
                f"{summary.concept_count:,} concepts, {summary.ancestor_count:,} ancestors, "
                f"{summary.leaf_mappings_count:,} pathway leaves, "
                f"{summary.background_concepts_count:,} background concepts"
            )
            return 0
    except (OmopsimError, FileNotFoundError, FileExistsError) as exc:
        print(f"omopsim error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unknown command: {args.command}")
    return 2
