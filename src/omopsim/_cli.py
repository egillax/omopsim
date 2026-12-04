"""Command-line interface for ``omopsim``."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from omopsim._errors import OmopsimError, SpecificationError
from omopsim._spec import native as _native
from omopsim.clinical import ClinicalModel
from omopsim.io import CdmVersion
from omopsim.network import (
    SITE_ARCHETYPES,
    NetworkSimulation,
    PopulationMode,
    SiteArchetypeName,
)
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
    spec_cmd.add_argument("--seed", type=int, default=42, help="Master deterministic seed.")

    gen_cmd = sub.add_parser(
        "generate",
        help="Generate a synthetic OMOP CDM v5.4/v5.5 Parquet directory (and optional DuckDB).",
    )
    gen_cmd.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional shareable .json or .toml study config file "
            "(cannot be combined with spec-override flags)."
        ),
    )
    gen_cmd.add_argument(
        "--profile",
        choices=("gp", "claims", "ehr", "linked"),
        default=None,
        help="SiteProfile preset name (default: gp).",
    )
    gen_cmd.add_argument("--n", type=int, default=None, help="Number of patients (default: 10000).")
    gen_cmd.add_argument(
        "--cdm-version",
        choices=("5.4", "5.5"),
        default=None,
        help="Target OMOP CDM schema version (default: 5.4).",
    )
    gen_cmd.add_argument(
        "--seed", type=int, default=None, help="Master deterministic seed (default: 42)."
    )
    gen_cmd.add_argument(
        "--person-id-offset",
        type=int,
        default=None,
        help="Optional writer-only additive offset on emitted person_id values (default: 0).",
    )
    gen_cmd.add_argument(
        "--background-cloud",
        type=int,
        default=None,
        help="Target Zipf background concept cloud size (default: 1500).",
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
    gen_cmd.add_argument(
        "--allow-int64-keys",
        action="store_true",
        help="Opt into 64-bit primary keys and person_id > 2^31-1.",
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

    net_cmd = sub.add_parser(
        "network",
        help="Generate and manage multi-site federated OMOP CDM networks.",
    )
    net_sub = net_cmd.add_subparsers(dest="network_command", required=True)
    net_gen = net_sub.add_parser(
        "generate",
        help=(
            "Generate a multi-site federated OMOP CDM network "
            "(Parquet, optional DuckDB, and network_manifest.json)."
        ),
    )
    net_gen.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output root directory for the multi-site network.",
    )
    net_gen.add_argument(
        "--n-per-site",
        type=int,
        default=None,
        help="Number of patients per site (default: 5000).",
    )
    net_gen.add_argument(
        "--mode",
        choices=("independent", "coupled"),
        default=None,
        help="Network population mode ('independent' or 'coupled'; default: independent).",
    )
    net_gen.add_argument(
        "--sites",
        type=str,
        default=None,
        help="Comma-separated list of site archetypes (default: all 5).",
    )
    net_gen.add_argument(
        "--calendar-start",
        type=str,
        default=None,
        help="Inclusive study calendar start date YYYY-MM-DD (default: 2016-01-01).",
    )
    net_gen.add_argument(
        "--calendar-end",
        type=str,
        default=None,
        help="Inclusive study calendar end date YYYY-MM-DD (default: 2024-12-31).",
    )
    net_gen.add_argument(
        "--cdm-version",
        choices=("5.4", "5.5"),
        default=None,
        help="Target OMOP CDM schema version (default: 5.4).",
    )
    net_gen.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Master deterministic network seed (default: 42).",
    )
    net_gen.add_argument(
        "--misclassification",
        action="store_true",
        help="Enable site-calibrated phenotype misclassification profiles.",
    )
    net_gen.add_argument(
        "--duckdb",
        action="store_true",
        help="Materialize a DuckDB file inside each site directory.",
    )
    net_gen.add_argument(
        "--achilles",
        action="store_true",
        help="Initialize empty Achilles 1.7.2 tables in materialized DuckDB databases.",
    )
    net_gen.add_argument(
        "--no-oracle",
        action="store_true",
        help="Disable oracle.* sidecar output.",
    )
    net_gen.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional .json or .toml network config file "
            "(cannot be combined with spec-override flags)."
        ),
    )
    net_gen.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional Rayon thread count.",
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
            sim = Simulation(
                population=Population(n=args.n),
                site=SiteProfile.preset(profile),
                cdm_version=spec_ver,
                seed=args.seed,
            )
            print(sim.to_spec_json())
            return 0
        if args.command == "generate":
            if args.config is not None:
                conflicts = [
                    flag
                    for flag, val in (
                        ("--profile", args.profile),
                        ("--n", args.n),
                        ("--cdm-version", args.cdm_version),
                        ("--seed", args.seed),
                        ("--person-id-offset", args.person_id_offset),
                        ("--background-cloud", args.background_cloud),
                        ("--vocab-athena", args.vocab_athena),
                    )
                    if val is not None
                ]
                if args.allow_int64_keys:
                    conflicts.append("--allow-int64-keys")
                if conflicts:
                    raise SpecificationError(
                        "Cannot combine --config with spec-override flag(s): "
                        + ", ".join(conflicts)
                    )
                sim = Simulation.from_config(args.config)
            else:
                gen_profile: SitePresetName = args.profile if args.profile is not None else "gp"
                gen_ver: CdmVersion = args.cdm_version if args.cdm_version is not None else "5.4"
                gen_n: int = args.n if args.n is not None else 10_000
                gen_seed: int = args.seed if args.seed is not None else 42
                gen_offset: int = args.person_id_offset if args.person_id_offset is not None else 0
                gen_cloud: int = (
                    args.background_cloud if args.background_cloud is not None else 1_500
                )
                vocab = (
                    Vocab.core() if args.vocab_athena is None else Vocab.athena(args.vocab_athena)
                )
                sim = Simulation(
                    population=Population(n=gen_n, person_id_offset=gen_offset),
                    clinical=ClinicalModel.general_population(background_cloud_size=gen_cloud),
                    site=SiteProfile.preset(gen_profile),
                    vocab=vocab,
                    cdm_version=gen_ver,
                    seed=gen_seed,
                    allow_int64_keys=args.allow_int64_keys,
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
        if args.command == "network" and args.network_command == "generate":
            if args.config is not None:
                net_conflicts = [
                    flag
                    for flag, val in (
                        ("--n-per-site", args.n_per_site),
                        ("--mode", args.mode),
                        ("--sites", args.sites),
                        ("--calendar-start", args.calendar_start),
                        ("--calendar-end", args.calendar_end),
                        ("--cdm-version", args.cdm_version),
                        ("--seed", args.seed),
                    )
                    if val is not None
                ]
                if args.misclassification:
                    net_conflicts.append("--misclassification")
                if net_conflicts:
                    raise SpecificationError(
                        "Cannot combine --config with spec-override flag(s): "
                        + ", ".join(net_conflicts)
                    )
                net = NetworkSimulation.from_config(args.config)
            else:
                sites_arg = args.sites if args.sites is not None else ",".join(SITE_ARCHETYPES)
                raw_sites = [tok.strip() for tok in sites_arg.split(",") if tok.strip()]
                if not raw_sites:
                    raise SpecificationError("--sites must contain at least one site archetype")
                invalid_sites = [s for s in raw_sites if s not in SITE_ARCHETYPES]
                if invalid_sites:
                    raise SpecificationError(
                        f"Unknown site archetype(s): {', '.join(invalid_sites)}; "
                        f"expected subset of {', '.join(SITE_ARCHETYPES)}"
                    )
                net_mode: PopulationMode = args.mode if args.mode is not None else "independent"
                net_ver: CdmVersion = args.cdm_version if args.cdm_version is not None else "5.4"
                net_n_per_site: int = args.n_per_site if args.n_per_site is not None else 5_000
                net_cal_start: str = (
                    args.calendar_start if args.calendar_start is not None else "2016-01-01"
                )
                net_cal_end: str = (
                    args.calendar_end if args.calendar_end is not None else "2024-12-31"
                )
                net_seed: int = args.seed if args.seed is not None else 42
                archetypes = [cast(SiteArchetypeName, s) for s in raw_sites]
                net = NetworkSimulation.default_network(
                    n_per_site=net_n_per_site,
                    population_mode=net_mode,
                    archetypes=archetypes,
                    calendar=(net_cal_start, net_cal_end),
                    misclassification=args.misclassification,
                    cdm_version=net_ver,
                    seed=net_seed,
                )
            with net.generate(
                args.out,
                oracle=not args.no_oracle,
                duckdb=args.duckdb,
                init_achilles_tables=args.achilles,
                overwrite=True,
                num_threads=args.threads,
            ) as nrun:
                summary = {
                    "root_dir": str(nrun.root_dir.resolve()),
                    "manifest_path": str(nrun.manifest_path.resolve()),
                    "population_mode": nrun.manifest["population_mode"],
                    "cdm_version": nrun.manifest["cdm_version"],
                    "dgp_version": nrun.manifest["dgp_version"],
                    "seed": nrun.manifest["seed"],
                    "sites": {
                        sid: {
                            "n_persons": nrun.runs[sid].row_counts["person"],
                            "total_rows": sum(nrun.runs[sid].row_counts.values()),
                            "person_id_offset": nrun.manifest["sites"][sid]["person_id_offset"],
                            "spec_sha256": nrun.runs[sid].fingerprint,
                            "parquet_dir": str(nrun.runs[sid].parquet_dir.resolve()),
                            "duckdb_path": (
                                str(nrun.duckdb_paths[sid].resolve())
                                if sid in nrun.duckdb_paths
                                else None
                            ),
                        }
                        for sid in nrun.site_ids
                    },
                }
                print(json.dumps(summary, indent=2))
            return 0
    except (OmopsimError, FileNotFoundError, FileExistsError) as exc:
        print(f"omopsim error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unknown command: {args.command}")
    return 2
