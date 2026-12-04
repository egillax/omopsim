"""Command-line interface for ``omopsim``."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from omopsim import _rust
from omopsim._errors import OmopsimError, SpecificationError
from omopsim._spec import DEFAULT_DGP_VERSION, DgpVersion
from omopsim.clinical import ClinicalModel
from omopsim.cohorts import cohort_manifest, cohorts_dir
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

_FIXTURE_PRESETS: dict[str, tuple[SitePresetName, int]] = {
    "gp-10k": ("gp", 10_000),
    "gp-50k": ("gp", 50_000),
    "claims-10k": ("claims", 10_000),
    "claims-50k": ("claims", 50_000),
    "ehr-10k": ("ehr", 10_000),
    "ehr-50k": ("ehr", 50_000),
    "linked-10k": ("linked", 10_000),
    "linked-50k": ("linked", 50_000),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _build_fixture(
    *,
    preset: str,
    fmt: str,
    out_dir: Path,
    cdm_version: CdmVersion,
    dgp_version: DgpVersion,
    seed: int,
    n_override: int | None,
    vocab_athena: Path | None,
    include_oracle: bool,
    threads: int | None,
) -> dict[str, Any]:
    site_name, default_n = _FIXTURE_PRESETS[preset]
    n_persons = default_n if n_override is None else n_override
    vocab = Vocab.core() if vocab_athena is None else Vocab.athena(vocab_athena)
    sim = Simulation(
        population=Population(n=n_persons),
        clinical=ClinicalModel.general_population(),
        site=SiteProfile.preset(site_name),
        vocab=vocab,
        cdm_version=cdm_version,
        dgp_version=dgp_version,
        seed=seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    emitted_paths: list[Path] = []
    formats_built: list[str] = []

    with sim.generate(
        out_dir,
        oracle=include_oracle,
        overwrite=True,
        num_threads=threads,
    ) as run:
        for pq_file in sorted((out_dir / "cdm").glob("*.parquet")):
            emitted_paths.append(pq_file)
        if include_oracle and (out_dir / "oracle").is_dir():
            for pq_file in sorted((out_dir / "oracle").glob("*.parquet")):
                emitted_paths.append(pq_file)

        if fmt in ("duckdb", "both"):
            duckdb_path = out_dir / f"{preset}.duckdb"
            con_ddb = run.to_duckdb(
                duckdb_path,
                materialize=True,
                init_achilles_tables=True,
                overwrite=True,
            )
            con_ddb.close()
            emitted_paths.append(duckdb_path)
            formats_built.append("duckdb")

        if fmt in ("sqlite", "both"):
            sqlite_path = out_dir / f"{preset}.sqlite"
            oracle_sqlite_path = out_dir / f"{preset}_oracle.sqlite" if include_oracle else None
            con_sq = run.to_sqlite(
                sqlite_path,
                oracle_path=oracle_sqlite_path,
                init_achilles_tables=True,
                overwrite=True,
            )
            con_sq.close()
            emitted_paths.append(sqlite_path)
            if oracle_sqlite_path is not None:
                emitted_paths.append(oracle_sqlite_path)
            formats_built.append("sqlite")

        study_cfg = sim.to_config(out_dir / "study.json")
        emitted_paths.append(study_cfg)

        cohorts_out = out_dir / "cohorts"
        cohorts_out.mkdir(parents=True, exist_ok=True)
        src_cohorts = cohorts_dir()
        cohort_names: list[str] = []
        for meta in cohort_manifest():
            dst_json = cohorts_out / meta.filename
            shutil.copy2(src_cohorts / meta.filename, dst_json)
            emitted_paths.append(dst_json)
            cohort_names.append(meta.name)

        artifacts: list[dict[str, Any]] = []
        for art in sorted(emitted_paths, key=lambda p: p.relative_to(out_dir).as_posix()):
            artifacts.append(
                {
                    "path": art.relative_to(out_dir).as_posix(),
                    "size_bytes": art.stat().st_size,
                    "sha256": _sha256_file(art),
                }
            )

        manifest: dict[str, Any] = {
            "manifest_version": 1,
            "preset": preset,
            "site": site_name,
            "n_persons": n_persons,
            "cdm_version": cdm_version,
            "dgp_version": dgp_version,
            "seed": seed,
            "omopsim_version": _python_version(),
            "spec_sha256": run.fingerprint,
            "bio_spec_sha256": sim.bio_spec_sha256(),
            "formats": formats_built,
            "oracle_included": include_oracle,
            "achilles_tables_initialized": True,
            "cohorts": cohort_names,
            "row_counts": dict(sorted(run.row_counts.items())),
            "artifacts": artifacts,
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return manifest


def _python_version() -> str:
    try:
        return importlib.metadata.version("omopsim")
    except importlib.metadata.PackageNotFoundError:
        return _rust.native_version()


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
        choices=(1, 2, 3),
        default=DEFAULT_DGP_VERSION,
        help="DGP reproducibility version (1=frozen v0.1, 2=substream RNG, 3=default).",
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
        "--dgp-version",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help=(
            f"DGP reproducibility version (1=frozen v0.1, 2=substream RNG, 3=v3 realism; "
            f"default: {DEFAULT_DGP_VERSION})."
        ),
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

    fix_cmd = sub.add_parser("fixture", help="Build Eunomia-style OMOP CDM benchmark fixtures.")
    fix_sub = fix_cmd.add_subparsers(dest="fixture_command", required=True)
    build_cmd = fix_sub.add_parser(
        "build",
        help=(
            "Build a complete fixture bundle (Parquet, DuckDB/SQLite with Achilles tables, "
            "study.json, CIRCE cohorts, and SHA-256 manifest.json)."
        ),
    )
    build_cmd.add_argument(
        "--preset",
        choices=tuple(_FIXTURE_PRESETS.keys()),
        required=True,
        help="Fixture preset specifying site profile and default population size.",
    )
    build_cmd.add_argument(
        "--format",
        dest="fixture_format",
        choices=("duckdb", "sqlite", "both"),
        default="both",
        help="Materialized database format(s) to emit alongside Parquet.",
    )
    build_cmd.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for the fixture bundle.",
    )
    build_cmd.add_argument(
        "--cdm-version",
        choices=("5.4", "5.5"),
        default="5.4",
        help="Target OMOP CDM schema version.",
    )
    build_cmd.add_argument(
        "--dgp-version",
        type=int,
        choices=(1, 2, 3),
        default=DEFAULT_DGP_VERSION,
        help="DGP reproducibility version (1=frozen v0.1, 2=substream RNG, 3=default).",
    )
    build_cmd.add_argument("--seed", type=int, default=42, help="Master deterministic seed.")
    build_cmd.add_argument(
        "--n",
        type=int,
        default=None,
        help="Optional patient count override (defaults to the preset size).",
    )
    build_cmd.add_argument(
        "--vocab-athena",
        type=Path,
        default=None,
        help="Optional compiled Tier-1 Athena Parquet vocabulary directory.",
    )
    build_cmd.add_argument(
        "--no-oracle",
        action="store_true",
        help="Disable oracle Parquet and oracle SQLite sidecar output.",
    )
    build_cmd.add_argument("--threads", type=int, default=None, help="Optional Rayon thread count.")

    net_cmd = sub.add_parser(
        "network",
        help="Generate and manage multi-site federated OMOP CDM networks.",
    )
    net_sub = net_cmd.add_subparsers(dest="network_command", required=True)
    net_gen = net_sub.add_parser(
        "generate",
        help=(
            "Generate a multi-site federated OMOP CDM network "
            "(Parquet, optional DuckDB/SQLite, and network_manifest.json)."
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
        "--dgp-version",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help=(
            f"DGP reproducibility version (1=frozen v0.1, 2=substream RNG, 3=v3 realism; "
            f"default: {DEFAULT_DGP_VERSION})."
        ),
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
        "--sqlite",
        action="store_true",
        help="Materialize an Eunomia-compatible SQLite file inside each site directory.",
    )
    net_gen.add_argument(
        "--achilles",
        action="store_true",
        help="Initialize empty Achilles 1.7.2 tables in materialized DuckDB/SQLite databases.",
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
            print(f"omopsim {_python_version()} (native={_rust.native_version()})")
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
                conflicts = [
                    flag
                    for flag, val in (
                        ("--profile", args.profile),
                        ("--n", args.n),
                        ("--cdm-version", args.cdm_version),
                        ("--dgp-version", args.dgp_version),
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
                gen_dgp: DgpVersion = (
                    args.dgp_version if args.dgp_version is not None else DEFAULT_DGP_VERSION
                )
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
                    dgp_version=gen_dgp,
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
        if args.command == "fixture" and args.fixture_command == "build":
            fix_ver: CdmVersion = args.cdm_version
            fix_dgp: DgpVersion = args.dgp_version
            manifest = _build_fixture(
                preset=args.preset,
                fmt=args.fixture_format,
                out_dir=args.out,
                cdm_version=fix_ver,
                dgp_version=fix_dgp,
                seed=args.seed,
                n_override=args.n,
                vocab_athena=args.vocab_athena,
                include_oracle=not args.no_oracle,
                threads=args.threads,
            )
            print(
                f"Built fixture {manifest['preset']} (n={manifest['n_persons']:,}, "
                f"cdm=v{manifest['cdm_version']}, formats={','.join(manifest['formats'])}, "
                f"artifacts={len(manifest['artifacts'])}) in {args.out}"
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
                        ("--dgp-version", args.dgp_version),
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
                net_dgp: DgpVersion = (
                    args.dgp_version if args.dgp_version is not None else DEFAULT_DGP_VERSION
                )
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
                    dgp_version=net_dgp,
                    seed=net_seed,
                )
            with net.generate(
                args.out,
                oracle=not args.no_oracle,
                duckdb=args.duckdb,
                sqlite=args.sqlite,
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
                            "sqlite_path": (
                                str(nrun.sqlite_paths[sid].resolve())
                                if sid in nrun.sqlite_paths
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
