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
from typing import Any

from omopsim import _native
from omopsim._errors import OmopsimError
from omopsim._spec import DEFAULT_DGP_VERSION, DgpVersion
from omopsim.clinical import ClinicalModel
from omopsim.cohorts import cohort_manifest, cohorts_dir
from omopsim.io import CdmVersion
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
        choices=(1, 2),
        default=DEFAULT_DGP_VERSION,
        help="DGP reproducibility version (1=frozen v0.1, 2=substream RNG).",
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
    except (OmopsimError, FileNotFoundError, FileExistsError) as exc:
        print(f"omopsim error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unknown command: {args.command}")
    return 2
