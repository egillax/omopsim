#!/usr/bin/env python3
"""Stage a self-contained, CRAN-compliant offline vendored `omopsimR_<ver>.tar.gz`.

Bundles `omopsim-native` (plus Tier-0 vocabulary Parquets discovered automatically by
`rust/build.rs`), vendors only host-relevant Rust crates via `cargo-vendor-filterer`
(falling back to `cargo vendor`), strips strictly non-build test/doc/unused C sources
while keeping `.cargo-checksum.json` valid, generates `inst/AUTHORS` + `cph` attribution
for CRAN Rust policy compliance, compresses `src/rust/vendor.tar.xz`, and builds the
source tarball via `R CMD build`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

VENDOR_PLATFORMS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-gnu",
    "x86_64-pc-windows-msvc",
)

TOP_LEVEL_DROP_DIRS = frozenset(
    {"tests", "test", "benches", "bench", "examples", "example", "fuzz", "doc", "docs", ".github"}
)


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def _strip_bin_sections(cargo_toml_text: str) -> str:
    return re.sub(r"\n?\[\[bin\]\][\s\S]*?(?=\n\[|\Z)", "", cargo_toml_text)


def _prune_vendor_and_update_checksums(vendor_dir: Path) -> tuple[int, int]:
    removed_dirs = 0
    removed_files = 0
    for crate in sorted(vendor_dir.iterdir()):
        if not crate.is_dir():
            continue
        cs_path = crate / ".cargo-checksum.json"
        if not cs_path.is_file():
            continue
        cs = json.loads(cs_path.read_text(encoding="utf-8"))

        for d in list(crate.iterdir()):
            if d.is_dir() and d.name in TOP_LEVEL_DROP_DIRS:
                shutil.rmtree(d)
                removed_dirs += 1

        # Strictly #[cfg(test)] fixture snapshots inside zerocopy-derive (~1.4 MB)
        if crate.name.startswith("zerocopy-derive"):
            out_tests = crate / "src" / "output_tests"
            if out_tests.is_dir():
                shutil.rmtree(out_tests)
                removed_dirs += 1

        # Unused C sources inside zstd-sys when built with default-features = false (~1.25 MB)
        if crate.name.startswith("zstd-sys"):
            for rel in ("zstd/lib/legacy", "zstd/lib/dictBuilder", "zstd/contrib", "zstd/build"):
                target = crate / rel
                if target.is_dir():
                    shutil.rmtree(target)
                    removed_dirs += 1

        old_files: dict[str, str] = cs.get("files", {})
        new_files = {k: h for k, h in old_files.items() if (crate / k).exists()}
        removed_files += len(old_files) - len(new_files)
        cs["files"] = new_files
        cs_path.write_text(json.dumps(cs, separators=(",", ":")), encoding="utf-8")
    return removed_dirs, removed_files


def _write_inst_authors(pkg_root: Path, vendor_dir: Path) -> int:
    entries: list[str] = [
        "Authors and Licenses of Bundled Rust Crate Dependencies",
        "=======================================================",
        "",
        "omopsimR embeds the native Rust `omopsim-native` engine and vendors the",
        "following third-party crates.io dependencies for offline CRAN compilation:",
        "",
    ]
    count = 0
    for crate in sorted(vendor_dir.iterdir()):
        manifest = crate / "Cargo.toml"
        if not crate.is_dir() or not manifest.is_file():
            continue
        try:
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            continue
        pkg = data.get("package", {})
        name = pkg.get("name", crate.name)
        version = pkg.get("version", "")
        authors = pkg.get("authors") or ["(see crate repository)"]
        lic = pkg.get("license") or pkg.get("license-file") or "(see crate LICENSE)"
        repo = pkg.get("repository") or pkg.get("homepage") or ""
        header = f"- {name} {version} [{lic}]"
        if repo:
            header += f" <{repo}>"
        entries.append(header)
        entries.append(f"  Authors: {', '.join(str(a) for a in authors)}")
        count += 1

    inst_dir = pkg_root / "inst"
    inst_dir.mkdir(parents=True, exist_ok=True)
    (inst_dir / "AUTHORS").write_text("\n".join(entries) + "\n", encoding="utf-8")

    # Add CRAN `cph` entry referencing inst/AUTHORS in staged DESCRIPTION
    desc_path = pkg_root / "DESCRIPTION"
    desc_txt = desc_path.read_text(encoding="utf-8")
    author_line = (
        '    person("Egill", "Fridgeirsson", role = c("aut", "cre", "cph"),'
        ' email = "egillax@gmail.com")'
    )
    crate_cph = (
        '    person("Authors of the dependency Rust crates", role = "cph",'
        ' comment = "see inst/AUTHORS")'
    )
    target = f"Authors@R:\n{author_line}"
    replacement = f"Authors@R: c(\n{author_line},\n{crate_cph}\n    )"
    if target in desc_txt:
        desc_path.write_text(desc_txt.replace(target, replacement, 1), encoding="utf-8")
    else:
        raise RuntimeError("Failed to inject Rust crate cph entry into staged DESCRIPTION")
    return count


def stage_cran_tarball(repo_root: Path, out_dir: Path, *, max_mb: float | None = 5.0) -> Path:
    """Stage and build a self-contained offline vendored `omopsimR` source tarball."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="omopsimR_cran_stage_") as tmp:
        stage = Path(tmp)
        pkg_root = stage / "omopsimR"
        shutil.copytree(
            repo_root / "r" / "omopsimR",
            pkg_root,
            ignore=shutil.ignore_patterns(
                "target", ".cargo", "vendor", "Makevars", "Makevars.win", "*.o", "*.so", "*.dll"
            ),
        )

        # Stage omopsim-native crate + Tier-0 vocab Parquets (auto-discovered by build.rs)
        native_dst = pkg_root / "src" / "rust" / "omopsim-native"
        (native_dst / "vocab_core").mkdir(parents=True, exist_ok=True)
        native_toml = _strip_bin_sections(
            (repo_root / "rust" / "Cargo.toml").read_text(encoding="utf-8")
        )
        (native_dst / "Cargo.toml").write_text(native_toml, encoding="utf-8")
        shutil.copy2(repo_root / "rust" / "build.rs", native_dst / "build.rs")
        shutil.copytree(
            repo_root / "rust" / "src",
            native_dst / "src",
            ignore=shutil.ignore_patterns("bin"),
        )
        vocab_src = repo_root / "src" / "omopsim" / "vocab" / "_core"
        for pq in sorted(vocab_src.glob("*.parquet")):
            shutil.copy2(pq, native_dst / "vocab_core" / pq.name)

        # Point staged Cargo.toml at local omopsim-native copy
        r_cargo_toml = pkg_root / "src" / "rust" / "Cargo.toml"
        r_toml_txt = r_cargo_toml.read_text(encoding="utf-8")
        updated_toml = r_toml_txt.replace('path = "../../../../rust"', 'path = "omopsim-native"')
        if updated_toml == r_toml_txt:
            raise RuntimeError(
                "Failed to rewrite omopsim-native path in staged src/rust/Cargo.toml"
            )
        r_cargo_toml.write_text(updated_toml, encoding="utf-8")

        # Refresh Cargo.lock cleanly for the staged layout so `--offline --locked` works
        src_dir = pkg_root / "src"
        lockfile = src_dir / "rust" / "Cargo.lock"
        if lockfile.exists():
            lockfile.unlink()
        _run(["cargo", "generate-lockfile", "--manifest-path", "rust/Cargo.toml"], cwd=src_dir)

        vendor_dir = src_dir / "vendor"
        vendor_cfg = src_dir / "rust" / "vendor-config.toml"
        if shutil.which("cargo-vendor-filterer") is not None:
            cmd = [
                "cargo",
                "vendor-filterer",
                "--manifest-path",
                "rust/Cargo.toml",
                "--format",
                "dir",
            ]
            for plat in VENDOR_PLATFORMS:
                cmd.extend(["--platform", plat])
            cmd.append("vendor")
            print("Vendoring Rust crates with cargo-vendor-filterer...")
            cfg_out = _run(cmd, cwd=src_dir)
        else:
            print("cargo-vendor-filterer not found; falling back to cargo vendor...")
            cfg_out = _run(
                ["cargo", "vendor", "--manifest-path", "rust/Cargo.toml", "vendor"],
                cwd=src_dir,
            )

        # cargo-vendor-filterer prints the config snippet to stdout (matching cargo vendor)
        if "[source.vendored-sources]" not in cfg_out:
            cfg_out = (
                '[source.crates-io]\nreplace-with = "vendored-sources"\n\n'
                '[source.vendored-sources]\ndirectory = "vendor"\n'
            )
        vendor_cfg.write_text(cfg_out, encoding="utf-8")

        crate_count = _write_inst_authors(pkg_root, vendor_dir)
        rm_dirs, rm_files = _prune_vendor_and_update_checksums(vendor_dir)
        print(
            f"Vendored {crate_count} crates (pruned {rm_dirs} non-build dirs / {rm_files} files; "
            f"wrote inst/AUTHORS)."
        )

        # Compress vendor/ -> src/rust/vendor.tar.xz
        xz_env = os.environ.copy()
        xz_env["XZ_OPT"] = "-9e -T0"
        _run(["tar", "-cJf", "rust/vendor.tar.xz", "vendor"], cwd=src_dir, env=xz_env)
        shutil.rmtree(vendor_dir)

        vendor_xz = src_dir / "rust" / "vendor.tar.xz"
        vendor_mb = vendor_xz.stat().st_size / (1024 * 1024)
        print(f"Created {vendor_xz.name}: {vendor_mb:.2f} MB")

        # Build source tarball via R CMD build
        _run(["R", "CMD", "build", "--no-build-vignettes", "omopsimR"], cwd=stage)
        built = sorted(stage.glob("omopsimR_*.tar.gz"))
        if len(built) != 1:
            raise RuntimeError(f"Expected 1 built omopsimR tarball, found: {built}")

        dest = out_dir / built[0].name
        shutil.copy2(built[0], dest)
        tarball_mb = dest.stat().st_size / (1024 * 1024)
        print(f"Built {dest}: {tarball_mb:.2f} MB ({dest.stat().st_size:,} bytes)")
        if max_mb is not None and tarball_mb > max_mb:
            raise RuntimeError(
                f"Tarball size {tarball_mb:.2f} MB exceeds CRAN limit ({max_mb:.2f} MB)!"
            )
        return dest


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for staging an offline vendored CRAN source tarball."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("."),
        help="Destination directory for the built omopsimR_<ver>.tar.gz (default: current dir).",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=5.0,
        help="Fail if the resulting .tar.gz exceeds this size in MiB (default: 5.0; 0 disables).",
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    max_mb = None if args.max_mb <= 0 else args.max_mb
    stage_cran_tarball(repo_root, args.out_dir.resolve(), max_mb=max_mb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
