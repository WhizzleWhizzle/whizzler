# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Unified CLI for Whizzler's opcode, intrinsic, and ISA completeness checker.

Usage:
    python3 -m tools.opcode_audit
    python3 -m tools.opcode_audit --only ir,intrinsics --json-out bench/out/opcode-audit/report.json
    python3 -m tools.opcode_audit --update-baseline
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from .ratchet import (
    DEFAULT_BASELINE_PATH,
    apply_ratchet_update,
    evaluate_report,
    load_baseline,
    render_markdown,
    save_baseline,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_LAYERS = ("ir", "intrinsics", "isa")


def _real_user_home() -> Path:
    home = Path.home()
    if (home / ".rustup").is_dir():
        return home
    mac_home = Path("/Users") / getpass.getuser()
    if (mac_home / ".rustup").is_dir():
        return mac_home
    linux_home = Path("/home") / getpass.getuser()
    if (linux_home / ".rustup").is_dir():
        return linux_home
    return home


def find_cargo_cmd_and_env() -> tuple[list[str], dict[str, str]]:
    """Locate a working cargo invocation and env (handles overridden $HOME)."""
    env = os.environ.copy()
    real_home = _real_user_home()
    rustup_home = Path(env.get("RUSTUP_HOME") or (real_home / ".rustup"))
    cargo_home = Path(env.get("CARGO_HOME") or (real_home / ".cargo"))
    if rustup_home.is_dir():
        env["RUSTUP_HOME"] = str(rustup_home)
    if cargo_home.is_dir():
        env["CARGO_HOME"] = str(cargo_home)

    toolchains_dir = rustup_home / "toolchains"
    if toolchains_dir.is_dir():
        for prefix in ("1.101.0-", "stable-"):
            matches = sorted(toolchains_dir.glob(f"{prefix}*"))
            for tc_dir in matches:
                tc_bin = tc_dir / "bin"
                cargo_bin = tc_bin / "cargo"
                if cargo_bin.is_file():
                    env["PATH"] = f"{tc_bin}{os.pathsep}{env.get('PATH', '')}"
                    return [str(cargo_bin)], env

    cargo = shutil.which("cargo", path=env.get("PATH"))
    if cargo:
        return [cargo], env
    raise RuntimeError("cargo not found in PATH or standard rustup locations")


def _run_one_ir_matrix(
    repo_root: Path,
    cargo_cmd: list[str],
    base_env: dict[str, str],
    arch: str,
    baseline_path: Path,
    no_fail: bool,
    strict_ratchet: bool,
) -> tuple[str, dict[str, Any]]:
    pkg = "wz-x86_64" if arch == "x86_64" else "wz-arm64"
    t0 = time.monotonic()
    with tempfile.NamedTemporaryFile(
        prefix=f"wz_ir_matrix_{arch}_", suffix=".json", delete=False
    ) as tmp:
        dump_path = Path(tmp.name)
    try:
        env = base_env.copy()
        env["WZ_OPCODE_MATRIX_DUMP"] = str(dump_path)
        env["WZ_OPCODE_MATRIX_BASELINE"] = str(baseline_path.resolve())
        if no_fail:
            env["WZ_OPCODE_MATRIX_NO_FAIL"] = "1"
        if strict_ratchet:
            env["WZ_OPCODE_MATRIX_STRICT_RATCHET"] = "1"
        proc = subprocess.run(
            [*cargo_cmd, "test", "-p", pkg, "--test", "opcode_matrix", "--", "--nocapture"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if dump_path.is_file() and dump_path.stat().st_size > 0:
            data = json.loads(dump_path.read_text(encoding="utf-8"))
            data.setdefault("elapsed_ms", elapsed_ms)
            if proc.returncode != 0 and not data.get("unexpected_failures") and not no_fail:
                tail = (proc.stderr or proc.stdout)[-800:]
                data["error"] = f"cargo test -p {pkg} --test opcode_matrix exited {proc.returncode}: {tail}"
            return arch, data
        tail = (proc.stderr or proc.stdout)[-1000:]
        return arch, {
            "arch": arch,
            "total_cells": 0,
            "passed": 0,
            "expected_gaps": [],
            "unexpected_failures": [],
            "newly_passing": [],
            "elapsed_ms": elapsed_ms,
            "error": f"opcode_matrix test failed without dump (exit {proc.returncode}): {tail}",
        }
    finally:
        dump_path.unlink(missing_ok=True)


def run_ir_matrices(
    repo_root: Path,
    arches: tuple[str, ...],
    baseline_path: Path,
    *,
    no_fail: bool = False,
    strict_ratchet: bool = False,
) -> dict[str, Any]:
    cargo_cmd, base_env = find_cargo_cmd_and_env()
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(arches) or 1) as pool:
        futs = [
            pool.submit(
                _run_one_ir_matrix,
                repo_root,
                cargo_cmd,
                base_env,
                arch,
                baseline_path,
                no_fail,
                strict_ratchet,
            )
            for arch in arches
        ]
        for fut in futs:
            arch, data = fut.result()
            results[arch] = data
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Whizzler opcode, intrinsic, and ISA completeness checker (TS-1995)."
    )
    p.add_argument(
        "--only",
        type=str,
        default=",".join(ALL_LAYERS),
        help="Comma-separated layers to run: ir,intrinsics,isa (default: all).",
    )
    p.add_argument(
        "--arches",
        type=str,
        default="x86_64,arm64",
        help="Comma-separated architectures: x86_64,arm64 (default: both).",
    )
    p.add_argument(
        "--opt-levels",
        type=str,
        default="0",
        help="Comma-separated opt levels for core::arch intrinsic sweep (default: 0).",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="Do not download external ISA XML specs; use cached specs only.",
    )
    p.add_argument(
        "--refresh-isa",
        action="store_true",
        help="Force re-downloading and re-parsing cached public ISA XML specs.",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory outside git for caching public ISA XML specs.",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help=f"Ratchet allowlist JSON path (default: {DEFAULT_BASELINE_PATH}).",
    )
    p.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write observed gaps for executed layers into the ratchet baseline JSON.",
    )
    p.add_argument(
        "--strict-ratchet",
        action="store_true",
        help="Fail if any allowlisted gap now passes (enforces ratcheting down).",
    )
    p.add_argument(
        "--allow-skipped",
        action="store_true",
        help="Do not fail when a target stdlib or offline ISA cache is missing.",
    )
    p.add_argument("--json-out", type=Path, default=None, help="Write full JSON report here.")
    p.add_argument("--md-out", type=Path, default=None, help="Write Markdown summary here.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layers = tuple(x.strip() for x in args.only.split(",") if x.strip())
    unknown = set(layers) - set(ALL_LAYERS)
    if unknown:
        print(f"[opcode-audit] unknown layer(s): {sorted(unknown)}", file=sys.stderr)
        return 2
    raw_arches = tuple(x.strip() for x in args.arches.split(",") if x.strip())
    arch_aliases = {"aarch64": "arm64", "x86-64": "x86_64"}
    arches = tuple(dict.fromkeys(arch_aliases.get(a, a) for a in raw_arches))
    unknown_arches = set(arches) - {"x86_64", "arm64"}
    if not arches or unknown_arches:
        print(f"[opcode-audit] unknown arch(es): {sorted(unknown_arches)}", file=sys.stderr)
        return 2
    opt_levels = tuple(int(x.strip()) for x in args.opt_levels.split(",") if x.strip())

    t0 = time.monotonic()
    baseline = load_baseline(args.baseline)

    ir_results: dict[str, Any] | None = None
    intrinsic_results: dict[str, Any] | None = None
    isa_results: dict[str, Any] | None = None

    futures: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        if "ir" in layers:
            futures["ir"] = pool.submit(
                run_ir_matrices,
                REPO_ROOT,
                arches,
                args.baseline,
                no_fail=args.update_baseline,
                strict_ratchet=args.strict_ratchet,
            )
        if "intrinsics" in layers:
            from .intrinsic_sweep import run_intrinsic_sweep

            known_int_gaps = (
                None
                if args.update_baseline or args.strict_ratchet
                else set(baseline.get("intrinsics", {}).get("gaps", []))
            )
            futures["intrinsics"] = pool.submit(
                run_intrinsic_sweep,
                REPO_ROOT,
                opt_levels=opt_levels,
                arches=arches,
                known_gaps=known_int_gaps,
            )
        if "isa" in layers:
            from .isa_diff import run_isa_diff

            futures["isa"] = pool.submit(
                run_isa_diff,
                REPO_ROOT,
                cache_dir=args.cache_dir,
                offline=args.offline,
                refresh=args.refresh_isa,
                arches=arches,
            )

        if "ir" in futures:
            ir_results = futures["ir"].result()
        if "intrinsics" in futures:
            intrinsic_results = futures["intrinsics"].result()
        if "isa" in futures:
            isa_results = futures["isa"].result()

    if args.update_baseline:
        updated = apply_ratchet_update(
            baseline,
            ir_results=ir_results,
            intrinsic_results=intrinsic_results,
            isa_results=isa_results,
        )
        save_baseline(args.baseline, updated)
        baseline = updated

    elapsed_s = time.monotonic() - t0
    report = evaluate_report(
        ir_results=ir_results,
        intrinsic_results=intrinsic_results,
        isa_results=isa_results,
        baseline=baseline,
        elapsed_s=elapsed_s,
        strict_ratchet=args.strict_ratchet,
        allow_skipped=args.allow_skipped,
    )
    md = render_markdown(report)
    print(md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
