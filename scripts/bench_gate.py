#!/usr/bin/env python3
"""Pre-commit benchmark regression gate for Whizzler.

Compares the locally deployed Whizzler binaries against `bench/baselines.json`
and fails non-zero if any runtime, SIMD kernel, or compile-time metric regresses
past the allowed threshold (or if any correctness/parity check fails).

Usage:
  python3 scripts/bench_gate.py                  # auto-detect staged scope
  python3 scripts/bench_gate.py --helix          # include helix cold_release check
  python3 scripts/bench_gate.py --update-baseline # ratify improved numbers into bench/baselines.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINES_PATH = ROOT / "bench" / "baselines.json"
STAMP_PATH = ROOT / ".git" / "whizzler-bench-gate-stamp.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def installed_binaries() -> list[Path]:
    home = Path(os.environ.get("WHIZZLER_HOME", Path.home() / ".whizzler"))
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
    exe = ".exe" if sys.platform == "win32" else ""
    return [
        home / "bin" / f"whizzler{exe}",
        home / "bin" / f"whizzlerd-v2{exe}",
        home / "backend" / f"librustc_codegen_whizzler_v2{ext}",
    ]


def check_installed_freshness(staged_files: list[str]) -> tuple[bool, str, str]:
    bins = installed_binaries()
    missing = [str(p) for p in bins if not p.exists()]
    if missing:
        return (
            False,
            "",
            "Missing locally deployed Whizzler binaries:\n  - "
            + "\n  - ".join(missing)
            + "\nRebuild & deploy local binaries (see AGENTS.md) before committing.",
        )

    newest_bin_mtime = min(p.stat().st_mtime for p in bins)
    stale_sources: list[str] = []
    for rel in staged_files:
        if not rel.endswith(".rs"):
            continue
        src = ROOT / rel
        if src.exists() and src.stat().st_mtime > newest_bin_mtime + 2.0:
            stale_sources.append(rel)

    fingerprint = hashlib.sha256(
        "|".join(f"{p.name}:{sha256_file(p)}" for p in bins).encode()
    ).hexdigest()[:16]

    if stale_sources and os.environ.get("WHIZZLER_GATE_ALLOW_STALE") != "1":
        return (
            False,
            fingerprint,
            "Staged Rust source files are newer than your deployed ~/.whizzler binaries:\n  - "
            + "\n  - ".join(stale_sources[:10])
            + "\nRebuild and deploy local binaries (with `rm -f` + `cp` + `codesign` on macOS and `whizzler pool shutdown`) before committing.",
        )
    return True, fingerprint, ""


def run_assembly_gate(base: dict, tmp_dir: Path) -> tuple[list[str], dict]:
    errors: list[str] = []
    out_dir = tmp_dir / "assembly"
    res = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "assembly"), "--out", str(out_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        errors.append(f"bench/assembly exited {res.returncode}:\n{res.stderr[-800:]}")
        return errors, {}

    data = json.loads((out_dir / "results.json").read_text())
    checks = int(data.get("checks", 0))
    req_checks = int(base["required_checks"])
    if checks < req_checks:
        errors.append(f"bench/assembly checks={checks} < required {req_checks}")

    wz_ns = sorted(data["builds"]["whizzler"]["ns"])
    compile_ms = wz_ns[len(wz_ns) // 2] / 1e6
    if compile_ms > float(base["max_compile_ms"]):
        errors.append(
            f"bench/assembly compile_ms={compile_ms:.2f}ms > max {base['max_compile_ms']}ms "
            f"(baseline {base['compile_ms']}ms)"
        )

    tol = 1.0 + float(base.get("tolerance_pct", 15.0)) / 100.0
    kernels = data.get("kernels", {})
    measured_kernels: dict[str, float] = {}
    for kname in base["required_simd_kernels"]:
        kinfo = kernels.get(kname)
        if not kinfo:
            errors.append(f"bench/assembly missing kernel {kname}")
            continue
        wins = kinfo.get("wins")
        if wins is not None and int(wins) < 12:
            errors.append(f"bench/assembly kernel {kname} won only {wins}/12 pairs (need 12/12)")
        med_ns = kinfo.get("whizzler_median_ns")
        if med_ns is None and "whizzler" in kinfo and isinstance(kinfo["whizzler"], dict):
            med_ns = kinfo["whizzler"].get("median_ns")
        if med_ns is not None:
            measured_kernels[kname] = round(float(med_ns), 1)
            prev = base["kernel_ns"].get(kname)
            if prev is not None and float(med_ns) > float(prev) * tol:
                errors.append(
                    f"bench/assembly kernel {kname} regressed: {med_ns:.1f}ns > {prev * tol:.1f}ns "
                    f"(baseline {prev:.1f}ns)"
                )

    print(f"  [gate] assembly: compile={compile_ms:.2f}ms (max {base['max_compile_ms']}ms), checks={checks}")
    return errors, {"compile_ms": round(compile_ms, 2), "kernel_ns": measured_kernels}


def run_track_b_gate(base_plat: dict, plat: str, tmp_dir: Path) -> tuple[list[str], dict]:
    errors: list[str] = []
    out_dir = tmp_dir / "track_b"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bench" / "runtime_arena.py"),
            "--platforms",
            plat,
            "--runs",
            "6",
            "--warmup",
            "1",
            "--out",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        errors.append(f"bench/runtime_arena.py exited {res.returncode}:\n{res.stderr[-800:]}")
        return errors, {}

    data = json.loads((out_dir / "track_b.json").read_text())
    measured: dict[str, dict] = {}
    for wl in ("bfs_maze", "levenshtein"):
        wl_base = base_plat.get(wl)
        if not wl_base:
            continue
        contenders = (
            data.get("workloads", {})
            .get(wl, {})
            .get("platforms", {})
            .get(plat, {})
            .get("contenders", {})
        )
        wz = contenders.get("whizzler_v2")
        if not wz or wz.get("status") != "ok":
            errors.append(f"Track B {wl}/{plat} failed or missing whizzler_v2 result")
            continue
        med = float(wz["median_ms"])
        vs_llvm = float(wz.get("vs_llvm", 0.0))
        parity = bool(wz.get("trace_match", wz.get("output_match", False)))
        measured[wl] = {"median_ms": round(med, 2), "vs_llvm": round(vs_llvm, 2)}
        print(
            f"  [gate] {wl}/{plat}: median={med:.2f}ms (max {wl_base['max_median_ms']}ms), "
            f"vs_llvm={vs_llvm:.2f}x (min {wl_base['min_vs_llvm']}x), parity={parity}"
        )
        if not parity:
            errors.append(f"Track B {wl}/{plat} failed bit-exact parity!")
        if med > float(wl_base["max_median_ms"]):
            errors.append(
                f"Track B {wl}/{plat} regressed: {med:.2f}ms > max {wl_base['max_median_ms']}ms "
                f"(baseline {wl_base['median_ms']}ms)"
            )
        if vs_llvm < float(wl_base["min_vs_llvm"]):
            errors.append(
                f"Track B {wl}/{plat} vs_llvm regressed: {vs_llvm:.2f}x < min {wl_base['min_vs_llvm']}x"
            )
    return errors, measured


def run_helix_gate(base_hx: dict, tmp_dir: Path) -> tuple[list[str], dict]:
    errors: list[str] = []
    out_dir = tmp_dir / "helix"
    env = os.environ.copy()
    env["CI"] = "1"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bench" / "multi_tool.py"),
            "--repos",
            "helix",
            "--tools",
            "whizzler",
            "--modes",
            "defaults",
            "--profiles",
            "release",
            "--workflows",
            "cold_release",
            "--out",
            str(out_dir),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        errors.append(f"helix cold_release failed ({res.returncode}):\n{res.stderr[-800:]}")
        return errors, {}

    data = json.loads((out_dir / "track_a.json").read_text())
    rows = [
        r
        for r in data.get("rows", [])
        if r.get("repo") == "helix" and r.get("tool") == "whizzler" and r.get("workflow") == "cold_release"
    ]
    if not rows or rows[0].get("status") != "PASS":
        errors.append("helix cold_release did not PASS")
        return errors, {}

    r = rows[0]
    elapsed = float(r["elapsed_s"])
    fb = int(r.get("llvm_fallbacks") or 0)
    print(
        f"  [gate] helix cold_release: elapsed={elapsed:.2f}s (max {base_hx['max_elapsed_s']}s), fb={fb}"
    )
    if fb > int(base_hx["max_llvm_fallbacks"]):
        errors.append(f"helix cold_release had {fb} LLVM fallbacks (max {base_hx['max_llvm_fallbacks']})")
    if elapsed > float(base_hx["max_elapsed_s"]):
        errors.append(
            f"helix cold_release regressed: {elapsed:.2f}s > max {base_hx['max_elapsed_s']}s "
            f"(baseline {base_hx['elapsed_s']}s)"
        )
    return errors, {"elapsed_s": round(elapsed, 2), "llvm_fallbacks": fb}


def staged_git_files() -> list[str]:
    res = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Whizzler pre-commit benchmark regression gate")
    parser.add_argument("--helix", action="store_true", help="Always include helix cold_release check")
    parser.add_argument("--force", action="store_true", help="Ignore cached stamp for current binary fingerprint")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Ratify tighter measurements back into bench/baselines.json when all checks pass",
    )
    args = parser.parse_args()

    if not BASELINES_PATH.exists():
        print(f"ERROR: missing {BASELINES_PATH}", file=sys.stderr)
        return 1

    baselines = json.loads(BASELINES_PATH.read_text())
    plat = "macos_arm64" if (sys.platform == "darwin" and platform.machine() == "arm64") else None
    if plat is None or plat not in baselines:
        print(f"[bench-gate] no local baseline configured for {sys.platform}/{platform.machine()}; skipping")
        return 0

    staged = staged_git_files()
    ok, fp, err = check_installed_freshness(staged)
    if not ok:
        print(f"[bench-gate] BLOCKED:\n{err}", file=sys.stderr)
        return 1

    needs_helix = args.helix or os.environ.get("WHIZZLER_BENCH_GATE_HELIX") == "1" or any(
        f.startswith(("v2/crates/wz-opt/", "v2/crates/wz-mir/src/lto.rs", "v2/crates/wz-mir/src/driver.rs"))
        for f in staged
    )

    if not args.force and not args.update_baseline and STAMP_PATH.exists():
        try:
            stamp = json.loads(STAMP_PATH.read_text())
            if stamp.get("fingerprint") == fp and (not needs_helix or stamp.get("helix_checked")):
                print(f"[bench-gate] PASS (cached for deployed binaries {fp})")
                return 0
        except Exception:
            pass

    base_plat = baselines[plat]
    all_errors: list[str] = []
    print(f"[bench-gate] Verifying deployed Whizzler ({fp}) against {baselines['version']} baselines...")
    with tempfile.TemporaryDirectory(prefix="wz-bench-gate-") as td:
        tmp = Path(td)
        e_asm, m_asm = run_assembly_gate(base_plat["assembly"], tmp)
        all_errors.extend(e_asm)

        e_tb, m_tb = run_track_b_gate(base_plat, plat, tmp)
        all_errors.extend(e_tb)

        m_hx = {}
        if needs_helix:
            e_hx, m_hx = run_helix_gate(base_plat["helix_cold_release"], tmp)
            all_errors.extend(e_hx)

    if all_errors:
        print("\n[bench-gate] REGRESSION DETECTED — COMMIT BLOCKED:", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    STAMP_PATH.write_text(
        json.dumps(
            {"fingerprint": fp, "helix_checked": needs_helix, "assembly": m_asm, "track_b": m_tb, "helix": m_hx},
            indent=2,
        )
    )
    if args.update_baseline:
        if m_asm.get("compile_ms") and m_asm["compile_ms"] < base_plat["assembly"]["compile_ms"]:
            base_plat["assembly"]["compile_ms"] = m_asm["compile_ms"]
        for wl in ("bfs_maze", "levenshtein"):
            if wl in m_tb and m_tb[wl]["median_ms"] < base_plat[wl]["median_ms"]:
                base_plat[wl]["median_ms"] = m_tb[wl]["median_ms"]
        if m_hx.get("elapsed_s") and m_hx["elapsed_s"] < base_plat["helix_cold_release"]["elapsed_s"]:
            base_plat["helix_cold_release"]["elapsed_s"] = m_hx["elapsed_s"]
        BASELINES_PATH.write_text(json.dumps(baselines, indent=2) + "\n")
        print(f"[bench-gate] Updated improved baselines in {BASELINES_PATH}")

    print(f"[bench-gate] PASS — zero regressions vs {baselines['version']} baselines.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
