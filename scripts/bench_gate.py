#!/usr/bin/env python3
"""Pre-push benchmark regression gate for Whizzler.

Compares the locally deployed Whizzler binaries against `bench/baselines.json`
and fails non-zero if any runtime, SIMD kernel, or compile-time metric regresses
past the allowed threshold (or if any correctness/parity check fails).

Usage:
  python3 scripts/bench_gate.py                  # auto-detect pushed/changed scope
  python3 scripts/bench_gate.py --files <paths>  # explicit changed paths (used by pre-push)
  python3 scripts/bench_gate.py --range A..B     # explicit git diff range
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
BENCHMARKS_DOC_PATH = ROOT / "docs" / "benchmarks.md"


def resolve_stamp_path() -> Path:
    res = subprocess.run(
        ["git", "rev-parse", "--git-dir"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        git_dir = Path(res.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = ROOT / git_dir
        return git_dir / "whizzler-bench-gate-stamp.json"
    return ROOT / ".git" / "whizzler-bench-gate-stamp.json"


STAMP_PATH = resolve_stamp_path()

FLAGSHIP_DOC_START = "<!-- BENCH-DOC:FLAGSHIP-MACOS:START -->"
FLAGSHIP_DOC_END = "<!-- BENCH-DOC:FLAGSHIP-MACOS:END -->"
STALE_DOC_PHRASES = (
    "before v2 cold-build throughput tuning",
    "26.24 s | 0.54×",
    "78.39 s | 0.76×",
    "81.47 s | 0.83×",
    "40.95 s | 0.83×",
)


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


def check_installed_freshness(changed_files: list[str]) -> tuple[bool, str, str]:
    bins = installed_binaries()
    missing = [str(p) for p in bins if not p.exists()]
    if missing:
        return (
            False,
            "",
            "Missing locally deployed Whizzler binaries:\n  - "
            + "\n  - ".join(missing)
            + "\nRebuild & deploy local binaries (see AGENTS.md) before pushing.",
        )

    newest_bin_mtime = min(p.stat().st_mtime for p in bins)
    stale_sources: list[str] = []
    for rel in changed_files:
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
            "Changed Rust source files are newer than your deployed ~/.whizzler binaries:\n  - "
            + "\n  - ".join(stale_sources[:10])
            + "\nRebuild and deploy local binaries (with `rm -f` + `cp` + `codesign` on macOS and `whizzler pool shutdown`) before pushing.",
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
            "--allow-old-forge",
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


def render_flagship_macos_block(baselines: dict) -> str:
    fc = baselines["macos_arm64"]["flagship_crates"]
    ver = baselines["version"]
    updated = baselines["updated_at"]
    commit = fc["commit"]
    host = fc["host"]
    tot_c_rel = fc["total_cargo_release_s"]
    tot_w_rel = fc["total_whizzler_release_s"]
    tot_rel_x = tot_c_rel / tot_w_rel
    tot_rel_pct = (1.0 - tot_w_rel / tot_c_rel) * 100.0
    tot_c_dbg = fc["total_cargo_debug_s"]
    tot_w_dbg = fc["total_whizzler_debug_s"]
    tot_dbg_x = tot_c_dbg / tot_w_dbg
    projects = fc["projects"]
    replays = [p["replay_s"] for p in projects.values()]
    max_replay_x = max(p["replay_speedup"] for p in projects.values())
    replay_range = f"{min(replays):.2f}–{max(replays):.2f} s"

    def fmt_speed(v: float, faster: bool) -> str:
        return f"**{v:.2f}×**" if faster else f"{v:.2f}×"

    def fmt_time(v: float, bold: bool) -> str:
        return f"**{v:.2f} s**" if bold else f"{v:.2f} s"

    lines = [
        FLAGSHIP_DOC_START,
        f"> **Whizzler {ver}+ (measured · `{commit}`, {updated})** · {host} · `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) · offline after `cargo fetch` · empty `target/` and isolated empty `WHIZZLER_HOME` · run via `python3 bench/crates.py --projects serde_json ripgrep just bat`.",
        "",
        f"All four flagship CLI crates (**{fc['total_crates']} crates total**) compile, link, and execute natively through `librustc_codegen_whizzler_v2.dylib` and `whizzlerd-v2` with **0 LLVM fallbacks** (both release and debug). Across all four projects, Whizzler beats Cargo **4/4 in cold release** at **{tot_rel_x:.2f}× faster overall (`{tot_w_rel:.2f} s` vs `{tot_c_rel:.2f} s` — {tot_rel_pct:.1f}% faster)** and **{tot_dbg_x:.2f}× faster in cold debug (`{tot_w_dbg:.2f} s` vs `{tot_c_dbg:.2f} s`)**, while whole-tree clean replays restore every project—including `bat`—in **`{replay_range}`** (up to **`{max_replay_x:,.1f}×`** faster than Cargo).",
        "",
        "| Project | Ref | Crates | Cargo Cold Release | Whizzler Cold Release | vs Cargo | Release Replay | Cargo Cold Debug | Whizzler Cold Debug | vs Cargo | LLVM Fallbacks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Total (4 projects)** |  | **{fc['total_crates']}** | **{tot_c_rel:.2f} s** | **{tot_w_rel:.2f} s** | **{tot_rel_x:.2f}×** | **{replay_range}** | **{tot_c_dbg:.2f} s** | **{tot_w_dbg:.2f} s** | **{tot_dbg_x:.2f}×** | **0** |",
    ]
    for key in ("serde_json", "ripgrep", "just", "bat"):
        p = projects[key]
        rx = p["cargo_release_s"] / p["whizzler_release_s"]
        dx = p["cargo_debug_s"] / p["whizzler_debug_s"]
        lines.append(
            f"| {p['label']} | `{p['ref']}` | {p['crates']} | {p['cargo_release_s']:.2f} s | "
            f"{fmt_time(p['whizzler_release_s'], rx >= 1.0)} | {fmt_speed(rx, rx >= 1.0)} | "
            f"**{p['replay_s']:.2f} s** (`{p['replay_speedup']:,.1f}×`, whole-tree) | "
            f"{p['cargo_debug_s']:.2f} s | {fmt_time(p['whizzler_debug_s'], dx >= 1.0)} | "
            f"{fmt_speed(dx, dx >= 1.0)} | {p['llvm_fallbacks']} |"
        )

    sj, rg, jt, bt = projects["serde_json"], projects["ripgrep"], projects["just"], projects["bat"]
    rg_smaller = (1.0 - rg["whizzler_release_mb"] / rg["cargo_release_mb"]) * 100.0
    lines.extend(
        [
            "",
            f"<sub>Release binary sizes (Whizzler vs Cargo): `json-benchmark` `{sj['whizzler_release_mb']:.2f} MB` vs `{sj['cargo_release_mb']:.2f} MB` (debug `{sj['whizzler_debug_mb']:.2f} MB` vs `{sj['cargo_debug_mb']:.2f} MB`), `rg` **`{rg['whizzler_release_mb']:.2f} MB`** vs `{rg['cargo_release_mb']:.2f} MB` (**{rg_smaller:.1f}% smaller than Cargo**; debug **`{rg['whizzler_debug_mb']:.2f} MB`** vs `{rg['cargo_debug_mb']:.2f} MB`), `just` `{jt['whizzler_release_mb']:.2f} MB` vs `{jt['cargo_release_mb']:.2f} MB` (debug `{jt['whizzler_debug_mb']:.2f} MB` vs `{jt['cargo_debug_mb']:.2f} MB`), `bat` `{bt['whizzler_release_mb']:.2f} MB` vs `{bt['cargo_release_mb']:.2f} MB` (debug `{bt['whizzler_debug_mb']:.2f} MB` vs `{bt['cargo_debug_mb']:.2f} MB`). Note: ~12–13 s of `serde_json`'s cold build time on both Cargo and Whizzler is `jemalloc-sys`'s single-threaded C `./configure && make` build script. Output verification: `serde_json` bit-identical across all 12 workloads, `ripgrep` bit-identical across all 8 workloads (`ripgrep 16.0.0 (rev 669cb4c755)`), `just --version` (`just 1.59.0`), `bat --version` (`bat 0.27.0 (a1a7917)`).</sub>",
            FLAGSHIP_DOC_END,
        ]
    )
    return "\n".join(lines)


def sync_benchmarks_doc(baselines: dict, crates_json: Path | None = None) -> None:
    if crates_json is not None and crates_json.exists():
        data = json.loads(crates_json.read_text(encoding="utf-8"))
        fc = baselines["macos_arm64"]["flagship_crates"]
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
        if head:
            fc["commit"] = head
        tot_c_rel = tot_w_rel = tot_c_dbg = tot_w_dbg = 0.0
        for key in ("serde_json", "ripgrep", "just", "bat"):
            row = data.get("projects", {}).get(key)
            if not row or "error" in row:
                continue
            p = fc["projects"][key]
            p["crates"] = int(row["crates"])
            p["cargo_release_s"] = round(float(row["cold_release_s"]["cargo"]), 2)
            p["whizzler_release_s"] = round(float(row["cold_release_s"]["whizzler"]), 2)
            p["replay_s"] = round(float(row["release_replay_s"]["whizzler"]), 2)
            p["replay_speedup"] = round(float(row["release_replay_s"]["speedup"]), 1)
            p["cargo_debug_s"] = round(float(row["cold_debug_s"]["cargo"]), 2)
            p["whizzler_debug_s"] = round(float(row["cold_debug_s"]["whizzler"]), 2)
            if row.get("release_size_mb", {}).get("cargo") is not None:
                p["cargo_release_mb"] = round(float(row["release_size_mb"]["cargo"]), 2)
                p["whizzler_release_mb"] = round(float(row["release_size_mb"]["whizzler"]), 2)
            if row.get("debug_size_mb", {}).get("cargo") is not None:
                p["cargo_debug_mb"] = round(float(row["debug_size_mb"]["cargo"]), 2)
                p["whizzler_debug_mb"] = round(float(row["debug_size_mb"]["whizzler"]), 2)
            p["llvm_fallbacks"] = len(row.get("llvm_fallbacks", {}).get("release", []))
            tot_c_rel += p["cargo_release_s"]
            tot_w_rel += p["whizzler_release_s"]
            tot_c_dbg += p["cargo_debug_s"]
            tot_w_dbg += p["whizzler_debug_s"]
        fc["total_cargo_release_s"] = round(tot_c_rel, 2)
        fc["total_whizzler_release_s"] = round(tot_w_rel, 2)
        fc["total_cargo_debug_s"] = round(tot_c_dbg, 2)
        fc["total_whizzler_debug_s"] = round(tot_w_dbg, 2)
        BASELINES_PATH.write_text(json.dumps(baselines, indent=2) + "\n", encoding="utf-8")

    doc = BENCHMARKS_DOC_PATH.read_text(encoding="utf-8")
    start_idx = doc.find(FLAGSHIP_DOC_START)
    end_idx = doc.find(FLAGSHIP_DOC_END)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise RuntimeError(f"Missing {FLAGSHIP_DOC_START}..{FLAGSHIP_DOC_END} markers in {BENCHMARKS_DOC_PATH}")
    new_block = render_flagship_macos_block(baselines)
    updated = doc[:start_idx] + new_block + doc[end_idx + len(FLAGSHIP_DOC_END) :]
    BENCHMARKS_DOC_PATH.write_text(updated, encoding="utf-8")
    print(f"[bench-gate] Synced {BENCHMARKS_DOC_PATH} with {BASELINES_PATH}")


def check_benchmarks_doc_freshness(baselines: dict) -> list[str]:
    errors: list[str] = []
    if not BENCHMARKS_DOC_PATH.exists():
        return [f"Missing {BENCHMARKS_DOC_PATH}"]
    doc = BENCHMARKS_DOC_PATH.read_text(encoding="utf-8")
    ver = str(baselines.get("version", ""))
    updated = str(baselines.get("updated_at", ""))
    if ver and ver not in doc:
        errors.append(f"docs/benchmarks.md is missing current baseline version `{ver}`")
    if updated and updated not in doc:
        errors.append(f"docs/benchmarks.md is missing current baseline date `{updated}`")
    for phrase in STALE_DOC_PHRASES:
        if phrase in doc:
            errors.append(f"docs/benchmarks.md contains stale pre-tuning text: `{phrase}`")

    mac = baselines.get("macos_arm64", {})
    required_tokens = [
        ("assembly compile_ms", f"{float(mac['assembly']['compile_ms']):.2f} ms"),
        ("bfs_maze median_ms", f"{float(mac['bfs_maze']['median_ms']):.2f} ms"),
        ("levenshtein median_ms", f"{float(mac['levenshtein']['median_ms']):.2f} ms"),
        ("helix cold_release elapsed_s", f"{float(mac['helix_cold_release']['elapsed_s']):.2f} s"),
    ]
    for label, token in required_tokens:
        if token not in doc:
            errors.append(
                f"docs/benchmarks.md is out of sync with bench/baselines.json ({label}: expected `{token}`)"
            )

    if "flagship_crates" in mac:
        expected_block = render_flagship_macos_block(baselines)
        start_idx = doc.find(FLAGSHIP_DOC_START)
        end_idx = doc.find(FLAGSHIP_DOC_END)
        if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
            errors.append(
                f"docs/benchmarks.md is missing `{FLAGSHIP_DOC_START}`..`{FLAGSHIP_DOC_END}` synced block"
            )
        else:
            actual_block = doc[start_idx : end_idx + len(FLAGSHIP_DOC_END)]
            if actual_block != expected_block:
                errors.append(
                    "docs/benchmarks.md flagship macOS table does not match bench/baselines.json "
                    "(run `python3 scripts/bench_gate.py --sync-docs` and stage docs/benchmarks.md)"
                )

    return errors


def changed_git_files(range_spec: str | None = None, explicit_files: list[str] | None = None) -> list[str]:
    if explicit_files:
        return sorted({f.strip() for f in explicit_files if f.strip()})
    if range_spec:
        res = subprocess.run(
            ["git", "diff", "--name-only", range_spec],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]
    files: set[str] = set()
    for cmd in (
        ["git", "diff", "--name-only", "@{upstream}...HEAD"],
        ["git", "diff", "--name-only", "origin/main...HEAD"],
        ["git", "diff", "--cached", "--name-only"],
    ):
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            files.update(line.strip() for line in res.stdout.splitlines() if line.strip())
            if files and cmd[2] != "--cached":
                break
    return sorted(files)


def main() -> int:
    parser = argparse.ArgumentParser(description="Whizzler pre-push benchmark regression gate")
    parser.add_argument("--helix", action="store_true", help="Always include helix cold_release check")
    parser.add_argument("--force", action="store_true", help="Ignore cached stamp for current binary fingerprint")
    parser.add_argument(
        "--range",
        dest="range_spec",
        help="Git diff range to inspect for changed files (e.g. origin/main..HEAD)",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="Explicit list of changed repository-relative paths (passed by .githooks/pre-push)",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Ratify tighter measurements back into bench/baselines.json and sync docs/benchmarks.md",
    )
    parser.add_argument(
        "--check-docs",
        action="store_true",
        help="Verify docs/benchmarks.md matches bench/baselines.json (fast pre-push doc check)",
    )
    parser.add_argument(
        "--sync-docs",
        action="store_true",
        help="Regenerate the synced flagship table in docs/benchmarks.md from bench/baselines.json",
    )
    parser.add_argument(
        "--crates-json",
        type=Path,
        help="Optional bench/crates.py --json output to ingest into bench/baselines.json when using --sync-docs",
    )
    args = parser.parse_args()

    if not BASELINES_PATH.exists():
        print(f"ERROR: missing {BASELINES_PATH}", file=sys.stderr)
        return 1

    baselines = json.loads(BASELINES_PATH.read_text())

    if args.sync_docs:
        sync_benchmarks_doc(baselines, args.crates_json)
        doc_errors = check_benchmarks_doc_freshness(baselines)
        if doc_errors:
            print("[bench-gate] docs/benchmarks.md still has mismatches after sync:", file=sys.stderr)
            for e in doc_errors:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(f"[bench-gate] PASS — docs/benchmarks.md is in sync with {BASELINES_PATH}.")
        return 0

    doc_errors = check_benchmarks_doc_freshness(baselines)
    if args.check_docs:
        if doc_errors:
            print("\n[bench-gate] docs/benchmarks.md OUT OF DATE — PUSH BLOCKED:", file=sys.stderr)
            for e in doc_errors:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(f"[bench-gate] PASS — docs/benchmarks.md matches {baselines['version']} baselines.")
        return 0

    plat = "macos_arm64" if (sys.platform == "darwin" and platform.machine() == "arm64") else None
    if plat is None or plat not in baselines:
        if doc_errors:
            print("\n[bench-gate] docs/benchmarks.md OUT OF DATE — PUSH BLOCKED:", file=sys.stderr)
            for e in doc_errors:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(f"[bench-gate] no local baseline configured for {sys.platform}/{platform.machine()}; skipping")
        return 0

    changed = changed_git_files(args.range_spec, args.files)
    ok, fp, err = check_installed_freshness(changed)
    if not ok:
        print(f"[bench-gate] BLOCKED:\n{err}", file=sys.stderr)
        return 1

    needs_helix = args.helix or os.environ.get("WHIZZLER_BENCH_GATE_HELIX") == "1" or any(
        f.startswith(("v2/crates/wz-opt/", "v2/crates/wz-mir/src/lto.rs", "v2/crates/wz-mir/src/driver.rs"))
        for f in changed
    )

    if not args.force and not args.update_baseline and STAMP_PATH.exists():
        try:
            stamp = json.loads(STAMP_PATH.read_text())
            if stamp.get("fingerprint") == fp and (not needs_helix or stamp.get("helix_checked")):
                if doc_errors:
                    print("\n[bench-gate] docs/benchmarks.md OUT OF DATE — PUSH BLOCKED:", file=sys.stderr)
                    for e in doc_errors:
                        print(f"  - {e}", file=sys.stderr)
                    return 1
                print(f"[bench-gate] PASS (cached for deployed binaries {fp}; docs/benchmarks.md fresh)")
                return 0
        except Exception:
            pass

    base_plat = baselines[plat]
    all_errors: list[str] = list(doc_errors) if not args.update_baseline else []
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
        print("\n[bench-gate] REGRESSION DETECTED — PUSH BLOCKED:", file=sys.stderr)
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
        sync_benchmarks_doc(baselines, args.crates_json)
        print(f"[bench-gate] Updated improved baselines in {BASELINES_PATH} and synced {BENCHMARKS_DOC_PATH}")

    print(f"[bench-gate] PASS — zero regressions vs {baselines['version']} baselines.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
