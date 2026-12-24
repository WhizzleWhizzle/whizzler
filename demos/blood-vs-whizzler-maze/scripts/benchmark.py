#!/usr/bin/env python3
"""Compile & benchmark all 5 native Linux x86-64 maze solvers:
  1. Rust · Whizzler v2  (x86_64-unknown-linux-musl, zero LLVM)
  2. Rattle              (x86_64-linux static-pie ELF, zero LLVM)
  3. Blood 0.0.20        (x86_64-unknown-linux-gnu, --release --opt 3)
  4. Rust · Forge v0.2.3 (x86_64-unknown-linux-musl, zero LLVM)
  5. Rust · Cargo (LLVM) (x86_64-unknown-linux-musl, --release)

All 5 binaries run interleaved inside one pinned linux/amd64 container (taskset -c 0),
verifying 5/5 SHA-256 identical BFS exploration traces + shortest paths across every maze.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHIZZLER_BIN = Path.home() / ".whizzler" / "bin" / "whizzler"
BLOOD_BIN = Path.home() / ".blood" / "bin" / "blood"
BLOOD_LINUX_CC = ROOT / "scripts" / "blood_linux_cc.py"
FORGE_CANDIDATES = [
    Path("/tmp/wz-bench-tools/forge-0.2.3-mac/bin/forge"),
    Path.home() / ".forge" / "bin" / "forge",
]
RATTLE_BIN = Path(
    "/Users/yuthikasagarage/.gemini/antigravity-cli/brain/"
    "844bdba7-d688-4d65-bfcd-580c6b0c3d53/scratch/rattle_test/bin/rattle"
)
RUST_DIR = ROOT / "engines" / "rust-whizzler"
BLOOD_DIR = ROOT / "engines" / "blood-engine"
MAZES_DIR = ROOT / "mazes"
OUT_JSON = ROOT / "web" / "data" / "race_data.json"

NIGHTLY = "nightly-2026-11-13"
MUSL_TARGET = "x86_64-unknown-linux-musl"
DOCKER_IMAGE = "rust:bookworm"

ENGINE_ORDER = ("whizzler", "rattle", "blood", "forge", "cargo_llvm")

WARMUP_RUNS = 2
MEASURED_RUNS = 9


def find_forge_bin() -> Path:
    for p in FORGE_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError("Could not find forge binary in /tmp/wz-bench-tools or ~/.forge/bin")


def find_rustup_cargo(toolchain: str) -> str:
    proc = subprocess.run(
        ["rustup", "which", "--toolchain", toolchain, "cargo"],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    proc2 = subprocess.run(["rustup", "which", "cargo"], capture_output=True, text=True)
    if proc2.returncode == 0 and proc2.stdout.strip():
        return proc2.stdout.strip()
    return "cargo"


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def clean_path_env() -> dict[str, str]:
    """Strip kache shims and leaked CARGO_PROFILE_*/CARGO_INCREMENTAL overrides so
    every Rust compiler runs a genuine, unpolluted `--release` cross-build."""
    env = dict(os.environ)
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if "kache/shims" not in p]
    env["PATH"] = os.pathsep.join(parts)
    for key in list(env.keys()):
        if key.startswith(("CARGO_PROFILE_", "CARGO_INCREMENTAL", "CARGO_TARGET_", "CARGO_BUILD_")):
            env.pop(key, None)
    env["RUSTC_WRAPPER"] = ""
    env["CARGO_BUILD_RUSTC_WRAPPER"] = ""
    env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER"] = "rust-lld"
    return env


def get_versions(forge_bin: Path, cargo_bin: str) -> dict[str, str]:
    base_env = clean_path_env()
    wz = run_cmd([str(WHIZZLER_BIN), "--version"], ROOT, env=base_env).stdout.strip()
    bl = run_cmd([str(BLOOD_BIN), "--version"], ROOT, env=base_env).stdout.strip()
    fg_lines = run_cmd([str(forge_bin), "--forge-version"], ROOT, env=base_env).stdout.strip().splitlines()
    fg = fg_lines[0] if fg_lines else "forge"
    cg = run_cmd([cargo_bin, "--version"], ROOT, env=base_env).stdout.strip()
    cpu = ""
    try:
        cpu = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], ROOT).stdout.strip()
    except Exception:
        cpu = platform.processor() or platform.machine()
    return {
        "whizzler": wz,
        "rattle": "rattle x86_64-linux ELF",
        "blood": bl,
        "forge": fg,
        "cargo_llvm": cg,
        "cpu": cpu,
        "platform": f"Linux x86-64 (pinned core 0 · {cpu})",
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
    }


def build_engines(forge_bin: Path, cargo_bin: str, versions: dict[str, str]) -> dict[str, dict]:
    base_env = clean_path_env()
    BLOOD_LINUX_CC.chmod(0o755)

    # 1. Rust + Whizzler v2 (x86_64-unknown-linux-musl)
    print(f"Building Rust + Whizzler v2 ({MUSL_TARGET}, WHIZZLER_STRICT=1)...")
    wz_target = RUST_DIR / "target-whizzler-linux"
    if wz_target.exists():
        shutil.rmtree(wz_target)
    wz_env = dict(base_env)
    wz_env["WHIZZLER_STRICT"] = "1"
    wz_env["WHIZZLER_FALLBACK"] = "forbid"
    wz_env["CARGO_TARGET_DIR"] = str(wz_target)
    t0 = time.perf_counter()
    run_cmd(
        [
            str(WHIZZLER_BIN),
            "build",
            "--codegen",
            "whizzler-v2",
            "--uncached",
            "--release",
            "--target",
            MUSL_TARGET,
        ],
        RUST_DIR,
        env=wz_env,
    )
    wz_build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    wz_bin_path = wz_target / MUSL_TARGET / "release" / "maze_solver_whizzler"
    wz_size_kb = round(wz_bin_path.stat().st_size / 1024.0, 1)
    print(f"  Whizzler v2   : {wz_build_ms:7.1f} ms  ({wz_size_kb:6.1f} KB)")

    # 2. Rattle (precompiled Linux x86-64 static-pie ELF from identical bfs_race source)
    if not RATTLE_BIN.is_file():
        raise FileNotFoundError(f"Precompiled Rattle ELF not found at {RATTLE_BIN}")
    rt_size_kb = round(RATTLE_BIN.stat().st_size / 1024.0, 1)
    print(f"  Rattle        : precompiled ELF ({rt_size_kb:6.1f} KB)")

    # 3. Blood 0.0.20 (linux-x64 cross-compiled from native macOS Blood + linked via rust:bookworm)
    print("Building Blood 0.0.20 (linux-x64, --release --opt 3)...")
    blood_target_dir = BLOOD_DIR / "target-linux-x64"
    blood_target_dir.mkdir(parents=True, exist_ok=True)
    blood_bin_path = blood_target_dir / "maze_solver_blood"
    if blood_bin_path.exists():
        blood_bin_path.unlink()
    blood_env = dict(base_env)
    blood_env["BLOOD_CC"] = str(BLOOD_LINUX_CC)
    run_cmd([str(BLOOD_BIN), "check"], BLOOD_DIR, env=blood_env)
    t0 = time.perf_counter()
    run_cmd(
        [
            str(BLOOD_BIN),
            "build",
            "--release",
            "--opt",
            "3",
            "--target",
            "linux-x64",
            "-o",
            str(blood_bin_path),
        ],
        BLOOD_DIR,
        env=blood_env,
    )
    bl_build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    bl_size_kb = round(blood_bin_path.stat().st_size / 1024.0, 1)
    print(f"  Blood         : {bl_build_ms:7.1f} ms  ({bl_size_kb:6.1f} KB)")

    # 4. Rust + Forge v0.2.3 (x86_64-unknown-linux-musl)
    print(f"Building Rust + Forge ({MUSL_TARGET}, FORGE_NO_LLVM_FALLBACK=1)...")
    fg_target = RUST_DIR / "target-forge-linux"
    if fg_target.exists():
        shutil.rmtree(fg_target)
    forge_root = forge_bin.resolve().parent.parent
    backend_candidates = [
        forge_root / "backend" / NIGHTLY / "librustc_codegen_forge.dylib",
        forge_root / "backend" / "librustc_codegen_forge.dylib",
    ]
    forge_backend = next((p for p in backend_candidates if p.is_file()), None)
    if forge_backend is None:
        raise FileNotFoundError(f"Forge backend dylib not found under {forge_root / 'backend'}")

    with tempfile.TemporaryDirectory(prefix="forge-home-") as fhome_str:
        fhome = Path(fhome_str)
        if (forge_root / "manifest.json").is_file():
            (fhome / "manifest.json").symlink_to(forge_root / "manifest.json")
        if (forge_root / "backend").is_dir():
            (fhome / "backend").symlink_to(forge_root / "backend")
        fg_env = dict(base_env)
        fg_env["FORGE_HOME"] = str(fhome)
        fg_env["FORGE_BACKEND"] = str(forge_backend)
        fg_env["FORGE_NO_LLVM_FALLBACK"] = "1"
        fg_env["FORGE_SCHEDULER"] = "0"
        fg_env["RUSTUP_TOOLCHAIN"] = NIGHTLY
        fg_env["CARGO_TARGET_DIR"] = str(fg_target)
        t0 = time.perf_counter()
        run_cmd(
            [str(forge_bin), "build", "--no-store", "--release", "--target", MUSL_TARGET],
            RUST_DIR,
            env=fg_env,
        )
        fg_build_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    fg_bin_path = fg_target / MUSL_TARGET / "release" / "maze_solver_whizzler"
    fg_size_kb = round(fg_bin_path.stat().st_size / 1024.0, 1)
    print(f"  Forge         : {fg_build_ms:7.1f} ms  ({fg_size_kb:6.1f} KB)")

    # 5. Rust + Cargo (LLVM) (x86_64-unknown-linux-musl)
    print(f"Building Rust + Cargo LLVM ({MUSL_TARGET})...")
    llvm_target = RUST_DIR / "target-llvm-linux"
    if llvm_target.exists():
        shutil.rmtree(llvm_target)
    llvm_env = dict(base_env)
    llvm_env["RUSTUP_TOOLCHAIN"] = NIGHTLY
    llvm_env["CARGO_TARGET_DIR"] = str(llvm_target)
    t0 = time.perf_counter()
    run_cmd([cargo_bin, "build", "--release", "--target", MUSL_TARGET], RUST_DIR, env=llvm_env)
    llvm_build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    llvm_bin_path = llvm_target / MUSL_TARGET / "release" / "maze_solver_whizzler"
    llvm_size_kb = round(llvm_bin_path.stat().st_size / 1024.0, 1)
    print(f"  Cargo (LLVM)  : {llvm_build_ms:7.1f} ms  ({llvm_size_kb:6.1f} KB)")

    forge_short_ver = versions["forge"].split()[1] if len(versions["forge"].split()) > 1 else "v0.2.3"
    blood_short_ver = versions["blood"].split()[1] if len(versions["blood"].split()) > 1 else "0.0.20"

    return {
        "whizzler": {
            "name": "Whizzler v2",
            "short_name": "Whizzler",
            "subtitle": "Rust · x86-64 musl",
            "compiler_flags": f"whizzler build --codegen whizzler-v2 --release --target {MUSL_TARGET}",
            "binary": str(wz_bin_path),
            "build_ms": wz_build_ms,
            "binary_size_kb": wz_size_kb,
        },
        "rattle": {
            "name": "Rattle",
            "short_name": "Rattle",
            "subtitle": "Rattle · x86-64 ELF",
            "compiler_flags": "rattle -O3 (static-pie x86-64 ELF)",
            "binary": str(RATTLE_BIN),
            "build_ms": None,
            "binary_size_kb": rt_size_kb,
        },
        "blood": {
            "name": f"Blood {blood_short_ver}",
            "short_name": "Blood",
            "subtitle": "Blood · x86-64 Linux",
            "compiler_flags": "blood build --release --opt 3 --target linux-x64",
            "binary": str(blood_bin_path),
            "build_ms": bl_build_ms,
            "binary_size_kb": bl_size_kb,
        },
        "forge": {
            "name": f"Forge {forge_short_ver}",
            "short_name": "Forge",
            "subtitle": "Rust · x86-64 musl",
            "compiler_flags": f"forge build --no-store --release --target {MUSL_TARGET}",
            "binary": str(fg_bin_path),
            "build_ms": fg_build_ms,
            "binary_size_kb": fg_size_kb,
        },
        "cargo_llvm": {
            "name": "Cargo (LLVM)",
            "short_name": "Cargo",
            "subtitle": "Rust · x86-64 musl",
            "compiler_flags": f"cargo build --release --target {MUSL_TARGET}",
            "binary": str(llvm_bin_path),
            "build_ms": llvm_build_ms,
            "binary_size_kb": llvm_size_kb,
        },
    }


def parse_solver_output(stdout: str, expected_repeats: int) -> dict:
    """Parse both our `result <total> <ns>` / `path 0 1 ...` format and
    Rattle's `<total> <secs> <nanos>` / `path [0, 1, ...]` format into a single canonical SHA-256."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"Solver output too short ({len(lines)} lines)")

    stats_line = lines[-1]
    path_line = lines[-2]
    visit_lines = lines[:-2]

    # Parse path line (handles both `path [0, 1, 2]` and `path 0 1 2`)
    if path_line.startswith("path ["):
        inner = path_line[len("path [") :].rstrip("]")
        path = [int(x.strip()) for x in inner.split(",") if x.strip()]
    elif path_line.startswith("path "):
        path = [int(x) for x in path_line.split()[1:]]
    else:
        raise ValueError(f"Unexpected path line: {path_line!r}")

    # Parse stats line (`result <total> <ns>` OR `<total> <secs> <nanos>`)
    parts = stats_line.split()
    if parts[0] == "result" and len(parts) == 3:
        total = int(parts[1])
        elapsed_ns = int(parts[2])
    elif len(parts) == 3:
        total = int(parts[0])
        elapsed_ns = int(parts[1]) * 1_000_000_000 + int(parts[2])
    else:
        raise ValueError(f"Unexpected timing line: {stats_line!r}")

    if total != len(path) * expected_repeats:
        raise ValueError(f"Total mismatch: got {total}, expected {len(path) * expected_repeats}")

    trace: list[list[int]] = []
    canonical_lines: list[str] = []
    for vl in visit_lines:
        a, b = vl.split()
        trace.append([int(a), int(b)])
        canonical_lines.append(f"{a} {b}")
    canonical_lines.append("path " + " ".join(str(x) for x in path))

    sha = hashlib.sha256("\n".join(canonical_lines).encode("utf-8")).hexdigest()
    return {
        "trace": trace,
        "path": path,
        "total": total,
        "elapsed_ns": elapsed_ns,
        "trace_sha256": sha,
    }


def benchmark_preset_docker(preset: dict, engines: dict[str, dict]) -> dict:
    maze_path = ROOT / preset["txt_file"]
    repeats = preset["repeats"]
    total_rounds = WARMUP_RUNS + MEASURED_RUNS

    print(
        f"\nBenchmarking {preset['id']} in linux/amd64 pinned core 0 "
        f"({preset['count']} cells, {repeats} repeats x {MEASURED_RUNS} measured + {WARMUP_RUNS} warmup)..."
    )

    with tempfile.TemporaryDirectory(prefix="bfs5-docker-") as td_str:
        td = Path(td_str)
        bins_dir = td / "bins"
        data_dir = td / "data"
        bins_dir.mkdir()
        data_dir.mkdir()

        for key in ENGINE_ORDER:
            dst = bins_dir / key
            shutil.copy2(engines[key]["binary"], dst)
            dst.chmod(0o755)
        shutil.copy2(maze_path, data_dir / "maze.txt")

        # Interleaved Latin-square shell driver inside the single container
        sh_lines = ["set -e"]
        for r in range(total_rounds):
            shift = r % len(ENGINE_ORDER)
            order = ENGINE_ORDER[shift:] + ENGINE_ORDER[:shift]
            for key in order:
                sh_lines.append(f'printf "===RUN {r} {key}===\\n"')
                sh_lines.append(f"taskset -c 0 /bins/{key} < /data/maze.txt")
        (data_dir / "run.sh").write_text("\n".join(sh_lines) + "\n", encoding="utf-8")

        cmd = [
            "docker",
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "-v",
            f"{bins_dir}:/bins:ro",
            "-v",
            f"{data_dir}:/data:ro",
            DOCKER_IMAGE,
            "sh",
            "/data/run.sh",
        ]
        raw = run_cmd(cmd, ROOT).stdout.replace("\r\n", "\n")

    chunks = re.split(r"^===RUN (\d+) ([a-zA-Z0-9_]+)===\n", raw, flags=re.MULTILINE)
    if len(chunks) < 4:
        raise RuntimeError(f"Failed to parse Docker output:\n{raw[:800]}")

    all_samples: dict[str, list[int]] = {k: [] for k in ENGINE_ORDER}
    refs: dict[str, dict | None] = {k: None for k in ENGINE_ORDER}

    for i in range(1, len(chunks), 3):
        key = chunks[i + 1]
        body = chunks[i + 2]
        parsed = parse_solver_output(body, repeats)
        all_samples[key].append(parsed["elapsed_ns"])
        if refs[key] is None:
            refs[key] = parsed
        else:
            assert parsed["trace_sha256"] == refs[key]["trace_sha256"]

    master_ref = refs["whizzler"]
    assert master_ref is not None
    for key in ENGINE_ORDER:
        ref = refs[key]
        assert ref is not None
        if ref["trace_sha256"] != master_ref["trace_sha256"]:
            raise RuntimeError(
                f"TRACE MISMATCH on {preset['id']}: whizzler={master_ref['trace_sha256']} vs {key}={ref['trace_sha256']}"
            )

    def summarize(vals_all: list[int]) -> dict:
        vals = vals_all[WARMUP_RUNS:]
        med_ns = statistics.median(vals)
        min_ns = min(vals)
        max_ns = max(vals)
        per_solve_us = med_ns / repeats / 1000.0
        min_per_solve_us = min_ns / repeats / 1000.0
        solves_per_sec = (repeats * 1e9) / med_ns
        return {
            "median_batch_ms": round(med_ns / 1e6, 3),
            "min_batch_ms": round(min_ns / 1e6, 3),
            "max_batch_ms": round(max_ns / 1e6, 3),
            "per_solve_us": round(per_solve_us, 3),
            "min_per_solve_us": round(min_per_solve_us, 3),
            "solves_per_sec": int(round(solves_per_sec)),
            "samples_ms": [round(x / 1e6, 3) for x in vals],
        }

    results = {k: summarize(all_samples[k]) for k in ENGINE_ORDER}
    ranked = sorted(ENGINE_ORDER, key=lambda k: results[k]["per_solve_us"])
    winner = ranked[0]
    runner_up = ranked[1]
    slowest = ranked[-1]

    speedup_vs_second = round(results[runner_up]["per_solve_us"] / results[winner]["per_solve_us"], 3)
    speedup_vs_llvm = round(results["cargo_llvm"]["per_solve_us"] / results[winner]["per_solve_us"], 3)
    speedup_vs_slowest = round(results[slowest]["per_solve_us"] / results[winner]["per_solve_us"], 3)

    print(
        f"  5/5 TRACE VERIFIED (SHA-256: {master_ref['trace_sha256'][:12]}..., "
        f"visited={len(master_ref['trace'])}/{preset['count']}, path={len(master_ref['path'])})"
    )
    for rank_idx, key in enumerate(ranked, 1):
        st = results[key]
        print(
            f"  #{rank_idx} {engines[key]['name']:<16}: {st['per_solve_us']:7.3f} µs/solve  "
            f"({st['median_batch_ms']:7.2f} ms / {repeats} solves, {st['solves_per_sec']:,}/s)"
        )
    print(
        f"  Winner: {engines[winner]['short_name']} "
        f"({speedup_vs_llvm:.2f}x vs Cargo LLVM, {speedup_vs_slowest:.2f}x vs {engines[slowest]['short_name']})"
    )

    return {
        "id": preset["id"],
        "label": preset["label"],
        "width": preset["width"],
        "height": preset["height"],
        "count": preset["count"],
        "start": preset["start"],
        "goal": preset["goal"],
        "repeats": repeats,
        "open_masks": preset["open_masks"],
        "visited_count": len(master_ref["trace"]),
        "path_length": len(master_ref["path"]),
        "trace_sha256": master_ref["trace_sha256"],
        "trace_verified_identical": True,
        "trace": master_ref["trace"],
        "path": master_ref["path"],
        "ranking": list(ranked),
        "winner": winner,
        "speedup_vs_second": speedup_vs_second,
        "speedup_vs_llvm": speedup_vs_llvm,
        "speedup_vs_slowest": speedup_vs_slowest,
        "results": results,
    }


def main() -> None:
    manifest_path = MAZES_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Run scripts/generate_mazes.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    forge_bin = find_forge_bin()
    cargo_bin = find_rustup_cargo(NIGHTLY)
    versions = get_versions(forge_bin, cargo_bin)
    engines = build_engines(forge_bin, cargo_bin, versions)

    presets_out = [benchmark_preset_docker(preset, engines) for preset in manifest]

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": versions,
        "methodology": {
            "algorithm": "Breadth-First Search (BFS) over identical flat adjacency graph with VecDeque frontier",
            "platform": "Linux x86-64 (pinned core 0 inside rust:bookworm container)",
            "warmup_runs": WARMUP_RUNS,
            "measured_runs": MEASURED_RUNS,
            "interleaved": True,
            "trace_verification": "SHA-256 of complete exploration order + shortest path (5/5 binaries)",
        },
        "engine_order": list(ENGINE_ORDER),
        "engines": {
            k: {
                "name": engines[k]["name"],
                "short_name": engines[k]["short_name"],
                "subtitle": engines[k]["subtitle"],
                "compiler_flags": engines[k]["compiler_flags"],
                "build_ms": engines[k]["build_ms"],
                "binary_size_kb": engines[k]["binary_size_kb"],
            }
            for k in ENGINE_ORDER
        },
        "default_preset": "31x31",
        "presets": presets_out,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"\nWrote 5-engine real benchmark + trace dataset to {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
