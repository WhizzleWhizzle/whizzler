#!/usr/bin/env python3
"""Track B runtime race harness: BFS Maze Solving & Levenshtein Distance.

Compiles, verifies byte-for-byte output/trace parity, benchmarks via interleaved
rounds (discarding warmup runs), and exports animation-ready visualizer traces
for Apple Silicon macOS ARM64 and Docker linux/amd64 (pinned core via taskset).

Workloads:
  1. bfs_maze:    250,000 BFS solves on a 9x11 maze (99 cells, 98 explored,
                  31-cell shortest path) using vendored bench/workloads/bfs_race.rs.
  2. levenshtein: bddicken/languages (pinned commit 48fce55eef1aab3d88cbc969ae0824d6fca31fcc)
                  across 7,656 word pairs.

Outputs:
  - <out>/track_b.json         (schema: whizzler.bench.track_b/1)
  - <out>/runtime_summary.tsv  (tabular summary across workloads, platforms, tools)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))
import hw_metrics  # noqa: E402

SCHEMA_VERSION = "whizzler.bench.track_b/1"
NIGHTLY = "1.101.0"
MUSL_TARGET = "x86_64-unknown-linux-musl"

LEV_REPO_URL = "https://github.com/bddicken/languages.git"
LEV_COMMIT = "48fce55eef1aab3d88cbc969ae0824d6fca31fcc"
LEV_EXPECTED_OUTPUT = "times: 7656\nmin_distance: 7"

ROOT = Path(__file__).resolve().parents[1]
WORKLOADS_DIR = ROOT / "bench" / "workloads"
DEFAULT_BFS_SRC = WORKLOADS_DIR / "bfs_race.rs"
DEFAULT_BFS_MAZE = WORKLOADS_DIR / "bfs_maze.txt"
DEFAULT_RATTLE_BIN = Path(
    "/Users/yuthikasagarage/.gemini/antigravity-cli/brain/"
    "844bdba7-d688-4d65-bfcd-580c6b0c3d53/scratch/rattle_test/bin/rattle"
)
DEFAULT_OUT_DIR = ROOT / "bench" / "out" / "multi_tool"
DEFAULT_DOCKER_IMAGE = "debian:bookworm-slim"

WHIZZLER_CLI = ROOT / "target" / "release" / "whizzler"
V2_RELEASE = ROOT / "v2" / "crates" / "wz-mir" / "target" / "release"
BACKEND_NAME = (
    f"librustc_codegen_whizzler_v2.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
DAEMON_NAME = "whizzlerd-v2"

FORGE_V023_BIN = Path("/tmp/wz-bench-tools/forge-0.2.3-mac/bin/forge")
FORGE_FALLBACK_BIN = Path.home() / ".forge" / "bin" / "forge"
FORGE_MIN_VERSION = (0, 2, 3)
FORGE_BACKEND_LIB = f"librustc_codegen_forge.{'dylib' if sys.platform == 'darwin' else 'so'}"

BIT_N, BIT_E, BIT_S, BIT_W = 1, 2, 4, 8


# ---------------------------------------------------------------------------
# Environment & system helpers
# ---------------------------------------------------------------------------


def detect_toolchain_bin() -> Path:
    rustc = subprocess.check_output(
        ["rustup", "which", "--toolchain", NIGHTLY, "rustc"], text=True
    ).strip()
    return Path(rustc).parent


def make_clean_env(toolchain_bin: Path, tmp_dir: Path) -> dict[str, str]:
    """Build a sanitized environment free of wrappers, kache shims, or leaked tool vars."""
    keep = ("RUSTUP_HOME", "CARGO_HOME", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM")
    blocked_prefixes = (
        "WHIZZLER",
        "__WHIZZLER",
        "CARGO_",
        "RUST",
        "KACHE_",
        "SCCACHE",
        "FORGE",
        "CCACHE",
        "SDKROOT",
    )
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in keep or not k.startswith(blocked_prefixes):
            env[k] = v

    # Strip any kache/sccache shim directories from PATH and put nightly toolchain first.
    raw_path = [
        p
        for p in env.get("PATH", "").split(os.pathsep)
        if p and "kache" not in p.lower() and "sccache" not in p.lower()
    ]
    preferred = [str(toolchain_bin), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    seen: set[str] = set()
    clean_path: list[str] = []
    for p in preferred + raw_path:
        if p not in seen and Path(p).exists():
            seen.add(p)
            clean_path.append(p)
    env["PATH"] = os.pathsep.join(clean_path)

    env["RUSTC_WRAPPER"] = ""
    env["CARGO_BUILD_RUSTC_WRAPPER"] = ""
    env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER"] = "rust-lld"

    scratch = tmp_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(scratch)

    if sys.platform == "darwin" and "DOCKER_HOST" not in env:
        colima_candidates = [Path.home() / ".colima" / "default" / "docker.sock"]
        try:
            import pwd
            real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
            if real_home != Path.home():
                colima_candidates.append(real_home / ".colima" / "default" / "docker.sock")
        except Exception:
            pass
        for sock in colima_candidates:
            if sock.exists():
                env["DOCKER_HOST"] = f"unix://{sock}"
                break

    if sys.platform == "darwin":
        try:
            dev_dir = subprocess.check_output(
                ["xcode-select", "-p"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            xcode_sdk = Path(dev_dir) / "Platforms" / "MacOSX.platform" / "Developer" / "SDKs" / "MacOSX.sdk"
            if xcode_sdk.is_dir():
                env["SDKROOT"] = str(xcode_sdk)
        except Exception:
            pass
    return env


def run_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    *,
    input_bytes: bytes | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        input=input_bytes,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        out = proc.stdout.decode("utf-8", errors="replace")[-2000:]
        err = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        )
    return proc


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def file_size_kb(path: Path) -> float:
    return round(path.stat().st_size / 1024.0, 1)


def collect_machine_info(docker_image: str, env: dict[str, str]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cores": os.cpu_count(),
        "docker_image": docker_image,
    }
    if sys.platform == "darwin":
        try:
            info["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, env=env
            ).strip()
        except Exception:
            info["cpu"] = platform.processor()
        try:
            mem_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, env=env).strip()
            )
            info["ram_gb"] = round(mem_bytes / (1024**3), 1)
        except Exception:
            pass
    else:
        info["cpu"] = platform.processor()

    if shutil.which("docker", path=env["PATH"]):
        try:
            ver = subprocess.check_output(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                text=True,
                stderr=subprocess.DEVNULL,
                env=env,
                timeout=5,
            ).strip()
            if ver:
                info["docker_version"] = ver
        except Exception:
            info["docker_version"] = "unavailable"
    else:
        info["docker_version"] = "not_installed"
    return info


def docker_ready(docker_image: str, env: dict[str, str]) -> tuple[bool, str]:
    docker = shutil.which("docker", path=env["PATH"])
    if not docker:
        return False, "docker CLI not found in PATH"
    try:
        proc = subprocess.run(
            [docker, "image", "inspect", docker_image],
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        return False, "docker daemon did not respond within 5s"
    if proc.returncode != 0:
        return False, f"docker image '{docker_image}' not available locally ({proc.stderr.strip()})"
    return True, "ok"


def docker_platform_args(docker_image: str, env: dict[str, str]) -> list[str]:
    """Use `--platform linux/amd64` unless the local image is already native arm64 (e.g. Colima)."""
    docker = shutil.which("docker", path=env["PATH"])
    if not docker:
        return ["--platform", "linux/amd64"]
    try:
        arch = subprocess.check_output(
            [docker, "image", "inspect", docker_image, "--format", "{{.Architecture}}"],
            env=env,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if arch and arch != "amd64":
            return []
    except Exception:
        pass
    return ["--platform", "linux/amd64"]


def detect_tool_versions(
    base_env: dict[str, str],
    wz_bin: Path | None,
    rattle_bin: Path | None,
    forge_bin: Path | None,
) -> dict[str, str]:
    tools: dict[str, str] = {}

    if wz_bin and wz_bin.is_file():
        p = subprocess.run([str(wz_bin), "--version"], env=base_env, capture_output=True, text=True)
        tools["whizzler_v2"] = (
            p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else "whizzler-v2"
        )
    else:
        tools["whizzler_v2"] = "unavailable"

    if rattle_bin and rattle_bin.is_file():
        digest = sha256_file(rattle_bin)[:12]
        tools["rattle"] = f"precompiled x86_64-linux static-pie ELF (sha256:{digest})"
    else:
        tools["rattle"] = "unavailable"

    if forge_bin and forge_bin.is_file():
        p = subprocess.run(
            [str(forge_bin), "--forge-version"], env=base_env, capture_output=True, text=True
        )
        tools["forge"] = (
            p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else "forge"
        )
    else:
        tools["forge"] = "unavailable"

    p_rustc = subprocess.run(["rustc", "--version"], env=base_env, capture_output=True, text=True)
    tools["cargo_llvm"] = (
        p_rustc.stdout.strip() if p_rustc.returncode == 0 else f"rustc {NIGHTLY}"
    )

    clang = shutil.which("clang", path=base_env["PATH"])
    if clang:
        p_c = subprocess.run([clang, "--version"], env=base_env, capture_output=True, text=True)
        if p_c.returncode == 0 and p_c.stdout.strip():
            tools["clang_c"] = p_c.stdout.strip().splitlines()[0]
    return tools


# ---------------------------------------------------------------------------
# Tool deployment & compilation helpers
# ---------------------------------------------------------------------------


def deploy_whizzler(td: Path, base_env: dict[str, str]) -> tuple[Path | None, dict[str, str], str]:
    plugin = V2_RELEASE / BACKEND_NAME
    if not WHIZZLER_CLI.is_file():
        return None, {}, f"whizzler CLI not found at {WHIZZLER_CLI}"
    if not plugin.is_file():
        return None, {}, f"whizzler v2 plugin not found at {plugin}"

    whome = td / "whizzler-home"
    env_wz = dict(
        base_env,
        WHIZZLER_HOME=str(whome),
        WHIZZLER_POOL_OFF="1",
        WHIZZLER_STRICT="1",
        WHIZZLER_EXPLAIN="1",
    )
    cmd = [str(WHIZZLER_CLI), "kit", "deploy", "--plugin", str(plugin)]
    daemon = V2_RELEASE / DAEMON_NAME
    if daemon.is_file():
        cmd.extend(["--whizzlerd", str(daemon)])
    run_cmd(cmd, td, env_wz)
    wz_bin = whome / "bin" / "whizzler"
    if not wz_bin.is_file():
        return None, {}, f"deployed whizzler binary missing at {wz_bin}"
    return wz_bin, env_wz, "ok"


def parse_forge_version(forge_bin: Path, env: dict[str, str]) -> tuple[tuple[int, int, int] | None, str]:
    proc = subprocess.run(
        [str(forge_bin), "--forge-version"], env=env, capture_output=True, text=True
    )
    first_line = proc.stdout.strip().splitlines()[0] if proc.returncode == 0 and proc.stdout.strip() else ""
    m = re.search(r"\bv?(\d+)\.(\d+)\.(\d+)\b", first_line)
    if not m:
        return None, first_line
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))), first_line


def make_forge_env(
    td: Path, base_env: dict[str, str], forge_bin: Path | None
) -> tuple[Path | None, dict[str, str], str]:
    if not forge_bin or not forge_bin.is_file():
        return None, {}, f"forge CLI not found at {forge_bin}"
    forge_root = forge_bin.resolve().parent.parent
    backend_candidates = [
        forge_root / "backend" / NIGHTLY / FORGE_BACKEND_LIB,
        forge_root / "backend" / FORGE_BACKEND_LIB,
    ]
    backend_path = next((p for p in backend_candidates if p.is_file()), None)
    if backend_path is None:
        return None, {}, f"forge {NIGHTLY} backend not found under {forge_root / 'backend'}"
    fhome = td / "forge-home"
    fhome.mkdir(parents=True, exist_ok=True)
    # Mirror manifest.json and backend/ read-only links into isolated FORGE_HOME so both
    # FORGE_BACKEND and FORGE_HOME-relative lookups resolve cleanly to the selected tarball.
    manifest_src = forge_root / "manifest.json"
    if manifest_src.is_file() and not (fhome / "manifest.json").exists():
        (fhome / "manifest.json").symlink_to(manifest_src)
    backend_dir_src = forge_root / "backend"
    if backend_dir_src.is_dir() and not (fhome / "backend").exists():
        (fhome / "backend").symlink_to(backend_dir_src)
    env_f = dict(
        base_env,
        FORGE_HOME=str(fhome),
        FORGE_BACKEND=str(backend_path),
        FORGE_NO_LLVM_FALLBACK="1",
        FORGE_SCHEDULER="0",
    )
    return forge_bin, env_f, "ok"


def build_cargo_binary(
    tool: str,
    manifest_path: Path,
    bin_name: str,
    target_triple: str | None,
    target_dir: Path,
    base_env: dict[str, str],
    wz_bin: Path | None,
    wz_env: dict[str, str],
    forge_bin: Path | None,
    forge_env: dict[str, str],
    cwd: Path,
) -> tuple[Path | None, float | None, str]:
    """Compile a Rust binary with whizzler_v2, forge, or cargo_llvm."""
    extra = ["--target", target_triple] if target_triple else []
    if tool == "cargo_llvm":
        cmd = [
            "cargo",
            "build",
            "--release",
            "--manifest-path",
            str(manifest_path),
            "--bin",
            bin_name,
            "--quiet",
            *extra,
        ]
        env = dict(base_env, CARGO_TARGET_DIR=str(target_dir))
    elif tool == "whizzler_v2":
        if not wz_bin:
            return None, None, "whizzler_v2 unavailable"
        cmd = [
            str(wz_bin),
            "build",
            "--codegen",
            "whizzler-v2",
            "--uncached",
            "--release",
            "--manifest-path",
            str(manifest_path),
            "--bin",
            bin_name,
            *extra,
        ]
        env = dict(wz_env, CARGO_TARGET_DIR=str(target_dir))
    elif tool == "forge":
        if not forge_bin:
            return None, None, "forge unavailable"
        cmd = [
            str(forge_bin),
            "build",
            "--no-store",
            "--release",
            "--manifest-path",
            str(manifest_path),
            "--bin",
            bin_name,
            "--quiet",
            *extra,
        ]
        env = dict(forge_env, CARGO_TARGET_DIR=str(target_dir))
    else:
        return None, None, f"unknown Rust tool {tool}"

    t0 = time.perf_counter()
    proc = run_cmd(cmd, cwd, env, check=False)
    build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    stdout_text = proc.stdout.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        err = stderr_text.strip()
        tail = err.splitlines()[-6:] if err else ["no stderr"]
        return None, build_ms, f"build failed (rc={proc.returncode}): {' | '.join(tail)}"

    if tool == "whizzler_v2":
        combined = stderr_text + "\n" + stdout_text
        if "LLVM fallback" in combined:
            lines = [l for l in combined.splitlines() if "LLVM fallback" in l]
            return None, build_ms, f"whizzler_v2 fell back to LLVM: {' | '.join(lines[:4])}"
        if "whizzler-v2" not in stderr_text:
            return (
                None,
                build_ms,
                "whizzler_v2 build did not emit expected WHIZZLER_EXPLAIN routing confirmation for whizzler-v2",
            )

    if target_triple:
        out_bin = target_dir / target_triple / "release" / bin_name
    else:
        out_bin = target_dir / "release" / bin_name
    if not out_bin.is_file():
        return None, build_ms, f"expected binary not found at {out_bin}"
    return out_bin, build_ms, "ok"


# ---------------------------------------------------------------------------
# BFS Maze workload: parsing, visualization payload, and benchmarking
# ---------------------------------------------------------------------------


def parse_bfs_maze_input(maze_path: Path) -> dict[str, Any]:
    lines = [l.strip() for l in maze_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    count, start, goal, repeats = map(int, lines[0].split())
    edges: list[list[int]] = []
    for line in lines[1 : 1 + count]:
        parts = list(map(int, line.split()))
        deg = parts[0]
        nbrs = parts[1 : 1 + deg]
        edges.append(nbrs)

    # Infer exact orthogonal grid dimensions from edge offsets (for race.txt: 9 rows x 11 cols).
    diffs = sorted({abs(u - v) for u, row in enumerate(edges) for v in row if u != v})
    cols = max(diffs) if diffs else int(round(count**0.5))
    rows = (count + cols - 1) // cols

    # Build open-passage 4-bit mask per cell (1=N, 2=E, 4=S, 8=W) and 2R+1 x 2C+1 wall tile grid.
    grid: list[list[int]] = [[0 for _ in range(cols)] for _ in range(rows)]
    wall_grid: list[list[int]] = [[1 for _ in range(2 * cols + 1)] for _ in range(2 * rows + 1)]
    for u, nbrs in enumerate(edges):
        r, c = divmod(u, cols)
        wall_grid[2 * r + 1][2 * c + 1] = 0
        mask = 0
        for v in nbrs:
            vr, vc = divmod(v, cols)
            if vr == r - 1 and vc == c:
                mask |= BIT_N
                wall_grid[2 * r][2 * c + 1] = 0
            elif vr == r and vc == c + 1:
                mask |= BIT_E
                wall_grid[2 * r + 1][2 * c + 2] = 0
            elif vr == r + 1 and vc == c:
                mask |= BIT_S
                wall_grid[2 * r + 2][2 * c + 1] = 0
            elif vr == r and vc == c - 1:
                mask |= BIT_W
                wall_grid[2 * r + 1][2 * c] = 0
        grid[r][c] = mask

    return {
        "rows": rows,
        "cols": cols,
        "cell_count": count,
        "start_node": start,
        "goal_node": goal,
        "start": list(divmod(start, cols)),
        "goal": list(divmod(goal, cols)),
        "repeats": repeats,
        "edges": edges,
        "grid": grid,
        "wall_grid": wall_grid,
    }


def parse_bfs_stdout(stdout_text: str, expected_repeats: int) -> dict[str, Any]:
    norm = stdout_text.replace("\r\n", "\n").strip()
    lines = norm.splitlines()
    if len(lines) < 3:
        raise ValueError(f"BFS output too short ({len(lines)} lines)")

    stats_line = lines[-1]
    trace_lines = lines[:-1]
    path_line = trace_lines[-1]
    visit_lines = trace_lines[:-1]

    m_path = re.fullmatch(r"path \[([0-9,\s]+)\]", path_line.strip())
    if not m_path:
        raise ValueError(f"Unexpected BFS path line: {path_line!r}")
    path_nodes = [int(tok.strip()) for tok in m_path.group(1).split(",") if tok.strip()]

    stats_parts = stats_line.split()
    if len(stats_parts) != 3:
        raise ValueError(f"Unexpected BFS timing line: {stats_line!r}")
    total, secs, nanos = map(int, stats_parts)
    expected_total = len(path_nodes) * expected_repeats
    if total != expected_total:
        raise ValueError(f"BFS total mismatch: got {total}, expected {expected_total}")

    visits: list[tuple[int, int]] = []
    for vl in visit_lines:
        u_s, p_s = vl.split()
        visits.append((int(u_s), int(p_s)))

    trace_canonical = "\n".join(trace_lines) + "\n"
    return {
        "elapsed_ms": secs * 1000.0 + nanos / 1_000_000.0,
        "total": total,
        "path_nodes": path_nodes,
        "visits": visits,
        "trace_sha256": sha256_text(trace_canonical),
    }


def build_bfs_visualizer(maze: dict[str, Any], parsed_trace: dict[str, Any]) -> dict[str, Any]:
    cols = maze["cols"]
    visits: list[tuple[int, int]] = parsed_trace["visits"]
    depths: dict[int, int] = {}
    waves_map: dict[int, list[list[int]]] = {}
    visit_order: list[dict[str, Any]] = []

    for u, parent in visits:
        depth = 0 if u == parent else depths[parent] + 1
        depths[u] = depth
        cell = list(divmod(u, cols))
        pcell = list(divmod(parent, cols))
        waves_map.setdefault(depth, []).append(cell)
        visit_order.append({"node": u, "cell": cell, "parent": pcell, "depth": depth})

    frontier_steps = [waves_map[d] for d in sorted(waves_map)]
    path_cells = [list(divmod(u, cols)) for u in parsed_trace["path_nodes"]]

    return {
        "rows": maze["rows"],
        "cols": maze["cols"],
        "cell_count": maze["cell_count"],
        "visited_count": len(visits),
        "path_length": len(path_cells),
        "repeats": maze["repeats"],
        "grid_bitmask": {"N": BIT_N, "E": BIT_E, "S": BIT_S, "W": BIT_W},
        "grid": maze["grid"],
        "wall_grid": maze["wall_grid"],
        "start": maze["start"],
        "goal": maze["goal"],
        "frontier_steps": frontier_steps,
        "visit_order": visit_order,
        "path": path_cells,
        "trace_sha256": parsed_trace["trace_sha256"],
    }


def summarize_runs(
    measured_ms: list[float],
    warmup_ms: list[float],
    binary_size_kb: float,
    build_ms: float | None,
    extra: dict[str, Any],
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "status": "ok",
        "median_ms": round(statistics.median(measured_ms), 2),
        "min_ms": round(min(measured_ms), 2),
        "mean_ms": round(statistics.mean(measured_ms), 2),
        "stdev_ms": round(statistics.stdev(measured_ms), 2) if len(measured_ms) > 1 else 0.0,
        "runs_ms": [round(x, 2) for x in measured_ms],
        "warmup_ms": [round(x, 2) for x in warmup_ms],
        "binary_size_kb": binary_size_kb,
    }
    if build_ms is not None:
        res["build_ms"] = build_ms
    res.update(extra)
    return res


def attach_vs_llvm(contenders: dict[str, dict[str, Any]]) -> None:
    llvm = contenders.get("cargo_llvm")
    if not llvm or llvm.get("status") != "ok" or not llvm.get("median_ms"):
        return
    llvm_med = float(llvm["median_ms"])
    for name, entry in contenders.items():
        if entry.get("status") == "ok" and entry.get("median_ms"):
            entry["vs_llvm"] = round(llvm_med / float(entry["median_ms"]), 3)


def bench_bfs_native_macos(
    binaries: dict[str, tuple[Path, float | None]],
    maze_bytes: bytes,
    repeats: int,
    total_runs: int,
    warmup_runs: int,
    env: dict[str, str],
    hw_runs: int = hw_metrics.DEFAULT_HW_RUNS,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    names = list(binaries.keys())
    all_times: dict[str, list[float]] = {n: [] for n in names}
    traces: dict[str, set[str]] = {n: set() for n in names}
    first_parsed: dict[str, Any] | None = None

    for r in range(total_runs):
        # Interleave contenders each round; rotate starting contender across rounds.
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            bpath, _ = binaries[name]
            proc = run_cmd([str(bpath)], bpath.parent, env, input_bytes=maze_bytes)
            parsed = parse_bfs_stdout(proc.stdout.decode("utf-8"), repeats)
            all_times[name].append(parsed["elapsed_ms"])
            traces[name].add(parsed["trace_sha256"])
            if first_parsed is None:
                first_parsed = parsed

    hw_samples: dict[str, list[hw_metrics.HwSample]] = {n: [] for n in names}
    for r in range(hw_runs):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            bpath, _ = binaries[name]
            out = hw_metrics.measure_subprocess(
                [str(bpath)], cwd=bpath.parent, env=env, input_bytes=maze_bytes
            )
            parsed = parse_bfs_stdout(out.stdout.decode("utf-8"), repeats)
            traces[name].add(parsed["trace_sha256"])
            hw_samples[name].append(out.hw)

    ref_sha = (
        next(iter(traces["cargo_llvm"]))
        if "cargo_llvm" in traces and len(traces["cargo_llvm"]) == 1
        else (first_parsed["trace_sha256"] if first_parsed else "")
    )
    results: dict[str, dict[str, Any]] = {}
    for name in names:
        bpath, build_ms = binaries[name]
        w_ms = all_times[name][:warmup_runs]
        m_ms = all_times[name][warmup_runs:]
        shas = traces[name]
        trace_sha = next(iter(shas)) if len(shas) == 1 else "NON_DETERMINISTIC"
        extra: dict[str, Any] = {
            "trace_sha256": trace_sha,
            "trace_match": len(shas) == 1 and trace_sha == ref_sha,
        }
        if hw_runs > 0:
            extra.update(hw_metrics.summarize_hw_samples(hw_samples[name]))
        results[name] = summarize_runs(
            m_ms,
            w_ms,
            file_size_kb(bpath),
            build_ms,
            extra,
        )
    return results, first_parsed


def bench_bfs_docker_linux(
    binaries: dict[str, tuple[Path, float | None]],
    maze_path: Path,
    repeats: int,
    total_runs: int,
    warmup_runs: int,
    docker_image: str,
    env: dict[str, str],
    td: Path,
    hw_runs: int = hw_metrics.DEFAULT_HW_RUNS,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Run all BFS contenders interleaved inside one pinned linux/amd64 container."""
    stage_bins = td / "docker_bfs_bins"
    stage_data = td / "docker_bfs_data"
    stage_bins.mkdir(parents=True, exist_ok=True)
    stage_data.mkdir(parents=True, exist_ok=True)

    names = list(binaries.keys())
    for name, (bpath, _) in binaries.items():
        dst = stage_bins / name
        shutil.copy2(bpath, dst)
        dst.chmod(0o755)
    shutil.copy2(maze_path, stage_data / "bfs_maze.txt")

    wrap_bin = (
        hw_metrics.build_docker_hw_wrapper(stage_bins / "_wz_hw_wrap", MUSL_TARGET, env)
        if hw_runs > 0
        else None
    )

    # Build a deterministic interleaved POSIX shell driver inside the container.
    lines = ["set -e"]
    for r in range(total_runs):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            lines.append(f'printf "===RUN {r} {name}===\\n"')
            lines.append(f"taskset -c 0 /bins/{name} < /data/bfs_maze.txt")
    if wrap_bin is not None:
        lines.append('printf "===HW_SECTION===\\n"')
        for r in range(hw_runs):
            order = names[r % len(names) :] + names[: r % len(names)]
            for name in order:
                lines.append(
                    f"/bins/_wz_hw_wrap /tmp/hw_out -- taskset -c 0 /bins/{name} "
                    f"< /data/bfs_maze.txt > /dev/null"
                )
                lines.append(f'printf "===HW {r} {name}===\\n"')
                lines.append("cat /tmp/hw_out")
    driver = "\n".join(lines) + "\n"
    (stage_data / "run_bfs.sh").write_text(driver, encoding="utf-8")

    cmd = [
        "docker",
        "run",
        "--rm",
        *docker_platform_args(docker_image, env),
        "-v",
        f"{stage_bins}:/bins:ro",
        "-v",
        f"{stage_data}:/data:ro",
        docker_image,
        "sh",
        "/data/run_bfs.sh",
    ]
    proc = run_cmd(cmd, td, env)
    raw = proc.stdout.decode("utf-8").replace("\r\n", "\n")
    run_raw, _, hw_raw = raw.partition("===HW_SECTION===\n")

    all_times: dict[str, list[float]] = {n: [] for n in names}
    traces: dict[str, set[str]] = {n: set() for n in names}
    first_parsed: dict[str, Any] | None = None

    chunks = re.split(r"^===RUN (\d+) ([a-zA-Z0-9_]+)===\n", run_raw, flags=re.MULTILINE)
    # chunks[0] is leading empty string; then triples (round_idx, name, body)
    if len(chunks) < 4:
        raise RuntimeError(f"Failed to parse Docker BFS output:\n{raw[:1000]}")
    for i in range(1, len(chunks), 3):
        name = chunks[i + 1]
        body = chunks[i + 2]
        parsed = parse_bfs_stdout(body, repeats)
        all_times[name].append(parsed["elapsed_ms"])
        traces[name].add(parsed["trace_sha256"])
        if first_parsed is None:
            first_parsed = parsed

    hw_samples: dict[str, list[hw_metrics.HwSample]] = {n: [] for n in names}
    if hw_raw:
        hw_chunks = re.split(r"^===HW (\d+) ([a-zA-Z0-9_]+)===\n", hw_raw, flags=re.MULTILINE)
        for i in range(1, len(hw_chunks), 3):
            name = hw_chunks[i + 1]
            if name in hw_samples:
                hw_samples[name].append(hw_metrics.parse_kv_metrics(hw_chunks[i + 2]))

    ref_sha = (
        next(iter(traces["cargo_llvm"]))
        if "cargo_llvm" in traces and len(traces["cargo_llvm"]) == 1
        else (first_parsed["trace_sha256"] if first_parsed else "")
    )
    results: dict[str, dict[str, Any]] = {}
    for name in names:
        bpath, build_ms = binaries[name]
        w_ms = all_times[name][:warmup_runs]
        m_ms = all_times[name][warmup_runs:]
        shas = traces[name]
        trace_sha = next(iter(shas)) if len(shas) == 1 else "NON_DETERMINISTIC"
        extra: dict[str, Any] = {
            "trace_sha256": trace_sha,
            "trace_match": len(shas) == 1 and trace_sha == ref_sha,
        }
        if hw_runs > 0:
            extra.update(hw_metrics.summarize_hw_samples(hw_samples[name]))
        results[name] = summarize_runs(
            m_ms,
            w_ms,
            file_size_kb(bpath),
            build_ms,
            extra,
        )
    return results, first_parsed


def run_bfs_workload(
    platforms: list[str],
    total_runs: int,
    warmup_runs: int,
    rattle_bin: Path | None,
    docker_image: str,
    base_env: dict[str, str],
    wz_bin: Path | None,
    wz_env: dict[str, str],
    wz_reason: str,
    forge_bin: Path | None,
    forge_env: dict[str, str],
    forge_reason: str,
    td: Path,
    hw_runs: int = hw_metrics.DEFAULT_HW_RUNS,
) -> dict[str, Any]:
    if not DEFAULT_BFS_SRC.is_file() or not DEFAULT_BFS_MAZE.is_file():
        raise FileNotFoundError(
            f"Vendored BFS workload missing under {WORKLOADS_DIR} "
            f"(expected {DEFAULT_BFS_SRC.name} and {DEFAULT_BFS_MAZE.name})"
        )

    maze_info = parse_bfs_maze_input(DEFAULT_BFS_MAZE)
    maze_bytes = DEFAULT_BFS_MAZE.read_bytes()

    # Stage a clean Cargo package wrapping bench/workloads/bfs_race.rs.
    bfs_pkg = td / "bfs_pkg"
    (bfs_pkg / "src").mkdir(parents=True, exist_ok=True)
    (bfs_pkg / "Cargo.toml").write_text(
        '[workspace]\n\n[package]\nname = "bfs_race"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    shutil.copy2(DEFAULT_BFS_SRC, bfs_pkg / "src" / "main.rs")
    manifest = bfs_pkg / "Cargo.toml"

    platform_results: dict[str, Any] = {}
    verified_trace: dict[str, Any] | None = None
    global_ref_sha: str | None = None

    for plat in platforms:
        if plat == "linux_x86_64":
            print(
                f"\n[bfs_maze / linux_x86_64] Building contenders (runs={total_runs}, warmup={warmup_runs})...",
                flush=True,
            )
            ok_docker, docker_msg = docker_ready(docker_image, base_env)
            if not ok_docker:
                platform_results[plat] = {
                    "pinned_core": 0,
                    "status": "skipped",
                    "reason": docker_msg,
                    "contenders": {},
                }
                continue

            contenders: dict[str, dict[str, Any]] = {}
            built: dict[str, tuple[Path, float | None]] = {}

            for tool in ("whizzler_v2", "forge", "cargo_llvm"):
                if tool == "whizzler_v2" and not wz_bin:
                    contenders[tool] = {"status": "skipped", "reason": wz_reason}
                    continue
                if tool == "forge" and not forge_bin:
                    contenders[tool] = {"status": "skipped", "reason": forge_reason}
                    continue
                bpath, bms, status = build_cargo_binary(
                    tool,
                    manifest,
                    "bfs_race",
                    MUSL_TARGET,
                    td / f"tgt-bfs-linux-{tool}",
                    base_env,
                    wz_bin,
                    wz_env,
                    forge_bin,
                    forge_env,
                    td,
                )
                if bpath is None:
                    contenders[tool] = {"status": "error", "reason": status, "build_ms": bms}
                    print(f"  {tool:<14} ERROR: {status}", flush=True)
                else:
                    built[tool] = (bpath, bms)

            if rattle_bin and rattle_bin.is_file():
                built["rattle"] = (rattle_bin, None)
            else:
                contenders["rattle"] = {
                    "status": "skipped",
                    "reason": f"rattle binary not found at {rattle_bin}",
                }

            # Order contenders consistently: whizzler_v2, rattle, forge, cargo_llvm
            ordered_built = {
                k: built[k]
                for k in ("whizzler_v2", "rattle", "forge", "cargo_llvm")
                if k in built
            }
            if ordered_built:
                bench_res, parsed = bench_bfs_docker_linux(
                    ordered_built,
                    DEFAULT_BFS_MAZE,
                    maze_info["repeats"],
                    total_runs,
                    warmup_runs,
                    docker_image,
                    base_env,
                    td,
                    hw_runs=hw_runs,
                )
                contenders.update(bench_res)
                if verified_trace is None and parsed is not None:
                    verified_trace = parsed
                attach_vs_llvm(contenders)
                hw_metrics.attach_hw_vs_llvm(contenders)
                for k in ("whizzler_v2", "rattle", "forge", "cargo_llvm"):
                    if k in contenders and contenders[k].get("status") == "ok":
                        c = contenders[k]
                        if global_ref_sha is None:
                            global_ref_sha = c["trace_sha256"]
                        c["trace_match"] = c["trace_match"] and (c["trace_sha256"] == global_ref_sha)
                        hw_suffix = f"  {hw_metrics.format_hw_inline(c)}" if hw_runs > 0 else ""
                        print(
                            f"  {k:<14} median {c['median_ms']:7.2f} ms  min {c['min_ms']:7.2f} ms  "
                            f"vs_llvm={c.get('vs_llvm', 0):.2f}x  size={c['binary_size_kb']:.1f} KB  "
                            f"trace_match={c['trace_match']}{hw_suffix}",
                            flush=True,
                        )

            ordered_contenders = {
                k: contenders[k]
                for k in ("whizzler_v2", "rattle", "forge", "cargo_llvm")
                if k in contenders
            }
            platform_results[plat] = {
                "pinned_core": 0,
                "target": MUSL_TARGET,
                "docker_image": docker_image,
                "iterations": total_runs - warmup_runs,
                "warmup_runs": warmup_runs,
                "total_runs": total_runs,
                "contenders": ordered_contenders,
            }

        elif plat == "macos_arm64":
            print(
                f"\n[bfs_maze / macos_arm64] Building contenders (runs={total_runs}, warmup={warmup_runs})...",
                flush=True,
            )
            contenders = {}
            built = {}
            for tool in ("whizzler_v2", "forge", "cargo_llvm"):
                if tool == "whizzler_v2" and not wz_bin:
                    contenders[tool] = {"status": "skipped", "reason": wz_reason}
                    continue
                if tool == "forge" and not forge_bin:
                    contenders[tool] = {"status": "skipped", "reason": forge_reason}
                    continue
                bpath, bms, status = build_cargo_binary(
                    tool,
                    manifest,
                    "bfs_race",
                    None,
                    td / f"tgt-bfs-macos-{tool}",
                    base_env,
                    wz_bin,
                    wz_env,
                    forge_bin,
                    forge_env,
                    td,
                )
                if bpath is None:
                    contenders[tool] = {"status": "error", "reason": status, "build_ms": bms}
                    print(f"  {tool:<14} ERROR: {status}", flush=True)
                else:
                    built[tool] = (bpath, bms)

            if built:
                bench_res, parsed = bench_bfs_native_macos(
                    built,
                    maze_bytes,
                    maze_info["repeats"],
                    total_runs,
                    warmup_runs,
                    base_env,
                    hw_runs=hw_runs,
                )
                contenders.update(bench_res)
                if verified_trace is None and parsed is not None:
                    verified_trace = parsed
                attach_vs_llvm(contenders)
                hw_metrics.attach_hw_vs_llvm(contenders)
                for k in ("whizzler_v2", "forge", "cargo_llvm"):
                    if k in contenders and contenders[k].get("status") == "ok":
                        c = contenders[k]
                        if global_ref_sha is None:
                            global_ref_sha = c["trace_sha256"]
                        c["trace_match"] = c["trace_match"] and (c["trace_sha256"] == global_ref_sha)
                        hw_suffix = f"  {hw_metrics.format_hw_inline(c)}" if hw_runs > 0 else ""
                        print(
                            f"  {k:<14} median {c['median_ms']:7.2f} ms  min {c['min_ms']:7.2f} ms  "
                            f"vs_llvm={c.get('vs_llvm', 0):.2f}x  size={c['binary_size_kb']:.1f} KB  "
                            f"trace_match={c['trace_match']}{hw_suffix}",
                            flush=True,
                        )

            ordered_contenders = {
                k: contenders[k]
                for k in ("whizzler_v2", "forge", "cargo_llvm")
                if k in contenders
            }
            platform_results[plat] = {
                "target": "aarch64-apple-darwin",
                "iterations": total_runs - warmup_runs,
                "warmup_runs": warmup_runs,
                "total_runs": total_runs,
                "contenders": ordered_contenders,
            }

    visualizer = build_bfs_visualizer(maze_info, verified_trace) if verified_trace else {}
    return {
        "description": (
            f"{maze_info['repeats']:,} BFS solves on {maze_info['rows']}x{maze_info['cols']} maze "
            f"({maze_info['cell_count']} cells, {visualizer.get('visited_count', 98)} explored, "
            f"{visualizer.get('path_length', 31)}-cell shortest path)"
        ),
        "platforms": platform_results,
        "visualizer": visualizer,
    }


# ---------------------------------------------------------------------------
# Levenshtein workload: dataset, DP visualizer, and benchmarking
# ---------------------------------------------------------------------------


def fetch_languages_repo(td: Path, languages_dir: Path | None, env: dict[str, str]) -> Path:
    if languages_dir is not None:
        if not (languages_dir / "levenshtein" / "rust" / "Cargo.toml").is_file():
            raise FileNotFoundError(f"Invalid --languages-dir: {languages_dir}")
        return languages_dir
    src_dir = td / "languages"
    src_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(["git", "init", "-q", str(src_dir)], td, env)
    run_cmd(["git", "-C", str(src_dir), "remote", "add", "origin", LEV_REPO_URL], td, env)
    run_cmd(["git", "-C", str(src_dir), "fetch", "--depth", "1", "-q", "origin", LEV_COMMIT], td, env)
    run_cmd(["git", "-C", str(src_dir), "checkout", "-q", "FETCH_HEAD"], td, env)
    return src_dir


def compute_levenshtein_dp(a: str, b: str) -> tuple[int, list[list[int]], list[list[int]]]:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ca = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ca == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    # Backtrack one optimal edit path from (m, n) to (0, 0).
    path: list[list[int]] = [[m, n]]
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                i -= 1
                j -= 1
                path.append([i, j])
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
        path.append([i, j])
    path.reverse()
    return dp[m][n], dp, path


def build_levenshtein_visualizer(words: list[str], output_sha256: str) -> dict[str, Any]:
    """Select a compact real word pair from input.txt achieving the dataset min_distance (7)."""
    best: tuple[int, int, int, int, str, str] | None = None
    for i, a in enumerate(words):
        if not (8 <= len(a) <= 16):
            continue
        for j in range(i + 1, len(words)):
            b = words[j]
            if not (8 <= len(b) <= 16):
                continue
            d, _, _ = compute_levenshtein_dp(a, b)
            cand = (d, abs(len(a) - len(b)), i, j, a, b)
            if best is None or cand < best:
                best = cand

    if best is None:
        idx_a, idx_b, word_a, word_b = 0, 1, words[0][:14], words[1][:14]
    else:
        _, _, idx_a, idx_b, word_a, word_b = best

    dist, dp_matrix, backtrack = compute_levenshtein_dp(word_a, word_b)
    return {
        "word_a": word_a,
        "word_b": word_b,
        "pair_indices": [idx_a, idx_b],
        "distance": dist,
        "total_words": len(words),
        "total_pairs": len(words) * (len(words) - 1),
        "dp_matrix": dp_matrix,
        "backtrack_path": backtrack,
        "output_sha256": output_sha256,
    }


def bench_lev_native_macos(
    binaries: dict[str, tuple[Path, float | None]],
    words: list[str],
    total_runs: int,
    warmup_runs: int,
    env: dict[str, str],
    hw_runs: int = hw_metrics.DEFAULT_HW_RUNS,
) -> dict[str, dict[str, Any]]:
    names = list(binaries.keys())
    all_times: dict[str, list[float]] = {n: [] for n in names}
    outputs: dict[str, set[str]] = {n: set() for n in names}

    for r in range(total_runs):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            bpath, _ = binaries[name]
            t0 = time.perf_counter()
            proc = run_cmd([str(bpath), *words], bpath.parent, env)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            norm = proc.stdout.decode("utf-8").replace("\r\n", "\n").strip()
            all_times[name].append(dt_ms)
            outputs[name].add(norm)

    hw_samples: dict[str, list[hw_metrics.HwSample]] = {n: [] for n in names}
    for r in range(hw_runs):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            bpath, _ = binaries[name]
            out = hw_metrics.measure_subprocess([str(bpath), *words], cwd=bpath.parent, env=env)
            norm = out.stdout.decode("utf-8").replace("\r\n", "\n").strip()
            outputs[name].add(norm)
            hw_samples[name].append(out.hw)

    expected_sha = sha256_text(LEV_EXPECTED_OUTPUT + "\n")
    results: dict[str, dict[str, Any]] = {}
    for name in names:
        bpath, build_ms = binaries[name]
        w_ms = all_times[name][:warmup_runs]
        m_ms = all_times[name][warmup_runs:]
        outs = outputs[name]
        ok_match = len(outs) == 1 and next(iter(outs)) == LEV_EXPECTED_OUTPUT
        out_sha = sha256_text(next(iter(outs)) + "\n") if len(outs) == 1 else "NON_DETERMINISTIC"
        extra: dict[str, Any] = {
            "output_sha256": out_sha,
            "output_match": ok_match and out_sha == expected_sha,
        }
        if hw_runs > 0:
            extra.update(hw_metrics.summarize_hw_samples(hw_samples[name]))
        results[name] = summarize_runs(
            m_ms,
            w_ms,
            file_size_kb(bpath),
            build_ms,
            extra,
        )
    return results


def bench_lev_docker_linux(
    binaries: dict[str, tuple[Path, float | None]],
    input_file: Path,
    total_runs: int,
    warmup_runs: int,
    docker_image: str,
    env: dict[str, str],
    td: Path,
    hw_runs: int = hw_metrics.DEFAULT_HW_RUNS,
) -> dict[str, dict[str, Any]]:
    """Run all Levenshtein contenders interleaved inside one pinned linux/amd64 container."""
    stage_bins = td / "docker_lev_bins"
    stage_data = td / "docker_lev_data"
    stage_bins.mkdir(parents=True, exist_ok=True)
    stage_data.mkdir(parents=True, exist_ok=True)

    names = list(binaries.keys())
    for name, (bpath, _) in binaries.items():
        dst = stage_bins / name
        shutil.copy2(bpath, dst)
        dst.chmod(0o755)
    shutil.copy2(input_file, stage_data / "input.txt")

    wrap_bin = (
        hw_metrics.build_docker_hw_wrapper(stage_bins / "_wz_hw_wrap", MUSL_TARGET, env)
        if hw_runs > 0
        else None
    )

    lines = [
        "set -e",
        "set -- $(cat /data/input.txt)",
    ]
    for r in range(total_runs):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            lines.append(f't0=$(date +%s%N)')
            lines.append(f'out=$(taskset -c 0 /bins/{name} "$@")')
            lines.append(f't1=$(date +%s%N)')
            lines.append(f'printf "===RUN {r} {name} %s===\\n%s\\n" "$((t1 - t0))" "$out"')
    if wrap_bin is not None:
        lines.append('printf "===HW_SECTION===\\n"')
        for r in range(hw_runs):
            order = names[r % len(names) :] + names[: r % len(names)]
            for name in order:
                lines.append(
                    f'/bins/_wz_hw_wrap /tmp/hw_out -- taskset -c 0 /bins/{name} "$@" > /dev/null'
                )
                lines.append(f'printf "===HW {r} {name}===\\n"')
                lines.append("cat /tmp/hw_out")
    (stage_data / "run_lev.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "docker",
        "run",
        "--rm",
        *docker_platform_args(docker_image, env),
        "-v",
        f"{stage_bins}:/bins:ro",
        "-v",
        f"{stage_data}:/data:ro",
        docker_image,
        "sh",
        "/data/run_lev.sh",
    ]
    proc = run_cmd(cmd, td, env)
    raw = proc.stdout.decode("utf-8").replace("\r\n", "\n")
    run_raw, _, hw_raw = raw.partition("===HW_SECTION===\n")

    all_times: dict[str, list[float]] = {n: [] for n in names}
    outputs: dict[str, set[str]] = {n: set() for n in names}

    chunks = re.split(r"^===RUN (\d+) ([a-zA-Z0-9_]+) (\d+)===\n", run_raw, flags=re.MULTILINE)
    if len(chunks) < 5:
        raise RuntimeError(f"Failed to parse Docker Levenshtein output:\n{raw[:1000]}")
    for i in range(1, len(chunks), 4):
        name = chunks[i + 1]
        elapsed_ns = int(chunks[i + 2])
        body = chunks[i + 3].strip()
        all_times[name].append(elapsed_ns / 1_000_000.0)
        outputs[name].add(body)

    hw_samples: dict[str, list[hw_metrics.HwSample]] = {n: [] for n in names}
    if hw_raw:
        hw_chunks = re.split(r"^===HW (\d+) ([a-zA-Z0-9_]+)===\n", hw_raw, flags=re.MULTILINE)
        for i in range(1, len(hw_chunks), 3):
            name = hw_chunks[i + 1]
            if name in hw_samples:
                hw_samples[name].append(hw_metrics.parse_kv_metrics(hw_chunks[i + 2]))

    expected_sha = sha256_text(LEV_EXPECTED_OUTPUT + "\n")
    results: dict[str, dict[str, Any]] = {}
    for name in names:
        bpath, build_ms = binaries[name]
        w_ms = all_times[name][:warmup_runs]
        m_ms = all_times[name][warmup_runs:]
        outs = outputs[name]
        ok_match = len(outs) == 1 and next(iter(outs)) == LEV_EXPECTED_OUTPUT
        out_sha = sha256_text(next(iter(outs)) + "\n") if len(outs) == 1 else "NON_DETERMINISTIC"
        extra: dict[str, Any] = {
            "output_sha256": out_sha,
            "output_match": ok_match and out_sha == expected_sha,
        }
        if hw_runs > 0:
            extra.update(hw_metrics.summarize_hw_samples(hw_samples[name]))
        results[name] = summarize_runs(
            m_ms,
            w_ms,
            file_size_kb(bpath),
            build_ms,
            extra,
        )
    return results


def run_levenshtein_workload(
    platforms: list[str],
    total_runs: int,
    warmup_runs: int,
    languages_dir: Path | None,
    docker_image: str,
    base_env: dict[str, str],
    wz_bin: Path | None,
    wz_env: dict[str, str],
    wz_reason: str,
    forge_bin: Path | None,
    forge_env: dict[str, str],
    forge_reason: str,
    td: Path,
    hw_runs: int = hw_metrics.DEFAULT_HW_RUNS,
) -> dict[str, Any]:
    print(f"\n[levenshtein] Preparing bddicken/languages @ {LEV_COMMIT[:12]}...", flush=True)
    src_dir = fetch_languages_repo(td, languages_dir, base_env)
    rust_dir = src_dir / "levenshtein" / "rust"
    manifest = rust_dir / "Cargo.toml"
    in_file = src_dir / "levenshtein" / "input.txt"
    c_src = src_dir / "levenshtein" / "c" / "legacy" / "code.c"
    words = in_file.read_text(encoding="utf-8").split()

    platform_results: dict[str, Any] = {}
    expected_sha = sha256_text(LEV_EXPECTED_OUTPUT + "\n")

    for plat in platforms:
        if plat == "macos_arm64":
            print(
                f"\n[levenshtein / macos_arm64] Building contenders (runs={total_runs}, warmup={warmup_runs})...",
                flush=True,
            )
            contenders: dict[str, dict[str, Any]] = {}
            built: dict[str, tuple[Path, float | None]] = {}

            for tool in ("whizzler_v2", "forge", "cargo_llvm"):
                if tool == "whizzler_v2" and not wz_bin:
                    contenders[tool] = {"status": "skipped", "reason": wz_reason}
                    continue
                if tool == "forge" and not forge_bin:
                    contenders[tool] = {"status": "skipped", "reason": forge_reason}
                    continue
                bpath, bms, status = build_cargo_binary(
                    tool,
                    manifest,
                    "code",
                    None,
                    td / f"tgt-lev-macos-{tool}",
                    base_env,
                    wz_bin,
                    wz_env,
                    forge_bin,
                    forge_env,
                    td,
                )
                if bpath is None:
                    contenders[tool] = {"status": "error", "reason": status, "build_ms": bms}
                    print(f"  {tool:<14} ERROR: {status}", flush=True)
                else:
                    built[tool] = (bpath, bms)

            clang = shutil.which("clang", path=base_env["PATH"])
            if clang and c_src.is_file():
                c_bin = td / "lev_clang_macos"
                t0 = time.perf_counter()
                proc = run_cmd([clang, "-O3", str(c_src), "-o", str(c_bin)], td, base_env, check=False)
                c_build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if proc.returncode == 0 and c_bin.is_file():
                    built["clang_c"] = (c_bin, c_build_ms)
                else:
                    err = proc.stderr.decode("utf-8", errors="replace").strip()
                    tail = err.splitlines()[-4:] if err else ["no stderr"]
                    reason = f"clang build failed (rc={proc.returncode}): {' | '.join(tail)}"
                    contenders["clang_c"] = {
                        "status": "error",
                        "reason": reason,
                        "build_ms": c_build_ms,
                    }
                    print(f"  {'clang_c':<14} ERROR: {reason}", flush=True)

            if built:
                bench_res = bench_lev_native_macos(
                    built, words, total_runs, warmup_runs, base_env, hw_runs=hw_runs
                )
                contenders.update(bench_res)
                attach_vs_llvm(contenders)
                hw_metrics.attach_hw_vs_llvm(contenders)
                for k in ("whizzler_v2", "forge", "cargo_llvm", "clang_c"):
                    if k in contenders and contenders[k].get("status") == "ok":
                        c = contenders[k]
                        hw_suffix = f"  {hw_metrics.format_hw_inline(c)}" if hw_runs > 0 else ""
                        print(
                            f"  {k:<14} median {c['median_ms']:7.2f} ms  min {c['min_ms']:7.2f} ms  "
                            f"vs_llvm={c.get('vs_llvm', 0):.2f}x  size={c['binary_size_kb']:.1f} KB  "
                            f"output_match={c['output_match']}{hw_suffix}",
                            flush=True,
                        )

            ordered_contenders = {
                k: contenders[k]
                for k in ("whizzler_v2", "forge", "cargo_llvm", "clang_c")
                if k in contenders
            }
            platform_results[plat] = {
                "target": "aarch64-apple-darwin",
                "iterations": total_runs - warmup_runs,
                "warmup_runs": warmup_runs,
                "total_runs": total_runs,
                "contenders": ordered_contenders,
            }

        elif plat == "linux_x86_64":
            print(
                f"\n[levenshtein / linux_x86_64] Building contenders (runs={total_runs}, warmup={warmup_runs})...",
                flush=True,
            )
            ok_docker, docker_msg = docker_ready(docker_image, base_env)
            if not ok_docker:
                platform_results[plat] = {
                    "pinned_core": 0,
                    "status": "skipped",
                    "reason": docker_msg,
                    "contenders": {},
                }
                continue

            contenders = {}
            built = {}
            for tool in ("whizzler_v2", "forge", "cargo_llvm"):
                if tool == "whizzler_v2" and not wz_bin:
                    contenders[tool] = {"status": "skipped", "reason": wz_reason}
                    continue
                if tool == "forge" and not forge_bin:
                    contenders[tool] = {"status": "skipped", "reason": forge_reason}
                    continue
                bpath, bms, status = build_cargo_binary(
                    tool,
                    manifest,
                    "code",
                    MUSL_TARGET,
                    td / f"tgt-lev-linux-{tool}",
                    base_env,
                    wz_bin,
                    wz_env,
                    forge_bin,
                    forge_env,
                    td,
                )
                if bpath is None:
                    contenders[tool] = {"status": "error", "reason": status, "build_ms": bms}
                    print(f"  {tool:<14} ERROR: {status}", flush=True)
                else:
                    built[tool] = (bpath, bms)

            if built:
                bench_res = bench_lev_docker_linux(
                    built,
                    in_file,
                    total_runs,
                    warmup_runs,
                    docker_image,
                    base_env,
                    td,
                    hw_runs=hw_runs,
                )
                contenders.update(bench_res)
                attach_vs_llvm(contenders)
                hw_metrics.attach_hw_vs_llvm(contenders)
                for k in ("whizzler_v2", "forge", "cargo_llvm"):
                    if k in contenders and contenders[k].get("status") == "ok":
                        c = contenders[k]
                        hw_suffix = f"  {hw_metrics.format_hw_inline(c)}" if hw_runs > 0 else ""
                        print(
                            f"  {k:<14} median {c['median_ms']:7.2f} ms  min {c['min_ms']:7.2f} ms  "
                            f"vs_llvm={c.get('vs_llvm', 0):.2f}x  size={c['binary_size_kb']:.1f} KB  "
                            f"output_match={c['output_match']}{hw_suffix}",
                            flush=True,
                        )

            ordered_contenders = {
                k: contenders[k]
                for k in ("whizzler_v2", "forge", "cargo_llvm")
                if k in contenders
            }
            platform_results[plat] = {
                "pinned_core": 0,
                "target": MUSL_TARGET,
                "docker_image": docker_image,
                "iterations": total_runs - warmup_runs,
                "warmup_runs": warmup_runs,
                "total_runs": total_runs,
                "contenders": ordered_contenders,
            }

    visualizer = build_levenshtein_visualizer(words, expected_sha)
    return {
        "description": "bddicken/languages 7,656 word pairs",
        "commit": LEV_COMMIT,
        "platforms": platform_results,
        "visualizer": visualizer,
    }


# ---------------------------------------------------------------------------
# Summary TSV export & CLI entry point
# ---------------------------------------------------------------------------


def write_summary_tsv(report: dict[str, Any], out_path: Path) -> None:
    headers = [
        "workload",
        "platform",
        "tool",
        "median_ms",
        "min_ms",
        "vs_llvm",
        "binary_size_kb",
        "parity",
        "status",
        *hw_metrics.HW_TSV_HEADERS,
    ]
    empty_hw = ["-"] * len(hw_metrics.HW_TSV_HEADERS)
    rows: list[str] = ["\t".join(headers)]
    for wname, wdata in report.get("workloads", {}).items():
        for pname, pdata in wdata.get("platforms", {}).items():
            contenders = pdata.get("contenders", {})
            if not contenders:
                rows.append(
                    "\t".join(
                        [wname, pname, "-", "-", "-", "-", "-", "-", pdata.get("status", "skipped"), *empty_hw]
                    )
                )
                continue
            for tname, tdata in contenders.items():
                status = tdata.get("status", "unknown")
                if status != "ok":
                    rows.append(
                        "\t".join([wname, pname, tname, "-", "-", "-", "-", "false", status, *empty_hw])
                    )
                    continue
                parity_flag = tdata.get("trace_match", tdata.get("output_match", False))
                vs_llvm = tdata.get("vs_llvm")
                vs_str = f"{vs_llvm:.3f}x" if isinstance(vs_llvm, (int, float)) else "-"
                rows.append(
                    "\t".join(
                        [
                            wname,
                            pname,
                            tname,
                            f"{tdata['median_ms']:.2f}",
                            f"{tdata['min_ms']:.2f}",
                            vs_str,
                            f"{tdata['binary_size_kb']:.1f}",
                            "true" if parity_flag else "false",
                            status,
                            *hw_metrics.hw_tsv_cells(tdata),
                        ]
                    )
                )
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def parse_csv_choices(raw: str, aliases: dict[str, str], valid: set[str]) -> list[str]:
    out: list[str] = []
    for item in raw.split(","):
        tok = item.strip().lower()
        if not tok:
            continue
        tok = aliases.get(tok, tok)
        if tok not in valid:
            raise argparse.ArgumentTypeError(
                f"Invalid choice {item!r}; valid options: {', '.join(sorted(valid))}"
            )
        if tok not in out:
            out.append(tok)
    if not out:
        raise argparse.ArgumentTypeError("Must select at least one option")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for track_b.json and runtime_summary.tsv (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick end-to-end verification run (3 total runs, 1 warmup discarded = 2 measured runs)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Total interleaved runs per workload (default: 14 for BFS, 20 for Levenshtein; 3 with --smoke)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Warmup runs discarded from the start of each workload (default: 2, or 1 with --smoke)",
    )
    parser.add_argument(
        "--workloads",
        type=str,
        default="bfs,levenshtein",
        help="Comma-separated workloads: bfs,levenshtein",
    )
    parser.add_argument(
        "--platforms",
        type=str,
        default="macos_arm64,linux_x86_64",
        help="Comma-separated platforms: macos_arm64,linux_x86_64",
    )
    parser.add_argument(
        "--forge-bin",
        type=Path,
        default=None,
        help=(
            f"Path to Forge CLI binary (default: {FORGE_V023_BIN} if present; "
            f"fails if default falls back to < v{'.'.join(map(str, FORGE_MIN_VERSION))} unless --allow-old-forge)"
        ),
    )
    parser.add_argument(
        "--allow-old-forge",
        action="store_true",
        help=f"Allow default Forge resolution to use a version older than v{'.'.join(map(str, FORGE_MIN_VERSION))}",
    )
    parser.add_argument(
        "--rattle-bin",
        type=Path,
        default=DEFAULT_RATTLE_BIN if DEFAULT_RATTLE_BIN.is_file() else None,
        help="Path to precompiled Linux x86-64 ELF Rattle binary",
    )
    parser.add_argument(
        "--docker-image",
        type=str,
        default=DEFAULT_DOCKER_IMAGE,
        help=f"Docker image for linux/amd64 execution (default: {DEFAULT_DOCKER_IMAGE})",
    )
    parser.add_argument(
        "--languages-dir",
        type=Path,
        default=None,
        help="Optional local path to pre-cloned bddicken/languages repo",
    )
    parser.add_argument(
        "--hw-runs",
        type=int,
        default=hw_metrics.DEFAULT_HW_RUNS,
        help=f"Separate paired hardware-counter/RSS runs per contender (default: {hw_metrics.DEFAULT_HW_RUNS}, 0 disables)",
    )
    args = parser.parse_args()
    if args.hw_runs < 0:
        raise SystemExit("--hw-runs must be >= 0")

    workloads = parse_csv_choices(
        args.workloads,
        aliases={"bfs": "bfs_maze", "lev": "levenshtein"},
        valid={"bfs_maze", "levenshtein"},
    )
    platforms = parse_csv_choices(
        args.platforms,
        aliases={"macos": "macos_arm64", "arm64": "macos_arm64", "linux": "linux_x86_64", "x86_64": "linux_x86_64"},
        valid={"macos_arm64", "linux_x86_64"},
    )

    if args.smoke:
        bfs_runs = args.runs if args.runs is not None else 3
        lev_runs = args.runs if args.runs is not None else 3
        warmup = args.warmup if args.warmup is not None else 1
    else:
        bfs_runs = args.runs if args.runs is not None else 14
        lev_runs = args.runs if args.runs is not None else 20
        warmup = args.warmup if args.warmup is not None else 2

    if bfs_runs <= warmup or lev_runs <= warmup:
        raise SystemExit(f"--runs must be greater than --warmup ({warmup})")

    toolchain_bin = detect_toolchain_bin()
    tmp_parent: Path | None = None
    if sys.platform == "darwin" and "linux_x86_64" in platforms:
        # Colima mounts /Users/... rather than /var/folders, and keeping temp dirs outside
        # the whizzler repo prevents Cargo parent-workspace discovery errors.
        try:
            import pwd
            real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        except Exception:
            real_home = Path.home()
        tmp_parent = real_home / ".cache" / "whizzler-bench-tmp"
        tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="whizzler-track-b-", dir=tmp_parent) as tmp:
        td = Path(tmp)
        base_env = make_clean_env(toolchain_bin, td)

        wz_bin, wz_env, wz_reason = deploy_whizzler(td, base_env)

        if args.forge_bin is not None:
            resolved_forge_bin = args.forge_bin
        else:
            resolved_forge_bin = FORGE_V023_BIN if FORGE_V023_BIN.is_file() else FORGE_FALLBACK_BIN
            if resolved_forge_bin.is_file():
                fver, fver_line = parse_forge_version(resolved_forge_bin, base_env)
                if (fver is None or fver < FORGE_MIN_VERSION) and not args.allow_old_forge:
                    min_s = ".".join(map(str, FORGE_MIN_VERSION))
                    raise SystemExit(
                        f"Refusing to silently fall back to older Forge at {resolved_forge_bin} "
                        f"({fver_line or 'unknown version'} < v{min_s}); "
                        f"install Forge >= v{min_s} at {FORGE_V023_BIN}, pass --forge-bin, "
                        f"or pass --allow-old-forge."
                    )

        forge_bin, forge_env, forge_reason = make_forge_env(td, base_env, resolved_forge_bin)
        rattle_bin = args.rattle_bin

        report: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": "smoke" if args.smoke else "full",
            "machine": collect_machine_info(args.docker_image, base_env),
            "toolchain": NIGHTLY,
            "tools": detect_tool_versions(base_env, wz_bin, rattle_bin, forge_bin),
            "workloads": {},
        }

        if "bfs_maze" in workloads:
            # Prefer linux_x86_64 first for bfs_maze if both are requested (matches schema order).
            bfs_plats = [p for p in ("linux_x86_64", "macos_arm64") if p in platforms]
            report["workloads"]["bfs_maze"] = run_bfs_workload(
                bfs_plats,
                bfs_runs,
                warmup,
                rattle_bin,
                args.docker_image,
                base_env,
                wz_bin,
                wz_env,
                wz_reason,
                forge_bin,
                forge_env,
                forge_reason,
                td,
                hw_runs=args.hw_runs,
            )

        if "levenshtein" in workloads:
            lev_plats = [p for p in ("macos_arm64", "linux_x86_64") if p in platforms]
            report["workloads"]["levenshtein"] = run_levenshtein_workload(
                lev_plats,
                lev_runs,
                warmup,
                args.languages_dir,
                args.docker_image,
                base_env,
                wz_bin,
                wz_env,
                wz_reason,
                forge_bin,
                forge_env,
                forge_reason,
                td,
                hw_runs=args.hw_runs,
            )

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "track_b.json"
    tsv_path = out_dir / "runtime_summary.tsv"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_summary_tsv(report, tsv_path)

    print(f"\nWrote {json_path}", flush=True)
    print(f"Wrote {tsv_path}", flush=True)


if __name__ == "__main__":
    main()
