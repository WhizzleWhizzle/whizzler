"""Paired warm edits on Apple Silicon or Windows x86-64. Run after building the release CLI and backend.

python3 bench/edit_paths.py [pairs] [--control] > edits.csv
Each row describes one verified rebuild. The first pair warms the paths and is discarded.
--control includes a separate non-incremental Cargo profile to exercise RAM publication.
"""
import argparse
import csv
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "target/release"
V2_RELEASE = ROOT / "v2/crates/wz-mir/target/release"
TOOLCHAIN = os.environ.get("BENCH_TOOLCHAIN", "1.101.0")
IS_WIN = sys.platform == "win32"
EXE = ".exe" if IS_WIN else ""
CORE_NAME = (
    "whizzler_core.dll"
    if IS_WIN
    else f"libwhizzler_core.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
BACKEND_NAME = (
    "rustc_codegen_whizzler_v2.dll"
    if IS_WIN
    else f"librustc_codegen_whizzler_v2.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
DAEMON_NAME = f"whizzlerd-v2{EXE}"
N = 512
# The driver's fast-patch status line (stderr):
#   `Fast-patched {bin} in {total} ms (compile {c} ms, patch {p} ms, {n} root(s))`
FAST_PATCHED = re.compile(
    r"^\s*Fast-patched (\S+) in (\d+) ms \(compile (\d+) ms, patch (\d+) ms, (\d+) root(?:\(s\)|s)?\)", re.M
)


def run(command, cwd, env):
    result = subprocess.run([str(c) for c in command], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{command} failed: {result.stdout}\n{result.stderr}")
    return result.stdout, result.stderr


def prepare(root, route, toolchain):
    ws = root / route
    home = ws / "home"
    (ws / "src").mkdir(parents=True)
    (ws / "cargo").mkdir()
    env = {k: v for k, v in os.environ.items()
           if k in ("RUSTUP_HOME", "CARGO_HOME")
           or not k.startswith(("WHIZZLER", "__WHIZZLER", "CARGO_", "RUST", "KACHE_"))}
    env.update(
        PATH=os.pathsep.join([str(home / "bin"), str(toolchain), env.get("PATH", "")]),
        RUSTUP_TOOLCHAIN=TOOLCHAIN,
        CARGO_HOME=str(ws / "cargo"),
        WHIZZLER_HOME=str(home),
        WHIZZLER_POOL_SIZE="1",
        WHIZZLER_CPU_FRONTEND="2",
    )
    for core_cand in (TOOLS / CORE_NAME, V2_RELEASE / CORE_NAME):
        if core_cand.is_file():
            env["WHIZZLER_CORE_LIB"] = str(core_cand)
            break
    if IS_WIN:
        scratch = ws / "tmp"
        scratch.mkdir()
        env["TEMP"] = env["TMP"] = str(scratch)
    if route == "regular":
        env.update(WHIZZLER_DELTA="0", WHIZZLER_HOTEDIT_OFF="1")
    elif route == "control":
        env.update(
            CARGO_INCREMENTAL="0",
            WHIZZLER_DELTA="0",
            WHIZZLER_HOTEDIT_OFF="1",
            WHIZZLER_FORCE_PRUNE_VAULT="1",
        )
    (ws / "Cargo.toml").write_text(
        '[package]\nname="editbench"\nversion="0.1.0"\nedition="2021"\n'
        '[workspace]\n'
        '[profile.dev]\ncodegen-units=1\n')
    # Keep the unchanged functions in the same codegen unit as the edit.
    bodies = "".join(f"#[inline(never)] fn f{i}() -> u64 {{ {i} }}\n" for i in range(N))
    calls = "".join(f"    sum += f{i}();\n" for i in range(N))
    (ws / "src/stable.rs").write_text(
        bodies + "pub fn total() -> u64 {\n    let mut sum = 0;\n" + calls + "    sum\n}\n")
    deploy_cmd = [TOOLS / f"whizzler{EXE}", "kit", "deploy", "--plugin", V2_RELEASE / BACKEND_NAME]
    daemon_path = V2_RELEASE / DAEMON_NAME
    if daemon_path.is_file():
        deploy_cmd.extend(["--whizzlerd", daemon_path])
    run(deploy_cmd, ws, env)
    return ws, home / "bin" / f"whizzler{EXE}", env


def measure(work, route, index):
    ws, cli, env = work
    value = 10000 + index
    (ws / "src/main.rs").write_text(
        f"mod stable;\n#[inline(never)] fn edited() -> u64 {{ {value} }}\n"
        'fn main() { println!("{}", stable::total() + edited()); }\n')
    # Start untimed, then change the log each edit to catch stale recorded env.
    log = ws / f"edit-{index}.tsv"
    timed = dict(env, WHIZZLER_TIMINGS_LOG=str(log)) if index else env
    build_cmd = [cli, "build"]
    start = time.perf_counter_ns()
    out, err = run(build_cmd, ws, timed)
    wall_us = (time.perf_counter_ns() - start) // 1000
    output, _ = run([ws / "target/debug" / f"editbench{EXE}"], ws, env)
    if output.strip() != str(sum(range(N)) + value):
        raise RuntimeError(f"{route} edit {index}: wrong output {output!r}")
    if not index:
        return
    rows = [line.split("\t") for line in log.read_text().splitlines()] if log.exists() else []
    snapshots = [r for r in rows if r[0] == "snapshot"]
    phases = [r for r in rows if r[:3] == ["phase", "editbench", "backend"]]
    links = [r for r in rows if r[:3] == ["phase", "editbench", "link"]]
    deltas = [r for r in rows if r[0] == "delta"]
    patches = [r for r in rows if r[0] == "patch"]
    fast = route == "delta"
    if (len(snapshots) != 1 or len(snapshots[0]) != 11 or snapshots[0][8] != "ram"
            or snapshots[0][1:3] != ["editbench", "delta" if fast else "regular"]
            or len(phases) != int(not fast) or len(deltas) != int(fast)
            or len(patches) != int(fast) or (FAST_PATCHED.search(out + err) is not None) != fast
            or (fast and (int(deltas[0][5]) == 0 or int(patches[0][3]) == 0))):
        raise RuntimeError(f"unverified {route} edit {index}: {rows}\n{out}\n{err}")
    pub, changed, copied, size, ns = map(int, snapshots[0][3:8])
    if route == "control" and not (pub and size):
        raise RuntimeError(f"control edit did not exercise snapshot copying: {rows}")
    return dict(pair=index - 1, route=route, wall_us=wall_us,
                backend_us=None if fast else int(phases[0][4]) - int(phases[0][3]),
                link_us=sum(int(r[4]) - int(r[3]) for r in links) if links else None,
                compile_us=int(patches[0][1]) if fast else None,
                diff_us=int(deltas[0][2]) if fast else None,
                lower_us=int(deltas[0][3]) if fast else None,
                codegen_us=int(deltas[0][4]) if fast else None,
                patch_us=int(patches[0][2]) if fast else None,
                ram_opens=int(snapshots[0][9]), publishes=pub, changed=changed,
                copied=copied, copied_bytes=size, publish_ns=ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=int, nargs="?", default=30)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    pairs = args.pairs
    routes = ("regular", "delta", "control") if args.control else ("regular", "delta")
    if pairs < 1 or (platform.system(), platform.machine()) not in (("Darwin", "arm64"), ("Windows", "AMD64")):
        sys.exit("Requires Apple Silicon macOS or Windows x86-64 and a positive pair count")
    toolchain = Path(subprocess.check_output(
        ["rustup", "which", "--toolchain", TOOLCHAIN, "rustc"], text=True).strip()).parent
    samples = []
    work = {}
    if IS_WIN:
        tmp_root = ROOT / "bench/out/.tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
    else:
        tmp_root = Path("/tmp")
    with tempfile.TemporaryDirectory(prefix="wedit-", dir=str(tmp_root), ignore_cleanup_errors=True) as tmp:
        try:
            for route in routes:
                work[route] = prepare(Path(tmp), route, toolchain)
                measure(work[route], route, 0)
            for index in range(1, pairs + 2):
                for route in (routes if index % 2 == 0 else routes[::-1]):
                    row = measure(work[route], route, index)
                    if index > 1:
                        samples.append(row)
        finally:
            for ws, cli, env in work.values():
                run([cli, "pool", "shutdown"], ws, env)
    writer = csv.DictWriter(sys.stdout, fieldnames=samples[0].keys())
    writer.writeheader()
    writer.writerows(samples)
    for route in routes:
        data = [s for s in samples if s["route"] == route]
        medians = {k: statistics.median(s[k] for s in data)
                   for k in data[0] if k not in ("pair", "route") and all(s[k] is not None for s in data)}
        p95 = sorted(s["wall_us"] for s in data)[math.ceil(.95 * pairs) - 1]
        print(f"{route} n={pairs} p95_us={p95} medians={medians}", file=sys.stderr)


if __name__ == "__main__":
    main()
