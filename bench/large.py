"""Compare locked release builds and deterministic programs on Apple Silicon.

Build the release CLI and backend first. Use a fetched Cargo project and an
unpacked Forge release supporting the pinned nightly. Example with ripgrep:

python3 bench/large.py --forge /path/to/release /path/to/ripgrep rg -- -c PhantomData /path/to/big.txt

Use --native-macros to test native Whizzler proc-macros with fallback disabled.
Cold builds have empty depots. Warm builds reuse the depot in a new target
directory, so Cargo builds again. Program timings include process startup.
All runs must succeed with identical stdout and stderr. Use deterministic
arguments (e.g. a single file for rg). Results and raw samples are JSON.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))
import hw_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "target/release"
V2_RELEASE = ROOT / "v2/crates/wz-mir/target/release"
BACKEND_NAME = (
    "rustc_codegen_whizzler_v2.dll"
    if sys.platform == "win32"
    else f"librustc_codegen_whizzler_v2.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
NIGHTLY = os.environ.get("BENCH_TOOLCHAIN", "1.101.0")


def environment(work, cargo, forge, scratch_tmp=None):
    home = work / "cargo"
    home.mkdir(parents=True)
    registry = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry"
    (home / "registry").symlink_to(registry.resolve(), target_is_directory=True)
    (work / "forge").mkdir()
    for part in ("bin", "backend", "manifest.json"):
        (work / "forge" / part).symlink_to(forge / part)
    env = {k: v for k, v in os.environ.items() if k in (
        "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "SDKROOT", "DEVELOPER_DIR", "RUSTUP_HOME")}
    env.update(PATH=f"{cargo.parent}:{Path(shutil.which('rustup')).parent}:{os.environ['PATH']}",
               CARGO_HOME=str(home), CARGO_NET_OFFLINE="true", RUSTUP_TOOLCHAIN=NIGHTLY,
               RUSTC_WRAPPER="", RUSTC_WORKSPACE_WRAPPER="", FORGE_OFFLINE="1",
               FORGE_HOME=str(work / "forge"), FORGE_DAEMON="0", WHIZZLER_POOL_OFF="1",
               WHIZZLER_HOME=str(work / "whizzler"),
               WHIZZLER_PLUGIN=str(V2_RELEASE / BACKEND_NAME))
    if scratch_tmp is not None:
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(scratch_tmp)
    return env


def timed(command, cwd, env):
    start = time.perf_counter()
    p = subprocess.run(command, cwd=cwd, env=env, capture_output=True, timeout=600)
    elapsed = time.perf_counter() - start
    if p.returncode:
        raise RuntimeError(f"{command} exited {p.returncode}\n{p.stderr.decode(errors='replace')}")
    return elapsed, (p.stdout, p.stderr)


def summarize(samples):
    med = {name: statistics.median(values) for name, values in samples.items()}
    reduction = {name: 1 - med["whizzler"] / med[name] for name in ("cargo", "forge")}
    return dict(seconds=samples, medians=med, reductions=reduction,
                meets_target=med["whizzler"] <= min(.8 * med["cargo"], .9 * med["forge"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forge", type=Path, required=True)
    parser.add_argument("--native-macros", action="store_true",
                        help="compile host macros with Whizzler (WHIZZLER_MACRO_FORCE) and reject fallback (WHIZZLER_STRICT)")
    parser.add_argument("--before", type=Path, help="earlier Whizzler CLI using the same backend; it must read the same "
                        "WHIZZLER_* settings as this build, or its timings use other settings")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--hw-runs",
        type=int,
        default=hw_metrics.DEFAULT_HW_RUNS,
        help=f"Separate paired hardware-counter/RSS runs per round (default: {hw_metrics.DEFAULT_HW_RUNS}, 0 disables)",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--tmp-dir", type=Path, help="Parent directory for temporary benchmark workspaces")
    parser.add_argument("project", type=Path)
    parser.add_argument("binary")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    if opts.rounds < 1 or opts.jobs < 1 or opts.hw_runs < 0 or Path(opts.binary).name != opts.binary:
        parser.error("use positive rounds and jobs, non-negative hw-runs, and a binary name without a path")
    cargo = Path(subprocess.check_output(
        ["rustup", "which", "--toolchain", NIGHTLY, "cargo"], text=True).strip())
    forge = opts.forge.resolve()
    tools = {"cargo": cargo, "forge": forge / "bin/forge", "whizzler": RELEASE / "whizzler"}
    if opts.before:
        tools["before"] = opts.before.resolve()
    samples = {stage: {key: [] for key in tools} for stage in ("cold", "warm", "runtime")}
    hw_samples = {key: [] for key in tools}
    expected = None
    order = list(tools)
    if opts.tmp_dir:
        tmp_root = opts.tmp_dir
        tmp_root.mkdir(parents=True, exist_ok=True)
    elif sys.platform == "win32":
        tmp_root = ROOT / "bench/out/.tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
    else:
        tmp_root = None
    for _ in range(opts.rounds):
        with tempfile.TemporaryDirectory(
            prefix="wz-large-",
            dir=str(tmp_root) if tmp_root else None,
            ignore_cleanup_errors=(sys.platform == "win32"),
        ) as tmp:
            scratch_tmp = Path(tmp).resolve() / "tmp"
            scratch_tmp.mkdir(exist_ok=True)
            programs = {}
            for key in order:
                work = Path(tmp).resolve() / key
                env = environment(work, cargo, forge, scratch_tmp if tmp_root else None)
                if opts.native_macros and key in ("whizzler", "before"):
                    env.update(WHIZZLER_MACRO_FORCE="1", WHIZZLER_STRICT="1")
                for stage in ("cold", "warm"):
                    target = work / stage
                    env["CARGO_TARGET_DIR"] = str(target)
                    dt, _ = timed([tools[key], "build", "--release", "--locked", "--offline",
                                   "-j", str(opts.jobs), "--bin", opts.binary], opts.project, env)
                    samples[stage][key].append(dt)
                    program = [target / "release" / opts.binary, *opts.args]
                    _, output = timed(program, opts.project, env)
                    if expected is None:
                        expected = output
                    if output != expected:
                        raise RuntimeError(f"{key} {stage} output differs from Cargo")
                    if stage == "cold":
                        programs[key] = program, env.copy()
            for sequence in (order, order[::-1]):
                for key in sequence:
                    program, env = programs[key]
                    dt, output = timed(program, opts.project, env)
                    if output != expected:
                        raise RuntimeError(f"{key} timed output differs from Cargo")
                    samples["runtime"][key].append(dt)
            for hw_i in range(opts.hw_runs):
                hw_seq = order if hw_i % 2 == 0 else order[::-1]
                for key in hw_seq:
                    program, env = programs[key]
                    outcome = hw_metrics.measure_subprocess(program, cwd=opts.project, env=env, timeout=600.0)
                    if (outcome.stdout, outcome.stderr) != expected:
                        raise RuntimeError(f"{key} hw-counter output differs from Cargo")
                    hw_samples[key].append(outcome.hw)
        order = order[1:] + order[:1]
    report = {stage: summarize(data) for stage, data in samples.items()}
    if opts.hw_runs > 0:
        runtime_hw = {key: hw_metrics.summarize_hw_samples(vals) for key, vals in hw_samples.items()}
        hw_metrics.attach_hw_vs_llvm(runtime_hw, baseline_key="cargo")
        report["runtime_hw"] = runtime_hw
    report["settings"] = dict(toolchain=NIGHTLY, jobs=opts.jobs, rounds=opts.rounds,
                              hw_runs=opts.hw_runs,
                              binary=opts.binary, args=opts.args, native_macros=opts.native_macros,
                              forge=json.loads((forge / "manifest.json").read_text())["version"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
