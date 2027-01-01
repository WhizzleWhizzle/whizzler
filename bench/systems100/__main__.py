"""Build and compare the same 100 Rust workloads with LLVM and Whizzler."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import hw_metrics  # noqa: E402

TOOLCHAIN = "1.101.0"
ENGINES = ("llvm", "whizzler")
EXE = ".exe" if sys.platform == "win32" else ""
PLUGIN_NAME = (
    "rustc_codegen_whizzler_v2.dll"
    if sys.platform == "win32"
    else f"librustc_codegen_whizzler_v2.{'dylib' if sys.platform == 'darwin' else 'so'}"
)


def load_cases():
    rows = (HERE / "checksums.txt").read_text().splitlines()
    cases = {}
    for line in rows:
        name, checksum = line.split()
        cases[name] = int(checksum)
    groups = Counter(name.split("_", 1)[0] for name in cases)
    if len(rows) != 100 or len(cases) != 100 or sorted(groups.values()) != [10] * 10:
        raise ValueError("Expected 100 distinct cases in ten groups of ten")
    return cases


def select(cases, case=None, category=None):
    if case is not None:
        if case not in cases:
            raise ValueError(f"Unknown case {case!r}, try --list")
        return [case]
    if category is not None:
        names = [n for n in cases if category.lower() in n.split("_", 1)[0]]
        if not names:
            raise ValueError(f"Unknown category {category!r}, try --list")
        return names
    return list(cases)


def build(engine, target, rustc, host, jobs, cases):
    env = os.environ.copy()
    for key in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTFLAGS"):
        env.pop(key, None)
    env["RUSTC"] = str(rustc)
    env["PATH"] = os.pathsep.join((str(rustc.parent), env["PATH"]))
    # Explicit --target keeps host-side build scripts and proc macros on stock rustc.
    # An empty encoded flag list also overrides user-configured target rustflags.
    env["CARGO_ENCODED_RUSTFLAGS"] = ""
    if engine == "whizzler":
        home = Path(env.get("WHIZZLER_HOME", Path.home() / ".whizzler")).resolve()
        env["WHIZZLER_HOME"] = str(home)
        default = home / "backend" / PLUGIN_NAME
        plugin = Path(env.get("WHIZZLER_BACKEND_PLUGIN", default)).resolve()
        if not plugin.is_file():
            raise FileNotFoundError(f"Missing {plugin}, set WHIZZLER_BACKEND_PLUGIN")
        print(f"Whizzler backend: {plugin}", file=sys.stderr, flush=True)
        env.update(
            RUSTC_BOOTSTRAP="1",
            WHIZZLER_BACKEND_PLUGIN=str(plugin),
            WHIZZLER_PLUGIN=str(plugin),
            WHIZZLER_POOL_OFF="1",
            WHIZZLER_STRICT="1",
            WHIZZLER_FALLBACK="forbid",
            CARGO_ENCODED_RUSTFLAGS=f"-Zcodegen-backend={plugin}",
        )
        env.setdefault("WHIZZLER_DAEMON_BIN", str(home / "bin" / f"whizzlerd-v2{EXE}"))
        if sys.platform == "win32":
            env["PATH"] = os.pathsep.join((str(plugin.parent), env["PATH"]))
        else:
            lib = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
            env[lib] = os.pathsep.join(filter(None, (str(rustc.parent.parent / "lib"), env.get(lib))))
    cmd = [
        str(rustc.with_name(f"cargo{EXE}")), "build", "--release", "--locked",
        "--target", host, "--target-dir", str(target), "--jobs", str(jobs), "--quiet",
    ]
    print(f"Building {engine} for {host}...", file=sys.stderr, flush=True)
    result = subprocess.run(cmd, cwd=HERE, env=env, stderr=subprocess.PIPE, text=True)
    # As in paired200, older Apple linkers can't read newer SDK architecture names.
    sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
    if (
        result.returncode and sys.platform == "darwin" and sdk.is_dir()
        and "libSystem" in result.stderr and "unknown architecture" in result.stderr
        and env.get("SDKROOT") != str(sdk)
    ):
        result = subprocess.run(
            cmd, cwd=HERE, env=dict(env, SDKROOT=str(sdk)), stderr=subprocess.PIPE, text=True
        )
    sys.stderr.write(result.stderr)
    result.check_returncode()
    binary = target / host / "release" / f"systems100{EXE}"
    names = subprocess.check_output([binary, "--list"], timeout=30, text=True).splitlines()
    if names != list(cases):
        raise ValueError(f"{engine} registry differs from checksums.txt")
    return binary


def run(binary, name, seed, repeat):
    output = subprocess.check_output(
        [binary, name, str(seed), str(repeat)], timeout=120, text=True
    )
    checksum, ns = map(int, output.split())
    if not 0 <= checksum < 2**64 or ns < 0:
        raise ValueError(f"invalid output {output!r}")
    return checksum, ns


def compare(binaries, name, seed, repeat, trials, golden):
    expected = golden if (seed, repeat) == (17, 1) else None
    order = list(binaries)
    times = {engine: [] for engine in order}
    # Pass zero checks all engines before sampling. Rotate the first engine each trial.
    for trial in range(trials + 1):
        for engine in order:
            checksum, ns = run(binaries[engine], name, seed, repeat)
            if expected is None:
                expected = checksum
            if checksum != expected:
                raise ValueError(f"{engine} pass {trial}: got {checksum}, expected {expected}")
            if trial:
                times[engine].append(ns)
        if trial:
            order = order[1:] + order[:1]
    medians = {e: statistics.median(t) / (1000 * repeat) for e, t in times.items() if t}
    return expected, medians


def run_counters(binary, name, seed, repeat):
    output = subprocess.check_output(
        [binary, "--counters", name, str(seed), str(repeat)], timeout=120, text=True
    ).strip()
    parts = output.split()
    if len(parts) != 6:
        raise ValueError(f"invalid counter output {output!r}")
    checksum = int(parts[0])
    ns = int(parts[1])
    if not 0 <= checksum < 2**64 or ns < 0:
        raise ValueError(f"invalid counter output {output!r}")
    sample = hw_metrics.HwSample(
        instructions=hw_metrics.parse_opt_int_field(parts[2]),
        cycles=hw_metrics.parse_opt_int_field(parts[3]),
        peak_rss_bytes=hw_metrics.parse_opt_int_field(parts[4]),
        elapsed_ns=ns,
        source=parts[5],
    )
    return checksum, ns, sample


def compare_counters(binaries, name, seed, repeat, hw_runs, expected, *, hw_agg="median",
                     hw_warmup=0, hw_backend="native", hw_repeats=None):
    if hw_runs <= 0:
        return {}
    callgrind = hw_metrics.resolve_hw_backend(hw_backend) == "callgrind"
    repeats = hw_repeats or (1 if callgrind else repeat)

    def measure(engine):
        binary = binaries[engine]
        if callgrind:
            out = hw_metrics.measure_callgrind(
                [str(binary), "--callgrind", name, str(seed), str(repeats)],
                toggle_collect="wz_s100_work_trampoline",
            )
            checksum, ns = map(int, out.stdout.split())
            if not 0 <= checksum < 2**64 or ns < 0:
                raise ValueError(f"invalid counter output {out.stdout!r}")
            return checksum, out.hw
        checksum, _, sample = run_counters(binary, name, seed, repeats)
        return checksum, sample

    return hw_metrics.compare_hw_runs(
        binaries, measure, expected if repeats == repeat else None,
        runs=hw_runs, warmup=hw_warmup, repeats=repeats, agg=hw_agg,
        scope="work_trampoline" if callgrind else "in_process",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List cases without compiling")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--case", help="Exact name, e.g. tokio_http_roundtrip")
    choice.add_argument("--category", help="Filter by group, e.g. json")
    parser.add_argument("--engines", default="llvm,whizzler", help="Comma-separated llvm,whizzler")
    parser.add_argument("--seed", nargs="+", type=int, default=[17])
    parser.add_argument(
        "--verify-seeds",
        nargs="+",
        type=int,
        default=[],
        help="Extra seeds to verify parity-only (0 timed trials) using the same built binaries",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Consecutive seeds per sample")
    parser.add_argument("--trials", type=int, default=6, help="Timed samples per engine and seed")
    parser.add_argument(
        "--hw-runs",
        type=int,
        default=hw_metrics.DEFAULT_HW_RUNS,
        help=f"Separate paired hardware-counter samples per engine (default: {hw_metrics.DEFAULT_HW_RUNS}, 0 disables)",
    )
    hw_metrics.add_hw_options(parser)
    parser.add_argument("--json", type=Path, help="Optional path to write JSON results")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Cargo jobs per engine")
    parser.add_argument("--verify-only", action="store_true", help="Check outputs without timing trials")
    args = parser.parse_args()
    cases = load_cases()
    try:
        names = select(cases, args.case, args.category)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        for i, name in enumerate(cases, 1):
            if name in names:
                print(f"{i:3}  {name}")
        return

    engines = [e.strip() for e in args.engines.split(",")]
    if not set(engines) <= set(ENGINES) or len(set(engines)) != len(engines):
        parser.error("Choose llvm, whizzler or both without duplicates")
    if not all(0 <= seed < 2**32 for seed in args.seed + args.verify_seeds):
        parser.error("Seeds must be unsigned 32-bit integers")
    if not 0 < args.repeat < 2**32 or args.trials < 1 or args.jobs < 1 or args.hw_runs < 0:
        parser.error("Use a positive u32 repeat count, positive trials/jobs, and non-negative hw-runs")
    if args.hw_warmup < 0 or not 0 <= args.hw_repeats < 2**32:
        parser.error("Use a non-negative --hw-warmup and a u32 --hw-repeats")
    args.hw_backend = hw_metrics.resolve_hw_backend(args.hw_backend)
    hw_repeats = args.hw_repeats or (1 if args.hw_backend == "callgrind" else args.repeat)
    trials = 0 if args.verify_only else args.trials
    hw_runs = 0 if args.verify_only else args.hw_runs
    rustc = Path(subprocess.check_output(
        ["rustup", "which", "--toolchain", TOOLCHAIN, "rustc"], text=True
    ).strip())
    version = subprocess.check_output([rustc, "-vV"], text=True)
    host = next(line.split()[1] for line in version.splitlines() if line.startswith("host:"))
    failures = 0
    json_rows = []
    # Cargo doesn't fingerprint the contents of a replaced codegen plugin.
    with tempfile.TemporaryDirectory(prefix="wz-systems100-") as tmp:
        with ThreadPoolExecutor(max_workers=len(engines)) as pool:
            builds = {
                e: pool.submit(build, e, Path(tmp) / e, rustc, host, args.jobs, cases)
                for e in engines
            }
            binaries = {e: job.result() for e, job in builds.items()}
        header = f"{'case':28} {'seed':>10} {'checksum':>20}"
        if trials:
            header += "".join(f" {e + '_us':>13}" for e in engines)
            if hw_runs:
                header += "".join(
                    f" {e + '_insns':>12} {e + '_cyc':>12} {e + '_ipc':>7} {e + '_rss':>8}"
                    for e in engines
                )
        print(header, flush=True)
        timed = []
        for name in names:
            for seed in args.seed:
                try:
                    checksum, times = compare(binaries, name, seed, args.repeat, trials, cases[name])
                    timed.append((name, seed, checksum, times))
                except (ValueError, subprocess.SubprocessError) as error:
                    failures += 1
                    print(f"FAIL {name} seed {seed}: {error}", file=sys.stderr, flush=True)

        def counters(name, seed, checksum):
            return compare_counters(
                binaries, name, seed, args.repeat, hw_runs, checksum, hw_agg=args.hw_agg,
                hw_warmup=args.hw_warmup, hw_backend=args.hw_backend, hw_repeats=hw_repeats,
            )

        # Only software counters can share CPUs. Finish all wall-clock trials first.
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            parallel = hw_runs and args.hw_backend == "callgrind"
            jobs = [pool.submit(counters, n, s, c) for n, s, c, _ in timed] if parallel else []
            for i, (name, seed, checksum, times) in enumerate(timed):
                try:
                    hw_summary = jobs[i].result() if parallel else counters(name, seed, checksum)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    failures += 1
                    print(f"FAIL {name} seed {seed}: {error}", file=sys.stderr, flush=True)
                    continue
                row = f"{name:28} {seed:10} {checksum:20}"
                row += "".join(f" {us:13.3f}" for us in times.values())
                if hw_summary:
                    for e in engines:
                        h = hw_summary.get(e, {})
                        ins = hw_metrics.format_count_compact(h.get("hw_instructions"))
                        cyc = hw_metrics.format_count_compact(h.get("hw_cycles"))
                        ipc_v = h.get("hw_ipc")
                        ipc = f"{ipc_v:.2f}" if isinstance(ipc_v, (int, float)) else "-"
                        rss = hw_metrics.format_rss_compact(h.get("peak_rss_kb"))
                        row += f" {ins:>12} {cyc:>12} {ipc:>7} {rss:>8}"
                print(row, flush=True)
                if args.json:
                    entry = {
                        "case": name,
                        "seed": seed,
                        "repeat": args.repeat,
                        "checksum": checksum,
                        "us": times,
                    }
                    if hw_summary:
                        entry["hw"] = hw_summary
                    json_rows.append(entry)
        verify_seeds = [s for s in args.verify_seeds if s not in args.seed]
        for name in names:
            for seed in verify_seeds:
                try:
                    checksum, _ = compare(binaries, name, seed, 1, 0, cases[name])
                except (ValueError, subprocess.SubprocessError) as error:
                    failures += 1
                    print(f"FAIL {name} verify-seed {seed}: {error}", file=sys.stderr, flush=True)
                    continue
                print(f"{name:28} {seed:10} {checksum:20}", flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        meta = hw_metrics.hw_meta(
            args, hw_repeats, (r.get("hw", {}).get("whizzler", {}) for r in json_rows),
        )
        args.json.write_text(
            json.dumps({"host": host, "engines": engines, "rows": json_rows, "hw_meta": meta}, indent=2) + "\n",
            encoding="utf-8",
        )
    total = len(names) * (len(args.seed) + len(verify_seeds))
    print(f"{total - failures}/{total} case/seed checks passed", file=sys.stderr)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error))
