"""Compare linked assembly, build time and checked kernel runtimes."""
import argparse
import collections
import csv
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

import disasm

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import hw_metrics  # noqa: E402

ROOT = HERE.parents[1]
NIGHTLY = "1.101.0"
FLAGS = ["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "-Ccodegen-units=1", "-Clto=off"]
EXE = ".exe" if sys.platform == "win32" else ""
BACKEND_NAME = (
    "rustc_codegen_whizzler_v2.dll"
    if sys.platform == "win32"
    else f"librustc_codegen_whizzler_v2.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
BACKEND = ROOT / "v2" / "crates" / "wz-mir" / "target" / "release" / BACKEND_NAME


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tools():
    rustc = Path(subprocess.check_output(["rustup", "which", "--toolchain", NIGHTLY, "rustc"],
                                         text=True).strip())
    version = subprocess.check_output([rustc, "-vV"], text=True)
    host = re.search(r"^host: (.+)$", version, re.M)[1]
    objdump = rustc.parents[1] / "lib/rustlib" / host / f"bin/llvm-objdump{EXE}"
    if not objdump.is_file():
        raise ValueError(f"Install llvm-tools for {NIGHTLY}: missing {objdump}")
    return rustc, version, objdump


def invoke(cmd, env, timeout=120):
    proc = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"{cmd[0]} exited {proc.returncode}: {proc.stderr.decode(errors='replace')[-4000:]}")
    return proc


def order(names, i):
    # Pair each order with its reverse. For three builds also rotate which
    # variant goes in the middle, so a full cycle uses all six orders.
    start = (i // 2) % len(names) if len(names) > 2 else 0
    rotated = names[start:] + names[:start]
    return rotated[::-1] if i % 2 else rotated


def compare(reference, actual, label):
    if reference != actual:
        for a, b in zip(reference.splitlines(), actual.splitlines()):
            if a != b:
                raise ValueError(f"{label} mismatch: reference {a!r}, got {b!r}")
        raise ValueError(f"{label} output length or final newline differs")


def pass_times(log):
    rows = []
    for line in log.splitlines():
        hit = re.match(r"\s*(\S+)\s+([\d.]+) ms\s+(\d+) runs\s+unchanged:\s+([\d.]+) ms\s+(\d+) runs", line)
        if hit:
            rows.append(dict(name=hit[1], ms=float(hit[2]), runs=int(hit[3]),
                             unchanged_ms=float(hit[4]), unchanged_runs=int(hit[5])))
    return rows


def build(args, dest, rustc, env, variants):
    commands, times = {}, {name: [] for name in variants}
    for name, (plugin, extra) in variants.items():
        sub = dest / name
        sub.mkdir()
        cmd = [rustc, *FLAGS, "--crate-type=rlib", HERE / "kernels.rs", "-o", sub / "libkernels.rlib"]
        if plugin:
            cmd.append(f"-Zcodegen-backend={plugin}")
            extra = dict(extra, RUSTC_BOOTSTRAP="1")
        commands[name] = cmd, dict(env, **extra)
    for i in range(args.compile_runs + 1):
        for name in order(list(variants), i):
            start = time.perf_counter_ns()
            invoke(*commands[name])
            elapsed = time.perf_counter_ns() - start
            if i:
                times[name].append(elapsed)
    driver_flags = []
    if args.sample_ms:
        sampler = dest / "sample.o"
        invoke(["cc", "-O2", "-std=c11", "-c", HERE / "sample.c", "-o", sampler], env)
        driver_flags = ["--cfg", "sampling", f"-Clink-arg={sampler}"]
    for name in variants:
        sub = dest / name
        # No backend flag on the driver. Time only the calls across the rlib boundary.
        invoke([rustc, *FLAGS, *driver_flags, HERE / "driver.rs", "--extern",
                f"kernels={sub / 'libkernels.rlib'}", "-o", sub / f"driver{EXE}"], env)
    return times


def diagnostics(dest, rustc, env, variants, args):
    # Run timing, verification and tracing after all measured compilations.
    # Note: WHIZZLER_OPT_TIME, WHIZZLER_VERIFY_EACH_PASS, WHIZZLER_PRINT_AFTER,
    # WHIZZLER_PRINT_FUNC, and WHIZZLER_OPT_DISABLE are legacy v1 hooks not yet
    # emitted/handled by `wz-mir`.
    timings = {}
    for name, (plugin, extra) in variants.items():
        if not plugin:
            continue
        sub = dest / name
        cmd = [rustc, *FLAGS, "--crate-type=rlib", f"-Zcodegen-backend={plugin}",
               HERE / "kernels.rs", "-o", sub / "diagnostic.rlib"]
        settings = dict(env, RUSTC_BOOTSTRAP="1", **extra)
        trace = invoke(cmd, dict(settings, WHIZZLER_TIME="1", WHIZZLER_OPT_TIME="1")).stderr.decode()
        (sub / "compiler.log").write_text(trace)
        passes = pass_times(trace)
        if not passes:
            if args.without:
                raise ValueError(f"no optimizer timings in {name}/compiler.log")
            timings[name] = []
        else:
            if args.without:
                ran = any(p["name"] == args.without and p["runs"] for p in passes)
                if ran != (name == "before"):
                    raise ValueError(f"expected {args.without} to run only in before, check {name}/compiler.log")
            timings[name] = passes
        verify = dict(settings, WHIZZLER_VERIFY_EACH_PASS="1")
        if args.trace_pass:
            verify["WHIZZLER_PRINT_AFTER"] = args.trace_pass
            if len(args.kernels) == 1:
                verify["WHIZZLER_PRINT_FUNC"] = args.kernels[0]
        ir = invoke(cmd, verify).stderr
        if args.trace_pass:
            (sub / "trace.ir").write_bytes(ir)
            if b"; after " not in ir and args.trace_pass != extra.get("WHIZZLER_OPT_DISABLE"):
                raise ValueError(f"no trace for {args.trace_pass} in {name}/trace.ir")
    return timings


def check_drivers(dest, env, names, selected):
    reference = None
    for name in names:
        cmd = [dest / name / f"driver{EXE}", "check", "1", "1", *selected]
        output = invoke(cmd, env).stdout
        if reference is None:
            reference = output
        else:
            compare(reference, output, name)
    found = sorted({line.split("\t")[0] for line in reference.decode().splitlines()})
    missing = set(selected) - set(found)
    if not found or missing:
        raise ValueError(f"unknown kernel(s): {sorted(missing)}")
    return found, len(reference.splitlines()), hashlib.sha256(reference).hexdigest()


def time_drivers(args, dest, env, names, kernels):
    results = {k: {name: [] for name in names} for k in kernels}
    repeats = max(1, (args.mib << 20) // args.size)
    expected = {}
    for i in range(args.runs + 1):
        for name in order(names, i):
            cmd = [dest / name / f"driver{EXE}", "run", str(args.size), str(repeats), *kernels]
            seen = set()
            for row in invoke(cmd, env).stdout.decode().splitlines():
                k, elapsed, answer = row.split("\t")
                if k in seen or k not in results or int(elapsed) <= 0:
                    raise ValueError(f"invalid measurement: {row}")
                seen.add(k)
                if expected.setdefault(k, answer) != answer:
                    raise ValueError(f"wrong result from {name}/{k}: {answer} vs {expected[k]}")
                if i:
                    results[k][name].append(int(elapsed) / repeats)
            if seen != set(kernels):
                raise ValueError(f"incomplete run for {name}: missing {set(kernels) - seen}")
    return repeats, expected, results


SIMD_KERNELS = (
    "wz_bit_distance", "wz_sum", "wz_count", "wz_digits", "wz_find", "wz_delimiters", "wz_min_plus",
)


def counter_summary(args, samples, repeats):
    # driver.rs calls the symbol once to compute the answer before starting native counters.
    callgrind = args.hw_backend == "callgrind"
    divisor = float(repeats + 1 if callgrind else repeats)
    metrics = hw_metrics.summarize_hw_samples(samples, divisor=divisor, agg=args.hw_agg)
    metrics.update(hw_scope="kernel_symbol" if callgrind else "in_process", hw_repeats=repeats)
    return metrics


def measure_counters(args, dest, env, names, kernels, repeats, expected):
    samples = {k: {name: [] for name in names} for k in kernels}
    if args.hw_runs == 0:
        return samples
    for i in range(-args.hw_warmup, args.hw_runs):
        for name in order(names, i):
            if args.hw_backend == "callgrind":
                driver = str(dest / name / f"driver{EXE}")
                for k in kernels:
                    outcome = hw_metrics.measure_callgrind(
                        [driver, "run", str(args.size), str(repeats), k], toggle_collect=k, env=env,
                    )
                    kernel, elapsed, answer = outcome.stdout.decode().strip().split("\t")
                    if kernel != k or int(elapsed) < 0 or answer != expected[k]:
                        raise ValueError(f"invalid Callgrind result from {name}/{k}: {outcome.stdout!r}")
                    if i >= 0:
                        samples[k][name].append(outcome.hw)
                continue
            cmd = [dest / name / f"driver{EXE}", "counters", str(args.size), str(repeats), *kernels]
            seen = set()
            for row in invoke(cmd, env).stdout.decode().splitlines():
                parts = row.split("\t")
                if len(parts) != 7:
                    raise ValueError(f"invalid counter measurement: {row}")
                k, elapsed, answer, insns_s, cyc_s, rss_s, source = parts
                if k in seen or k not in samples or int(elapsed) < 0:
                    raise ValueError(f"invalid counter measurement: {row}")
                seen.add(k)
                if expected[k] != answer:
                    raise ValueError(f"wrong result from {name}/{k} in counters pass: {answer} vs {expected[k]}")
                if i < 0:
                    continue
                samples[k][name].append(
                    hw_metrics.HwSample(
                        instructions=hw_metrics.parse_opt_int_field(insns_s),
                        cycles=hw_metrics.parse_opt_int_field(cyc_s),
                        peak_rss_bytes=hw_metrics.parse_opt_int_field(rss_s),
                        elapsed_ns=int(elapsed),
                        source=source,
                    )
                )
            if seen != set(kernels):
                raise ValueError(f"incomplete counter run for {name}: missing {set(kernels) - seen}")
    return samples


def profile(driver, env, kernel, size, ns, ms):
    if not ms:
        return collections.Counter()
    repeats = max(1, round(ms * 1e6 / ns))
    cmd = [driver, "profile", str(size), str(repeats), kernel]
    return collections.Counter(map(int, invoke(cmd, env).stdout.splitlines()))


def analyze(args, dest, env, objdump, names, times, hw_samples=None, repeats=1):
    symbols = [("_" if sys.platform == "darwin" else "") + k for k in times]
    rows, reference = {}, {}
    for name in names:
        sub = dest / name
        driver = sub / f"driver{EXE}"
        archive = list(disasm.disassemble(objdump, sub / "libkernels.rlib", sub / "objects.s"))
        objects = {symbol: body for symbol, _, body in archive if symbol in set(symbols)}
        if sys.platform == "win32":
            # MSVC PE executables strip COFF symbol tables; read exact kernel code from the rlib.
            bodies = dict(objects)
        else:
            linked = disasm.disassemble(objdump, driver, sub / "instructions.s", symbols)
            bodies = {symbol: body for symbol, _, body in linked}
        if set(symbols) != set(bodies):
            raise ValueError(f"unexpected or missing symbols in {driver}: {set(symbols) ^ set(bodies)}")
        for k, symbol in zip(times, symbols):
            body, padding = disasm.kernel_extent(bodies[symbol], objects.get(symbol, []))
            ns = times[k][name]
            end = 0
            for inst in body:
                if inst.offset != end:
                    raise ValueError(f"incomplete disassembly of {name}/{k} at +{end:x}")
                end += len(inst.encoding) // 2
            samples = profile(driver, env, k, args.size, median(ns), args.sample_ms)
            hits = {i.offset: samples[i.offset] for i in body if samples[i.offset]}
            if args.sample_ms and not hits:
                raise ValueError(f"no samples mapped to {name}/{k}. Increase --sample-ms or use 0.")
            (sub / f"{k}.s").write_text(disasm.annotated(body, hits))
            metrics = dict(**disasm.summary(body), ns=ns, median_ns=median(ns), link_padding_bytes=padding,
                           p95_ns=sorted(ns)[math.ceil(.95 * len(ns)) - 1],
                           samples=hits, outside=sum(samples.values()) - sum(hits.values()))
            if hw_samples is not None and hw_samples.get(k, {}).get(name):
                metrics.update(counter_summary(args, hw_samples[k][name], repeats))
            if hits:
                peak = max(body, key=lambda i: hits.get(i.offset, 0))
                metrics["peak"] = dict(offset=peak.offset, op=peak.op, hits=hits[peak.offset])
            rows.setdefault(k, {})[name] = metrics
            lines = [i.normalized() + "\n" for i in body]
            if name == "llvm" or name == "before":
                reference[k] = lines
            elif name == "whizzler":
                base = "before" if "before" in names else "llvm"
                metrics["changed"] = reference[k] != lines
                delta = difflib.unified_diff(reference[k], lines, f"{base}/{k}", f"{name}/{k}")
                (sub / f"{k}.diff").write_text("".join(delta))
    return rows


def wins(new, old):
    return sum(a < b for a, b in zip(new, old))


def report(result):
    names = list(result["builds"])
    base = "before" if "before" in names else "llvm"
    lines = ["# Assembly and execution", "",
             f"{result['checks']:,} output checks per build. Input {result['size']:,} bytes. "
             f"{result['runs']} paired runs of {result['repeats']:,} calls each.",
             "LLVM is the stock Rust compiler backend. Whizzler is the candidate.", ""]
    if result["without"]:
        lines.append(f"The candidate has `{result['without']}` disabled. Before has all passes.\n")
    elif base == "before":
        lines.append("Before is the saved Whizzler backend.\n")
    builds = result["builds"]
    lines += ["## Compile time", "",
              f"Median of {len(builds[base]['ns'])} builds of the whole kernel library. "
              "The driver, sampling and diagnostics are separate.", "",
              "| Build | Compile time | Selected functions |", "|---|---:|---:|"]
    for name, info in builds.items():
        total = sum(row[name]["bytes"] for row in result["kernels"].values())
        lines.append(f"| {name} | {median(info['ns']) / 1e6:.2f} ms | {total:,} bytes |")
    lines += ["", "## Execution", "",
              f"Sorted by extra time per call relative to {base}. Each cell shows "
              "median nanoseconds, static instructions and decoded bytes. Negative change is faster. "
              "Wins count pairs where the candidate took less time.", "",
              "| Function | " + " | ".join(names) + " | Time change | Wins | Assembly |",
              "|---|" + "---:|" * (len(names) + 2) + "---|"]

    def gap(item):
        return item[1]["whizzler"]["median_ns"] - item[1][base]["median_ns"]

    for k, builds in sorted(result["kernels"].items(), key=gap, reverse=True):
        cells = []
        for name, info in builds.items():
            title = f"{info['median_ns']:.1f} / {info['instructions']} / {info['bytes']}"
            cells.append(f"[{title}]({name}/{k}.s)")
        new, old = builds["whizzler"], builds[base]
        diff = new["median_ns"] / old["median_ns"] - 1
        paired = wins(new["ns"], old["ns"])
        link = f"[diff](whizzler/{k}.diff)" if new["changed"] else "same"
        lines.append(f"| {k} | {' | '.join(cells)} | {diff:+.1%} | {paired}/{result['runs']} | {link} |")
    has_hw = any(
        info.get("hw_instructions") is not None
        or info.get("hw_cycles") is not None
        or info.get("peak_rss_kb") is not None
        for builds in result["kernels"].values()
        for info in builds.values()
    )
    if has_hw:
        lines += ["", "## Hardware counters", "",
                  f"Separate counter pass (per-call {result.get('hw_meta', {}).get('agg', 'median')} instructions / CPU cycles / IPC / median peak RSS).",
                  "",
                  "| Function | " + " | ".join(names) + " | Insns change |",
                  "|---|" + "---:|" * (len(names) + 1)]
        for k, builds in sorted(result["kernels"].items(), key=gap, reverse=True):
            cells = []
            for name in names:
                info = builds[name]
                ins = hw_metrics.format_count_compact(info.get("hw_instructions"))
                cyc = hw_metrics.format_count_compact(info.get("hw_cycles"))
                ipc_v = info.get("hw_ipc")
                ipc = f"{ipc_v:.2f}" if isinstance(ipc_v, (int, float)) else "-"
                rss = hw_metrics.format_rss_compact(info.get("peak_rss_kb"))
                cells.append(f"{ins} / {cyc} / {ipc} / {rss}")
            ni = builds["whizzler"].get("hw_instructions")
            oi = builds[base].get("hw_instructions")
            delta_s = f"{(ni / oi - 1):+.1%}" if isinstance(ni, (int, float)) and isinstance(oi, (int, float)) and oi > 0 else "-"
            lines.append(f"| {k} | {' | '.join(cells)} | {delta_s} |")
    if result["sample_ms"]:
        lines += ["", "## Most sampled Whizzler instructions", "",
                  "Counts show where the processor was interrupted in a separate run. A stall can show up "
                  "on a later instruction. The listings include every decoded instruction.", "",
                  "| Function | Offset | Operation | Hits | In function | Outside |",
                  "|---|---:|---|---:|---:|---:|"]
        for k, builds in result["kernels"].items():
            item = builds["whizzler"]
            peak = item["peak"]
            lines.append(f"| [{k}](whizzler/{k}.s) | +0x{peak['offset']:x} | `{peak['op']}` | "
                         f"{peak['hits']} | {sum(item['samples'].values())} | {item['outside']} |")
    if any(result["passes"].values()):
        lines += ["", "## Optimizer diagnostics", "",
                  "Separate candidate build. Pass work sums across threads. An unchanged run may still be necessary.",
                  "", "| Pass | Total ms | Runs | Unchanged ms | Unchanged runs |", "|---|---:|---:|---:|---:|"]
        for p in result["passes"]["whizzler"][:10]:
            lines.append(f"| {p['name']} | {p['ms']:.2f} | {p['runs']} | {p['unchanged_ms']:.2f} | {p['unchanged_runs']} |")
        lines.append("")
        for name in result["passes"]:
            log = f"[{name} compiler log]({name}/compiler.log)"
            if result["trace_pass"] and not (name == "whizzler" and result["trace_pass"] == result["without"]):
                log += f" and [intermediate code after {result['trace_pass']}]({name}/trace.ir)"
            lines.append(f"- {log}")
    elif result["passes"]:
        lines += ["", "## Optimizer diagnostics", "",
                  "No per-pass optimizer timings emitted by the candidate backend "
                  "(`WHIZZLER_OPT_TIME` is not yet wired in `wz-mir`)."]
    lines += ["", "[Raw data](results.json) includes all runs, per-build optimizer timings, hashes and opcode counts.",
              "Byte totals exclude confirmed linker padding. Instruction counts exclude unknown and data rows."]
    return "\n".join(lines) + "\n"


def positive(text):
    n = int(text)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def index_binary(objdump, binary, dest, profile=None):
    binary = binary.resolve(strict=True)
    binary_hash = digest(binary)
    rows = disasm.inventory(objdump, binary, dest, profile)
    if digest(binary) != binary_hash:
        raise ValueError(f"{binary} changed during disassembly")
    meta = dict(binary=binary.name, sha256=binary_hash, bytes=binary.stat().st_size,
                profile_sha256=digest(profile) if profile else None, symbols=len(rows),
                instructions=sum(r["instructions"] for r in rows), unknown=sum(r["unknown"] for r in rows))
    (dest / "binary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{binary.name} has {len(rows)} symbols, {meta['instructions']:,} instructions "
          f"and {meta['unknown']:,} undecoded or data rows.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory (defaults to a unique bench/out directory)")
    parser.add_argument("--binary", type=Path, help="only index the assembly in this existing executable")
    parser.add_argument("--profile", type=Path, help="rank --binary symbols using a matching macOS sample report")
    parser.add_argument("--backend", type=Path, default=BACKEND, help="Whizzler backend library")
    change = parser.add_mutually_exclusive_group()
    change.add_argument("--baseline", type=Path, help="saved backend, or earlier executable with --binary")
    change.add_argument("--without", help="compare with a candidate that disables this optimizer pass")
    parser.add_argument("--trace-pass", help="also save intermediate code after a named optimizer pass")
    parser.add_argument("--runs", type=positive, default=12)
    parser.add_argument(
        "--hw-runs",
        type=int,
        default=hw_metrics.DEFAULT_HW_RUNS,
        help=f"separate paired hardware-counter runs per build, 0 disables (default {hw_metrics.DEFAULT_HW_RUNS})",
    )
    hw_metrics.add_hw_options(parser)
    parser.add_argument("--compile-runs", type=positive, default=6)
    parser.add_argument("--size", type=positive, default=65536, help="input bytes")
    parser.add_argument("--mib", type=positive, default=32, help="approximate MiB per case per run")
    parser.add_argument("--sample-ms", type=int, default=0 if sys.platform == "win32" else 400,
                        help="separate sampling time per kernel, 0 disables")
    parser.add_argument("kernels", nargs="*", help="exact function names (default all)")
    args = parser.parse_args()
    if not 0 <= args.sample_ms <= 10000:
        parser.error("--sample-ms must be between 0 and 10000")
    if min(args.hw_runs, args.hw_warmup, args.hw_repeats) < 0:
        parser.error("--hw-runs, --hw-warmup and --hw-repeats must be >= 0")
    if args.binary and (args.kernels or args.without or args.trace_pass):
        parser.error("--binary indexes an existing executable and cannot compile kernels")
    if args.profile and not args.binary:
        parser.error("--profile requires --binary")
    rustc, version, objdump = tools()
    if args.out:
        dest = args.out.resolve()
        dest.mkdir(parents=True)
    else:
        parent = ROOT / "bench/out"
        parent.mkdir(parents=True, exist_ok=True)
        dest = Path(tempfile.mkdtemp(dir=parent, prefix="assembly-"))
    print(f"Results: {dest}", flush=True)
    if args.binary:
        rows = index_binary(objdump, args.binary, dest, args.profile)
        if args.baseline:
            (dest / "before").mkdir()
            before = index_binary(objdump, args.baseline, dest / "before")
            counts = disasm.compare_binaries(dest, before, rows)
            print("changes.csv  " + ", ".join(f"{n} {label}" for label, n in counts.items()))
        if args.profile:
            # External work such as file reads can dominate the profile.
            with (dest / "hot.csv").open(newline="") as hot:
                for row in list(csv.DictReader(hot))[:10]:
                    location = row["assembly"] or row["image"]
                    print(f"{row['samples']:>6} samples  {location}  {row['symbol'][:120]}")
        else:
            for row in rows[:10]:
                print(f"{row['bytes']:8} bytes  {row['symbol'][:120]}")
        return
    plugin = args.backend.resolve(strict=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("RUSTUP_HOME", "CARGO_HOME")
        or not k.startswith(("WHIZZLER", "__WHIZZLER", "RUST", "KACHE_"))
    }
    path_parts = [str(rustc.parent)] + ([] if sys.platform == "win32" else ["/usr/bin"]) + [env.get("PATH", "")]
    env["PATH"] = os.pathsep.join(p for p in path_parts if p)
    env["WHIZZLER_GENERIC_CACHE"] = "0"
    variants = {"llvm": (None, {})}
    if args.baseline or args.without:
        variants["before"] = ((args.baseline or plugin).resolve(strict=True), {})
    variants["whizzler"] = (plugin, {"WHIZZLER_OPT_DISABLE": args.without} if args.without else {})
    inputs = [HERE / file for file in ("kernels.rs", "driver.rs", "sample.c")] + [HERE.parent / "hw_counters.rs"]
    hashes = {p: digest(p) for p in inputs + [v[0] for v in variants.values() if v[0]]}
    compile_ns = build(args, dest, rustc, env, variants)
    kernels, checks, output_hash = check_drivers(dest, env, variants, args.kernels)
    passes = diagnostics(dest, rustc, env, variants, args)
    for path, before in hashes.items():
        if before != digest(path):
            raise ValueError(f"{path} changed during compilation")
    repeats, expected, times = time_drivers(args, dest, env, list(variants), kernels)
    args.hw_backend = hw_metrics.resolve_hw_backend(args.hw_backend)
    hw_repeats = args.hw_repeats or (1 if args.hw_backend == "callgrind" else repeats)
    hw_samples = measure_counters(args, dest, env, list(variants), kernels, hw_repeats, expected)
    builds = {name: dict(ns=compile_ns[name], backend_sha256=hashes.get(path),
                         driver_sha256=digest(dest / name / f"driver{EXE}")) for name, (path, _) in variants.items()}
    result = dict(rustc=version, platform=platform.platform(), flags=FLAGS, source_sha256={p.name: hashes[p] for p in inputs},
                  builds=builds, runs=args.runs, hw_runs=args.hw_runs, repeats=repeats, size=args.size, checks=checks,
                  sample_ms=args.sample_ms, output_sha256=output_hash, answers=expected,
                  without=args.without, passes=passes, trace_pass=args.trace_pass,
                  kernels=analyze(args, dest, env, objdump, list(variants), times, hw_samples=hw_samples, repeats=hw_repeats))
    result["hw_meta"] = hw_metrics.hw_meta(
        args, hw_repeats, (result["kernels"].get(k, {}).get("whizzler", {}) for k in SIMD_KERNELS),
    )
    (dest / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = report(result)
    (dest / "report.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        sys.exit(f"assembly: {error}")
