#!/usr/bin/env python3
"""Build, verify, and time standalone Rust (LLVM & Whizzler) and Blood benchmarks in bench/paired200/."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import hw_metrics  # noqa: E402

REPO_ROOT = HERE.parents[1]
MANIFEST_PATH = HERE / "manifest.json"
EXE = ".exe" if sys.platform == "win32" else ""
ENGINE_LABELS = {
    "llvm": "Rust (LLVM)",
    "blood": "Blood",
    "whizzler": "Whizzler",
}


def load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def select_cases(manifest, case=None, category=None):
    if case is not None:
        by_name = {e["name"]: e for e in manifest}
        if case not in by_name:
            raise SystemExit(f"Unknown case {case!r}. Run --list to see all 200 benchmarks.")
        return [by_name[case]]
    if category is not None:
        needle = category.lower()
        selected = [e for e in manifest if needle in e["category"].lower()]
        if not selected:
            raise SystemExit(f"No benchmarks matched category {category!r}.")
        return selected
    return list(manifest)


def find_rustc():
    if os.environ.get("RUSTC"):
        return os.environ["RUSTC"]
    for toolchain in ("1.101.0", "nightly-2026-11-13", "stable"):
        proc = subprocess.run(
            ["rustup", "which", "--toolchain", toolchain, "rustc"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    found = shutil.which("rustc")
    if not found:
        raise FileNotFoundError("rustc not found; set RUSTC or install via rustup.")
    return found


def find_blood():
    cand = os.environ.get("BLOOD") or shutil.which("blood") or str(Path.home() / f".blood/bin/blood{EXE}")
    if not Path(cand).is_file():
        raise FileNotFoundError(f"blood compiler not found at {cand}; set BLOOD.")
    return str(cand)


def _plugin_leaf():
    if sys.platform == "win32":
        return "rustc_codegen_whizzler_v2.dll"
    return "librustc_codegen_whizzler_v2.dylib" if sys.platform == "darwin" else "librustc_codegen_whizzler_v2.so"


def _core_leaf():
    if sys.platform == "win32":
        return "whizzler_core.dll"
    return "libwhizzler_core.dylib" if sys.platform == "darwin" else "libwhizzler_core.so"


def find_whizzler_plugin():
    if os.environ.get("WHIZZLER_BACKEND_PLUGIN"):
        plugin = Path(os.environ["WHIZZLER_BACKEND_PLUGIN"])
        if plugin.is_file():
            return str(plugin)
        raise FileNotFoundError(f"Missing Whizzler backend plugin at {plugin}; set WHIZZLER_BACKEND_PLUGIN.")
    home = Path(os.environ.get("WHIZZLER_HOME") or (Path.home() / ".whizzler"))
    leaf = _plugin_leaf()
    candidates = [
        home / "backend" / leaf,
        REPO_ROOT / "v2" / "crates" / "wz-mir" / "target" / "release" / leaf,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(
        f"Missing Whizzler backend plugin at {candidates[0]}; set WHIZZLER_BACKEND_PLUGIN."
    )


def find_whizzler_core(plugin_path):
    if os.environ.get("WHIZZLER_CORE_LIB"):
        p = Path(os.environ["WHIZZLER_CORE_LIB"])
        return str(p) if p.is_file() else None
    home = Path(os.environ.get("WHIZZLER_HOME") or (Path.home() / ".whizzler"))
    leaf = _core_leaf()
    plugin = Path(plugin_path)
    for cand in (
        plugin.parent / leaf,
        plugin.parent.parent / leaf,
        home / "backend" / leaf,
        REPO_ROOT / "target" / "release" / leaf,
    ):
        if cand.is_file():
            return str(cand)
    return None


def run_build(cmd, cwd, env):
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if res.returncode == 0:
        return
    sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
    err = res.stdout + res.stderr
    if (
        sys.platform == "darwin"
        and "libSystem" in err
        and "unknown architecture" in err
        and sdk.is_dir()
        and env.get("SDKROOT") != str(sdk)
    ):
        retry_env = dict(env, SDKROOT=str(sdk))
        retry = subprocess.run(cmd, cwd=cwd, env=retry_env, capture_output=True, text=True)
        if retry.returncode == 0:
            return
        err = retry.stdout + retry.stderr
    raise RuntimeError(f"Build failed ({' '.join(map(str, cmd))}):\n{err}")


def build_case(case_name, engines, work_root, tool_cfg):
    src_dir = HERE / case_name
    case_work = work_root / case_name
    case_work.mkdir(parents=True, exist_ok=True)
    binaries = {}

    if "llvm" in engines:
        out_bin = case_work / f"llvm{EXE}"
        cmd = [
            tool_cfg["rustc"],
            "--edition=2024",
            "-Copt-level=3",
            str(src_dir / "main.rs"),
            "-o",
            str(out_bin),
        ]
        run_build(cmd, cwd=case_work, env=tool_cfg["base_env"])
        binaries["llvm"] = out_bin

    if "blood" in engines:
        shutil.copyfile(src_dir / "package.blood", case_work / "package.blood")
        shutil.copytree(src_dir / "src", case_work / "src")
        out_bin = case_work / f"blood{EXE}"
        cmd = [
            tool_cfg["blood"],
            "build",
            "--release",
            "--opt",
            "3",
            "-o",
            str(out_bin),
        ]
        run_build(cmd, cwd=case_work, env=tool_cfg["base_env"])
        binaries["blood"] = out_bin

    if "whizzler" in engines:
        out_bin = case_work / f"whizzler{EXE}"
        cmd = [
            tool_cfg["rustc"],
            "--edition=2024",
            "-Copt-level=3",
            f"-Zcodegen-backend={tool_cfg['plugin']}",
            str(src_dir / "main.rs"),
            "-o",
            str(out_bin),
        ]
        run_build(cmd, cwd=case_work, env=tool_cfg["whizzler_env"])
        binaries["whizzler"] = out_bin

    return binaries


def run_binary(binary, seed, repeat):
    out = subprocess.check_output([str(binary), str(seed), str(repeat)], text=True, timeout=120).strip()
    parts = out.split()
    if len(parts) != 2:
        raise ValueError(f"Unexpected output from {binary}: {out!r}")
    return int(parts[0]), int(parts[1])


def prepare_tools(engines):
    base_env = os.environ.copy()
    cfg = {"base_env": base_env}
    if "whizzler" in engines or "llvm" in engines:
        cfg["rustc"] = find_rustc()
    if "whizzler" in engines:
        plugin = find_whizzler_plugin()
        core_lib = find_whizzler_core(plugin)
        cfg["plugin"] = plugin
        home = Path(os.environ.get("WHIZZLER_HOME") or (Path.home() / ".whizzler"))
        sysroot = Path(subprocess.check_output([cfg["rustc"], "--print", "sysroot"], text=True).strip())
        w_env = dict(
            base_env,
            RUSTC_BOOTSTRAP="1",
            WHIZZLER_BACKEND_PLUGIN=plugin,
            WHIZZLER_PLUGIN=plugin,
            WHIZZLER_POOL_OFF="1",
            WHIZZLER_STRICT="1",
            WHIZZLER_FALLBACK="forbid",
        )
        if core_lib:
            w_env["WHIZZLER_CORE_LIB"] = core_lib
        w_env.setdefault("WHIZZLER_DAEMON_BIN", str(home / "bin" / f"whizzlerd-v2{EXE}"))
        if sys.platform == "win32":
            extra_dirs = [str(Path(plugin).parent), str(sysroot / "bin"), str(sysroot / "lib")]
            if core_lib:
                extra_dirs.insert(0, str(Path(core_lib).parent))
            w_env["PATH"] = os.pathsep.join(filter(None, (*extra_dirs, base_env.get("PATH"))))
        else:
            lib_dir = str(sysroot / "lib")
            lib_key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
            w_env[lib_key] = os.pathsep.join(filter(None, (lib_dir, str(Path(plugin).parent), base_env.get(lib_key))))
        cfg["whizzler_env"] = w_env
    if "blood" in engines:
        cfg["blood"] = find_blood()
    return cfg


def collect_counters(args, built, rows, repeats):
    """Run after all timing trials. Each worker owns a case and all its seeds."""
    callgrind = args.hw_backend == "callgrind"
    by_case = {}
    for row in rows:
        by_case.setdefault(row["name"], []).append(row)

    def collect_case(name):
        binaries = built[name]
        symbols = {}
        if callgrind:
            for engine, binary in binaries.items():
                pattern = r"^_?main$" if engine == "blood" else hw_metrics.RUST_MAIN
                symbols[engine] = hw_metrics.resolve_elf_symbol(binary, pattern)

        def measure(engine):
            cmd = [str(binaries[engine]), str(seed), str(repeats)]
            if callgrind:
                out = hw_metrics.measure_callgrind(cmd, toggle_collect=symbols[engine])
            else:
                out = hw_metrics.measure_subprocess(cmd)
            checksum, ns = map(int, out.stdout.split())
            if ns < 0:
                raise ValueError(f"invalid counter output from {engine}: {out.stdout!r}")
            return checksum, out.hw

        for row in by_case[name]:
            seed = row["seed"]
            expected = row["checksum"] if repeats == row["repeat"] else None
            try:
                row["hw"] = hw_metrics.compare_hw_runs(
                    binaries, measure, expected, runs=args.hw_runs, warmup=args.hw_warmup,
                    repeats=repeats, agg=args.hw_agg,
                    scope="main_symbol" if callgrind else "process_external",
                )
            except ValueError as error:
                raise ValueError(f"{name} seed {seed}: {error}") from error

    if callgrind:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            list(pool.map(collect_case, by_case))
    else:
        for name in by_case:
            collect_case(name)


def main():
    parser = argparse.ArgumentParser(description="Run standalone paired200 Rust & Blood benchmarks.")
    parser.add_argument("--list", action="store_true", help="List all benchmarks and exit.")
    parser.add_argument("--case", help="Run a single benchmark by folder name (e.g. mandelbrot).")
    parser.add_argument("--category", help="Filter benchmarks by category name substring.")
    parser.add_argument(
        "--engines",
        default="llvm,blood,whizzler",
        help="Comma-separated engines to compare (llvm,blood,whizzler).",
    )
    parser.add_argument("--seed", nargs="+", type=int, default=[17], help="Starting seed(s).")
    parser.add_argument("--repeat", type=int, default=1, help="Consecutive seeds per timed call.")
    parser.add_argument("--trials", type=int, default=6, help="Alternating trials per seed.")
    parser.add_argument("--hw-runs", type=int, default=0, help="Separate counter passes per engine")
    hw_metrics.add_hw_options(parser)
    parser.add_argument("--verify-only", action="store_true", help="Build and check checksum parity only.")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel build jobs.")
    parser.add_argument("--json", help="Optional path to write per-case JSON results and summary.")
    args = parser.parse_args()

    manifest = load_manifest()
    cases = select_cases(manifest, case=args.case, category=args.category)

    if args.list:
        for e in cases:
            print(f"{e['id']:3d}  {e['name']:24s}  {e['category']}")
        return

    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    for e in engines:
        if e not in ENGINE_LABELS:
            raise SystemExit(f"Unknown engine {e!r}; choose from {', '.join(ENGINE_LABELS)}.")

    if min(args.hw_runs, args.hw_warmup, args.hw_repeats) < 0:
        parser.error("--hw-runs, --hw-warmup and --hw-repeats must be >= 0")
    args.hw_backend = hw_metrics.resolve_hw_backend(args.hw_backend)
    hw_repeats = args.hw_repeats or (1 if args.hw_backend == "callgrind" else max(args.repeat, 10))
    tool_cfg = prepare_tools(engines)

    with tempfile.TemporaryDirectory(prefix="wz-paired200-") as tmp:
        work_root = Path(tmp)
        built = {}
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {
                pool.submit(build_case, entry["name"], engines, work_root, tool_cfg): entry["name"]
                for entry in cases
            }
            for fut in as_completed(futs):
                name = futs[fut]
                built[name] = fut.result()

        header = f"{'name':24s} {'seed':>5s} {'checksum':>12s} " + " ".join(
            f"{e + '_us':>12s}" for e in engines
        )
        print(header)
        print("-" * len(header))

        rows = []
        for entry in cases:
            name = entry["name"]
            bins = built[name]
            for seed in args.seed:
                if args.verify_only:
                    checksums = {}
                    times = {}
                    for eng in engines:
                        chk, ns = run_binary(bins[eng], seed, args.repeat)
                        checksums[eng] = chk
                        times[eng] = ns
                    if len(set(checksums.values())) != 1:
                        raise SystemExit(f"Checksum mismatch on {name} seed {seed}: {checksums}")
                    chk = next(iter(checksums.values()))
                    med_us = {e: times[e] / 1000.0 for e in engines}
                    row = f"{name:24s} {seed:5d} {chk:12d} " + " ".join(
                        f"{med_us[e]:12.1f}" for e in engines
                    )
                    print(row, flush=True)
                else:
                    expected = None
                    for eng in engines:
                        chk, _ = run_binary(bins[eng], seed, args.repeat)
                        if expected is None:
                            expected = chk
                        elif chk != expected:
                            raise SystemExit(f"Checksum mismatch on {name} seed {seed}: {eng} got {chk} != {expected}")
                    samples = {eng: [] for eng in engines}
                    for trial in range(args.trials):
                        order = engines[trial % len(engines) :] + engines[: trial % len(engines)]
                        for eng in order:
                            chk, ns = run_binary(bins[eng], seed, args.repeat)
                            if chk != expected:
                                raise SystemExit(f"Checksum drift on {name} seed {seed} trial {trial}: {eng}")
                            samples[eng].append(ns)
                    med_us = {e: statistics.median(samples[e]) / 1000.0 / args.repeat for e in engines}
                    row = f"{name:24s} {seed:5d} {expected:12d} " + " ".join(
                        f"{med_us[e]:12.1f}" for e in engines
                    )
                    print(row, flush=True)
                    chk = expected
                rows.append({"id": entry["id"], "name": name, "category": entry["category"],
                             "seed": seed, "repeat": args.repeat, "checksum": chk, "median_us": med_us})

        if args.hw_runs and not args.verify_only:
            collect_counters(args, built, rows, hw_repeats)

        if args.json:
            summary = {"count": len(rows), "engines": list(engines), "platform": sys.platform}
            summary["hw_meta"] = hw_metrics.hw_meta(
                args, hw_repeats, (r.get("hw", {}).get("whizzler", {}) for r in rows),
            )
            if "llvm" in engines and "whizzler" in engines and rows:
                tot_llvm = sum(r["median_us"]["llvm"] for r in rows)
                tot_wz = sum(r["median_us"]["whizzler"] for r in rows)
                ratios = [r["median_us"]["llvm"] / r["median_us"]["whizzler"] for r in rows if r["median_us"]["whizzler"] > 0]
                wins = sum(1 for r in rows if r["median_us"]["whizzler"] < r["median_us"]["llvm"])
                summary.update({
                    "total_llvm_ms": round(tot_llvm / 1000.0, 3),
                    "total_whizzler_ms": round(tot_wz / 1000.0, 3),
                    "total_speedup": round(tot_llvm / tot_wz, 4) if tot_wz > 0 else None,
                    "median_speedup": round(statistics.median(ratios), 4) if ratios else None,
                    "whizzler_wins": wins,
                    "llvm_wins": len(rows) - wins,
                })
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")
            print(f"\nSummary: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
