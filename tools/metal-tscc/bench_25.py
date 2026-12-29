#!/usr/bin/env python3
"""
Comprehensive Compile-Time & Runtime Parse-Speed Benchmark for metal-tscc
across ALL 25 real production tree-sitter grammars (4.61M LOC, 160.28 MB / 152.85 MiB).

Benchmarks:
  1. Compile time (all 25 grammars):
     - metal-tscc --batch warm-slab (in-memory, --no-write)
     - metal-tscc --batch warm-slab (+ 25 .o files written)
     - metal-tscc --batch cold (disk read -> Metal GPU -> 25 .o files)
     - metal-tscc -c per-file CLI (10-way parallel & sequential)
     - Apple clang -O0 (10-core parallel)
     - Apple clang -O2 (10-core parallel)
  2. Runtime parse speed (real large source files linked against tree-sitter-0.26.13):
     - Rust   (Whizzler v2/crates/wz-ir/src/*.rs)
     - C      (tree-sitter-0.26.13/src/parser.c + lexer.c + query.c)
     - C++    (Whizzler tools/metal-c-compiler + tools/metal-tscc C++ sources)
     - Python (Whizzler bench/multi_tool.py + bench/runtime_arena.py)
     Comparing metal-tscc vs Apple clang -O0 vs Apple clang -O2, verifying 100% S-expr parity!
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(TOOL_DIR))
METAL_TSCC = os.path.join(TOOL_DIR, "build", "metal-tscc")
DRIVER_C = os.path.join(TOOL_DIR, "tests", "driver.c")

CARGO_REG = os.path.expanduser("~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f")
TS_RUNTIME_DIR = os.path.join(CARGO_REG, "tree-sitter-0.26.13")
TS_LIB_C = os.path.join(TS_RUNTIME_DIR, "src", "lib.c")
TS_INC_DIR = os.path.join(TS_RUNTIME_DIR, "include")
TS_SRC_DIR = os.path.join(TS_RUNTIME_DIR, "src")


def discover_grammars():
    files = sorted(glob.glob(os.path.join(CARGO_REG, "tree-sitter-*", "**", "parser.c"), recursive=True))
    grammars = []
    for f in files:
        if "/tree-sitter-0." in f:
            continue
        with open(f, "rb") as fh:
            data = fh.read()
        lines = data.count(b"\n")
        m_fn = re.search(rb"const TSLanguage \*(tree_sitter_\w+)\(void\)", data[-8192:])
        src_dir = os.path.dirname(f)
        scanner_c = os.path.join(src_dir, "scanner.c")
        grammars.append({
            "rel": os.path.relpath(f, CARGO_REG),
            "parser_c": f,
            "src_dir": src_dir,
            "scanner_c": scanner_c if os.path.exists(scanner_c) else None,
            "fn_name": m_fn.group(1).decode(),
            "size": len(data),
            "lines": lines,
        })
    return grammars


def run_cmd(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)


def bench_parallel_compiler(grammars, out_dir, builder_fn, workers=10):
    os.makedirs(out_dir, exist_ok=True)
    # Sort largest-first (LPT scheduling) to minimize tail stragglers on 10 CPU cores!
    ordered = sorted(enumerate(grammars), key=lambda x: x[1]["size"], reverse=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda ig: run_cmd(builder_fn(ig[0], ig[1], out_dir)), ordered))
    return (time.perf_counter() - t0) * 1000.0


def parse_batch_metric(stdout, section_prefix):
    idx = stdout.find(section_prefix)
    if idx < 0:
        return None, None
    sub = stdout[idx:]
    m = re.search(r"TOTAL:\s+([0-9.]+)\s+ms wall\s+\(\s*([0-9.]+)\s+ms GPU\)", sub)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def concat_files(paths, out_path):
    total_lines = 0
    total_bytes = 0
    with open(out_path, "wb") as out:
        for p in sorted(paths):
            if not os.path.exists(p):
                continue
            data = open(p, "rb").read()
            out.write(data)
            out.write(b"\n")
            total_bytes += len(data) + 1
            total_lines += data.count(b"\n") + 1
    return total_bytes, total_lines


def main():
    if not os.path.exists(METAL_TSCC):
        print("ERROR: metal-tscc binary not found. Run `make` first.", file=sys.stderr)
        sys.exit(1)

    grammars = discover_grammars()
    total_bytes = sum(g["size"] for g in grammars)
    total_lines = sum(g["lines"] for g in grammars)
    total_mb = total_bytes / 1e6
    total_mib = total_bytes / (1024 * 1024)
    print(f"=== metal-tscc Benchmark Suite ({len(grammars)} real production tree-sitter grammars) ===")
    print(f"Corpus: {total_lines:,} LOC | {total_mb:.2f} MB ({total_mib:.2f} MiB) across {len(grammars)} parser.c files")

    work = tempfile.mkdtemp(prefix="metal_tscc_bench_")
    try:
        parser_paths = [g["parser_c"] for g in grammars]

        # 1. Warmup PSO cache (if not already warmed)
        run_cmd([METAL_TSCC, "--batch", "--no-write", parser_paths[0]])

        # 2. metal-tscc --batch warm-slab (in-memory, --no-write)
        r_warm_nw = run_cmd([METAL_TSCC, "--batch", "--warm-iters", "5", "--no-write"] + parser_paths)
        warm_nw_wall, warm_nw_gpu = parse_batch_metric(r_warm_nw.stdout, "WARM BEST (no-write)")
        print("\n--- metal-tscc --batch --warm-iters 5 --no-write ---")
        print(r_warm_nw.stdout.strip())

        # 3. metal-tscc --batch cold + warm-slab (+ 25 .o files)
        batch_out = os.path.join(work, "batch_o")
        t0 = time.perf_counter()
        r_batch_cold = run_cmd([METAL_TSCC, "--batch", "-o", batch_out] + parser_paths)
        batch_cold_proc_ms = (time.perf_counter() - t0) * 1000.0
        cold_wall, cold_gpu = parse_batch_metric(r_batch_cold.stdout, "COLD:")

        r_batch_warm = run_cmd([METAL_TSCC, "--batch", "--warm-iters", "5", "-o", batch_out] + parser_paths)
        warm_wr_wall, warm_wr_gpu = parse_batch_metric(r_batch_warm.stdout, "WARM BEST (+write)")
        print("\n--- metal-tscc --batch --warm-iters 5 -o <dir> ---")
        print(r_batch_warm.stdout.strip())

        # 4. metal-tscc per-file CLI (-c parser.c -o parser.o): 10-way parallel & sequential
        cli_par_ms = bench_parallel_compiler(
            grammars, os.path.join(work, "metal_cli_par"),
            lambda i, g, d: [METAL_TSCC, "-c", "-I", g["src_dir"], g["parser_c"], "-o", os.path.join(d, f"p{i}.o")],
            workers=10,
        )
        cli_seq_ms = bench_parallel_compiler(
            grammars, os.path.join(work, "metal_cli_seq"),
            lambda i, g, d: [METAL_TSCC, "-c", "-I", g["src_dir"], g["parser_c"], "-o", os.path.join(d, f"p{i}.o")],
            workers=1,
        )

        # 5. Apple clang -O0 (10 CPU cores parallel)
        clang_o0_dir = os.path.join(work, "clang_o0")
        clang_o0_ms = bench_parallel_compiler(
            grammars, clang_o0_dir,
            lambda i, g, d: ["clang", "-O0", "-c", "-I", g["src_dir"], g["parser_c"], "-o", os.path.join(d, f"p{i}.o")],
            workers=10,
        )

        # 6. Apple clang -O2 (10 CPU cores parallel)
        clang_o2_dir = os.path.join(work, "clang_o2")
        clang_o2_ms = bench_parallel_compiler(
            grammars, clang_o2_dir,
            lambda i, g, d: ["clang", "-O2", "-c", "-I", g["src_dir"], g["parser_c"], "-o", os.path.join(d, f"p{i}.o")],
            workers=10,
        )

        print("\n" + "=" * 92)
        print(f"{'COMPILE-TIME BENCHMARK (25 real grammars, 4.61M LOC, 160.28 MB)':^92}")
        print("=" * 92)
        print(f"{'Configuration':44s} {'Wall (ms)':>10s} {'GPU (ms)':>10s} {'MB/s':>9s} {'vs -O0':>9s} {'vs -O2':>9s}")
        print("-" * 92)
        rows = [
            ("metal-tscc --batch warm-slab (in-memory)", warm_nw_wall, warm_nw_gpu),
            ("metal-tscc --batch warm-slab (+25 .o)", warm_wr_wall, warm_wr_gpu),
            ("metal-tscc --batch cold (compile+write)", cold_wall, cold_gpu),
            ("metal-tscc --batch cold (full process)", batch_cold_proc_ms, cold_gpu),
            ("metal-tscc -c per-file (10-way parallel)", cli_par_ms, None),
            ("metal-tscc -c per-file (sequential 1-by-1)", cli_seq_ms, None),
            ("Apple clang -O0 (10 CPU cores parallel)", clang_o0_ms, None),
            ("Apple clang -O2 (10 CPU cores parallel)", clang_o2_ms, None),
        ]
        for label, ms, gms in rows:
            mbs = total_mb / (ms / 1000.0)
            gstr = f"{gms:8.2f}" if gms is not None else "       -"
            sp0 = f"{clang_o0_ms / ms:7.2f}x"
            sp2 = f"{clang_o2_ms / ms:7.2f}x"
            print(f"{label:44s} {ms:10.2f} {gstr:>10s} {mbs:9.1f} {sp0:>9s} {sp2:>9s}")
        print("=" * 92)

        # ====================================================================
        # Runtime Parse-Speed Benchmark (tree-sitter-0.26.13 + real large files)
        # ====================================================================
        ts_lib_o = os.path.join(work, "ts_lib.o")
        run_cmd(["clang", "-O2", "-c", TS_LIB_C, "-I", TS_INC_DIR, "-I", TS_SRC_DIR, "-o", ts_lib_o])

        g_by_fn = {g["fn_name"]: g for g in grammars}
        rt_cases = []

        # 1. Rust: all .rs files in v2/crates/wz-ir/src/
        rust_in = os.path.join(work, "corpus_rust.rs")
        rs_files = glob.glob(os.path.join(REPO_DIR, "v2", "crates", "wz-ir", "src", "**", "*.rs"), recursive=True)
        if rs_files:
            sz, ln = concat_files(rs_files, rust_in)
            rt_cases.append(("Rust (wz-ir/src)", "tree_sitter_rust", rust_in, sz, ln))

        # 2. C: tree-sitter-0.26.13/src/{parser,lexer,query}.c
        c_in = os.path.join(work, "corpus_c.c")
        c_files = [os.path.join(TS_SRC_DIR, x) for x in ("parser.c", "lexer.c", "query.c")]
        sz, ln = concat_files(c_files, c_in)
        rt_cases.append(("C (tree-sitter runtime)", "tree_sitter_c", c_in, sz, ln))

        # 3. C++: metal-c-compiler + metal-tscc C++ sources
        cpp_in = os.path.join(work, "corpus_cpp.cpp")
        cpp_files = (
            glob.glob(os.path.join(REPO_DIR, "tools", "metal-c-compiler", "src", "*.cpp")) +
            glob.glob(os.path.join(TOOL_DIR, "src", "*.cpp"))
        )
        if cpp_files:
            sz, ln = concat_files(cpp_files, cpp_in)
            rt_cases.append(("C++ (metal compilers)", "tree_sitter_cpp", cpp_in, sz, ln))

        # 4. Python: bench/multi_tool.py + bench/runtime_arena.py
        py_in = os.path.join(work, "corpus_py.py")
        py_files = [
            os.path.join(REPO_DIR, "bench", "multi_tool.py"),
            os.path.join(REPO_DIR, "bench", "runtime_arena.py"),
        ]
        if any(os.path.exists(p) for p in py_files):
            sz, ln = concat_files(py_files, py_in)
            rt_cases.append(("Python (whizzler bench)", "tree_sitter_python", py_in, sz, ln))

        print("\n" + "=" * 96)
        print(f"{'RUNTIME PARSE-SPEED BENCHMARK (tree-sitter-0.26.13 C runtime, best of 10 iters)':^96}")
        print("=" * 96)
        print(f"{'Workload':26s} {'LOC':>7s} {'KB':>7s} {'metal-tscc':>11s} {'clang -O0':>11s} {'clang -O2':>11s} {'vs O0':>7s} {'vs O2':>7s} {'Parity':>7s}")
        print("-" * 96)

        for label, fn, inp, sz, ln in rt_cases:
            g = g_by_fn[fn]
            cdir = os.path.join(work, f"rt_{fn}")
            os.makedirs(cdir, exist_ok=True)
            drv_o = os.path.join(cdir, "driver.o")
            run_cmd(["clang", "-O2", "-c", f"-DTS_LANG_FN={fn}", "-I", TS_INC_DIR, DRIVER_C, "-o", drv_o])

            extra = []
            if g["scanner_c"]:
                sc_o = os.path.join(cdir, "scanner.o")
                run_cmd(["clang", "-O2", "-c", "-I", g["src_dir"], g["scanner_c"], "-o", sc_o])
                extra.append(sc_o)

            m_o = os.path.join(cdir, "metal.o")
            o0_o = os.path.join(cdir, "o0.o")
            o2_o = os.path.join(cdir, "o2.o")
            run_cmd([METAL_TSCC, "-c", g["parser_c"], "-o", m_o])
            run_cmd(["clang", "-O0", "-c", "-I", g["src_dir"], g["parser_c"], "-o", o0_o])
            run_cmd(["clang", "-O2", "-c", "-I", g["src_dir"], g["parser_c"], "-o", o2_o])

            bins = {}
            for tag, obj in [("metal", m_o), ("o0", o0_o), ("o2", o2_o)]:
                b = os.path.join(cdir, f"parse_{tag}")
                run_cmd(["clang", drv_o, ts_lib_o, obj] + extra + ["-o", b])
                bins[tag] = b

            # Verify 100% byte-identical S-expr across all 3 binaries
            sexp_m = run_cmd([bins["metal"], inp]).stdout
            sexp_0 = run_cmd([bins["o0"], inp]).stdout
            sexp_2 = run_cmd([bins["o2"], inp]).stdout
            parity = "EXACT" if (sexp_m == sexp_0 == sexp_2) else "DIFF!"
            assert parity == "EXACT", f"Runtime benchmark S-expr mismatch on {label}!"

            times = {}
            for tag in ("metal", "o0", "o2"):
                r = run_cmd([bins[tag], inp, "--bench", "10"]).stdout
                m = re.search(r"best_ms=([0-9.]+)", r)
                times[tag] = float(m.group(1))

            print(
                f"{label:26s} {ln:7,d} {sz/1024:7.1f} "
                f"{times['metal']:9.2f}ms {times['o0']:9.2f}ms {times['o2']:9.2f}ms "
                f"{times['o0']/times['metal']:6.2f}x {times['o2']/times['metal']:6.2f}x {parity:>7s}"
            )
        print("=" * 96)

    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
