# Agent Instructions for Whizzler

These rules apply to every AI agent and contributor making changes in this repository.

## Optimization Priority Policy
- **Release profiles (`release`, `bench`, `-O2`/`-O3`):** Compile-time optimizations must **never** regress generated-code runtime optimizations. Speed up release builds only via algorithmic/data-structure improvements, caching/parallelism, or eliminating wasted host/driver work—never by weakening or skipping target runtime optimizations.
- **Debug profiles (`dev`, `test`, `-O0`):** Compile-time optimizations take higher priority. Minor debug runtime tradeoffs are acceptable when they meaningfully improve debug compile speed, but never introduce severe debug runtime regressions.

## Benchmarks, Parity & Verification (Manual Reference)

There is currently **no automated pre-commit or pre-push benchmark gate** (commit, push, and tag gating policy is being redesigned). Local commits and pushes are not gated on running benchmarks; use the commands below manually whenever validating compiler, runtime, or conductor changes:

### 1. Rebuild and deploy locally (before benchmarking)
Use the pinned stable toolchain (`1.101.0`, with `RUSTC_BOOTSTRAP=1` when building/testing `v2/crates/wz-mir`):
- Build `whizzler` (`crates/whizzler-cargo-driver`), `librustc_codegen_whizzler_v2.{dylib,so,dll}`, and `whizzlerd-v2` (`v2/crates/wz-mir`) in `--release`.
- On macOS Apple Silicon, **remove before copying** (`rm -f` then `cp`) into `~/.whizzler/bin/` and `~/.whizzler/backend/`, run `codesign -s - --force` on the installed binaries, and run `~/.whizzler/bin/whizzler pool shutdown` so benchmarks never test stale daemon workers or hit kernel code-sign `SIGKILL` (exit 137).

### 2. Benchmark & parity suites
1. **Track B — Generated Code Runtime (`bfs_maze` + `levenshtein`):**
   ```sh
   python3 bench/runtime_arena.py
   ```
   - Checks `bfs_maze` and `levenshtein` on `macos_arm64` and `linux_x86_64` (via Docker/OrbStack when available; at minimum the host platform).
   - Preserves **100% bit-identical output/trace parity** (`trace_match=True`, `output_match=True`), **`0` LLVM fallbacks**, and no runtime regression (keep `bfs_maze` faster than `cargo_llvm` on both architectures—never break hot-loop `drop_glue` inlining or `HeapOptPass` allocation hoisting/promotion).

2. **Assembly & SIMD Kernel Suite:**
   ```sh
   python3 bench/assembly
   ```
   - Checks all **30,312/30,312** output checks, compile time vs stock LLVM, and all 7 vector kernels (`wz_bit_distance`, `wz_sum`, `wz_count`, `wz_digits`, `wz_find`, `wz_delimiters`, `wz_min_plus`) across paired wins.

3. **Track A — Compile Time & Worktree Scaling:**
   - For **optimizer, LTO, or codegen (`v2/crates/*`)** changes, benchmark `helix` cold release:
     ```sh
     CI=1 python3 bench/multi_tool.py --repos helix --tools whizzler --modes defaults --profiles release --workflows cold_release
     ```
     Check that `helix` cold release does not regress (guard against `O(B×I)` quadratic scans in passes and LTO partition skew) and reports `fb=0` (`PASS`).
   - For **conductor, depot, cache, or daemon (`crates/*`)** changes, run the `omp-diff` and `ripgrep` worktree workflows (`fresh_worktree`, `unchanged_test`, `single_edit`, `parallel_4_edit`, `same_size_mtime_edit`).

### 3. Correctness, lint, & baseline/docs scripts
- `cargo +stable clippy --workspace --all-targets --locked -- -D warnings`
- `cargo +stable test --workspace --locked` (unit, integration, `fuzz_10k`, `pipeline_and_size`, and `surface_gate`)
- `RUSTC_BOOTSTRAP=1 cargo +1.101.0 test --manifest-path v2/crates/wz-mir/Cargo.toml --locked --lib --bin whizzlerd-v2 --test subsystems_and_daemon`
- `WHIZZLER_BACKEND_PLUGIN=... WHIZZLER_DAEMON_BIN=... cargo test -p whizzler-conductor --test llvm_diff_gate --locked`
- `python3 scripts/bench_gate.py --check-docs` verifies `docs/benchmarks.md` matches `bench/baselines.json`.
- `python3 scripts/bench_gate.py --helix --update-baseline` (or `python3 scripts/bench_gate.py --sync-docs --crates-json bench/out/crates_main_macos.json` after running `bench/crates.py`) ratchets `bench/baselines.json` and syncs `docs/benchmarks.md`.

## Commit & Workspace Hygiene
- **File size limit (`< 2,000` lines/file):** Enable the repo hooks once per checkout (`git config core.hooksPath .githooks`). `.githooks/pre-commit` enforces a strict `< 2,000` lines-per-file cap (`<= 1,999`) on all new and under-limit source files, and blocks growing legacy files already `>= 2,000` lines (split new passes/helpers/tests into dedicated submodules instead of growing oversized files).
- Never touch unrelated directories owned by sibling sessions (for example `demos/`).
- Include before/after benchmark numbers in the commit message or PR description for any performance-sensitive change.
- **Keep touched benchmark READMEs in sync:** Whenever a conversation runs or changes results for a benchmark suite (for example `paired200`, `systems100`, `assembly`, `runtime_arena`, or Track A), update the corresponding suite README(s), `bench/baselines.json`, `docs/benchmarks.md`, and the root `README.md` benchmark summary for the suites touched so published numbers stay in sync with `main`.
