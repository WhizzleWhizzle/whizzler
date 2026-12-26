# Agent Instructions for Whizzler

These rules apply to every AI agent and contributor making changes in this repository.

## Optimization Priority Policy
- **Release profiles (`release`, `bench`, `-O2`/`-O3`):** Compile-time optimizations must **never** regress generated-code runtime optimizations. Speed up release builds only via algorithmic/data-structure improvements, caching/parallelism, or eliminating wasted host/driver work—never by weakening or skipping target runtime optimizations.
- **Debug profiles (`dev`, `test`, `-O0`):** Compile-time optimizations take higher priority. Minor debug runtime tradeoffs are acceptable when they meaningfully improve debug compile speed, but never introduce severe debug runtime regressions.

## Mandatory Pre-Push Benchmark & Parity Gate

Local commits do **not** require running the benchmark or parity gate. Before **pushing** any change to compiler optimization, lowering, LTO, codegen, object emission (`v2/crates/*`), or the build conductor / depot / daemon (`crates/*`), you **must** rebuild and deploy the local binaries and run the benchmark and parity checks below to prove there are **zero runtime, compile-time, or correctness regressions**:

### 1. Rebuild and deploy locally (before benchmarking)
Use the pinned nightly toolchain (`nightly-2026-11-13`):
- Build `whizzler` (`crates/whizzler-cargo-driver`), `librustc_codegen_whizzler_v2.{dylib,so,dll}`, and `whizzlerd-v2` (`v2/crates/wz-mir`) in `--release`.
- On macOS Apple Silicon, **remove before copying** (`rm -f` then `cp`) into `~/.whizzler/bin/` and `~/.whizzler/backend/`, run `codesign -s - --force` on the installed binaries, and run `~/.whizzler/bin/whizzler pool shutdown` so benchmarks never test stale daemon workers or hit kernel code-sign `SIGKILL` (exit 137).

### 2. Required benchmark checks (zero regressions allowed)
1. **Track B — Generated Code Runtime (`bfs_maze` + `levenshtein`):**
   ```sh
   python3 bench/runtime_arena.py
   ```
   - Verify `bfs_maze` and `levenshtein` on **both** `macos_arm64` and `linux_x86_64` (via Docker/OrbStack when available; at minimum the host platform).
   - Must preserve **100% bit-identical output/trace parity** (`trace_match=True`, `output_match=True`), **`0` LLVM fallbacks**, and **no runtime regression** (in particular, `bfs_maze` must stay strongly faster than `cargo_llvm` on both architectures—never break hot-loop `drop_glue` inlining or `HeapOptPass` allocation hoisting/promotion).

2. **Assembly & SIMD Kernel Suite:**
   ```sh
   python3 bench/assembly
   ```
   - Verify all **30,312/30,312** output checks pass, compile time stays faster than stock LLVM, and all 7 vector kernels (`wz_bit_distance`, `wz_sum`, `wz_count`, `wz_digits`, `wz_find`, `wz_delimiters`, `wz_min_plus`) sweep **12/12** paired wins.

3. **Track A — Compile Time & Worktree Scaling:**
   - For **optimizer, LTO, or codegen (`v2/crates/*`)** changes, benchmark `helix` cold release at minimum:
     ```sh
     CI=1 python3 bench/multi_tool.py --repos helix --tools whizzler --modes defaults --profiles release --workflows cold_release
     ```
     Verify `helix` cold release does not regress (guard against `O(B×I)` quadratic scans in passes and LTO partition skew) and reports `fb=0` (`PASS`).
   - For **conductor, depot, cache, or daemon (`crates/*`)** changes, also run the `omp-diff` and `ripgrep` worktree workflows (`fresh_worktree`, `unchanged_test`, `single_edit`, `parallel_4_edit`, `same_size_mtime_edit`) and confirm `PASS` across every workflow.

### 3. Required correctness, lint, & CI gates
- `cargo +stable clippy --workspace --all-targets --locked -- -D warnings` (zero warnings across all targets)
- `cargo +stable test --workspace --locked` (unit, integration, `fuzz_10k`, `pipeline_and_size`, and `surface_gate`)
- `cargo +nightly-2026-11-13 test --manifest-path v2/crates/wz-mir/Cargo.toml --locked --lib --bin whizzlerd-v2 --test subsystems_and_daemon`
- `WHIZZLER_BACKEND_PLUGIN=... WHIZZLER_DAEMON_BIN=... cargo test -p whizzler-conductor --test llvm_diff_gate --locked`
- **Post-push 3-OS CI verification:** After pushing to `main`, always verify the triggered `Cross-Platform CI` GitHub Actions run passes across macOS ARM64, Linux x86-64, and Windows x86-64 (`gh run list` / `gh run view`; if the shell overrides `HOME`/`XDG_CONFIG_HOME`, pass the user's `HOME` and `XDG_CONFIG_HOME` so `gh` uses the logged-in config).

### 4. Automated Git pre-push regression & docs freshness hook
This repository ships an automated pre-push regression and documentation freshness gate in `.githooks/pre-push` backed by `scripts/bench_gate.py` and `bench/baselines.json` (commits are intentionally ungated):
- Enable it once per checkout: `git config core.hooksPath .githooks`
- On **every push**, the hook verifies `docs/benchmarks.md` matches `bench/baselines.json` (`python3 scripts/bench_gate.py --check-docs`) with zero stale pre-tuning figures.
- Whenever pushed commits touch `v2/crates/**/*.rs` or `crates/**/*.rs`, the hook also blocks pushes if deployed binaries are stale or if `bench/assembly`, `bfs_maze`, `levenshtein`, or `helix` cold release regresses against `bench/baselines.json`.
- After verifying a genuine speedup, ratchet the baseline and sync `docs/benchmarks.md` automatically with `python3 scripts/bench_gate.py --helix --update-baseline` (or `python3 scripts/bench_gate.py --sync-docs --crates-json bench/out/crates_main_macos.json` after running `bench/crates.py`).

Do **not** push if any benchmark above regresses materially—profile, fix the root cause, and re-measure first.

## Commit & Workspace Hygiene
- **File size limit (`< 2,000` lines/file):** `.githooks/pre-commit` enforces a strict `< 2,000` lines-per-file cap (`<= 1,999`) on all new and under-limit source files, and blocks growing legacy files already `>= 2,000` lines (split new passes/helpers/tests into dedicated submodules instead of growing oversized files).
- Never touch unrelated directories owned by sibling sessions (for example `demos/`).
- Include before/after benchmark numbers in the commit message or PR description for any performance-sensitive change.
