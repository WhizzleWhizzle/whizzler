# Whizzler Benchmark Suite

Reproducible compile-time, runtime, SIMD, and conformance benchmarks for Whizzler.

## Paired Rust & Blood Runtime Benchmarks

- **[`paired200/`](paired200/)** — **200 standalone Rust & Blood workloads**, each in its own folder (`bench/paired200/<name>/`) with `main.rs`, `package.blood`, `src/<name>.blood`, and measured timings rendered directly in [`bench/paired200/README.md`](paired200/README.md) (`49.36 ms` Whizzler vs `66.68 ms` Rust/LLVM and `71.80 ms` Blood; `195/200` faster than Rust, `200/200` faster than Blood).
  ```sh
  python3 bench/paired200 --list
  python3 bench/paired200 --case mandelbrot --trials 6
  python3 bench/paired200 --verify-only
  ```
- **[`mandelbrot/`](mandelbrot/)** — 180-frame 4,096× Mandelbrot zoom comparing Rust + Whizzler, Rust + LLVM, and Blood, with an independent C++ checksum verifier.
- **[`hex_pair/`](hex_pair/)** & `hex*.py` — Matched Rust vs. Blood Hex CLI and desktop release size/runtime comparisons (`hex.py`, `hex_size.py`, `hex_tract.py`, `test_hex_size.py`).

## SIMD, Conformance & Track B Runtime Harnesses

- **[`assembly/`](assembly/)** — Native SIMD auto-vectorization suite (`30,312` bit-identical checks across 7 vector kernels). Run with `python3 bench/assembly`.
- **[`asm_conformance/`](asm_conformance/)** — Inline-assembly (`asm!`/`global_asm!`) conformance harness comparing Whizzler against the system assembler oracle.
- **[`runtime_arena.py`](runtime_arena.py)** & **[`levenshtein.py`](levenshtein.py)** — Track B generated-code races (`bfs_maze` and `bddicken/languages` Levenshtein across 7,656 word pairs) on macOS ARM64 and Linux x86-64.

## Build-Time, Worktree & Hot-Reload Harnesses

- **[`multi_tool.py`](multi_tool.py)** — Track A cold debug/release and worktree scaling (`omp-diff`, `ripgrep`, `just`, `helix`).
- **[`crates.py`](crates.py)** — Flagship crate build, binary size, replay, and runtime suite (`ripgrep`, `just`, `bat`, `serde_json`).
- **[`bevy.py`](bevy.py)** — Bevy `3d_scene` cold debug, incremental edit, replay, and binary size harness.
- **[`edit_paths.py`](edit_paths.py)** — Paired warm-edit latency comparisons.
- **[`live_reload.py`](live_reload.py)** — In-process hot-reload latency and state preservation checks against [`workloads/`](workloads/).
- **[`large.py`](large.py)** & **[`lto_reachability.py`](lto_reachability.py)** — Locked release build and LTO reachability benchmarks.
- **[`baselines.json`](baselines.json)**, **[`build_report.py`](build_report.py)**, **[`generate_readme_charts.py`](generate_readme_charts.py)** & **[`report/`](report/)** — Checked-in baselines and report/chart generators (all ephemeral run outputs go to git-ignored `bench/out/`).

### Native save-to-use latency

Run on macOS or Linux with the driver built from this checkout. Use the same Rust toolchain for Cargo, the reference program and the live process. The [two-crate application](workloads/live-native/) runs from temporary copies and has no third-party dependencies.

```sh
(
export RUSTUP_TOOLCHAIN=1.101.0
export PATH="$(dirname "$(rustup which --toolchain 1.101.0 rustc)"):$PATH"
cargo build --release --locked -p whizzler-conductor
mkdir -p bench/out
python3 bench/live_reload.py --native --whizzler target/release/whizzler --edits 50 --sessions 2 > bench/out/native-default.jsonl
python3 bench/live_reload.py --native --whizzler target/release/whizzler --edits 50 --sessions 2 --debounce-ms 3 > bench/out/native-short.jsonl
)
```

Each session measures the first query formatter edit and the first shared generic edit separately. Then `--edits` repeats each with a distinct value, alternating between the two cases. A successful edit is paired with a save of the original bytes. Each session also tries a valid return-type change, a Cargo feature toggle and a startup change. The harness obtains expected output with ordinary offline Cargo before launching live mode. An intentionally invalid body tests recovery. No restart is approved.

**Read the JSON lines** with the following distinctions in mind.

* `launch` measures startup. For each `sample`, the monotonic timer starts just before atomic rename and stops at the first correct frame received. The harness waits 2 ms between probes. It checks the PID, draft buffer address and frame sequence, including one probe issued after the driver decision. A stale result, mixed version, missed acknowledgement, lost state or timeout fails the run. Treat partial output from a failed run as incomplete.
* `summary` separates first and warm samples by operation and workload. Successful latencies have a median, nearest-rank p95 and maximum in milliseconds. `paired` reports the median of each warm edit's elapsed time minus its own undo. This includes differences in watcher and scheduling time.
* `coverage` counts all warm valid edits. A refusal has no save-to-use latency and counts as a miss. The `never_applied` list shows unsupported cases even when repeated successful edits dominate. `within_target` counts successful queries under 100 ms and wider edits under 1 s. Undo has a separate 100 ms target. Invalid Rust and resets after refusals are controls. Neither contributes an undo or a coverage success.
* The harness enables `WHIZZLER_TIME=1`. The driver writes one `wz-native-timing` JSON record per completed revision on stderr. `phases_ms` reports monotonic durations for detection, debounce including watcher sleeps, source diff and synchronization, Cargo check, input validation, guest generation, link setup, rustc calls, image checks, both freshness checks, staging and publication. Repeated phases accumulate and skipped phases are absent. `phase_samples` counts observations for each median.
* When `cargo_wait` is present, Cargo ran alongside the replacement build. Count only `cargo_wait` toward elapsed time. The full `cargo_check` duration comes from `concurrent_ns` in the driver trace and overlaps the exclusive `phases_ns` intervals. `rustc_cdylib` includes linking and measures elapsed time across each pair of simultaneous links once.
* `save_to_decision_ms` and the two edges in `estimated_ms` use wall-clock alignment between processes. Clock adjustments can distort them. A negative `ack_to_output` is possible when the first correct frame arrives before the acknowledgement. The end-to-end measurement is independent of those estimates.

Run the probe and aggregation tests with `python3 -m unittest discover -s bench -p test_native_live.py`.
