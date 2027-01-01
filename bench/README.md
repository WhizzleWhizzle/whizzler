# Whizzler Benchmark Suite

Reproducible compile-time, runtime, SIMD, and conformance benchmarks for Whizzler.

## Cold debug builds

Whizzler built ripgrep 16.0.0 in a median **2.370 s** on macOS ARM64 and **2.305 s** in a Linux ARM64 guest. BRR took **1.790 s** in the guest. All ten Mac worktree checks also passed. [Test conditions and results](../docs/benchmarks.md#cold-debug-builds) · [Raw seconds](baselines.json)

Build the release driver, core, backend and daemon first. Use the pinned Rust toolchain with its development libraries installed. Run these commands in the repository root, each on its respective host.

```sh
# macOS
python3 bench/cold_debug.py --jobs 8 --cycles 6 --out bench/out/mac-cold.json

# Linux with BRR installed
python3 bench/cold_debug.py --jobs 8 --cycles 3 --brr /path/to/brr --out bench/out/linux-cold.json
```

Each cycle runs every ordering once. Use `--source` to supply a clean checkout of ripgrep at `669cb4c7` with dependencies already fetched. For a driver comparison, `--baseline-cli` takes another Whizzler executable and uses the same backend for both. The harness times the offline build through linking and exit, then checks the version, anchored search, Unicode and directory filtering. A failed build, LLVM fallback from Whizzler or incorrect result aborts the run.

For diagnostics, pass `--trace` and a new output path. The harness checks the `cold-metadata` and `cold-wide` routing markers, rejects recorded depot hits and pairs compiler phases by invocation ID. It edits a private source copy and verifies the first rebuild produces a new executable with the correct search behavior. Keep diagnostic runs separate from timed trials.

To check worktree reuse, run `python3 bench/multi_tool.py --repos omp-diff,ripgrep --tools whizzler --modes matched --jobs 8 --profiles debug --workflows fresh_worktree,unchanged_test,single_edit,parallel_4_edit,same_size_mtime_edit`.

## Working tree · Apple M4 Pro · 2027-01-01

Helix cold release took **40.22 s** with zero LLVM fallbacks, 4,171.4 MB peak RSS and 0.000 s daemon time. The build exceeded the 38.00 s limit.

In the macOS ARM64 push check, `bfs_maze` took **57.31 ms** versus 109.57 ms for LLVM (1.91×) with matching traces. `levenshtein` took **149.18 ms** versus 489.43 ms (3.28×) with matching output. Both ran with zero LLVM fallbacks.

Whizzler compiled the assembly suite in **46.13 ms** versus **62.79 ms** for LLVM (1.36×). All **30,312/30,312** output checks passed. Each of the seven SIMD kernels won **12/12** pairs.

All 10 debug worktree checks on `omp-diff` and `ripgrep` passed with zero LLVM fallbacks (`0.054 s` and `0.024 s` fresh worktrees).

In the [nsh debug comparison](../docs/benchmarks.md#standalone-archive-rebuilds), Whizzler now **sweeps all 8/8 `nsh-core` workflows against `huacnlee/cargo` (`v0.103.0-6`) on both macOS ARM64 and Linux ARM64**: macOS 5-pair medians hit **1.318 s vs 2.965 s** (**2.25×**) on edit 1, **1.104 s vs 2.924 s** (**2.65×**) on later edits, **0.106 s vs 0.279 s** (**2.64×**) on identical fresh worktrees, and **1.488 s vs 2.918 s** (**1.96×**) on fresh-worktree new edits; Linux ARM64 3-pair medians hit **1.863 s vs 5.283 s** (**2.84×**) on edit 1, **0.132 s vs 0.436 s** (**3.32×**) on identical fresh worktrees, and **2.137 s vs 5.821 s** (**2.72×**) on fresh-worktree new edits.

Across 7 diverse [`nsh-cli` edit types](../docs/benchmarks.md#diverse-nsh-cli-edits-macos-arm64--linux-arm64) (3 interleaved idle-host pairs on macOS and 3 runs on Linux, live `nsh` execution verified on all 27/27 steps per tool per platform with **zero fallbacks**), Whizzler **sweeps all 9/9 workflows on both macOS ARM64** (cold **58.77 s [min 56.44 s] vs 70.24 s** [**1.20×**], `noop` **16.51×**, **2.55×–10.86×** across all 7 edit types including `main_new_call` at **1.31 s vs 3.74 s** and `core_for_cli` at **1.50 s vs 16.25 s**, **0.0 MiB swapouts**) and **Linux ARM64** (**7.55×–23.08×** across all 7 edit types to the 530 MB ELF64 binary, including `main_new_call` at **5.70 s vs 62.88 s** and `core_for_cli` at **3.85 s vs 79.03 s**).

## Everyday Rust workloads

- **[`systems100/`](systems100/)** compares Whizzler and stock Rust on 100 seeded workloads, including Tokio and Hyper requests, Reqwest, JSON, Protobuf, compression, and storage. 4.613 ms for Whizzler versus 4.897 ms for LLVM (1.062× overall, 5.80% less time, 1.150× geometric mean). Whizzler won 78/100 workloads and swept all five seed groups on 66. Run `python3 bench/systems100 --verify-only` to check all 100 or `python3 bench/systems100 --list` to browse them.

## Paired Rust & Blood Runtime Benchmarks

- [Paired 200](paired200/README.md) · 49.98 ms for Whizzler, 69.85 ms for LLVM and 72.98 ms for Blood. Whizzler won 189/200 against LLVM (28.4% less time) and 196/200 against Blood (31.5% less time).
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

- **[`fast_dev_loop.py`](fast_dev_loop.py)** — Public-repo fast testing, warm `check`, lock-free target slots, dev `.rmeta` early cutoff, and `whizzler budget` benchmark (`casey/just` `1.40.0`, `sharkdp/bat` `v0.27.0`, `BurntSushi/ripgrep` `14.1.1`, plus a 3-crate workspace) under `WHIZZLER_STRICT=1`. Run with `python3 bench/fast_dev_loop.py`.
- **[`multi_tool.py`](multi_tool.py)** — Track A cold debug/release and worktree scaling (`omp-diff`, `ripgrep`, `just`, `helix`).
- **[`ripgrep_brr.py`](ripgrep_brr.py)** compares Cargo, Whizzler and optionally rustc-brr on [clean and edited ripgrep executables](#ripgrep-executable-rebuilds).
- **[`crates.py`](crates.py)** — Flagship crate build, binary size, replay, and runtime suite (`ripgrep`, `just`, `bat`, `serde_json`).
- **[`bevy.py`](bevy.py)** — Bevy `3d_scene` cold debug, incremental edit, replay, and binary size harness.
- **[`edit_paths.py`](edit_paths.py)** — Paired warm-edit latency comparisons.
- **[`live_reload.py`](live_reload.py)** — In-process hot-reload latency and state preservation checks against [`workloads/`](workloads/).
- **[`large.py`](large.py)** & **[`lto_reachability.py`](lto_reachability.py)** — Locked release build and LTO reachability benchmarks.
- **[`baselines.json`](baselines.json)**, **[`build_report.py`](build_report.py)**, **[`generate_readme_charts.py`](generate_readme_charts.py)** & **[`report/`](report/)** — Checked-in baselines and report/chart generators (all ephemeral run outputs go to git-ignored `bench/out/`).

### Ripgrep executable rebuilds

On [Linux ARM64](../docs/benchmarks.md#ripgrep-executable-rebuilds), Whizzler won 29 of 30 edits against BRR. The median `main.rs` edit took 0.195 s with Whizzler and 0.345 s with BRR after three library edits. Directly after a clean build, it took 0.152 s and 0.394 s, respectively. BRR won eight of 12 clean builds.

In a separate [Linux ARM64 guest with an external disk](../docs/benchmarks.md#linux-arm64-with-an-external-guest-disk), the median `main.rs` edit took 0.180 s with Whizzler in both sequences. BRR took 0.306 s after library edits and 0.423 s directly after a clean build. Whizzler won 29 of 30 edits against BRR. Each won six of 12 clean builds.

On [native macOS](../docs/benchmarks.md#native-macos-arm64-with-cargo-and-whizzler), median clean builds took 2.027 s with Whizzler and 4.714 s with Cargo. The executable edit took 0.175 s and 0.512 s, respectively. Other work shared the Mac during both comparisons.

Run `python3 bench/ripgrep_brr.py --trials 6` on macOS or Linux after [building the release kit](../README.md#build-from-source). Use `--build-root` to select a different built Whizzler checkout. The benchmark uses the [BRR edit sites](https://github.com/eisbaw/rustc-brr/blob/269823b4e88cb1e26860574392698353fa1a9cdb/candidates/suite/bench.py#L27-L28) in Track A’s pinned ripgrep 16.0.0.

For a three-way Linux run, install mold and point `--brr` at the [optimized BRR launcher](https://github.com/eisbaw/rustc-brr/tree/269823b4e88cb1e26860574392698353fa1a9cdb/candidates/rustc-brr#build-and-use). This runs BRR with its own patched compiler and Cargo. The default two-tool run uses the same pinned upstream Rust for Cargo and Whizzler.

```sh
python3 bench/ripgrep_brr.py --brr /path/to/kit/brr --trials 6 --jobs 8 --out bench/out/ripgrep_brr_linux_arm64.json
python3 bench/ripgrep_brr.py --brr /path/to/kit/brr --trials 6 --jobs 8 --executable-only --out bench/out/ripgrep_brr_linux_arm64_executable_only.json
```

Each trial starts with separate pristine trees, isolated Cargo homes, empty targets and a fresh private Whizzler kit and depot. All tools use the same job count (`--jobs` defaults to logical CPUs), offline dependencies, lockfile and `build -p ripgrep --bin rg` arguments. Six trials cover all six orders for three tools or alternate the two-tool order. The timer covers the build command, excluding setup, edits and validation.

With `--brr`, all three tools request `CARGO_PROFILE_DEV_DEBUG=line-tables-only` to match BRR's default. The two-tool run keeps Cargo's profile defaults. The first command measures the full sequence below. The second uses fresh trials and measures only `clean` and `executable_first`, applying the identical `run` edit without changing the library.

| Sample | Change since the previous build |
| --- | --- |
| `clean` | Build the unmodified executable from an empty target. |
| `library_first` | Insert a unique `black_box` string in `ignore::WalkBuilder::build`. |
| `library_body` | Change just the marker, preserving file size and line positions. |
| `library_lines` | Change the marker and add a blank line. |
| `executable_body` | Edit `rg`'s `run` function, keeping the library unchanged. |

Every build must pass `rg --version` and a single-threaded search. The executable must contain every current marker, including the library marker after the final edit. A missing marker, failed build or Whizzler LLVM fallback invalidates the run. Raw samples, compiler versions, per-scenario medians in seconds and speedups against Cargo go to `bench/out/ripgrep_brr.json` or `--out PATH`.

The three-tool report also includes `brr_vs_whizzler`, Whizzler's median divided by BRR's. A value above one means BRR finished faster.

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
python3 bench/live_reload.py --native --whole-crate --whizzler target/release/whizzler --edits 50 --sessions 2 --debounce-ms 3 > bench/out/native-whole.jsonl
)
```

Each session measures the first query formatter edit and the first shared generic edit separately. Then `--edits` repeats each with a distinct value, alternating between the two cases. A successful edit is paired with a save of the original bytes. Each session also tries a valid return-type change, a Cargo feature toggle and a startup change. The harness obtains expected output with ordinary offline Cargo before launching live mode. An intentionally invalid body tests recovery. No restart is approved.

**Read the JSON lines** with the following distinctions in mind.

* `launch` measures startup. For each `sample`, the monotonic timer starts just before atomic rename and stops at the first correct frame received. The harness waits 2 ms between probes. It checks the PID, draft buffer address and frame sequence, including one probe issued after the driver decision. A stale result, mixed version, missed acknowledgement, lost state or timeout fails the run. Treat partial output from a failed run as incomplete.
* `summary` separates first and warm samples by operation and workload. Successful latencies have a median, nearest-rank p95 and maximum in milliseconds. `paired` reports the median of each warm edit's elapsed time minus its own undo. This includes differences in watcher and scheduling time.
* `coverage` counts all warm valid edits. A refusal has no save-to-use latency and counts as a miss. The `never_applied` list shows unsupported cases even when repeated successful edits dominate. `within_target` counts successful queries under 100 ms and wider edits under 1 s. The 100 ms references for queries and undo are informational. A slow success remains a success. Invalid Rust and resets after refusals are controls. Neither contributes an undo or a coverage success.
* Each `coverage_miss` identifies a failed valid save or undo by session, revision, case and index, with the outcome and reason. This includes first-use attempts and intermittent failures. `latency_misses` counts successful results at or above the target. Check the exit code before interpreting a partial run.
* The harness enables `WHIZZLER_TIME=1`. The driver writes one `wz-native-timing` JSON record per completed revision on stderr. `phases_ms` reports monotonic durations for detection, debounce including watcher sleeps, source diff and synchronization, Cargo check, input validation, guest generation, link setup, rustc calls, image checks, both freshness checks, staging and publication. Repeated phases accumulate and skipped phases are absent. `phase_samples` counts observations for each median.
* When `cargo_wait` is present, Cargo ran alongside the replacement build. Count only `cargo_wait` toward elapsed time. The full `cargo_check` duration comes from `concurrent_ns` in the driver trace and overlaps the exclusive `phases_ns` intervals. `rustc_cdylib` includes linking and measures elapsed time across each pair of simultaneous links once.
* `save_to_decision_ms` and the two edges in `estimated_ms` use wall-clock alignment between processes. Clock adjustments can distort them. A negative `ack_to_output` is possible when the first correct frame arrives before the acknowledgement. The end-to-end measurement is independent of those estimates.

Run the probe and aggregation tests with `python3 -m unittest discover -s bench -p test_native_live.py`.

### Experimental whole-crate replacement

Run `whizzler live --native --whole-crate --offline` in a trusted local application like [live-native](workloads/live-native/src/main.rs). Each input line invokes one version of the renderer. Whizzler keeps stdin, the sequence number and one UTF-8 `String` in the original process. It compiles the rendering caller, saved function targets and local Rust dependencies into one replacement image. An unchanged dependency can reuse its previous build. Undo selects the requested code and passes it the latest input. Restoring the launch sources selects the original code.

The direct compiler path retains up to two extra compiled libraries per local dependency. After a revert, Whizzler checks the saved archive's identity, the contents of every recorded source, the feature selection and the dependency revisions before reuse. Compare the `rustc_rlib` sample count for warm queries with the count for generic edits. The latter change the library itself.

The prototype recognizes an enumerated `std::io::stdin().lines()` loop that unwraps each line or appends it to the string with `push_str`, then ends in `println!`. Rendering must be stateless and work with a borrowed `&str`. The driver can recompute literals, simple `cfg!` branches and typed function references. It does not prove arbitrary Rust code is free of side effects. Internal signatures and ordinary module bodies can change together. For a change to `[features].default`, Cargo resolves the app's independent flags before the binary and its library are rebuilt.

Changing the input owner, replaying effectful startup, changing the file or dependency graph, or changing other manifest settings requires a fresh launch. Rejected saves keep the current version active. A panic in a replacement renderer leaves the input recorded and reports the missing frame on stderr without running the command again.

Run `cargo test --locked -p whizzler-conductor --test native_live whole:: -- --nocapture` to exercise the [mutable journal](../crates/whizzler-cargo-driver/tests/native_live/whole.rs). Two producers write UTF-8 commands while source and manifest edits are saved and undone. The test compares each frame against the ordered write log and checks the PID, preallocated buffer address, sequence, active version and first command sent after acknowledgement.

#### Compiler-checked actions and Cargo builds

On macOS and Linux, `--whole-crate` also recognizes a synchronous function at the binary root with a supported value signature and one resolved call from the host. The host keeps the sockets, locks, executor and mutable application state. Each invocation uses one generation, including calls into local libraries. Internal signatures can change together. The host-facing signature stays fixed. Unknown callbacks, shared dependencies, hidden effects and ambiguous callers can make a save ineligible.

This path uses Rust 1.101.0 with the matching `rustc-dev` component or a compatible `WHIZZLER_POOL_EXE` collector. Whizzler checks the collector's compiler and source identity. The quiet period defaults to 3 ms for this opt-in mode. Plain `--native` keeps its existing default. Source validation still runs after filesystem notifications and immediately before activation.

If Cargo needs build scripts, procedural macros or registry dependencies, it builds the selected app in a private workspace. A compiler wrapper links the additional image with Cargo's actual macro artifacts, generated files, environment and flags. For a compiler-checked action, Whizzler compares the actual linked units’ expanded bodies, types and resolved calls with the validation build. A difference leaves the old code active. The image goes through the loader checks before activation. A saved script, local macro or tracked input can rebuild the image. Reverting a generated revision goes back through Cargo. The driver skips the source-only image cache for these projects. Use trusted projects with deterministic generators and declare file inputs with Cargo's rerun directives. Build scripts and macros run with the developer's privileges and can execute multiple times. Their external side effects cannot be undone by switching code.

The managed record path accepts a session-fixed `whizzler-live.toml` in the workspace root. This example converts an exclusively managed unsigned field to tenths.

```toml
version = 1
root = "COUNT.value"
from = "u32"
to = "u64"
scale = 10
```

A rule can replace `scale` with `converter = "whizzler-convert.rs"`. That file must define two restricted scalar expressions, as in the [conversion test](../crates/whizzler-cargo-driver/tests/native_live/conversion.rs). The driver checks round trips on the **current** value. For example, undo refuses 111 tenths and can convert 120 tenths back to 12. This route is limited to the supported managed record. A general Rust heap, executor or open connection cannot be migrated this way.

The separate [listener test](../crates/whizzler-cargo-driver/tests/native_live/listener.rs) exercises a serial server whose only durable resource is the listening socket. The replacement process receives the same listener. A handler with an active client prevents that handoff. Ordinary in-process action changes retain established clients.

#### TCP service verification

```sh
python3 bench/native_service.py --driver target/release/whizzler --sessions 5 --rounds 11 --faults --stock > bench/out/service.jsonl
python3 bench/check_native_service.py bench/out/service.jsonl --faults --stock
python3 -m unittest discover -s bench -p 'test_native*.py'
```

Each session keeps three connections open. Two send overlapping requests, and all three check the first replies after each decision. The service returns the PID, version, request number and running total. The probe orders responses by committed total and rejects lost writes, duplicate writes, mixed versions or a return to stale code. Clean Cargo builds verify the expected outputs outside the timed sections. The first round is cold. The other ten give 50 warm observations of each edit and undo across five sessions.

The audit checks every expected session and revision, including missing or duplicate records. Each `coverage_miss` identifies the case and revision. `above_reference` reports latency independently of correctness. A refusal of invalid Rust or a deliberate fault must leave the previous version serving. The logs include first-use and decision timings, overlapping compiler work and the observed write count. Use `--debounce 20ms` on the service probe for a separate explicit-delay run.

#### Desktop query commands

```sh
python3 bench/native_desktop.py --desktop /path/to/desktop-workspace --driver target/debug/whizzler
```

The [headless probe](native_desktop.py) copies the query-file commands, window scope, procedural macros and supporting crates from a trusted local Desktop checkout. Its Cargo dependencies must be available offline. A build script supplies a label for a synchronous display function. The probe replaces that function twice, checks a broken edit and restores the original code. It verifies the process, draft buffer, window label and saved SQL at each step. A task suspended before the first edit must read the later save after undo.

The command handlers and Tokio runtime stay in the host. This checks command behavior without opening a webview. GUI focus and replacement of the asynchronous handlers remain unverified. First use can include a separate Cargo build of the replacement dependencies.
