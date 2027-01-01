<h1 align="center">
  <img src="docs/assets/whizzler-alpine.png" width="100%" alt="Whizzler — Native Rust Compiler" />
</h1>

<p align="center">
  <strong><a href="#quick-start">Install</a> &nbsp;·&nbsp; <a href="#hot-reload">Hot reload</a> &nbsp;·&nbsp; <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp; <a href="docs/README.md">Docs</a></strong>
</p>

> [!NOTE]
> **[We’re still in Beta]** **New in `v1.0.6` preview (`main`)** · [Full changelog and benchmarks](CHANGELOG.md) · [Download `v1.0.5`](https://github.com/WhizzleWhizzle/whizzler/releases/tag/v1.0.5)

**Hot-reload Rust. Reuse builds across worktrees. Ship native binaries.**

Whizzler pairs a Cargo-compatible CLI with its own compiler backend for ARM64 and x86-64. Replace `cargo` with `whizzler`. Keep your manifest, dependencies and build flags.

[**20 ms**](#edit-and-test) for a warm three-crate check · [**696 ms**](#hot-reload) from save to a Sculta render · [**189/200**](#release-binaries) runtime wins over LLVM (−28.4%)

## Quick Start

**[v1.0.5](#direct-binary-downloads-v105)** is the published beta. For **hot reload and scoped tests**, [build the v1.0.6 preview from `main`](#build-from-source).

To install the published beta, start with [rustup](https://rustup.rs/) and pick your platform.

**macOS on Apple Silicon · Linux x86-64**

```sh
curl -fsSL https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.sh | sh
export PATH="$HOME/.whizzler/bin:$PATH"
```

**Windows x86-64 · MSVC** — open a new terminal after installation.

```powershell
$release = "https://github.com/WhizzleWhizzle/whizzler/releases/latest/download"
Invoke-RestMethod "$release/install.ps1" | Invoke-Expression
```

**Run these in an existing Rust project.** Your teammates can keep using Cargo.

```sh
whizzler checkup
whizzler check
whizzler test
whizzler build --release
```

[Direct downloads](#direct-binary-downloads-v105) · [Changelog](CHANGELOG.md) · [First project walkthrough](docs/README.md#5-minute-quick-start) · [Troubleshooting](docs/README.md#troubleshooting--escape-hatches)

## Hot reload

**New part. Same process.** Watch PID `60822`.

![Sculta render, before and after the patch. The plate gains a wider bore, a keyway, grooves and recessed holes. Both frames came from PID 60822.](docs/assets/sculta-patch.png)

We added three functions across two Rust files in a [Sculta](https://github.com/wrong-nebula/sculta/tree/36d0cfe89252ebdfd3bd8918f3783af2e897d275) CAD demo. We widened the bore from a 6 mm radius to 14 mm, cut a keyway, milled two grooves, and drilled four dowel holes and four counterbores.

Whizzler patched the running app in **511 ms**. The new 1024 × 1024 PNG hit disk **696 ms** after save. A scripted `cargo run` restart took **2.963 s** to produce a byte-for-byte identical image. That’s a **4.25× speedup** on this edit.

<details>
<summary><strong>Check the numbers</strong> · All three paired runs</summary>

We ran the same two-file edit in warm dev builds on an Apple M4 Pro using Rust `1.101.0`, offline, with `WHIZZLER_STRICT=1`. We alternated tool order. The timer started at save and stopped when the new PNG appeared. The illustration above uses the two Sculta renders recolored for this page.

| Trial | Cargo restart | Whizzler patch + render | Whizzler process ID |
| --- | ---: | ---: | ---: |
| 1 | 3.0997 s | 0.7311 s | 45404 → 45404 |
| 2 | 2.9626 s | 0.6963 s | 60822 → 60822 |
| 3 | 2.8070 s | 0.6784 s | 64101 → 64101 |

The second trial was the median for both tools. The three public function signatures stayed the same. Whizzler patched all three entry points in place. The script restarted the Cargo build for each trial. Both tools produced matching PNG hashes before and after the edit.

</details>

### Try it on your app

Use the **[v1.0.6 preview](#build-from-source)** on macOS or Linux. In a project with one runnable binary, start a dev session.

```sh
whizzler live --patch
```

Edit a function body, save, and call it again. Look for `Patched` and `PID … kept`. The next call uses the new code. Open connections and in-memory state survive the patch.

- **Build failed?** The last working version keeps running. Fix the error and save again.
- **Changed a type layout or a signature?** Whizzler may need to rebuild and restart. Add `--ask-restart` if you want to approve that switch before losing state.
- **Several binaries?** Select one with `-p my-crate --bin my-app`.

[Patch an HTTP handler](docs/hot-reload.md) · [Try the included CLI demo](docs/usage-and-store.md#keeping-a-dev-app-running-with-whizzler-live---patch) · [Other reload modes](docs/usage-and-store.md#native-development-with-whizzler-live---native)

## Benchmarks

**Cold debug builds.** With eight jobs, `whizzler build` compiled ripgrep 16.0.0 from source in **2.370 s** on an Apple M4 Pro and **2.305 s** in a Linux ARM64 VM. BRR took **1.790 s** in the same VM. These are medians of six fresh builds per tool. [Results and validation](docs/benchmarks.md#cold-debug-builds)

### Edit and test

**Four tests in 460 ms from cold.** With the `unindent` filter in `just`, Whizzler compiled the code those tests needed. Both tools ran all four matching tests.

| Workload | Cargo | Whizzler | Speedup |
| --- | ---: | ---: | ---: |
| `just` · cold `--lib unindent` · 4 tests | 38.79 s | **0.46 s** | **84×** |
| `just` · same tests, warm | 98.4 ms | **75.9 ms** | 1.3× |
| `bat` · warm `--lib vscreen` · 24 tests | 219.8 ms | **55.3 ms** | 4.0× |
| `ripgrep` · switch test filters in `grep-cli` | 31.6 ms | **15.2 ms** | 2.1× |
| Three crates · `check --workspace` after a function body edit | 105.9 ms | **20.2 ms** | 5.2× |

[Public test cases](bench/fast_dev_loop.py) · [All dev results](docs/README.md#benchmarks-in-plain-english-public-repos-cargo-llvm--blood) · Apple M4 Pro, macOS ARM64, Rust `1.101.0`, strict mode.

**Know which tests ran.** On eligible warm edits, the preview uses the compiler's call graph to select affected tests and includes prior failures. In Sculta, that meant **1 of 263** core tests in **1.018 s**. Running **all 263** took **8.678 s** with Whizzler and **9.211 s** with Cargo.

```sh
whizzler test                          # During an edit
whizzler test --workspace --all-tests  # Full workspace, with scoping disabled
```

[How test selection works](docs/README.md#fast-testing-with-whizzler-test-all-4-layers) · [What happens when another build holds the lock](docs/README.md#layer-4-lock-free-concurrent-target-slots)

### Builds and worktrees

**Ripgrep on Linux ARM64.** Whizzler finished [29 of 30 edits](docs/benchmarks.md#ripgrep-executable-rebuilds) faster than BRR. BRR won eight of 12 clean builds. A clean build followed by four edits took a median **3.754 s** with Whizzler, 4.676 s with BRR and 8.759 s with Cargo. All 126 reported builds passed validation.

In a separate [Linux ARM64 guest with an external disk](docs/benchmarks.md#linux-arm64-with-an-external-guest-disk), Whizzler finished the clean build and four edits first in all six trials. Median totals were **3.134 s** for Whizzler, 3.556 s for BRR and 7.765 s for Cargo.

**Ripgrep on native macOS.** In [six paired trials](docs/benchmarks.md#native-macos-arm64-with-cargo-and-whizzler), Whizzler built clean in 2.027 s and Cargo in 4.714 s. A same-line library edit took 0.176 s and 0.716 s, respectively. All 60 reported builds passed validation. Other work shared the Mac during both comparisons.

The first build fills a shared cache in `~/.whizzler/depot`. A fresh worktree can reuse matching artifacts even with an empty `target/`. A cold build starts without those artifacts. These Apple M4 Pro results come from separate worktree and cold-build runs.

| Workload | Cargo | Whizzler | Speedup |
| --- | ---: | ---: | ---: |
| `ripgrep` · fresh worktree, warm depot | — | **0.024 s** | — |
| `omp-diff` · fresh worktree, warm depot | — | **0.054 s** | — |
| `helix` · cold release build | — | **40.22 s** | — |
| 2,897 crates · cold debug, total | 6,513.54 s | **4,625.69 s** | 1.41× |

All 10 debug worktree checks on `omp-diff` and `ripgrep` passed with zero LLVM fallbacks.

In the [nsh debug comparison](docs/benchmarks.md#standalone-archive-rebuilds), Whizzler **sweeps all 8/8 `nsh-core` workflows against `huacnlee/cargo` (`v0.103.0-6`) on both macOS ARM64 and Linux ARM64** — **2.25×** on macOS edit 1 (**1.318 s vs 2.965 s**), **2.65×** on later edits, **2.64×** on identical fresh worktrees (**0.106 s vs 0.279 s**), and **1.96×** on fresh-worktree new edits (**1.488 s vs 2.918 s**), plus **2.26×–6.26×** across all edits, fresh worktrees, and reverts on Linux ARM64 (`edit1` **1.863 s vs 5.283 s**, **2.84×**).

Across 7 diverse [`nsh-cli` edit types](docs/benchmarks.md#diverse-nsh-cli-edits-macos-arm64--linux-arm64) (3 interleaved idle-host pairs on macOS and 3 runs on Linux, live execution verified on every step with **zero fallbacks**), Whizzler **sweeps all 9/9 workflows on both macOS ARM64** (cold **58.77 s [min 56.44 s] vs 70.24 s** [**1.20×**], `noop` **16.51×**, **2.55×–10.86×** across all 7 edit types including `main_new_call` **1.31 s vs 3.74 s** and `core_for_cli` **1.50 s vs 16.25 s**, **0.0 MiB swapouts**) and **Linux ARM64** (**7.55×–23.08×** across all 7 edit types to the 530 MB ELF64 binary, including `main_new_call` **5.70 s vs 62.88 s** and `core_for_cli` **3.85 s vs 79.03 s**).

The [crates.io sweep](docs/benchmarks-top3000.md) saved **31.5 minutes** in aggregate. Whizzler was faster on 2,768 crates, tied on 123 and slower on six. The separate strict build check passed **5,798 of 5,798** host-compatible debug and release builds with **zero LLVM fallbacks**.

[Worktree runs](docs/README.md#worktrees-shared-cache--disk-space) · [Cold builds and machine specs](docs/benchmarks.md) · [How replay works](docs/usage-and-store.md#whole-build-replay--caches)

### Release binaries

In the [200-workload suite](bench/paired200/README.md), Whizzler beat LLVM on **189/200** workloads and Blood `0.0.20` on **196/200**. All 200 checksums matched across the three builds.

| Runtime, single thread on Apple M4 Pro | Rust + LLVM | Blood | Rust + Whizzler |
| --- | ---: | ---: | ---: |
| [200 compute workloads](bench/paired200/README.md) · sum of medians | 69.85 ms | 72.98 ms | **49.98 ms** |
| [100 systems workloads](bench/systems100/README.md) · sum of medians (5 groups of 5 seeds) | 4.897 ms | — | **4.613 ms** (78/100 wins, 1.062×) |
| [Mandelbrot zoom](bench/mandelbrot/README.md) · 180 frames | 4.96 s | 4.92 s | **1.32 s** |

Whizzler saved **5.80%** overall on Systems 100 (1.150× geometric mean) and won all five seed groups on 66 workloads. All [900 checksum comparisons](bench/systems100/arm64-ts1968.csv) passed.

In the macOS ARM64 push check, `bfs_maze` took **57.31 ms** versus 109.57 ms for LLVM (1.91×) with matching traces. `levenshtein` took **149.18 ms** versus 489.43 ms (3.28×) with matching output. Both ran with zero LLVM fallbacks.

Whizzler compiled the assembly suite in **46.13 ms** versus **62.79 ms** for LLVM (1.36×). All **30,312/30,312** output checks passed. Each of the seven SIMD kernels won **12/12** pairs.

[Runtime hardware counters](docs/runtime-hardware-counters.md) · [SIMD and assembly](bench/assembly/README.md) · [Verification suites](docs/verification.md)

## Run the benchmarks yourself

Start in the repository root with Python 3.10+ and the [preview toolchain](#build-from-source). Pick a suite. The dev loop harness uses Unix file locks. The runtime arena command below targets Apple Silicon.

```sh
python3 bench/fast_dev_loop.py --only workspace,just,ripgrep --trials 5
python3 bench/ripgrep_brr.py --trials 6
python3 bench/multi_tool.py --repos omp-diff,ripgrep,just,helix --tools cargo,whizzler
python3 bench/paired200 --engines llvm,whizzler --trials 6
python3 bench/systems100 --seed 101 202 303 404 505 --repeat 5 --trials 5
python3 bench/runtime_arena.py --platforms macos_arm64
python3 bench/assembly
```

To include Blood, install Blood 0.0.23 and omit `--engines llvm,whizzler`.

[Reproduction guide](docs/benchmarks.md#reproduce) · [Benchmark harnesses](bench/) · [Recorded Mandelbrot checksums](bench/mandelbrot/README.md)

<details>
<summary><strong>Compare release builds in your own project</strong></summary>

Use separate output directories to keep your normal `target/` intact. A fresh target directory can still hit the shared depot. `--uncached` bypasses it. `WHIZZLER_STRICT=1` makes any LLVM fallback fail the build.

```sh
work=$(mktemp -d)
time cargo build --release --target-dir "$work/cargo"
time env WHIZZLER_STRICT=1 whizzler build --release --uncached --target-dir "$work/whizzler"
```

Use the same toolchain, inputs and features. Fetch dependencies first, alternate the run order and use fresh directories for each pair. Check the outputs before timing the binaries.

</details>

## Under the hood

`rustc` parses, type-checks and borrow-checks your code. Whizzler takes over at code generation. Its optimizer works across crates and emits native instructions for ARM64 and x86-64.

| When you… | What Whizzler does |
| --- | --- |
| Edit a private function | Rechecks the changed code when possible. In dev and test builds, an unchanged public interface can spare downstream crates a rebuild. |
| Switch branches | Looks up matching artifacts in the shared depot. A resident compiler handles cache misses. |
| Run a second test job | Can use another build directory while an editor or parallel job holds the usual Cargo lock. |
| Build for release | Applies whole-program optimization, inlining and SIMD vectorization. Dev-only shortcuts stay off. |

[Compiler internals](docs/compiler-internals.md) · [Preview backend coverage](CHANGELOG.md#stdarch-intrinsic-coverage) · [Security and integrity](docs/security-and-integrity.md)

## Build from Source

For the **v1.0.6 preview**, use `main` and Rust `1.101.0`. The backend plugin needs the matching compiler development files. Start from a fresh checkout with the default Cargo target directories.

```sh
git clone https://github.com/WhizzleWhizzle/whizzler.git
cd whizzler
rustup toolchain install 1.101.0 -c rustc-dev -c llvm-tools -c rust-src
cargo +1.101.0 build --release --locked -p whizzler-conductor -p whizzler-cc -p wz-core
```

`kit deploy` installs the CLI, daemon and plugin under `~/.whizzler` by default. It replaces an existing installation there and stops old compiler workers.

**macOS and Linux**

```sh
RUSTC_BOOTSTRAP=1 cargo +1.101.0 build --manifest-path v2/crates/wz-mir/Cargo.toml --release --locked
ext=so
if [ "$(uname -s)" = Darwin ]; then ext=dylib; fi
target/release/whizzler kit deploy --toolchain 1.101.0 \
  --plugin "v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.$ext" \
  --whizzlerd v2/crates/wz-mir/target/release/whizzlerd-v2
export PATH="$HOME/.whizzler/bin:$PATH"
whizzler +1.101.0 checkup
```

<details>
<summary><strong>Windows x86-64 (MSVC) · PowerShell</strong></summary>

After building the CLI and core above, run the following in the same checkout.

```powershell
$env:RUSTC_BOOTSTRAP = "1"
cargo +1.101.0 build --manifest-path v2/crates/wz-mir/Cargo.toml --release --locked
Remove-Item Env:RUSTC_BOOTSTRAP
.\target\release\whizzler.exe kit deploy --toolchain 1.101.0 `
  --plugin .\v2\crates\wz-mir\target\release\rustc_codegen_whizzler_v2.dll `
  --whizzlerd .\v2\crates\wz-mir\target\release\whizzlerd-v2.exe
$env:Path = "$HOME\.whizzler\bin;$env:Path"
whizzler +1.101.0 checkup
```

</details>

If your project defaults to a different Rust toolchain, put `+1.101.0` before the command, for example `whizzler +1.101.0 check`.

### Direct Binary Downloads (`v1.0.5`)

[macOS Apple Silicon](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/whizzler-v1.0.5-aarch64-apple-darwin.tar.gz) · [Linux x86-64](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/whizzler-v1.0.5-x86_64-unknown-linux-gnu.tar.gz) · [Windows x86-64 MSVC](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/whizzler-v1.0.5-x86_64-pc-windows-msvc.tar.gz) · [SHA-256 checksums](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/SHA256SUMS.txt) · [Release notes](https://github.com/WhizzleWhizzle/whizzler/releases/tag/v1.0.5)

## CLI & Configuration

Keep Cargo's package, feature and profile flags. Place Whizzler's own options before `--`. Unrecognized Cargo subcommands pass through to Cargo.

| Goal | Command |
| --- | --- |
| See where a build spends its time | `whizzler timeline build --release` |
| Find expensive crates | `whizzler budget` |
| Check a saved CI budget | `whizzler budget lock --check` |
| Explain cache misses | `whizzler build --explain-misses` |
| Use LLVM for one build | `whizzler build --codegen llvm` |
| List configuration variables | `whizzler help env` |
| Upgrade a binary installation | `whizzler kit upgrade` |

[Command reference](docs/usage-and-store.md) · [Build flags](docs/usage-and-store.md#build-flags) · [Fallback policy](docs/usage-and-store.md#fail-closed-llvm-fallback)

<details>
<summary><strong>Command and flag cheat sheet for <code>main</code></strong></summary>

~~~bash
# Keep Whizzler flags before --. Other arguments go to Cargo in order.
whizzler [+toolchain] build [CARGO-ARGS...]
    [--codegen whizzler|whizzler-v2|llvm] [--macros whizzler|llvm]
    [--uncached] [--on-demand] [--cpu adaptive|quiet|full|N]
    [--jobs-frontend N] [--linker auto|ld64|wild|mold|lld|system]
    [--no-dev-dylib] [--explain-misses] [--landing-pads]
whizzler [+toolchain] test [--all-tests] [CARGO-ARGS...]

# Installation & health
whizzler kit [--format text|json]
whizzler kit deploy [--plugin FILE]... [--whizzlerd FILE] [--toolchain NAME]
whizzler kit upgrade [stable|nightly|TAG] [--preview] [--force]
whizzler checkup [--format text|json]

# Depot (shared build store)
whizzler depot [info] [--format text|json]
whizzler depot where [--dir DIR]
whizzler depot trim (--unused-for AGE | --shrink-to SIZE | --all)
whizzler depot audit [--report-only]
whizzler depot doctor
whizzler depot explain --help
whizzler depot cap --help
whizzler depot sweep --help
whizzler depot share [--bind ADDR:PORT]
whizzler depot pin [--dir DIR | --global] PATH
whizzler depot unpin [--dir DIR | --global]

# Profiling, compile budgets & disk usage
whizzler timeline [--format text|json|html] [-o FILE] [--limit N] [--keep-log FILE | --render FILE] [CARGO-CMD [ARGS...]]
whizzler budget [report] [--dir DIR] [--timeline FILE] [--limit N] [--format text|json|html] [-o FILE]
whizzler budget lock [--dir DIR] [--file FILE] [--check|--update] [--timeline FILE] [--format text|json]
whizzler footprint [DIR] [--format text|json]

# Compile daemon (whizzlerd-v2) pool & PGO
whizzler pool [list] [--format text|json]
whizzler pool shutdown
whizzler pgo [record|sample|import|info|clear] [OPTIONS]

# Restart on edits or update a running development build (Unix)
whizzler live --patch [--ask-restart] [--proxy ADDR] [--listen ADDR] [RUN-ARGS...] [-- APP-ARGS...]
whizzler live --approve TICKET
whizzler live [--debounce DURATION] [--no-restart | --hot] [RUN-ARGS...] [-- APP-ARGS...]
whizzler live --native [-p PACKAGE] [--bin NAME] [-F FEATURES] [--whole-crate] [-- APP-ARGS...]
whizzler live --native --restart TICKET
whizzler live --hot-file FILE [--hot-fn NAME] [RUN-ARGS...] [-- APP-ARGS...]
whizzler live --hot-crate DIR [--hot-fn NAME] [RUN-ARGS...] [-- APP-ARGS...]

# Help & version
whizzler help [COMMAND]       # or whizzler COMMAND --help
whizzler --version            # -vV adds the commit, channel, toolchains and host
~~~

For file or crate hot reload, try `whizzler live --hot-file src/keys.rs` in the [shortcuts example](bench/workloads/live-shortcuts). Use [`--hot-crate .`](docs/usage-and-store.md#in-process-hot-reload) to reload changes across a library's modules.

</details>

<details>
<summary><strong>Environment Variables</strong></summary>

Run `whizzler help env` to inspect the variables listed by your version. Command-line flags take precedence.

| Variable | Effect |
|---|---|
| `WHIZZLER_HOME` | Set the installation and state directory. Defaults to `~/.whizzler`. |
| `WHIZZLER_STORE` | Set the shared cache location. Overrides project and global depot pins. |
| `WHIZZLER_CPU_BUDGET` | Choose `adaptive` (default), `quiet`, `full`, or a core count. `--cpu` takes precedence. |
| `WHIZZLER_CPU_CONCURRENCY` / `WHIZZLER_CPU_FRONTEND` | Set Cargo jobs when `-j` is absent, or threads per `rustc` process. |
| `WHIZZLER_FAST_DEPS=0` | Turn off the backend’s dependency metadata shortcut. |
| `WHIZZLER_POOL_OFF=1` | Disable the resident compiler pool. |
| `WHIZZLER_HOTEDIT_OFF=1` | Disable targeted checks and fast edits that skip Cargo. |
| `WHIZZLER_FAST_TEST_OFF=1` | Disable direct test runs and test binary patching. |
| `WHIZZLER_SCOPED_TESTS=0` | Disable call-graph test selection. Use `--all-tests` for one run. |
| `WHIZZLER_LOCK_SLOTS` | Allow alternate build directories when `target/` is busy. Defaults to `test`, `check` and `clippy`. Use `all` to include builds or `0` to disable. |
| `WHIZZLER_TEST_SLICE` | Select `auto`, `1` or `0` for cold filtered unit tests. Set `WHIZZLER_TEST_SLICE_EXPLAIN=1` for diagnostics. |
| `WHIZZLER_DEV_EARLY_CUTOFF=0` | Disable downstream reuse based on unchanged interfaces in unoptimized dev and test builds. |
| `WHIZZLER_SPLICE_OFF=1` | Disable in-place binary patching. |
| `WHIZZLER_REPLAY=0` / `WHIZZLER_REPLAY_SYNC=1` | Disable whole-build replay or record it synchronously. |
| `WHIZZLER_DEV_LAZY=1` | Defer unused dev code generation. Equivalent to `--on-demand`. |
| `WHIZZLER_MACRO_FORCE=1` / `WHIZZLER_MACRO_OFF=1` | Use Whizzler or LLVM for host macros. `OFF` wins if both are set. `--macros` overrides both. |
| `WHIZZLER_COMPILE_STD=1` | Compile `std` with Whizzler once per toolchain and flag set. |
| `WHIZZLER_FALLBACK=llvm` | Retry unsupported code or backend errors with LLVM for the failing crate. [See fallback defaults](docs/usage-and-store.md#fail-closed-llvm-fallback). |
| `WHIZZLER_STRICT=1` | Refuse every LLVM fallback, overriding `WHIZZLER_FALLBACK=llvm`. |

</details>

## Explore the project

[Cargo driver](crates/whizzler-cargo-driver/) · [Compiler crates](v2/crates/) · [Tests](tests/) · [Documentation](docs/) · [Contributing](CONTRIBUTING.md) · [Report a vulnerability](SECURITY.md)

## License

Copyright © 2026 TradeScriptHQ. Licensed under [Apache 2.0](LICENSE). Built by [Whizzle](https://whizzle.io) · [Whizzler website](https://whizzle.io/whizzler).
