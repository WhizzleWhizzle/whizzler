# Whizzler Beginner's Guide, Fast Dev Loop & Testing README

> **New to Whizzler—or new to Rust build tools?** You're in the right place.  
> This guide explains what Whizzler is, how it speeds up builds, checks, tests, and CI budgets in plain English, and shows real benchmark numbers—no compiler background required.
>
> Want full release charts, hardware counters, or deep compiler internals? See the **[Main README](../README.md)**, **[Usage, Depot & Replay Guide](usage-and-store.md)**, or **[Compiler Internals](compiler-internals.md)**.

---

## Table of Contents

1. [What Is Whizzler (in 30 Seconds)?](#what-is-whizzler-in-30-seconds)
2. [Why Normal `cargo` Workflows Feel Slow](#why-normal-cargo-workflows-feel-slow)
3. [5-Minute Quick Start](#5-minute-quick-start)
4. [Everyday Cheat Sheet (`cargo` → `whizzler`)](#everyday-cheat-sheet-cargo--whizzler)
5. [How Whizzler Works Under the Hood](#how-whizzler-works-under-the-hood)
6. [Fast `check`, `clippy` & Dev Early Cutoff](#fast-check-clippy--dev-early-cutoff)
   - [Targeted `whizzler check` & Dirty-Crate `whizzler clippy`](#targeted-whizzler-check--dirty-crate-whizzler-clippy)
   - [Dev-Only `.rmeta` Early Cutoff (Stop Rebuilding Downstream Crates)](#dev-only-rmeta-early-cutoff-stop-rebuilding-downstream-crates)
7. [Fast Testing with `whizzler test` (All 4 Layers)](#fast-testing-with-whizzler-test-all-4-layers)
   - [Layer 1: Zero-Cargo Direct Run & In-Place Fast-Patch](#layer-1-zero-cargo-direct-run--in-place-fast-patch)
   - [Layer 2: Default-On Call-Graph Scoped Tests](#layer-2-default-on-call-graph-scoped-tests)
   - [Layer 3: Automatic Cold AST Test Slicing](#layer-3-automatic-cold-ast-test-slicing)
   - [Layer 4: Lock-Free Concurrent Target Slots](#layer-4-lock-free-concurrent-target-slots)
   - [Best Commands for Fast Test Iteration](#best-commands-for-fast-test-iteration)
8. [Benchmarks in Plain English (Public Repos, Cargo, LLVM & Blood)](#benchmarks-in-plain-english-public-repos-cargo-llvm--blood)
9. [Finding Slow Crates & Locking CI Budgets (`timeline` & `budget`)](#finding-slow-crates--locking-ci-budgets-timeline--budget)
10. [Worktrees, Shared Cache & Disk Space](#worktrees-shared-cache--disk-space)
11. [Live Reload While Coding (`whizzler live`)](#live-reload-while-coding-whizzler-live)
12. [Environment Variables Reference](#environment-variables-reference)
13. [Troubleshooting & Escape Hatches](#troubleshooting--escape-hatches)
14. [Plain-English Glossary](#plain-english-glossary)
15. [Where to Go Next](#where-to-go-next)

---

## What Is Whizzler (in 30 Seconds)?

**Whizzler is a faster drop-in replacement for `cargo`.**

Anywhere you normally type `cargo build`, `cargo check`, `cargo clippy`, or `cargo test`, you type `whizzler` instead:

```bash
whizzler check                  # ~23 ms warm body-only type checks
whizzler test                   # fast-patched, call-graph-scoped, lock-free tests
whizzler build --release        # faster release builds & faster binaries (no LLVM)
whizzler budget                 # spot slow-to-compile crates before CI slows down
```

You do **not** need to edit `Cargo.toml`, change `Cargo.lock`, or add special macros to your code. Your teammates can keep using `cargo` while you use `whizzler` on the exact same repo.

---

## Why Normal `cargo` Workflows Feel Slow

When you work in a medium or large Rust workspace with stock `cargo`, five bottlenecks waste hours every week:

1. **LLVM takes a long time to generate machine code.** Standard `rustc` hands your code to LLVM (a huge C++ compiler backend), which slows down builds and misses several Rust-specific speedups.
2. **Tiny edits trigger big ripple effects.** Change one line inside a function body and Cargo often re-checks or recompiles downstream crates that cannot even see inside that function—plus re-links the whole test or app binary.
3. **Cold worktrees & clean builds start from zero.** Creating a new `git worktree` or running `cargo clean` recompiles hundreds of identical crates and fills gigabytes of SSD space.
4. **Testing in a large repo gets locked out or builds the world.** Running one unit test often either stalls on `"Blocking waiting for file lock on build directory"` (because your IDE or another terminal holds `target/`), or compiles 300+ unrelated crates (GUI, browser, audio/video engines) just to test one helper function.
5. **Compile times creep up silently.** Nobody notices when a shared crate grows into a monolith or exposes massive generic helpers across crate boundaries until every PR takes 10 minutes in CI.

Whizzler solves all five automatically in one tool.

---

## 5-Minute Quick Start

### Step 1: Install Whizzler

**macOS & Linux**

```bash
curl -fsSL https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.sh | sh
```

**Windows (PowerShell, x86-64 MSVC)**

```powershell
irm https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.ps1 | iex
```

*(Prefer a direct binary archive? Grab it from the [Main README](../README.md#direct-binary-downloads-v105).)*

### Step 2: Run a 2-Second Health Check

```bash
whizzler checkup
```

Think of `checkup` like `brew doctor`—it checks your `PATH`, Rust toolchain, Whizzler compiler plugin, background daemon, linker, and shared cache without modifying any cached builds.

### Step 3: Try the Daily Loop on Any Rust Project

```bash
whizzler check                                # fast type check (warm body edits ~23 ms)
whizzler test -p my-crate --lib my_test       # fast targeted unit test (auto-sliced if cold & huge)
whizzler build --release                      # LLVM-free release build
```

### Step 4: Inspect Where Time Goes

```bash
whizzler timeline build                       # per-crate frontend / backend / lto / link breakdown
whizzler budget                               # rank compile-speed hotspots across your workspace
```

---

## Everyday Cheat Sheet (`cargo` → `whizzler`)

| What you normally type | What to type with Whizzler | What Whizzler adds automatically |
|---|---|---|
| `cargo check` | `whizzler check` | Checks only edited files in RAM via `whizzlerd-v2` (~23 ms warm), skips downstream crates, uses lock-free slots if `target/` is busy |
| `cargo clippy` | `whizzler clippy` | Runs `clippy-driver` only on changed crates, replays cached warnings for untouched crates, lock-free if busy |
| `cargo test` | `whizzler test` | Patches test binaries in place, runs only compiler-impacted tests by default (`--all-tests` runs all), lock-free if busy |
| `cargo test -p app --lib foo` | `whizzler test -p app --lib foo` | Direct zero-Cargo execution when warm (~26–52 ms) + automatic cold AST slicing on huge crates (seconds instead of 30+ min) |
| `cargo build` | `whizzler build` | Native LLVM-free backend + shared depot + dev `.rmeta` early cutoff + in-place fast patching |
| `cargo build --release` | `whizzler build --release` | Native SSA optimizer & whole-program LTO (faster compiles and faster binaries, zero dev shortcuts) |
| `cargo run` | `whizzler run` | Native backend + shared depot + fast patching |
| `cargo +1.101.0 test ...` | `whizzler +1.101.0 test ...` | Put `+toolchain` first, identical to Cargo |
| `cargo fmt`, `cargo clean`, `cargo tree` | `whizzler fmt`, `whizzler clean`, `whizzler tree` | Passed straight through to Cargo unchanged |

**Rule of thumb:** Every Cargo flag (`-p`, `--lib`, `--features`, `--release`, `-- --nocapture`) works identically. Whizzler's own flags (like `--all-tests`, `--codegen llvm`, `--uncached`, `--cpu quiet`) go *before* `--`.

---

## How Whizzler Works Under the Hood

You don't need to know compiler theory to use Whizzler—this 10-second picture explains everything you'll see in the terminal:

```mermaid
flowchart TD
    CMD["You run a command<br/>check, clippy, test, or build"]
    FAST{"Warm state exists &amp;<br/>only a body edit or re-run?"}
    PATCH["Zero-Cargo Fast Path<br/>Targeted check (~23 ms) or<br/>in-place binary patch + scoped test (~26-52 ms)"]
    DEPOT{"Already compiled before<br/>in ~/.whizzler/depot?"}
    REPLAY["Instant Replay / Depot Hit<br/>Zero-extra-disk clones + dev early cutoff<br/>keeps downstream crates cached"]
    DAEMON["whizzlerd-v2 Daemon + Native Backend<br/>Compiles only misses without LLVM<br/>and saves results to the depot"]

    CMD --> FAST
    FAST -->|"Yes"| PATCH
    FAST -->|"No"| DEPOT
    DEPOT -->|"Cache hit"| REPLAY
    DEPOT -->|"Cache miss"| DAEMON
    DAEMON -->|"Next run hits cache"| REPLAY
```

Four core ideas make this possible:

1. **Native LLVM-Free Backend (`rustc_codegen_whizzler_v2`)**  
   Standard `rustc` still parses, type-checks, and borrow-checks your Rust code—so every compiler error and memory-safety check is 100% identical. Whizzler replaces only the slow LLVM code-generation step with its own pure-Rust optimizer and machine-code emitter.
2. **Shared Machine-Wide Depot (`~/.whizzler/depot`)**  
   Every compiled crate is stored once, keyed by exact cryptographic hashes of its inputs. Any branch, folder, or `git worktree` on your machine reuses those compiled crates instantly.
3. **Warm Background Daemon (`whizzlerd-v2`)**  
   Starting `rustc` cold reloads compiler libraries and dependency metadata every time. `whizzlerd-v2` keeps lightweight workers warm in memory (and auto-exits after 5 minutes of idle time).
4. **In-Place Binary Patching ("Fast-Patch")**  
   When you edit lines *inside* a function body, Whizzler compiles only the changed function and patches it directly into your existing binary—even for realistic Rust functions using `String`, `Vec`, `Drop`, and `catch_unwind` (via Apple Silicon ARM64 unwind slack and Linux/Windows patchers)—skipping Cargo and the system linker.

---

## Fast `check`, `clippy` & Dev Early Cutoff

### Targeted `whizzler check` & Dirty-Crate `whizzler clippy`

When you tweak logic inside a function body (without changing public signatures, struct fields, or macros) and run `whizzler check`:

1. Whizzler verifies with an AST classifier that the edit is strictly body-only and doesn't touch macros, signatures, or `Cargo.toml`.
2. Instead of launching Cargo and writing `.rmeta` files to disk, Whizzler asks the warm `whizzlerd-v2` daemon to run full Rust type-checking, borrow-checking, unsafety, match-exhaustiveness, liveness, and dirty-module lints **only on the files you edited**, keeping unchanged files pruned in RAM.
3. Untouched workspace targets reuse their cached warnings, and downstream crates aren't re-checked at all.
4. Works on **both stable Rust (`1.101.0`, zero `-Z` flags) and nightly**, across `--lib`, `--bins`, `--tests`, and `--workspace`.

For **`whizzler clippy`**, Whizzler runs `clippy-driver` **only** on the dirty crate(s) while replaying saved warnings for untouched crates.

**Always safe (fail-closed):** If you change a function signature, struct/enum, macro, dependency, `RUSTFLAGS`, or hit a deny/forbid lint ambiguity, Whizzler silently hands off to full Cargo.

### Dev-Only `.rmeta` Early Cutoff (Stop Rebuilding Downstream Crates)

Imagine a 3-crate workspace: `corelib` → `midlib` → `app`.

- **With stock Cargo:** If you edit a private function body inside `corelib`, `corelib`'s compiled crate hash changes. Cargo assumes `midlib` might be affected and recompiles `midlib` too—even though `midlib` only cares about `corelib`'s public API!
- **With Whizzler (dev `-O0` builds):** Whizzler computes an **interface-only crate hash** (`<lib>.rmeta.wz-iface`) and disables cross-crate non-`#[inline]` body leaks during dev builds. When `corelib`'s public API didn't change, `midlib` gets an instant **depot cache hit** instead of recompiling, while `app` still relinks cleanly with your new code!
- **Zero impact on `--release`:** Dev early cutoff turns itself **completely off** for `--release`, LTO, proc-macros, build scripts, and dynamic libraries (`dylib`/`cdylib`), so release runtime speed is never compromised.
- **Escape hatch:** Set `WHIZZLER_DEV_EARLY_CUTOFF=0` to turn it off.

---

## Fast Testing with `whizzler test` (All 4 Layers)

**How much faster can you test now?** On Apple M4 Pro with zero LLVM fallbacks (`WHIZZLER_STRICT=1`):
- **Up to 84× faster cold** on public open-source crates (`casey/just` `1.40.0` `--lib unindent`: **38.79 s → 0.46 s**) and **255× faster cold** on giant desktop monoliths (`whizzle-desktop` `agents_cache`: **34m 32s → 8.13 s**).
- **2×–4× faster warm** on everyday edits and filter switches (`sharkdp/bat` `v0.27.0`: **219.8 ms → 55.3 ms, 4.0×**; `BurntSushi/ripgrep` `14.1.1`: **15.2 ms** filter switch, **78.1 ms / 2.4×** scoped body edit; **41.8–51.5 ms / 3.1×–3.5×** on scalar & `Drop`/`Vec`/`String`/`catch_unwind` edits).
- **Zero lock stalls:** Running tests while another terminal holds `.cargo-lock` finishes **2.8× faster** (`1,508 ms → 536 ms` on `ripgrep`) instead of freezing.

Whizzler unifies **four automatic layers** whenever you run `whizzler test`:

```mermaid
flowchart TD
    START["whizzler test [args...]"]
    L1{"1. Warm test binary exists &amp;<br/>unchanged or body-only edit?"}
    RUN1["Layers 1 + 2: Zero-Cargo Fast-Patch &amp; Scoped Run<br/>Patches real test binary in place (~26-52 ms) &amp;<br/>runs only compiler-impacted tests (plus prior failures)"]
    L3{"2. Targeted --lib unit test<br/>in a cold heavy crate?"}
    RUN3["Layer 3: Cold AST Test Slicer<br/>Extracts only code reachable from matched #[test]s<br/>into a tiny depot-backed workspace (seconds)"]
    L4{"3. Is target/ currently<br/>locked by another process?"}
    SLOT["Layer 4: Lock-Free Target Slot<br/>Leases unlocked ~/.whizzler/slots/&lt;ws&gt;/&lt;N&gt;<br/>backed by shared ~/.whizzler/depot"]
    FULL["Standard whizzler test via Cargo<br/>(depot + dev early cutoff + native backend)"]

    START --> L1
    L1 -->|"Yes"| RUN1
    L1 -->|"No (cold / structural edit)"| L3
    L3 -->|"Yes &amp; passes safety checks"| RUN3
    L3 -->|"No or fails closed"| L4
    L4 -->|"Locked"| SLOT --> FULL
    L4 -->|"Free"| FULL
```

### Layer 1: Zero-Cargo Direct Run & In-Place Fast-Patch

- **No more build/test cache fights:** `whizzler build` (`hot-state.json`) and `whizzler test` (`hot-state-test.json`) keep separate hot state, so switching between building your app and running tests never wipes either cache.
- **Instant filter changes:** Once a test binary is built, switching filters (`whizzler test foo` → `whizzler test bar -- --nocapture`) skips Cargo and `.cargo-lock` completely and runs the test binary directly in **~26 ms**.
- **Real Rust body edits patch in place:** Editing function bodies—including realistic code using `String`, `Vec`, `Drop`, `catch_unwind`, and growing bodies (supported via Apple Silicon ARM64 unwind slack and Linux/Windows patchers)—patches the real test binary in place and runs directly in **~38–52 ms**.
- **Failing tests stay hot:** Even when a test fails (`exit 101`), Whizzler preserves its hot state so your next fix is still instant.
- **Turn off if needed:** `WHIZZLER_FAST_TEST_OFF=1`.

### Layer 2: Default-On Call-Graph Scoped Tests

- During a normal test build, Whizzler's compiler backend records an exact **call graph** (`<test_binary>.whizzler-testgraph`) mapping every function and source file to the tests that actually call it.
- On your next warm body edit, plain `whizzler test` automatically patches the binary and runs **only the impacted tests** (plus any `always_run` tests and any previously failing tests remembered in `test-failures.json`) using `libtest`'s `--exact`.
- **Want every test to run?** Pass **`--all-tests`** (`whizzler test --all-tests`) or set **`WHIZZLER_SCOPED_TESTS=0`**.
- **Always safe (fail-closed):** If more than 80% of tests are affected, a new integration test file was added, a test graph is missing, or a prior build failed ambiguously, Whizzler runs the full suite automatically.

### Layer 3: Automatic Cold AST Test Slicing

- Suppose you just cloned a giant monolithic app (any crate with a `build.rs`, `>= 20` direct dependencies, or `>= 25` source files) and run a focused unit test like `whizzler test -p whizzle-desktop --lib agents_cache`.
- Instead of compiling the entire app and 300 heavy dependencies (`tauri`, `cef`, `wgpu`, `livekit`, `objc2`, `ffmpeg`, `rusqlite`, `openssl-sys`, etc.), Whizzler parses the Rust AST from your matching `#[test]` functions, walks **only** the reachable functions, structs, `impl` blocks, and sibling workspace code, builds a tiny private workspace (`~/.whizzler/cache/slices/`) reusing your exact `Cargo.lock` and `~/.whizzler/depot`, and runs the test with your original working directory and `CARGO_MANIFEST_DIR`.
- You'll see a one-line note when slicing runs:
  ```text
  [wz slice] compiled 3 isolated tests in `whizzle-desktop` (4 sliced crates, 8.13s)
  ```
- **Always safe (fail-closed):** Whizzler never stubs out reachable code. If your test spans >4 files, uses `env!("OUT_DIR")` or non-`CARGO_PKG_*` compile-time `env!()`, `extern` FFI, `#[ctor]`/`#[link]`/`#[no_mangle]`/`#[export_name]`/`#[distributed_slice]`, unstable `#![feature(...)]`, custom `#[cfg(...)]`, a heavy crate directly, or hits any compile error, Whizzler falls back seamlessly to a full `whizzler test`.
- **Controls:** `WHIZZLER_TEST_SLICE=auto` (default), `1` (force even on small crates), `0` (disable), and `WHIZZLER_TEST_SLICE_EXPLAIN=1` (print why slicing was skipped).

### Layer 4: Lock-Free Concurrent Target Slots

- Cargo locks `target/` and `target/<profile>/` using `.cargo-lock`, `.cargo-build-lock`, and `.cargo-artifact-lock`. If `rust-analyzer`, a dev server, or another terminal holds that lock, `cargo test` freezes.
- Whizzler probes those lockfiles without blocking. If `target/` is busy, `test` (`t`), `check` (`c`), and `clippy` automatically lease an unlocked depot-backed slot under `~/.whizzler/slots/<workspace>/<0..15>` (up to 16 parallel slots, auto-cleaned after 24 hours of idle time):
  ```text
  [wz note] target directory busy; using lock-free slot 0 (depot-backed)
  ```
- `whizzler build` still uses your normal `target/` by default so binaries land where you expect them (`WHIZZLER_LOCK_SLOTS=all` enables slots for `build` too; `WHIZZLER_LOCK_SLOTS=0` disables slots; explicit `--target-dir` or `CARGO_TARGET_DIR` is always respected).

### Best Commands for Fast Test Iteration

```bash
# Iterating on a specific module's unit tests (unlocks direct run + cold slicing):
whizzler test -p my-crate --lib my_module

# Print stdout/println! while still skipping Cargo:
whizzler test -p my-crate --lib my_module -- --nocapture

# Edit code and run only the tests impacted by your change (automatic!):
whizzler test -p my-crate --lib

# Force the entire test suite (bypass call-graph scoping):
whizzler test -p my-crate --all-tests
```

---

## Benchmarks in Plain English (Public Repos, Cargo, LLVM & Blood)

All measurements below were collected on Apple M4 Pro (`aarch64-apple-darwin`, Rust `1.101.0`, `WHIZZLER_STRICT=1` — zero LLVM fallbacks, 100% test/checksum parity).

### 1. Public-Repo Fast Testing & Dev Loop ([`bench/fast_dev_loop.py`](../bench/fast_dev_loop.py))

| Public Repo & Everyday Task | Stock `cargo` | `whizzler` (`WHIZZLER_STRICT=1`) | Speedup / Savings |
|---|---:|---:|---|
| **`casey/just` `1.40.0`** cold `--lib unindent` (4 tests, AST-sliced) | 38.79 s | **0.46 s** | **84.0× faster cold** |
| **`casey/just` `1.40.0`** warm `--lib unindent` (4 tests) | 98.4 ms | **75.9 ms** | **1.3× faster** |
| **`sharkdp/bat` `v0.27.0`** cold `--lib vscreen` (24 tests, full native) | 92.13 s | **74.20 s** | **1.2× faster cold** |
| **`sharkdp/bat` `v0.27.0`** warm `--lib vscreen` (24 tests) | 219.8 ms | **55.3 ms** | **4.0× faster warm** |
| **`BurntSushi/ripgrep` `14.1.1`** warm filter-switch `test -p grep-cli --lib <flt>` | 31.6 ms | **15.2 ms** | **2.1× faster** (zero Cargo) |
| **`BurntSushi/ripgrep` `14.1.1`** warm body-edit `test -p grep-cli --lib` (scoped `13/22`) | 184.2 ms | **78.1 ms** | **2.4× faster** (fast-patched + scoped) |
| **`BurntSushi/ripgrep` `14.1.1`** `test` while `target/` locked (`1.5 s` hold) | 1,508.0 ms | **536.4 ms** | **2.8× faster** (lock-free slot) |
| **`BurntSushi/ripgrep` `14.1.1`** `whizzler budget` compile-hotspot scan | — | **32.3 ms cold / 7.1 ms warm** | Parallel AST + stat cache |
| **3-crate workspace** warm body-only `check --workspace` | 105.9 ms | **20.2 ms** | **5.2× faster** (zero disk writes) |
| **3-crate workspace** dev `.rmeta` early cutoff (`corelib → midlib → app`) | rebuilds `midlib` | **`midlib` 3/3 depot hits**, `app` relinks | Zero downstream rebuilds |
| **Warm body-only `test`** (scalar / `String`+`Vec`+`Drop`+`catch_unwind`) | 145.9 / 159.5 ms | **41.8 / 51.5 ms** | **3.5× / 3.1× faster** (ARM64 unwind slack) |
| **Large desktop monolith** (`whizzle-desktop` `agents_cache`, 3 tests) | 34m 32s (41 GB) | **8.13 s cold / 0.08 s warm** (56 MB) | **255× faster cold** |
| **Full ~750k LOC repo `whizzler budget`** (Whizzler workspace, 16 crates) | — | **45.7 ms cold / 18.6 ms warm** | Sub-20 ms CI guardrail |

### 2. Cold Builds, Worktrees & Release Speed (Whizzler vs. Cargo/LLVM & Blood)

Whizzler isn't just faster at compiling and testing—its native optimizer also produces faster release binaries than both stock Rust (LLVM) and Blood, with **100% bit-identical outputs**:

| Benchmark Suite | Rust + LLVM (`cargo`) | Blood | Rust + Whizzler | Result |
|---|---:|---:|---:|---|
| **[Paired 200 compute workloads](../bench/paired200/README.md)** (total median, 200/200 bit-identical, `6ca45154`) | 69.85 ms | 72.98 ms | **49.98 ms** | **189/200 faster than LLVM (−28.4%) · 196/200 faster than Blood (−31.5%)** |
| **[Systems 100 everyday Rust](../bench/systems100/README.md)** (sum of medians, 900/900 checks, `6ca45154`) | 5.036 ms | — | **4.766 ms** | **75/100 wins (`1.057×`, 5.36% saved, `1.144×` geomean, 60 5-of-5 sweeps)** |
| **[180-frame 4,096× Mandelbrot zoom](../bench/mandelbrot/README.md)** (single-threaded, 180/180 checksums) | 4.96 s | 4.92 s | **1.32 s** | **3.76× faster than LLVM · 3.74× faster than Blood** |
| **Track B Levenshtein** (7,656 word pairs, Apple M4 Pro, `00193707`) | 485.4 ms | — | **147.7 ms** | **3.29× faster than LLVM · 3.02× vs `clang -O3`** (bit-identical SHA-256) |
| **Track B BFS Maze** (250k solves, Apple M4 `00193707` / Linux x86-64) | 108.4 ms | — | **56.5 ms / 75.7 ms** | **1.92× ARM64 · 2.38×–3.04× x86-64** |
| **Native SIMD suite ([`bench/assembly`](../bench/assembly/README.md))** (7 vector kernels, 30,312 checks) | baseline | — | **4.1×–27.9×** (ARM64) | **12/12 paired wins**, compiles **1.35×–1.44×** faster |
| **Cold release build (`helix`, 358 crates)** | 42.56 s | — | **29.11 s** | **1.46× faster** (−59% CPU, −45% RAM, 0 fallbacks) |
| **Fresh git worktree (`omp-diff` / `ripgrep`)** | 1.45 s / 3.69 s | — | **0.20 s / 0.64 s** | **5.77×–7.27× faster** (−78% disk via shared depot) |

### 3. How to Run Every Benchmark Yourself

Clone the repository once (requires Python 3.10+ and installed `whizzler` + Rust `1.101.0`):

```bash
git clone https://github.com/WhizzleWhizzle/whizzler.git && cd whizzler

# 1. Public-repo fast testing, warm check, lock-free slots & dev early cutoff
#    (clones shallow tags of casey/just, sharkdp/bat & BurntSushi/ripgrep into a temp dir)
python3 bench/fast_dev_loop.py
python3 bench/fast_dev_loop.py --only workspace,just,ripgrep --trials 5
python3 bench/fast_dev_loop.py --json bench/out/fast_dev_loop.json

# 2. Paired Rust vs Blood vs Whizzler compute suites (200 workloads + 180-frame Mandelbrot)
python3 bench/paired200 --trials 6
python3 bench/mandelbrot

# 3. Native SIMD auto-vectorization (30,312 bit-identical checks)
python3 bench/assembly

# 4. Track B runtime races (BFS Maze + Levenshtein) & Track A cold/worktree builds
python3 bench/runtime_arena.py --platforms macos_arm64
python3 bench/multi_tool.py --repos omp-diff,ripgrep,just,helix --tools cargo,whizzler
```

See **[`bench/README.md`](../bench/README.md)** and **[Full Benchmarks](benchmarks.md)** for every harness and methodology detail.

---

## Finding Slow Crates & Locking CI Budgets (`timeline` & `budget`)

### See Every Phase per Crate (`whizzler timeline`)

`whizzler timeline` runs your build and breaks each crate into **frontend (`fe`)** (parsing/type-checking), **backend (`be`)** (optimization + machine code), **LTO (`lto`)**, and **link (`link`)** milliseconds, plus your build's critical path:

```bash
whizzler timeline build --release
whizzler timeline --keep-log build.tsv build --release     # save raw timings to join with `budget`
whizzler timeline --format html -o timeline.html build     # self-contained interactive HTML report
```

### Spot Compile-Speed Hotspots (`whizzler budget`)

`whizzler budget` scans your workspace's crate graph and Rust ASTs in milliseconds (**45.7 ms cold / 18.6 ms warm** on Whizzler's own ~750k LOC repo) and flags the five patterns that secretly ruin build speed:

| Finding | Plain-English meaning | Why it slows builds down |
|---|---|---|
| `monolith` | Crate has `>= 40` `.rs` files or `>= 15,000` LOC | Any edit inside it recompiles a huge compilation unit |
| `pub_fanout` | `pub_items × transitive_rdeps >= 100` | Large public API depended on by many downstream crates |
| `rmeta_leak` | Generic or `#[inline]` body (`>= 20` lines) in a crate with downstream dependents | Forces Rust to embed bodies in `.rmeta` and recompile callers |
| `alloc_in_loop` | Heap allocation inside a hot loop | Common runtime performance trap |
| `unfinished` | Leftover `todo!()` / `unimplemented!()` markers | Tracks unfinished code hotspots |

You can even combine static analysis with real build timings:

```bash
whizzler budget                                       # top 20 crates + findings (text)
whizzler budget --timeline build.tsv --format html -o budget.html
```

### Prevent Compile-Time Regressions in CI (`whizzler budget lock`)

Save your current baseline to `.whizzler/budget.lock` (sorted, line-number-free keys so git diffs stay clean and never conflict when lines shift):

```bash
whizzler budget lock --update    # creates or tightens .whizzler/budget.lock
whizzler budget lock --check     # exits 1 in CI if any new compile-speed regression was added
```

When a developer fixes an existing hotspot, `--update` automatically tightens the lockfile so the regression stays fixed forever.

---

## Worktrees, Shared Cache & Disk Space

If you use `git worktree` (or run multiple branches or AI agents side by side), Whizzler's **depot** saves both time and SSD space:

- **Shared across every checkout:** Whizzler remaps workspace paths internally so a crate compiled in `~/code/app-branch-a` is instantly reused in `~/code/app-branch-b`.
- **Whole-build replay:** Even after `cargo clean` or in a brand-new worktree, `whizzler build` restores the entire build from `~/.whizzler/depot` in milliseconds.
- **Real disk usage (`whizzler footprint`):** On macOS (APFS) and modern Linux filesystems (btrfs/XFS), cloned files share the same physical disk blocks. Standard `du -sh` double-counts shared blocks; run `whizzler footprint` to see the *real* space used.
- **Automatic size cap:** Whizzler enforces an automatic depot cap (`auto` = 5% of volume, clamped to 5–50 GiB). Manage it anytime:

```bash
whizzler depot info                     # see cache location, sizes, and clone support
whizzler depot trim --unused-for 14d    # remove entries unused for 14+ days
whizzler depot cap 20G                  # set a custom max cache size
whizzler footprint                      # see real disk usage (shared blocks counted once)
```

---

## Live Reload While Coding (`whizzler live`)

Tired of restarting your CLI tool, service, or app after every save? On macOS and Linux, `whizzler live` watches your workspace and updates your running app:

```bash
whizzler live --bin my-app                 # auto-rebuild & restart on save
whizzler live --patch --bin my-app         # patch function bodies in-process (keeps PID & memory)
whizzler live --native --bin my-app        # native hot-swap for compatible functions & local libs
whizzler live --hot-file src/keys.rs       # hot-reload a standalone file without editing Cargo.toml
```

See the [Usage, Depot & Replay Guide](usage-and-store.md#keeping-a-dev-app-running-with-whizzler-live---patch) for full details and runnable examples.

---

## Environment Variables Reference

Everything works out of the box with sensible defaults. Override any feature with an environment variable (run `whizzler help env` for the complete live list):

| Variable | Values | Default | What it controls |
|---|---|---:|---|
| `WHIZZLER_FAST_TEST_OFF` | `1` to disable | Off (feature on) | Disables zero-Cargo direct test execution and in-place test harness patching |
| `WHIZZLER_SCOPED_TESTS` | `0` to disable | On | Call-graph-scoped warm `whizzler test` runs (also overridden per run by `--all-tests`) |
| `WHIZZLER_TEST_SLICE` | `auto`, `1` (`force`), `0` (`off`) | `auto` | Cold AST test slicing (`auto` = heavy crates only; `1` = even small crates; `0` = off) |
| `WHIZZLER_TEST_SLICE_EXPLAIN` | `1` to enable | Off | Prints the exact reason if cold test slicing was skipped or fell back |
| `WHIZZLER_LOCK_SLOTS` | `default`, `all`, `0` (`off`) | `test`, `check`, `clippy` | Automatic lock-free target slots when `target/` is busy (`all` includes `build`; `0` disables) |
| `WHIZZLER_DEV_EARLY_CUTOFF` | `0` / `false` to disable | On (`-O0` dev/test) | Dev-only interface `.rmeta` early cutoff so downstream crates stay cached on body edits |
| `WHIZZLER_HOTEDIT_OFF` | `1` to disable | Off (feature on) | Disables targeted `check`/`clippy` and zero-Cargo fast-patch edits |
| `WHIZZLER_CPU_BUDGET` | `adaptive`, `quiet`, `full`, or `N` | `adaptive` | CPU core budget (`--cpu` flag takes precedence; uses half cores at normal priority on battery) |
| `WHIZZLER_FALLBACK` | `off`, `llvm` (`1`), `forbid` | `off` (fail closed) | Opt into per-crate LLVM fallback on unsupported constructs (`WHIZZLER_STRICT=1` forbids all) |

---

## Troubleshooting & Escape Hatches

Every Whizzler optimization fails closed by design and has a one-command escape hatch:

| Situation | Command to run | Why it helps |
|---|---|---|
| First check after installing or updating Rust | `whizzler checkup` | Verifies `PATH`, toolchain, plugin, daemon, linker, and depot health |
| "Run every single test right now (no scoping)" | `whizzler test --all-tests` | Bypasses call-graph test scoping for this run |
| "Did Whizzler's compiler cause this, or does LLVM do the same?" | `whizzler test --codegen llvm` | Runs stock LLVM for one build while keeping your depot cache |
| "Could cached artifacts be causing this?" | `whizzler test --uncached` | Bypasses the depot, replay, fast-edit, and test slicing completely |
| "Why didn't cold test slicing activate?" | `WHIZZLER_TEST_SLICE_EXPLAIN=1 whizzler test -p pkg --lib name` | Shows the exact guard that declined slicing (e.g., `OUT_DIR`, FFI, >4 files, small crate) |
| "Disable all fast-test shortcuts for one run" | `WHIZZLER_FAST_TEST_OFF=1 WHIZZLER_TEST_SLICE=0 whizzler test ...` | Forces a standard Cargo-driven test run |
| "Disable dev early cutoff for one build" | `WHIZZLER_DEV_EARLY_CUTOFF=0 whizzler build` | Uses stock `rustc` crate hashing instead of interface-only hashing |
| "A crate uses an unsupported backend feature" | `WHIZZLER_FALLBACK=llvm whizzler build` | Retries *only* that crate with LLVM while keeping everything else on Whizzler |
| "My laptop is on battery / fans are loud" | `whizzler build --cpu quiet` | Uses a quarter of your cores at background priority (`adaptive` defaults to half cores at normal priority on battery) |
| "Background daemon feels stale" | `whizzler pool shutdown` | Stops all `whizzlerd-v2` workers cleanly (fresh ones start automatically next build) |
| "Check if any cached object got corrupted" | `whizzler depot audit` | Re-hashes every depot entry and quarantines bad files |

---

## Plain-English Glossary

| Term you might see | What it actually means |
|---|---|
| **Depot (`~/.whizzler/depot`)** | Whizzler's machine-wide build cache shared across all your repos, branches, and worktrees. |
| **LLVM** | The large C++ compiler backend standard `rustc` uses to generate machine code. Whizzler replaces it with its own faster pure-Rust backend. |
| **LLVM fallback** | Retrying a single crate with standard LLVM if it hits an unsupported feature. Off by default for unsupported constructs so gaps stay visible; opt in with `WHIZZLER_FALLBACK=llvm` or forbid with `WHIZZLER_STRICT=1`. |
| **`.rmeta` (crate metadata)** | The interface summary file Rust writes so downstream crates know a library's types and functions. |
| **Dev early cutoff** | Hashing only a crate's public interface (not private function bodies) in `-O0` dev builds so downstream crates reuse cached builds instead of recompiling. |
| **Target lock (`.cargo-lock`)** | A file lock Cargo puts in `target/` so two builds don't overwrite each other. Whizzler avoids waiting on it via zero-Cargo direct runs and lock-free slots. |
| **Lock-free slot (`~/.whizzler/slots/`)** | A temporary extra `target/` folder Whizzler leases automatically for `test`, `check`, and `clippy` when your main `target/` is busy. |
| **Test harness** | The executable Cargo builds containing your `#[test]` functions plus Rust's built-in test runner. |
| **Call-graph scoped tests** | Running only the tests that can actually reach the function(s) you edited, computed from `rustc`'s own call graph (`.whizzler-testgraph`). |
| **Fast-patch / Splice** | Updating a changed function directly inside an existing compiled executable in milliseconds instead of re-linking the whole binary. |
| **Unwind slack (ARM64)** | Extra room reserved in Apple Silicon exception-unwinding tables so fast-patching works even when a function uses `String`/`Vec`/`Drop`/`catch_unwind` or grows in size. |
| **AST / Cold test slice** | Walking the Rust syntax tree from your matched `#[test]` functions to compile only the tiny subset of a giant crate your test actually touches. |
| **Fail closed** | Safety guarantee: whenever a shortcut isn't 100% certain to match Cargo's exact answer, Whizzler refuses the shortcut and runs the normal safe build instead. |
| **Copy-on-Write (APFS clone / reflink)** | A filesystem feature where copying a file is instant and takes almost zero extra disk space until modified. |
| **Daemon (`whizzlerd-v2`)** | Whizzler's lightweight background worker keeping compiler state warm in RAM between builds (auto-exits when idle). |
| **Budget lockfile (`.whizzler/budget.lock`)** | A sorted, line-number-free allowlist of workspace compile-speed hotspots checked in CI with `whizzler budget lock --check`. |

---

## Where to Go Next

- **[Main README](../README.md)** — Headlines, platform downloads, benchmark charts, and CLI summary
- **[Usage, Depot & Replay Guide](usage-and-store.md)** — Complete reference for flags, depot management, `whizzler live`, and replay
- **[Compiler Internals](compiler-internals.md)** — Crate architecture, SSA IR, register allocator, LTO, and binary patching
- **[Benchmarks](benchmarks.md)** & **[Paired 200 (Rust vs. Blood vs. Whizzler)](../bench/paired200/README.md)** — Full suites and reproduction commands
- **[Verification](verification.md)** & **[Security & Integrity](security-and-integrity.md)** — Correctness test suites and cache trust model
