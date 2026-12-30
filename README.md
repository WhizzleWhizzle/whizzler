<p align="center">
  <img src="docs/assets/whizzler-logo.jpg" alt="Whizzler — The Fastest Rust Compiler" width="160" />
</p>

> [!NOTE]
> **[We’re still in Beta]** **New in `v1.0.6` preview (`main`)** · [Full changelog and benchmarks](CHANGELOG.md) · [Download `v1.0.5`](https://github.com/WhizzleWhizzle/whizzler/releases/tag/v1.0.5)

<p align="center">
  <a href="docs/hot-reload.md">
    <img src="docs/assets/hero-whizzler.png" alt="Whizzler v1.0.5: Hot-reload Rust in debug. 3× faster runtimes in release. Drop-in replacement for cargo." width="100%" />
  </a>
</p>

<p align="center">
  <strong><a href="docs/hot-reload.md">Hot-reload Rust in debug → Setup, real-world use case &amp; beginner guide</a></strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg?style=flat-square" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/status-beta-e07a24.svg?style=flat-square" alt="Status: Beta" />
  <img src="https://img.shields.io/badge/rust-stable%20%7C%20nightly-orange.svg?style=flat-square" alt="Rust Stable &amp; Nightly" />
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-446da0.svg?style=flat-square" alt="Platforms" />
  <a href="https://github.com/WhizzleWhizzle/whizzler/releases/tag/v1.0.5"><img src="https://img.shields.io/badge/release-v1.0.5-303743.svg?style=flat-square" alt="Release v1.0.5" /></a>
</p>

<p align="center">
  <strong><a href="https://whizzle.io/whizzler">whizzle.io/whizzler</a></strong>
  &nbsp;·&nbsp; <strong><a href="docs/README.md">Beginner Guide &amp; Fast Testing</a></strong>
  &nbsp;·&nbsp; <strong><a href="docs/hot-reload.md">Hot Reload Guide</a></strong>
  &nbsp;·&nbsp; <a href="https://github.com/WhizzleWhizzle/whizzler/releases/tag/v1.0.5">Downloads (v1.0.5)</a>
  &nbsp;·&nbsp; <a href="CHANGELOG.md">Changelog</a>
  &nbsp;·&nbsp; <a href="docs/benchmarks.md">Full Benchmarks</a>
  &nbsp;·&nbsp; <a href="docs/runtime-hardware-counters.md">Hardware Counters</a>
  &nbsp;·&nbsp; <a href="docs/benchmarks-top3000.md">Top 3,000 Crates</a>
  &nbsp;·&nbsp; <a href="#dont-trust-our-benchmarks-run-them-yourself">Run Them Yourself</a>
  &nbsp;·&nbsp; <a href="docs/verification.md">Verification</a>
  &nbsp;·&nbsp; <a href="docs/compiler-internals.md">Internals</a>
</p>

<p align="center">
  Rust compiler built from scratch — faster builds, faster binaries, smaller footprint, proven to the core, zero Cargo changes. <strong>Drop-in replacement for <code>cargo</code>.</strong>
</p>

> [!TIP]
> **New to Whizzler? Here is the 20-second plain-English summary:**  
> Think of Whizzler as a faster `cargo` — anywhere you type `cargo check`, `cargo test`, `cargo build`, or `cargo build --release`, type `whizzler` instead (no `Cargo.toml` changes needed).
> 1. **Instant everyday checks & up to 84× faster cold / 4× faster warm tests:** Warm body-only `whizzler check` runs in **~20 ms** (**5.2× faster**), warm `whizzler test` patches binaries in place and runs only impacted tests (**15–78 ms** on `ripgrep`, **55 ms / 4.0× faster** on `bat`), cold unit tests in heavy crates auto-slice in under a second (`just` `1.40.0`: **38.79 s → 0.46 s, 84× faster**), and busy `target/` locks are bypassed with lock-free slots (**2.8× faster** under contention).
> 2. **Shared cache across branches & worktrees:** Every compiled crate lives once in `~/.whizzler/depot`, so fresh `git worktree`s and `cargo clean` rebuilds finish in under a second using almost no extra disk space.
> 3. **Faster release binaries (zero LLVM):** Whizzler compiles straight to native ARM64 and x86-64 machine code—beating both stock Rust/LLVM and Blood with 100% bit-identical outputs.
>
> Want a step-by-step walkthrough with cheat sheets, diagrams, troubleshooting, and a plain-English glossary? Read the **[Beginner's Guide & Fast Dev/Testing README](docs/README.md)**.

---

## v1.0.6 preview · Backend coverage

| Area | Result | Details |
|---|---:|---|
| [`stdarch` intrinsic names](CHANGELOG.md#stdarch-intrinsic-coverage) | **3,795 / 3,795 (100%)** | Rust 1.101.0 tests cover 940 non-SVE ARM64 names, 1,734 ARM64 SVE/SVE2 names, and 1,121 x86/x86-64 names. |
| Native assembly | **3,531 ISA forms** | Tests compare 2,253 x86-64 and 1,278 ARM64 instruction forms byte for byte with `llvm-mc`. Whizzler supports `asm_goto`, `asm_goto_with_outputs`, and `global_asm!`. The shared pure-Rust `wz-asm` assembler handles GAS macros, CFI, and SEH. |
| Native ABI | C variadics, `f16`, software `f128` | Includes `va_start` and `va_arg`, ELF `TLSGD` and `TLSDESC`, and Windows ARM64 TLS. |

**Wasm32.** Tests run SIMD, atomics, and exception handling in V8. Strict SIMD fused multiply-add requires `fmaf` for `f32` lanes and `fma` for `f64` lanes. Link a compatible math library or supply these functions as Wasm imports. Explicit relaxed multiply-add uses the relaxed SIMD instruction.

## v1.0.5 · Top 3,000 crates and `stdarch` support

| Milestone | Result | Details |
|---|---:|---|
| **Top 3,000 crates.io (Debug & Release)** | **5,798 / 5,798 (100.0%)** | Every host-compatible build passes under `WHIZZLER_STRICT=1` across **261,549** verified artifacts ([Full Top 3,000 Report](docs/benchmarks-top3000.md)) |
| **Faster than Cargo across crates.io** | **1.41× / 2.21×** | **1.41×** aggregate Cold Debug across 2,897 crates (`4,625.69 s` vs `6,513.54 s`, **31.5 min saved**, **99.8%** `>= 1.00×`) · **2.21×** Release on flagship heavy crates |
| **LLVM Fallbacks** | **0** | Zero LLVM fallbacks and **0** unresolved `llvm.*` symbols across every compiled `.rlib`, `.o`, `.dylib`, and binary |
| **`stdarch` intrinsics** | **Native lowering** | v1.0.5 covered non-SVE ARM64 intrinsics and x86-64 intrinsics from SSE through AVX2. |

---

## Quick Start

### Install (recommended)

**macOS & Linux**

```bash
curl -fsSL https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.sh | sh
```

**Windows x86-64 (MSVC)**

```powershell
irm https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.ps1 | iex
```

### Direct Binary Downloads (`v1.0.5`)

| Platform | Target | Archive |
|---|---|---|
| **macOS Apple Silicon** | `aarch64-apple-darwin` | [whizzler-v1.0.5-aarch64-apple-darwin.tar.gz](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/whizzler-v1.0.5-aarch64-apple-darwin.tar.gz) |
| **Linux x86-64** | `x86_64-unknown-linux-gnu` | [whizzler-v1.0.5-x86_64-unknown-linux-gnu.tar.gz](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/whizzler-v1.0.5-x86_64-unknown-linux-gnu.tar.gz) |
| **Windows x86-64 (MSVC)** | `x86_64-pc-windows-msvc` | [whizzler-v1.0.5-x86_64-pc-windows-msvc.tar.gz](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/whizzler-v1.0.5-x86_64-pc-windows-msvc.tar.gz) |

Verify downloads with [SHA256SUMS.txt](https://github.com/WhizzleWhizzle/whizzler/releases/download/v1.0.5/SHA256SUMS.txt) · [All v1.0.5 release assets](https://github.com/WhizzleWhizzle/whizzler/releases/tag/v1.0.5).

Run Whizzler in any existing Rust workspace — your `Cargo.toml` and `Cargo.lock` stay untouched:

```bash
whizzler live --patch                      # hot-reload Rust edits while your dev app keeps running
whizzler check                             # ~23 ms warm body-only type check (skips downstream crates)
whizzler build                             # dev build; warm edits patch the binary in place
whizzler build --release                   # LLVM-free release build with whole-program LTO
whizzler test                              # fast-patched, call-graph-scoped, lock-free tests (--all-tests for full suite)
whizzler test -p my-crate --lib my_test    # zero-Cargo direct run/patch, lock-free, auto-sliced on big crates
whizzler timeline build --release          # depot hits, per-crate fe/be/lto/link phases, and critical path
whizzler budget                            # rank compile-speed hotspots & lock CI compile budgets
```

New here? Start with the **[Beginner's Guide, Fast Dev Loop & Testing README](docs/README.md)** (or jump straight to **[Fast Testing with `whizzler test`](docs/README.md#fast-testing-with-whizzler-test-all-4-layers)**), or follow the step-by-step **[Hot Reload Guide](docs/hot-reload.md)** for live-patching a running app.

`run`, `rustc`, and `install` use the native backend and shared depot; `check`, `clippy`, `doc`, `rustdoc`, `fix`, `package`, and `publish` reuse the depot; any other Cargo subcommand passes through unchanged. Need LLVM for a single build? Pass `--codegen llvm` and keep the depot. Upgrade anytime with `whizzler kit upgrade`.

---

## Worktrees, Instant Edits & Millisecond Replays

![Worktrees, fast edits & shared depot](docs/assets/bench-worktree-edits.png)

![Instant edits and multi-worktree speed vs. baselines](docs/assets/bench-edits-replays.png)

![Worktrees, instant edits, zero-Cargo fast-patch, and millisecond replay comparison table across Cargo, Kache 2.5.1, Forge v0.2.3, and Whizzler v2.0.0](docs/assets/table-worktree-edits.png)

Whizzler takes the cheapest exact path on every build:

1. **Replay:** Restores fresh worktrees in **0.20 s** on `omp-diff` (**7.27× faster** than Cargo, **1.98×** vs Forge) and **0.64 s** on `ripgrep` (**#1 of 4**, **5.77×** vs Cargo, **1.43×** vs Forge, **-78% disk**), and replays clean `rm -rf target` release builds in **40–80 ms**.
2. **Patch in place:** Recompiles only the changed function and patches Mach-O or PE64 binaries directly — up to **67% faster** incremental edits (`3.01×` on Windows, **2.6 ms** patch time on macOS).
3. **Exact correctness:** Content-hashed change detection passes **52/52** Track A workflows — including `same_size_mtime` edits (`0.88 s`) where Cargo, Kache, and Forge ship stale binaries.
4. **Shared depot & resident daemon:** Deduplicates artifacts across worktrees via APFS/reflink (**up to 78% less disk**), while `whizzlerd-v2` handles true misses natively without LLVM.

---

## Fast Everyday Dev Loop: Check, Test, Early Cutoff & Budgets

Everyday Rust development spends most of its time in tight `check` → `test` → fix loops, not just cold release builds. **With Whizzler, testing is now up to 84× faster cold on public crates (255× on large desktop monoliths), 2×–4× faster warm on every edit or filter switch, and never stalls behind another terminal's `.cargo-lock`**—while failing closed to normal Cargo whenever a shortcut isn't 100% sound:

- **~20 ms warm `whizzler check` & dirty-crate `whizzler clippy`:** When you edit inside a function body (without changing signatures, structs, or macros), `whizzler check` checks only your edited files in RAM inside the warm `whizzlerd-v2` daemon—skipping Cargo startup, disk `.rmeta` writes, and downstream crates on both stable (`1.101.0`) and nightly Rust. `whizzler clippy` runs `clippy-driver` only on changed crates while replaying saved warnings for untouched ones.
- **4-layer fast `whizzler test`:**
  1. **Zero-Cargo direct run & in-place fast-patch:** Separate `build`/`test` hot state (`hot-state-test.json`), instant filter switches (**15.2 ms** on `ripgrep`), and in-place test-binary patching even for functions using `String`/`Vec`/`Drop`/`catch_unwind` and growing bodies (Apple Silicon ARM64 unwind slack + Linux/Windows patchers).
  2. **Call-graph-scoped tests (default on):** Extracts a compiler (`tcx`) call graph (`.whizzler-testgraph`) and runs only impacted tests plus prior failures on warm edits (`ripgrep` `grep-cli`: **13/22** tests in **78.1 ms**; `--all-tests` or `WHIZZLER_SCOPED_TESTS=0` runs everything).
  3. **Automatic cold AST test slicing:** On heavy crates (`build.rs`, `>=20` deps, or `>=25` files), `whizzler test -p <crate> --lib <filter>` extracts only the code reachable from matching `#[test]`s into a tiny depot-backed workspace—cutting `casey/just` cold unit tests from **38.79 s to 0.46 s (84× faster)** and 34-minute desktop monolith tests down to **8 seconds**.
  4. **Lock-free target slots:** When another terminal or IDE holds `.cargo-lock` on `target/`, `test`, `check`, and `clippy` automatically lease an unlocked depot-backed slot in `~/.whizzler/slots/` instead of freezing.
- **Dev-only `.rmeta` early cutoff:** In `-O0` dev/test builds only, Whizzler hashes only public interfaces so body-only edits in a base library let downstream crates hit the depot instead of recompiling—while keeping `--release` 100% untouched.
- **Per-crate `timeline` phases & `whizzler budget` CI guardrails:** `whizzler timeline` breaks every crate into frontend/backend/LTO/link timings, and `whizzler budget` scans workspaces in milliseconds (`7.1 ms` warm on `ripgrep`, `18.6 ms` warm on Whizzler's ~750k LOC repo) to catch monoliths, high `pub` fan-out, and `.rmeta` leaks—locking baselines cleanly in `.whizzler/budget.lock` for CI (`whizzler budget lock --check`).

### Public-Repo Fast Testing & Dev-Loop Benchmarks ([`bench/fast_dev_loop.py`](bench/fast_dev_loop.py))

Measured on Apple M4 Pro (`aarch64-apple-darwin`, Rust `1.101.0`, `WHIZZLER_STRICT=1`, zero LLVM fallbacks, exact test-count parity):

| Public Repo & Workflow | Stock `cargo` | `whizzler` (`WHIZZLER_STRICT=1`) | Speedup |
|---|---:|---:|---:|
| **`casey/just` `1.40.0`** cold `--lib unindent` (4 tests, AST-sliced) | 38.79 s | **0.46 s** | **84.0× faster** |
| **`casey/just` `1.40.0`** warm `--lib unindent` (4 tests) | 98.4 ms | **75.9 ms** | **1.3× faster** |
| **`sharkdp/bat` `v0.27.0`** cold `--lib vscreen` (24 tests, full native) | 92.13 s | **74.20 s** | **1.2× faster** |
| **`sharkdp/bat` `v0.27.0`** warm `--lib vscreen` (24 tests) | 219.8 ms | **55.3 ms** | **4.0× faster** |
| **`BurntSushi/ripgrep` `14.1.1`** warm filter-switch `test -p grep-cli --lib <flt>` | 31.6 ms | **15.2 ms** | **2.1× faster** |
| **`BurntSushi/ripgrep` `14.1.1`** warm body-edit `test -p grep-cli --lib` (scoped `13/22`) | 184.2 ms | **78.1 ms** | **2.4× faster** |
| **`BurntSushi/ripgrep` `14.1.1`** `test` while `target/` locked (`1.5 s` lock hold) | 1,508.0 ms | **536.4 ms** | **2.8× faster** |
| **`BurntSushi/ripgrep` `14.1.1`** `whizzler budget` compile-hotspot scan | — | **32.3 ms cold / 7.1 ms warm** | — |
| **3-crate workspace** warm body-only `check --workspace` | 105.9 ms | **20.2 ms** | **5.2× faster** |
| **3-crate workspace** dev `.rmeta` early cutoff (`midlib` depot hits) | 0 / 3 | **3 / 3** | Zero downstream rebuilds |
| **Large desktop monolith** (`whizzle-desktop` `agents_cache`, 3 tests, cold / warm) | 34m 32s (41 GB) | **8.13 s / 0.08 s** (56 MB) | **255× faster cold** |

**Reproduce these public-repo benchmarks yourself** (no repo build needed if `whizzler` is already installed):

```bash
python3 bench/fast_dev_loop.py                      # runs workspace + just + bat + ripgrep
python3 bench/fast_dev_loop.py --only just,ripgrep  # run a fast subset
python3 bench/fast_dev_loop.py --trials 5 --json bench/out/fast_dev_loop.json
```

*New to any of these terms? Every layer is explained step by step with diagrams and a glossary in the **[Beginner's Guide & Fast Testing README](docs/README.md)**.*

---

## Generated Code Speed (Release Runtimes)

![Generated code speed vs. LLVM](docs/assets/bench-runtime-races.png)

![Track B generated code runtime comparison table: Whizzler v1.0.4 vs Cargo LLVM and Forge v0.2.3 across Levenshtein and BFS Maze on Apple M4 ARM64 and Linux x86-64](docs/assets/table-runtime-races.png)

- **4/4 `#1` clean sweep:** Beats LLVM, `clang -O3`, Forge, and Rattle across every workload and architecture — **2.99× faster** than LLVM (**2.73×** vs `clang -O3`, `163.6 ms`) on Apple M4 Levenshtein, **2.74×** on Linux x86-64, **1.58×** on Apple M4 BFS Maze (`68.3 ms`, `2.02×` vs Forge), and **2.38×** on Linux x86-64 BFS Maze (`75.7 ms`, **1.11× faster than Rattle**).
- **Beats Rust/LLVM and Blood across 200+ paired compute suites:** On Apple M4 Pro with zero LLVM fallbacks and bit-identical checksums on every case, Whizzler sweeps **[`bench/paired200/`](bench/paired200/README.md)** (**49.36 ms** total vs **66.68 ms** Rust/LLVM and **71.80 ms** Blood `0.0.23` — faster on **195/200** vs LLVM and **200/200** vs Blood) and completes the **[180-frame 4,096× Mandelbrot zoom](bench/mandelbrot/README.md)** in **1.32 s** vs **4.92 s** Blood (**3.74× faster**) and **4.96 s** Rust/LLVM (**3.76× faster**).
- **Real-world release speed:** On Apple M4 Pro with zero fallbacks, Whizzler's `ripgrep 16.0.0` beats Cargo LLVM across all 8 workloads (**580.1 ms** vs 585.7 ms), and `serde_json` Struct stringify is **+6.8% faster**.
- **Native SSA optimizer:** Whole-program LTO, prefix-scan vectorization, recurrence lowering, GVN, and LICM emit tight ARM64 NEON and x86-64 code without touching LLVM.
- **Bit-exact parity:** Compiles end-to-end with zero LLVM fallbacks (`WHIZZLER_STRICT=1`) and matches Cargo's SHA-256 outputs byte for byte.

| Paired Compute Suite (Apple M4 Pro, single-threaded, 100% bit-identical) | Rust + LLVM | Blood `0.0.23` | Rust + Whizzler | Whizzler Lead |
|---|---:|---:|---:|---|
| **[Paired 200 workloads](bench/paired200/README.md)** (sum of 200 medians) | 66.68 ms | 71.80 ms | **49.36 ms** | **195/200 vs LLVM (−26.0%) · 200/200 vs Blood (−31.3%)** |
| **[180-frame 4,096× Mandelbrot zoom](bench/mandelbrot/README.md)** (C++17 verified) | 4.96 s | 4.92 s | **1.32 s** | **3.76× faster than LLVM · 3.74× faster than Blood** |

![Whizzler v2 real-world app runtimes: ripgrep 16.0.0 and serde_json](docs/assets/table-real-world-apps.png)

---

## Native SIMD Auto-Vectorization (`bench/assembly`)

![Native SIMD auto-vectorization vs. LLVM](docs/assets/bench-simd-kernels.png)

![Native SIMD auto-vectorization comparison table across 6 fastest kernels on macOS ARM64 and Windows x86-64, 12/12 paired wins and 30,312/30,312 bit-identical checks](docs/assets/table-simd-kernels.png)

- **Sweeps all 7/7 vectorized kernels (12/12 paired wins):** Up to **27.9× faster** than LLVM on Apple M4 Pro (`wz_find` 27.9×, `wz_count` 15.4×, `wz_delimiters` 13.3×, `wz_digits` 10.6×, `wz_min_plus` 7.0×, `wz_sum` 4.1×) and up to **71.4× faster** on Windows x86-64.
- **Faster compiles, smaller code:** Builds the 9-kernel library **1.35× faster** than LLVM on `v1.0.4` (`46.07 ms` vs `62.24 ms`; **`42.73 ms`** on `v1.0.5`, **1.44×** on Windows) with smaller machine code (`2,540 B` vs `2,564 B`).
- **Bit-exact verification:** Checks all 30,312 edge-case inputs against LLVM 23.1.5 for identical byte output.

---

## Cold Release & Debug Builds

![Cold release build speed vs. Cargo](docs/assets/bench-cold-debug.png)

![Track A 4-way cold release and debug build table on Apple M4 Pro: Whizzler v1.0.4 vs Cargo, Kache 2.5.1, and Forge v0.2.3](docs/assets/table-cold-debug.png)

- **4/4 faster than Cargo in cold release:** Beats Cargo across every release tier — `helix` (358 crates) in **29.11 s** on `v1.0.5` (**1.46×** vs Cargo's **42.56 s**, down from **34.72 s** on `v1.0.4`, **59% less CPU**, **45% less RAM**, **4.66× faster** than v1.0.3), `just` in **10.64 s** vs **39.90 s** (**3.75× faster**), `ripgrep` in **5.59 s** vs **7.24 s** (**1.29× faster**, matching Cargo's 6.46 MB binary size at **6.48 MB**), and `omp-diff` in **1.40 s** vs **1.47 s**, with zero LLVM fallbacks.
- **Faster cold debug with lower CPU & disk:** Beats Cargo across all 4 cold-debug tiers (`helix` **18.61 s** vs 21.84 s with **-35% peak RAM** / **-41% CPU** / **-30% APFS disk**, `just` **6.47 s** vs 7.38 s, `omp-diff` **0.90 s** on `v1.0.5` vs 1.50 s, `ripgrep` **2.30 s** on `v1.0.5` with **-39% CPU**) and passes **2,897 / 2,897 (100%)** host-compatible [Top 3,000 crates.io crates](docs/benchmarks-top3000.md) at **1.41×** aggregate Cold Debug (`4,625.69 s` vs `6,513.54 s`, **31.5 min saved**, **2,891 / 2,897 · 99.8%** at `>= 1.00×`) — plus **2.21×** aggregate Release across 17 flagship heavy crates (`polars-sql` **3.20×**, `datafusion-datasource-arrow` **3.23×**, `wasmtime` **2.53×**).
- **Accelerated native C/C++ (`whizzler-cc`):** A 380 KiB fast-path C/C++ launcher with flat-dock binary `WCC1` async shelving beats Cargo across cold C-sys builds without compromising release optimizations (`jemalloc-sys` **1.20×** Cold Debug / **1.17×** Cold Release with **189/189 · 100%** cross-target warm C hits and **0.40 s / 37.6×** full warm replay; `libgit2-sys` **1.03×** Cold Release with **223/223 · 100%** cross-target warm C hits at **1.94×**; `aws-lc-sys` **297/299 · 99.3%** cross-target warm C hits at **1.53×** and **0.31 s / 30.9×** full warm replay; `rdkafka-sys` **1.01×–1.02×** cold and **87/87 · 100%** clean-rebuild C hits).
- **Wins on Windows too:** Beats Cargo across all flagship Windows x86-64 workspaces — **1.26× faster** on CLI tools, **1.14×** on Helix, and **1.21×** on Bevy's 440-crate `3d_scene`.

Deep dives: [Beginner's Guide & Fast Testing](docs/README.md) · [Compiler internals](docs/compiler-internals.md) · [Store & replay](docs/usage-and-store.md) · [Security model](docs/security-and-integrity.md) · [Every benchmark](docs/benchmarks.md) · [Runtime hardware counters](docs/runtime-hardware-counters.md) · [Top 3,000 Crates Benchmark](docs/benchmarks-top3000.md)

---

## Don't trust our benchmarks. Run them yourself.

Every number in this README comes from checked-in scripts in [`bench/`](bench/). Run a 60-second check on your own machine with just the installed binary, or reproduce every chart end to end.

### 1. Test on your own Rust project (60 seconds, no repo clone)

After installing Whizzler from [Quick Start](#quick-start), run this inside any Rust workspace. `WHIZZLER_STRICT=1` aborts if any compilation unit falls back to LLVM:

```bash
# Cold release: Cargo (LLVM) vs Whizzler (zero LLVM fallbacks)
cargo clean && time cargo build --release
cargo clean && time WHIZZLER_STRICT=1 whizzler build --release

# Clean-tree whole-build replay from the shared depot
cargo clean && time whizzler build --release

# Inspect per-crate timings, depot hits, and critical path
whizzler timeline build --release
```

### 2. Race generated code speed with bit-exact verification (no repo clone)

Reproduce the [Levenshtein benchmark](https://github.com/bddicken/languages) (`7,656` word pairs, pinned commit `48fce55eef1a`) directly against stock Cargo LLVM:

```bash
git init /tmp/wz-lev && cd /tmp/wz-lev
git remote add origin https://github.com/bddicken/languages.git
git fetch --depth 1 origin 48fce55eef1aab3d88cbc969ae0824d6fca31fcc && git checkout FETCH_HEAD
cd levenshtein/rust

CARGO_TARGET_DIR=target-llvm cargo build --release --bin code
CARGO_TARGET_DIR=target-wz WHIZZLER_STRICT=1 whizzler build --release --bin code

# Prove byte-for-byte identical output, then time both binaries
xargs ./target-llvm/release/code < ../input.txt > /tmp/out-llvm.txt
xargs ./target-wz/release/code   < ../input.txt > /tmp/out-wz.txt
diff -u /tmp/out-llvm.txt /tmp/out-wz.txt && echo "BIT-IDENTICAL"

time xargs ./target-llvm/release/code < ../input.txt
time xargs ./target-wz/release/code   < ../input.txt
```

### 3. Reproduce every chart in this README (`bench/` harnesses)

Clone the repository and build the release CLI and v2 backend (requires Python 3.10+ and `1.101.0` with `rustc-dev`, `llvm-tools`, and `rust-src`):

```bash
rustup toolchain install 1.101.0 -c rustc-dev -c llvm-tools -c rust-src
git clone https://github.com/WhizzleWhizzle/whizzler.git && cd whizzler
cargo +1.101.0 build --release --locked -p whizzler-conductor -p whizzler-cc -p wz-core
RUSTC_BOOTSTRAP=1 cargo +1.101.0 build --manifest-path v2/crates/wz-mir/Cargo.toml --release --locked
```

Then run any suite directly:

```bash
# Native SIMD kernels — 9 kernels, 30,312 bit-identical checks, linked assembly diff
python3 bench/assembly

# Track B runtime races — BFS Maze (250k solves) + Levenshtein (7,656 pairs) with SHA-256 parity
# Pass --platforms macos_arm64 or linux_x86_64 (Docker), or omit to run both
python3 bench/runtime_arena.py --platforms macos_arm64
python3 bench/levenshtein.py 20

# Flagship CLI crates — cold release/debug, clean replays, ripgrep & serde_json runtimes
python3 bench/crates.py --projects ripgrep just bat serde_json

# Track A cold builds & worktree/agent workflows (add ,kache,forge to --tools if installed)
python3 bench/multi_tool.py --repos omp-diff,ripgrep,just,helix --tools cargo,whizzler

# Public-repo fast testing, warm check, lock-free slots & dev early cutoff (just, bat, ripgrep)
python3 bench/fast_dev_loop.py

# Zero-Cargo in-place fast-patch edits vs regular rebuilds (Apple Silicon & Windows x86-64)
python3 bench/edit_paths.py 15 --control

# Paired Rust vs Blood vs Whizzler runtime suites (200 compute workloads + 180-frame Mandelbrot)
python3 bench/paired200 --trials 6
python3 bench/mandelbrot
```

Already installed Whizzler via Quick Start and want to run the SIMD assembly suite without building from source? Pass your installed backend directly:

```bash
# macOS (.dylib) · Linux (.so)
python3 bench/assembly --backend "$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib"
```

Raw checked-in datasets: [`summary.tsv`](bench/out/multi_tool/summary.tsv) · [`runtime_summary.tsv`](bench/out/multi_tool/runtime_summary.tsv) · [Interactive report](bench/report/index.html) · [Runtime hardware counters](docs/runtime-hardware-counters.md) · [Top 3,000 Crates Benchmark](docs/benchmarks-top3000.md) · [Full methodology & Windows commands](docs/benchmarks.md#reproduce).

---

## Proven Correct

![Upstream Rust verification bento card: 7,029/7,029 stdlib (100%), 497/497 Top 500 crates (0 fallbacks), 21,867/21,970 rustc tests/ui (99.53%), self-hosted rustc 1.60x startup with 0 MB libLLVM, plus macOS ARM64 and Windows x86-64 gate totals](docs/assets/table-verification.png)

- **Top 3,000 crates.io strict gate (`v1.0.5`, macOS ARM64):** **5,798 / 5,798 (100.0%)** host-compatible Debug & Release builds (`2,899` Debug + `2,899` Release across 3,000 unique crates) pass under `WHIZZLER_STRICT=1` with **0 LLVM fallbacks**, **0 failures**, and **0 unresolved `llvm.*` symbols** across **261,549** scanned `.rlib`/`.o`/`.dylib`/binary artifacts, running **1.41× faster in Cold Debug** (`4,625.69 s` vs `6,513.54 s`, 31.5 min saved) and **2.21× faster in Release** on flagship heavy crates ([Top 3,000 Crates report](docs/benchmarks-top3000.md)).

Full per-suite breakdown and reproducibility scripts: [docs/verification.md](docs/verification.md).

---

## Build from Source

Requires pinned Rust `1.101.0` with `rustc-dev`, `llvm-tools`, and `rust-src` to build the backend plugin (`RUSTC_BOOTSTRAP=1`); once deployed, Whizzler compiles any matching stable or nightly Rust workspace.

```bash
rustup toolchain install 1.101.0 -c rustc-dev -c llvm-tools -c rust-src
git clone https://github.com/WhizzleWhizzle/whizzler.git && cd whizzler
cargo +1.101.0 build --release --locked -p whizzler-conductor -p whizzler-cc -p wz-core
RUSTC_BOOTSTRAP=1 cargo +1.101.0 build --manifest-path v2/crates/wz-mir/Cargo.toml --release --locked

# macOS (.dylib) · Linux (.so)
# `kit deploy` picks up `libwhizzler_core.{dylib,so}` from `target/release/` automatically
# (or place it beside the plugin before running `kit deploy`).
target/release/whizzler kit deploy --plugin v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.dylib
export PATH="$HOME/.whizzler/bin:$PATH"
whizzler checkup
```

```powershell
# Windows x86-64 (MSVC)
target\release\whizzler.exe kit deploy --plugin v2\crates\wz-mir\target\release\rustc_codegen_whizzler_v2.dll
$env:Path = "$HOME\.whizzler\bin;$env:Path"
whizzler checkup
```

<sub>Windows MSVC `panic = "unwind"` is handled natively by Whizzler v2 (`--landing-pads` remains accepted for compatibility).</sub>

---

## CLI & Configuration

<details>
<summary><strong>All CLI Commands &amp; Flags</strong></summary>

~~~bash
# Cargo commands with whizzler build flags (removed before Cargo runs; only before `--`;
# every other argument is forwarded to Cargo unchanged, in order)
whizzler [+toolchain] build [--codegen whizzler|whizzler-v2|llvm] [--macros whizzler|llvm] [--landing-pads] [--uncached] [--on-demand] [--cpu adaptive|quiet|full|N] [--jobs-frontend N] [--linker auto|ld64|wild|mold|lld|system] [--no-dev-dylib] [--explain-misses] [--all-tests] [CARGO-ARGS...]
#   build, run, rustc, install                          whizzler plugin + depot
#   test, bench                                         plugin + depot, fast-patch + scoped + sliced + lock-free
#   check, clippy, doc, rustdoc, fix, package, publish  depot + targeted check/clippy + lock-free slots
#   anything else                                       passed to cargo unchanged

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
whizzler live [--debounce DURATION] [--no-restart | --hot] [RUN-ARGS...] [-- APP-ARGS...]
whizzler live --native [-p PACKAGE] [--bin NAME] [-- APP-ARGS...]
whizzler live --hot-file FILE [--hot-fn NAME] [RUN-ARGS...] [-- APP-ARGS...]
whizzler live --hot-crate DIR [--hot-fn NAME] [RUN-ARGS...] [-- APP-ARGS...]

# Help & version
whizzler help [COMMAND]       # or: whizzler COMMAND --help; `whizzler help env` lists every variable
whizzler --version            # also -V; -vV adds commit, channel, toolchains and host
~~~

Start with the **[Hot Reload Guide](docs/hot-reload.md)** for setup, a live HTTP server walkthrough, and everyday commands in plain English.

In the v1.0.6 preview, [`whizzler live --native`](docs/usage-and-store.md#native-development-with-whizzler-live---native) updates compatible functions in a running macOS or Linux app. The next call uses the new code. A failed build leaves the last working version running.

For [file or crate hot reload](docs/usage-and-store.md#in-process-hot-reload), try `whizzler live --hot-file src/keys.rs` in the [plain Rust example](bench/workloads/live-shortcuts). Whizzler generates a temporary dev build without adding a dependency to the app. Use `--hot-crate .` to reload changes across the library's Rust modules.

Help prints to stdout and exits `0`. Usage errors print a `[wz error] …` line and a `[wz hint] …` line to stderr and exit `2`. Other exit codes: `1` when a whizzler command fails (including a `checkup` failure, a corrupt entry found by `depot audit`, or an LLVM fallback refused under `WHIZZLER_STRICT`), `127` when a required tool is not found, and Cargo's or `rustc`'s own code (such as `101`) passed through unchanged.
</details>

<details>
<summary><strong>Environment Variables</strong></summary>

On/off variables follow one rule: a value that is empty or `0` means off, and any other value means on. Unset means the default, which is off unless noted; default-on variables (such as `WHIZZLER_REPLAY` and `WHIZZLER_FAST_DEPS`) are turned off with `0` (`WHIZZLER_FAST_DEPS` is parsed strictly by `wz-mir`: `0`/`false` disables; `1`/`true`/empty/unset enables). Flags on the command line win over variables. `whizzler help env` lists every variable.

| Variable | Effect |
|---|---|
| `WHIZZLER_HOME` | Override installation & state directory (default `~/.whizzler`) |
| `WHIZZLER_STORE` | Override the depot (shared build store) root; wins over every `whizzler depot pin` (default: the pins, then `$WHIZZLER_HOME/depot`) |
| `WHIZZLER_CPU_BUDGET` | CPU budget: `adaptive` (default; leaves cores free for interactive use, `quiet` on battery, every core when unattended such as CI or no display), `quiet`, `full`, or a core count. `--cpu` takes precedence |
| `WHIZZLER_FAST_DEPS=0` | Disable `wz-mir`'s `fast_deps` policy hook (default on; `0`/`false` disables, `1`/`true`/empty/unset enables; stat-validated metadata caching runs via `CachingMetadataLoader` + `RmetaCache`) |
| `WHIZZLER_CPU_CONCURRENCY` / `WHIZZLER_CPU_FRONTEND` | Override Cargo `-j` (when none is given) or per-`rustc` `-Zthreads` |
| `WHIZZLER_POOL_OFF=1` | Disable the resident `whizzlerd-v2` worker pool |
| `WHIZZLER_HOTEDIT_OFF=1` | Disable targeted `check`/`clippy` and zero-Cargo fast edits on all supported hosts (Apple Silicon, Windows x86-64, x86-64 macOS/Linux) |
| `WHIZZLER_FAST_TEST_OFF=1` | Disable zero-Cargo direct test execution and in-place test harness fast-patching (see [Fast Testing](docs/README.md#fast-testing-with-whizzler-test-all-4-layers)) |
| `WHIZZLER_SCOPED_TESTS=0` | Disable default-on compiler call-graph test scoping for warm `whizzler test` runs (`--all-tests` overrides per run) |
| `WHIZZLER_LOCK_SLOTS` | Automatic lock-free target slots when `target/` is busy (default: enabled for `test`, `check`, `clippy`; set `all` to include `build`, or `0` to disable) |
| `WHIZZLER_TEST_SLICE` | Cold AST test slicing for targeted `--lib` unit tests (`auto` default on heavy crates, `1` to force on any crate, `0` to disable; set `WHIZZLER_TEST_SLICE_EXPLAIN=1` for diagnostics) |
| `WHIZZLER_DEV_EARLY_CUTOFF=0` | Disable dev/test-only (`-O0`) interface `.rmeta` early cutoff and downstream depot reuse (default on; never active in `--release`) |
| `WHIZZLER_SPLICE_OFF=1` | Disable in-place binary patching (Mach-O ARM64, PE32+ x86-64, and x86-64 Mach-O/ELF leaf patches) |
| `WHIZZLER_REPLAY=0` / `WHIZZLER_REPLAY_SYNC=1` | Disable whole-build replay or record synchronously |
| `WHIZZLER_DEV_LAZY=1` | Defer unused debug `.rlib` machine codegen until link time (same as `--on-demand`) |
| `WHIZZLER_MACRO_FORCE=1` / `WHIZZLER_MACRO_OFF=1` | Compile proc-macros and host libraries with `whizzler` even where the platform default is off, or with LLVM (default `whizzler` on Apple Silicon and Linux glibc; `WHIZZLER_MACRO_OFF` wins, and `--macros whizzler\|llvm` overrides both) |
| `WHIZZLER_COMPILE_STD=1` | Compile `std` with `whizzler` once per toolchain and flag set |
| `WHIZZLER_FALLBACK=llvm` | Opt into per-crate LLVM fallback when a crate hits an unsupported backend construct or backend error (default `off` fails closed on unsupported constructs while crashes/load errors still fall back; `llvm` or `1` retries only failing crates with LLVM; `forbid` refuses all fallbacks) |
| `WHIZZLER_STRICT=1` | Refuse every LLVM fallback (overrides `WHIZZLER_FALLBACK=llvm`) and fail with exit `1` instead |

</details>

## Repository Layout

[Crates](crates/) · [v2 Crates](v2/crates/) · [Benchmarks](bench/) · [Tests](tests/) · [Documentation](docs/)

## License

Copyright (c) 2026 TradeScriptHQ. Licensed under the [Apache License 2.0](LICENSE). Built by **[Whizzle](https://whizzle.io)**.
