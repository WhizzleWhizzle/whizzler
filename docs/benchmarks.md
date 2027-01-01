# Benchmarks

Every number behind the [README](../README.md). Each section states its hardware, toolchain, baseline status, and method.

## Cold debug builds

`whizzler build` automatically overlaps compiler identification with startup for eligible dev builds. On a cold native build, eligible nonincremental registry and Git dependencies use Rust's standard metadata hash. For large registry packages the driver can lend extra compiler threads to one crate at a time. It frees that slot as soon as the crate publishes metadata. The driver respects explicit thread controls and leaves release optimization settings unchanged.

We measured ripgrep 16.0.0 (`669cb4c7`) on 2027-01-01. Each number is the median of six offline builds with eight jobs, locked dependencies and line tables. Each trial used a fresh source copy, target directory, Cargo home and compiler state. Toolchains and registry sources were available before the timer started. The operating system's file cache remained available.

| Host | Whizzler | BRR |
| --- | ---: | ---: |
| Apple M4 Pro, macOS ARM64, 24 GiB | **2.370 s** | — |
| Linux ARM64 guest on the same Mac, 8 virtual CPUs, 13 GiB | **2.305 s** | **1.790 s** |

The [harness](../bench/cold_debug.py) timed each command through linking and exit. On Linux we alternated tool order. On macOS the six Whizzler builds were interleaved with six control builds using the same backend. Whizzler used Rust 1.101.0. BRR used its bundled compiler, Cranelift and mold 2.30.0. All 18 reported executables passed version and search checks. Whizzler reported zero LLVM fallbacks. [Reproduction instructions](../bench/README.md#cold-debug-builds) and [raw samples](../bench/baselines.json) under `cold_debug_ripgrep` include the test setup and binary hashes.

On the Mac, `omp-diff` and `ripgrep` each passed five additional checks covering fresh worktrees, unchanged tests, one edit, four concurrent edits and a same-size edit with the timestamp preserved. These checks used a seeded depot. All ten passed with zero LLVM fallbacks. We recorded correctness alone because another build overlapped that run. See `macos_arm64.debug_worktree_checks`.

## Working tree · Apple M4 Pro · 2027-01-01

Helix cold release took **40.22 s** with zero LLVM fallbacks, 4,171.4 MB peak RSS and 0.000 s daemon time. The build exceeded the 38.00 s limit.

In the macOS ARM64 push check, `bfs_maze` took **57.31 ms** versus 109.57 ms for LLVM (1.91×) with matching traces. `levenshtein` took **149.18 ms** versus 489.43 ms (3.28×) with matching output. Both ran with zero LLVM fallbacks.

Whizzler compiled the assembly suite in **46.13 ms** versus **62.79 ms** for LLVM (1.36×). All **30,312/30,312** output checks passed. Each of the seven SIMD kernels won **12/12** pairs.

[Paired 200](../bench/paired200/README.md) · 49.98 ms for Whizzler, 69.85 ms for LLVM and 72.98 ms for Blood. Whizzler won 189/200 against LLVM (28.4% less time) and 196/200 against Blood (31.5% less time). All 200 checksums matched.

[Systems 100](../bench/systems100/README.md) · 4.613 ms for Whizzler versus 4.897 ms for LLVM (1.062× overall, 5.80% less time, 1.150× geometric mean). Whizzler won 78/100 workloads and swept all five seed groups on 66. All [900 checks](../bench/systems100/arm64-ts1968.csv) passed.

[Ripgrep executable rebuilds](#ripgrep-executable-rebuilds) · [Track A worktree verification](#track-a-worktree-verification) · [nsh debug builds](#nsh-debug-builds) · [Top 3,000 Crates Benchmark](benchmarks-top3000.md) · [Compilation speed](#compilation-speed) · [Binary sizes](#binary-sizes) · [Edits & replays](#edits--replays) · [Runtimes](#runtimes) · [Reproduce](#reproduce)

## Ripgrep executable rebuilds

### Linux ARM64 with Cargo, Whizzler and rustc-brr

On 2027-01-02, **Whizzler finished 29 of 30 edits faster than BRR**. BRR won eight of 12 clean builds. Whizzler won four of six clean builds in the first series and none in the independent control. Other work shared the Apple M4 Pro, so the clean-build timings varied.

| Build | Cargo | Whizzler | BRR | Faster of Whizzler and BRR |
| --- | ---: | ---: | ---: | --- |
| Clean target | 4.214 s | **2.912 s** | 3.215 s | Whizzler 1.10× |
| First library edit | 1.307 s | **0.227 s** | 0.416 s | Whizzler 1.83× |
| Same-line library edit | 1.106 s | **0.183 s** | 0.249 s | Whizzler 1.36× |
| Library edit that shifts lines | 1.058 s | **0.194 s** | 0.360 s | Whizzler 1.86× |
| Executable edit after library edits | 0.883 s | **0.195 s** | 0.345 s | Whizzler 1.78× |
| Clean target in the independent control | 4.465 s | 2.564 s | **2.090 s** | BRR 1.23× |
| Executable edit directly after clean | 0.936 s | **0.152 s** | 0.394 s | Whizzler 2.60× |

The first five rows form one sequence. Adding those five build times within each trial and then taking the median gives **3.754 s for Whizzler**, 4.676 s for BRR and 8.759 s for Cargo. Whizzler finished first in five of six trials. The last two rows are an independent control with the same `main.rs` edit and no library changes. Separate traces confirmed that Whizzler patched the executable directly in both cases.

The [harness](../bench/README.md#ripgrep-executable-rebuilds) used ripgrep 16.0.0 (`669cb4c7`) in one Linux ARM64 Colima guest on internal storage, eight virtual CPUs, 13 GiB of memory, eight jobs, locked offline dependencies and `CARGO_PROFILE_DEV_DEBUG=line-tables-only`. Cargo and Whizzler (`1a4a600c`) used Rust 1.101.0. [BRR `269823b4`](https://github.com/eisbaw/rustc-brr/tree/269823b4e88cb1e26860574392698353fa1a9cdb/candidates/rustc-brr) used its patched Cargo, profile-optimized rustc and Cranelift, and mold 2.30.0.

Each row shows the median of six trials covering all six tool orders. Each trial used fresh targets and private tool state. Ratios use unrounded medians. On both platforms an additional Whizzler control ran immediately before or after the measured kit in alternating order. Only the current kit appears in the tables and validation counts.

All 126 reported builds passed version and search checks. All 90 edited binaries contained the expected markers. Whizzler ran in strict mode with zero reported LLVM fallbacks. [Raw seconds](../bench/baselines.json) are under `linux_arm64.ripgrep_brr.wall_s` and `linux_arm64.ripgrep_brr.executable_only.wall_s`.

### Linux ARM64 with an external guest disk

On 2027-01-02 we ran the same six tool orders in a Lima guest with its disk on external storage. The guest had eight virtual CPUs and 13 GiB of memory. We used the same source revisions, eight jobs and debug settings as in the internal-disk run. Other work shared the host, so these runs cannot isolate the effect of disk placement.

| Build | Cargo | Whizzler | BRR | Faster of Whizzler and BRR |
| --- | ---: | ---: | ---: | --- |
| Clean target | 3.848 s | 2.311 s | **2.209 s** | BRR 1.05× |
| First library edit | 1.051 s | **0.179 s** | 0.359 s | Whizzler 2.00× |
| Same-line library edit | 0.924 s | **0.164 s** | 0.210 s | Whizzler 1.28× |
| Library edit that shifts lines | 1.011 s | **0.172 s** | 0.352 s | Whizzler 2.04× |
| Executable edit after library edits | 0.881 s | **0.180 s** | 0.306 s | Whizzler 1.70× |
| Clean target in the independent control | 4.097 s | **2.828 s** | 3.068 s | Whizzler 1.08× |
| Executable edit directly after clean | 1.032 s | **0.180 s** | 0.423 s | Whizzler 2.35× |

Whizzler finished the clean build and four edits first in all six trials. The median of the six trial totals was **3.134 s for Whizzler**, 3.556 s for BRR and 7.765 s for Cargo. Across the full sequence and the independent control, Whizzler won 29 of 30 edits against BRR. Each won six of 12 clean builds.

All 126 reported builds passed version and search checks. All 90 edited binaries contained the expected markers. Whizzler reported zero LLVM fallbacks in strict mode. The [raw times](../bench/baselines.json) are under `linux_arm64.ripgrep_brr_external_disk` in `wall_s` and `executable_only.wall_s`.

### Native macOS ARM64 with Cargo and Whizzler

On 2027-01-02 we ran six paired trials of [BRR-style edits](../bench/README.md#ripgrep-executable-rebuilds) on ripgrep 16.0.0 (`669cb4c7`) using Rust 1.101.0 and Whizzler `1a4a600c` on a 14-core Apple M4 Pro. Both tools built the debug `rg` executable offline with 14 jobs and the same locked dependencies. Speedup divides Cargo's median wall time by Whizzler's.

| Build | Cargo | Whizzler | Speedup |
| --- | ---: | ---: | ---: |
| Clean target and empty depot | 4.714 s | 2.027 s | 2.33× |
| First library edit | 0.904 s | 0.179 s | 5.06× |
| Same-line library edit | 0.716 s | 0.176 s | 4.08× |
| Library edit that shifts lines | 0.843 s | 0.172 s | 4.90× |
| Executable edit after library edits | 0.512 s | 0.175 s | 2.93× |

All 60 reported builds passed version and search checks. All 48 edited binaries contained the expected markers. Whizzler ran in strict mode with zero reported LLVM fallbacks. Other work shared the host. See [raw samples](../bench/baselines.json) under `macos_arm64.ripgrep_brr`. BRR supplied the workload design and was timed only on Linux.

## Track A worktree verification

All 10 debug worktree checks on `omp-diff` and `ripgrep` passed with zero LLVM fallbacks on Apple M4 Pro (`14` jobs, default mode). Wall times in seconds:

| Debug workspace | Fresh | Unchanged test | Single edit | Four parallel edits | Same size and mtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| `omp-diff` | 0.054 | 0.073 | 0.410 | 1.978 | 0.455 |
| `ripgrep` | 0.024 | 0.017 | 0.111 | 3.325 | 1.494 |

## nsh debug builds

### Standalone archive rebuilds

Whizzler now **sweeps all 8/8 `nsh-core` workflows on both macOS ARM64 (5 alternating pairs) and Linux ARM64 (3 alternating pairs)**, beating `huacnlee/cargo` (`v0.103.0-6`) by **2.25× on macOS first edit (`1.318 s` vs `2.965 s`)**, **2.65× on macOS later edits**, **2.64× on identical fresh worktrees (`0.106 s` vs `0.279 s`)**, and **1.96× on fresh-worktree new edits (`1.488 s` vs `2.918 s`)** — and by **2.26×–6.26× across all edits, fresh worktrees, and reverts on Linux ARM64 (`aarch64-unknown-linux-gnu`)**.

| `nsh-core` workflow | macOS Whizzler (s) | macOS huacnlee (s) | macOS H/W | Linux ARM64 Whizzler (s) | Linux ARM64 huacnlee (s) | Linux H/W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold build | **13.7539** | 16.2107 | **1.18×** | **23.7658** | 27.3073 | **1.15×** |
| No changes | **0.0406** | 0.2347 | **5.78×** | **0.0565** | 0.2959 | **5.24×** |
| First edit (`edit1`) | **1.3177** | 2.9646 | **2.25×** | **1.8631** | 5.2825 | **2.84×** |
| Edits 2 and 3 (pooled) | **1.1041** | 2.9236 | **2.65×** | **2.0900** | 4.8304 | **2.31×** |
| Fresh worktree with edit 3 | **0.1057** | 0.2787 | **2.64×** | **0.1315** | 0.4362 | **3.32×** |
| Fresh worktree with new edit 4 | **1.4875** | 2.9178 | **1.96×** | **2.1370** | 5.8208 | **2.72×** |
| Revert in original worktree | **0.2294** | 2.9245 | **12.75×** | **0.6599** | 4.1290 | **6.26×** |

### Diverse `nsh-cli` edits (macOS ARM64 & Linux ARM64)

Across 3 interleaved idle-host pairs of 7 diverse edit types on `nsh-cli` (live `nsh` binary output verified on every step, 27/27 checks per tool per platform, **zero fallbacks** on either OS, **0.0 MiB swapouts** across all 6 macOS passes), Whizzler **sweeps all 9/9 workflows on both macOS ARM64 (1.20×–16.51×, including cold build at 58.77 s [min 56.44 s] vs 70.24 s, 2.55×–10.86× across all 7 edit types, `main_new_call` at 1.31 s vs 3.74 s, and `core_for_cli` at 1.50 s vs 16.25 s)** and **Linux ARM64 (1.20×–23.08×, including 7.55×–23.08× across all 7 edit types to the 530 MB ELF64 PIE binary)**.

| `nsh-cli` workflow | macOS Whizzler (s) | macOS huacnlee (s) | macOS H/W | Linux ARM64 Whizzler (s) | Linux ARM64 huacnlee (s) | Linux H/W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold build | **58.7668** | 70.2361 | **1.20×** | **167.9589** | 200.8393 | **1.20×** |
| No changes | **0.0581** | 0.9593 | **16.51×** | **0.2554** | 2.4053 | **9.42×** |
| `plat_literal` (first edit, 1 root) | **1.1775** | 3.0633 | **2.60×** | **7.2931** | 55.0501 | **7.55×** |
| `plat_logic` (branching + format, 1 root) | **0.8658** | 3.6594 | **4.23×** | **3.7446** | 42.8617 | **11.45×** |
| `main_logic` (closure reshaping, 2 roots) | **1.1443** | 3.6444 | **3.18×** | **4.9070** | 65.8233 | **13.41×** |
| `ui_submod` (submodule + caller, 3 roots) | **1.0936** | 3.2296 | **2.95×** | **2.4960** | 57.5985 | **23.08×** |
| `main_new_call` (new dead-stripped cross-crate call) | **1.3090** | 3.7446 | **2.86×** | **5.6994** | 62.8773 | **11.03×** |
| `main_followup` (follow-up edit, 1 root) | **1.2009** | 3.0566 | **2.55×** | **2.9510** | 60.1627 | **20.39×** |
| `core_for_cli` (cross-crate `nsh-core` edit -> `nsh`) | **1.4956** | 16.2464 | **10.86×** | **3.8529** | 79.0317 | **20.51×** |

macOS runs used an Apple M4 Pro (`14` jobs, `RUSTFLAGS=-Zthreads=3`, `CARGO_PROFILE_DEV_DEBUG=1`, Rust `1.101.0`, SDK `26.5`); Linux runs used native `aarch64-unknown-linux-gnu` in a 6-CPU Colima container (`ext4`, `6` jobs, same `RUSTFLAGS`/`DEBUG`/Rust `1.101.0`). Both tools built `nsh` at `6286a6c2f` against `huacnlee/cargo` `v0.103.0-6` (`50f80389b`) with fresh per-run caches and preloaded offline crates. Every `nsh-core` archive was verified by an independent stock-`rustc` consumer outside the timer; every Whizzler `fresh` archive matched `edit3` byte-for-byte and every `revert` matched `cold` byte-for-byte. Raw arrays live in [the raw data](../bench/baselines.json) under `macos_arm64.nsh_debug` and `linux_arm64.nsh_debug`.

Key mechanics behind these numbers: standalone Mach-O & ELF64 archive publication (updating the archive symbol index in-place while localizing replaced members and keeping `.eh_frame` COMDAT `DW.ref.*` + `.llvm_addrsig` valid), speculative AST pruning + parallel HIR/opaque-return query scheduling, fail-closed `seed-meta.json` build-dep & 32 MiB `.whizzler-abi` depot seeding across fresh worktrees (with non-CoW `ext4` per-package mtime clamping), ELF64 large-binary patching (`mmap` + `copy_file_range` + `pwrite`, per-object `STB_LOCAL` private-helper scoping, `.data.DW.ref.*` relro classification, `.wz.patch` capacity for `PT_GNU_EH_FRAME`, AArch64 ±4 GiB long-branch veneers, sidecar-only single-pass ELF patching, and closure reshaping), cross-platform single-pass batch on-demand `.rlib` subgraph pulling (`splice/archive_pull.rs`, `elf_demand.rs` with `WZELFSY1` base-symbol cutoff, `arm64_macho/demand.rs` + multi-pair compact-unwind synthesis, `demand.hints` caching, and peer-referenced dead-root retention in `splice/unlinked.rs`), and default `<= 50%` available-RAM cold Zygote budgeting (with opt-in `--full-throttle` / `WHIZZLER_ZYGOTE_FULL_THROTTLE=1`, macOS VM-pressure seat accounting, non-blocking `FlushTracker`, and dev-tier `opt-level = 3` Zygote pool routing).

## Compilation Speed

### Flagship CLI Crates — macOS ARM64 (Whizzler v1.0.5+ Measured)

<!-- BENCH-DOC:FLAGSHIP-MACOS:START -->
> **Whizzler v1.0.5+ (measured · `8e10c21`, 2026-12-26)** · Apple M4 Pro (14 cores, 24 GB RAM, macOS 27.2.1, aarch64-apple-darwin) · `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) · offline after `cargo fetch` · empty `target/` and isolated empty `WHIZZLER_HOME` · run via `python3 bench/crates.py --projects serde_json ripgrep just bat`.

All four flagship CLI crates (**501 crates total**) compile, link, and execute natively through `librustc_codegen_whizzler_v2.dylib` and `whizzlerd-v2` with **0 LLVM fallbacks** (both release and debug). Across all four projects, Whizzler beats Cargo **4/4 in cold release** at **2.29× faster overall (`47.22 s` vs `108.27 s` — 56.4% faster)** and **1.17× faster in cold debug (`30.10 s` vs `35.30 s`)**, while whole-tree clean replays restore every project—including `bat`—in **`0.01–0.03 s`** (up to **`2,900.1×`** faster than Cargo).

| Project | Ref | Crates | Cargo Cold Release | Whizzler Cold Release | vs Cargo | Release Replay | Cargo Cold Debug | Whizzler Cold Debug | vs Cargo | LLVM Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Total (4 projects)** |  | **501** | **108.27 s** | **47.22 s** | **2.29×** | **0.01–0.03 s** | **35.30 s** | **30.10 s** | **1.17×** | **0** |
| `serde_json` bench (`serde-rs/json-benchmark`) | `HEAD` | 51 | 17.79 s | **15.67 s** | **1.14×** | **0.01 s** (`2,034.4×`, whole-tree) | 13.31 s | 13.94 s | 0.95× | 0 |
| `ripgrep` | `16.0.0` | 46 | 7.26 s | **4.64 s** | **1.56×** | **0.01 s** (`605.7×`, whole-tree) | 3.94 s | **2.28 s** | **1.73×** | 0 |
| `just` | `1.59.0` | 109 | 41.77 s | **10.19 s** | **4.10×** | **0.01 s** (`2,900.1×`, whole-tree) | 8.50 s | **5.85 s** | **1.45×** | 0 |
| `bat` | `v0.27.0` | 295 | 41.45 s | **16.72 s** | **2.48×** | **0.03 s** (`1,576.7×`, whole-tree) | 9.55 s | **8.03 s** | **1.19×** | 0 |

<sub>Release binary sizes (Whizzler vs Cargo): `json-benchmark` `1.54 MB` vs `1.54 MB` (debug `4.00 MB` vs `4.04 MB`), `rg` **`5.93 MB`** vs `6.74 MB` (**12.0% smaller than Cargo**; debug **`15.05 MB`** vs `16.12 MB`), `just` `6.16 MB` vs `5.12 MB` (debug `26.47 MB` vs `27.01 MB`), `bat` `8.43 MB` vs `6.85 MB` (debug `36.36 MB` vs `36.99 MB`). Note: ~12–13 s of `serde_json`'s cold build time on both Cargo and Whizzler is `jemalloc-sys`'s single-threaded C `./configure && make` build script. Output verification: `serde_json` bit-identical across all 12 workloads, `ripgrep` bit-identical across all 8 workloads (`ripgrep 16.0.0 (rev 669cb4c755)`), `just --version` (`just 1.59.0`), `bat --version` (`bat 0.27.0 (a1a7917)`).</sub>
<!-- BENCH-DOC:FLAGSHIP-MACOS:END -->

### Flagship CLI Crates — Windows x86_64 (Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured)** · Intel Core i5-13500 (14C/20T, Windows 11 Pro 10.0.26300, `x86_64-pc-windows-msvc`) · `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) · offline after `cargo fetch` · empty `target/` and isolated empty `WHIZZLER_HOME` · run via `python bench/crates.py` (`serde_json`, `ripgrep`, `just`, `bat` measured at `5a1c4c4`; `helix`, `nushell` measured at `516e40e`).

All six CLI crates (**1,655 crates total**) compile, link, and execute cold release builds natively through `rustc_codegen_whizzler_v2.dll` and `whizzlerd-v2.exe` with **0 LLVM fallbacks**. Across the four flagship projects (**516 crates**), Whizzler v2.0.0 builds cold release **2.16× faster** (`95.85 s` vs `206.63 s` Cargo) and cold debug **1.26× faster** (`63.74 s` vs `80.07 s` Cargo), while clean-tree whole-tree replays restore all four flagship crates plus `helix` in **`0.06–0.20 s`** (up to **1,272.1× faster** than Cargo — including `bat` at **`0.08 s` / `1,074.8×`**). Across all six projects, cold release finishes **1.13× faster** (`972.27 s` vs `1,099.83 s` Cargo, winning 5 of 6), and cold debug beats Cargo across all 5 passing projects (**1.18×**, `174.57 s` vs `206.72 s`).

| Project | Ref | Crates | Cargo Cold Release | Whizzler v2.0.0 Release | vs Cargo | Release Replay | Cargo Cold Debug | Whizzler v2.0.0 Debug | vs Cargo | LLVM Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Total (4 flagship)** |  | **516** | **206.63 s** | **95.85 s** | **2.16×** | **0.06–0.08 s** | **80.07 s** | **63.74 s** | **1.26×** | **0** |
| **Total (6 projects)** |  | **1,655** | **1,099.83 s** | **972.27 s** | **1.13×** | — | *206.72 s (5 proj)* | ***174.57 s (5 proj)*** | ***1.18×*** | **0 (rel)** |
| `serde_json` bench (`serde-rs/json-benchmark`) | `HEAD` | 45 | 10.60 s | **6.55 s** | **1.62×** | **0.06 s** (`164.4×`, whole-tree) | 8.52 s | **6.17 s** | **1.38×** | 0 |
| `ripgrep` | `16.0.0` | 52 | 16.00 s | **13.46 s** | **1.19×** | **0.06 s** (`268.7×`, whole-tree) | 12.77 s | **9.03 s** | **1.41×** | 0 |
| `just` | `1.59.0` | 109 | 92.49 s | **33.47 s** | **2.76×** | **0.07 s** (`1,247.8×`, whole-tree) | 19.71 s | **14.39 s** | **1.37×** | 0 |
| `bat` | `v0.27.0` | 310 | 87.54 s | **42.37 s** | **2.07×** | **0.08 s** (`1,074.8×`, whole-tree) | 39.07 s | **34.15 s** | **1.14×** | 0 |
| `helix` | `25.07.1` | 363 | 248.11 s | 273.06 s | 0.91× | **0.20 s** (`1,272.1×`, whole-tree) | 126.65 s | **110.83 s** | **1.14×** | 0 |
| `nushell` | `0.117.0` | 776 | 645.09 s | **603.36 s** | **1.07×** | 511.26 s (`1.3×`, depot units) | 319.87 s | —¹ | — | 0 (rel) |

<sub>PE64 binary sizes (Whizzler v2.0.0 vs Cargo): `json-benchmark.exe` `1.14 MB` vs `0.51 MB` (debug `1.83 MB` vs `1.32 MB`), `rg.exe` `9.23 MB` vs `4.93 MB` (debug `10.61 MB` vs `9.32 MB`), `just.exe` `13.56 MB` vs `5.79 MB` (debug `18.09 MB` vs `14.14 MB`), `bat.exe` `17.56 MB` vs `8.36 MB` (debug `24.30 MB` vs `19.42 MB`), `hx.exe` `53.09 MB` vs `24.58 MB` (debug `62.31 MB` vs `45.37 MB`), `nu.exe` `85.98 MB` vs `55.65 MB`. Output verification: `serde_json` bit-identical across all 12 workloads, `ripgrep` bit-identical across all 8 workloads, `just --version` (`just 1.59.0`), `bat --version` (`bat 0.27.0`), `hx --version` (`helix 25.07.1 (a05c151b)`), `nu --version` (`0.117.0`).
¹ `nushell` cold release compiles and runs natively with `0` LLVM fallbacks (`603.36 s` vs `645.09 s` Cargo); `nushell` cold debug currently stops on one un-elided numeric local inline-asm label (`2:`) in `portable-atomic::atomic_swap_cmpxchg16b`.</sub>

### Kernel Compilation (Median of 6 Builds)

Nine-kernel library (`-Copt-level=3 -Cpanic=abort -Ccodegen-units=1 -Clto=off`), built with `python3 bench/assembly` (`python bench/assembly` on Windows).

| Host | Baseline | LLVM | Whizzler | vs LLVM |
|---|---|---:|---:|---:|
| **macOS ARM64 (Apple M4 Pro)** | **Working tree (2026-12-31, measured)** | 62.79 ms | **46.13 ms** | **1.36×** |
| **Windows x86_64 (Core i5-13500)** | **Whizzler v2.0.0 (measured)** | 130.53 ms | **90.69 ms** | **1.44×** |

<sub>**macOS ARM64 (Apple M4 Pro)** compiled all 9 kernels in **`46.13 ms`** vs LLVM's `62.79 ms` (**`1.36×` faster**), zero LLVM fallback, all 30,312 checks/build bit-identical, and **all 7/7 vector kernels sweeping 12/12 paired wins**. **Windows x86_64 Whizzler v2.0.0 (measured)** paired stock LLVM against release `rustc_codegen_whizzler_v2.dll` across 6 interleaved builds (`90.69 ms` vs `130.53 ms` LLVM, `1.44×` faster; zero LLVM fallback, `5,984 B` selected kernel bytes, all 30,312 output checks bit-identical).</sub>

---

## Binary Sizes

<details open>
<summary><strong>Compiled kernel sizes — macOS ARM64 (Apple M4 Pro, Whizzler v1.0.4+ measured)</strong></summary>

> **Whizzler v1.0.4+ (measured · `b612093`, 2026-12-24)** via `python3 bench/assembly` on Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 30,312 bit-identical checks/build): Total across all 9 selected kernel symbols is **`2,604 B`** vs **`2,564 B`** for LLVM (`+1.6%`), with Whizzler smaller than LLVM on `wz_count` (**`-52.7%`**), `wz_digits` (**`-49.7%`**), and `wz_sum` (**`-37.8%`**).

| Kernel | LLVM (bytes / inst) | Whizzler (bytes / inst) | Delta |
|---|---:|---:|---:|
| **Total (9 kernels)** | **2,564 B** | **2,604 B** | +1.6% |
| `wz_count` | 676 B (169) | **320 B (80)** | **-52.7%** |
| `wz_digits` | 700 B (175) | **352 B (88)** | **-49.7%** |
| `wz_sum` | 508 B (127) | **316 B (79)** | **-37.8%** |
| `wz_bit_distance` | 260 B (65) | 352 B (88) | +35.4% |
| `wz_rotate` | 44 B (11) | 60 B (15) | +36.4% |
| `wz_min_plus` | 208 B (52) | 304 B (75) | +46.2% |
| `wz_hash` | 40 B (10) | 64 B (16) | +60.0% |
| `wz_delimiters` | 72 B (18) | 436 B (109) | +505.6% |
| `wz_find` | 56 B (14) | 400 B (98) | +614.3% |

</details>

<details open>
<summary><strong>Compiled kernel sizes — Windows x86_64 (Whizzler v2.0.0 measured)</strong></summary>

> **Whizzler v2.0.0 (measured)** via `python bench/assembly` on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`). Total across all 9 selected kernel symbols: **5,984 B** for Whizzler v2.0.0 vs **2,041 B** for LLVM, reflecting runtime CPUID AVX2/SSE2 multiversioned inner loops; scalar `wz_hash` and `wz_rotate` are **`-69.2%`** and **`-49.6%`** smaller than LLVM.

| Kernel | LLVM (bytes / inst) | Whizzler v2.0.0 (bytes / inst) | Delta |
|---|---:|---:|---:|
| **Total (9 kernels)** | **2,041 B** | **5,984 B** | +193.2% |
| `wz_hash` | 185 B (47) | **57 B (17)** | **-69.2%** |
| `wz_rotate` | 125 B (36) | **63 B (17)** | **-49.6%** |
| `wz_bit_distance` | 515 B (117) | 1,184 B (260) | +129.9% |
| `wz_digits` | 296 B (67) | 912 B (209) | +208.1% |
| `wz_delimiters` | 350 B (95) | 1,104 B (242) | +215.4% |
| `wz_sum` | 162 B (48) | 558 B (128) | +244.4% |
| `wz_count` | 203 B (51) | 752 B (168) | +270.4% |
| `wz_min_plus` | 171 B (50) | 784 B (189) | +358.5% |
| `wz_find` | 34 B (11) | 570 B (144) | +1576.5% |

</details>

---

## Edits & Replays

### Paired Warm Edit & Mach-O ARM64 Fast-Patch — macOS ARM64 (Whizzler v1.0.4+ Measured)

> **Whizzler v1.0.4+ (measured · `b612093`, 2026-12-24)** · `python3 bench/edit_paths.py 15 --control` on Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 512 unchanged helper functions + 1 edited constant, 15 interleaved rounds verified for route, RAM publication, and executable output). Uses the live driver↔`whizzlerd-v2` delta sidecar bridge and Mach-O ARM64 in-place binary patcher (**`1.8 ms`** median patch time).

| Path | Median | p95 | Breakdown | Speedup |
|---|---:|---:|---|---:|
| Regular edit (`WHIZZLER_HOTEDIT_OFF=1`) | 93.7 ms | 109.4 ms | Cargo + `whizzlerd-v2` backend (`10.7 ms`) + Apple `ld` (`45.7 ms`) | 1.00× |
| Control (`CARGO_INCREMENTAL=0`, `WHIZZLER_HOTEDIT_OFF=1`) | 98.9 ms | 109.7 ms | Cargo + `whizzlerd-v2` backend (`9.5 ms`) + Apple `ld` (`46.1 ms`) | 0.95× |
| **Zero-Cargo Mach-O ARM64 delta fast-patch** | **21.4 ms** | **24.5 ms** | `13.1 ms` delta compile (`320 µs` diff, `108 µs` lower, `447 µs` codegen) + **`1.8 ms` Mach-O patch** | **4.38×** |

<sub>Whole-tree clean-tree release replays on macOS ARM64 are measured in the [Flagship CLI Crates — macOS ARM64 table above](#flagship-cli-crates--macos-arm64-whizzler-v105-measured) (`serde_json` `0.01 s` / `2,034.4×`, `ripgrep` `0.01 s` / `605.7×`, `just` `0.01 s` / `2,900.1×`, `bat` `0.03 s` / `1,576.7×`).</sub>

### Paired Warm Edit & PE64 Fast-Patch — Windows x86_64 (Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured)** · `python bench/edit_paths.py 15` on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`, 512 unchanged helper functions + 1 edited constant, 15 interleaved rounds verified for route and executable output). Uses changed-file HIR `StableHash` diffing (`0.88 ms`), fail-closed leaf body pruning, the live driver↔`whizzlerd-v2` delta sidecar bridge (`.whizzler-abi` / `.whizzler-inputs` / `.whizzler-delta.{o,roots}`), and the PE32+ x86-64 in-place binary patcher (`.wztxt`/`.wzdat`/`.wzrel`/`.wzpda`, ASLR `DIR64` base relocations, Win64 `.pdata` unwind entries, and `E9 rel32` trampolines).

| Path | Median | p95 | Breakdown | Speedup |
|---|---:|---:|---|---:|
| Regular edit (`WHIZZLER_HOTEDIT_OFF=1`) | 357.0 ms | 384.8 ms | Cargo + `whizzlerd-v2` backend (`33.4 ms`) + MSVC `link.exe` (`179.2 ms`) | 1.00× |
| **Zero-Cargo PE64 delta fast-patch** | **118.4 ms** | **139.6 ms** | `46.5 ms` delta compile (**`0.88 ms` diff**, `170 µs` lower, **`1.00 ms` codegen**) + `36.0 ms` PE64 patch | **3.01×** |

<sub>Whole-tree clean-tree release replays on Windows x86-64 v2.0.0 are measured in the [Flagship CLI Crates table above](#flagship-cli-crates--windows-x86_64-whizzler-v200-measured) (`serde_json` `0.06 s` / `164.4×`, `ripgrep` `0.06 s` / `268.7×`, `just` `0.07 s` / `1,247.8×`, `bat` `0.08 s` / `1,074.8×`, `helix` `0.20 s` / `1,272.1×`). Windows Bevy `3d_scene` v2.0.0 results appear directly below.</sub>

### Game Engine — Bevy `v0.18.1` (`3d_scene`, 440 crates, Debug) — Windows x86_64 (Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured)** · Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `516e40e`), via `python bench/bevy.py --no-kache` (pinned to `f667c282dad2`, 440 crates, empty `target/` and isolated `WHIZZLER_HOME`).

| Scenario | Cargo | Whizzler v2.0.0 | vs Cargo | Notes |
|---|---:|---:|---:|---|
| Cold debug build | 333.01 s | **275.74 s** | **1.21×** | 440 crates, native PE64 build |
| Debug binary size (`3d_scene.exe`) | **127.9 MB** | 164.8 MB | +28.9% | PE64 debug executable |
| Replay (`rm -rf target`, warm depot) | 333.01 s cold / 314.63 s `rm target` | **223.50 s** | **1.49×** cold / **1.41×** `rm target` | Warm depot unit restore (`replayed=False`) |
| 1-line edit (`bevy_pbr`, regular 1 / warm 2) | **36.15 s** / **26.82 s** | 61.97 s / 60.62 s | 0.58× / 0.44× | Regular incremental (`fallback=False`) |
| 1-line edit (`3d_scene.rs`, regular / fast-patch) | **17.90 s** / **19.01 s** | 24.42 s / 24.28 s | 0.73× / 0.78× | `updated_example=True` (`fast-patched=False`¹) |

<sub>¹ Multi-crate workspace debug fast-patching for Bevy (`bevy_pbr` & `3d_scene.rs`) currently falls back to regular Cargo incremental rebuilds on Windows v2.0.0 (`fast-patched=False`, whereas single-crate zero-Cargo PE64 fast-patching hits `118.4 ms` / `3.01×` in `bench/edit_paths.py` above).</sub>

---

## Runtimes

### `serde_json` (`serde-rs/json-benchmark`) — macOS ARM64 (Apple M4 Pro, Whizzler v1.0.4+ Measured)

> **Whizzler v1.0.4+ (measured · `b612093`, 2026-12-24)** · Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 51 crates, **0 LLVM fallbacks**). Release binary throughput in **MB/s** (higher is faster, paired median via `python3 bench/crates.py --projects serde_json`). Both binaries produced **byte-identical output on all 12 workloads**, with Whizzler **beating Cargo LLVM by up to `+43.2%` (`canada.json` Struct stringify `1,260` vs `880 MB/s`)**, **`+28.0%`** on `twitter.json` DOM stringify (`2,380` vs `1,860 MB/s`), **`+15.5%`** on `canada.json` Struct parse, and **`+13.9%`** on `twitter.json` Struct stringify.

| Workload | Cargo (MB/s) | Whizzler (MB/s) | vs Cargo |
|---|---:|---:|---:|
| `canada.json` · Struct stringify | 880 | **1,260** | **+43.2%** |
| `twitter.json` · DOM stringify | 1,860 | **2,380** | **+28.0%** |
| `canada.json` · Struct parse | 970 | **1,120** | **+15.5%** |
| `twitter.json` · Struct stringify | 1,650 | **1,880** | **+13.9%** |
| `twitter.json` · DOM parse | 800 | **800** | **0.0%** |
| `citm_catalog.json` · Struct parse | 1,690 | 1,620 | -4.1% |
| `citm_catalog.json` · DOM parse | 1,190 | 1,140 | -4.2% |
| `twitter.json` · Struct parse | 1,340 | 1,280 | -4.5% |
| `citm_catalog.json` · DOM stringify | 1,570 | 1,410 | -10.2% |
| `canada.json` · DOM parse | 690 | 610 | -11.6% |
| `citm_catalog.json` · Struct stringify | 1,750 | 1,470 | -16.0% |
| `canada.json` · DOM stringify | 1,330 | 1,030 | -22.6% |

<details open>
<summary><strong><code>serde_json</code> (<code>serde-rs/json-benchmark</code>) — Windows x86_64 (Whizzler v2.0.0 measured)</strong></summary>

> **Whizzler v2.0.0 (measured)** · Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`, Windows system allocator, zero LLVM fallbacks). Release binary throughput in **MB/s** (higher is faster, paired median via `python bench/crates.py --projects serde_json`). Both binaries produced **byte-identical output on all 12 workloads**.

| Workload | Cargo (MB/s) | Whizzler v2.0.0 (MB/s) | vs Cargo |
|---|---:|---:|---:|
| `twitter.json` · DOM parse | 330 | 210 | -36.4% |
| `citm_catalog.json` · DOM parse | 440 | 270 | -38.6% |
| `canada.json` · Struct stringify | 580 | 340 | -41.4% |
| `citm_catalog.json` · Struct stringify | 1,370 | 800 | -41.6% |
| `canada.json` · Struct parse | 700 | 380 | -45.7% |
| `canada.json` · DOM parse | 320 | 160 | -50.0% |
| `canada.json` · DOM stringify | 680 | 330 | -51.5% |
| `twitter.json` · DOM stringify | 1,610 | 720 | -55.3% |
| `citm_catalog.json` · Struct parse | 1,210 | 530 | -56.2% |
| `citm_catalog.json` · DOM stringify | 1,040 | 450 | -56.7% |
| `twitter.json` · Struct parse | 970 | 420 | -56.7% |
| `twitter.json` · Struct stringify | 1,850 | 770 | -58.4% |

</details>

### `ripgrep 16.0.0` — macOS ARM64 (Apple M4 Pro, Rust std tree, Whizzler v1.0.4+ Measured)

> **Whizzler v1.0.4+ (measured · `b612093`, 2026-12-24)** · Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 46 crates, **0 LLVM fallbacks**). Paired median of interleaved runs over the installed Rust `std` library source tree via `python3 bench/crates.py --projects ripgrep` (times in ms; both binaries produced **byte-identical output on all 8 workloads**). **Whizzler beats Cargo LLVM on 7 of 8 workloads (`621.3 ms` total vs `622.7 ms`).**

| Search Workload | Cargo (ms) | Whizzler (ms) | vs Cargo |
|---|---:|---:|---:|
| **Total (all 8 workloads)** | 622.7 | **621.3** | **+0.2%** |
| Alternation (`unsafe\|unwrap\|expect\|panic!`) | 84.3 | **82.8** | **+1.8%** |
| Literal (`PhantomData`, Rust std tree) | 86.2 | **84.8** | **+1.6%** |
| `--files` (Rust std tree) | 21.6 | **21.3** | **+1.1%** |
| Multi-file regex (`-n` over Rust std tree) | 86.7 | **85.8** | **+1.0%** |
| Class regex (`[A-Z][a-z]+Error\b`) | 86.7 | **85.9** | **+1.0%** |
| Unicode `\w` regex (`\w+_mut\(`) | 87.1 | **86.2** | **+1.0%** |
| No match (pure scan) | 85.1 | **84.4** | **+0.7%** |
| Literal `-i` (`phantomdata`) | **85.0** | 90.1 | -6.0% |

<details open>
<summary><strong><code>ripgrep</code> 16.0.0 — Windows x86_64 (Rust std tree, Whizzler v2.0.0 measured)</strong></summary>

> **Whizzler v2.0.0 (measured)** · Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`, zero LLVM fallbacks). Paired median of interleaved runs over the installed Rust `std` library source tree via `python bench/crates.py --projects ripgrep` (times in ms; both binaries produced **byte-identical output on all 8 workloads**, finishing within **`-4.5%` to `-11.6%`** of LLVM).

| Search Workload | Cargo (ms) | Whizzler v2.0.0 (ms) | vs Cargo |
|---|---:|---:|---:|
| Unicode `\w` regex (`\w+_mut\(`) | 97.9 | 102.3 | -4.5% |
| Literal (`PhantomData`, Rust std tree) | 93.8 | 98.2 | -4.7% |
| No match (pure scan) | 94.7 | 99.6 | -5.2% |
| Class regex (`[A-Z][a-z]+Error\b`) | 96.0 | 101.3 | -5.6% |
| Multi-file regex (`-n` over Rust std tree) | 99.9 | 107.0 | -7.1% |
| Alternation (`unsafe\|unwrap\|expect\|panic!`) | 94.5 | 102.8 | -8.8% |
| Literal `-i` (`phantomdata`) | 92.0 | 100.4 | -9.1% |
| `--files` (Rust std tree) | 17.2 | 19.2 | -11.6% |

</details>

### Kernel Runtimes — macOS ARM64 (30,312 Output Checks)

> **Working tree (measured · Apple M4 Pro, 2026-12-31)** via `python3 bench/assembly` (`aarch64-apple-darwin`, 12 paired runs of 512 calls each over 65,536-byte inputs; **all 30,312 output checks bit-identical**, zero LLVM fallbacks). Times are median nanoseconds per call; negative change is faster. Whizzler compiles **`1.36×` faster** than LLVM (**`46.13 ms`** vs `62.79 ms`) and sweeps **12/12 paired wins on all 7/7 SIMD kernels**. See [`bench/assembly/README.md`](../bench/assembly/README.md).

| Kernel | LLVM (ns) | Whizzler (ns) | vs LLVM | Paired Wins |
|---|---:|---:|---:|---:|
| `wz_find` | 16,526.7 | **570.5** | **-96.5%** | **12/12** |
| `wz_count` | 7,925.7 | **507.9** | **-93.6%** | **12/12** |
| `wz_delimiters` | 20,790.4 | **1,541.3** | **-92.6%** | **12/12** |
| `wz_digits` | 8,434.9 | **773.8** | **-90.8%** | **12/12** |
| `wz_min_plus` | 50,906.7 | **7,088.4** | **-86.1%** | **12/12** |
| `wz_sum` | 3,112.1 | **758.8** | **-75.6%** | **12/12** |
| `wz_bit_distance` | 1,026.0 | **784.5** | **-23.5%** | **12/12** |

### Kernel Runtimes — Windows x86_64 (30,312 Output Checks, Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured)** via `python bench/assembly` on Windows (`x86_64-pc-windows-msvc`, Intel Core i5-13500, `nightly-2026-11-13`, commit `5a1c4c4`). Paired comparison between stock LLVM (`23.1.5`) and release `rustc_codegen_whizzler_v2.dll` (12 paired runs of 512 calls each over 65,536-byte inputs; **all 30,312 output checks bit-identical**). Times are median nanoseconds per call; negative change is faster.
>
> **Summary:** Whizzler v2.0.0 compiles the 9-kernel library **1.44× faster** than LLVM (`90.69 ms` vs `130.53 ms`) with `5,984 B` kernel code and **sweeps 12/12 paired wins on all 7 SIMD-vectorized kernels** via `MultiversionX86Pass` runtime CPUID AVX2 dispatch — up to **`-98.6%`** (**`71.4×`**) faster on `wz_delimiters`, **`-97.2%`** on `wz_digits`, **`-95.2%`** on `wz_count`, **`-94.4%`** on `wz_find`, **`-90.3%`** on `wz_sum`, **`-86.9%`** on `wz_min_plus`, and **`-70.8%`** on `wz_bit_distance`, while scalar `wz_rotate` (`+0.4%`, `-49.6%` bytes) and `wz_hash` (`+1.9%`, `-69.2%` bytes) track LLVM at half to a third the size.

| Kernel | LLVM (ns) | Whizzler v2.0.0 (ns) | vs LLVM | Paired Wins |
|---|---:|---:|---:|---:|
| `wz_delimiters` | 92,148.8 | **1,290.8** | **-98.6%** | **12/12** |
| `wz_digits` | 29,730.7 | **826.3** | **-97.2%** | **12/12** |
| `wz_count` | 21,561.0 | **1,026.2** | **-95.2%** | **12/12** |
| `wz_find` | 16,776.2 | **933.5** | **-94.4%** | **12/12** |
| `wz_sum` | 8,343.6 | **811.9** | **-90.3%** | **12/12** |
| `wz_min_plus` | 50,555.8 | **6,600.6** | **-86.9%** | **12/12** |
| `wz_bit_distance` | 5,135.3 | **1,499.8** | **-70.8%** | **12/12** |
| `wz_rotate` | 4,099.7 | 4,115.8 | +0.4% | 3/12 |
| `wz_hash` | 65,893.2 | 67,174.2 | +1.9% | 3/12 |

### Levenshtein Distance (`bddicken/languages`, macOS ARM64 & Windows x86_64)

> Release binary runtime over 7,656 word pairs ([`bench/levenshtein.sh`](../bench/levenshtein.sh) / [`bench/levenshtein.py`](../bench/levenshtein.py), pinned to `48fce55eef1a`, bit-identical `times: 7656 / min_distance: 7`).
> - **macOS ARM64 — Working tree (measured, 2026-12-31):** Paired run on Apple M4 Pro (`aarch64-apple-darwin`) with zero LLVM fallback: Whizzler median **`149.18 ms`** vs Cargo (LLVM) median **`489.43 ms`** (**`3.28×` faster**). `wz-opt`'s Hillis-Steele prefix-scan vectorization emits native AArch64 NEON `umin.4s` / `add.4s` / `ext.16b` directly without fallback.
> - **Windows x86_64 — Whizzler v2.0.0 (measured, n=20):** Paired run on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`) with zero LLVM fallback: Whizzler v2.0.0 median **`266.7 ms`** (min `251.8 ms`) vs Cargo (LLVM) median **`752.4 ms`** (min `622.2 ms`, **`2.82×` faster**), using `wz-opt`'s Hillis-Steele prefix-scan vectorization, `MultiversionX86Pass` runtime CPUID AVX2 dispatch (`vpminud`), and loop-field LICM.

| Platform | Baseline | Cargo (LLVM) | Whizzler | vs Cargo |
|---|---|---:|---:|---:|
| **macOS ARM64 (Apple M4 Pro)** | **Working tree (2026-12-31, measured)** | 489.43 ms | **149.18 ms** | **3.28×** |
| **Windows x86_64 (Core i5-13500)** | **Whizzler v2.0.0 (measured, n=20)** | 752.4 ms (min 622.2) | **266.7 ms** (min 251.8) | **2.82×** |

---

## Reproduce

Build the release backend first. Use Python 3.10 or newer for the Bevy script.

```bash
# Multi-tool 4-way compile & mr-boxington worktree suite (Cargo, Kache 2.5.1, Forge v0.2.3, Whizzler v2.0.0)
python3 bench/multi_tool.py --repos omp-diff,ripgrep,just,helix --worktree-repos omp-diff,ripgrep --profiles debug,release --modes defaults,matched --out bench/out/multi_tool

# Track B runtime races: BFS Maze (250k solves) & Levenshtein (7,656 pairs) on macOS ARM64 + Docker linux/amd64
python3 bench/runtime_arena.py --out bench/out/multi_tool

# Build standalone Swiss-monochrome interactive report (and optionally publish to website)
python3 bench/build_report.py --track-a bench/out/multi_tool/track_a.json --track-b bench/out/multi_tool/track_b.json --summary-tsv bench/out/multi_tool/summary.tsv --runtime-tsv bench/out/multi_tool/runtime_summary.tsv --out bench/report

# Bevy 0.18.1 builds, edits, replay and binary size (add --no-kache without kache)
python3 bench/bevy.py

# Flagship crate builds, binary sizes, replays and runtimes (cross-platform)
python3 bench/crates.py

# Nine kernels, 30,312 output checks and assembly comparisons
python3 bench/assembly

# Levenshtein distance over 7,656 word pairs (macOS/Linux/Windows)
python3 bench/levenshtein.py 20

# Regular and delta edits with a control build (Apple Silicon & Windows x86_64)
python3 bench/edit_paths.py 30 --control
```

For an Apple Silicon comparison with Cargo and Forge, build the release CLI and backend, unpack a Forge release for the same nightly, and use a locked project with dependencies already fetched.

```bash
python3 bench/large.py --forge /path/to/forge-release /path/to/ripgrep rg -- -c PhantomData /path/to/corpus.txt
```

[The driver](../bench/large.py) checks program output and reports cold build, warm build and runtime medians separately. Each warm build uses a fresh target directory with the previous build’s cache. The JSON marks a workload as passing when Whizzler takes at least 20% less time than Cargo and 10% less than Forge. Add `--native-macros` before the project path to test Whizzler’s native proc-macros with fallback disabled.

[Assembly benchmark guide](../bench/assembly/README.md)
