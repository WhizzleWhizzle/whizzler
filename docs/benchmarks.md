# Benchmarks

Every number behind the [README](../README.md). Each section states its hardware, toolchain, baseline status, and method.

## Working tree · Apple M4 Pro · 2026-12-31

Helix cold release passed in **32.95 s** with zero LLVM fallbacks, 3,854.1 MB peak RSS and 0.000 s daemon time.

In the macOS ARM64 push check, `bfs_maze` took **57.31 ms** versus 109.57 ms for LLVM (1.91×) with matching traces. `levenshtein` took **149.18 ms** versus 489.43 ms (3.28×) with matching output. Both ran with zero LLVM fallbacks.

Whizzler compiled the assembly suite in **46.13 ms** versus **62.79 ms** for LLVM (1.36×). All **30,312/30,312** output checks passed. Each of the seven SIMD kernels won **12/12** pairs.

[Paired 200](../bench/paired200/README.md) · 49.56 ms for Whizzler, 68.98 ms for LLVM and 71.95 ms for Blood. Whizzler won 189/200 against LLVM (28.2% less time) and 194/200 against Blood (31.1% less time). All 200 checksums matched.

[Systems 100](../bench/systems100/README.md) · 4.539 ms for Whizzler versus 4.697 ms for LLVM (1.035× overall, 1.131× geometric mean). Whizzler won 73/100 workloads and swept all five seed groups on 62. All [900 checks](../bench/systems100/arm64-ts1951.csv) passed.

## Earlier measurements

> **Measurement Baseline Status (Whizzler v2.0.0)**
>
> - **Whizzler `main` (measured · `00193707`, 2026-12-31) — ARM64 Isel/CFG/Peephole + Runtime Parity Refresh (Apple M4 Pro):** Freshly verified on Apple M4 Pro (`aarch64-apple-darwin`, 14 cores · 24 GB RAM · macOS 27.2.1, Rust `1.101.0`, `WHIZZLER_STRICT=1`, `0` LLVM fallbacks): Track B `bfs_maze` cut to **`56.53 ms`** (`1.92×` vs LLVM `108.35 ms`, `trace_match=True`) and `levenshtein` cut to **`147.68 ms`** (`3.29×` vs LLVM `485.40 ms`, `3.02×` vs `clang -O3`, `output_match=True`); [`bench/paired200`](../bench/paired200/README.md) **`50.56 ms`** vs `70.70 ms` LLVM (`1.398×` / `−28.5%`, **189/200** wins) and `73.83 ms` Blood `0.0.20` (`−31.5%`, **193/200** wins, `200/200` bit-identical); [`bench/systems100`](../bench/systems100/README.md) **`4.70 ms`** vs `4.89 ms` LLVM (`1.040×` / `3.87%` saved, `1.131×` geomean, **69/100** wins, **63** 5-of-5 seed-group sweeps, `900/900` checks in [`arm64-00193707.csv`](../bench/systems100/arm64-00193707.csv)); [`bench/assembly`](../bench/assembly/README.md) **`48.26 ms`** vs `63.91 ms` LLVM (`1.32×`, `30,312/30,312` checks, `12/12` wins across all 7 SIMD kernels); Track A `helix` cold release **`35.11 s`** (`fb=0`, `bin=25.27 MB`, `PASS`).
> - **Whizzler v1.0.5 (measured · `TS-1569`, `TS-1575`, `TS-1580` & Top-3,000 sweep, 2026-12-26) — Cold Debug Pipeline, Direct Mach-O64, Native C/C++ Cache, x86-64 AVX2/Fused SIMD & Top-3,000 Strict Gate (Apple M4 Pro):** Freshly verified on Apple M4 Pro (`aarch64-apple-darwin`, 14 cores · 24 GB RAM · macOS 27.2.1, `nightly-2026-11-13`, `WHIZZLER_STRICT=1`, `0` LLVM fallbacks) via `scripts/bench_gate.py --helix --force`, `bench/multi_tool.py`, and `tests/run_top500.py`: **`helix` cold release cut `-16.2%` to `29.11 s`** (`1.46×` faster than Cargo `42.56 s`, `fb=0`), **`bench/assembly` compile at `42.73 ms`** (`30,312/30,312` bit-identical checks, `12/12` wins across all 7 SIMD kernels), Track B parity at **`66.70 ms`** on `bfs_maze` (`1.59×` vs LLVM, `trace_match=True`) and **`158.05 ms`** on `levenshtein` (`2.78×` vs LLVM, `output_match=True`), Track A `ripgrep` cold debug **`2.30 s`** (`unchanged_test` `0.020 s`, `single_edit` `0.255 s`, `parallel_4_edit` `0.355 s`, `same_size_mtime_edit` `1.191 s`, `12/12 PASS`), **5,798 / 5,798 (100.0%) host-compatible Top-3,000 crates.io builds passing across Debug & Release** with **0 LLVM fallbacks** and **0 unresolved `llvm.*` symbols** across **261,549** scanned artifacts — **1.41×** aggregate paired Cold Debug across all 2,897 crates (`4,625.69 s` vs `6,513.54 s`, `1,887.8 s` / `31.5 min` saved, **2,891 / 2,897 · 99.8%** at `>= 1.00×`), **2.21×** Release across 17 flagship heavy crates, and 380 KiB `whizzler-cc` native C/C++ caching (`jemalloc-sys` **1.20×** cold Debug / **1.17×** cold Release / **100%** cross-target warm C hits / **37.6×** full warm; `libgit2-sys` **1.03×** cold Release / **223/223 · 100%** cross-target warm C hits at **1.94×**; `aws-lc-sys` **99.3%** cross-target warm C hits at **1.53×** / **30.9×** full warm; `rdkafka-sys` **1.01×–1.02×** cold / **100%** clean warm C hits) ([Top 3,000 report](benchmarks-top3000.md)).
> - **Whizzler v1.0.4 (measured) — Multi-Tool 4-Way Suite (Apple M4 Pro & Docker Linux x86-64, Dec 2026):** Freshly measured 4-way comparison pitting **Whizzler v1.0.4** against **Cargo (`1.102.0-nightly`)**, **Kache `2.5.1`**, **Forge `v0.2.3` (`1a743bd24ca2`)**, and **Rattle** on Apple M4 Pro (14 cores · 24 GB RAM · macOS `27.2.1`) and pinned-core Docker `linux/amd64` (`taskset -c 0`) via `bench/multi_tool.py` and `bench/runtime_arena.py`. Covers 4 public repo tiers (`omp-diff`, `ripgrep`, `just`, `helix`), Debug + Release cold builds (**4/4 faster than Cargo in cold release** including `helix` `34.72 s` vs `42.56 s` / `1.23×` and `just` `10.64 s` vs `39.90 s` / `3.75×`, plus `ripgrep` binary `6.48 MB` matching Cargo `6.46 MB`), `mr-boxington`-style worktree/agent workflows (**52/52 Whizzler PASS**, **0 LLVM fallbacks**, `#1` on both `omp-diff` `0.196 s` & `ripgrep` `0.636 s` fresh worktrees, **only tool to PASS `same_size_mtime`** on `ripgrep`), and **4/4 `#1` clean sweep** on Track B runtime races (14–20 measured + 2 warmup, 100% SHA-256 bit-identical parity: ARM64 Levenshtein `163.62 ms` / `2.99×`, ARM64 BFS `68.30 ms` / `1.58×`, Linux x86-64 BFS `75.73 ms` / `2.38×` beating Rattle `83.73 ms`, Linux x86-64 Levenshtein `362.19 ms` / `2.74×`). Raw datasets: [`bench/out/multi_tool/summary.tsv`](../bench/out/multi_tool/summary.tsv) and [`bench/out/multi_tool/runtime_summary.tsv`](../bench/out/multi_tool/runtime_summary.tsv); interactive Swiss-monochrome report: [`bench/report/index.html`](../bench/report/index.html).
> - **Whizzler v1.0.4+ (measured) — Flagship CLI Crates, Kernels & Fast-Patch (Apple M4 Pro, `b612093`, Dec 2026):** Freshly measured on Apple M4 Pro (`aarch64-apple-darwin`, 14 cores · 24 GB RAM · macOS 27.2.1) via `bench/crates.py`, `bench/assembly`, and `bench/edit_paths.py 15 --control`: **2.16× faster cold release overall (`52.76 s` vs `113.82 s` Cargo — 53.6% faster)** winning **4/4** projects (`serde_json` `15.38 s`, `ripgrep` `5.21 s` / `1.65×` with `6.23 MB` binary smaller than Cargo's `6.74 MB`, `just` `11.30 s` / `3.61×`, `bat` `20.87 s` / `2.32×`), **`0.01–0.03 s`** whole-tree clean replays (up to **`3,097.6×`**), **`1.11×` faster cold debug** (`37.37 s` vs `41.34 s`), `serde_json` beating LLVM by up to **`+43.2%`** (`canada.json` Struct stringify `1,260` vs `880 MB/s`), `ripgrep` winning **7/8** workloads, Mach-O ARM64 zero-Cargo fast edits at **`21.4 ms`** (**`4.38×`** vs `93.7 ms` regular, `1.8 ms` patch time), and the 9-kernel assembly suite at **`44.18 ms`** vs `61.70 ms` (**`1.40×`** faster compile, **7/7 SIMD kernels sweeping 12/12 paired wins** up to **`-96.4%` / `27.7×`** on `wz_find`).
> - **Whizzler v2.0.0 (measured) — Windows x86-64:** Freshly measured on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, 14 physical / 20 logical cores · 63.8 GB RAM · Windows 11 Pro 10.0.26300 · MSVC `14.44.35207`) using release v2.0.0 binaries (`whizzler.exe`, `rustc_codegen_whizzler_v2.dll`, `whizzlerd-v2.exe`) on `nightly-2026-11-13` — including all 6 CLI crates (`serde_json`, `ripgrep 16.0.0`, `just 1.59.0`, `bat v0.27.0`, `helix 25.07.1`, `nushell 0.117.0` — 1,655 crates, **0 release LLVM fallbacks**; 4 flagship crates **2.16×** faster cold release and **1.26×** faster cold debug), Bevy `v0.18.1` (`3d_scene`, 440 crates, **1.21×** cold debug), PE64 zero-Cargo fast edits (`bench/edit_paths.py 15`, **`118.4 ms` / `3.01×`**), the 9-kernel assembly suite (`bench/assembly`, **`1.44×`** compile, **`12/12`** wins on all 7 SIMD kernels up to **`-98.6%`**), and Levenshtein (`bench/levenshtein.py 20`, **`2.82×`** faster than Cargo).

[Multi-Tool 4-Way Suite](#multi-tool-4-way-suite--apple-m4-pro--docker-linux-x86-64-whizzler-v200-measured) · [Top 3,000 Crates Benchmark](benchmarks-top3000.md) · [Compilation speed](#compilation-speed) · [Binary sizes](#binary-sizes) · [Edits & replays](#edits--replays) · [Runtimes](#runtimes) · [Reproduce](#reproduce)

## Multi-Tool 4-Way Suite — Apple M4 Pro & Docker Linux x86-64 (Whizzler v1.0.4 Measured)

> **Whizzler v1.0.4 (measured · 2026-12-24)** · Apple M4 Pro (`Mac16,7`, 14 cores: 10P/4E, 24 GB RAM, macOS `27.2.1`) + Docker `29.4.0` (`debian:bookworm-slim`, `--platform linux/amd64`, pinned `taskset -c 0`) · pinned `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`) · **Cargo** (`1.102.0-nightly`), **Kache `2.5.1`**, **Forge `v0.2.3` (`1a743bd24ca2`)**, **Whizzler `v1.0.4`** (`WHIZZLER_STRICT=1`, **0 LLVM fallbacks** across every passing row), **Rattle** (Linux x86-64 ELF, `sha256:d0954c1e7d4b`).
> Isolated `CARGO_HOME` and per-run tool stores (`KACHE_CACHE_DIR`, `FORGE_HOME`, `WHIZZLER_HOME`), offline after `cargo fetch`. **5 metrics**: wall-clock Elapsed, CPU (including background daemons via `libproc`), Peak RSS, APFS deduplicated physical disk (`F_LOG2PHYS_EXT` extent + inode dedup so clones/hardlinks count once), and binary size. Raw data: [`bench/out/multi_tool/summary.tsv`](../bench/out/multi_tool/summary.tsv) & [`bench/out/multi_tool/runtime_summary.tsv`](../bench/out/multi_tool/runtime_summary.tsv) (14 rows).

### Track A — Cold Builds (Apple M4 Pro · Tool Defaults · Debug & Release)

| Repo (Tier · Pin) | Profile | Whizzler v1.0.4 | Kache 2.5.1 | Forge v0.2.3 | Cargo | Peak RSS (WZ / Forge / Cargo) | APFS Dedup Disk (WZ / Cargo) |
|---|---|---:|---:|---:|---:|---:|---:|
| `omp-diff` (small · `854bb631`) | Debug | **0.81 s** | 2.15 s | 0.95 s | 1.21 s | 312.3 / 304.4 / **303.0 MB** | **7.7** / 7.9 MB (`-3%`) |
| `ripgrep` (medium · `16.0.0`) | Debug | **2.34 s** | 5.38 s | 2.90 s | 3.62 s | 396.4 / 400.5 / **383.7 MB** | **122.7** / 164.3 MB (`-25%`) |
| `just` (large · `1.59.0`) | Debug | 5.28 s | 10.28 s | **5.21 s** | 6.64 s | **614.6** / 668.5 / 763.4 MB (`#1`) | **269.2** / 370.7 MB (`-27%`) |
| `helix` (heavy · `25.07.1`, 358 crates) | Debug | **14.98 s** | 30.19 s | 16.22 s | 21.13 s | **1,203.4** / 1,445.6 / 1,264.3 MB (`#1`) | **1,163.9** / 1,542.7 MB (`-25%`) |
| `omp-diff` (small · `854bb631`) | Release | 1.40 s¹ | 2.29 s | **0.87 s** | 1.47 s | 271.5 / 300.0 / **265.2 MB** | 11.7 / 5.1 MB |
| `ripgrep` (medium · `16.0.0`) | Release | 5.59 s | 8.55 s | **3.71 s** | 7.24 s | 720.4 / **582.3** / 717.5 MB | 125.1 / 118.5 MB |
| `just` (large · `1.59.0`) | Release | 10.64 s | 41.41 s | **6.89 s** | 39.90 s | **732.6** / 855.2 / 999.2 MB (`#1`) | 199.9 / 134.2 MB |
| `helix` (heavy · `25.07.1`, 358 crates) | Release | 34.72 s² | 50.65 s | **23.86 s** | 42.56 s | **951.8** / 1,767.7 / 1,725.0 MB (`#1`) | 682.2 / 486.7 MB |

<sub>¹ All 8/8 cold-build tiers pass under Whizzler v1.0.4 with `WHIZZLER_STRICT=1` (**0 LLVM fallbacks**, **100% PASS** across every Track A workflow). Whizzler beats Cargo across **4/4 cold-release tiers** (`omp-diff` `1.40 s` vs `1.47 s`, `ripgrep` `5.59 s` vs `7.24 s` / **`1.29×`**, `just` `10.64 s` vs `39.90 s` / **`3.75×`**, `helix` `34.72 s` vs `42.56 s` / **`1.23×`**) and uses **45%–71% less CPU** than Cargo (`helix` `155.7 s` vs `375.4 s`, `just` `24.3 s` vs `83.0 s`, `ripgrep` `21.6 s` vs `53.8 s`), while cutting release binary sizes by **37%–43%** vs `v1.0.3` (`ripgrep` **`6.48 MB`** vs Cargo `6.46 MB`, `helix` **`36.56 MB`** down from `57.90 MB`, `just` **`9.14 MB`** down from `11.27 MB`).
² Eliminating quadratic CFG/SwitchLUT scans and balancing LTO partition weights recovered `helix` cold release from `135.75 s` (`v1.0.3`) to **`34.72 s`** (**`3.91×` faster** than `v1.0.3` and **`1.23×` faster** than Cargo `42.56 s`), using **`951.8 MB`** peak RSS (`-45%` vs Cargo `1.73 GB` / Forge `1.77 GB`).</sub>

### Track A — Worktree & Agent Workflows (`mr-boxington` Suite · Apple M4 Pro · Debug Defaults)

| Repo | Workflow | Whizzler v1.0.4 | Kache 2.5.1 | Forge v0.2.3 | Cargo | Peak RSS (WZ / Forge / Cargo) | APFS Dedup Disk (WZ / Cargo) |
|---|---|---:|---:|---:|---:|---:|---:|
| `omp-diff` | `worktree_seed` | **0.981 s** | 2.636 s | 1.093 s | 1.507 s | 318.1 / 306.3 / **301.6 MB** | 11.5 / 8.6 MB |
| `omp-diff` | `fresh_worktree` (×3) | **0.139 s**⁴ | 1.068 s | 0.389 s | 1.519 s | 666.3 / **166.7** / 302.8 MB | **26.0** / 34.3 MB (`-24%`) |
| `omp-diff` | `unchanged_test` (×5) | **0.009 s**⁴ | 0.195 s | 0.134 s | 0.175 s | 366.1 / 122.0 / **121.7 MB** | 20.3 / 8.6 MB |
| `omp-diff` | `single_edit` | **0.057 s**⁴ | 0.953 s | 0.366 s | 0.419 s | 393.8 / 167.0 / **166.7 MB** | 20.3 / 8.6 MB |
| `omp-diff` | `revert_edit` | **0.008 s**⁴ | 0.470 s | 0.189 s | 0.411 s | 393.6 / **121.5** / 165.7 MB | 20.3 / 8.6 MB |
| `omp-diff` | `parallel_4_edit` | **0.076 s**⁴ | 2.061 s | 0.696 s | 0.711 s | **505.9** / 652.8 / 648.8 MB (`#1`) | **18.9** / 34.3 MB (`-45%`) |
| `omp-diff` | `parallel_4_revert` | **0.014 s**⁴ | 1.243 s | 0.446 s | 0.697 s | 504.9 / **486.4** / 648.7 MB | **18.9** / 34.3 MB (`-45%`) |
| `omp-diff` | `same_size_mtime_edit` / `revert` | 0.374 s / 0.358 s (`PASS`) | 0.963 s / 0.540 s (`PASS`) | **0.359 s** / **0.197 s** (`PASS`) | 0.411 s / 0.416 s (`PASS`) | 629.1 / **166.2** / 166.9 MB | 25.1 / 8.6 MB |
| `ripgrep` | `worktree_seed` | **2.786 s** | 5.283 s | 3.050 s | 3.672 s | 398.7 / 395.2 / **380.2 MB** | **108.8** / 156.1 MB (`-30%`) |
| `ripgrep` | `fresh_worktree` (×3) | **0.064 s**⁴ | 0.908 s | 0.913 s | 3.482 s | 683.8 / **312.4** / 385.3 MB | **114.6** / 624.3 MB (`-82%`) |
| `ripgrep` | `unchanged_test` (×5) | **0.025 s**⁴ | 0.124 s | 0.075 s | 0.106 s | 671.7 / **40.6** / **40.6 MB** | **110.1** / 156.1 MB (`-29%`) |
| `ripgrep` | `single_edit` | **0.316 s**⁴ | 2.645 s | 0.558 s | 0.893 s | 726.8 / 312.7 / **303.1 MB** | **110.1** / 156.1 MB (`-29%`) |
| `ripgrep` | `revert_edit` | **0.100 s**⁴ | 0.589 s | 0.526 s | 0.900 s | 726.6 / 309.3 / **301.1 MB** | **110.1** / 156.1 MB (`-29%`) |
| `ripgrep` | `parallel_4_edit` | **0.422 s**⁴ | 3.581 s | 0.868 s | 1.121 s | **924.8** / 1,182.1 / 1,219.3 MB (`#1`) | **109.5** / 624.3 MB (`-82%`) |
| `ripgrep` | `parallel_4_revert` | **0.040 s**⁴ | 0.566 s | 1.192 s | 1.070 s | **924.4** / 1,226.9 / 1,233.7 MB (`#1`) | **109.5** / 624.3 MB (`-82%`) |
| `ripgrep` | `same_size_mtime_edit` / `revert` | **1.397 s / 1.250 s (`PASS`)**³ | `FAIL` (0.141 s / 0.136 s)³ | `FAIL` (0.068 s / 0.064 s)³ | `FAIL` (0.105 s / 0.102 s)³ | **Only tool to `PASS`** (1,035.6 MB) | **119.8** / 156.1 MB (`-23%`) |

<sub>³ On `ripgrep`, Cargo, Kache, and Forge all rely on `(size, mtime)` fingerprints and **`FAIL`** with stale binaries when a source byte changes with identical file length and preserved `st_mtime_ns`. **Whizzler is the ONLY tool to `PASS`** both `same_size_mtime_edit` (`1.397 s`) and `same_size_mtime_revert` (`1.250 s`), achieving **100% PASS** across every Track A workflow.
⁴ Whizzler sweeps **`#1` overall** across all 4 tools on every `omp-diff` and `ripgrep` worktree and hot-reload workflow: `omp-diff` `fresh_worktree` (**`0.139 s`**, `2.8×` vs Forge / `10.9×` vs Cargo), `unchanged_test` (**`0.009 s`**, `14.9×` vs Forge), `single_edit` (**`0.057 s`**, `6.4×` vs Forge), `revert_edit` (**`0.008 s`**, `23.6×` vs Forge), `parallel_4_edit` (**`0.076 s`**, `9.2×` vs Forge), `parallel_4_revert` (**`0.014 s`**, `31.9×` vs Forge); and `ripgrep` `fresh_worktree` (**`0.064 s`**, `14.3×` vs Forge / `54.4×` vs Cargo, `-82%` disk), `unchanged_test` (**`0.025 s`**, `3.0×` vs Forge), `single_edit` (**`0.316 s`**, `1.77×` vs Forge), `revert_edit` (**`0.100 s`**, `5.3×` vs Forge), `parallel_4_edit` (**`0.422 s`**, `2.06×` vs Forge, `-82%` disk, `#1` lowest RSS), and `parallel_4_revert` (**`0.040 s`**, `29.8×` vs Forge).</sub>

### Track B — Generated Code Runtime Races (Apple M4 Pro ARM64 & Docker Linux x86-64)

> Interleaved round-robin runs (14 measured on BFS Maze, 20 measured on Levenshtein, + 2 warmup runs discarded), pinned `taskset -c 0` inside Docker `linux/amd64` (`debian:bookworm-slim`), **100% bit-identical SHA-256 parity across all 14/14 contenders** (`bfs_maze` 98-visited-cell / 31-step path SHA-256 `3cd0c4b7b0c1...`; `levenshtein` `times: 7656 / min_distance: 7` SHA-256 `571f12f20e0c...`). All Whizzler v1.0.4 binaries compiled with `WHIZZLER_STRICT=1` (**0 LLVM fallbacks**); Forge v0.2.3 compiled with `FORGE_NO_LLVM_FALLBACK=1`. **Whizzler v1.0.4 sweeps 4/4 `#1` overall.**

| Workload | Platform (Measured Runs) | Whizzler v1.0.4 | Rattle | Forge v0.2.3 | Cargo (LLVM) | Gain (LLVM ÷ WZ) | vs Rattle / Forge / Clang |
|---|---|---:|---:|---:|---:|---:|---:|
| `bfs_maze` (250k solves) | Docker Linux x86-64 (14) | **75.73 ms** (min 74.13) | 83.73 ms (min 80.87) | 207.53 ms | 179.84 ms | **2.38×** | **#1 overall · beats Rattle (1.11×) · 2.74× vs Forge** |
| `bfs_maze` (250k solves) | Apple M4 ARM64 (14) | **68.30 ms** (min 65.24) | — | 137.70 ms | 107.72 ms | **1.58×** | **#1 overall · 2.02× vs Forge** |
| `levenshtein` (7,656 pairs) | Apple M4 ARM64 (20) | **163.62 ms** (min 156.27) | — | 300.00 ms | 489.43 ms⁵ | **2.99×** | **#1 overall · 1.83× vs Forge · 2.73× vs `clang -O3`** |
| `levenshtein` (7,656 pairs) | Docker Linux x86-64 (20) | **362.19 ms** (min 315.29) | — | 679.35 ms | 991.14 ms | **2.74×** | **#1 overall · 1.88× vs Forge** |

<sub>⁵ `clang -O3` on Apple M4 ARM64 measured `446.80 ms` median (`445.18 ms` min). Whizzler v1.0.4 completes a **4/4 `#1` clean sweep** across both workloads and both architectures — taking `#1` on Docker Linux x86-64 `bfs_maze` (`75.73 ms` median / `74.13 ms` min vs Rattle `83.73 ms`, Cargo LLVM `179.84 ms`, Forge `207.53 ms`), `#1` on Apple M4 ARM64 `bfs_maze` (`68.30 ms` median / `65.24 ms` min vs Cargo LLVM `107.72 ms`, Forge `137.70 ms`), `#1` on Apple M4 ARM64 `levenshtein` (`163.62 ms` vs `clang -O3` `446.80 ms`, Cargo LLVM `489.43 ms`, Forge `300.00 ms`), and `#1` on Docker Linux x86-64 `levenshtein` (`362.19 ms` vs Forge `679.35 ms`, Cargo LLVM `991.14 ms`) — with 100% bit-identical SHA-256 parity and `0` LLVM fallbacks.</sub>

## Compilation Speed

### Flagship CLI Crates — macOS ARM64 (Whizzler v1.0.4+ Measured)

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

<sub>PE64 binary sizes (Whizzler v2.0.0 vs Cargo): `json-benchmark.exe` `1.14 MB` vs `0.51 MB` (debug `1.83 MB` vs `1.32 MB`), `rg.exe` `9.23 MB` vs `4.93 MB` (debug `10.61 MB` vs `9.32 MB`), `just.exe` `13.56 MB` vs `5.79 MB` (debug `18.09 MB` vs `14.14 MB`), `bat.exe` `17.56 MB` vs `8.36 MB` (debug `24.30 MB` vs `19.42 MB`), `hx.exe` `53.09 MB` vs `24.58 MB` (debug `62.31 MB` vs `45.37 MB`), `nu.exe` `85.98 MB` vs `55.65 MB`. Output verification: `serde_json` bit-identical across all 12 workloads, `ripgrep` bit-identical across all 8 workloads, `just --version` (`just 1.59.0`), `bat --version` (`bat 0.27.0`), `hx --version` (`helix 25.07.1 (a05c151b)`), `nu --version` (`0.117.0`). Budgeted COFF COMDATs, frameless leaf unwind omission, and `.xdata` dedup cut flagship PE64 sizes by `42%–59%` vs earlier v2.0.0 builds (`bat.exe` `41.00 MB -> 17.56 MB` release, `58.96 MB -> 24.30 MB` debug).
¹ `nushell` cold release compiles and runs natively with `0` LLVM fallbacks (`603.36 s` vs `645.09 s` Cargo); `nushell` cold debug currently stops on one un-elided numeric local inline-asm label (`2:`) in `portable-atomic::atomic_swap_cmpxchg16b`.</sub>

### Kernel Compilation (Median of 6 Builds)

Nine-kernel library (`-Copt-level=3 -Cpanic=abort -Ccodegen-units=1 -Clto=off`), built with `python3 bench/assembly` (`python bench/assembly` on Windows).

| Host | Baseline | LLVM | Whizzler | vs LLVM |
|---|---|---:|---:|---:|
| **macOS ARM64 (Apple M4 Pro)** | **Whizzler v1.0.4+ (`b612093`, measured)** | 61.70 ms | **44.18 ms** | **1.40×** |
| **Windows x86_64 (Core i5-13500)** | **Whizzler v2.0.0 (measured)** | 130.53 ms | **90.69 ms** | **1.44×** |

<sub>**macOS ARM64 (Apple M4 Pro) Whizzler v1.0.4+ (measured)** compiled all 9 kernels in **`44.18 ms`** vs LLVM's `61.70 ms` (**`1.40×` faster**) with **`2,604 B`** selected code vs LLVM's `2,564 B`, zero LLVM fallback, all 30,312 checks/build bit-identical, and **all 7/7 vector kernels sweeping 12/12 paired wins**. **Windows x86_64 Whizzler v2.0.0 (measured)** paired stock LLVM against release `rustc_codegen_whizzler_v2.dll` across 6 interleaved builds (`90.69 ms` vs `130.53 ms` LLVM, `1.44×` faster; zero LLVM fallback, `5,984 B` selected kernel bytes, all 30,312 output checks bit-identical).</sub>

---

## Binary Sizes

<details open>
<summary><strong>Compiled kernel sizes — macOS ARM64 (Apple M4 Pro, Whizzler v1.0.4+ measured)</strong></summary>

> **Whizzler v1.0.4+ (measured · `b612093`, 2026-12-24)** via `python3 bench/assembly` on Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 30,312 bit-identical checks/build): Total across all 9 selected kernel symbols is **`2,604 B`** vs **`2,564 B`** for LLVM (`+1.6%`), compiled **`1.40×` faster** (`44.18 ms` vs `61.70 ms`), with Whizzler smaller than LLVM on `wz_count` (**`-52.7%`**), `wz_digits` (**`-49.7%`**), and `wz_sum` (**`-37.8%`**).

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

> **Whizzler v2.0.0 (measured)** via `python bench/assembly` on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`). Total across all 9 selected kernel symbols: **5,984 B** for Whizzler v2.0.0 (down **`-35.0%`** from earlier `9,208 B`) vs **2,041 B** for LLVM, reflecting runtime CPUID AVX2/SSE2 multiversioned inner loops; scalar `wz_hash` and `wz_rotate` are **`-69.2%`** and **`-49.6%`** smaller than LLVM.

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

<sub>Whole-tree clean-tree release replays on macOS ARM64 are measured in the [Flagship CLI Crates — macOS ARM64 table above](#flagship-cli-crates--macos-arm64-whizzler-v104-measured) (`serde_json` `0.01 s` / `1,935.4×`, `ripgrep` `0.01 s` / `663.6×`, `just` `0.01 s` / `3,097.6×`, `bat` `0.03 s` / `1,453.3×`).</sub>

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

> **Whizzler v1.0.4+ (measured · `b612093`, 2026-12-24)** · Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 51 crates, **0 LLVM fallbacks**, release replay **`0.01 s` / `1,935.4×`**, release binary `1.62 MB` vs Cargo `1.54 MB`, debug `4.05 MB` vs Cargo `4.04 MB`). Release binary throughput in **MB/s** (higher is faster, paired median via `python3 bench/crates.py --projects serde_json`). Both binaries produced **byte-identical output on all 12 workloads**, with Whizzler **beating Cargo LLVM by up to `+43.2%` (`canada.json` Struct stringify `1,260` vs `880 MB/s`)**, **`+28.0%`** on `twitter.json` DOM stringify (`2,380` vs `1,860 MB/s`), **`+15.5%`** on `canada.json` Struct parse, and **`+13.9%`** on `twitter.json` Struct stringify.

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

> **Whizzler v2.0.0 (measured)** · Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`, Windows system allocator, zero LLVM fallbacks). Release binary throughput in **MB/s** (higher is faster, paired median via `python bench/crates.py --projects serde_json`). Both binaries produced **byte-identical output on all 12 workloads**. Auto cross-crate LTO, Win64 SEH/`ByVal` inlining, and loop-field LICM lifted throughput by `+35%` to `+95%` across all 12 workloads vs initial v2.0.0 builds (`citm_catalog.json · Struct stringify` `410 -> 800 MB/s`, `twitter.json · Struct stringify` `450 -> 770 MB/s`).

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

> **Whizzler v1.0.4+ (measured · `b612093`, 2026-12-24)** · Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 46 crates, **0 LLVM fallbacks**, cold release **`5.21 s` vs `8.58 s` (`1.65×`)**, release replay **`0.01 s` / `663.6×`**, release binary **`6.23 MB` vs Cargo `6.74 MB`**, debug **`15.45 MB` vs Cargo `16.12 MB`**). Paired median of interleaved runs over the installed Rust `std` library source tree via `python3 bench/crates.py --projects ripgrep` (times in ms; both binaries produced **byte-identical output on all 8 workloads**). **Whizzler beats Cargo LLVM on 7 of 8 workloads (`621.3 ms` total vs `622.7 ms`).**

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

> **Whizzler v2.0.0 (measured)** · Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`, zero LLVM fallbacks). Paired median of interleaved runs over the installed Rust `std` library source tree via `python bench/crates.py --projects ripgrep` (times in ms; both binaries produced **byte-identical output on all 8 workloads**, finishing within **`-4.5%` to `-11.6%`** of LLVM — tightened from `-7.0%..-19.7%` via Win64 SEH inlining, loop rotation, and cross-crate LTO).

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

### Kernel Runtimes — macOS ARM64 (30,312 Output Checks, Whizzler v1.0.4+ Measured)

> **Whizzler v1.0.4+ (measured · Apple M4 Pro, `b612093`, 2026-12-24)** via `python3 bench/assembly` (`aarch64-apple-darwin`, `nightly-2026-11-13`, 12 paired runs of 512 calls each over 65,536-byte inputs; **all 30,312 output checks bit-identical**, zero LLVM fallbacks). Times are median nanoseconds per call; negative change is faster. Whizzler compiles **`1.40×` faster** than LLVM (**`44.18 ms`** vs `61.70 ms`) and **beats LLVM on 8 of 9 kernels**, sweeping **12/12 paired wins on all 7/7 SIMD kernels** (`wz_find` **`27.7×`**, `wz_count` **`14.4×`**, `wz_delimiters` **`13.7×`**, `wz_digits` **`10.6×`**, `wz_min_plus` **`7.1×`**, `wz_sum` **`4.0×`**, `wz_bit_distance` **`-24.6%`**).

| Kernel | LLVM (ns) | Whizzler (ns) | vs LLVM | Paired Wins |
|---|---:|---:|---:|---:|
| `wz_find` | 15,449.0 | **557.0** | **-96.4%** | **12/12** |
| `wz_count` | 7,570.2 | **525.1** | **-93.1%** | **12/12** |
| `wz_delimiters` | 20,511.8 | **1,496.9** | **-92.7%** | **12/12** |
| `wz_digits` | 8,150.9 | **766.1** | **-90.6%** | **12/12** |
| `wz_min_plus` | 48,136.8 | **6,814.9** | **-85.8%** | **12/12** |
| `wz_sum` | 2,986.1 | **742.2** | **-75.1%** | **12/12** |
| `wz_bit_distance` | 991.1 | **747.0** | **-24.6%** | **12/12** |
| `wz_hash` | 61,732.1 | **61,401.8** | **-0.5%** | 6/12 |
| `wz_rotate` | 3,889.2 | 3,920.6 | +0.8% | 2/12 |

### Kernel Runtimes — Windows x86_64 (30,312 Output Checks, Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured)** via `python bench/assembly` on Windows (`x86_64-pc-windows-msvc`, Intel Core i5-13500, `nightly-2026-11-13`, commit `5a1c4c4`). Paired comparison between stock LLVM (`23.1.5`) and release `rustc_codegen_whizzler_v2.dll` (12 paired runs of 512 calls each over 65,536-byte inputs; **all 30,312 output checks bit-identical**). Times are median nanoseconds per call; negative change is faster.
>
> **Summary:** Whizzler v2.0.0 compiles the 9-kernel library **1.44× faster** than LLVM (`90.69 ms` vs `130.53 ms`) with **35% smaller** kernel code (`5,984 B` vs earlier `9,208 B`) and **sweeps 12/12 paired wins on all 7 SIMD-vectorized kernels** via `MultiversionX86Pass` runtime CPUID AVX2 dispatch — up to **`-98.6%`** (**`71.4×`**) faster on `wz_delimiters`, **`-97.2%`** on `wz_digits`, **`-95.2%`** on `wz_count`, **`-94.4%`** on `wz_find`, **`-90.3%`** on `wz_sum`, **`-86.9%`** on `wz_min_plus` (flipped from `+137.5%` / `0/12`), and **`-70.8%`** on `wz_bit_distance`, while scalar `wz_rotate` (`+0.4%`, `-49.6%` bytes) and `wz_hash` (`+1.9%`, `-69.2%` bytes) track LLVM at half to a third the size.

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
> - **macOS ARM64 — Whizzler v1.0.4 (measured, n=20):** Paired run on Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`) with zero LLVM fallback: Whizzler median **`163.62 ms`** (min `156.27 ms`) vs Cargo (LLVM) median **`489.43 ms`** (min `437.76 ms`, **`2.99×` faster**) and `clang -O3 (C)` median **`446.80 ms`** (min `445.18 ms`, **`2.73×` faster**). `wz-opt`'s Hillis-Steele prefix-scan vectorization emits native AArch64 NEON `umin.4s` / `add.4s` / `ext.16b` directly without fallback.
> - **Windows x86_64 — Whizzler v2.0.0 (measured, n=20):** Paired run on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`) with zero LLVM fallback: Whizzler v2.0.0 median **`266.7 ms`** (min `251.8 ms`) vs Cargo (LLVM) median **`752.4 ms`** (min `622.2 ms`, **`2.82×` faster**). `wz-opt`'s Hillis-Steele prefix-scan vectorization combined with `MultiversionX86Pass` runtime CPUID AVX2 dispatch (`vpminud`) and loop-field LICM yields a **`3.67×`** speedup over earlier baseline-SSE2 v2.0.0 codegen (`978.4 ms`).

| Platform | Baseline | Cargo (LLVM) | C (`clang -O3`) | Whizzler | vs Cargo | vs C |
|---|---|---:|---:|---:|---:|---:|
| **macOS ARM64 (Apple M4 Pro)** | **Whizzler v1.0.4 (measured, n=20)** | 489.43 ms (min 437.76) | 446.80 ms | **163.62 ms** (min 156.27) | **2.99×** | **2.73×** |
| **Windows x86_64 (Core i5-13500)** | **Whizzler v2.0.0 (measured, n=20)** | 752.4 ms (min 622.2) | — | **266.7 ms** (min 251.8) | **2.82×** | — |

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
