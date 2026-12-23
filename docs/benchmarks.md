# Benchmarks

Every number behind the [README](../README.md). Each section states its hardware, toolchain, baseline status, and method.

> **Measurement Baseline Status (Whizzler v2.0.0)**
>
> - **Whizzler v2.0.0 (measured) — Multi-Tool 4-Way Suite & Wave 2B (Apple M4 Pro & Docker Linux x86-64, Dec 2026):** Freshly measured 4-way comparison pitting **Whizzler v2.0.0** against **Cargo (`1.102.0-nightly`)**, **Kache `2.5.1`**, **Forge `v0.2.3` (`1a743bd24ca2`)**, and **Rattle** on Apple M4 Pro (14 cores · 24 GB RAM · macOS `27.2.1`) and pinned-core Docker `linux/amd64` (`taskset -c 0`) via `bench/multi_tool.py` and `bench/runtime_arena.py`. Covers 4 public repo tiers (`omp-diff`, `ripgrep`, `just`, `helix`), Debug + Release cold builds, `mr-boxington`-style worktree/agent workflows (**52/52 Whizzler PASS**, **0 LLVM fallbacks**, **only tool to PASS `same_size_mtime`** on `ripgrep`) with 5-metric telemetry, **4/4 `#1` clean sweep** on Track B runtime races (14 measured + 2 warmup, 100% SHA-256 bit-identical parity), Wave 2B real-world release runtimes (`ripgrep 16.0.0` beating Cargo LLVM overall across all 8 workloads `580.1` vs `585.7 ms`; `serde_json` `canada.json` Struct stringify `+6.8%`), and the 9-kernel assembly suite (`53.69 ms` vs `66.04 ms` / `1.23×`, `1,856 B` vs `2,564 B` / `-28%`). Raw datasets: [`bench/out/multi_tool/summary.tsv`](../bench/out/multi_tool/summary.tsv) and [`bench/out/multi_tool/runtime_summary.tsv`](../bench/out/multi_tool/runtime_summary.tsv); interactive Swiss-monochrome report: [`bench/report/index.html`](../bench/report/index.html).
> - **Whizzler v2.0.0 (measured) — macOS ARM64:** Freshly measured on Apple M1 Max (`aarch64-apple-darwin`, 10 cores · 64 GB RAM · macOS 26.6.2 `25G83`) using release v2.0.0 binaries (`whizzler`, `librustc_codegen_whizzler_v2.dylib`, `whizzlerd-v2`) on `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) — including all 4 flagship CLI crates (`serde_json`, `ripgrep 16.0.0`, `just 1.59.0`, `bat v0.27.0` — 501 crates, **0 LLVM fallbacks**), Mach-O ARM64 zero-Cargo fast edits (`bench/edit_paths.py 15 --control`), the 9-kernel assembly suite (`bench/assembly`, beating LLVM on **8/9** kernels up to `-96.3%`), and Levenshtein (`bench/levenshtein.py 20`, **`3.57×` faster than Cargo** / **`3.50×` faster than `clang -O3`**).
> - **Whizzler v2.0.0 (measured) — Windows x86-64:** Freshly measured on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, 14 physical / 20 logical cores · 63.8 GB RAM · Windows 11 Pro 10.0.26300 · MSVC `14.44.35207`) using release v2.0.0 binaries (`whizzler.exe`, `rustc_codegen_whizzler_v2.dll`, `whizzlerd-v2.exe`) on `nightly-2026-11-13` — including all 6 CLI crates (`serde_json`, `ripgrep 16.0.0`, `just 1.59.0`, `bat v0.27.0`, `helix 25.07.1`, `nushell 0.117.0` — 1,655 crates, **0 release LLVM fallbacks**; 4 flagship crates **2.16×** faster cold release and **1.26×** faster cold debug), Bevy `v0.18.1` (`3d_scene`, 440 crates, **1.21×** cold debug), PE64 zero-Cargo fast edits (`bench/edit_paths.py 15`, **`118.4 ms` / `3.01×`**), the 9-kernel assembly suite (`bench/assembly`, **`1.44×`** compile, **`12/12`** wins on all 7 SIMD kernels up to **`-98.6%`**), and Levenshtein (`bench/levenshtein.py 20`, **`2.82×`** faster than Cargo).

[Multi-Tool 4-Way Suite](#multi-tool-4-way-suite--apple-m4-pro--docker-linux-x86-64-whizzler-v200-measured) · [Compilation speed](#compilation-speed) · [Binary sizes](#binary-sizes) · [Edits & replays](#edits--replays) · [Runtimes](#runtimes) · [Reproduce](#reproduce)

## Multi-Tool 4-Way Suite — Apple M4 Pro & Docker Linux x86-64 (Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured · 2026-12-23)** · Apple M4 Pro (`Mac16,7`, 14 cores: 10P/4E, 24 GB RAM, macOS `27.2.1`) + Docker `29.4.0` (`debian:bookworm-slim`, `--platform linux/amd64`, pinned `taskset -c 0`) · pinned `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`) · **Cargo** (`1.102.0-nightly`), **Kache `2.5.1`**, **Forge `v0.2.3` (`1a743bd24ca2`)**, **Whizzler `v2.0.0`** (`WHIZZLER_STRICT=1`, **0 LLVM fallbacks** across every passing row), **Rattle** (Linux x86-64 ELF, `sha256:d0954c1e7d4b`).
> Isolated `CARGO_HOME` and per-run tool stores (`KACHE_CACHE_DIR`, `FORGE_HOME`, `WHIZZLER_HOME`), offline after `cargo fetch`. **5 metrics**: wall-clock Elapsed, CPU (including background daemons via `libproc`), Peak RSS, APFS deduplicated physical disk (`F_LOG2PHYS_EXT` extent + inode dedup so clones/hardlinks count once), and binary size. Raw data: [`bench/out/multi_tool/summary.tsv`](../bench/out/multi_tool/summary.tsv) (208 rows) & [`bench/out/multi_tool/runtime_summary.tsv`](../bench/out/multi_tool/runtime_summary.tsv) (14 rows).

### Track A — Cold Builds (Apple M4 Pro · Tool Defaults · Debug & Release)

| Repo (Tier · Pin) | Profile | Whizzler v2.0.0 | Kache 2.5.1 | Forge v0.2.3 | Cargo | Gain (Cargo ÷ WZ) | APFS Dedup Disk (WZ / Cargo) |
|---|---|---:|---:|---:|---:|---:|---:|
| `omp-diff` (small · `854bb631`) | Debug | 1.30 s | 2.23 s | **1.18 s** | 1.36 s | **1.04×** (`1.71×` vs Kache) | **11.3** / 11.5 MB |
| `ripgrep` (medium · `16.0.0`) | Debug | 4.34 s | 6.40 s | **3.96 s** | 4.47 s | **1.03×** (`1.48×` vs Kache) | **147.6** / 247.5 MB (`-40%`) |
| `just` (large · `1.59.0`) | Debug | 7.19 s | 11.48 s | **6.95 s** | 8.88 s | **1.24×** (`1.60×` vs Kache) | **271.0** / 465.7 MB (`-42%`) |
| `helix` (heavy · `25.07.1`, 358 crates) | Debug | **20.05 s** | 32.92 s | 20.85 s | 28.62 s | **1.43×** (`#1`, `1.04×` vs Forge) | **1,072.7** / 2,292.6 MB (`-53%`) |
| `omp-diff` (small · `854bb631`) | Release | 1.47 s¹ | 2.48 s | **1.09 s** | 1.57 s | **1.07×** (`1.20×` matched) | 18.6 / 5.1 MB |
| `ripgrep` (medium · `16.0.0`) | Release | 8.85 s | 9.96 s | **4.37 s** | 8.40 s | 0.95× (`1.09×` matched) | 327.8 / 118.5 MB |
| `just` (large · `1.59.0`) | Release | 16.25 s | 45.68 s | **8.52 s** | 43.56 s | **2.68×** | 474.1 / 134.2 MB |
| `helix` (heavy · `25.07.1`, 358 crates) | Release | 55.31 s | 52.57 s | **26.58 s** | 49.06 s | 0.89× (`278 MB` RSS²) | 1,757.3 / 486.7 MB |

<sub>¹ All 8/8 cold-build tiers pass under Whizzler v2.0.0 with `WHIZZLER_STRICT=1` (**0 LLVM fallbacks**, **52/52** Track A Whizzler PASS), beating Cargo and Kache across all 4 cold-debug tiers (`omp-diff` `1.04×`, `ripgrep` `1.03×`, `just` `1.24×`, `helix` `1.43×`). On `helix` (358 crates) cold debug, Whizzler takes **`#1` overall** in both defaults (`20.05 s` vs Forge `20.85 s`, Cargo `28.62 s`, Kache `32.92 s`) and matched (`20.32 s` vs Forge `21.04 s`) while using **`45%` less CPU** than Forge (`62.1 s` vs `113.6 s`), **`-53%` APFS disk** vs Cargo (`1,073` vs `2,293 MB`), and **`-23%` APFS disk** vs Forge (`1,390 MB`). On `ripgrep` cold debug, Whizzler uses `148 MB` APFS disk vs Forge `176 MB` and Cargo `248 MB` (`13.7 s` total CPU vs Forge `15.4 s`). Debug binary sizes also match or beat Cargo: `ripgrep` `14.78 MB` (smaller than Cargo's `15.43 MB`) and `just` `25.84 MB` (matching Cargo's `25.82 MB`). In matched `-j 14` release mode, `omp-diff` runs in `1.32 s` (`1.20×` vs Cargo) and `ripgrep` runs in `7.82 s` (`1.09×` vs Cargo's `8.54 s`). Full matched `-j 14` appendix rows are included in `summary.tsv` and `bench/report/index.html`.
² On `helix` cold release, Whizzler v2.0.0 recorded `278 MB` sampled peak RSS (`148 MB` matched) vs `1.71–1.84 GB` for Cargo, Kache, and Forge.</sub>

### Track A — Worktree & Agent Workflows (`mr-boxington` Suite · Apple M4 Pro · Debug Defaults)

| Repo | Workflow | Whizzler v2.0.0 | Kache 2.5.1 | Forge v0.2.3 | Cargo | Gain (Cargo ÷ WZ) | APFS Dedup Disk (WZ / Cargo) |
|---|---|---:|---:|---:|---:|---:|---:|
| `omp-diff` | `worktree_seed` | 1.613 s | 2.766 s | **1.316 s** | 1.988 s | **1.23×** (`1.72×` vs Kache) | 16.7 / 13.6 MB |
| `omp-diff` | `fresh_worktree` (×3) | **0.199 s**⁴ | 1.162 s | 0.455 s | 1.619 s | **8.13×** (`#1`, `2.28×` vs Forge) | **17.1** / 54.4 MB (`-69%`) |
| `omp-diff` | `unchanged_test` (×5) | 0.137 s | 0.200 s | **0.136 s** | 0.177 s | **1.29×** (`1.46×` vs Kache) | 16.7 / 13.6 MB |
| `omp-diff` | `single_edit` | 0.354 s | 0.762 s | **0.309 s** | 0.355 s | **1.00×** (`2.15×` vs Kache) | 21.2 / 13.3 MB |
| `omp-diff` | `revert_edit` | **0.264 s** | 0.391 s | 0.322 s | 0.354 s | **1.34×** (`#1`, `1.22×` vs Forge) | 21.2 / 13.3 MB |
| `omp-diff` | `parallel_4_edit` | 0.835 s | 1.960 s | **0.628 s** | 0.656 s | 0.79× (`2.35×` vs Kache) | 61.5 / 53.3 MB |
| `omp-diff` | `parallel_4_revert` | **0.612 s** | 0.706 s | 0.631 s | 0.653 s | **1.07×** (`#1`, beats Forge) | 61.3 / 53.2 MB |
| `omp-diff` | `same_size_mtime_edit` / `revert` | 0.394 s / 0.383 s (`PASS`) | 0.404 s / 0.400 s (`PASS`) | **0.331 s** / **0.326 s** (`PASS`) | 0.352 s / 0.366 s (`PASS`) | 0.89× (`PASS`, `test_rc=101`/`0`) | 16.6 / 13.3 MB |
| `ripgrep` | `worktree_seed` | 4.533 s | 5.918 s | **3.799 s** | 4.317 s | 0.95× (`1.31×` vs Kache) | **129.7** / 232.2 MB (`-44%`) |
| `ripgrep` | `fresh_worktree` (×3) | **0.761 s**⁴ | 1.465 s | 1.851 s | 4.236 s | **5.57×** (`#1`, `2.43×` vs Forge) | **178.0** / 929.0 MB (`-81%`) |
| `ripgrep` | `unchanged_test` (×5) | **0.068 s** | 0.137 s | 0.075 s | 0.113 s | **1.66×** (`#1`, `1.10×` vs Forge) | **131.0** / 232.2 MB (`-44%`) |
| `ripgrep` | `single_edit` | 0.456 s (`0.417 s` matched `#1`) | 1.363 s | **0.445 s** (`0.436 s` matched) | 0.484 s | **1.06×** (`#1` matched) | **151.0** / 231.6 MB (`-35%`) |
| `ripgrep` | `revert_edit` | **0.423 s** | 0.536 s | 0.441 s | 0.473 s | **1.12×** (`#1`, `1.04×` vs Forge) | **151.0** / 231.6 MB (`-35%`) |
| `ripgrep` | `parallel_4_edit` | 4.471 s | 2.472 s | 0.655 s | **0.653 s** | 0.15× | **472.5** / 926.4 MB (`-49%`) |
| `ripgrep` | `parallel_4_revert` | **0.602 s** (`0.585 s` matched) | 0.713 s | 0.667 s (`0.640 s` matched) | 0.652 s | **1.08×** (`#1`, `1.11×` vs Forge) | **471.8** / 926.4 MB (`-49%`) |
| `ripgrep` | `same_size_mtime_edit` / `revert` | **1.249 s / 1.234 s (`PASS`)**³ | `FAIL` (0.136 s / 0.130 s)³ | `FAIL` (0.070 s / 0.068 s)³ | `FAIL` (0.113 s / 0.112 s)³ | **Only tool to `PASS`** | **164.9** / 231.6 MB (`-29%`) |

<sub>³ On `ripgrep`, Cargo, Kache, and Forge all rely on `(size, mtime)` fingerprints and **`FAIL`** with stale binaries when a source byte changes with identical file length and preserved `st_mtime_ns`. **Whizzler v2.0.0 is the ONLY tool to `PASS`** both `same_size_mtime_edit` (`1.249 s`) and `same_size_mtime_revert` (`1.234 s`), achieving **52/52 PASS** across every Track A workflow.
⁴ On `fresh_worktree`, Whizzler v2.0.0 takes **`#1` overall** on both `omp-diff` (**`0.199 s`** — **`8.1×`** faster than Cargo `1.619 s`, **`2.3×`** faster than Forge `0.455 s`, `-69%` disk) and `ripgrep` (**`0.761 s`** — **`5.6×`** faster than Cargo `4.236 s`, **`2.4×`** faster than Forge `1.851 s`, **`-81%`** APFS deduplicated disk: `178.0` vs `929.0 MB`). Whizzler v2.0.0 also takes **`#1` across all 4 tools** on `omp-diff` `revert_edit` (`0.264 s`) and `parallel_4_revert` (`0.612 s`), and on `ripgrep` `unchanged_test` (`0.068 s`), `revert_edit` (`0.423 s`), `parallel_4_revert` (`0.602 s` defaults / `0.585 s` matched vs Forge `0.640 s`), and `single_edit` matched (`0.417 s` vs Forge `0.436 s`).</sub>

### Track B — Generated Code Runtime Races (Apple M4 Pro ARM64 & Docker Linux x86-64)

> Interleaved round-robin runs (14 measured + 2 warmup runs discarded), pinned `taskset -c 0` inside Docker `linux/amd64` (`debian:bookworm-slim`), **100% bit-identical SHA-256 parity across all 14/14 contenders** (`bfs_maze` 98-visited-cell / 31-step path SHA-256 `3cd0c4b7b0c1...`; `levenshtein` `times: 7656 / min_distance: 7` SHA-256 `571f12f20e0c...`). All Whizzler v2.0.0 binaries compiled with `WHIZZLER_STRICT=1` (**0 LLVM fallbacks**); Forge v0.2.3 compiled with `FORGE_NO_LLVM_FALLBACK=1`. **Whizzler v2.0.0 sweeps 4/4 `#1` overall.**

| Workload | Platform (Measured Runs) | Whizzler v2.0.0 | Rattle | Forge v0.2.3 | Cargo (LLVM) | Gain (LLVM ÷ WZ) | vs Rattle / Forge / Clang |
|---|---|---:|---:|---:|---:|---:|---:|
| `bfs_maze` (250k solves) | Docker Linux x86-64 (14) | **86.51 ms** (min 82.09) | 90.84 ms (min 87.84) | 230.76 ms | 198.71 ms | **2.30×** | **#1 overall · beats Rattle (1.05×) · 2.67× vs Forge** |
| `bfs_maze` (250k solves) | Apple M4 ARM64 (14) | **69.64 ms** (min 67.11) | — | 154.52 ms | 122.36 ms | **1.76×** | **#1 overall · 2.22× vs Forge** |
| `levenshtein` (7,656 pairs) | Apple M4 ARM64 (14) | **167.54 ms** (min 152.29) | — | 333.02 ms | 525.82 ms⁵ | **3.14×** | **#1 overall · 1.99× vs Forge · 2.97× vs `clang -O3`** |
| `levenshtein` (7,656 pairs) | Docker Linux x86-64 (14) | **381.21 ms** (min 334.18) | — | 750.13 ms | 1,067.45 ms | **2.80×** | **#1 overall · 1.97× vs Forge** |

<sub>⁵ `clang -O3` on Apple M4 ARM64 measured `497.09 ms` median (`482.13 ms` min). Whizzler v2.0.0 completes a **4/4 `#1` clean sweep** across both workloads and both architectures — taking `#1` on Docker Linux x86-64 `bfs_maze` (`86.51 ms` median / `82.09 ms` min vs Rattle `90.84 ms`, Cargo LLVM `198.71 ms`, Forge `230.76 ms`), `#1` on Apple M4 ARM64 `bfs_maze` (`69.64 ms` vs Cargo LLVM `122.36 ms`, Forge `154.52 ms`), `#1` on Apple M4 ARM64 `levenshtein` (`167.54 ms` vs `clang -O3` `497.09 ms`, Cargo LLVM `525.82 ms`, Forge `333.02 ms`), and `#1` on Docker Linux x86-64 `levenshtein` (`381.21 ms` vs Forge `750.13 ms`, Cargo LLVM `1,067.45 ms`) — with 100% bit-identical SHA-256 parity and `0` LLVM fallbacks.</sub>

## Compilation Speed

### Flagship CLI Crates — macOS ARM64 (Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured)** · Apple M1 Max (10 cores, 64 GB RAM, macOS 26.6.2 `25G83`, `aarch64-apple-darwin`) · `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) · offline after `cargo fetch` · empty `target/` and isolated empty `WHIZZLER_HOME` · run via `python3 bench/crates.py --projects serde_json ripgrep just bat`.

All four flagship CLI crates (**501 crates total**) compile, link, and execute natively through `librustc_codegen_whizzler_v2.dylib` and `whizzlerd-v2` with **0 LLVM fallbacks** (both release and debug). Whole-tree clean-tree release replays restore `serde_json`, `ripgrep`, and `just` in **`0.07–0.08 s`** (up to **`792.7×`** faster than Cargo). Cold build times currently reflect default `--cpu adaptive` concurrency (`-j 7` on 10 cores vs Cargo's `-j 10`) plus eager `wz-opt` release optimization passes before v2 cold-build throughput tuning.

| Project | Ref | Crates | Cargo Cold Release | Whizzler v2.0.0 Release | vs Cargo | Release Replay | Cargo Cold Debug | Whizzler v2.0.0 Debug | vs Cargo | LLVM Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Total (4 projects)** |  | **501** | **175.00 s** | 227.05 s | 0.77× | — | **74.25 s** | 94.39 s | 0.79× | **0** |
| `serde_json` bench (`serde-rs/json-benchmark`) | `HEAD` | 51 | 34.04 s | 40.95 s | 0.83× | **0.08 s** (`406.2×`, whole-tree) | 28.67 s | 33.61 s | 0.85× | 0 |
| `ripgrep` | `16.0.0` | 46 | 14.05 s | 26.24 s | 0.54× | **0.07 s** (`197.8×`, whole-tree) | 7.10 s | 9.69 s | 0.73× | 0 |
| `just` | `1.59.0` | 109 | 59.67 s | 78.39 s | 0.76× | **0.08 s** (`792.7×`, whole-tree) | 14.29 s | 19.49 s | 0.73× | 0 |
| `bat` | `v0.27.0` | 295 | 67.24 s | 81.47 s | 0.83× | 59.15 s (`1.1×`, depot units) | 24.19 s | 31.60 s | 0.77× | 0 |

<sub>Release binary sizes (Whizzler v2.0.0 vs Cargo): `json-benchmark` `1.98 MB` vs `1.54 MB` (debug `4.27 MB` vs `4.04 MB`), `rg` `13.54 MB` vs `6.74 MB` (debug `17.93 MB` vs `16.12 MB`), `just` `13.97 MB` vs `5.12 MB` (debug `30.91 MB` vs `27.01 MB`), `bat` `14.53 MB` vs `6.83 MB` (debug `41.97 MB` vs `36.96 MB`). Output verification: `serde_json` bit-identical across all 12 workloads, `ripgrep` bit-identical across all 8 workloads (`ripgrep 16.0.0 (rev 669cb4c755)`), `just --version` (`just 1.59.0`), `bat --version` (`bat 0.27.0 (a1a7917)`). `bat`'s clean-tree replay falls back from whole-tree replay to warm depot unit restore (`59.15 s`) because of its `git-version` build script.</sub>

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

| Host | Baseline | LLVM | Whizzler v2.0.0 | vs LLVM |
|---|---|---:|---:|---:|
| **macOS ARM64 (Apple M4 Pro)** | **Whizzler v2.0.0 (measured)** | 66.04 ms | **53.69 ms** | **1.23×** |
| **macOS ARM64 (Apple M1 Max)** | **Whizzler v2.0.0 (measured)** | 76.43 ms | **68.64 ms** | **1.11×** |
| **Windows x86_64 (Core i5-13500)** | **Whizzler v2.0.0 (measured)** | 130.53 ms | **90.69 ms** | **1.44×** |

<sub>**macOS ARM64 (Apple M4 Pro) Whizzler v2.0.0 (measured)** compiled all 9 kernels in **`53.69 ms`** vs LLVM's `66.04 ms` (**`1.23×` faster**) with **`1,856 B`** selected code vs LLVM's `2,564 B` (**`28%` smaller**), zero LLVM fallback, and all 30,312 checks/build bit-identical. **macOS ARM64 (Apple M1 Max) Whizzler v2.0.0 (measured)** paired stock LLVM (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) against release `librustc_codegen_whizzler_v2.dylib` across 6 interleaved builds (zero LLVM fallback, all 30,312 output checks bit-identical, `SHA-256: 868983bc...`). **Windows x86_64 Whizzler v2.0.0 (measured)** paired stock LLVM against release `rustc_codegen_whizzler_v2.dll` across 6 interleaved builds (`90.69 ms` vs `130.53 ms` LLVM, `1.44×` faster; zero LLVM fallback, `5,984 B` selected kernel bytes, all 30,312 output checks bit-identical).</sub>

---

## Binary Sizes

<details open>
<summary><strong>Compiled kernel sizes — macOS ARM64 (Apple M4 Pro &amp; M1 Max, Whizzler v2.0.0 measured)</strong></summary>

> **Whizzler v2.0.0 (measured · Apple M4 Pro, Wave 2B)** via `python3 bench/assembly` (`aarch64-apple-darwin`, `nightly-2026-11-13`): Total across all 9 selected kernel symbols is **`1,856 B`** vs **`2,564 B`** for LLVM (**`28% smaller`**), compiled in **`53.69 ms`** vs `66.04 ms` (**`1.23×` faster**) with 30,312 bit-identical checks/build. Earlier per-kernel M1 Max breakdown below: total **2,760 B** vs **2,564 B** (`+7.6%`), with Whizzler smaller than LLVM on `wz_count` (`-47.9%`), `wz_sum` (`-44.1%`), and `wz_digits` (`-41.7%`).

| Kernel | LLVM (bytes / inst) | Whizzler v2.0.0 (bytes / inst) | Delta |
|---|---:|---:|---:|
| **Total (9 kernels)** | **2,564 B** | **2,760 B** | +7.6% |
| `wz_count` | 676 B (169) | **352 B (88)** | **-47.9%** |
| `wz_sum` | 508 B (127) | **284 B (71)** | **-44.1%** |
| `wz_digits` | 700 B (175) | **408 B (102)** | **-41.7%** |
| `wz_rotate` | 44 B (11) | 56 B (14) | +27.3% |
| `wz_bit_distance` | 260 B (65) | 356 B (89) | +36.9% |
| `wz_min_plus` | 208 B (52) | 320 B (79) | +53.8% |
| `wz_hash` | 40 B (10) | 64 B (16) | +60.0% |
| `wz_delimiters` | 72 B (18) | 456 B (114) | +533.3% |
| `wz_find` | 56 B (14) | 464 B (114) | +728.6% |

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

### Paired Warm Edit & Mach-O ARM64 Fast-Patch — macOS ARM64 (Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured)** · `python3 bench/edit_paths.py 15 --control` on Apple M1 Max (`aarch64-apple-darwin`, `nightly-2026-11-13`, 512 unchanged helper functions + 1 edited constant, 15 interleaved rounds verified for route, RAM publication, and executable output). Uses the live driver↔`whizzlerd-v2` delta sidecar bridge and Mach-O ARM64 in-place binary patcher (`2.6 ms` median patch time).

| Path | Median | p95 | Breakdown | Speedup |
|---|---:|---:|---|---:|
| Regular edit (`WHIZZLER_HOTEDIT_OFF=1`) | 211.4 ms | 258.2 ms | Cargo + `whizzlerd-v2` backend (`41.2 ms`) + Apple `ld` (`72.6 ms`) | 1.00× |
| Control (`CARGO_INCREMENTAL=0`, `WHIZZLER_HOTEDIT_OFF=1`) | 214.7 ms | 236.6 ms | Cargo + `whizzlerd-v2` backend (`37.2 ms`) + Apple `ld` (`70.2 ms`) | 0.98× |
| **Zero-Cargo Mach-O ARM64 delta fast-patch** | **116.1 ms** | **125.2 ms** | `62.6 ms` delta compile (`17.6 ms` diff, `58 µs` lower, `14.4 ms` codegen) + **`2.6 ms` Mach-O patch** | **1.82×** |

<sub>Whole-tree clean-tree release replays on macOS ARM64 v2.0.0 are measured in the [Flagship CLI Crates — macOS ARM64 table above](#flagship-cli-crates--macos-arm64-whizzler-v200-measured) (`serde_json` `0.08 s` / `406.2×`, `ripgrep` `0.07 s` / `197.8×`, `just` `0.08 s` / `792.7×`).</sub>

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

### `serde_json` (`serde-rs/json-benchmark`) — macOS ARM64 (Apple M4 Pro, Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured · Wave 2B)** · Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 51 crates, **0 LLVM fallbacks**, release replay **`0.07 s` / `431×`**, release binary `1.81 MB`, debug `4.01 MB` vs Cargo `4.03 MB`). Release binary throughput in **MB/s** (higher is faster, paired median via `python3 bench/crates.py --projects serde_json`). Both binaries produced **byte-identical output on all 12 workloads**, with Whizzler **beating Cargo LLVM by `+6.8%` on `canada.json` Struct stringify (`940` vs `880 MB/s`)**.

| Workload | Cargo (MB/s) | Whizzler v2.0.0 (MB/s) | vs Cargo |
|---|---:|---:|---:|
| `canada.json` · Struct stringify | 880 | **940** | **+6.8%** |
| `canada.json` · Struct parse | 970 | 790 | -18.6% |
| `canada.json` · DOM parse | 700 | 540 | -22.9% |
| `twitter.json` · DOM parse | 800 | 590 | -26.2% |
| `citm_catalog.json` · DOM stringify | 1,550 | 1,120 | -27.7% |
| `twitter.json` · Struct stringify | 1,660 | 1,200 | -27.7% |
| `twitter.json` · DOM stringify | 1,880 | 1,340 | -28.7% |
| `twitter.json` · Struct parse | 1,330 | 940 | -29.3% |
| `canada.json` · DOM stringify | 1,320 | 810 | -38.6% |
| `citm_catalog.json` · Struct stringify | 1,680 | 990 | -41.1% |
| `citm_catalog.json` · DOM parse | 1,190 | 580 | -51.3% |
| `citm_catalog.json` · Struct parse | 1,690 | 730 | -56.8% |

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

### `ripgrep 16.0.0` — macOS ARM64 (Apple M4 Pro, Rust std tree, Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured · Wave 2B)** · Apple M4 Pro (`aarch64-apple-darwin`, `nightly-2026-11-13`, 46 crates, **0 LLVM fallbacks**, release replay **`0.04 s` / `228×`**, release binary `10.46 MB`, debug `15.42 MB` vs Cargo `16.12 MB`). Paired median of interleaved runs over the installed Rust `std` library source tree via `python3 bench/crates.py --projects ripgrep` (times in ms; both binaries produced **byte-identical output on all 8 workloads**). **Whizzler beats Cargo LLVM overall across all 8 workloads (`580.1 ms` total vs `585.7 ms`)**, winning 4 of 8 workloads by up to **`+5.1%`**.

| Search Workload | Cargo (ms) | Whizzler v2.0.0 (ms) | vs Cargo |
|---|---:|---:|---:|
| **Total (all 8 workloads)** | 585.7 | **580.1** | **+1.0%** |
| No match (pure scan) | 82.0 | **77.8** | **+5.1%** |
| Literal (`PhantomData`, Rust std tree) | 84.3 | **80.9** | **+4.0%** |
| Unicode `\w` regex (`\w+_mut\(`) | 81.8 | **80.1** | **+2.2%** |
| Literal `-i` (`phantomdata`) | 78.6 | **77.5** | **+1.4%** |
| Alternation (`unsafe\|unwrap\|expect\|panic!`) | **77.5** | 78.2 | -0.9% |
| Class regex (`[A-Z][a-z]+Error\b`) | **81.0** | 82.1 | -1.4% |
| Multi-file regex (`-n` over Rust std tree) | **79.2** | 81.3 | -2.7% |
| `--files` (Rust std tree) | **21.3** | 22.2 | -4.5% |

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

### Kernel Runtimes — macOS ARM64 (30,312 Output Checks, Whizzler v2.0.0 Measured)

> **Whizzler v2.0.0 (measured · Apple M4 Pro, Wave 2B)** via `python3 bench/assembly` (`aarch64-apple-darwin`, `nightly-2026-11-13`, 30,312 checks/build bit-identical, zero LLVM fallbacks): compiles the 9-kernel library **`1.23×` faster** than LLVM (**`53.69 ms`** vs `66.04 ms`) with **`28%` smaller** selected code (**`1,856 B`** vs `2,564 B`), hitting **`670.0 ns` (`25.5×`)** on `wz_find`, **`865.9 ns` (`10.7×`)** on `wz_count`, **`1,126.3 ns` (`7.8×`)** on `wz_digits`, **`798.0 ns` (`4.3×`)** on `wz_sum`, and **`53,681.6 ns` (`-2.5%`)** on `wz_min_plus`.
>
> **Full 9-kernel paired table — Apple M1 Max (`aarch64-apple-darwin`, `nightly-2026-11-13`):** Paired comparison between stock LLVM (`23.1.5`) and release `librustc_codegen_whizzler_v2.dylib` (12 paired runs of 512 calls each over 65,536-byte inputs; **all 30,312 output checks bit-identical**, `SHA-256: 868983bc6d0e9d24...`). Times are median nanoseconds per call; negative change is faster. Whizzler compiles `1.11×` faster (`68.64 ms` vs `76.43 ms`) and beats LLVM on 8 of 9 kernels (12/12 paired wins on all 7 NEON kernels).

| Kernel | LLVM (ns) | Whizzler v2.0.0 (ns) | vs LLVM | Paired Wins |
|---|---:|---:|---:|---:|
| `wz_find` | 21,178.5 | **791.6** | **-96.3%** | **12/12** |
| `wz_delimiters` | 35,156.0 | **2,302.1** | **-93.5%** | **12/12** |
| `wz_count` | 10,324.5 | **1,011.3** | **-90.2%** | **12/12** |
| `wz_min_plus` | 68,114.3 | **9,185.2** | **-86.5%** | **12/12** |
| `wz_digits` | 10,766.4 | **1,657.8** | **-84.6%** | **12/12** |
| `wz_sum` | 3,984.0 | **959.2** | **-75.9%** | **12/12** |
| `wz_bit_distance` | 1,337.0 | **1,005.3** | **-24.8%** | **12/12** |
| `wz_hash` | 84,406.9 | **84,268.9** | **-0.2%** | 7/12 |
| `wz_rotate` | 5,203.3 | 5,235.9 | +0.6% | 6/12 |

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
> - **macOS ARM64 — Whizzler v2.0.0 (measured, n=20):** Paired run on Apple M1 Max (`aarch64-apple-darwin`, `nightly-2026-11-13`) with zero LLVM fallback: Whizzler v2.0.0 median **`211.2 ms`** (min `208.1 ms`) vs Cargo (LLVM) median **`754.0 ms`** (min `704.0 ms`, **`3.57×` faster**) and `clang -O3 (C)` median **`738.7 ms`** (min `735.3 ms`, **`3.50×` faster**). `wz-opt`'s Hillis-Steele prefix-scan vectorization emits native AArch64 NEON `umin.4s` / `add.4s` / `ext.16b` directly without fallback.
> - **Windows x86_64 — Whizzler v2.0.0 (measured, n=20):** Paired run on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, `nightly-2026-11-13`, commit `5a1c4c4`) with zero LLVM fallback: Whizzler v2.0.0 median **`266.7 ms`** (min `251.8 ms`) vs Cargo (LLVM) median **`752.4 ms`** (min `622.2 ms`, **`2.82×` faster**). `wz-opt`'s Hillis-Steele prefix-scan vectorization combined with `MultiversionX86Pass` runtime CPUID AVX2 dispatch (`vpminud`) and loop-field LICM yields a **`3.67×`** speedup over earlier baseline-SSE2 v2.0.0 codegen (`978.4 ms`).

| Platform | Baseline | Cargo (LLVM) | C (`clang -O3`) | Whizzler v2.0.0 | vs Cargo | vs C |
|---|---|---:|---:|---:|---:|---:|
| **macOS ARM64 (Apple M1 Max)** | **Whizzler v2.0.0 (measured, n=20)** | 754.0 ms (min 704.0) | 738.7 ms | **211.2 ms** (min 208.1) | **3.57×** | **3.50×** |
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
