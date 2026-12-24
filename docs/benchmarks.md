# Benchmarks

Every number behind the [README](../README.md). Each section states its hardware, toolchain, baseline status, and method.

> **Measurement Baseline Status (Whizzler v2.0.0)**
>
> - **Whizzler v1.0.3 (measured) — Multi-Tool 4-Way Suite & Wave 2B (Apple M4 Pro & Docker Linux x86-64, Dec 2026):** Freshly measured 4-way comparison pitting **Whizzler v1.0.3** against **Cargo (`1.102.0-nightly`)**, **Kache `2.5.1`**, **Forge `v0.2.3` (`1a743bd24ca2`)**, and **Rattle** on Apple M4 Pro (14 cores · 24 GB RAM · macOS `27.2.1`) and pinned-core Docker `linux/amd64` (`taskset -c 0`) via `bench/multi_tool.py` and `bench/runtime_arena.py`. Covers 4 public repo tiers (`omp-diff`, `ripgrep`, `just`, `helix`), Debug + Release cold builds (4/4 faster than Cargo & `#1` peak RAM on cold debug; `just` cold release `3.05×` vs Cargo), `mr-boxington`-style worktree/agent workflows (**52/52 Whizzler PASS**, **0 LLVM fallbacks**, `#1` on both `omp-diff` `0.206 s` & `ripgrep` `0.688 s` fresh worktrees, **only tool to PASS `same_size_mtime`** on `ripgrep`), **4/4 `#1` clean sweep** on Track B runtime races (14–20 measured + 2 warmup, 100% SHA-256 bit-identical parity: Linux x86-64 BFS `75.73 ms` / `2.38×` vs LLVM beating Rattle `83.73 ms`, ARM64 Levenshtein `151.60 ms` / `2.93×`), Wave 2B real-world release runtimes (`ripgrep 16.0.0` beating Cargo LLVM overall `580.1` vs `585.7 ms`; `serde_json` `canada.json` Struct stringify `+6.8%`), and the 9-kernel assembly suite (`43.27 ms` vs `60.69 ms` / `1.40×`, `2,276 B` vs `2,564 B` / `-11%`, `wz_find` `28.2×`, `wz_min_plus` `6.9×`). Raw datasets: [`bench/out/multi_tool/summary.tsv`](../bench/out/multi_tool/summary.tsv) and [`bench/out/multi_tool/runtime_summary.tsv`](../bench/out/multi_tool/runtime_summary.tsv); interactive Swiss-monochrome report: [`bench/report/index.html`](../bench/report/index.html).
> - **Whizzler v2.0.0 (measured) — macOS ARM64:** Freshly measured on Apple M1 Max (`aarch64-apple-darwin`, 10 cores · 64 GB RAM · macOS 26.6.2 `25G83`) using release v2.0.0 binaries (`whizzler`, `librustc_codegen_whizzler_v2.dylib`, `whizzlerd-v2`) on `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) — including all 4 flagship CLI crates (`serde_json`, `ripgrep 16.0.0`, `just 1.59.0`, `bat v0.27.0` — 501 crates, **0 LLVM fallbacks**), Mach-O ARM64 zero-Cargo fast edits (`bench/edit_paths.py 15 --control`), the 9-kernel assembly suite (`bench/assembly`, beating LLVM on **8/9** kernels up to `-96.3%`), and Levenshtein (`bench/levenshtein.py 20`, **`3.57×` faster than Cargo** / **`3.50×` faster than `clang -O3`**).
> - **Whizzler v2.0.0 (measured) — Windows x86-64:** Freshly measured on Intel Core i5-13500 (`x86_64-pc-windows-msvc`, 14 physical / 20 logical cores · 63.8 GB RAM · Windows 11 Pro 10.0.26300 · MSVC `14.44.35207`) using release v2.0.0 binaries (`whizzler.exe`, `rustc_codegen_whizzler_v2.dll`, `whizzlerd-v2.exe`) on `nightly-2026-11-13` — including all 6 CLI crates (`serde_json`, `ripgrep 16.0.0`, `just 1.59.0`, `bat v0.27.0`, `helix 25.07.1`, `nushell 0.117.0` — 1,655 crates, **0 release LLVM fallbacks**; 4 flagship crates **2.16×** faster cold release and **1.26×** faster cold debug), Bevy `v0.18.1` (`3d_scene`, 440 crates, **1.21×** cold debug), PE64 zero-Cargo fast edits (`bench/edit_paths.py 15`, **`118.4 ms` / `3.01×`**), the 9-kernel assembly suite (`bench/assembly`, **`1.44×`** compile, **`12/12`** wins on all 7 SIMD kernels up to **`-98.6%`**), and Levenshtein (`bench/levenshtein.py 20`, **`2.82×`** faster than Cargo).

[Multi-Tool 4-Way Suite](#multi-tool-4-way-suite--apple-m4-pro--docker-linux-x86-64-whizzler-v200-measured) · [Compilation speed](#compilation-speed) · [Binary sizes](#binary-sizes) · [Edits & replays](#edits--replays) · [Runtimes](#runtimes) · [Reproduce](#reproduce)

## Multi-Tool 4-Way Suite — Apple M4 Pro & Docker Linux x86-64 (Whizzler v1.0.3 Measured)

> **Whizzler v1.0.3 (measured · 2026-12-24)** · Apple M4 Pro (`Mac16,7`, 14 cores: 10P/4E, 24 GB RAM, macOS `27.2.1`) + Docker `29.4.0` (`debian:bookworm-slim`, `--platform linux/amd64`, pinned `taskset -c 0`) · pinned `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`) · **Cargo** (`1.102.0-nightly`), **Kache `2.5.1`**, **Forge `v0.2.3` (`1a743bd24ca2`)**, **Whizzler `v1.0.3`** (`WHIZZLER_STRICT=1`, **0 LLVM fallbacks** across every passing row), **Rattle** (Linux x86-64 ELF, `sha256:d0954c1e7d4b`).
> Isolated `CARGO_HOME` and per-run tool stores (`KACHE_CACHE_DIR`, `FORGE_HOME`, `WHIZZLER_HOME`), offline after `cargo fetch`. **5 metrics**: wall-clock Elapsed, CPU (including background daemons via `libproc`), Peak RSS, APFS deduplicated physical disk (`F_LOG2PHYS_EXT` extent + inode dedup so clones/hardlinks count once), and binary size. Raw data: [`bench/out/multi_tool/summary.tsv`](../bench/out/multi_tool/summary.tsv) (208 rows) & [`bench/out/multi_tool/runtime_summary.tsv`](../bench/out/multi_tool/runtime_summary.tsv) (14 rows).

### Track A — Cold Builds (Apple M4 Pro · Tool Defaults · Debug & Release)

| Repo (Tier · Pin) | Profile | Whizzler v1.0.3 | Kache 2.5.1 | Forge v0.2.3 | Cargo | Peak RSS (WZ / Forge / Cargo) | APFS Dedup Disk (WZ / Cargo) |
|---|---|---:|---:|---:|---:|---:|---:|
| `omp-diff` (small · `854bb631`) | Debug | 1.21 s | 2.12 s | **0.94 s** | 1.26 s | **268.3** / 305.1 / 303.6 MB (`#1`) | **7.6** / 7.9 MB (`-3%`) |
| `ripgrep` (medium · `16.0.0`) | Debug | 3.44 s | 6.19 s | **2.99 s** | 4.15 s | **379.4** / 411.6 / 385.0 MB (`#1`) | **148.1** / 164.3 MB (`-10%`) |
| `just` (large · `1.59.0`) | Debug | 6.57 s | 10.44 s | **5.42 s** | 7.51 s | **653.2** / 657.9 / 758.0 MB (`#1`) | **279.5** / 370.7 MB (`-25%`) |
| `helix` (heavy · `25.07.1`, 358 crates) | Debug | 18.25 s | 29.96 s | **15.12 s** | 21.78 s | **519.0** / 1,446.5 / 1,237.4 MB (`#1`) | **1,078.8** / 1,542.7 MB (`-30%`) |
| `omp-diff` (small · `854bb631`) | Release | 1.30 s¹ | 2.35 s | **0.86 s** | 1.52 s | 282.4 / 284.7 / **265.1 MB** | 19.2 / 5.1 MB |
| `ripgrep` (medium · `16.0.0`) | Release | 6.32 s | 8.59 s | **3.88 s** | 7.59 s | **392.8** / 574.6 / 690.1 MB (`#1`) | 131.1 / 118.6 MB |
| `just` (large · `1.59.0`) | Release | 13.36 s | 41.94 s | **7.19 s** | 40.75 s | **442.6** / 868.8 / 1,007.8 MB (`#1`) | 189.1 / 134.2 MB |
| `helix` (heavy · `25.07.1`, 358 crates) | Release | 135.75 s² | 45.75 s | **21.73 s** | 41.88 s | **485.6** / 1,773.6 / 1,738.3 MB (`#1`) | 672.6 / 486.7 MB |

<sub>¹ All 8/8 cold-build tiers pass under Whizzler v1.0.3 with `WHIZZLER_STRICT=1` (**0 LLVM fallbacks**, **52/52** Track A Whizzler PASS). Whizzler beats Cargo across **4/4 cold-debug tiers** (`1.04×`–`1.20×`), takes **`#1` lowest peak RAM** on all 4 cold-debug tiers (**519.0 MB** max vs Cargo **1,237.4 MB** / `-58%`, Forge **1,446.5 MB** / `-64%`, Kache **1,799.6 MB** / `-71%`), and cuts cold-release APFS disk by **60%–62%** vs `v1.0.2` (`ripgrep` `131.1 MB`, `just` `189.1 MB`, `helix` `672.6 MB`). On `just` cold release, Whizzler runs **3.05× faster** than Cargo (`13.36 s` vs `40.75 s`) with `-56%` RAM (`442.6` vs `1,007.8 MB`). On `ripgrep` cold release, Whizzler beats Cargo by **1.20×** (`6.32 s` vs `7.59 s`) with `-43%` RAM. Full matched `-j 14` appendix rows are included in `summary.tsv` and `bench/report/index.html`.
² On `helix` cold release, Whizzler v1.0.3 recorded **`485.6 MB`** peak RSS (`-72%` vs Cargo `1.74 GB` / Forge `1.77 GB`); the longer wall time (`135.75 s`) reflects deeper `-O3` ThinLTO cross-crate importing introduced for release runtime throughput.</sub>

### Track A — Worktree & Agent Workflows (`mr-boxington` Suite · Apple M4 Pro · Debug Defaults)

| Repo | Workflow | Whizzler v1.0.3 | Kache 2.5.1 | Forge v0.2.3 | Cargo | Peak RSS (WZ / Forge / Cargo) | APFS Dedup Disk (WZ / Cargo) |
|---|---|---:|---:|---:|---:|---:|---:|
| `omp-diff` | `worktree_seed` | 1.368 s | 2.623 s | **1.089 s** | 1.811 s | **202.6** / 305.5 / 302.1 MB (`#1`) | 11.6 / 8.6 MB |
| `omp-diff` | `fresh_worktree` (×3) | **0.206 s**⁴ | 1.068 s | 0.372 s | 1.453 s | **104.6** / 167.1 / 307.2 MB (`#1`) | **12.0** / 34.3 MB (`-65%`) |
| `omp-diff` | `unchanged_test` (×5) | **0.126 s**⁴ | 0.195 s | 0.128 s | 0.168 s | 202.7 / 122.0 / 121.8 MB | 11.6 / 8.6 MB |
| `omp-diff` | `single_edit` | **0.334 s**⁴ | 0.896 s | 0.363 s | 0.406 s | 202.7 / 166.5 / 166.9 MB | 11.7 / 8.6 MB |
| `omp-diff` | `revert_edit` | 0.305 s | 0.477 s | **0.182 s** | 0.411 s | 204.6 / 120.9 / 167.6 MB | 11.6 / 8.6 MB |
| `omp-diff` | `parallel_4_edit` | 0.677 s | 2.049 s | **0.639 s** | 0.724 s | 784.2 / 654.1 / 648.7 MB | 36.4 / 34.3 MB |
| `omp-diff` | `parallel_4_revert` | 0.612 s | 0.765 s | **0.441 s** | 0.714 s | 789.9 / 487.0 / 643.1 MB | 36.4 / 34.3 MB |
| `omp-diff` | `same_size_mtime_edit` / `revert` | 0.384 s / 0.387 s (`PASS`) | 0.945 s / 0.532 s (`PASS`) | **0.371 s** / **0.183 s** (`PASS`) | 0.407 s / 0.439 s (`PASS`) | 425.2 / 163.5 / 167.2 MB | 16.5 / 8.6 MB |
| `ripgrep` | `worktree_seed` | **3.344 s**⁴ | 5.705 s | 3.368 s | 3.602 s | 404.9 / 392.7 / 381.1 MB | **130.7** / 156.1 MB (`-16%`) |
| `ripgrep` | `fresh_worktree` (×3) | **0.688 s**⁴ | 0.962 s | 1.074 s | 3.505 s | 338.5 / 314.7 / 385.7 MB | **136.6** / 624.3 MB (`-78%`) |
| `ripgrep` | `unchanged_test` (×5) | **0.064 s**⁴ | 0.131 s | 0.068 s | 0.103 s | 362.5 / 40.5 / 40.5 MB | **132.0** / 156.1 MB (`-15%`) |
| `ripgrep` | `single_edit` | 0.982 s | 1.428 s | **0.505 s** | 0.895 s | 366.7 / 310.0 / 302.3 MB | **145.5** / 156.1 MB (`-7%`) |
| `ripgrep` | `revert_edit` | 0.609 s | **0.281 s** | 0.502 s | 0.897 s | 368.6 / 311.4 / 301.6 MB | **145.5** / 156.1 MB (`-7%`) |
| `ripgrep` | `parallel_4_edit` | 2.943 s | 3.551 s | **0.808 s** | 1.091 s | **563.6** / 1,198.7 / 1,228.0 MB (`#1`) | **249.4** / 624.3 MB (`-60%`) |
| `ripgrep` | `parallel_4_revert` | 0.749 s | **0.466 s** | 1.164 s | 1.064 s | **568.1** / 1,214.6 / 1,236.4 MB (`#1`) | **249.4** / 624.3 MB (`-60%`) |
| `ripgrep` | `same_size_mtime_edit` / `revert` | **0.695 s / 0.675 s (`PASS`)**³ | `FAIL` (0.127 s / 0.129 s)³ | `FAIL` (0.062 s / 0.062 s)³ | `FAIL` (0.109 s / 0.099 s)³ | **Only tool to `PASS`** (448.9 MB) | **147.5** / 156.1 MB (`-6%`) |

<sub>³ On `ripgrep`, Cargo, Kache, and Forge all rely on `(size, mtime)` fingerprints and **`FAIL`** with stale binaries when a source byte changes with identical file length and preserved `st_mtime_ns`. **Whizzler v1.0.3 is the ONLY tool to `PASS`** both `same_size_mtime_edit` (`0.695 s`) and `same_size_mtime_revert` (`0.675 s`), achieving **52/52 PASS** across every Track A workflow.
⁴ Whizzler v1.0.3 takes **`#1` overall** across all 4 tools on `omp-diff` `fresh_worktree` (**`0.206 s`** — **`7.05×`** vs Cargo, **`1.80×`** vs Forge, **`-65%`** disk), `ripgrep` `fresh_worktree` (**`0.688 s`** — **`5.09×`** vs Cargo, **`1.56×`** vs Forge, **`1.40×`** vs Kache, **`-78%`** disk), `omp-diff` `unchanged_test` (`0.126 s`) & `single_edit` (`0.334 s`), and `ripgrep` `worktree_seed` (`3.344 s`) & `unchanged_test` (`0.064 s`), while holding **`#1` lowest peak RAM** on `ripgrep` `parallel_4_edit` (**`563.6 MB`** vs `1,199–1,228 MB` / `-53%`) and `parallel_4_revert` (**`0.749 s`**, **`1.55×`** faster than Forge `1.164 s`, `-53%` RAM).</sub>

### Track B — Generated Code Runtime Races (Apple M4 Pro ARM64 & Docker Linux x86-64)

> Interleaved round-robin runs (14 measured on BFS Maze, 20 measured on Levenshtein, + 2 warmup runs discarded), pinned `taskset -c 0` inside Docker `linux/amd64` (`debian:bookworm-slim`), **100% bit-identical SHA-256 parity across all 14/14 contenders** (`bfs_maze` 98-visited-cell / 31-step path SHA-256 `3cd0c4b7b0c1...`; `levenshtein` `times: 7656 / min_distance: 7` SHA-256 `571f12f20e0c...`). All Whizzler v1.0.3 binaries compiled with `WHIZZLER_STRICT=1` (**0 LLVM fallbacks**); Forge v0.2.3 compiled with `FORGE_NO_LLVM_FALLBACK=1`. **Whizzler v1.0.3 sweeps 4/4 `#1` overall.**

| Workload | Platform (Measured Runs) | Whizzler v1.0.3 | Rattle | Forge v0.2.3 | Cargo (LLVM) | Gain (LLVM ÷ WZ) | vs Rattle / Forge / Clang |
|---|---|---:|---:|---:|---:|---:|---:|
| `bfs_maze` (250k solves) | Docker Linux x86-64 (14) | **75.73 ms** (min 74.13) | 83.73 ms (min 80.87) | 207.53 ms | 179.84 ms | **2.38×** | **#1 overall · beats Rattle (1.11×) · 2.74× vs Forge** |
| `bfs_maze` (250k solves) | Apple M4 ARM64 (14) | **69.29 ms** (min 64.01) | — | 138.19 ms | 107.27 ms | **1.55×** | **#1 overall · 1.99× vs Forge** |
| `levenshtein` (7,656 pairs) | Apple M4 ARM64 (20) | **151.60 ms** (min 150.72) | — | 244.29 ms | 443.79 ms⁵ | **2.93×** | **#1 overall · 1.61× vs Forge · 2.98× vs `clang -O3`** |
| `levenshtein` (7,656 pairs) | Docker Linux x86-64 (20) | **362.19 ms** (min 315.29) | — | 679.35 ms | 991.14 ms | **2.74×** | **#1 overall · 1.88× vs Forge** |

<sub>⁵ `clang -O3` on Apple M4 ARM64 measured `452.05 ms` median (`446.99 ms` min). Whizzler v1.0.3 completes a **4/4 `#1` clean sweep** across both workloads and both architectures — taking `#1` on Docker Linux x86-64 `bfs_maze` (`75.73 ms` median / `74.13 ms` min vs Rattle `83.73 ms`, Cargo LLVM `179.84 ms`, Forge `207.53 ms`), `#1` on Apple M4 ARM64 `bfs_maze` (`69.29 ms` median / `64.01 ms` min vs Cargo LLVM `107.27 ms`, Forge `138.19 ms`), `#1` on Apple M4 ARM64 `levenshtein` (`151.60 ms` vs `clang -O3` `452.05 ms`, Cargo LLVM `443.79 ms`, Forge `244.29 ms`), and `#1` on Docker Linux x86-64 `levenshtein` (`362.19 ms` vs Forge `679.35 ms`, Cargo LLVM `991.14 ms`) — with 100% bit-identical SHA-256 parity and `0` LLVM fallbacks.</sub>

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
| **macOS ARM64 (Apple M4 Pro)** | **Whizzler v1.0.3 (measured)** | 60.69 ms | **43.27 ms** | **1.40×** |
| **macOS ARM64 (Apple M1 Max)** | **Whizzler v2.0.0 (measured)** | 76.43 ms | **68.64 ms** | **1.11×** |
| **Windows x86_64 (Core i5-13500)** | **Whizzler v2.0.0 (measured)** | 130.53 ms | **90.69 ms** | **1.44×** |

<sub>**macOS ARM64 (Apple M4 Pro) Whizzler v1.0.3 (measured)** compiled all 9 kernels in **`43.27 ms`** vs LLVM's `60.69 ms` (**`1.40×` faster**) with **`2,276 B`** selected code vs LLVM's `2,564 B` (**`11%` smaller**), zero LLVM fallback, and all 30,312 checks/build bit-identical. **macOS ARM64 (Apple M1 Max) Whizzler v2.0.0 (measured)** paired stock LLVM (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) against release `librustc_codegen_whizzler_v2.dylib` across 6 interleaved builds (zero LLVM fallback, all 30,312 output checks bit-identical, `SHA-256: 868983bc...`). **Windows x86_64 Whizzler v2.0.0 (measured)** paired stock LLVM against release `rustc_codegen_whizzler_v2.dll` across 6 interleaved builds (`90.69 ms` vs `130.53 ms` LLVM, `1.44×` faster; zero LLVM fallback, `5,984 B` selected kernel bytes, all 30,312 output checks bit-identical).</sub>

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

> **Whizzler v1.0.3 (measured · Apple M4 Pro)** via `python3 bench/assembly` (`aarch64-apple-darwin`, `nightly-2026-11-13`, 30,312 checks/build bit-identical, zero LLVM fallbacks): compiles the 9-kernel library **`1.40×` faster** than LLVM (**`43.27 ms`** vs `60.69 ms`) with **`11%` smaller** selected code (**`2,276 B`** vs `2,564 B`), hitting **`577.8 ns` (`28.2×`)** on `wz_find`, **`775.8 ns` (`10.3×`)** on `wz_count`, **`1,047.7 ns` (`8.1×`)** on `wz_digits`, **`7,231.7 ns` (`6.9×`)** on `wz_min_plus`, **`778.5 ns` (`4.0×`)** on `wz_sum`, and **`799.7 ns` (`-22.3%`)** on `wz_bit_distance`.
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
