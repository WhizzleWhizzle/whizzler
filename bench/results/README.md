# Canonical Benchmark Results (`bench/results/`)

Single source of truth for all Whizzler benchmark runs: **9 git-diffable CSVs** plus a deterministically generated multi-sheet Excel workbook ([`whizzler_benchmarks.xlsx`](whizzler_benchmarks.xlsx)).

Every sheet uses three explicit column bands:
1. **`WHAT WE'RE TESTING`** — target identity (crate, workspace, workload, rival tool, scenario, unit)
2. **`WHAT WE'RE MEASURING`** — typed metrics (build time, incremental edits, worktree replay, scoped test, binary size, runtime, hardware counters, head-to-head speedups)
3. **`VERIFICATION & PROVENANCE`** — LLVM fallbacks, parity/checksum status, run status (`verified` / `pending` / `failed`), host, `rustc`, commit, and date

## Sheets & CSVs

| Sheet / CSV | Pillar | What It Tracks |
| --- | --- | --- |
| [`00_summary.csv`](00_summary.csv) | Summary | Auto-computed rollup across all 8 suites (live Excel formulas in `.xlsx`) |
| [`01_compile_top100.csv`](01_compile_top100.csv) | Enterprise Core | Top 100 `crates.io` packages — cold debug (`default`, `line-tables-only`, `debug=0`, `--fast-deps`), cold release, replay, binary size, peak RSS, `nm -u` audit |
| [`02_compile_workspaces25.csv`](02_compile_workspaces25.csv) | Enterprise Core | 25 most-used multi-crate Rust workspaces — cold debug (`default`, `line-tables-only`, `debug=0`, `--fast-deps`), cold release, lib+bin edits, worktree replay, scoped test, binary sizes |
| [`03_runtime_systems100.csv`](03_runtime_systems100.csv) | Enterprise Core | 100 everyday Rust systems workloads — median µs, speedup, group wins, instructions, cycles, IPC, peak RSS, checksums |
| [`04_runtime_algorithms200.csv`](04_runtime_algorithms200.csv) | Enterprise Core | 200 algorithmic compute workloads — median µs vs. LLVM (and Blood), HW counters, checksums |
| [`05_runtime_apps.csv`](05_runtime_apps.csv) | Enterprise Core | End-to-end release CLI execution (`serde_json`, `ripgrep`), binary sizes, output parity |
| [`06_live_reload.csv`](06_live_reload.csv) | Enterprise Core | In-process hot reload save-to-use latency vs. Cargo restart, PID & state retention, coverage |
| [`07_social_media_claims.csv`](07_social_media_claims.csv) | Social-Media Claims | Quarantined receipts vs. `rustc-brr`, `huacnlee/cargo`, Blood, Forge/Kache, `bddicken/languages` |
| [`08_internal_micro.csv`](08_internal_micro.csv) | Internal Diagnostics | Compiler-dev microbenchmarks & conformance (`assembly` 9 SIMD kernels, `edit_paths`, `lto_reachability`, `asm_conformance`) |

## Updating Results After a Benchmark Run

```sh
# Upsert JSON rows from a benchmark run into its canonical CSV and rebuild the XLSX
python3 bench/results/workbook.py --upsert 01_compile_top100 bench/out/top100_rows.json

# Validate all 9 CSVs against schema.py and rebuild 00_summary.csv + whizzler_benchmarks.xlsx
python3 bench/results/workbook.py --build

# Validate only (CI / pre-push)
python3 bench/results/workbook.py --validate
python3 -m unittest bench/results/test_workbook.py
```
