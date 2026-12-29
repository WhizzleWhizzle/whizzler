# Runtime Hardware Counters & Peak RSS

Whizzler's core runtime benchmark suites capture four hardware and memory metrics alongside wall-clock time and bit-exact output parity:

- **Retired instructions** (`hw_instructions`)
- **CPU cycles** (`hw_cycles`)
- **Instructions per cycle** (`hw_ipc`)
- **Peak resident set size** (`peak_rss_kb` / `peak_rss_bytes`)

Every suite keeps its existing wall-time trials untouched and runs a **separate paired counter pass** (`--hw-runs N`, default `3`, `--hw-runs 0` to disable) so wrapper or PMU overhead never perturbs wall-time medians. All new JSON keys, TSV columns, and CLI columns are **additive and report-only**—they do not break existing schema consumers or add new failures in `scripts/bench_gate.py`.

---

## Architecture & Platform Probes

Shared implementations live in two zero-dependency modules:

- **[`bench/hw_metrics.py`](../bench/hw_metrics.py)** — external subprocess collector, parsers, median/IPC/ratio aggregators, TSV/CLI formatters, and the static Linux musl Docker wrapper builder.
- **[`bench/hw_counters.rs`](../bench/hw_counters.rs)** — zero-dependency Rust in-process counter guard (`CounterGuard`, `CounterAccumulator`) included via `#[path = ...]` so harnesses need no extra crates or `Cargo.lock` changes.

| Platform | External Subprocess Capture (`hw_metrics.py`) | In-Process Workload Capture (`hw_counters.rs`) | Privileged Setup |
|---|---|---|---|
| **macOS (ARM64 / x86-64)** | `/usr/bin/time -l` (strips trailing timing block from stderr; captures `instructions retired`, `cycles elapsed`, `maximum resident set size`, `peak memory footprint`) | `proc_pid_rusage(getpid(), RUSAGE_INFO_V4)` (`ri_instructions`, `ri_cycles`) + `getrusage(RUSAGE_SELF)` (`ru_maxrss`) | None (unprivileged) |
| **Linux (native)** | `os.wait4` (`ru_maxrss * 1024`) + opportunistic `perf stat -x, -e instructions:u,cycles:u` | Opportunistic `perf_event_open` (`PERF_TYPE_HARDWARE`, user-space) + `getrusage(RUSAGE_SELF)` | None (`perf` fields gracefully emit `null` / `-` if restricted) |
| **Linux via Docker / Colima** | Auto-compiled static musl wrapper (`_wz_hw_wrap`) using `wait4` + `perf_event_open` inside the container (zero extra container packages) | Same as Linux | None (peak RSS always captured; PMU emits `null` / `-` in virtualized VMs) |
| **Windows (x86-64)** | Win32 `K32GetProcessMemoryInfo` (`PeakWorkingSetSize`) + `QueryProcessCycleTime` | `K32GetProcessMemoryInfo` + `QueryProcessCycleTime` | None (`hw_instructions` emits `null`) |

---

## Supported Suites

| Suite | Capture Mode | What Is Isolated | New Output Fields / Surfaces |
|---|---|---|---|
| [`bench/runtime_arena.py`](../bench/runtime_arena.py) | External (`time -l` / `_wz_hw_wrap`) | Whole process (`bfs_maze`, `levenshtein`) on macOS ARM64 & Linux x86-64 (Docker / Colima) | Additive fields on each contender in `track_b.json`; 4 trailing columns (`instructions`, `cycles`, `ipc`, `peak_rss_kb`) in `runtime_summary.tsv`; inline CLI suffix |
| [`bench/crates.py`](../bench/crates.py) | External (`measure_subprocess`) | Per-workload `ripgrep` searches and suite-level `serde_json` (`json-benchmark`) | `cargo_hw` / `whizzler_hw` on each `ripgrep` row; `runtime_hw` on `serde_json` project JSON; inline CLI suffix |
| [`bench/levenshtein.py`](../bench/levenshtein.py) | External (`measure_subprocess`) | Whole process (`bddicken/languages`, 7,656 word pairs) | Additive `hw_*` / `peak_rss_*` fields + `*_vs_llvm` ratios in JSON and CLI output |
| [`bench/large.py`](../bench/large.py) | External (`measure_subprocess`) | Whole process for arbitrary Cargo binaries vs Cargo & Forge | Additive `runtime_hw` section in JSON report |
| [`bench/assembly/`](../bench/assembly/) | In-process (`driver.rs` `counters` mode) | Pure kernel loop across the `rlib` boundary (excludes buffer generation & startup), normalized per call | Per-call `hw_instructions`, `hw_cycles`, `hw_ipc`, `peak_rss_kb` in `results.json` + `## Hardware counters` table in `report.md` |
| [`bench/systems100/`](../bench/systems100/) | In-process (`--counters` opt-in flag) | Pure workload body (excludes `prepare()` fixtures & Tokio runtime setup), normalized per seed | Appended `{engine}_insns/cyc/ipc/rss` CLI columns and optional `--json` export; default `systems100 <case> <seed> <repeat>` output stays unchanged |

---

## Additive Output Schema

Every counter summary produced by `hw_metrics.summarize_hw_samples` emits the same additive keys:

```json
{
  "hw_instructions": 1227349092,
  "hw_cycles": 240902038,
  "hw_ipc": 5.095,
  "peak_rss_kb": 1920.0,
  "peak_rss_bytes": 1966080,
  "hw_source": "macos_time_l",
  "hw_runs": 3,
  "hw_insns_vs_llvm": 0.439,
  "hw_cycles_vs_llvm": 0.516,
  "peak_rss_vs_llvm": 0.964
}
```

- `hw_instructions` and `hw_cycles` are medians normalized by `divisor` (per call for `assembly`, per seed for `systems100`, whole process for external suites).
- `peak_rss_kb` / `peak_rss_bytes` is a memory high-water mark and is **never** divided by repeat count.
- `hw_insns_vs_llvm`, `hw_cycles_vs_llvm`, and `peak_rss_vs_llvm` are `candidate / baseline` ratios (`< 1.0` means fewer instructions, fewer cycles, or lower peak RSS than stock LLVM).
- `runtime_summary.tsv` preserves its first 9 positional columns and appends `instructions`, `cycles`, `ipc`, `peak_rss_kb` (`-` when unavailable).

---

## Verified Measurements (Apple M4 Pro & Colima Linux x86-64)

Measured with zero LLVM fallbacks (`WHIZZLER_STRICT=1`) and bit-identical output/trace parity on Apple M4 Pro (macOS 27.2.1, Rust `1.101.0`) and Colima Docker (`29.5.2`, `debian:bookworm-slim`):

| Suite / Workload | Platform | Stock LLVM | Whizzler v2 | Instruction Delta |
|---|---|---|---:|---:|
| `runtime_arena` · `bfs_maze` (250k solves) | macOS ARM64 | `122.14 ms` · `2.82B` insns · `486.9M` cyc · `5.79` IPC · `2.0 MB` RSS | `60.80 ms` · **`1.23B` insns** · `246.6M` cyc · `4.98` IPC · `1.9 MB` RSS | **-56.4%** |
| `runtime_arena` · `bfs_maze` (250k solves) | Colima Linux `x86_64` | `995.89 ms` · `insns=-` · `6.2 MB` RSS (`linux_docker_wait4`) | `260.80 ms` · `insns=-` · `6.2 MB` RSS (`linux_docker_wait4`) | *(PMU restricted in VM)* |
| `assembly` · `wz_find` (per 64 KiB call) | macOS ARM64 (in-process) | `17.54 µs` · `393.3K` insns · `65.9K` cyc · `5.97` IPC · `1.8 MB` RSS | `0.62 µs` · **`17.5K` insns** · `2.4K` cyc · `7.38` IPC · `1.8 MB` RSS | **-95.6%** |
| `assembly` · `wz_sum` (per 64 KiB call) | macOS ARM64 (in-process) | `3.29 µs` · `57.4K` insns · `12.3K` cyc · `4.66` IPC · `1.9 MB` RSS | `0.80 µs` · **`10.3K` insns** · `3.0K` cyc · `3.43` IPC · `1.9 MB` RSS | **-82.1%** |
| `systems100` · `json_typed` (workload only) | macOS ARM64 (in-process) | `80.29 µs` · `1.30M` insns · `338.4K` cyc · `3.84` IPC · `3.2 MB` RSS | `81.29 µs` · `1.30M` insns · `334.5K` cyc · `3.88` IPC · `3.4 MB` RSS | -0.1% |

---

## How to Run

```bash
# Unit & live host smoke tests for the Python and Rust counter helpers
python3 -m unittest bench/test_hw_metrics.py -v
python3 -m unittest discover -s bench/systems100 -v

# Native SIMD kernels with per-call retired instructions, cycles, IPC, and peak RSS
python3 bench/assembly --hw-runs 3

# Track B runtime races on macOS ARM64 and Linux x86-64 (via Colima or Docker)
colima start
python3 bench/runtime_arena.py --smoke --workloads bfs --platforms macos_arm64,linux_x86_64 --hw-runs 3

# Everyday Rust workloads (in-process workload-only counters, optional JSON export)
python3 bench/systems100 --case json_typed --trials 6 --hw-runs 3 --json bench/out/systems100.json

# Flagship crates & standalone Levenshtein (pass --hw-runs 0 on any suite to skip counter pass)
python3 bench/crates.py --projects ripgrep serde_json --hw-runs 3
python3 bench/levenshtein.py 20 --hw-runs 3
```

### Colima Notes on macOS

- `bench/runtime_arena.py` automatically detects a running Colima socket (`~/.colima/default/docker.sock`) when `DOCKER_HOST` is unset.
- Temporary build and staging directories for `linux_x86_64` are placed under `~/.cache/whizzler-bench-tmp` so Colima's `/Users/...` virtiofs mount can bind-mount binaries into containers without tripping Cargo's workspace discovery inside the Whizzler repository.
- If the local `debian:bookworm-slim` image is `linux/arm64` (standard on Apple Silicon Colima with `qemu-x86_64` binfmt emulation), `runtime_arena.py` uses it directly offline rather than forcing a remote `linux/amd64` pull.
