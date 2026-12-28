# Whizzler changelog

## v1.0.6 · Beta preview

These changes are on `main`. The latest [published binaries are v1.0.5](https://github.com/WhizzleWhizzle/whizzler/releases/tag/v1.0.5).

### `stdarch` intrinsic coverage

Whizzler recognizes **3,795 / 3,795 (100%)** of the ARM64 and x86/x86-64 intrinsic names its tests track for Rust 1.101.0. The preview adds lowering for ARM64 SVE and SVE2 and for x86/x86-64 AVX-VNNI, AVX-512, and AMX.

| Coverage test | Names recognized |
| --- | ---: |
| [ARM64 excluding SVE and SVE2](v2/crates/wz-mir/src/vendor_intrinsics/aarch64.rs) | 940 / 940 |
| [ARM64 SVE and SVE2](v2/crates/wz-mir/src/vendor_intrinsics/sve/mod.rs) | 1,734 / 1,734 |
| [x86 and x86-64](v2/crates/wz-mir/src/vendor_intrinsics/x86.rs) | 1,121 / 1,121 |

The SVE/SVE2 count includes 1,728 names from `stdarch` and six predicate conversions. These checks do not compile and execute every intrinsic on every target. For example, Whizzler skips SVE lowering on macOS.

### ARM64 assembly

Whizzler now assembles **3,606 more cases across 425 mnemonics** than v1.0.5. The [same pinned suite](bench/asm_conformance) went from **2,236 to 5,842 passing cases** out of 5,842 valid inputs. Each case tests an instruction with specific operands.

| ARM64 instruction family | Newly supported cases | Examples |
| --- | ---: | --- |
| Base instructions and branches | 1,904 | Shifted immediates, register offsets and local branch targets |
| NEON and FP16 | 797 | Multi-register loads and stores, lane moves and half-precision comparisons |
| Atomics | 410 | `ldaddal`, `ldsetal`, `lduminlb` |
| System registers and CCIDX | 335 | Reading `CCSIDR2_EL1` and writing `TCR2_EL1` |
| Selected SVE and SME instructions | 160 | `ptrue`, vector `add`, `smstart` and `zero` |

Against LLVM MC 23.1.2, **5,827** encodings matched byte for byte, **14** were equivalent, and **one** relocation matched. This suite checks assembly syntax and encoding for the listed inputs. Other ARM64 and x86-64 instructions and directives may still be unsupported.

### Faster generated code

Whizzler now uses SIMD for more byte scans, moves repeated work out of loops, and inlines small functions on frequently executed paths. On ARM64, it also removes redundant branches and combines more instructions after register allocation.

| Release workload | Cargo with LLVM | Whizzler | Speedup |
| --- | ---: | ---: | ---: |
| BFS maze solver | 110.58 ms | **60.38 ms** | **1.83×** |
| Levenshtein distance | 445.72 ms | **157.33 ms** | **2.83×** |

The [runtime benchmark](bench/runtime_arena.py) produced an identical maze trace and identical Levenshtein output with zero LLVM fallbacks. All **30,312** [assembly checks](bench/assembly) passed. Each of the seven SIMD kernels beat LLVM in **12 of 12** paired runs.

### Hot reload without losing app state

- On macOS and Linux, [`whizzler live --native`](docs/usage-and-store.md#native-development-with-whizzler-live---native) applies compatible changes to a running app. A failed build leaves the previous code active. Changes that require a restart, such as a new dependency, prompt you before restarting.
- Use [`--hot-file` or `--hot-crate`](docs/usage-and-store.md#in-process-hot-reload) to reload a file or local library. In the [shortcuts example](bench/workloads/live-shortcuts), change a key binding and see the new shortcut while the counter keeps running.
- For small marked functions, `whizzler live --hot` updated the [counter demo](bench/workloads/live-counter) in **37.38 ms** versus **575.17 ms** with a restart. The [live reload benchmark](bench/live_reload.py) timed 20 saves per mode through the first changed output and verified the process ID and counter stayed continuous during hot reload.

### Faster incremental builds

[`whizzler build` and `whizzler test --no-run`](docs/usage-and-store.md#fast-edits) can patch eligible development binaries in place. Whizzler can now include up to **4,096 helper functions** in one patch, up from 128. On Apple Silicon, more functions with panic cleanup qualify. On Windows x86-64, the patcher handles functions removed by the linker and reserves more space for changed code. Edits that fail verification trigger a regular rebuild.

In [15 paired edits](bench/edit_paths.py) to one function alongside 512 unchanged functions, the median build took **58.98 ms** with patching and **114.68 ms** with a regular incremental build. The patch itself took **1.76 ms**. Each run checked the resulting executable's output. This comparison used Rust 1.101.0 for both builds and synchronous edit tracking (`WHIZZLER_HOTEDIT_SYNC=1`).

All timings above are local medians on an Apple M4 Pro running macOS ARM64 at [`ebe3c25`](https://github.com/WhizzleWhizzle/whizzler/commit/ebe3c25823a0bb4fca92ee638a5f72ef8cd3fa3a).

## v1.0.5 · 26 December 2026

- **Top 3,000 crates.** All **5,798** host-compatible Debug and Release builds passed with **zero LLVM fallbacks**. Cold Debug builds were **1.41×** as fast as Cargo across 2,897 crates, saving 31.5 minutes. Release builds were **2.21×** as fast across 17 heavy crates. See the [Top 3,000 report](docs/benchmarks-top3000.md).
- **Native intrinsics.** Whizzler added full native lowering for non-SVE ARM64 and SSE through AVX2 x86-64 `stdarch` intrinsics.
