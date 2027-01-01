# Verification & Correctness Suites

All upstream Rust correctness, self-hosting, differential-fuzzing, and conductor integration gates have been freshly verified against **Whizzler v2.0.0** release artifacts on the pinned `nightly-2026-11-13` toolchain (`rustc 1.102.0-nightly`, commit `8eb778d04094d3af4b26580cab327e0413eb1e02`) across **macOS ARM64 (`aarch64-apple-darwin`)** and **Windows x86-64 (`x86_64-pc-windows-msvc`)**.

---

## Current Whizzler v2.0.0 Verified Gates — macOS ARM64 (`aarch64-apple-darwin`)

> **Measured host:** Apple M1 Max (10 cores, 64 GB RAM), macOS 26.6.2 (`25G83`, `aarch64-apple-darwin`) · `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) · release `whizzler` (`2.0.0`), `librustc_codegen_whizzler_v2.dylib`, and `whizzlerd-v2` · `WHIZZLER_STRICT=1` (zero LLVM fallback permitted).

| Gate | Result | Details | Command |
|---|---|---|---|
| **Gate 1 — Rust stdlib (`core`, `alloc`, `std`)** | **7,029 / 7,029 (100.00%)** | 0 failed · 9 upstream ignored · 19-rlib Whizzler sysroot (`--release`, `panic=unwind`, `223 s`) | `bash tests/run_rustc_suite.sh --suite stdlib --jobs 12` |
| **Gate 2 — `rust-lang/rust` `tests/ui`** | **21,867 / 21,970 (99.53%)** | Upstream `compiletest` · **0 ICEs** · **0 crashes/signals** · **0 timeouts** · 103 failed (`40` expected-LLVM-only, `63` other incl. ~35 `StableCrateId` diffs) · 984 ignored (`1,133 s`) | `bash tests/run_rustc_suite.sh --suite ui --jobs 12` |
| **Gate 3 — Top-500 crates.io** | **497 / 497 (100.00%)** | **0 LLVM fallbacks** (`WHIZZLER_STRICT=1`, `WHIZZLER_LAZY_LIBS=0`) · 0 failed · 3 skipped (`stock-cargo-fails`) (`591.1 s`) | `python3 tests/run_top500.py --jobs 4` |
| **Gate 3+ — Top-3,000 crates.io (`main`, M4 Pro)** | **5,798 / 5,798 (100.00%)** | **0 LLVM fallbacks** (`WHIZZLER_STRICT=1`, Debug & Release across 3,000 crates · `261,549` artifacts audited via `nm -u` · **1.41×** Cold Debug, **2,891 / 2,897 · 99.8%** at `>= 1.00×`, [report](benchmarks-top3000.md)) | `python3 tests/run_top500.py --profiles debug,release --jobs 1` |
| **Gate 4 — Differential fuzzing** | **PASS (0 mismatches)** | `fuzz_10k` (10k programs), `wz-arm64` `fuzz_native`, `wz-ir` `interp_and_fuzz`, `wz-regalloc` `fuzz` | `cargo test --workspace --locked` |
| **Gate 5 — Compile `rustc` itself** | **PASS (5 / 5 · 0 MB `libLLVM`)** | `rustc-main` + `librustc_driver` + stage-1 `librustc_codegen_whizzler_v2.dylib` (`478.31 s`) · **`12.12 ms`** vs `19.34 ms` stock startup (**`1.60×`**) · `std` smoke test PASS | `bash tests/build_rustc.sh` |
| **Workspace test suite** | **1,118 / 1,118 passed** | 0 failed · 0 ignored across all workspace crates (`whizzler-conductor`, `whizzler-depot`, `wz-*`) | `cargo test --workspace --locked` |
| **Workspace clippy** | **PASS (0 warnings)** | All workspace crates and test targets with `-D warnings` (`rustc 1.97.1`) | `cargo clippy --workspace --all-targets --locked -- -D warnings` |
| **Nightly `wz-mir` suite** | **118 / 118 passed** | Lib, `whizzlerd-v2`, `e2e_native_arm64` (7/7), `e2e_rustc_interpreter`, daemon, loader, ABI & lowering regressions | `cargo +nightly-2026-11-13 test --manifest-path v2/crates/wz-mir/Cargo.toml --locked` |
| **Release `llvm_diff_gate`** | **2 / 2 passed** | `llvm_fuzz_parity` & `llvm_regression_parity` against release `librustc_codegen_whizzler_v2.dylib` | `WHIZZLER_BACKEND_PLUGIN=...\librustc_codegen_whizzler_v2.dylib cargo +nightly-2026-11-13 test -p whizzler-conductor --test llvm_diff_gate --locked` |
| **Release `fast_edit_gate`** | **3 / 3 passed** | Zero-Cargo Mach-O ARM64 fast-edit matches full builds, cold-incremental patch-link, and `--example` patching | `WHIZZLER_BACKEND_PLUGIN=...\librustc_codegen_whizzler_v2.dylib WHIZZLER_POOL_EXE=...\whizzlerd-v2 cargo +nightly-2026-11-13 test -p whizzler-conductor --test fast_edit_gate --locked` |
| **Live plugin + `whizzlerd-v2` `surface_gate`** | **55 / 55 passed** | Full CLI, depot restore, whole-tree replay, strict mode, `whizzlerd-v2` pool, and Mach-O ARM64 fast-edit / patch-link tests | `CARGO_TERM_COLOR=always WZ_GATE_PLUGIN=...\librustc_codegen_whizzler_v2.dylib WZ_GATE_TOOLCHAIN=nightly-2026-11-13 cargo test -p whizzler-conductor --test surface_gate --locked` |
| **Flagship CLI crates (`bench/crates.py`)** | **4 / 4 native (0 LLVM fallbacks)** | `serde_json` (51 crates, 12/12 bit-identical), `ripgrep 16.0.0` (46 crates, 8/8 bit-identical), `just 1.59.0` (109 crates), `bat v0.27.0` (295 crates) — 501 crates total, release + debug + replay ([current timings](benchmarks.md#flagship-cli-crates--macos-arm64-whizzler-v105-measured)) | `python3 bench/crates.py --projects serde_json ripgrep just bat` |
| **Mach-O ARM64 paired warm edits (`edit_paths.py`)** | **PASS (15 / 15 rounds + control)** | Zero-Cargo Mach-O ARM64 delta fast-patch route & executable output verified ([current timings](benchmarks.md#edits--replays)) | `python3 bench/edit_paths.py 15 --control` |
| **9-kernel assembly & output check** | **30,312 / 30,312 bit-identical** | Zero LLVM fallback · `SHA-256: 868983bc...` · `12/12` wins on all 7 vectorized kernels ([current timings](../bench/assembly/README.md)) | `python3 bench/assembly` |
| **Levenshtein end-to-end check** | **PASS (bit-identical)** | 7,656 word pairs (`times: 7656 / min_distance: 7`), zero LLVM fallback ([current timings](benchmarks.md#levenshtein-distance-bddickenlanguages-macos-arm64--windows-x86_64)) | `python3 bench/levenshtein.py 20` |
| **Release packager self-test** | **PASS** | Deterministic archive packaging and `SHA256SUMS.txt` verification | `python3 scripts/package_release.py --self-test` |

---

## Current Whizzler v2.0.0 Verified Gates — Windows x86-64 (`x86_64-pc-windows-msvc`)

> **Measured host:** Intel Core i5-13500 (14 physical / 20 logical cores, 63.8 GB RAM), Windows 11 Pro 10.0.26300 (`x86_64-pc-windows-msvc`, MSVC `14.44.35207`) · `nightly-2026-11-13` (`rustc 1.102.0-nightly 8eb778d04`, LLVM `23.1.5`) · release `whizzler.exe` (`2.0.0`), `rustc_codegen_whizzler_v2.dll`, and `whizzlerd-v2.exe` (verified at `516e40e`; 4 flagship crates & microbenchmarks at `5a1c4c4`).

| Gate | Result | Details | Command |
|---|---|---|---|
| **Workspace test suite** | **1,104 / 1,104 passed** | 0 failed · 0 ignored across all 59 targets / 11 workspace crates (`whizzler-conductor`, `whizzler-depot`, `wz-*`) | `cargo test --workspace --locked` |
| **Workspace clippy** | **PASS (0 warnings)** | All workspace crates and test targets with `-D warnings` | `cargo clippy --workspace --all-targets --locked -- -D warnings` |
| **Nightly `wz-mir` suite** | **132 / 132 passed** | 44 lib + 21 `whizzlerd-v2` + 67 integration tests (ABI, lowering, SIMD/SHA/AVX-512 parity, cross-crate LTO, `mono_cache_e2e`, Win64 SEH, interpreter, daemon, loader) | `rustup run nightly-2026-11-13 cargo test --manifest-path v2/crates/wz-mir/Cargo.toml --locked` |
| **Release `llvm_diff_gate`** | **2 / 2 passed** | `llvm_fuzz_parity` & `llvm_regression_parity` against release `rustc_codegen_whizzler_v2.dll` (`WHIZZLER_STRICT=1`, `35.92 s`) | `WHIZZLER_STRICT=1 WHIZZLER_BACKEND_PLUGIN=...\rustc_codegen_whizzler_v2.dll rustup run nightly-2026-11-13 cargo test -p whizzler-conductor --test llvm_diff_gate --locked` |
| **Release `fast_edit_gate`** | **3 / 3 passed** | Zero-Cargo PE64 fast-edit matches full builds, cold-incremental patch-link, and `--example` patching (`WHIZZLER_STRICT=1`, `13.73 s`) | `WHIZZLER_STRICT=1 WHIZZLER_BACKEND_PLUGIN=...\rustc_codegen_whizzler_v2.dll WHIZZLER_POOL_EXE=...\whizzlerd-v2.exe rustup run nightly-2026-11-13 cargo test -p whizzler-conductor --test fast_edit_gate --locked` |
| **Live plugin + `whizzlerd-v2` `surface_gate`** | **41 / 41 passed** | Full CLI, depot restore, whole-tree replay, strict mode, `whizzlerd-v2` pool, and all PE64 fast-edit / patch-link tests (`WHIZZLER_STRICT=1`, `27.91 s`, `CARGO_TERM_COLOR=always`) | `CARGO_TERM_COLOR=always WHIZZLER_STRICT=1 WZ_GATE_PLUGIN=...\rustc_codegen_whizzler_v2.dll WZ_GATE_TOOLCHAIN=nightly-2026-11-13 cargo test -p whizzler-conductor --test surface_gate --locked` |
| **CLI crates (`bench/crates.py`)** | **6 / 6 release native (0 LLVM fallbacks)** | `serde_json` (45 crates, 12/12 bit-identical), `ripgrep 16.0.0` (52 crates, 8/8 bit-identical), `just 1.59.0` (109 crates), `bat v0.27.0` (310 crates), `helix 25.07.1` (363 crates), `nushell 0.117.0` (776 crates) — 1,655 crates total; 4 flagship `2.16×` cold release / `1.26×` cold debug / `0.06–0.08 s` replays (`nushell` cold debug blocked on 1 `portable-atomic` numeric local label `2:`) | `python bench/crates.py --projects serde_json ripgrep just bat helix nushell` |
| **Bevy `v0.18.1` (`bench/bevy.py`)** | **PASS (440 crates)** | Cold debug `275.74 s` vs `333.01 s` Cargo (`1.21×`), warm depot replay `223.50 s` (`1.49×` vs cold), PE64 debug `164.8 MB` | `python bench/bevy.py --no-kache` |
| **PE64 paired warm edits (`edit_paths.py`)** | **PASS (15 / 15 rounds)** | Zero-Cargo PE64 delta median `118.4 ms` (`0.88 ms` diff, `1.00 ms` codegen, `36.0 ms` patch) vs `357.0 ms` regular (`3.01×`), route & executable output verified | `python bench/edit_paths.py 15` |
| **9-kernel assembly & output check** | **30,312 / 30,312 bit-identical** | Zero LLVM fallback · compile `90.69 ms` vs `130.53 ms` LLVM (`1.44×`) · `5,984 B` (`-35%`) · sweeps `12/12` wins on all 7 SIMD kernels (up to `-98.6%` on `wz_delimiters`, `-86.9%` on `wz_min_plus`) | `python bench/assembly` |
| **Levenshtein end-to-end check** | **PASS (bit-identical · `2.82×`)** | 7,656 word pairs (`times: 7656 / min_distance: 7`), zero LLVM fallback, median `266.7 ms` (min `251.8 ms`) vs `752.4 ms` Cargo | `python bench/levenshtein.py 20` |
| **Release packager self-test** | **PASS** | Deterministic archive packaging and `SHA256SUMS.txt` verification | `python -I scripts/package_release.py --self-test` |

---

## 1. Official Rust Standard Library (`core`, `alloc`, `std`) — Whizzler v2.0.0 Measured (macOS ARM64)

Builds a complete 19-rlib sysroot (`core`, `alloc`, `std` patched to `crate-type = ["rlib"]`, `panic = "unwind"`, `--release`) directly from the toolchain's installed `rust-src` component with `-Zcodegen-backend=librustc_codegen_whizzler_v2.{dylib,so}` and `WHIZZLER_STRICT=1`, then compiles and executes every upstream stdlib test harness and benchmark harness in test mode against that Whizzler sysroot.

| Suite | Passed | Failed | Ignored | Pass Rate | Time (v2.0.0 M1 Max) |
|---|---:|---:|---:|---:|---:|
| `libcore` (`coretests` + `corebenches`) | 3,484 | 0 | 2 | **100.00%** | 43 s |
| `liballoc` (`alloctests` lib + tests + `allocbenches`) | 2,584 | 0 | 0 | **100.00%** | 27 s |
| `libstd` (unit + integration + `pipe_subprocess` + `stdbenches`) | 961 | 0 | 7 | **100.00%** | 96 s |
| **Total** | **7,029** | **0** | **9** | **100.00%** | **223 s** *(incl. 54 s sysroot)* |

```bash
# Run all three stdlib suites (macOS ARM64 or Linux x86_64)
tests/run_rustc_suite.sh --suite stdlib --summary-md target/stdlib-summary.md
```

---

## 2. Top-500 crates.io (Zero LLVM Fallbacks) — Whizzler v2.0.0 Measured (macOS ARM64)

Compiles the pinned top-500 most-downloaded crates from [`tests/top500_crates.json`](../tests/top500_crates.json) in `--release` mode through `whizzler` with **`WHIZZLER_STRICT=1`** (strictly refusing any fallback to LLVM) and `WHIZZLER_LAZY_LIBS=0` (forcing full eager native codegen), sharing one isolated `WHIZZLER_HOME` depot.

- **Passed:** `497 / 497` host-compatible crates (**100.00%**)
- **LLVM fallbacks:** `0`
- **Failed:** `0`
- **Skipped:** `3` (`derive_more@2.1.1`, `bincode@3.0.0`, `tiny-keccak@2.0.2` — each intentionally emits `compile_error!` with default features on stock `cargo build --release`)
- **Wall time:** `591.1 s` (`--jobs 4`, Apple M1 Max)

```bash
# Run full top-500 zero-fallback suite
python3 tests/run_top500.py --jobs 4 --summary-md target/top500-summary.md

# Refresh pinned crates.io manifest
python3 tests/run_top500.py --refresh-list --limit 20
```

---

## 3. Official `rustc` UI Suite (`rust-lang/rust` `tests/ui`) — Whizzler v2.0.0 Measured (macOS ARM64)

Shallow-clones `rust-lang/rust` at the exact pinned nightly commit (`8eb778d04`), builds upstream `compiletest` and `librust_test_helpers.a`, compiles a lightweight C timeout runner (so macOS System Integrity Protection does not strip `DYLD_LIBRARY_PATH` from `/bin/sh`), and runs `tests/ui` with `--override-codegen-backend=librustc_codegen_whizzler_v2.{dylib,so}` and `WHIZZLER_STRICT=1`.

- **Executed:** `21,970` (`984` ignored on `aarch64-apple-darwin`)
- **Passed:** `21,867` (**99.53%** of executed tests, clearing the `>= 99.50%` GA bar)
- **Failed:** `103` (**0 ICEs**, **0 crashes/signals**, **0 timeouts**)
  - `40` expected LLVM-only (`equal-pointers-unequal`, `instrument-coverage`, `-Cllvm-args`, `darwin-objc`, scalable vectors, `remark-flag-functionality`)
  - `63` remaining (`~35` out-of-tree `-Zcodegen-backend` `StableCrateId` stderr/stdout hash diffs + `28` C-variadic definitions / `global_asm` / `f128` / `asm_goto` / linker-plugin-LTO items)
- **Wall time:** `1,133 s` (`--jobs 12`, Apple M1 Max)

```bash
# Run full upstream tests/ui suite (reuses checkout if already cloned)
tests/run_rustc_suite.sh --suite ui --rust-checkout /tmp/whizzler-rust-checkout --allow-ui-failures

# Run a targeted subdirectory (e.g. eii/)
tests/run_rustc_suite.sh --suite ui --ui-filter eii/ --rust-checkout /tmp/whizzler-rust-checkout
```

---

## 4. Compiling `rustc` Itself (0 MB `libLLVM`) — Whizzler v2.0.0 Measured (macOS ARM64)

Compiles `compiler/rustc` (`rustc-main` + `librustc_driver`) in `--release --no-default-features` mode with Whizzler v2.0.0 (`WHIZZLER_STRICT=1`), builds a matching stage-1 `librustc_codegen_whizzler_v2.{dylib,so}` against the new 0-MB-LLVM sysroot, and verifies five gates:

| Metric | Stock `rustc` (LLVM 23.1.5) | Whizzler v2.0.0 `rustc` (M1 Max) | Delta |
|---|---:|---:|---:|
| **Cold build & link** | — | **`478.31 s`** | 0 fallbacks (`WHIZZLER_STRICT=1`) |
| **Binary + driver size** | `221.09 MB` (`rustc` + `librustc_driver` + `libLLVM`) | `233.36 MB` (`rustc` `0.05 MB` + `librustc_driver` `233.31 MB`; stage-1 plugin `26.25 MB`) | `+5.5%` *(0 MB `libLLVM`)* |
| **`libLLVM` linked** | `137.02 MB` | **`0 MB`** | Verified via `otool -L` + sysroot scan |
| **Startup (`rustc --version`, median of 20)** | `19.34 ms` | **`12.12 ms`** | **`1.60×` faster** |
| **Compile + run `std` smoke test** | — | **PASS** | `BTreeMap`, `Vec`, recursion, formatting |

```bash
# Build and verify 0-MB-LLVM rustc (macOS ARM64 or Linux x86_64)
tests/build_rustc.sh --rust-checkout /tmp/whizzler-rust-checkout --summary-md target/rustc-selfhost.md
```
