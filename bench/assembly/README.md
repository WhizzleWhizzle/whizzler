# Assembly benchmark

Use the same Rust input to compare compile time, execution time and the machine code in the executable. The driver calls nine named functions, including byte search, byte counting, hashing and a minimum-distance calculation. To inspect a whole program, [index an existing executable](#existing-executables).

> **Current v2 backend note:** Standard LLVM-vs-Whizzler comparison mode (`python3 bench/assembly`) runs end-to-end on `wz-mir` (compile timing, 30,312 output checks, disassembly, and paired kernel runtimes), skipping the optional per-pass breakdown when no pass timings are emitted. Legacy v1 per-pass flags (`WHIZZLER_OPT_TIME`, `WHIZZLER_VERIFY_EACH_PASS`, `WHIZZLER_PRINT_AFTER`, `WHIZZLER_PRINT_FUNC`, `WHIZZLER_OPT_DISABLE`) are not yet wired in `wz-mir`, so `--without`, `--trace-pass`, and per-pass optimizer tables remain pending v2 hooks. `--binary` inspection and unit tests (`python3 -m unittest discover -s bench/assembly`) also work standalone.

## Apple M4 Pro · 2026-12-31 working tree

Whizzler compiled the assembly suite in **46.16 ms** versus **63.31 ms** for LLVM (1.37×). All **30,312/30,312** output checks passed. Each of the seven SIMD kernels won **12/12** pairs.

| Kernel | LLVM (ns) | Whizzler (ns) | Time change |
| --- | ---: | ---: | ---: |
| `wz_bit_distance` | 1019.5 | 772.1 | -24.3% |
| `wz_sum` | 3033.5 | 707.8 | -76.7% |
| `wz_count` | 7566.5 | 516.9 | -93.2% |
| `wz_digits` | 8167.0 | 746.0 | -90.9% |
| `wz_find` | 15563.0 | 541.8 | -96.5% |
| `wz_delimiters` | 20595.8 | 1471.9 | -92.9% |
| `wz_min_plus` | 49214.2 | 6650.3 | -86.5% |

## Run the suite

From the repository root, use the [source build toolchain](../../README.md#quick-start). The benchmark needs Python 3.9 or newer, the pinned Rust nightly with `rustc-dev` and `llvm-tools`, and a C compiler for optional sampling. It loads the release backend directly. No Whizzler installation or daemon is needed.

```sh
cargo +nightly-2026-11-13 build --manifest-path v2/crates/wz-mir/Cargo.toml --release --locked
python3 bench/assembly
```

The command prints a report and writes it to a fresh `bench/out/assembly-*/report.md`. Click any timing to open its assembly listing. The rows are sorted by extra time per call. Start with a slow function that matters to an actual workload.

## Compare one compiler change

Save the backend **before** editing. The example uses macOS. On Linux the library ends in `.so`.

```sh
mkdir -p bench/out
cp v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.dylib bench/out/before.dylib
# Edit one compiler function, then rebuild the plugin.
cargo +nightly-2026-11-13 build --manifest-path v2/crates/wz-mir/Cargo.toml --release --locked
python3 bench/assembly --baseline bench/out/before.dylib --trace-pass loop_vectorize wz_delimiters
```

The three columns are LLVM (stock Rust), before (the saved backend), and Whizzler (the current backend). Omitting `--baseline` compares Whizzler to LLVM. To see the effect of one optimizer pass, compare the current backend to itself with that pass disabled in the candidate.

```sh
python3 bench/assembly --without loop_vectorize wz_count wz_digits wz_delimiters
python3 bench/assembly --size 8388611 --mib 128 --runs 18 wz_count
```

- `--trace-pass NAME` saves the compiler's intermediate code after that pass in `trace.ir`. Select one function to narrow the trace.
- `--size` sets the input length in bytes. `--mib` sets the approximate input volume in mebibytes per function per run. The default is 512 calls on 65,536 bytes each.
- `--runs` and `--compile-runs` default to 12 and 6. Use multiples of six to balance all three build orders. `--sample-ms 0` turns off the separate profiling step and removes the C compiler requirement.
- `--backend PATH` selects a candidate backend. `--out DIR` selects a **new** result directory. Each run preserves its own files.

## Read the evidence

1. **Correctness.** Each build must return the same individual answers as LLVM on empty, unaligned, boundary, repeated and randomized inputs. The driver also checks the timed result and accumulated checksum. The compiler verifies its intermediate code in a separate build. A mismatch stops the run.
2. **Compile time.** Each sample times one invocation of `rustc` on the full kernel library, even when only one function is timed. Builds use optimization level 3, one code generation unit, abort on panic and no link-time optimization. The driver, profiling, pass logging, and linking are outside that interval. Cargo, caches, dependency builds and edit latency need separate measurements.
3. **Execution.** The same stock compiler builds the driver for all backends. The driver generates the input before timing, uses a function call that cannot be inlined across the library boundary, and consumes every result. One untimed warm-up per variant precedes the recorded rounds. Times are per call, including call and checksum overhead. Compare paired wins and raw times before trusting a small percentage.
4. **Assembly.** `instructions.s` preserves the linked disassembly. `objects.s` shows the original object code. If the offsets, widths and operations match through the object's final return, the report counts extra zero fill and no-operation instructions separately as `link_padding_bytes`. Per-function `.s` listings include offsets, encodings and samples. The `.diff` files compare operations and operands after removing resolved link addresses. Instruction counts describe code present in the binary. Branch frequency and latency require measurements. Padding already in the object and embedded data can affect byte totals.
5. **Samples.** The driver records the interrupted instruction in a separate, single-threaded run using a process CPU timer. macOS and Linux on AArch64 and x86-64 have context readers. The operating system can deliver fewer samples than requested. A wait can be attributed to a later instruction. These counts are approximate locations, never exact cycle costs.
6. **Optimizer work (legacy flags pending v2 hookup).** `compiler.log` and `results.json` parse pass timings from the legacy `WHIZZLER_OPT_TIME` / `WHIZZLER_VERIFY_EACH_PASS` / `WHIZZLER_PRINT_AFTER` / `WHIZZLER_PRINT_FUNC` / `WHIZZLER_OPT_DISABLE` format, which `wz-mir` does not currently emit or honor. Times summed over threads can exceed elapsed time; an unchanged pass may still be necessary.

## Existing executables

```sh
python3 bench/assembly --binary target/release/whizzler
python3 bench/assembly --binary /path/to/rg --baseline /path/to/previous-rg --profile /path/to/rg.sample
```

This mode only reads the binary. It writes `symbols.csv` (size, branches, calls and unknown rows per symbol), `opcodes.csv` (counts by instruction name), `instructions.s` and a `binary.json` fingerprint. Use an unstripped binary for useful names. Inlining can fold a function into a caller.

With `--binary`, `--baseline` takes the previous executable. Open `changes.csv` to see the two addresses, decoded instruction counts, byte sizes and current samples for each function. The comparison uses normalized assembly text and byte length. It flags nonunique names as ambiguous. A moved symbol may still show changes if a reference to its address has no label. Inspect the raw listings before attributing a difference to an optimizer pass.

The optional `--profile` accepts a macOS `sample` report for that exact build. Collect it during an active workload, for example with `/usr/bin/sample "$pid" 2 1 -file rg.sample`. The benchmark checks the binary's unique identifier and uses only the collapsed top-of-stack counts that macOS reports. It saves `hot.csv` and assembly files for unambiguous matched symbols. External libraries and ambiguous symbols stay visible in the table. A collapsed count covers a whole function, so it is never assigned to one instruction.

## Add coverage

Add an externally named, non-inlined function in [kernels.rs](kernels.rs) with the existing signature and register it in `CASES` in [driver.rs](driver.rs). Keep data generation out of the timed loop. Add a compiler regression test for any new transformation and verify its effect on an end-to-end workload.

```sh
python3 -m unittest discover -s bench/assembly
cargo test --locked --release -p wz-opt --lib
cargo +nightly-2026-11-13 test --locked --release -p whizzler-conductor --test llvm_diff_gate
```
