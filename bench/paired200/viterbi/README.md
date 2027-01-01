# Viterbi

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/viterbi.blood](src/viterbi.blood).

Maximum-score hidden-state path with traceback and integer log scores.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `viterbi` | 109.0 µs | 124.0 µs | **100.6 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Machine Learning**.

## Run with the suite runner

```sh
python3 bench/paired200 --case viterbi --trials 6
python3 bench/paired200 --case viterbi --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/viterbi/main.rs -o /tmp/viterbi_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/viterbi/main.rs -o /tmp/viterbi_llvm

# Blood
(cd bench/paired200/viterbi && blood build --release --opt 3 -o /tmp/viterbi_blood)

/tmp/viterbi_whizzler 17 1
/tmp/viterbi_llvm 17 1
/tmp/viterbi_blood 17 1
```
