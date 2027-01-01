# Naive Bayes

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/naive_bayes.blood](src/naive_bayes.blood).

Bernoulli naive Bayes with Laplace smoothing.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `naive_bayes` | 58.1 µs | 93.5 µs | **33.4 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Machine Learning**.

## Run with the suite runner

```sh
python3 bench/paired200 --case naive_bayes --trials 6
python3 bench/paired200 --case naive_bayes --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/naive_bayes/main.rs -o /tmp/naive_bayes_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/naive_bayes/main.rs -o /tmp/naive_bayes_llvm

# Blood
(cd bench/paired200/naive_bayes && blood build --release --opt 3 -o /tmp/naive_bayes_blood)

/tmp/naive_bayes_whizzler 17 1
/tmp/naive_bayes_llvm 17 1
/tmp/naive_bayes_blood 17 1
```
