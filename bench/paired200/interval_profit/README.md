# Interval Profit

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/interval_profit.blood](src/interval_profit.blood).

Jobs arrive in nondecreasing finish order. Locate the last compatible job.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `interval_profit` | 256.3 µs | 214.1 µs | **212.1 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Planning & Scheduling**.

## Run with the suite runner

```sh
python3 bench/paired200 --case interval_profit --trials 6
python3 bench/paired200 --case interval_profit --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/interval_profit/main.rs -o /tmp/interval_profit_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/interval_profit/main.rs -o /tmp/interval_profit_llvm

# Blood
(cd bench/paired200/interval_profit && blood build --release --opt 3 -o /tmp/interval_profit_blood)

/tmp/interval_profit_whizzler 17 1
/tmp/interval_profit_llvm 17 1
/tmp/interval_profit_blood 17 1
```
