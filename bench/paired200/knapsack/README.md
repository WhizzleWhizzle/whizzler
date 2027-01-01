# Knapsack

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/knapsack.blood](src/knapsack.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `knapsack` | 162.3 µs | 262.0 µs | **63.1 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Sequences & Dynamic Programming**.

## Run with the suite runner

```sh
python3 bench/paired200 --case knapsack --trials 6
python3 bench/paired200 --case knapsack --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/knapsack/main.rs -o /tmp/knapsack_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/knapsack/main.rs -o /tmp/knapsack_llvm

# Blood
(cd bench/paired200/knapsack && blood build --release --opt 3 -o /tmp/knapsack_blood)

/tmp/knapsack_whizzler 17 1
/tmp/knapsack_llvm 17 1
/tmp/knapsack_blood 17 1
```
