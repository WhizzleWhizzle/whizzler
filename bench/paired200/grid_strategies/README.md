# Grid Strategies

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/grid_strategies.blood](src/grid_strategies.blood).

Parallel independent inventory strategies on a single shared price path.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `grid_strategies` | 277.7 µs | 296.4 µs | **264.2 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Markets & Backtesting**.

## Run with the suite runner

```sh
python3 bench/paired200 --case grid_strategies --trials 6
python3 bench/paired200 --case grid_strategies --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/grid_strategies/main.rs -o /tmp/grid_strategies_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/grid_strategies/main.rs -o /tmp/grid_strategies_llvm

# Blood
(cd bench/paired200/grid_strategies && blood build --release --opt 3 -o /tmp/grid_strategies_blood)

/tmp/grid_strategies_whizzler 17 1
/tmp/grid_strategies_llvm 17 1
/tmp/grid_strategies_blood 17 1
```
