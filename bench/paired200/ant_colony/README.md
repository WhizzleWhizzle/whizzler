# Ant Colony

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/ant_colony.blood](src/ant_colony.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `ant_colony` | 857.5 µs | 870.1 µs | **699.4 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Swarms & Cellular Automata**.

## Run with the suite runner

```sh
python3 bench/paired200 --case ant_colony --trials 6
python3 bench/paired200 --case ant_colony --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/ant_colony/main.rs -o /tmp/ant_colony_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/ant_colony/main.rs -o /tmp/ant_colony_llvm

# Blood
(cd bench/paired200/ant_colony && blood build --release --opt 3 -o /tmp/ant_colony_blood)

/tmp/ant_colony_whizzler 17 1
/tmp/ant_colony_llvm 17 1
/tmp/ant_colony_blood 17 1
```
