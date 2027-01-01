# Lattice Boltzmann

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/lattice_boltzmann.blood](src/lattice_boltzmann.blood).

D2Q9 lattice with relaxation time one and periodic boundaries.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `lattice_boltzmann` | 288.9 µs | 289.8 µs | **249.0 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Physics**.

## Run with the suite runner

```sh
python3 bench/paired200 --case lattice_boltzmann --trials 6
python3 bench/paired200 --case lattice_boltzmann --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/lattice_boltzmann/main.rs -o /tmp/lattice_boltzmann_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/lattice_boltzmann/main.rs -o /tmp/lattice_boltzmann_llvm

# Blood
(cd bench/paired200/lattice_boltzmann && blood build --release --opt 3 -o /tmp/lattice_boltzmann_blood)

/tmp/lattice_boltzmann_whizzler 17 1
/tmp/lattice_boltzmann_llvm 17 1
/tmp/lattice_boltzmann_blood 17 1
```
