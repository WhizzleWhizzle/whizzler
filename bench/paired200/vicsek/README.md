# Vicsek

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/vicsek.blood](src/vicsek.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `vicsek` | 201.6 µs | 194.9 µs | **180.5 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Swarms & Cellular Automata**.

## Run with the suite runner

```sh
python3 bench/paired200 --case vicsek --trials 6
python3 bench/paired200 --case vicsek --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/vicsek/main.rs -o /tmp/vicsek_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/vicsek/main.rs -o /tmp/vicsek_llvm

# Blood
(cd bench/paired200/vicsek && blood build --release --opt 3 -o /tmp/vicsek_blood)

/tmp/vicsek_whizzler 17 1
/tmp/vicsek_llvm 17 1
/tmp/vicsek_blood 17 1
```
