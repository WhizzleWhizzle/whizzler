# Thomas

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/thomas.blood](src/thomas.blood).

Thomas elimination with diagonal dominance and variable off-diagonals.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `thomas` | 146.2 µs | 138.8 µs | **94.1 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Numerical Methods**.

## Run with the suite runner

```sh
python3 bench/paired200 --case thomas --trials 6
python3 bench/paired200 --case thomas --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/thomas/main.rs -o /tmp/thomas_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/thomas/main.rs -o /tmp/thomas_llvm

# Blood
(cd bench/paired200/thomas && blood build --release --opt 3 -o /tmp/thomas_blood)

/tmp/thomas_whizzler 17 1
/tmp/thomas_llvm 17 1
/tmp/thomas_blood 17 1
```
