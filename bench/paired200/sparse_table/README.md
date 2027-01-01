# Sparse Table

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/sparse_table.blood](src/sparse_table.blood).

Static range maxima via two overlapping blocks of equal power-of-two width.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `sparse_table` | 201.3 µs | 198.7 µs | **157.8 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Data Structures**.

## Run with the suite runner

```sh
python3 bench/paired200 --case sparse_table --trials 6
python3 bench/paired200 --case sparse_table --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/sparse_table/main.rs -o /tmp/sparse_table_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/sparse_table/main.rs -o /tmp/sparse_table_llvm

# Blood
(cd bench/paired200/sparse_table && blood build --release --opt 3 -o /tmp/sparse_table_blood)

/tmp/sparse_table_whizzler 17 1
/tmp/sparse_table_llvm 17 1
/tmp/sparse_table_blood 17 1
```
