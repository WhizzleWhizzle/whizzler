# Counting Sort

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/counting_sort.blood](src/counting_sort.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `counting_sort` | 141.0 µs | 143.9 µs | **115.4 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Sorting & Selection**.

## Run with the suite runner

```sh
python3 bench/paired200 --case counting_sort --trials 6
python3 bench/paired200 --case counting_sort --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/counting_sort/main.rs -o /tmp/counting_sort_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/counting_sort/main.rs -o /tmp/counting_sort_llvm

# Blood
(cd bench/paired200/counting_sort && blood build --release --opt 3 -o /tmp/counting_sort_blood)

/tmp/counting_sort_whizzler 17 1
/tmp/counting_sort_llvm 17 1
/tmp/counting_sort_blood 17 1
```
