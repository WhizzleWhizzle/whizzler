# Binary Search

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/binary_search.blood](src/binary_search.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `binary_search` | 73.5 µs | 80.0 µs | **56.3 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Sorting & Selection**.

## Run with the suite runner

```sh
python3 bench/paired200 --case binary_search --trials 6
python3 bench/paired200 --case binary_search --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/binary_search/main.rs -o /tmp/binary_search_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/binary_search/main.rs -o /tmp/binary_search_llvm

# Blood
(cd bench/paired200/binary_search && blood build --release --opt 3 -o /tmp/binary_search_blood)

/tmp/binary_search_whizzler 17 1
/tmp/binary_search_llvm 17 1
/tmp/binary_search_blood 17 1
```
