# Closest Pair

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/closest_pair.blood](src/closest_pair.blood).

Closest pair under squared Euclidean distance, retaining the first tie.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `closest_pair` | **50.1 µs** | 109.4 µs | 51.1 µs |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Computational Geometry**.

## Run with the suite runner

```sh
python3 bench/paired200 --case closest_pair --trials 6
python3 bench/paired200 --case closest_pair --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/closest_pair/main.rs -o /tmp/closest_pair_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/closest_pair/main.rs -o /tmp/closest_pair_llvm

# Blood
(cd bench/paired200/closest_pair && blood build --release --opt 3 -o /tmp/closest_pair_blood)

/tmp/closest_pair_whizzler 17 1
/tmp/closest_pair_llvm 17 1
/tmp/closest_pair_blood 17 1
```
