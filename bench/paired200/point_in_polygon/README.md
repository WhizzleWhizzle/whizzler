# Point In Polygon

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/point_in_polygon.blood](src/point_in_polygon.blood).

Even-odd containment in a star-shaped polygon.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `point_in_polygon` | 125.0 µs | 90.8 µs | **49.7 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Computational Geometry**.

## Run with the suite runner

```sh
python3 bench/paired200 --case point_in_polygon --trials 6
python3 bench/paired200 --case point_in_polygon --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/point_in_polygon/main.rs -o /tmp/point_in_polygon_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/point_in_polygon/main.rs -o /tmp/point_in_polygon_llvm

# Blood
(cd bench/paired200/point_in_polygon && blood build --release --opt 3 -o /tmp/point_in_polygon_blood)

/tmp/point_in_polygon_whizzler 17 1
/tmp/point_in_polygon_llvm 17 1
/tmp/point_in_polygon_blood 17 1
```
