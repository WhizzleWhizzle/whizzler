# Marching Cubes

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/marching_cubes.blood](src/marching_cubes.blood).

March a sphere. Link crossings on the six cube faces, then triangulate each contour as a fan. A separable quadratic has no checkerboard faces.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `marching_cubes` | 130.1 µs | 123.4 µs | **116.2 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Graphics & Geometry**.

## Run with the suite runner

```sh
python3 bench/paired200 --case marching_cubes --trials 6
python3 bench/paired200 --case marching_cubes --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/marching_cubes/main.rs -o /tmp/marching_cubes_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/marching_cubes/main.rs -o /tmp/marching_cubes_llvm

# Blood
(cd bench/paired200/marching_cubes && blood build --release --opt 3 -o /tmp/marching_cubes_blood)

/tmp/marching_cubes_whizzler 17 1
/tmp/marching_cubes_llvm 17 1
/tmp/marching_cubes_blood 17 1
```
