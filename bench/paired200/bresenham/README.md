# Bresenham

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/bresenham.blood](src/bresenham.blood).

Bresenham rasterization in every octant, counting overdraw.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `bresenham` | 300.2 µs | 362.4 µs | **277.1 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Computational Geometry**.

## Run with the suite runner

```sh
python3 bench/paired200 --case bresenham --trials 6
python3 bench/paired200 --case bresenham --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/bresenham/main.rs -o /tmp/bresenham_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/bresenham/main.rs -o /tmp/bresenham_llvm

# Blood
(cd bench/paired200/bresenham && blood build --release --opt 3 -o /tmp/bresenham_blood)

/tmp/bresenham_whizzler 17 1
/tmp/bresenham_llvm 17 1
/tmp/bresenham_blood 17 1
```
