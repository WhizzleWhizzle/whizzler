# Seam Carving

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/seam_carving.blood](src/seam_carving.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `seam_carving` | 645.5 µs | 1,322.1 µs | **566.6 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Image Processing & Terrain**.

## Run with the suite runner

```sh
python3 bench/paired200 --case seam_carving --trials 6
python3 bench/paired200 --case seam_carving --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/seam_carving/main.rs -o /tmp/seam_carving_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/seam_carving/main.rs -o /tmp/seam_carving_llvm

# Blood
(cd bench/paired200/seam_carving && blood build --release --opt 3 -o /tmp/seam_carving_blood)

/tmp/seam_carving_whizzler 17 1
/tmp/seam_carving_llvm 17 1
/tmp/seam_carving_blood 17 1
```
