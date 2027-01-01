# Mandelbulb

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/mandelbulb.blood](src/mandelbulb.blood).

Power-eight bulb. Triple angle doubling avoids platform-specific trig.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `mandelbulb` | 1,850.7 µs | 1,823.0 µs | **1,107.3 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Fractals**.

## Run with the suite runner

```sh
python3 bench/paired200 --case mandelbulb --trials 6
python3 bench/paired200 --case mandelbulb --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/mandelbulb/main.rs -o /tmp/mandelbulb_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/mandelbulb/main.rs -o /tmp/mandelbulb_llvm

# Blood
(cd bench/paired200/mandelbulb && blood build --release --opt 3 -o /tmp/mandelbulb_blood)

/tmp/mandelbulb_whizzler 17 1
/tmp/mandelbulb_llvm 17 1
/tmp/mandelbulb_blood 17 1
```
