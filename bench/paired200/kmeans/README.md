# K-Means

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/kmeans.blood](src/kmeans.blood).

Lloyd iterations with six centers, retaining any temporarily empty center.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `kmeans` | **59.7 µs** | 66.4 µs | 60.9 µs |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Machine Learning**.

## Run with the suite runner

```sh
python3 bench/paired200 --case kmeans --trials 6
python3 bench/paired200 --case kmeans --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/kmeans/main.rs -o /tmp/kmeans_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/kmeans/main.rs -o /tmp/kmeans_llvm

# Blood
(cd bench/paired200/kmeans && blood build --release --opt 3 -o /tmp/kmeans_blood)

/tmp/kmeans_whizzler 17 1
/tmp/kmeans_llvm 17 1
/tmp/kmeans_blood 17 1
```
