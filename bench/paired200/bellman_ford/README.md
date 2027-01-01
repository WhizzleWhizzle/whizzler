# Bellman Ford

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/bellman_ford.blood](src/bellman_ford.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `bellman_ford` | 43.5 µs | 52.5 µs | **30.6 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Graphs**.

## Run with the suite runner

```sh
python3 bench/paired200 --case bellman_ford --trials 6
python3 bench/paired200 --case bellman_ford --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/bellman_ford/main.rs -o /tmp/bellman_ford_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/bellman_ford/main.rs -o /tmp/bellman_ford_llvm

# Blood
(cd bench/paired200/bellman_ford && blood build --release --opt 3 -o /tmp/bellman_ford_blood)

/tmp/bellman_ford_whizzler 17 1
/tmp/bellman_ford_llvm 17 1
/tmp/bellman_ford_blood 17 1
```
