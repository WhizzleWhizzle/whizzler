# Aho Corasick

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/aho_corasick.blood](src/aho_corasick.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `aho_corasick` | 325.6 µs | 353.3 µs | **172.0 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Sequences & Dynamic Programming**.

## Run with the suite runner

```sh
python3 bench/paired200 --case aho_corasick --trials 6
python3 bench/paired200 --case aho_corasick --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/aho_corasick/main.rs -o /tmp/aho_corasick_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/aho_corasick/main.rs -o /tmp/aho_corasick_llvm

# Blood
(cd bench/paired200/aho_corasick && blood build --release --opt 3 -o /tmp/aho_corasick_blood)

/tmp/aho_corasick_whizzler 17 1
/tmp/aho_corasick_llvm 17 1
/tmp/aho_corasick_blood 17 1
```
