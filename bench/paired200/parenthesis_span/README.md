# Parenthesis Span

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/parenthesis_span.blood](src/parenthesis_span.blood).

Longest balanced suffix ending at each position.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `parenthesis_span` | 115.4 µs | 116.3 µs | **80.0 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Text & Compression**.

## Run with the suite runner

```sh
python3 bench/paired200 --case parenthesis_span --trials 6
python3 bench/paired200 --case parenthesis_span --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/parenthesis_span/main.rs -o /tmp/parenthesis_span_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/parenthesis_span/main.rs -o /tmp/parenthesis_span_llvm

# Blood
(cd bench/paired200/parenthesis_span && blood build --release --opt 3 -o /tmp/parenthesis_span_blood)

/tmp/parenthesis_span_whizzler 17 1
/tmp/parenthesis_span_llvm 17 1
/tmp/parenthesis_span_blood 17 1
```
