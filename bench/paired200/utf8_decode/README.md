# UTF-8 Decode

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/utf8_decode.blood](src/utf8_decode.blood).

Decode a stream with malformed sequences, consuming one byte on an error.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `utf8_decode` | 212.4 µs | 216.1 µs | **185.5 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Text & Compression**.

## Run with the suite runner

```sh
python3 bench/paired200 --case utf8_decode --trials 6
python3 bench/paired200 --case utf8_decode --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/utf8_decode/main.rs -o /tmp/utf8_decode_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/utf8_decode/main.rs -o /tmp/utf8_decode_llvm

# Blood
(cd bench/paired200/utf8_decode && blood build --release --opt 3 -o /tmp/utf8_decode_blood)

/tmp/utf8_decode_whizzler 17 1
/tmp/utf8_decode_llvm 17 1
/tmp/utf8_decode_blood 17 1
```
