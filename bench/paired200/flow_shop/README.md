# Flow Shop

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/flow_shop.blood](src/flow_shop.blood).

Johnson's rule for a two-machine flow shop.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `flow_shop` | 299.9 µs | 300.0 µs | **245.2 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Planning & Scheduling**.

## Run with the suite runner

```sh
python3 bench/paired200 --case flow_shop --trials 6
python3 bench/paired200 --case flow_shop --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/flow_shop/main.rs -o /tmp/flow_shop_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/flow_shop/main.rs -o /tmp/flow_shop_llvm

# Blood
(cd bench/paired200/flow_shop && blood build --release --opt 3 -o /tmp/flow_shop_blood)

/tmp/flow_shop_whizzler 17 1
/tmp/flow_shop_llvm 17 1
/tmp/flow_shop_blood 17 1
```
