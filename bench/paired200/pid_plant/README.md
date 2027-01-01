# PID Plant

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/pid_plant.blood](src/pid_plant.blood).

Saturating PID controller on a second-order plant.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `pid_plant` | **101.8 µs** | 122.7 µs | 102.2 µs |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Simulation & Control**.

## Run with the suite runner

```sh
python3 bench/paired200 --case pid_plant --trials 6
python3 bench/paired200 --case pid_plant --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/pid_plant/main.rs -o /tmp/pid_plant_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/pid_plant/main.rs -o /tmp/pid_plant_llvm

# Blood
(cd bench/paired200/pid_plant && blood build --release --opt 3 -o /tmp/pid_plant_blood)

/tmp/pid_plant_whizzler 17 1
/tmp/pid_plant_llvm 17 1
/tmp/pid_plant_blood 17 1
```
