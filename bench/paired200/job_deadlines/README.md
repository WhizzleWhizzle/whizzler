# Job Deadlines

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/job_deadlines.blood](src/job_deadlines.blood).

Unit-duration jobs ordered by descending profit. Fill each latest available slot.

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `job_deadlines` | 162.1 µs | 173.7 µs | **64.0 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Planning & Scheduling**.

## Run with the suite runner

```sh
python3 bench/paired200 --case job_deadlines --trials 6
python3 bench/paired200 --case job_deadlines --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/job_deadlines/main.rs -o /tmp/job_deadlines_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/job_deadlines/main.rs -o /tmp/job_deadlines_llvm

# Blood
(cd bench/paired200/job_deadlines && blood build --release --opt 3 -o /tmp/job_deadlines_blood)

/tmp/job_deadlines_whizzler 17 1
/tmp/job_deadlines_llvm 17 1
/tmp/job_deadlines_blood 17 1
```
