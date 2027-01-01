# Recursive Maze

Standalone Rust and Blood benchmark comparing [main.rs](main.rs) (compiled with stock LLVM and Whizzler) against the equivalent Blood program in [src/recursive_maze.blood](src/recursive_maze.blood).

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| `recursive_maze` | 28.2 µs | 29.7 µs | **25.8 µs** |

Single-threaded median time per call on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154`, 2027-01-01). Category: **Recursion & Search**.

## Run with the suite runner

```sh
python3 bench/paired200 --case recursive_maze --trials 6
python3 bench/paired200 --case recursive_maze --seed 1 17 42 --repeat 8 --trials 6
```

## Build and run standalone

Both programs accept `[seed] [repeat]` (`17 1` by default) and print `<checksum> <elapsed_ns>`:

```sh
# Rust + Whizzler (strict, no LLVM fallback)
RUSTC_BOOTSTRAP=1 WHIZZLER_STRICT=1 WHIZZLER_FALLBACK=forbid \
  rustc --edition=2024 -Copt-level=3 \
  -Zcodegen-backend="$HOME/.whizzler/backend/librustc_codegen_whizzler_v2.dylib" \
  bench/paired200/recursive_maze/main.rs -o /tmp/recursive_maze_whizzler

# Rust + LLVM
rustc --edition=2024 -Copt-level=3 bench/paired200/recursive_maze/main.rs -o /tmp/recursive_maze_llvm

# Blood
(cd bench/paired200/recursive_maze && blood build --release --opt 3 -o /tmp/recursive_maze_blood)

/tmp/recursive_maze_whizzler 17 1
/tmp/recursive_maze_llvm 17 1
/tmp/recursive_maze_blood 17 1
```
