# BFS Maze Race — Whizzler · Rattle · Blood · Forge · Cargo

A social-media-ready 3D 5-board maze solver race in Three.js comparing five real compiled Linux x86-64 native binaries running the **exact same BFS algorithm** on pinned core 0 (`taskset -c 0`) inside `rust:bookworm`:

- **Whizzler v2** (`x86_64-unknown-linux-musl`, `WHIZZLER_STRICT=1`)
- **Rattle** (`x86_64-linux` static-pie ELF)
- **Blood `0.0.20`** (`linux-x64`, `--release --opt 3`)
- **Forge `v0.2.3`** (`x86_64-unknown-linux-musl`, `FORGE_NO_LLVM_FALLBACK=1`)
- **Cargo (LLVM)** (`x86_64-unknown-linux-musl`, `--release`)

All five binaries verify **5/5 SHA-256 identical exploration traces and shortest paths** before interleaved timing runs.

## Quick Start

```sh
node scripts/serve.mjs
# Open http://127.0.0.1:4388
```

- `Space` Play/Pause · `R` Restart · `H` Hide controls · `1`/`2`/`3` switch `21×21` / `31×31` / `51×51`
- URL flags: `?preset=31x31&aspect=9:16&clean=1`

## Re-run Benchmarks

```sh
python3 scripts/generate_mazes.py
python3 scripts/benchmark.py
```
