# Contributing to Whizzler

If a bug could expose data or compromise a build, follow the
[private reporting policy](SECURITY.md). For other bugs, search the
[issue tracker](https://github.com/WhizzleWhizzle/whizzler/issues) for an
existing report or open a new one.

## Report a compiler or build bug

Start with the smallest Rust program or Cargo workspace that reproduces the
problem. Include the exact commands, expected result and actual output.
For incorrect code generation, compare the same input with stock Cargo using
the same Rust toolchain, target, features and build profile.

Include your Whizzler version or commit, OS and the output of `rustc -Vv`.
`whizzler -vV` prints the version, commit, channel, toolchains and host,
`whizzler kit --format json` lists the installation and its plugin slots, and
`whizzler checkup --format json` reports whether its parts work together.
For a problem that appears after an edit, show the original source, the edit
and the rebuild command. Say whether it also happens on a fresh build.
Remove secrets, private paths and unrelated logs before posting.

## Run a focused test

From the repository root, use [rustup](https://rustup.rs/) to install the
toolchain used for the compiler backend.

```sh
rustup toolchain install nightly-2026-11-13 --component rustc-dev --component llvm-tools --component rust-src
```

You can run a test without installing Whizzler. This example checks that
the depot can read back a unit ledger record it wrote.

```sh
rustup run nightly-2026-11-13 cargo test --locked -p whizzler-depot --lib ledger_round_trip_preserves_every_character
```

Look for `ledger_round_trip_preserves_every_character ... ok` in the output. Replace the last argument
with a test name for your change, or omit it to run all of that crate's unit tests.
For changes to the compiler, see the [build instructions](README.md#quick-start)
and [verification suites](docs/verification.md).

## Open a pull request

Explain the problem, the change and how you checked it. For a bug fix,
include a regression test that fails before the fix and passes afterward.
Keep unrelated formatting and generated build artifacts out of the patch.

For a performance change, give reviewers enough information to repeat the
comparison. Include the workload and revision, machine, toolchain, commands
and timings before and after the change. Label cold builds, warm builds and
edits separately, and explain how you checked the output for correctness.

## Pre-commit benchmark gate

Before committing changes to `v2/crates/*` or `crates/*`, rebuild and deploy the
local binaries and run the benchmark and parity checks documented in
[AGENTS.md](AGENTS.md):

- `python3 bench/runtime_arena.py` (`bfs_maze` and `levenshtein`, checking for zero runtime regressions and exact trace/output parity)
- `python3 bench/assembly` (all 30,312 output checks and 7/7 SIMD kernel wins)
- `CI=1 python3 bench/multi_tool.py --repos helix --tools whizzler --modes defaults --profiles release --workflows cold_release` (for compiler/LTO changes, plus `omp-diff`/`ripgrep` worktree workflows for conductor/depot changes)
- `wz-opt` (`--lib --tests`), `wz-mir` (`--lib`), and `llvm_diff_gate`

Enable the repository's automated pre-commit regression hook once per clone:

```sh
git config core.hooksPath .githooks
```
