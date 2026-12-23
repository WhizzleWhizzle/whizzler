#!/usr/bin/env bash
# Reproduces the bddicken/languages legacy Levenshtein benchmark (7,656 ordered
# word pairs from input.txt), comparing:
#   - Rust compiled with `cargo --release` (LLVM)
#   - Rust compiled with `whizzler build --release`
#   - C (`levenshtein/c/legacy/code.c`) compiled with `clang -O3` (calibration)
#
# Usage:
#   bench/levenshtein.sh [runs]
#
# Environment overrides:
#   WHIZZLER         path to whizzler binary (default: ./target/release/whizzler or `whizzler`)
#   WHIZZLER_PLUGIN  path to librustc_codegen_whizzler_v2.{dylib,so} (default: ./v2/crates/wz-mir/target/release/...)
#   BENCH_TOOLCHAIN  toolchain for both Rust builds (default: the toolchain of the
#                    deployed kit's plugin, from `whizzler kit --format json`; else the
#                    repository's pinned nightly, which the plugin in target/release uses)
#   BENCH_DIR        working directory for checkout/builds (default: temp dir)
set -euo pipefail

RUNS="${1:-20}"
REPO_URL="https://github.com/bddicken/languages.git"
PIN_COMMIT="48fce55eef1aab3d88cbc969ae0824d6fca31fcc"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -z "${WHIZZLER:-}" ]; then
  if [ -x "$ROOT_DIR/target/release/whizzler" ]; then
    WHIZZLER="$ROOT_DIR/target/release/whizzler"
  else
    WHIZZLER="whizzler"
  fi
fi

if [ -z "${WHIZZLER_PLUGIN:-}" ]; then
  case "$(uname -s)" in
    Darwin) DEFAULT_PLUGIN="$ROOT_DIR/v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.dylib" ;;
    *)      DEFAULT_PLUGIN="$ROOT_DIR/v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.so" ;;
  esac
  if [ -f "$DEFAULT_PLUGIN" ]; then
    export WHIZZLER_PLUGIN="$DEFAULT_PLUGIN"
  fi
fi

# The plugin only loads into the toolchain it was built for; any other one silently
# compiles with LLVM, so both builds pin it.
if [ -z "${BENCH_TOOLCHAIN:-}" ]; then
  if [ -z "${WHIZZLER_PLUGIN:-}" ]; then
    BENCH_TOOLCHAIN="$("$WHIZZLER" kit --format json 2>/dev/null | python3 -c '
import json, sys
try:
    slots = json.load(sys.stdin).get("plugins") or []
except ValueError:
    slots = []
print(next((s["toolchain"] for s in slots if s.get("toolchain")), ""))' || true)"
  fi
  BENCH_TOOLCHAIN="${BENCH_TOOLCHAIN:-nightly-2026-11-13}"
fi

CLEANUP=0
if [ -z "${BENCH_DIR:-}" ]; then
  BENCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/whizzler-lev.XXXXXX")"
  CLEANUP=1
fi
trap 'if [ "$CLEANUP" = "1" ]; then rm -rf "$BENCH_DIR"; fi' EXIT

SRC_DIR="$BENCH_DIR/languages"
if [ ! -d "$SRC_DIR/.git" ]; then
  git init -q "$SRC_DIR"
  git -C "$SRC_DIR" remote add origin "$REPO_URL"
  git -C "$SRC_DIR" fetch --depth 1 -q origin "$PIN_COMMIT"
  git -C "$SRC_DIR" checkout -q FETCH_HEAD
fi

RUST_DIR="$SRC_DIR/levenshtein/rust"
C_SRC="$SRC_DIR/levenshtein/c/legacy/code.c"
IN_FILE="$SRC_DIR/levenshtein/input.txt"

echo "Building cargo (LLVM), whizzler, and clang -O3 (toolchain $BENCH_TOOLCHAIN)..."
CARGO_TARGET_DIR="$BENCH_DIR/tgt-cargo" rustup run "$BENCH_TOOLCHAIN" cargo build --manifest-path "$RUST_DIR/Cargo.toml" --release --bin code --quiet
WHIZZLER_POOL_OFF=1 WHIZZLER_STRICT=1 CARGO_TARGET_DIR="$BENCH_DIR/tgt-whizzler" "$WHIZZLER" "+$BENCH_TOOLCHAIN" build --manifest-path "$RUST_DIR/Cargo.toml" --release --bin code --quiet
clang -O3 "$C_SRC" -o "$BENCH_DIR/c_code"

BIN_CARGO="$BENCH_DIR/tgt-cargo/release/code"
BIN_WHIZZLER="$BENCH_DIR/tgt-whizzler/release/code"
BIN_C="$BENCH_DIR/c_code"

IN="$(cat "$IN_FILE")"
EXPECTED=$'times: 7656\nmin_distance: 7'

measure() {
  local label="$1"
  local bin="$2"
  # shellcheck disable=SC2086
  local out
  out="$("$bin" $IN)"
  if [ "$out" != "$EXPECTED" ]; then
    echo "ERROR: $label produced unexpected output:" >&2
    echo "$out" >&2
    exit 1
  fi
  local ts=()
  for _ in $(seq "$RUNS"); do
    local s e
    s=$(perl -MTime::HiRes=time -e 'printf "%.6f", time')
    # shellcheck disable=SC2086
    "$bin" $IN > /dev/null
    e=$(perl -MTime::HiRes=time -e 'printf "%.6f", time')
    ts+=("$(perl -e "printf '%.1f', ($e - $s) * 1000")")
  done
  printf '%s\n' "${ts[@]}" | sort -n | awk -v lbl="$label" '
    { a[NR] = $1 }
    END {
      m = (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2;
      printf "%-18s min %6.1f ms   median %6.1f ms   (n=%d)\n", lbl, a[1], m, NR;
    }'
}

echo
echo "Levenshtein benchmark (bddicken/languages @ ${PIN_COMMIT:0:12}, n=$RUNS):"
measure "cargo (LLVM)" "$BIN_CARGO"
measure "whizzler" "$BIN_WHIZZLER"
measure "clang -O3 (C)" "$BIN_C"
