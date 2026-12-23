#!/usr/bin/env bash
# Repeatable Stage-2 PGO build for `librustc_codegen_whizzler_v2.dylib` + `whizzlerd-v2`.
#
# Usage:
#   scripts/build_wz_mir_pgo.sh [--toolchain <nightly>] [--train-cmd "<shell cmd>"] [--pgo-dir <dir>] [--out-dir <dir>]
#
# To profile both `librustc_codegen_whizzler_v2` AND `whizzlerd-v2` under a real driver workload, pass:
#   --train-cmd 'WHIZZLER_POOL_EXE="$WZ_MIR_DAEMON" WHIZZLER_PLUGIN="$WZ_MIR_PLUGIN" whizzler build --manifest-path ...'
#
# Environment overrides:
#   WHIZZLER_NIGHTLY_TOOLCHAIN  Nightly toolchain name (defaults to v2/crates/wz-mir/rust-toolchain.toml or `nightly`)
#   WHIZZLER_PGO_DIR            Working directory for PGO staging (default: /tmp/wz-mir-pgo)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WZ_MIR_MANIFEST="$REPO_ROOT/v2/crates/wz-mir/Cargo.toml"
TOOLCHAIN="${WHIZZLER_NIGHTLY_TOOLCHAIN:-}"
TRAIN_CMD=""
PGO_DIR="${WHIZZLER_PGO_DIR:-/tmp/wz-mir-pgo}"
OUT_DIR=""

require_arg() {
    if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "error: $1 requires a non-empty value" >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --toolchain)
            require_arg "$@"
            TOOLCHAIN="$2"
            shift 2
            ;;
        --train-cmd)
            require_arg "$@"
            TRAIN_CMD="$2"
            shift 2
            ;;
        --pgo-dir)
            require_arg "$@"
            PGO_DIR="$2"
            shift 2
            ;;
        --out-dir)
            require_arg "$@"
            OUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,13p' "$0"
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Validate PGO_DIR strictly before touching anything inside it.
if [[ -z "$PGO_DIR" || "$PGO_DIR" == "/" || "$PGO_DIR" == "." || "$PGO_DIR" == ".." || "$PGO_DIR" == "$HOME" || "$PGO_DIR" == "$REPO_ROOT" ]]; then
    echo "error: refusing unsafe --pgo-dir: '$PGO_DIR'" >&2
    exit 2
fi
mkdir -p "$PGO_DIR"
PGO_DIR="$(cd "$PGO_DIR" && pwd)"
if [[ "$PGO_DIR" == "/" || "$PGO_DIR" == "$HOME" || "$PGO_DIR" == "$REPO_ROOT" ]]; then
    echo "error: refusing unsafe resolved --pgo-dir: '$PGO_DIR'" >&2
    exit 2
fi

if [[ -z "$TOOLCHAIN" ]]; then
    if [[ -f "$REPO_ROOT/v2/crates/wz-mir/rust-toolchain.toml" ]]; then
        TOOLCHAIN="$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$REPO_ROOT/v2/crates/wz-mir/rust-toolchain.toml" | head -n 1)"
    fi
    TOOLCHAIN="${TOOLCHAIN:-nightly}"
fi

if command -v rustup >/dev/null 2>&1; then
    CARGO_BIN="$(rustup which cargo --toolchain "$TOOLCHAIN")"
    RUSTC_BIN="$(rustup which rustc --toolchain "$TOOLCHAIN")"
else
    CARGO_BIN="cargo"
    RUSTC_BIN="rustc"
fi

SYSROOT="$("$RUSTC_BIN" --print sysroot)"
HOST_TRIPLE="$("$RUSTC_BIN" -vV | sed -n 's/^host: //p')"

# Locate llvm-profdata (prefer rustup llvm-tools for exact LLVM version match).
LLVM_PROFDATA=""
for candidate in \
    "$SYSROOT/lib/rustlib/$HOST_TRIPLE/bin/llvm-profdata" \
    "$(command -v llvm-profdata 2>/dev/null || true)"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
        LLVM_PROFDATA="$candidate"
        break
    fi
done

if [[ -z "$LLVM_PROFDATA" ]]; then
    echo "error: llvm-profdata not found for toolchain '$TOOLCHAIN'." >&2
    echo "Install it with: rustup component add llvm-tools --toolchain $TOOLCHAIN" >&2
    exit 1
fi

PGO_RAW_DIR="$PGO_DIR/raw"
PGO_GEN_TARGET="$PGO_DIR/target-pgo-gen"
PGO_TRAIN_TARGET="$PGO_DIR/train-target"
PGO_MERGED="$PGO_DIR/merged.profdata"

echo "==> Toolchain: $TOOLCHAIN ($HOST_TRIPLE)"
echo "==> llvm-profdata: $LLVM_PROFDATA"
echo "==> PGO work dir: $PGO_DIR"

# Clean only our dedicated PGO subdirectories, never the top-level PGO_DIR itself.
rm -rf "$PGO_RAW_DIR" "$PGO_TRAIN_TARGET" "$PGO_MERGED"
mkdir -p "$PGO_RAW_DIR"

# Stage 1: build instrumented librustc_codegen_whizzler_v2 + whizzlerd-v2 into an isolated
# CARGO_TARGET_DIR so a Stage-2 failure never leaves an instrumented dylib in v2/crates/wz-mir/target/release.
echo "==> Stage 1: building PGO-instrumented wz-mir..."
CARGO_TARGET_DIR="$PGO_GEN_TARGET" \
RUSTC="$RUSTC_BIN" \
RUSTFLAGS="-Cprofile-generate=$PGO_RAW_DIR" \
    "$CARGO_BIN" build --release --locked --manifest-path "$WZ_MIR_MANIFEST"

if [[ "$(uname -s)" == "Darwin" ]]; then
    LIB_EXT="dylib"
else
    LIB_EXT="so"
fi
GEN_PLUGIN_PATH="$PGO_GEN_TARGET/release/librustc_codegen_whizzler_v2.$LIB_EXT"
GEN_DAEMON_PATH="$PGO_GEN_TARGET/release/whizzlerd-v2"

if [[ ! -f "$GEN_PLUGIN_PATH" || ! -f "$GEN_DAEMON_PATH" ]]; then
    echo "error: expected instrumented artifacts at $GEN_PLUGIN_PATH and $GEN_DAEMON_PATH" >&2
    exit 1
fi

# Training run: exercise -O0 cold codegen + MIR lowering + object emission (+ daemon startup)
echo "==> Training: collecting PGO profiles..."
export LLVM_PROFILE_FILE="$PGO_RAW_DIR/wz-mir-%p-%m.profraw"
if [[ -n "$TRAIN_CMD" ]]; then
    WZ_MIR_PLUGIN="$GEN_PLUGIN_PATH" WZ_MIR_DAEMON="$GEN_DAEMON_PATH" bash -c "$TRAIN_CMD"
else
    "$GEN_DAEMON_PATH" --help >/dev/null 2>&1 || true
    CARGO_TARGET_DIR="$PGO_TRAIN_TARGET" \
    RUSTC="$RUSTC_BIN" \
    RUSTFLAGS="-Zcodegen-backend=$GEN_PLUGIN_PATH" \
        "$CARGO_BIN" build --locked --manifest-path "$REPO_ROOT/Cargo.toml" \
            -p wz-obj -p whizzler-depot -p whizzler-conductor
fi

PROFRAW_COUNT="$(find "$PGO_RAW_DIR" -name '*.profraw' | wc -l | tr -d ' ')"
if [[ "$PROFRAW_COUNT" == "0" ]]; then
    echo "error: training run produced no .profraw files in $PGO_RAW_DIR" >&2
    exit 1
fi
echo "==> Merging $PROFRAW_COUNT .profraw files..."
"$LLVM_PROFDATA" merge -o "$PGO_MERGED" "$PGO_RAW_DIR"/*.profraw

# Stage 2: rebuild optimized librustc_codegen_whizzler_v2 + whizzlerd-v2 using merged profile
echo "==> Stage 2: building PGO-optimized wz-mir..."
RUSTC="$RUSTC_BIN" \
RUSTFLAGS="-Cprofile-use=$PGO_MERGED -Cllvm-args=-pgo-warn-missing-function=false" \
    "$CARGO_BIN" build --release --locked --manifest-path "$WZ_MIR_MANIFEST"

FINAL_RELEASE="$REPO_ROOT/v2/crates/wz-mir/target/release"
FINAL_PLUGIN_PATH="$FINAL_RELEASE/librustc_codegen_whizzler_v2.$LIB_EXT"
FINAL_DAEMON_PATH="$FINAL_RELEASE/whizzlerd-v2"

if [[ -n "$OUT_DIR" ]]; then
    mkdir -p "$OUT_DIR"
    cp -f "$FINAL_PLUGIN_PATH" "$OUT_DIR/"
    cp -f "$FINAL_DAEMON_PATH" "$OUT_DIR/"
    echo "==> Copied Stage-2 PGO artifacts to $OUT_DIR"
fi

echo "==> Done! Stage-2 PGO artifacts:"
echo "    $FINAL_PLUGIN_PATH"
echo "    $FINAL_DAEMON_PATH"
