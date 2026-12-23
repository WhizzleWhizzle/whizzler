#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# Self-hosting build and Phase 4 gate script for compiling rustc-main and
# librustc_driver with rustc_codegen_whizzler_v2 (0 MB libLLVM) on macOS
# ARM64 and Linux x86_64.

readonly SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
readonly REPO_TOP="$(cd "$SELF_DIR/.." && pwd)"

OPT_PLUGIN=""
OPT_TOOLCHAIN="nightly-2026-11-13"
RUST_CHECKOUT=""
OPT_JOBS=""
OPT_WORKDIR=""
OPT_KEEP=0
OPT_SUMMARY_MD=""

show_usage() {
    local name
    name="$(basename "$0")"
    cat <<HELP
Usage: ${name} [options]

Compile rustc using Whizzler v2 without libLLVM and run Phase 4 checks.

Flags:
  --plugin <path>          Backend library path (default: wz-mir release artifact)
  --toolchain <name>       Rustup toolchain selector (default: nightly-2026-11-13)
  --rust-checkout <dir>    Existing or clone destination for rust-lang/rust
  --jobs <N>               Cargo job limit (default: detected CPU count)
  --workdir <dir>          Output directory (default: temporary directory)
  --keep-workdir           Retain auto-created output directory after exit
  --summary-md <path>      Save Markdown metrics table to path
  -h, --help               Print usage and exit
HELP
}

abort_with() {
    printf 'fatal: %s\n' "$1" >&2
    exit "${2:-1}"
}

read_opt_val() {
    local flag="$1"
    local count="$2"
    if [ "$count" -lt 2 ]; then
        abort_with "option ${flag} requires a value" 2
    fi
}

configure_args() {
    local flag val
    while [ "$#" -gt 0 ]; do
        case "$1" in
            *=*)
                flag="${1%%=*}"
                val="${1#*=}"
                ;;
            *)
                flag="$1"
                val=""
                ;;
        esac

        case "$flag" in
            --plugin)
                if [ "$1" = "$flag" ]; then read_opt_val "$flag" "$#"; val="$2"; shift; fi
                OPT_PLUGIN="$val"
                ;;
            --toolchain)
                if [ "$1" = "$flag" ]; then read_opt_val "$flag" "$#"; val="$2"; shift; fi
                OPT_TOOLCHAIN="$val"
                ;;
            --rust-checkout)
                if [ "$1" = "$flag" ]; then read_opt_val "$flag" "$#"; val="$2"; shift; fi
                RUST_CHECKOUT="$val"
                ;;
            --jobs)
                if [ "$1" = "$flag" ]; then read_opt_val "$flag" "$#"; val="$2"; shift; fi
                OPT_JOBS="$val"
                ;;
            --workdir)
                if [ "$1" = "$flag" ]; then read_opt_val "$flag" "$#"; val="$2"; shift; fi
                OPT_WORKDIR="$val"
                ;;
            --summary-md)
                if [ "$1" = "$flag" ]; then read_opt_val "$flag" "$#"; val="$2"; shift; fi
                OPT_SUMMARY_MD="$val"
                ;;
            --keep-workdir)
                [ "$1" = "$flag" ] || abort_with "${flag} takes no argument" 2
                OPT_KEEP=1
                ;;
            -h|--help)
                show_usage
                exit 0
                ;;
            *)
                show_usage >&2
                abort_with "unexpected option: ${1}" 2
                ;;
        esac
        shift
    done
}

detect_host_platform() {
    OS_NAME="$(uname -s)"
    case "$OS_NAME" in
        Darwin)
            DLEXT="dylib"
            JOBS="${OPT_JOBS:-$(sysctl -n hw.ncpu)}"
            ;;
        Linux)
            DLEXT="so"
            JOBS="${OPT_JOBS:-$(nproc)}"
            ;;
        *)
            abort_with "platform '${OS_NAME}' unsupported (Darwin or Linux required)" 1
            ;;
    esac

    case "$JOBS" in
        ''|*[!0-9]*|0) abort_with "invalid --jobs '${JOBS}'" 2 ;;
    esac

    PLUGIN="${OPT_PLUGIN:-${REPO_TOP}/v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.${DLEXT}}"
    if [ ! -f "$PLUGIN" ]; then
        printf 'hint: rustup run %s cargo build --manifest-path v2/crates/wz-mir/Cargo.toml --release --lib\n' "$OPT_TOOLCHAIN" >&2
        abort_with "backend library absent: ${PLUGIN}" 1
    fi
    PLUGIN="$(cd "$(dirname "$PLUGIN")" && pwd)/$(basename "$PLUGIN")"

    command -v python3 >/dev/null 2>&1 || abort_with "python3 needed for timing and size checks" 1
}

inspect_toolchain() {
    TOOLCHAIN_SYSROOT="$(rustup run "$OPT_TOOLCHAIN" rustc --print sysroot)"
    RUSTC_BIN="${TOOLCHAIN_SYSROOT}/bin/rustc"
    CARGO_BIN="${TOOLCHAIN_SYSROOT}/bin/cargo"
    [ -x "$RUSTC_BIN" ] && [ -x "$CARGO_BIN" ] || abort_with "missing rustc/cargo inside ${TOOLCHAIN_SYSROOT}/bin" 1

    local verbose_info
    verbose_info="$("$RUSTC_BIN" -vV)"
    CFG_VERSION_STR="$(printf '%s\n' "$verbose_info" | awk 'NR==1 { sub(/^rustc /, ""); print }')"
    HOST_TRIPLE="$(printf '%s\n' "$verbose_info" | awk '/^host:/ { print $2; exit }')"
    COMMIT_HASH="$(printf '%s\n' "$verbose_info" | awk '/^commit-hash:/ { print $2; exit }')"
    COMMIT_DATE="$(printf '%s\n' "$verbose_info" | awk '/^commit-date:/ { print $2; exit }')"
    RELEASE_VER="$(printf '%s\n' "$verbose_info" | awk '/^release:/ { print $2; exit }')"

    case "$RELEASE_VER" in
        *-nightly*) RELEASE_CHANNEL="nightly" ;;
        *-beta*)    RELEASE_CHANNEL="beta" ;;
        *-dev*)     RELEASE_CHANNEL="dev" ;;
        *)          RELEASE_CHANNEL="stable" ;;
    esac

    export PATH="${TOOLCHAIN_SYSROOT}/bin:${PATH}"
    export RUSTC="$RUSTC_BIN"
    export CARGO="$CARGO_BIN"
    export RUSTC_WRAPPER=""
    export RUSTC_WORKSPACE_WRAPPER=""
    unset CARGO_BUILD_JOBS 2>/dev/null || true
    local triple_key
    triple_key="$(printf '%s' "$HOST_TRIPLE" | tr '[:lower:]-' '[:upper:]_')"
    unset "CARGO_TARGET_${triple_key}_RUNNER" 2>/dev/null || true
}

AUTO_CREATED_DIR=0
prepare_workspace() {
    if [ -z "$OPT_WORKDIR" ]; then
        WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/wz-selfhost-XXXXXX")"
        AUTO_CREATED_DIR=1
    else
        mkdir -p "$OPT_WORKDIR"
        WORKDIR="$(cd "$OPT_WORKDIR" && pwd)"
    fi
}

on_exit_cleanup() {
    if [ "$AUTO_CREATED_DIR" -eq 1 ] && [ "$OPT_KEEP" -eq 0 ] && [ -n "${WORKDIR:-}" ]; then
        rm -rf "$WORKDIR"
    fi
}

configure_args "$@"
detect_host_platform
inspect_toolchain
prepare_workspace
trap on_exit_cleanup EXIT

TOOLCHAIN="$OPT_TOOLCHAIN"
REPO_ROOT="$REPO_TOP"
SUMMARY_MD="$OPT_SUMMARY_MD"

if [ -z "$RUST_CHECKOUT" ]; then
    RUST_CHECKOUT="$WORKDIR/rust"
fi

if [ ! -f "$RUST_CHECKOUT/compiler/rustc/Cargo.toml" ]; then
    echo "==> Shallow-cloning rust-lang/rust at $COMMIT_HASH into $RUST_CHECKOUT..."
    mkdir -p "$RUST_CHECKOUT"
    git -C "$RUST_CHECKOUT" init -q
    git -C "$RUST_CHECKOUT" remote add origin https://github.com/rust-lang/rust.git 2>/dev/null || \
        git -C "$RUST_CHECKOUT" remote set-url origin https://github.com/rust-lang/rust.git
    git -C "$RUST_CHECKOUT" fetch --depth 1 origin "$COMMIT_HASH"
    git -C "$RUST_CHECKOUT" checkout -q FETCH_HEAD
fi
RUST_CHECKOUT="$(cd "$RUST_CHECKOUT" && pwd)"

RUSTC_TARGET_DIR="$WORKDIR/target-rustc"
PLUGIN_TARGET_DIR="$WORKDIR/target-plugin"
WHIZZLER_SYSROOT="$WORKDIR/sysroot"
LOG_DIR="$WORKDIR/logs"
mkdir -p "$LOG_DIR"

echo "==> Whizzler Phase 4: Build rustc (0 MB libLLVM)"
echo "    toolchain:     $TOOLCHAIN ($HOST_TRIPLE, $COMMIT_HASH)"
echo "    plugin:        $PLUGIN"
echo "    rust-checkout: $RUST_CHECKOUT"
echo "    jobs:          $JOBS"
echo "    workdir:       $WORKDIR"

# Step 1: Pre-fetch crates so build wall-time measures pure compile + link.
echo "==> Fetching cargo dependencies for rust-lang/rust..."
"$CARGO_BIN" fetch --manifest-path "$RUST_CHECKOUT/Cargo.toml" --locked >/dev/null 2>&1 || \
    "$CARGO_BIN" fetch --manifest-path "$RUST_CHECKOUT/Cargo.toml"

# Step 2: Cold release build of rustc-main + librustc_driver with Whizzler.
echo "==> Building rustc-main + librustc_driver (--release, --no-default-features, WHIZZLER_STRICT=1)..."
if [ "$OS_NAME" = "Darwin" ]; then
    RUSTC_RPATH_FLAGS="-Clink-arg=-Wl,-rpath,@loader_path/../lib -Clink-arg=-Wl,-rpath,@loader_path/../lib/rustlib/$HOST_TRIPLE/lib"
else
    RUSTC_RPATH_FLAGS="-Clink-arg=-Wl,-rpath,\$ORIGIN/../lib -Clink-arg=-Wl,-rpath,\$ORIGIN/../lib/rustlib/$HOST_TRIPLE/lib"
fi

BUILD_START_TS="$(python3 -c 'import time; print(f"{time.time():.6f}")')"
(
    export CARGO_TARGET_DIR="$RUSTC_TARGET_DIR"
    export RUSTC_BOOTSTRAP=1
    export CFG_RELEASE="$RELEASE_VER"
    export CFG_RELEASE_CHANNEL="$RELEASE_CHANNEL"
    export CFG_VERSION="$CFG_VERSION_STR"
    export CFG_VER_HASH="$COMMIT_HASH"
    export CFG_VER_DATE="$COMMIT_DATE"
    export CFG_DEFAULT_CODEGEN_BACKEND="dummy"
    export CFG_LIBDIR_RELATIVE="lib"
    export CFG_COMPILER_HOST_TRIPLE="$HOST_TRIPLE"
    export RUSTC_INSTALL_BINDIR="bin"
    export WHIZZLER_STRICT=1
    export RUSTFLAGS="-Zcodegen-backend=$PLUGIN $RUSTC_RPATH_FLAGS"
    "$CARGO_BIN" build \
        --manifest-path "$RUST_CHECKOUT/Cargo.toml" \
        -p rustc-main \
        --release \
        --no-default-features \
        -j "$JOBS"
) 2>&1 | tee "$LOG_DIR/build_rustc.log"
BUILD_END_TS="$(python3 -c 'import time; print(f"{time.time():.6f}")')"
BUILD_SECS="$(python3 -c "print(f'{$BUILD_END_TS - $BUILD_START_TS:.2f}')")"

BUILT_RUSTC_BIN="$RUSTC_TARGET_DIR/release/rustc-main"
BUILT_DRIVER_LIB="$RUSTC_TARGET_DIR/release/librustc_driver.$DLEXT"
if [ ! -f "$BUILT_DRIVER_LIB" ]; then
    # Fallback for Cargo layouts that place dylibs under deps/
    BUILT_DRIVER_LIB="$(find "$RUSTC_TARGET_DIR/release" -maxdepth 2 -name "librustc_driver*.$DLEXT" | awk 'NR==1{print}')"
fi

if [ ! -x "$BUILT_RUSTC_BIN" ] || [ ! -f "$BUILT_DRIVER_LIB" ]; then
    echo "error: expected built rustc artifacts not found in $RUSTC_TARGET_DIR/release" >&2
    exit 1
fi

echo "==> Built rustc-main + librustc_driver in ${BUILD_SECS}s"

# Step 3: Assemble self-contained 0-MB-LLVM sysroot.
echo "==> Assembling 0-MB-LLVM sysroot at $WHIZZLER_SYSROOT..."
rm -rf "$WHIZZLER_SYSROOT"
mkdir -p "$WHIZZLER_SYSROOT/bin" "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib"

cp "$BUILT_RUSTC_BIN" "$WHIZZLER_SYSROOT/bin/rustc"
cp "$BUILT_DRIVER_LIB" "$WHIZZLER_SYSROOT/lib/librustc_driver.$DLEXT"
BUILT_DRIVER_BASENAME="$(basename "$BUILT_DRIVER_LIB")"

if [ "$OS_NAME" = "Darwin" ]; then
    OLD_DRIVER_ID="$(otool -D "$WHIZZLER_SYSROOT/lib/librustc_driver.dylib" | tail -n 1)"
    install_name_tool -id "@rpath/librustc_driver.dylib" "$WHIZZLER_SYSROOT/lib/librustc_driver.dylib"
    install_name_tool -change "$OLD_DRIVER_ID" "@rpath/librustc_driver.dylib" "$WHIZZLER_SYSROOT/bin/rustc"
    install_name_tool -add_rpath "@loader_path/../lib" "$WHIZZLER_SYSROOT/bin/rustc" 2>/dev/null || true
    install_name_tool -add_rpath "@loader_path/../lib/rustlib/$HOST_TRIPLE/lib" "$WHIZZLER_SYSROOT/bin/rustc" 2>/dev/null || true
    install_name_tool -add_rpath "@loader_path" "$WHIZZLER_SYSROOT/lib/librustc_driver.dylib" 2>/dev/null || true
    install_name_tool -add_rpath "@loader_path/rustlib/$HOST_TRIPLE/lib" "$WHIZZLER_SYSROOT/lib/librustc_driver.dylib" 2>/dev/null || true
elif [ "$BUILT_DRIVER_BASENAME" != "librustc_driver.$DLEXT" ]; then
    # Linux ELF DT_NEEDED references the hashed SONAME (librustc_driver-<hash>.so).
    ln -sf "librustc_driver.$DLEXT" "$WHIZZLER_SYSROOT/lib/$BUILT_DRIVER_BASENAME"
fi

# Copy target stdlib crates from stock sysroot (no libLLVM, no stock rustc_driver).
STOCK_RUSTLIB="$TOOLCHAIN_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib"
for f in "$STOCK_RUSTLIB/"*.rlib; do
    cp "$f" "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/"
    base="${f%.rlib}"
    if [ -f "${base}.rmeta" ]; then
        cp "${base}.rmeta" "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/"
    fi
done
for f in "$STOCK_RUSTLIB/"libstd-*."$DLEXT" "$STOCK_RUSTLIB/"libtest-*."$DLEXT"; do
    cp "$f" "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/"
done

# Copy our Whizzler-built librustc_driver + rustc_private .rmeta and proc-macro dylibs.
cp "$WHIZZLER_SYSROOT/lib/librustc_driver.$DLEXT" "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/librustc_driver.$DLEXT"
if [ "$OS_NAME" != "Darwin" ] && [ "$BUILT_DRIVER_BASENAME" != "librustc_driver.$DLEXT" ]; then
    ln -sf "librustc_driver.$DLEXT" "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/$BUILT_DRIVER_BASENAME"
fi
if [ -d "$RUSTC_TARGET_DIR/release/build" ]; then
    find "$RUSTC_TARGET_DIR/release/build" -path "*/out/lib*.rmeta" \
        -exec cp {} "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/" \;
    find "$RUSTC_TARGET_DIR/release/build" -path "*/out/lib*.$DLEXT" ! -name "librustc_driver.$DLEXT" \
        -exec cp {} "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/" \;
fi
if [ -d "$RUSTC_TARGET_DIR/release/deps" ]; then
    find "$RUSTC_TARGET_DIR/release/deps" -maxdepth 1 -name "lib*.rmeta" \
        -exec cp {} "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/" \;
    find "$RUSTC_TARGET_DIR/release/deps" -maxdepth 1 -name "lib*.$DLEXT" ! -name "librustc_driver*.$DLEXT" \
        -exec cp {} "$WHIZZLER_SYSROOT/lib/rustlib/$HOST_TRIPLE/lib/" \;
fi

# Step 4: Build matching 0-MB-LLVM librustc_codegen_whizzler_v2 against sysroot.
echo "==> Building matching 0-MB-LLVM librustc_codegen_whizzler_v2.$DLEXT for Whizzler sysroot..."
(
    export CARGO_TARGET_DIR="$PLUGIN_TARGET_DIR"
    export WHIZZLER_STRICT=1
    if [ "$OS_NAME" = "Darwin" ]; then
        PLUGIN_RPATH="-Clink-arg=-Wl,-rpath,@loader_path -Clink-arg=-Wl,-rpath,@loader_path/rustlib/$HOST_TRIPLE/lib"
    else
        PLUGIN_RPATH="-Clink-arg=-Wl,-rpath,\$ORIGIN -Clink-arg=-Wl,-rpath,\$ORIGIN/rustlib/$HOST_TRIPLE/lib"
    fi
    export RUSTFLAGS="-Zcodegen-backend=$PLUGIN --sysroot $WHIZZLER_SYSROOT $PLUGIN_RPATH"
    "$CARGO_BIN" build \
        --manifest-path "$REPO_ROOT/v2/crates/wz-mir/Cargo.toml" \
        --lib \
        --release \
        -j "$JOBS"
) 2>&1 | tee "$LOG_DIR/build_plugin.log"

STAGE1_PLUGIN="$WHIZZLER_SYSROOT/lib/librustc_codegen_whizzler_v2.$DLEXT"
cp "$PLUGIN_TARGET_DIR/release/librustc_codegen_whizzler_v2.$DLEXT" "$STAGE1_PLUGIN"

# Gate 1: Strict 0 MB libLLVM verification.
echo "==> [Gate 1/5] Checking 0 MB libLLVM linkage & output directory..."
check_no_llvm_deps() {
    local target_bin="$1"
    local deps_out
    if [ "$OS_NAME" = "Darwin" ]; then
        deps_out="$(otool -L "$target_bin")"
    else
        deps_out="$(ldd "$target_bin")"
    fi
    echo "Shared library deps of $(basename "$target_bin"):"
    printf '%s\n' "$deps_out"
    if printf '%s\n' "$deps_out" | grep -iE 'llvm' >/dev/null; then
        echo "FAIL [Gate 1]: LLVM shared library dependency detected in $target_bin!" >&2
        exit 1
    fi
}

check_no_llvm_deps "$WHIZZLER_SYSROOT/bin/rustc"
check_no_llvm_deps "$WHIZZLER_SYSROOT/lib/librustc_driver.$DLEXT"
check_no_llvm_deps "$STAGE1_PLUGIN"

LLVM_FILES="$(find "$WHIZZLER_SYSROOT" -iname '*llvm*' || true)"
if [ -n "$LLVM_FILES" ]; then
    echo "FAIL [Gate 1]: Unexpected LLVM files found in output sysroot:" >&2
    printf '%s\n' "$LLVM_FILES" >&2
    exit 1
fi
echo "PASS [Gate 1]: 0 MB libLLVM linked or present in output sysroot."

# Gate 2: Size measurement (Whizzler vs stock LLVM toolchain).
echo "==> [Gate 2/5] Measuring binary + driver size (Whizzler vs stock LLVM)..."
STOCK_DRIVER_LIB="$(find "$TOOLCHAIN_SYSROOT/lib" -maxdepth 1 -name "librustc_driver*.$DLEXT" | awk 'NR==1{print}')"
STOCK_LLVM_LIB="$(find "$TOOLCHAIN_SYSROOT/lib" -maxdepth 1 -iname "libLLVM*.$DLEXT*" | awk 'NR==1{print}')"
if [ -z "$STOCK_LLVM_LIB" ]; then
    STOCK_LLVM_LIB="$(find "$STOCK_RUSTLIB" -maxdepth 1 -iname "libLLVM*.$DLEXT*" | awk 'NR==1{print}')"
fi

SIZE_REPORT="$(python3 - "$WHIZZLER_SYSROOT/bin/rustc" "$WHIZZLER_SYSROOT/lib/librustc_driver.$DLEXT" "$STAGE1_PLUGIN" "$RUSTC_BIN" "$STOCK_DRIVER_LIB" "$STOCK_LLVM_LIB" <<'PYEOF'
import os, sys

w_bin, w_drv, w_plug, s_bin, s_drv, s_llvm = sys.argv[1:7]

def sz(p):
    return os.path.getsize(p) if p and os.path.exists(p) else 0

w_bin_b = sz(w_bin)
w_drv_b = sz(w_drv)
w_plug_b = sz(w_plug)
w_total_b = w_bin_b + w_drv_b

s_bin_b = sz(s_bin)
s_drv_b = sz(s_drv)
s_llvm_b = sz(s_llvm)
s_total_b = s_bin_b + s_drv_b + s_llvm_b

mb = 1024 * 1024
reduction = (1.0 - (w_total_b / s_total_b)) * 100.0 if s_total_b > 0 else 0.0
reduction_with_plug = (1.0 - ((w_total_b + w_plug_b) / s_total_b)) * 100.0 if s_total_b > 0 else 0.0

print(f"W_BIN_MB={w_bin_b / mb:.2f}")
print(f"W_DRV_MB={w_drv_b / mb:.2f}")
print(f"W_PLUG_MB={w_plug_b / mb:.2f}")
print(f"W_TOTAL_MB={w_total_b / mb:.2f}")
print(f"W_WITH_PLUG_MB={(w_total_b + w_plug_b) / mb:.2f}")
print(f"S_BIN_MB={s_bin_b / mb:.2f}")
print(f"S_DRV_MB={s_drv_b / mb:.2f}")
print(f"S_LLVM_MB={s_llvm_b / mb:.2f}")
print(f"S_TOTAL_MB={s_total_b / mb:.2f}")
print(f"SIZE_REDUCTION_PCT={reduction:.1f}")
print(f"SIZE_REDUCTION_WITH_PLUG_PCT={reduction_with_plug:.1f}")
PYEOF
)"
eval "$SIZE_REPORT"

echo "    Whizzler rustc + librustc_driver:              ${W_TOTAL_MB} MB (bin ${W_BIN_MB} MB + driver ${W_DRV_MB} MB; stage1 plugin ${W_PLUG_MB} MB)"
echo "    Stock LLVM rustc + librustc_driver + libLLVM:  ${S_TOTAL_MB} MB (bin ${S_BIN_MB} MB + driver ${S_DRV_MB} MB + libLLVM ${S_LLVM_MB} MB)"
echo "    Size reduction (rustc + driver):               ${SIZE_REDUCTION_PCT}% (${SIZE_REDUCTION_WITH_PLUG_PCT}% including Whizzler backend plugin)"

# Gate 3: Build & link wall time (already measured in Step 2).
echo "==> [Gate 3/5] Cold build & link wall time: ${BUILD_SECS}s"

# Gate 4: Startup time (median of 20 runs of `rustc --version`).
echo "==> [Gate 4/5] Benchmarking startup time (median of 20 runs of 'rustc --version')..."
STARTUP_REPORT="$(python3 - "$WHIZZLER_SYSROOT/bin/rustc" "$RUSTC_BIN" <<'PYEOF'
import statistics, subprocess, sys, time

w_rustc, s_rustc = sys.argv[1:3]

def bench(cmd, n=20):
    # 1 warmup run
    r = subprocess.run([cmd, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        subprocess.run([cmd, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), min(times), max(times), r.stdout.decode().strip()

w_med, w_min, w_max, w_ver = bench(w_rustc, 20)
s_med, s_min, s_max, s_ver = bench(s_rustc, 20)
speedup = (s_med / w_med) if w_med > 0 else 0.0

print(f"W_STARTUP_MS={w_med:.2f}")
print(f"W_STARTUP_MIN_MS={w_min:.2f}")
print(f"W_STARTUP_MAX_MS={w_max:.2f}")
print(f"S_STARTUP_MS={s_med:.2f}")
print(f"S_STARTUP_MIN_MS={s_min:.2f}")
print(f"S_STARTUP_MAX_MS={s_max:.2f}")
print(f"STARTUP_SPEEDUP={speedup:.2f}")
PYEOF
)"
eval "$STARTUP_REPORT"

echo "    Whizzler rustc --version: ${W_STARTUP_MS} ms median (min ${W_STARTUP_MIN_MS} ms, max ${W_STARTUP_MAX_MS} ms)"
echo "    Stock LLVM rustc --version: ${S_STARTUP_MS} ms median (min ${S_STARTUP_MIN_MS} ms, max ${S_STARTUP_MAX_MS} ms) (${STARTUP_SPEEDUP}x)"

# Gate 5: Functional smoke test.
echo "==> [Gate 5/5] Running functional smoke test (Whizzler-built rustc compiling & running a Rust program)..."
SMOKE_SRC="$WORKDIR/smoke.rs"
SMOKE_BIN="$WORKDIR/smoke_bin"
cat > "$SMOKE_SRC" <<'RSEOF'
use std::collections::BTreeMap;

fn fib(n: u64) -> u64 {
    match n {
        0 => 0,
        1 => 1,
        _ => fib(n - 1) + fib(n - 2),
    }
}

fn format_table(values: &[u64]) -> String {
    let mut table: BTreeMap<usize, u64> = BTreeMap::new();
    for (idx, &val) in values.iter().enumerate() {
        table.insert(idx, val);
    }
    table
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sum_even(values: &[u64]) -> u64 {
    values.iter().copied().filter(|v| v % 2 == 0).sum()
}

fn main() {
    let fibs: Vec<u64> = (0..10).map(fib).collect();
    println!("fib: [{}] | even_sum={}", format_table(&fibs), sum_even(&fibs));
}
RSEOF

EXPECTED_STDOUT="fib: [0=0, 1=1, 2=1, 3=2, 4=3, 5=5, 6=8, 7=13, 8=21, 9=34] | even_sum=44"

"$WHIZZLER_SYSROOT/bin/rustc" \
    --sysroot "$WHIZZLER_SYSROOT" \
    -Zcodegen-backend="$STAGE1_PLUGIN" \
    "$SMOKE_SRC" \
    -o "$SMOKE_BIN"

ACTUAL_STDOUT="$("$SMOKE_BIN")"
if [ "$ACTUAL_STDOUT" != "$EXPECTED_STDOUT" ]; then
    echo "FAIL [Gate 5]: smoke test stdout mismatch!" >&2
    echo "  expected: $EXPECTED_STDOUT" >&2
    echo "  actual:   $ACTUAL_STDOUT" >&2
    exit 1
fi
echo "PASS [Gate 5]: $ACTUAL_STDOUT"

# Summary output.
echo ""
echo "Whizzler Phase 4 Verification Summary (rustc itself, 0 MB libLLVM)"
echo "Host:             $HOST_TRIPLE ($OS_NAME)"
echo "Toolchain:        $TOOLCHAIN ($COMMIT_HASH)"
echo "Build & link:     ${BUILD_SECS}s (WHIZZLER_STRICT=1)"
echo "libLLVM linked:   0 MB (verified via otool/ldd + sysroot scan)"
echo "Binary + driver:  ${W_TOTAL_MB} MB vs ${S_TOTAL_MB} MB stock LLVM (-${SIZE_REDUCTION_PCT}%)"
echo "  (with plugin):  ${W_WITH_PLUG_MB} MB vs ${S_TOTAL_MB} MB stock LLVM (-${SIZE_REDUCTION_WITH_PLUG_PCT}%)"
echo "Startup median:   ${W_STARTUP_MS} ms vs ${S_STARTUP_MS} ms stock LLVM (${STARTUP_SPEEDUP}x)"
echo "Smoke test:       PASS ($ACTUAL_STDOUT)"

if [ -n "$SUMMARY_MD" ]; then
    mkdir -p "$(dirname "$SUMMARY_MD")"
    cat > "$SUMMARY_MD" <<MDEOF
# Phase 4: Compile \`rustc\` Itself (0 MB \`libLLVM\`)

| Metric | Whizzler-built \`rustc\` | Stock LLVM \`rustc\` | Delta / Gate |
| --- | ---: | ---: | --- |
| \`libLLVM\` linked | **0 MB** | ${S_LLVM_MB} MB | PASS (0 MB) |
| \`rustc\` + \`librustc_driver\` size | **${W_TOTAL_MB} MB** | ${S_TOTAL_MB} MB | **-${SIZE_REDUCTION_PCT}%** |
| Including Whizzler plugin | ${W_WITH_PLUG_MB} MB | ${S_TOTAL_MB} MB | -${SIZE_REDUCTION_WITH_PLUG_PCT}% |
| Cold build & link time | **${BUILD_SECS}s** | — | \`WHIZZLER_STRICT=1\` |
| \`rustc --version\` startup (median 20) | **${W_STARTUP_MS} ms** | ${S_STARTUP_MS} ms | ${STARTUP_SPEEDUP}x |
| Functional smoke test | **PASS** | — | \`${ACTUAL_STDOUT}\` |
MDEOF
    echo "Wrote markdown summary to: $SUMMARY_MD"
fi
