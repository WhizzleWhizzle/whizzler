#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# Cross-platform verification harness (Darwin ARM64 and Linux x86_64) for
# upstream Rust library suites and rustc UI tests built by rustc_codegen_whizzler_v2.

readonly HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
readonly PROJECT_ROOT="$(cd "$HARNESS_DIR/.." && pwd)"

OPT_SUITE="stdlib"
OPT_PLUGIN=""
OPT_TOOLCHAIN="nightly-2026-11-13"
OPT_JOBS=""
OPT_WORKDIR=""
OPT_KEEP=0
OPT_SUMMARY_MD=""
OPT_UI_MODE="default"
OPT_UI_FILTER=""
OPT_CHECKOUT=""
OPT_TIMEOUT=30
OPT_ALLOW_UI_FAIL=0

print_help() {
    local prog
    prog="$(basename "$0")"
    cat <<HELP
Usage: ${prog} [options]

Execute upstream core/alloc/std tests or rustc tests/ui via Whizzler v2.

Flags:
  --suite <core|alloc|std|stdlib|ui|all>  Select suite group (default: stdlib)
  --plugin <path>                         Backend dylib/so path
  --toolchain <name>                      Rustup toolchain (default: nightly-2026-11-13)
  --jobs <N>                              Worker count (default: detected CPU count)
  --workdir <dir>                         Scratch directory (default: temporary dir)
  --keep-workdir                          Preserve auto-created scratch dir on exit
  --summary-md <path>                     Emit Markdown report table at path
  --ui-mode <default|static|both>         Linking mode for tests/ui (default: default)
  --ui-filter <pattern>                   Substring filter passed to compiletest
  --rust-checkout <dir>                   Existing or target rust-lang/rust checkout
  --timeout <secs>                        Per-UI-test deadline in seconds (default: 30)
  --allow-ui-failures                     Return 0 even when UI tests report failures
  -h, --help                              Display this message and exit
HELP
}

die() {
    printf 'fatal: %s\n' "$1" >&2
    exit "${2:-1}"
}

need_value() {
    local flag="$1"
    local remaining="$2"
    if [ "$remaining" -lt 2 ]; then
        die "missing argument for ${flag}" 2
    fi
}

parse_cli_args() {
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
            --suite)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_SUITE="$val"
                ;;
            --plugin)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_PLUGIN="$val"
                ;;
            --toolchain)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_TOOLCHAIN="$val"
                ;;
            --jobs)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_JOBS="$val"
                ;;
            --workdir)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_WORKDIR="$val"
                ;;
            --summary-md)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_SUMMARY_MD="$val"
                ;;
            --ui-mode)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_UI_MODE="$val"
                ;;
            --ui-filter)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_UI_FILTER="$val"
                ;;
            --rust-checkout)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_CHECKOUT="$val"
                ;;
            --timeout)
                if [ "$1" = "$flag" ]; then need_value "$flag" "$#"; val="$2"; shift; fi
                OPT_TIMEOUT="$val"
                ;;
            --keep-workdir)
                [ "$1" = "$flag" ] || die "${flag} does not accept a value" 2
                OPT_KEEP=1
                ;;
            --allow-ui-failures)
                [ "$1" = "$flag" ] || die "${flag} does not accept a value" 2
                OPT_ALLOW_UI_FAIL=1
                ;;
            -h|--help)
                print_help
                exit 0
                ;;
            *)
                print_help >&2
                die "unrecognized option: ${1}" 2
                ;;
        esac
        shift
    done
}

validate_options() {
    case "$OPT_SUITE" in
        core|alloc|std|stdlib|ui|all) ;;
        *) die "invalid --suite '${OPT_SUITE}' (core, alloc, std, stdlib, ui, or all)" 2 ;;
    esac

    case "$OPT_UI_MODE" in
        default|static|both) ;;
        *) die "invalid --ui-mode '${OPT_UI_MODE}' (default, static, or both)" 2 ;;
    esac

    case "$OPT_TIMEOUT" in
        ''|*[!0-9]*|0) die "invalid --timeout '${OPT_TIMEOUT}' (expected positive integer)" 2 ;;
    esac

    if [ -n "$OPT_JOBS" ]; then
        case "$OPT_JOBS" in
            *[!0-9]*|0) die "invalid --jobs '${OPT_JOBS}' (expected positive integer)" 2 ;;
        esac
    fi
}

parse_cli_args "$@"
validate_options

KERNEL_NAME="$(uname -s)"
case "$KERNEL_NAME" in
    Darwin) PLUGIN_SUFFIX="dylib" ;;
    Linux)  PLUGIN_SUFFIX="so" ;;
    *)      die "unsupported host kernel '${KERNEL_NAME}' (expected Darwin or Linux)" 1 ;;
esac

if [ -z "$OPT_PLUGIN" ]; then
    OPT_PLUGIN="${PROJECT_ROOT}/v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.${PLUGIN_SUFFIX}"
fi

if [ ! -f "$OPT_PLUGIN" ]; then
    printf 'hint: rustup run %s cargo build --manifest-path v2/crates/wz-mir/Cargo.toml --release --lib\n' "$OPT_TOOLCHAIN" >&2
    die "plugin artifact missing: ${OPT_PLUGIN}" 1
fi
OPT_PLUGIN="$(cd "$(dirname "$OPT_PLUGIN")" && pwd)/$(basename "$OPT_PLUGIN")"

if [ -z "$OPT_JOBS" ]; then
    if [ "$KERNEL_NAME" = "Darwin" ]; then
        OPT_JOBS="$(sysctl -n hw.ncpu 2>/dev/null || printf '4')"
    else
        OPT_JOBS="$(nproc 2>/dev/null || printf '4')"
    fi
fi

# Prefer clang on Linux so global_asm! inside compiler_builtins assembles smoothly.
if [ "$KERNEL_NAME" = "Linux" ]; then
    if [ -z "${CC:-}" ]; then
        if command -v clang >/dev/null 2>&1; then
            CC=clang
            export CC
        fi
    fi
fi

SYSROOT_BASE="$(rustup run "$OPT_TOOLCHAIN" rustc --print sysroot)"
RUSTC_TOOL="${SYSROOT_BASE}/bin/rustc"
CARGO_TOOL="${SYSROOT_BASE}/bin/cargo"
[ -x "$RUSTC_TOOL" ] || die "missing rustc under ${SYSROOT_BASE}/bin" 1
[ -x "$CARGO_TOOL" ] || die "missing cargo under ${SYSROOT_BASE}/bin" 1

RUSTC_META="$("$RUSTC_TOOL" -vV)"
TRIPLE="$(printf '%s\n' "$RUSTC_META" | awk '/^host:/ { print $2; exit }')"
RUST_COMMIT="$(printf '%s\n' "$RUSTC_META" | awk '/^commit-hash:/ { print $2; exit }')"
LLVM_VER="$(printf '%s\n' "$RUSTC_META" | awk '/^LLVM version:/ { print $3; exit }')"
RUST_SRC_DIR="${SYSROOT_BASE}/lib/rustlib/src/rust/library"

# Prevent external wrappers/runners and force zero LLVM fallback everywhere.
export PATH="${SYSROOT_BASE}/bin:${PATH}"
export RUSTC="$RUSTC_TOOL"
export CARGO="$CARGO_TOOL"
export RUSTC_WRAPPER=""
export RUSTC_WORKSPACE_WRAPPER=""
export WHIZZLER_STRICT=1
unset CARGO_BUILD_JOBS 2>/dev/null || true
TRIPLE_ENV_KEY="$(printf '%s' "$TRIPLE" | tr '[:lower:]-' '[:upper:]_')"
unset "CARGO_TARGET_${TRIPLE_ENV_KEY}_RUNNER" 2>/dev/null || true

DO_STDLIB=0
DO_UI=0
case "$OPT_SUITE" in
    core|alloc|std|stdlib) DO_STDLIB=1 ;;
    ui)                    DO_UI=1 ;;
    all)                   DO_STDLIB=1; DO_UI=1 ;;
esac

if [ "$DO_STDLIB" -eq 1 ] && [ ! -d "$RUST_SRC_DIR" ]; then
    printf 'hint: rustup component add --toolchain %s rust-src\n' "$OPT_TOOLCHAIN" >&2
    die "rust-src library directory absent: ${RUST_SRC_DIR}" 1
fi

AUTO_WORKDIR=0
if [ -z "$OPT_WORKDIR" ]; then
    OPT_WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/wz-suite-XXXXXX")"
    AUTO_WORKDIR=1
else
    mkdir -p "$OPT_WORKDIR"
    OPT_WORKDIR="$(cd "$OPT_WORKDIR" && pwd)"
fi

remove_auto_workdir() {
    if [ "$AUTO_WORKDIR" -eq 1 ] && [ "$OPT_KEEP" -eq 0 ] && [ -n "$OPT_WORKDIR" ]; then
        rm -rf "$OPT_WORKDIR"
    fi
}
trap remove_auto_workdir EXIT

LOGS_DIR="${OPT_WORKDIR}/logs"
STAGE_LIB="${OPT_WORKDIR}/library"
BUILD_SYSROOT="${OPT_WORKDIR}/target-sysroot"
BUILD_TESTS="${OPT_WORKDIR}/target-tests"
SYSROOT_STAGE="${OPT_WORKDIR}/sysroot"
mkdir -p "$LOGS_DIR"

RUN_BEGIN="$(date +%s)"
SYSROOT_WALL=0
OFFLINE_ARG=()
SYSROOT_FLAGS="-Zcodegen-backend=${OPT_PLUGIN} -Zforce-unstable-if-unmarked --cap-lints=allow"
BASE_TEST_FLAGS="-Zcodegen-backend=${OPT_PLUGIN} --sysroot=${SYSROOT_STAGE} --cap-lints=allow"
STD_TEST_FLAGS="${SYSROOT_FLAGS} --sysroot=${SYSROOT_STAGE}"

printf 'Whizzler v2 Rust Suite Runner\n'
printf '  suite:     %s\n' "$OPT_SUITE"
printf '  toolchain: %s (%s @ %s)\n' "$OPT_TOOLCHAIN" "$TRIPLE" "$RUST_COMMIT"
printf '  plugin:    %s\n' "$OPT_PLUGIN"
printf '  jobs:      %s\n' "$OPT_JOBS"
printf '  workdir:   %s\n' "$OPT_WORKDIR"
printf '  strict:    WHIZZLER_STRICT=%s\n' "$WHIZZLER_STRICT"
if [ "$DO_UI" -eq 1 ]; then
    printf '  ui-mode:   %s (deadline=%ss)\n' "$OPT_UI_MODE" "$OPT_TIMEOUT"
    [ -n "$OPT_UI_FILTER" ] && printf '  ui-filter: %s\n' "$OPT_UI_FILTER"
fi

prepare_sysroot_stage() {
    local stage_lib_out="${SYSROOT_STAGE}/lib/rustlib/${TRIPLE}/lib"
    local std_manifest="${STAGE_LIB}/std/Cargo.toml"
    local t0 t1 rlib_total

    mkdir -p "$stage_lib_out"
    if [ ! -d "$STAGE_LIB" ]; then
        printf '[sysroot] cloning rust-src library tree...\n'
        cp -R "$RUST_SRC_DIR" "$STAGE_LIB"
    fi

    # Build libstd purely as rlib to match the standalone sysroot layout.
    if grep -q 'crate-type = \["dylib", "rlib"\]' "$std_manifest"; then
        awk '{ gsub(/crate-type = \["dylib", "rlib"\]/, "crate-type = [\"rlib\"]"); print }' \
            "$std_manifest" > "${std_manifest}.rewritten"
        mv "${std_manifest}.rewritten" "$std_manifest"
    fi

    if [ -d "${STAGE_LIB}/vendor" ]; then
        OFFLINE_ARG=(--offline)
    else
        OFFLINE_ARG=()
    fi

    local stock_bin_dir="${SYSROOT_BASE}/lib/rustlib/${TRIPLE}/bin"
    local stage_bin_dir="${SYSROOT_STAGE}/lib/rustlib/${TRIPLE}/bin"
    if [ -d "$stock_bin_dir" ] && [ ! -e "$stage_bin_dir" ]; then
        ln -s "$stock_bin_dir" "$stage_bin_dir"
    fi

    printf '[sysroot] compiling release sysroot (panic=unwind, WHIZZLER_STRICT=1)...\n'
    t0="$(date +%s)"
    (
        cd "$STAGE_LIB"
        env RUSTC_BOOTSTRAP=1 \
            CARGO_PROFILE_RELEASE_PANIC=unwind \
            WHIZZLER_STRICT=1 \
            RUSTFLAGS="$SYSROOT_FLAGS" \
            "$CARGO_TOOL" build \
                --manifest-path "${STAGE_LIB}/Cargo.toml" \
                -p sysroot \
                --release \
                --target "$TRIPLE" \
                --target-dir "$BUILD_SYSROOT" \
                -j "$OPT_JOBS" \
                ${OFFLINE_ARG[@]+"${OFFLINE_ARG[@]}"}
    ) 2>&1 | tee "${LOGS_DIR}/sysroot.log"
    t1="$(date +%s)"
    SYSROOT_WALL="$((t1 - t0))"

    rm -f "${stage_lib_out}/"*
    find "${BUILD_SYSROOT}/${TRIPLE}/release" -type f \
        \( -name 'lib*.rlib' -o -name 'lib*.rmeta' \) \
        ! -name 'libsysroot-*' \
        -exec cp {} "$stage_lib_out/" \;

    rlib_total="$(find "$stage_lib_out" -maxdepth 1 -name 'lib*.rlib' | wc -l | tr -d ' ')"
    [ "$rlib_total" -gt 0 ] || die "sysroot build emitted zero .rlib files under ${BUILD_SYSROOT}/${TRIPLE}/release" 1
    printf '[sysroot] ready in %ss (%s rlibs)\n' "$SYSROOT_WALL" "$rlib_total"
}

if [ "$DO_STDLIB" -eq 1 ]; then
    prepare_sysroot_stage
fi

# Per-suite result slots (bash 3.2 portable scalars).
RES_CORE_RAN=0;    RES_CORE_OK=0;    RES_CORE_BAD=0;    RES_CORE_SKIP=0;    RES_CORE_ST="SKIP";    RES_CORE_S=0
RES_ALLOC_RAN=0;   RES_ALLOC_OK=0;   RES_ALLOC_BAD=0;   RES_ALLOC_SKIP=0;   RES_ALLOC_ST="SKIP";   RES_ALLOC_S=0
RES_STD_RAN=0;     RES_STD_OK=0;     RES_STD_BAD=0;     RES_STD_SKIP=0;     RES_STD_ST="SKIP";     RES_STD_S=0
RES_UIDEF_RAN=0;   RES_UIDEF_OK=0;   RES_UIDEF_BAD=0;   RES_UIDEF_SKIP=0;   RES_UIDEF_ST="SKIP";   RES_UIDEF_S=0;   RES_UIDEF_PCT="N/A"
RES_UISTAT_RAN=0;  RES_UISTAT_OK=0;  RES_UISTAT_BAD=0;  RES_UISTAT_SKIP=0;  RES_UISTAT_ST="SKIP";  RES_UISTAT_S=0;  RES_UISTAT_PCT="N/A"
EXIT_STATUS=0

tally_libtest_log() {
    local path="$1"
    awk '
        BEGIN { ok = 0; bad = 0; skip = 0; suites = 0 }
        /^test result:/ {
            for (idx = 1; idx < NF; idx++) {
                nxt = $(idx + 1)
                if (nxt ~ /^passed;/)  ok += $idx + 0
                if (nxt ~ /^failed;/)  bad += $idx + 0
                if (nxt ~ /^ignored;/) skip += $idx + 0
            }
            suites += 1
        }
        END { printf "%d %d %d %d\n", ok, bad, skip, suites }
    ' "$path"
}

format_rate() {
    local passed="$1"
    local total="$2"
    if [ "$total" -gt 0 ]; then
        awk -v p="$passed" -v t="$total" 'BEGIN { printf "%.2f%%", (p * 100.0) / t }'
    else
        printf 'N/A'
    fi
}

execute_cargo_suite() {
    local label="$1"
    local log_path="$2"
    local target_dir="$3"
    local flags="$4"
    shift 4

    local t0 t1 rc=0 ok bad skip harnesses st
    printf '[%s] running cargo test suite...\n' "$label"
    t0="$(date +%s)"
    (
        cd "$STAGE_LIB"
        env RUSTC_BOOTSTRAP=1 \
            CARGO_PROFILE_RELEASE_PANIC=unwind \
            WHIZZLER_STRICT=1 \
            RUSTFLAGS="$flags" \
            "$CARGO_TOOL" test \
                --manifest-path "${STAGE_LIB}/Cargo.toml" \
                "$@" \
                --release \
                --target "$TRIPLE" \
                --target-dir "$target_dir" \
                -j "$OPT_JOBS" \
                ${OFFLINE_ARG[@]+"${OFFLINE_ARG[@]}"} \
                -- --test-threads="$OPT_JOBS"
    ) >"$log_path" 2>&1 || rc=$?
    t1="$(date +%s)"
    SUITE_ELAPSED="$((t1 - t0))"

    read -r ok bad skip harnesses <<TALLY
$(tally_libtest_log "$log_path")
TALLY

    # pipe-subprocess runs without libtest harness; credit it when its marker prints.
    if [ "$label" = "libstd" ] && grep -q "Test pipe_subprocess.rs success" "$log_path"; then
        ok="$((ok + 1))"
    fi

    if [ "$rc" -eq 0 ] && [ "$bad" -eq 0 ] && [ "$harnesses" -gt 0 ]; then
        st="PASS"
    else
        st="FAIL"
        EXIT_STATUS=1
        printf 'ERROR: %s failed (exit=%s passed=%s failed=%s ignored=%s harnesses=%s)\n' \
            "$label" "$rc" "$ok" "$bad" "$skip" "$harnesses" >&2
        awk '
            { buf[NR % 60] = $0 }
            END {
                start = (NR > 60) ? (NR - 59) : 1
                for (n = start; n <= NR; n++) print buf[n % 60]
            }
        ' "$log_path" >&2
    fi

    SUITE_OK="$ok"
    SUITE_BAD="$bad"
    SUITE_SKIP="$skip"
    SUITE_ST="$st"
    printf '  %s: %s (%s passed, %s failed, %s ignored, %ss)\n' "$label" "$st" "$ok" "$bad" "$skip" "$SUITE_ELAPSED"
}

run_suite_core() {
    RES_CORE_RAN=1
    execute_cargo_suite "libcore" "${LOGS_DIR}/core.log" "$BUILD_TESTS" "$BASE_TEST_FLAGS" \
        -p coretests --tests --bench corebenches
    RES_CORE_OK="$SUITE_OK"; RES_CORE_BAD="$SUITE_BAD"; RES_CORE_SKIP="$SUITE_SKIP"
    RES_CORE_ST="$SUITE_ST"; RES_CORE_S="$SUITE_ELAPSED"
}

run_suite_alloc() {
    RES_ALLOC_RAN=1
    execute_cargo_suite "liballoc" "${LOGS_DIR}/alloc.log" "$BUILD_TESTS" "$BASE_TEST_FLAGS" \
        -p alloctests --lib --tests --bench allocbenches
    RES_ALLOC_OK="$SUITE_OK"; RES_ALLOC_BAD="$SUITE_BAD"; RES_ALLOC_SKIP="$SUITE_SKIP"
    RES_ALLOC_ST="$SUITE_ST"; RES_ALLOC_S="$SUITE_ELAPSED"
}

run_suite_std() {
    # Keep sysroot target-dir and RUSTFLAGS identical so std crate hashes align.
    RES_STD_RAN=1
    execute_cargo_suite "libstd" "${LOGS_DIR}/std.log" "$BUILD_SYSROOT" "$STD_TEST_FLAGS" \
        -p std --features panic-unwind --lib --tests --bench stdbenches
    RES_STD_OK="$SUITE_OK"; RES_STD_BAD="$SUITE_BAD"; RES_STD_SKIP="$SUITE_SKIP"
    RES_STD_ST="$SUITE_ST"; RES_STD_S="$SUITE_ELAPSED"
}

emit_deadline_runner() {
    local src_path="$1"
    local bin_path="$2"
    local cc="$3"

    # Compiled native helper preserves DYLD_LIBRARY_PATH under macOS SIP.
    cat > "$src_path" <<'CSRC'
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t timed_out = 0;
static volatile sig_atomic_t child_pgid = 0;

static void on_alarm(int signo) {
    int saved_errno = errno;
    (void)signo;
    timed_out = 1;
    pid_t grp = (pid_t)child_pgid;
    if (grp > 0) {
        kill(-grp, SIGKILL);
        kill(grp, SIGKILL);
    }
    errno = saved_errno;
}

static void halt_group(pid_t grp) {
    kill(-grp, SIGKILL);
    kill(grp, SIGKILL);
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <seconds> <command> [args...]\n", argv[0]);
        return 125;
    }

    char *end = NULL;
    errno = 0;
    long limit_sec = strtol(argv[1], &end, 10);
    if (errno == ERANGE || end == argv[1] || *end != '\0' || limit_sec <= 0 ||
        (unsigned long)limit_sec > (unsigned long)UINT_MAX) {
        limit_sec = 30;
    }

    struct sigaction alrm_act;
    alrm_act.sa_handler = on_alarm;
    sigemptyset(&alrm_act.sa_mask);
    alrm_act.sa_flags = 0;
    if (sigaction(SIGALRM, &alrm_act, NULL) != 0) {
        perror("sigaction(SIGALRM)");
        return 125;
    }

    struct sigaction chld_act;
    chld_act.sa_handler = SIG_DFL;
    sigemptyset(&chld_act.sa_mask);
    chld_act.sa_flags = 0;
    if (sigaction(SIGCHLD, &chld_act, NULL) != 0) {
        perror("sigaction(SIGCHLD)");
        return 125;
    }

    pid_t child = fork();
    if (child < 0) {
        perror("fork");
        return 125;
    }
    if (child == 0) {
        setpgid(0, 0);
        execvp(argv[2], argv + 2);
        perror("execvp");
        _exit(127);
    }
    setpgid(child, child);

    child_pgid = (sig_atomic_t)child;
    alarm((unsigned int)limit_sec);

    int wstatus = 0;
    for (;;) {
        pid_t got = waitpid(child, &wstatus, 0);
        if (got == child) {
            break;
        }
        if (got < 0 && errno == EINTR) {
            if (timed_out) {
                alarm(0);
                child_pgid = 0;
                halt_group(child);
                while (waitpid(child, &wstatus, 0) < 0 && errno == EINTR) {
                }
                fprintf(stderr, "wz-exec-deadline: exceeded %lds\n", limit_sec);
                return 124;
            }
            continue;
        }
        alarm(0);
        child_pgid = 0;
        perror("waitpid");
        return 125;
    }
    alarm(0);
    child_pgid = 0;

    if (timed_out && WIFSIGNALED(wstatus) && WTERMSIG(wstatus) == SIGKILL) {
        fprintf(stderr, "wz-exec-deadline: exceeded %lds\n", limit_sec);
        return 124;
    }

    if (WIFEXITED(wstatus)) {
        return WEXITSTATUS(wstatus);
    }
    if (WIFSIGNALED(wstatus)) {
        struct rlimit nocore = {0, 0};
        setrlimit(RLIMIT_CORE, &nocore);
        int signo = WTERMSIG(wstatus);
        signal(signo, SIG_DFL);
        raise(signo);
        return 128 + signo;
    }
    return 1;
}
CSRC
    "$cc" -O2 -Wall -Wextra "$src_path" -o "$bin_path"
}

bootstrap_ui_runner() {
    if [ -z "$OPT_CHECKOUT" ]; then
        OPT_CHECKOUT="${OPT_WORKDIR}/rust-checkout"
    fi

    if [ ! -d "${OPT_CHECKOUT}/tests/ui" ]; then
        printf '[ui] shallow-fetching rust-lang/rust @ %s into %s...\n' "$RUST_COMMIT" "$OPT_CHECKOUT"
        mkdir -p "$OPT_CHECKOUT"
        git -C "$OPT_CHECKOUT" init -q
        if git -C "$OPT_CHECKOUT" remote get-url origin >/dev/null 2>&1; then
            git -C "$OPT_CHECKOUT" remote set-url origin https://github.com/rust-lang/rust.git
        else
            git -C "$OPT_CHECKOUT" remote add origin https://github.com/rust-lang/rust.git
        fi
        git -C "$OPT_CHECKOUT" fetch --depth 1 origin "$RUST_COMMIT"
        git -C "$OPT_CHECKOUT" checkout -q FETCH_HEAD
    else
        printf '[ui] using existing rust-lang/rust checkout: %s\n' "$OPT_CHECKOUT"
    fi
    OPT_CHECKOUT="$(cd "$OPT_CHECKOUT" && pwd)"

    local ct_target="${OPT_CHECKOUT}/.whizzler-compiletest-target"
    COMPILETEST_EXE="${ct_target}/release/compiletest"
    if [ ! -x "$COMPILETEST_EXE" ]; then
        printf '[ui] compiling upstream compiletest...\n'
        (
            env RUSTC_BOOTSTRAP=1 \
                "$CARGO_TOOL" build \
                    --release \
                    --manifest-path "${OPT_CHECKOUT}/src/tools/compiletest/Cargo.toml" \
                    --target-dir "$ct_target" \
                    -j "$OPT_JOBS"
        ) 2>&1 | tee "${LOGS_DIR}/compiletest-build.log"
    fi

    CC_TOOL="${CC:-$(command -v cc || command -v clang || command -v gcc || true)}"
    CXX_TOOL="${CXX:-$(command -v c++ || command -v clang++ || command -v g++ || true)}"
    PY_TOOL="$(command -v python3 || command -v python || true)"
    [ -n "$CC_TOOL" ] || die "C compiler required for UI helpers" 1
    [ -n "$CXX_TOOL" ] || die "C++ compiler required for compiletest" 1
    [ -n "$PY_TOOL" ] || die "Python 3 required for compiletest and report parsing" 1

    UI_NATIVE_DIR="${OPT_WORKDIR}/ui-helpers"
    mkdir -p "$UI_NATIVE_DIR"
    "$CC_TOOL" -O2 -c "${OPT_CHECKOUT}/tests/auxiliary/rust_test_helpers.c" -o "${UI_NATIVE_DIR}/rust_test_helpers.o"
    ar rcs "${UI_NATIVE_DIR}/librust_test_helpers.a" "${UI_NATIVE_DIR}/rust_test_helpers.o"

    UI_DEADLINE_EXE="${OPT_WORKDIR}/wz-exec-deadline"
    emit_deadline_runner "${OPT_WORKDIR}/wz_exec_deadline.c" "$UI_DEADLINE_EXE" "$CC_TOOL"

    # Assemble filtered sysroot overlay so compiletest avoids duplicate rustc-dev .rmeta entries.
    STAGE_UI_SYSROOT="${OPT_WORKDIR}/ui-sysroot"
    rm -rf "$STAGE_UI_SYSROOT"
    local overlay_lib="${STAGE_UI_SYSROOT}/lib/rustlib/${TRIPLE}/lib"
    mkdir -p "$overlay_lib"

    local entry item name stem
    for entry in bin libexec share etc; do
        if [ -e "${SYSROOT_BASE}/${entry}" ]; then
            ln -s "${SYSROOT_BASE}/${entry}" "${STAGE_UI_SYSROOT}/${entry}"
        fi
    done

    for item in "${SYSROOT_BASE}/lib/"*; do
        name="$(basename "$item")"
        if [ "$name" != "rustlib" ]; then
            ln -s "$item" "${STAGE_UI_SYSROOT}/lib/${name}"
        fi
    done

    if [ -d "${SYSROOT_BASE}/lib/rustlib/src" ]; then
        ln -s "${SYSROOT_BASE}/lib/rustlib/src" "${STAGE_UI_SYSROOT}/lib/rustlib/src"
    else
        mkdir -p "${STAGE_UI_SYSROOT}/lib/rustlib/src"
        ln -s "$OPT_CHECKOUT" "${STAGE_UI_SYSROOT}/lib/rustlib/src/rust"
    fi

    if [ -d "${SYSROOT_BASE}/lib/rustlib/${TRIPLE}/bin" ]; then
        ln -s "${SYSROOT_BASE}/lib/rustlib/${TRIPLE}/bin" "${STAGE_UI_SYSROOT}/lib/rustlib/${TRIPLE}/bin"
    fi

    for item in "${SYSROOT_BASE}/lib/rustlib/${TRIPLE}/lib/"*; do
        name="$(basename "$item")"
        if [ "${name%.rmeta}" != "$name" ]; then
            stem="${name%.rmeta}"
            [ -e "${SYSROOT_BASE}/lib/rustlib/${TRIPLE}/lib/${stem}.rlib" ] || continue
        fi
        ln -s "$item" "${overlay_lib}/${name}"
    done
}

classify_ui_results() {
    local log_file="$1"
    local out_file="$2"
    "$PY_TOOL" - "$log_file" "$out_file" <<'PYCODE'
import collections
import json
import re
import sys

log_path, report_path = sys.argv[1], sys.argv[2]

LLVM_ONLY_REGEX = re.compile(
    "|".join([
        r"llvm-args", r"sanitizer", r"\bcfi\b", r"\bkcfi\b", r"control-flow-guard",
        r"allow-partial-mitigations", r"equal-pointers-unequal", r"\bsve\b",
        r"scalable-vectors", r"darwin-objc", r"\bobjc\b", r"instrument-coverage",
        r"profile-generate", r"profile-use", r"embed-bitcode", r"emit=llvm",
        r"llvm-ir", r"llvm-bc", r"llvm-passes", r"llvm-intrinsic",
        r"invalid-llvm-target", r"remark-flag", r"branch-protection",
        r"patchable-function", r"virtual-function-elimination", r"cross-lang-lto",
        r"linker-plugin-lto", r"enzyme", r"autodiff", r"offload", r"hwaddress",
        r"memtag", r"safestack", r"shadow-call-stack", r"stack-protector",
        r"spectre", r"retpoline", r"direct-access-external-data",
        r"codegen-backend=llvm", r"needs-llvm", r"llvm_asm", r"emscripten",
        r"inline-asm-clobber", r"cfi-normalize-integers", r"missing-plusminus",
    ]),
    re.IGNORECASE,
)

CRASH_REGEX = re.compile(
    r"signal:\s*(?:4|6|8|10|11)\b|SIGSEGV|SIGILL|SIGABRT|SIGBUS|SIGFPE|"
    r"Segmentation fault|Illegal instruction|Bus error"
)

ok_n = bad_n = skip_n = suite_n = 0
failures = {}

with open(log_path, "r", encoding="utf-8", errors="replace") as stream:
    for raw in stream:
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        kind = rec.get("type")
        event = rec.get("event")
        if kind == "suite" and event in ("ok", "failed"):
            ok_n += int(rec.get("passed", 0))
            bad_n += int(rec.get("failed", 0))
            skip_n += int(rec.get("ignored", 0))
            suite_n += 1
        elif kind == "test" and event == "failed":
            label = rec.get("name", "")
            if label.startswith("[ui] "):
                label = label[5:]
            failures[label] = rec.get("stdout") or rec.get("message") or ""

order = ("ICE", "crash/signal", "timeout", "expected-llvm-only", "other")
buckets = collections.defaultdict(list)

for name in sorted(failures):
    body = failures[name]
    low = body.lower()
    stderr_mismatch = "The actual stderr differed from the expected stderr" in body
    if not stderr_mismatch and (
        "internal compiler error" in low
        or "thread 'rustc' panicked" in body
        or "the compiler unexpectedly panicked" in body
    ):
        buckets["ICE"].append(name)
    elif (
        "wz-exec-deadline: exceeded" in body
        or "exit status: 124" in body
    ):
        buckets["timeout"].append(name)
    elif not stderr_mismatch and CRASH_REGEX.search(body):
        buckets["crash/signal"].append(name)
    elif LLVM_ONLY_REGEX.search(name + "\n" + body):
        buckets["expected-llvm-only"].append(name)
    else:
        buckets["other"].append(name)

with open(report_path, "w", encoding="utf-8") as report:
    report.write(f"Classified UI failures: {len(failures)}\n")
    for bucket in order:
        entries = buckets.get(bucket, [])
        report.write(f"  {bucket}: {len(entries)}\n")
        for entry in entries:
            report.write(f"    - {entry}\n")

print(f"{ok_n} {bad_n} {skip_n} {suite_n}")
print(", ".join(f"{b}={len(buckets.get(b, []))}" for b in order))
PYCODE
}

launch_ui_variant() {
    local variant="$1"
    local log_file="${LOGS_DIR}/ui-${variant}.log"
    local cls_file="${LOGS_DIR}/ui-${variant}-failures.txt"
    local build_dir="${OPT_WORKDIR}/ui-build-${variant}"
    local tmp_dir="${OPT_WORKDIR}/tmp"
    local t0 t1 elapsed rc=0
    local ok bad skip suites executed pct status parsed breakdown

    mkdir -p "${build_dir}/ui" "$tmp_dir"
    printf '[ui:%s] launching compiletest (jobs=%s, deadline=%ss, WHIZZLER_STRICT=1)...\n' \
        "$variant" "$OPT_JOBS" "$OPT_TIMEOUT"

    local path_args=(
        --rustc-path "${STAGE_UI_SYSROOT}/bin/rustc"
        --cargo-path "$CARGO_TOOL"
        --python "$PY_TOOL"
        --compile-lib-path "${STAGE_UI_SYSROOT}/lib"
        --run-lib-path "${STAGE_UI_SYSROOT}/lib/rustlib/${TRIPLE}/lib"
        --sysroot-base "$STAGE_UI_SYSROOT"
        --src-root "$OPT_CHECKOUT"
        --src-test-suite-root "${OPT_CHECKOUT}/tests/ui"
        --build-root "$build_dir"
        --build-test-suite-root "${build_dir}/ui"
        --minicore-path "${OPT_CHECKOUT}/tests/auxiliary/minicore.rs"
    )

    local config_args=(
        --mode ui
        --suite ui
        --stage 2
        --stage-id "stage2-${TRIPLE}"
        --channel nightly
        --nightly-branch main
        --git-merge-commit-email bors@rust-lang.org
        --llvm-components ""
        --cc "$CC_TOOL"
        --cxx "$CXX_TOOL"
        --cflags ""
        --cxxflags ""
    )

    local exec_args=(
        --host "$TRIPLE"
        --target "$TRIPLE"
        --jobs "$OPT_JOBS"
        --override-codegen-backend "$OPT_PLUGIN"
        --with-std-remap-debuginfo
        --runner "${UI_DEADLINE_EXE} ${OPT_TIMEOUT}"
        --host-rustcflags "-Crpath"
        --host-rustcflags "-Lnative=${UI_NATIVE_DIR}"
        --target-rustcflags "-Crpath"
        --target-rustcflags "-Lnative=${UI_NATIVE_DIR}"
    )

    local extra_args=()
    [ -n "$LLVM_VER" ] && extra_args+=(--llvm-version "$LLVM_VER")
    [ -x "${STAGE_UI_SYSROOT}/bin/rustdoc" ] && extra_args+=(--rustdoc-path "${STAGE_UI_SYSROOT}/bin/rustdoc")
    [ "$variant" = "static" ] && extra_args+=(--target-rustcflags "-Cprefer-dynamic=no")
    [ -n "$OPT_UI_FILTER" ] && extra_args+=("$OPT_UI_FILTER")

    t0="$(date +%s)"
    (
        env RUST_TEST_TMPDIR="$tmp_dir" \
            WHIZZLER_STRICT=1 \
            "$COMPILETEST_EXE" \
            "${path_args[@]}" \
            "${config_args[@]}" \
            "${exec_args[@]}" \
            ${extra_args[@]+"${extra_args[@]}"}
    ) >"$log_file" 2>&1 || rc=$?
    t1="$(date +%s)"
    elapsed="$((t1 - t0))"

    parsed="$(classify_ui_results "$log_file" "$cls_file")"
    read -r ok bad skip suites <<UITALLY
$(printf '%s\n' "$parsed" | awk 'NR==1')
UITALLY
    breakdown="$(printf '%s\n' "$parsed" | awk 'NR==2')"
    executed="$((ok + bad))"
    pct="$(format_rate "$ok" "$executed")"

    if [ "$rc" -eq 0 ] && [ "$bad" -eq 0 ] && [ "$suites" -gt 0 ]; then
        status="PASS"
    elif [ "$OPT_ALLOW_UI_FAIL" -eq 1 ] && [ "$suites" -gt 0 ]; then
        status="WARN"
    else
        status="FAIL"
        EXIT_STATUS=1
    fi

    printf '  ui (%s): %s (%s passed, %s failed, %s ignored, executed=%s, rate=%s, %ss)\n' \
        "$variant" "$status" "$ok" "$bad" "$skip" "$executed" "$pct" "$elapsed"
    printf '  breakdown (%s): %s\n' "$variant" "$breakdown"
    printf '  artifacts: %s | %s\n' "$log_file" "$cls_file"

    if [ "$variant" = "default" ]; then
        RES_UIDEF_RAN=1; RES_UIDEF_OK="$ok"; RES_UIDEF_BAD="$bad"; RES_UIDEF_SKIP="$skip"
        RES_UIDEF_ST="$status"; RES_UIDEF_S="$elapsed"; RES_UIDEF_PCT="$pct"
    else
        RES_UISTAT_RAN=1; RES_UISTAT_OK="$ok"; RES_UISTAT_BAD="$bad"; RES_UISTAT_SKIP="$skip"
        RES_UISTAT_ST="$status"; RES_UISTAT_S="$elapsed"; RES_UISTAT_PCT="$pct"
    fi
}

run_suite_ui() {
    bootstrap_ui_runner
    case "$OPT_UI_MODE" in
        default) launch_ui_variant default ;;
        static)  launch_ui_variant static ;;
        both)    launch_ui_variant default; launch_ui_variant static ;;
    esac
}

case "$OPT_SUITE" in
    core)   run_suite_core ;;
    alloc)  run_suite_alloc ;;
    std)    run_suite_std ;;
    stdlib) run_suite_core; run_suite_alloc; run_suite_std ;;
    ui)     run_suite_ui ;;
    all)    run_suite_core; run_suite_alloc; run_suite_std; run_suite_ui ;;
esac

RUN_END="$(date +%s)"
WALL_TOTAL="$((RUN_END - RUN_BEGIN))"
SUM_OK="$((RES_CORE_OK + RES_ALLOC_OK + RES_STD_OK + RES_UIDEF_OK + RES_UISTAT_OK))"
SUM_BAD="$((RES_CORE_BAD + RES_ALLOC_BAD + RES_STD_BAD + RES_UIDEF_BAD + RES_UISTAT_BAD))"
SUM_SKIP="$((RES_CORE_SKIP + RES_ALLOC_SKIP + RES_STD_SKIP + RES_UIDEF_SKIP + RES_UISTAT_SKIP))"
SUM_EXEC="$((SUM_OK + SUM_BAD))"
SUM_RATE="$(format_rate "$SUM_OK" "$SUM_EXEC")"
FINAL_LABEL="PASS"
[ "$EXIT_STATUS" -ne 0 ] && FINAL_LABEL="FAIL"

printf '\nSummary (%s)\n' "$TRIPLE"
printf '%-14s %-7s %8s %8s %8s %9s %8s\n' "Suite" "Result" "Passed" "Failed" "Ignored" "Rate" "Secs"
[ "$RES_CORE_RAN" -eq 1 ]   && printf '%-14s %-7s %8d %8d %8d %9s %8d\n' "libcore"      "$RES_CORE_ST"   "$RES_CORE_OK"   "$RES_CORE_BAD"   "$RES_CORE_SKIP"   "$(format_rate "$RES_CORE_OK" "$((RES_CORE_OK + RES_CORE_BAD))")"   "$RES_CORE_S"
[ "$RES_ALLOC_RAN" -eq 1 ]  && printf '%-14s %-7s %8d %8d %8d %9s %8d\n' "liballoc"     "$RES_ALLOC_ST"  "$RES_ALLOC_OK"  "$RES_ALLOC_BAD"  "$RES_ALLOC_SKIP"  "$(format_rate "$RES_ALLOC_OK" "$((RES_ALLOC_OK + RES_ALLOC_BAD))")" "$RES_ALLOC_S"
[ "$RES_STD_RAN" -eq 1 ]    && printf '%-14s %-7s %8d %8d %8d %9s %8d\n' "libstd"       "$RES_STD_ST"    "$RES_STD_OK"    "$RES_STD_BAD"    "$RES_STD_SKIP"    "$(format_rate "$RES_STD_OK" "$((RES_STD_OK + RES_STD_BAD))")"       "$RES_STD_S"
[ "$RES_UIDEF_RAN" -eq 1 ]  && printf '%-14s %-7s %8d %8d %8d %9s %8d\n' "ui-default"   "$RES_UIDEF_ST"  "$RES_UIDEF_OK"  "$RES_UIDEF_BAD"  "$RES_UIDEF_SKIP"  "$RES_UIDEF_PCT"  "$RES_UIDEF_S"
[ "$RES_UISTAT_RAN" -eq 1 ] && printf '%-14s %-7s %8d %8d %8d %9s %8d\n' "ui-static"    "$RES_UISTAT_ST" "$RES_UISTAT_OK" "$RES_UISTAT_BAD" "$RES_UISTAT_SKIP" "$RES_UISTAT_PCT" "$RES_UISTAT_S"
printf '%-14s %-7s %8d %8d %8d %9s %8d\n' "TOTAL" "$FINAL_LABEL" "$SUM_OK" "$SUM_BAD" "$SUM_SKIP" "$SUM_RATE" "$WALL_TOTAL"
if [ "$DO_STDLIB" -eq 1 ]; then
    printf 'sysroot=%ss total=%ss\n' "$SYSROOT_WALL" "$WALL_TOTAL"
else
    printf 'total=%ss\n' "$WALL_TOTAL"
fi

if [ -n "$OPT_SUMMARY_MD" ]; then
    mkdir -p "$(dirname "$OPT_SUMMARY_MD")"
    {
        printf '# Whizzler Verification Report\n\n'
        printf 'Target: `%s` | Toolchain: `%s` (`%s`) | Wall: %ss\n' "$TRIPLE" "$OPT_TOOLCHAIN" "$RUST_COMMIT" "$WALL_TOTAL"
        [ "$DO_STDLIB" -eq 1 ] && printf 'Sysroot build: %ss\n' "$SYSROOT_WALL"
        printf '\n| Suite | Result | Passed | Failed | Ignored | Rate | Seconds |\n'
        for _col in 1 2 3 4 5 6 7; do printf '| --- '; done
        printf '|\n'
        [ "$RES_CORE_RAN" -eq 1 ]   && printf '| libcore | %s | %d | %d | %d | %s | %ds |\n' "$RES_CORE_ST" "$RES_CORE_OK" "$RES_CORE_BAD" "$RES_CORE_SKIP" "$(format_rate "$RES_CORE_OK" "$((RES_CORE_OK + RES_CORE_BAD))")" "$RES_CORE_S"
        [ "$RES_ALLOC_RAN" -eq 1 ]  && printf '| liballoc | %s | %d | %d | %d | %s | %ds |\n' "$RES_ALLOC_ST" "$RES_ALLOC_OK" "$RES_ALLOC_BAD" "$RES_ALLOC_SKIP" "$(format_rate "$RES_ALLOC_OK" "$((RES_ALLOC_OK + RES_ALLOC_BAD))")" "$RES_ALLOC_S"
        [ "$RES_STD_RAN" -eq 1 ]    && printf '| libstd | %s | %d | %d | %d | %s | %ds |\n' "$RES_STD_ST" "$RES_STD_OK" "$RES_STD_BAD" "$RES_STD_SKIP" "$(format_rate "$RES_STD_OK" "$((RES_STD_OK + RES_STD_BAD))")" "$RES_STD_S"
        [ "$RES_UIDEF_RAN" -eq 1 ]  && printf '| tests/ui (default) | %s | %d | %d | %d | %s | %ds |\n' "$RES_UIDEF_ST" "$RES_UIDEF_OK" "$RES_UIDEF_BAD" "$RES_UIDEF_SKIP" "$RES_UIDEF_PCT" "$RES_UIDEF_S"
        [ "$RES_UISTAT_RAN" -eq 1 ] && printf '| tests/ui (static) | %s | %d | %d | %d | %s | %ds |\n' "$RES_UISTAT_ST" "$RES_UISTAT_OK" "$RES_UISTAT_BAD" "$RES_UISTAT_SKIP" "$RES_UISTAT_PCT" "$RES_UISTAT_S"
        printf '| TOTAL | %s | %d | %d | %d | %s | %ds |\n' "$FINAL_LABEL" "$SUM_OK" "$SUM_BAD" "$SUM_SKIP" "$SUM_RATE" "$WALL_TOTAL"
    } > "$OPT_SUMMARY_MD"
    printf 'wrote markdown summary: %s\n' "$OPT_SUMMARY_MD"
fi

exit "$EXIT_STATUS"
