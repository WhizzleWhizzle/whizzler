#!/usr/bin/env sh
# Whizzler v2 installer for Linux (x86_64, aarch64) and macOS (aarch64, x86_64).
#
# Usage:
#   curl -fsSL https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.sh | sh
#
# Environment overrides:
#   WHIZZLER_HOME           Install directory (default: "$HOME/.whizzler")
#   WHIZZLER_VERSION        Release tag (e.g. "v2.0.0"), "latest" (default), or "nightly"
#   WHIZZLER_KIT_REPO       GitHub "owner/repo" (default: "WhizzleWhizzle/whizzler")
#   WHIZZLER_SKIP_TOOLCHAIN Set to 1 to skip installing the manifest's rustup toolchain
#   WHIZZLER_NO_MODIFY_PATH Set to 1 to skip printing/updating shell PATH hints

set -eu

REPO="${WHIZZLER_KIT_REPO:-WhizzleWhizzle/whizzler}"
INSTALL_HOME="${WHIZZLER_HOME:-$HOME/.whizzler}"
REQUESTED_VERSION="${WHIZZLER_VERSION:-latest}"
SKIP_TOOLCHAIN="${WHIZZLER_SKIP_TOOLCHAIN:-0}"

say() {
    printf '[whizzler install] %s\n' "$*"
}

die() {
    printf '[whizzler install] error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "required command '$1' is not on PATH"
}

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os" in
        Linux)
            case "$arch" in
                x86_64|amd64) printf 'x86_64-unknown-linux-gnu' ;;
                aarch64|arm64) printf 'aarch64-unknown-linux-gnu' ;;
                *) die "unsupported Linux architecture: $arch" ;;
            esac
            ;;
        Darwin)
            case "$arch" in
                arm64|aarch64) printf 'aarch64-apple-darwin' ;;
                x86_64) printf 'x86_64-apple-darwin' ;;
                *) die "unsupported macOS architecture: $arch" ;;
            esac
            ;;
        *)
            die "unsupported operating system: $os (on Windows, use scripts/install.ps1)"
            ;;
    esac
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print tolower($1)}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print tolower($1)}'
    else
        die "neither 'sha256sum' nor 'shasum' is available to verify checksums"
    fi
}

resolve_tag() {
    case "$REQUESTED_VERSION" in
        latest)
            api="https://api.github.com/repos/$REPO/releases/latest"
            tag="$(curl -fsSL --proto '=https' --tlsv1.2 -H 'Accept: application/vnd.github+json' "$api" \
                | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
            [ -n "$tag" ] || die "could not determine latest release tag from $api"
            printf '%s' "$tag"
            ;;
        nightly)
            api="https://api.github.com/repos/$REPO/releases?per_page=30"
            tag="$(curl -fsSL --proto '=https' --tlsv1.2 -H 'Accept: application/vnd.github+json' "$api" \
                | tr '\n' ' ' \
                | sed 's/},{/}\n{/g' \
                | grep '"prerelease"[[:space:]]*:[[:space:]]*true' \
                | grep -v '"draft"[[:space:]]*:[[:space:]]*true' \
                | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
            [ -n "$tag" ] || die "no prerelease/nightly release found in $REPO"
            printf '%s' "$tag"
            ;;
        *)
            printf '%s' "$REQUESTED_VERSION"
            ;;
    esac
}

main() {
    need_cmd curl
    need_cmd tar

    target="$(detect_target)"
    tag="$(resolve_tag)"
    archive="whizzler-${tag}-${target}.tar.gz"
    base_url="https://github.com/${REPO}/releases/download/${tag}"

    umask 077
    staging="$(mktemp -d "${TMPDIR:-/tmp}/whizzler-install.XXXXXX")"
    trap 'rm -rf "$staging"' EXIT INT TERM

    say "Downloading ${archive} (${tag}) from ${REPO}..."
    curl -fsSL --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 60 \
        -o "${staging}/SHA256SUMS.txt" "${base_url}/SHA256SUMS.txt" \
        || die "failed to download ${base_url}/SHA256SUMS.txt"
    curl -fsSL --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 900 \
        -o "${staging}/${archive}" "${base_url}/${archive}" \
        || die "failed to download ${base_url}/${archive}"

    expected="$(awk -v name="$archive" '{ f=$2; sub(/^\*/, "", f); if (f == name) { print tolower($1); exit } }' "${staging}/SHA256SUMS.txt")"
    [ -n "$expected" ] || die "${archive} not listed in SHA256SUMS.txt"
    actual="$(sha256_of "${staging}/${archive}")"
    if [ "$expected" != "$actual" ]; then
        die "SHA-256 checksum mismatch for ${archive} (expected ${expected}, got ${actual})"
    fi
    say "SHA-256 verified (${actual})."

    mkdir -p "${staging}/unpacked"
    tar -xzf "${staging}/${archive}" -C "${staging}/unpacked"

    [ -x "${staging}/unpacked/bin/whizzler" ] || chmod 0755 "${staging}/unpacked/bin/whizzler"
    "${staging}/unpacked/bin/whizzler" -vV >/dev/null || die "downloaded whizzler binary failed -vV check"

    mkdir -p "${INSTALL_HOME}/bin" "${INSTALL_HOME}/backend"
    chmod 0700 "${INSTALL_HOME}"

    # Atomic replace of bin/, backend/, manifest.json, and LICENSE.
    for rel in bin backend; do
        for src in "${staging}/unpacked/${rel}"/*; do
            [ -e "$src" ] || continue
            leaf="$(basename "$src")"
            tmp_dst="${INSTALL_HOME}/${rel}/.${leaf}.new.$$"
            cp -p "$src" "$tmp_dst"
            case "$leaf" in
                *.rustc-version) chmod 0644 "$tmp_dst" ;;
                *) chmod 0755 "$tmp_dst" ;;
            esac
            mv -f "$tmp_dst" "${INSTALL_HOME}/${rel}/${leaf}"
        done
    done
    for doc in manifest.json LICENSE; do
        if [ -f "${staging}/unpacked/${doc}" ]; then
            cp "${staging}/unpacked/${doc}" "${INSTALL_HOME}/.${doc}.new.$$"
            chmod 0644 "${INSTALL_HOME}/.${doc}.new.$$"
            mv -f "${INSTALL_HOME}/.${doc}.new.$$" "${INSTALL_HOME}/${doc}"
        fi
    done

    if [ "$(uname -s)" = "Darwin" ] && command -v codesign >/dev/null 2>&1; then
        codesign --force --sign - "${INSTALL_HOME}/bin/whizzler" >/dev/null 2>&1 || true
        [ -f "${INSTALL_HOME}/bin/whizzler-cc" ] && codesign --force --sign - "${INSTALL_HOME}/bin/whizzler-cc" >/dev/null 2>&1 || true
        [ -f "${INSTALL_HOME}/bin/metal-tscc" ] && codesign --force --sign - "${INSTALL_HOME}/bin/metal-tscc" >/dev/null 2>&1 || true
        [ -f "${INSTALL_HOME}/bin/whizzlerd-v2" ] && codesign --force --sign - "${INSTALL_HOME}/bin/whizzlerd-v2" >/dev/null 2>&1 || true
        [ -f "${INSTALL_HOME}/backend/librustc_codegen_whizzler_v2.dylib" ] && codesign --force --sign - "${INSTALL_HOME}/backend/librustc_codegen_whizzler_v2.dylib" >/dev/null 2>&1 || true
    fi

    if [ "$SKIP_TOOLCHAIN" != "1" ] && [ -f "${INSTALL_HOME}/manifest.json" ] && command -v rustup >/dev/null 2>&1; then
        tc="$(sed -n 's/.*"rustc_toolchain"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "${INSTALL_HOME}/manifest.json" | head -n 1)"
        if [ -n "$tc" ]; then
            say "Ensuring Rust toolchain ${tc} is installed..."
            rustup toolchain install "$tc" --profile minimal --no-self-update -c rustc-dev -c rust-src -c llvm-tools
        fi
    fi

    say "Installed Whizzler ${tag} to ${INSTALL_HOME}."
    "${INSTALL_HOME}/bin/whizzler" -vV
    if [ "${WHIZZLER_NO_MODIFY_PATH:-0}" != "1" ]; then
        case ":${PATH}:" in
            *":${INSTALL_HOME}/bin:"*) ;;
            *)
                say "Add Whizzler to your PATH:"
                printf '  export PATH="%s/bin:$PATH"\n' "$INSTALL_HOME"
                ;;
        esac
    fi
}

main "$@"
