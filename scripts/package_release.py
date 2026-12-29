#!/usr/bin/env python3
"""Deterministic release archive packager & SHA256SUMS generator for Whizzler v2.

Matches the exact contract consumed by `whizzler kit upgrade`, `whizzler -vV`,
and on-demand thin-adapter fetching (`TS-1603`):
  - Base archive filename: `whizzler-<tag>-<target>.tar.gz`
    Layout inside base archive:
      bin/whizzler[.exe]
      bin/whizzlerd-v2[.exe]
      backend/<plugin_dylib>
      backend/<plugin_stem>.rustc-version
      backend/<core_lib>                 (when --core-lib is supplied)
      backend/core.manifest.json         (when --core-lib is supplied)
      backend/adapter.manifest.json      (when --core-lib is supplied)
      backend/adapters.json              (when adapter metadata is supplied)
      manifest.json
      LICENSE
  - Thin per-toolchain adapter archive: `whizzler-adapter-<tag>-<tc>-<target>.tar.gz`
    Layout inside thin adapter archive (ZERO duplicate `libwhizzler_core`):
      backend/<tc>/<plugin_dylib>
      backend/<tc>/<plugin_stem>.rustc-version
      backend/<tc>/adapter.manifest.json
      backend/<tc>/whizzlerd-v2[.exe]
  - Checksums file: `SHA256SUMS.txt` (`<64-char-hex>  <filename>`)

Usage:
  python3 scripts/package_release.py package \
      --tag v2.0.0 --target x86_64-unknown-linux-gnu --channel stable \
      --sha <git-sha> --toolchain nightly-2026-11-13 \
      --whizzler target/release/whizzler \
      --whizzlerd v2/crates/wz-mir/target/release/whizzlerd-v2 \
      --plugin v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.so \
      --core-lib v2/crates/wz-core/target/release/libwhizzler_core.so \
      --rustc-vv-file rustc-vv.txt --out-dir dist

  python3 scripts/package_release.py package-adapter \
      --tag v2.0.0 --target x86_64-unknown-linux-gnu --toolchain 1.100.1 \
      --core-abi-version 1 \
      --plugin adapter/librustc_codegen_whizzler_v2.so \
      --whizzlerd adapter/whizzlerd-v2 \
      --rustc-vv-file rustc-vv-1.100.1.txt --out-dir dist \
      --meta-out dist/adapter-1.100.1.json

  python3 scripts/package_release.py checksums --dir dist
  python3 scripts/package_release.py --self-test
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import struct
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request

KNOWN_TARGETS = {
    "x86_64-unknown-linux-gnu": (
        "whizzler",
        "whizzlerd-v2",
        "librustc_codegen_whizzler_v2.so",
        "libwhizzler_core.so",
    ),
    "aarch64-unknown-linux-gnu": (
        "whizzler",
        "whizzlerd-v2",
        "librustc_codegen_whizzler_v2.so",
        "libwhizzler_core.so",
    ),
    "aarch64-apple-darwin": (
        "whizzler",
        "whizzlerd-v2",
        "librustc_codegen_whizzler_v2.dylib",
        "libwhizzler_core.dylib",
    ),
    "x86_64-apple-darwin": (
        "whizzler",
        "whizzlerd-v2",
        "librustc_codegen_whizzler_v2.dylib",
        "libwhizzler_core.dylib",
    ),
    "x86_64-pc-windows-msvc": (
        "whizzler.exe",
        "whizzlerd-v2.exe",
        "rustc_codegen_whizzler_v2.dll",
        "whizzler_core.dll",
    ),
}

CORE_LIB_NAMES = frozenset({
    "libwhizzler_core.so",
    "libwhizzler_core.dylib",
    "whizzler_core.dll",
})

SUPPORTED_ADAPTER_TOOLCHAINS = (
    "1.99.1",
    "1.100.1",
    "1.101.0",
    "nightly-2026-11-13",
)

DRIVER_TAG_RE = re.compile(rb"rustc_driver-[0-9a-fA-F]{8,}")

# Pure-Python BLAKE3 reference implementation (zero third-party pip dependencies).
_B3_IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
_B3_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START = 1 << 0
_B3_CHUNK_END = 1 << 1
_B3_PARENT = 1 << 2
_B3_ROOT = 1 << 3


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _b3_g(s: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[a] = (s[a] + s[b] + mx) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + my) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 7)


def _b3_compress(cv: tuple[int, ...], block: bytes, counter: int, block_len: int, flags: int) -> list[int]:
    m = list(struct.unpack("<16I", block))
    s = [
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _B3_IV[0], _B3_IV[1], _B3_IV[2], _B3_IV[3],
        counter & 0xFFFFFFFF,
        (counter >> 32) & 0xFFFFFFFF,
        block_len,
        flags,
    ]
    for r in range(7):
        _b3_g(s, 0, 4, 8, 12, m[0], m[1])
        _b3_g(s, 1, 5, 9, 13, m[2], m[3])
        _b3_g(s, 2, 6, 10, 14, m[4], m[5])
        _b3_g(s, 3, 7, 11, 15, m[6], m[7])
        _b3_g(s, 0, 5, 10, 15, m[8], m[9])
        _b3_g(s, 1, 6, 11, 12, m[10], m[11])
        _b3_g(s, 2, 7, 8, 13, m[12], m[13])
        _b3_g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in _B3_PERM]
    for i in range(8):
        s[i] ^= s[i + 8]
        s[i + 8] ^= cv[i]
    return s


def _b3_chunk_output(chunk: bytes, chunk_counter: int) -> tuple[tuple[int, ...], bytes, int, int, int]:
    cv = _B3_IV
    if not chunk:
        return (cv, b"\x00" * 64, chunk_counter, 0, _B3_CHUNK_START | _B3_CHUNK_END)
    blocks_compressed = 0
    pos = 0
    n = len(chunk)
    while n - pos > 64:
        block = chunk[pos : pos + 64]
        flags = _B3_CHUNK_START if blocks_compressed == 0 else 0
        cv = tuple(_b3_compress(cv, block, chunk_counter, 64, flags)[:8])
        blocks_compressed += 1
        pos += 64
    rem = chunk[pos:]
    padded = rem + b"\x00" * (64 - len(rem))
    flags = (_B3_CHUNK_START if blocks_compressed == 0 else 0) | _B3_CHUNK_END
    return (cv, padded, chunk_counter, len(rem), flags)


def _b3_parent_output(left_cv: tuple[int, ...], right_cv: tuple[int, ...]) -> tuple[tuple[int, ...], bytes, int, int, int]:
    block = struct.pack("<16I", *(left_cv + right_cv))
    return (_B3_IV, block, 0, 64, _B3_PARENT)


def blake3_bytes(data: bytes) -> str:
    """Computes the 64-character lowercase hex BLAKE3 digest of `data`."""
    cv_stack: list[tuple[int, ...]] = []
    chunk_counter = 0
    n = len(data)
    if n <= 1024:
        cv, block, ctr, blen, flags = _b3_chunk_output(data, 0)
        words = _b3_compress(cv, block, ctr, blen, flags | _B3_ROOT)[:8]
        return struct.pack("<8I", *words).hex()

    pos = 0
    while n - pos > 1024:
        cv, block, ctr, blen, flags = _b3_chunk_output(data[pos : pos + 1024], chunk_counter)
        new_cv = tuple(_b3_compress(cv, block, ctr, blen, flags)[:8])
        chunk_counter += 1
        total_chunks = chunk_counter
        while (total_chunks & 1) == 0:
            left = cv_stack.pop()
            p_cv, p_block, p_ctr, p_len, p_flags = _b3_parent_output(left, new_cv)
            new_cv = tuple(_b3_compress(p_cv, p_block, p_ctr, p_len, p_flags)[:8])
            total_chunks >>= 1
        cv_stack.append(new_cv)
        pos += 1024

    out = _b3_chunk_output(data[pos:], chunk_counter)
    while cv_stack:
        cur_cv = tuple(_b3_compress(*out)[:8])
        left = cv_stack.pop()
        out = _b3_parent_output(left, cur_cv)
    words = _b3_compress(out[0], out[1], out[2], out[3], out[4] | _B3_ROOT)[:8]
    return struct.pack("<8I", *words).hex()


def blake3_file(path: pathlib.Path) -> str:
    return blake3_bytes(path.read_bytes())


def extract_driver_tag(data: bytes) -> str | None:
    m = DRIVER_TAG_RE.search(data)
    return m.group(0).decode("ascii") if m else None


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def vv_marker_name(plugin_name: str) -> str:
    """Matches `Path::with_extension("rustc-version")` in plugin_file.rs."""
    stem = pathlib.PurePosixPath(plugin_name).stem
    return f"{stem}.rustc-version"


def build_core_manifest(*, core_abi_version: int, core_blake3: str) -> bytes:
    payload = {
        "core_abi_version": int(core_abi_version),
        "core_blake3": core_blake3.lower(),
    }
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def build_adapter_manifest(
    *,
    core_abi_version: int,
    toolchain: str,
    driver_tag: str | None,
) -> bytes:
    payload: dict[str, object] = {
        "core_abi_version": int(core_abi_version),
        "toolchain": toolchain,
    }
    if driver_tag:
        payload["driver_tag"] = driver_tag
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def build_manifest(
    *,
    tag: str,
    git_sha: str,
    channel: str,
    target: str,
    toolchain: str,
    epoch: int,
    core_abi_version: int | None = None,
    core_blake3: str | None = None,
    adapters: dict[str, dict[str, object]] | None = None,
) -> bytes:
    built_at = datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
    # Keep `rustc_toolchains` scoped strictly to the base archive's bundled toolchain so
    # `whizzler kit upgrade` does not force every user to install all thin-adapter toolchains.
    payload: dict[str, object] = {
        "version": tag,
        "git_sha": git_sha,
        "channel": channel,
        "target": target,
        "built_at": built_at,
        "rustc_toolchain": toolchain,
        "rustc_toolchains": [toolchain],
    }
    if core_abi_version is not None:
        payload["core_abi_version"] = int(core_abi_version)
    if core_blake3 is not None:
        payload["core_blake3"] = core_blake3.lower()
    if adapters:
        payload["adapters"] = {tc: adapters[tc] for tc in sorted(adapters)}
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def build_adapters_catalog(
    *,
    tag: str,
    target: str,
    core_abi_version: int | None,
    core_blake3: str | None,
    adapters: dict[str, dict[str, object]],
) -> bytes:
    payload: dict[str, object] = {
        "version": tag,
        "target": target,
        "adapters": {tc: adapters[tc] for tc in sorted(adapters)},
    }
    if core_abi_version is not None:
        payload["core_abi_version"] = int(core_abi_version)
    if core_blake3 is not None:
        payload["core_blake3"] = core_blake3.lower()
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def build_vv_marker(rustc_vv: str, toolchain: str) -> bytes:
    body = rustc_vv.rstrip("\r\n")
    return f"{body}\ntoolchain: {toolchain}\n".encode("utf-8")


def add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int, mtime: int) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = mode
    info.mtime = mtime
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tf.addfile(info, io.BytesIO(data))


def _load_adapters_map(args: argparse.Namespace) -> dict[str, dict[str, object]]:
    adapters: dict[str, dict[str, object]] = {}
    adapters_json = getattr(args, "adapters_json", None)
    if adapters_json:
        raw = json.loads(pathlib.Path(adapters_json).read_text(encoding="utf-8"))
        entries = raw.get("adapters", raw) if isinstance(raw, dict) else {}
        if not isinstance(entries, dict):
            raise SystemExit(f"error: malformed adapters json: {adapters_json}")
        for tc, meta in entries.items():
            adapters[str(tc)] = dict(meta)
    for meta_file in getattr(args, "adapter_meta", None) or []:
        raw = json.loads(pathlib.Path(meta_file).read_text(encoding="utf-8"))
        tc = raw.get("toolchain")
        if not tc:
            raise SystemExit(f"error: adapter meta file missing `toolchain`: {meta_file}")
        entry = {
            "file": raw["file"],
            "sha256": raw["sha256"],
            "blake3": raw["blake3"],
            "core_abi_version": int(raw["core_abi_version"]),
        }
        if raw.get("driver_tag"):
            entry["driver_tag"] = raw["driver_tag"]
        adapters[str(tc)] = entry
    return adapters


def _write_deterministic_targz(
    archive_path: pathlib.Path,
    entries: list[tuple[str, bytes, int]],
    epoch: int,
) -> None:
    entries.sort(key=lambda item: item[0])
    with archive_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for arcname, data, mode in entries:
                    add_bytes(tf, arcname, data, mode, epoch)


def package_release(args: argparse.Namespace) -> pathlib.Path:
    if args.target not in KNOWN_TARGETS:
        raise SystemExit(f"error: unsupported target `{args.target}`; expected one of {sorted(KNOWN_TARGETS)}")

    whizzler_leaf, daemon_leaf, plugin_leaf, core_leaf = KNOWN_TARGETS[args.target]
    whizzler_path = pathlib.Path(args.whizzler)
    daemon_path = pathlib.Path(args.whizzlerd)
    plugin_path = pathlib.Path(args.plugin)
    for label, p in [("whizzler", whizzler_path), ("whizzlerd", daemon_path), ("plugin", plugin_path)]:
        if not p.is_file():
            raise SystemExit(f"error: missing {label} artifact: {p}")

    core_lib_arg = getattr(args, "core_lib", None)
    core_path: pathlib.Path | None = None
    core_abi_version: int | None = None
    core_blake3: str | None = None
    if core_lib_arg:
        core_path = pathlib.Path(core_lib_arg)
        if not core_path.is_file():
            raise SystemExit(f"error: missing core library artifact: {core_path}")
        core_abi_version = int(getattr(args, "core_abi_version", None) or 1)
        core_blake3 = blake3_file(core_path)

    adapters = _load_adapters_map(args)
    if adapters and core_abi_version is None:
        core_abi_version = int(getattr(args, "core_abi_version", None) or 1)

    if args.rustc_vv_file:
        rustc_vv = pathlib.Path(args.rustc_vv_file).read_text(encoding="utf-8")
    elif args.rustc_vv:
        rustc_vv = args.rustc_vv
    else:
        raise SystemExit("error: provide --rustc-vv or --rustc-vv-file")

    epoch = int(args.source_date_epoch or os.environ.get("SOURCE_DATE_EPOCH") or 0)
    if epoch <= 0:
        epoch = int(datetime.datetime.now(tz=datetime.timezone.utc).timestamp())

    manifest_bytes = build_manifest(
        tag=args.tag,
        git_sha=args.sha,
        channel=args.channel,
        target=args.target,
        toolchain=args.toolchain,
        epoch=epoch,
        core_abi_version=core_abi_version,
        core_blake3=core_blake3,
        adapters=adapters or None,
    )
    marker_bytes = build_vv_marker(rustc_vv, args.toolchain)
    plugin_bytes = plugin_path.read_bytes()

    entries: list[tuple[str, bytes, int]] = [
        (f"backend/{plugin_leaf}", plugin_bytes, 0o755),
        (f"backend/{vv_marker_name(plugin_leaf)}", marker_bytes, 0o644),
        (f"bin/{whizzler_leaf}", whizzler_path.read_bytes(), 0o755),
        (f"bin/{daemon_leaf}", daemon_path.read_bytes(), 0o755),
        ("manifest.json", manifest_bytes, 0o644),
    ]
    if getattr(args, "whizzler_cc", None):
        cc_path = pathlib.Path(args.whizzler_cc)
        if not cc_path.is_file():
            raise SystemExit(f"error: missing whizzler-cc artifact: {cc_path}")
        cc_leaf = "whizzler-cc.exe" if whizzler_leaf.endswith(".exe") else "whizzler-cc"
        entries.append((f"bin/{cc_leaf}", cc_path.read_bytes(), 0o755))
    if getattr(args, "metal_tscc", None):
        mts_path = pathlib.Path(args.metal_tscc)
        if not mts_path.is_file():
            raise SystemExit(f"error: missing metal-tscc artifact: {mts_path}")
        entries.append(("bin/metal-tscc", mts_path.read_bytes(), 0o755))
    if core_path is not None and core_abi_version is not None and core_blake3 is not None:
        driver_tag = getattr(args, "driver_tag", None) or extract_driver_tag(plugin_bytes)
        entries.append((f"backend/{core_leaf}", core_path.read_bytes(), 0o755))
        entries.append((
            "backend/core.manifest.json",
            build_core_manifest(core_abi_version=core_abi_version, core_blake3=core_blake3),
            0o644,
        ))
        entries.append((
            "backend/adapter.manifest.json",
            build_adapter_manifest(
                core_abi_version=core_abi_version,
                toolchain=args.toolchain,
                driver_tag=driver_tag,
            ),
            0o644,
        ))
    if adapters:
        entries.append((
            "backend/adapters.json",
            build_adapters_catalog(
                tag=args.tag,
                target=args.target,
                core_abi_version=core_abi_version,
                core_blake3=core_blake3,
                adapters=adapters,
            ),
            0o644,
        ))

    repo_root = pathlib.Path(args.repo_root) if args.repo_root else pathlib.Path(__file__).resolve().parent.parent
    license_path = repo_root / "LICENSE"
    if not license_path.is_file():
        raise SystemExit(f"error: missing required license file: {license_path}")
    entries.append(("LICENSE", license_path.read_bytes(), 0o644))

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"whizzler-{args.tag}-{args.target}.tar.gz"
    archive_path = out_dir / archive_name

    _write_deterministic_targz(archive_path, entries, epoch)

    digest = sha256_file(archive_path)
    print(f"Packaged {archive_path} ({archive_path.stat().st_size} bytes, sha256={digest})")
    return archive_path


def package_adapter(args: argparse.Namespace) -> tuple[pathlib.Path, dict[str, object]]:
    """Packages a thin per-toolchain adapter tarball with ZERO duplicate libwhizzler_core."""
    if args.target not in KNOWN_TARGETS:
        raise SystemExit(f"error: unsupported target `{args.target}`; expected one of {sorted(KNOWN_TARGETS)}")

    _, daemon_leaf, plugin_leaf, _ = KNOWN_TARGETS[args.target]
    plugin_path = pathlib.Path(args.plugin)
    if not plugin_path.is_file():
        raise SystemExit(f"error: missing adapter plugin artifact: {plugin_path}")
    if plugin_path.name in CORE_LIB_NAMES:
        raise SystemExit(f"error: thin adapter plugin cannot be core library `{plugin_path.name}`")

    daemon_path: pathlib.Path | None = None
    if getattr(args, "whizzlerd", None):
        daemon_path = pathlib.Path(args.whizzlerd)
        if not daemon_path.is_file():
            raise SystemExit(f"error: missing thin adapter whizzlerd artifact: {daemon_path}")

    if args.rustc_vv_file:
        rustc_vv = pathlib.Path(args.rustc_vv_file).read_text(encoding="utf-8")
    elif args.rustc_vv:
        rustc_vv = args.rustc_vv
    else:
        raise SystemExit("error: provide --rustc-vv or --rustc-vv-file")

    epoch = int(args.source_date_epoch or os.environ.get("SOURCE_DATE_EPOCH") or 0)
    if epoch <= 0:
        epoch = int(datetime.datetime.now(tz=datetime.timezone.utc).timestamp())

    core_abi_version = int(getattr(args, "core_abi_version", None) or 1)
    plugin_bytes = plugin_path.read_bytes()
    driver_tag = getattr(args, "driver_tag", None) or extract_driver_tag(plugin_bytes)
    marker_bytes = build_vv_marker(rustc_vv, args.toolchain)
    adapter_manifest_bytes = build_adapter_manifest(
        core_abi_version=core_abi_version,
        toolchain=args.toolchain,
        driver_tag=driver_tag,
    )

    slot_prefix = f"backend/{args.toolchain}"
    entries: list[tuple[str, bytes, int]] = [
        (f"{slot_prefix}/{plugin_leaf}", plugin_bytes, 0o755),
        (f"{slot_prefix}/{vv_marker_name(plugin_leaf)}", marker_bytes, 0o644),
        (f"{slot_prefix}/adapter.manifest.json", adapter_manifest_bytes, 0o644),
    ]
    if daemon_path is not None:
        entries.append((f"{slot_prefix}/{daemon_leaf}", daemon_path.read_bytes(), 0o755))

    # Invariant: thin adapter archives MUST NEVER bundle libwhizzler_core.* / whizzler_core.dll.
    for arcname, _, _ in entries:
        if pathlib.PurePosixPath(arcname).name in CORE_LIB_NAMES:
            raise SystemExit(f"error: refusing to bundle duplicate core library `{arcname}` in adapter tarball")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"whizzler-adapter-{args.tag}-{args.toolchain}-{args.target}.tar.gz"
    archive_path = out_dir / archive_name

    _write_deterministic_targz(archive_path, entries, epoch)

    sha256_hex = sha256_file(archive_path)
    blake3_hex = blake3_file(archive_path)
    meta: dict[str, object] = {
        "toolchain": args.toolchain,
        "file": archive_name,
        "sha256": sha256_hex,
        "blake3": blake3_hex,
        "core_abi_version": core_abi_version,
    }
    if driver_tag:
        meta["driver_tag"] = driver_tag

    meta_out = getattr(args, "meta_out", None)
    if meta_out:
        meta_path = pathlib.Path(meta_out)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"Packaged adapter {archive_path} ({archive_path.stat().st_size} bytes, "
        f"sha256={sha256_hex}, blake3={blake3_hex})"
    )
    return archive_path, meta


def write_checksums(directory: pathlib.Path) -> pathlib.Path:
    archives = sorted(p for p in directory.iterdir() if p.is_file() and p.name.endswith(".tar.gz"))
    if not archives:
        raise SystemExit(f"error: no .tar.gz archives found in {directory}")
    lines = [f"{sha256_file(p)}  {p.name}\n" for p in archives]
    sums_path = directory / "SHA256SUMS.txt"
    sums_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {sums_path} ({len(archives)} archives)")
    return sums_path


def verify_checksums(directory: pathlib.Path) -> None:
    sums_path = directory / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise SystemExit(f"error: missing {sums_path}")
    count = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"error: malformed checksum line: {line!r}")
        expected, name = parts[0].lower(), parts[1].lstrip("*").strip()
        target = directory / name
        if not target.is_file():
            raise SystemExit(f"error: checksum file missing: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise SystemExit(f"error: sha256 mismatch for {name}: expected {expected}, got {actual}")
        count += 1
    if count == 0:
        raise SystemExit(f"error: {sums_path} had no entries")
    print(f"Verified {count} archive checksum(s) in {sums_path}")


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="wz-pkg-selftest-") as td:
        root = pathlib.Path(td)
        fake_bin = root / "whizzler"
        fake_cc = root / "whizzler-cc"
        fake_metal = root / "metal-tscc"
        fake_daemon = root / "whizzlerd-v2"
        fake_plugin = root / "librustc_codegen_whizzler_v2.so"
        fake_license = root / "LICENSE"
        fake_bin.write_bytes(b"ELF-whizzler")
        fake_cc.write_bytes(b"ELF-whizzler-cc")
        fake_metal.write_bytes(b"MACHO-metal-tscc")
        fake_daemon.write_bytes(b"ELF-whizzlerd")
        fake_plugin.write_bytes(b"ELF-plugin")
        fake_license.write_bytes(b"Apache License 2.0\n")
        out1 = root / "out1"
        out2 = root / "out2"
        out_cc = root / "out_cc"
        expected_epoch = 1797600000

        def make_ns(
            out_dir: pathlib.Path,
            repo_root: pathlib.Path,
            whizzler_cc: str | None = None,
            metal_tscc: str | None = None,
        ) -> argparse.Namespace:
            return argparse.Namespace(
                tag="v2.0.0",
                target="x86_64-unknown-linux-gnu",
                channel="stable",
                sha="0123456789abcdef0123456789abcdef01234567",
                toolchain="nightly-2026-11-13",
                whizzler=str(fake_bin),
                whizzler_cc=whizzler_cc,
                metal_tscc=metal_tscc,
                whizzlerd=str(fake_daemon),
                plugin=str(fake_plugin),
                rustc_vv="rustc 1.102.0-nightly (8eb778d04 2026-11-12)\nhost: x86_64-unknown-linux-gnu",
                rustc_vv_file=None,
                source_date_epoch=str(expected_epoch),
                out_dir=str(out_dir),
                repo_root=str(repo_root),
            )

        for out in (out1, out2):
            package_release(make_ns(out, root))
        package_release(make_ns(out_cc, root, str(fake_cc), str(fake_metal)))
        with tarfile.open(out_cc / "whizzler-v2.0.0-x86_64-unknown-linux-gnu.tar.gz", "r:gz") as tf:
            assert "bin/whizzler-cc" in tf.getnames(), f"missing bin/whizzler-cc in {tf.getnames()}"
            assert tf.getmember("bin/whizzler-cc").mode == 0o755
            assert "bin/metal-tscc" in tf.getnames(), f"missing bin/metal-tscc in {tf.getnames()}"
            assert tf.getmember("bin/metal-tscc").mode == 0o755

        a1 = out1 / "whizzler-v2.0.0-x86_64-unknown-linux-gnu.tar.gz"
        a2 = out2 / "whizzler-v2.0.0-x86_64-unknown-linux-gnu.tar.gz"
        assert a1.read_bytes() == a2.read_bytes(), "packaging must be byte-for-byte deterministic"

        with tarfile.open(a1, "r:gz") as tf:
            names = tf.getnames()
            assert names == [
                "LICENSE",
                "backend/librustc_codegen_whizzler_v2.rustc-version",
                "backend/librustc_codegen_whizzler_v2.so",
                "bin/whizzler",
                "bin/whizzlerd-v2",
                "manifest.json",
            ], f"unexpected archive members: {names}"
            info = tf.getmember("LICENSE")
            assert info.mode == 0o644, f"expected mode 0o644 for LICENSE, got {oct(info.mode)}"
            assert info.mtime == expected_epoch, f"expected mtime {expected_epoch} for LICENSE, got {info.mtime}"
            assert info.uid == 0 and info.gid == 0, "expected uid/gid 0 for LICENSE"
            assert tf.extractfile("LICENSE").read() == fake_license.read_bytes(), "content mismatch for LICENSE"
            manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
            assert manifest["version"] == "v2.0.0"
            assert manifest["channel"] == "stable"
            assert manifest["rustc_toolchains"] == ["nightly-2026-11-13"]
            marker = tf.extractfile("backend/librustc_codegen_whizzler_v2.rustc-version").read().decode("utf-8")
            assert marker.endswith("toolchain: nightly-2026-11-13\n")

        # Missing LICENSE must fail loudly instead of silently omitting it.
        neg_repo = root / "missing-LICENSE"
        neg_out = root / "out-missing-LICENSE"
        neg_repo.mkdir()
        try:
            package_release(make_ns(neg_out, neg_repo))
        except SystemExit as exc:
            assert "LICENSE" in str(exc), f"error should name LICENSE, got: {exc}"
            assert not neg_out.exists(), "should not create output dir when LICENSE is missing"
        else:
            raise AssertionError("expected SystemExit when LICENSE is missing")

        write_checksums(out1)
        verify_checksums(out1)

        # Also check Windows naming convention.
        assert vv_marker_name("rustc_codegen_whizzler_v2.dll") == "rustc_codegen_whizzler_v2.rustc-version"
        assert vv_marker_name("librustc_codegen_whizzler_v2.dylib") == "librustc_codegen_whizzler_v2.rustc-version"

        # Verify pure-Python BLAKE3 against official test vectors (empty, short, multi-chunk).
        assert blake3_bytes(b"") == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        assert blake3_bytes(b"abc") == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        chunk_2048 = bytes(i % 251 for i in range(2048))
        chunk_2049 = bytes(i % 251 for i in range(2049))
        assert blake3_bytes(chunk_2048) == "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"
        assert blake3_bytes(chunk_2049) == "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"

        # Split packaging self-test: shared libwhizzler_core + 4 thin per-toolchain adapters.
        split_out1 = root / "split1"
        split_out2 = root / "split2"
        fake_core = root / "libwhizzler_core.so"
        fake_core.write_bytes(b"ELF-shared-whizzler-core-v1" * 100)
        expected_core_b3 = blake3_file(fake_core)

        adapter_specs = [
            ("1.99.1", "rustc_driver-11111111aaaa"),
            ("1.100.1", "rustc_driver-22222222bbbb"),
            ("1.101.0", "rustc_driver-33333333cccc"),
            ("nightly-2026-11-13", "rustc_driver-44444444dddd"),
        ]
        meta_files: list[str] = []
        for tc, drv_tag in adapter_specs:
            tc_dir = root / f"build-{tc}"
            tc_dir.mkdir()
            tc_plugin = tc_dir / "librustc_codegen_whizzler_v2.so"
            tc_daemon = tc_dir / "whizzlerd-v2"
            tc_plugin.write_bytes(f"ELF-adapter-{tc}-{drv_tag}.so\x00".encode("ascii"))
            tc_daemon.write_bytes(f"ELF-daemon-{tc}-{drv_tag}\x00".encode("ascii"))
            meta_path = root / f"meta-{tc}.json"
            arc_path, meta = package_adapter(
                argparse.Namespace(
                    tag="v2.1.0",
                    target="x86_64-unknown-linux-gnu",
                    toolchain=tc,
                    core_abi_version=1,
                    plugin=str(tc_plugin),
                    whizzlerd=str(tc_daemon),
                    driver_tag=None,
                    rustc_vv=f"rustc {tc} (abc 2026-11-13)\nhost: x86_64-unknown-linux-gnu",
                    rustc_vv_file=None,
                    source_date_epoch=str(expected_epoch),
                    out_dir=str(split_out1),
                    meta_out=str(meta_path),
                )
            )
            assert arc_path.name == f"whizzler-adapter-v2.1.0-{tc}-x86_64-unknown-linux-gnu.tar.gz"
            assert meta["sha256"] == sha256_file(arc_path)
            assert meta["blake3"] == blake3_file(arc_path)
            assert meta["core_abi_version"] == 1
            assert meta["driver_tag"] == drv_tag
            with tarfile.open(arc_path, "r:gz") as tf:
                members = tf.getnames()
                assert members == [
                    f"backend/{tc}/adapter.manifest.json",
                    f"backend/{tc}/librustc_codegen_whizzler_v2.rustc-version",
                    f"backend/{tc}/librustc_codegen_whizzler_v2.so",
                    f"backend/{tc}/whizzlerd-v2",
                ], f"unexpected adapter members for {tc}: {members}"
                # ZERO duplicate core library in thin adapter tarballs!
                for member in members:
                    assert pathlib.PurePosixPath(member).name not in CORE_LIB_NAMES, (
                        f"duplicate core library found in thin adapter tarball: {member}"
                    )
                am = json.loads(tf.extractfile(f"backend/{tc}/adapter.manifest.json").read().decode("utf-8"))
                assert am == {"core_abi_version": 1, "toolchain": tc, "driver_tag": drv_tag}
            meta_files.append(str(meta_path))

        # Package base archive twice with --core-lib and all 4 --adapter-meta files.
        def make_split_base_ns(out_dir: pathlib.Path) -> argparse.Namespace:
            return argparse.Namespace(
                tag="v2.1.0",
                target="x86_64-unknown-linux-gnu",
                channel="stable",
                sha="0123456789abcdef0123456789abcdef01234567",
                toolchain="nightly-2026-11-13",
                whizzler=str(fake_bin),
                whizzlerd=str(fake_daemon),
                plugin=str(root / "build-nightly-2026-11-13/librustc_codegen_whizzler_v2.so"),
                core_lib=str(fake_core),
                core_abi_version=1,
                adapters_json=None,
                adapter_meta=meta_files,
                driver_tag=None,
                rustc_vv="rustc 1.102.0-nightly (8eb778d04 2026-11-12)\nhost: x86_64-unknown-linux-gnu",
                rustc_vv_file=None,
                source_date_epoch=str(expected_epoch),
                out_dir=str(out_dir),
                repo_root=str(root),
            )

        base1 = package_release(make_split_base_ns(split_out1))
        base2 = package_release(make_split_base_ns(split_out2))
        assert base1.read_bytes() == base2.read_bytes(), "split base archive must be deterministic"

        with tarfile.open(base1, "r:gz") as tf:
            names = tf.getnames()
            assert names == [
                "LICENSE",
                "backend/adapter.manifest.json",
                "backend/adapters.json",
                "backend/core.manifest.json",
                "backend/librustc_codegen_whizzler_v2.rustc-version",
                "backend/librustc_codegen_whizzler_v2.so",
                "backend/libwhizzler_core.so",
                "bin/whizzler",
                "bin/whizzlerd-v2",
                "manifest.json",
            ], f"unexpected split base archive members: {names}"
            core_manifest = json.loads(tf.extractfile("backend/core.manifest.json").read().decode("utf-8"))
            assert core_manifest == {"core_abi_version": 1, "core_blake3": expected_core_b3}
            manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
            assert manifest["rustc_toolchains"] == ["nightly-2026-11-13"], (
                f"rustc_toolchains must stay scoped to base toolchain: {manifest['rustc_toolchains']}"
            )
            assert manifest["core_abi_version"] == 1
            assert manifest["core_blake3"] == expected_core_b3
            assert sorted(manifest["adapters"].keys()) == sorted(tc for tc, _ in adapter_specs)
            for tc, drv_tag in adapter_specs:
                entry = manifest["adapters"][tc]
                assert entry["file"] == f"whizzler-adapter-v2.1.0-{tc}-x86_64-unknown-linux-gnu.tar.gz"
                assert entry["core_abi_version"] == 1
                assert entry["driver_tag"] == drv_tag
                assert len(entry["sha256"]) == 64 and len(entry["blake3"]) == 64
            catalog = json.loads(tf.extractfile("backend/adapters.json").read().decode("utf-8"))
            assert catalog["adapters"] == manifest["adapters"]
            assert catalog["core_blake3"] == expected_core_b3

        write_checksums(split_out1)
        verify_checksums(split_out1)
        sums_text = (split_out1 / "SHA256SUMS.txt").read_text(encoding="utf-8")
        assert "whizzler-v2.1.0-x86_64-unknown-linux-gnu.tar.gz" in sums_text
        for tc, _ in adapter_specs:
            assert f"whizzler-adapter-v2.1.0-{tc}-x86_64-unknown-linux-gnu.tar.gz" in sums_text

    print("package_release.py self-test PASSED")


def _gh_token() -> str:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token:
        raise SystemExit("error: GITHUB_TOKEN or GH_TOKEN must be set for GitHub Release operations")
    return token


def _gh_repo(explicit: str | None) -> str:
    repo = explicit or os.environ.get("GITHUB_REPOSITORY") or ""
    if not repo or "/" not in repo:
        raise SystemExit("error: provide --repo owner/name or set GITHUB_REPOSITORY")
    return repo


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _gh_api_json(
    method: str,
    url: str,
    token: str,
    payload: dict | None = None,
) -> dict | list | None:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "whizzler-release-packager",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"error: GitHub API {method} {url} failed ({exc.code}): {body}") from exc


def _gh_upload_asset(repo: str, release_id: int, file_path: pathlib.Path, token: str) -> None:
    if not file_path.is_file():
        raise SystemExit(f"error: missing release asset to upload: {file_path}")
    assets = _gh_api_json(
        "GET",
        f"https://api.github.com/repos/{repo}/releases/{release_id}/assets?per_page=100",
        token,
    )
    for asset in assets or []:
        if asset.get("name") == file_path.name:
            _gh_api_json(
                "DELETE",
                f"https://api.github.com/repos/{repo}/releases/assets/{asset['id']}",
                token,
            )

    data = file_path.read_bytes()
    ctype = "application/gzip" if file_path.name.endswith(".tar.gz") else "text/plain; charset=utf-8"
    qname = urllib.parse.quote(file_path.name, safe="")
    upload_url = f"https://uploads.github.com/repos/{repo}/releases/{release_id}/assets?name={qname}"
    req = urllib.request.Request(
        upload_url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "whizzler-release-packager",
            "Content-Type": ctype,
            "Content-Length": str(len(data)),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"error: asset upload {file_path.name} failed ({exc.code}): {body}") from exc
    print(f"Uploaded {file_path.name} ({len(data)} bytes) to release {release_id}")


def gh_prepare_release(args: argparse.Namespace) -> None:
    token = _gh_token()
    repo = _gh_repo(args.repo)
    releases = _gh_api_json(
        "GET",
        f"https://api.github.com/repos/{repo}/releases?per_page=100",
        token,
    )
    existing = next((r for r in (releases or []) if r.get("tag_name") == args.tag), None)
    payload: dict[str, object] = {
        "tag_name": args.tag,
        "name": args.name,
        "prerelease": bool(args.prerelease),
    }
    if args.sha:
        payload["target_commitish"] = args.sha
    if existing is not None:
        release_id = int(existing["id"])
        _gh_api_json(
            "PATCH",
            f"https://api.github.com/repos/{repo}/releases/{release_id}",
            token,
            payload,
        )
    else:
        payload["draft"] = True
        created = _gh_api_json(
            "POST",
            f"https://api.github.com/repos/{repo}/releases",
            token,
            payload,
        )
        release_id = int(created["id"])
    if args.out_id_file:
        pathlib.Path(args.out_id_file).write_text(f"{release_id}\n", encoding="utf-8")
    print(release_id)


def gh_upload_files(args: argparse.Namespace) -> None:
    token = _gh_token()
    repo = _gh_repo(args.repo)
    for file_str in args.files:
        _gh_upload_asset(repo, int(args.release_id), pathlib.Path(file_str), token)


def gh_finalize_release(args: argparse.Namespace) -> None:
    token = _gh_token()
    repo = _gh_repo(args.repo)
    release_id = int(args.release_id)
    out_dir = pathlib.Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = _gh_api_json(
        "GET",
        f"https://api.github.com/repos/{repo}/releases/{release_id}/assets?per_page=100",
        token,
    )
    opener = urllib.request.build_opener(_StripAuthOnRedirect)
    downloaded = 0
    for asset in assets or []:
        name = str(asset.get("name", ""))
        if not name.endswith(".tar.gz"):
            continue
        asset_url = f"https://api.github.com/repos/{repo}/releases/assets/{asset['id']}"
        req = urllib.request.Request(
            asset_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/octet-stream",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "whizzler-release-packager",
            },
            method="GET",
        )
        with opener.open(req, timeout=600) as resp:
            data = resp.read()
        dest = out_dir / name
        dest.write_bytes(data)
        print(f"Downloaded {name} ({len(data)} bytes) from release {release_id}")
        downloaded += 1

    if downloaded == 0:
        raise SystemExit(f"error: no .tar.gz assets found on release {release_id}")

    sums_path = write_checksums(out_dir)
    verify_checksums(out_dir)

    _gh_upload_asset(repo, release_id, sums_path, token)
    for extra in args.extra_file or []:
        _gh_upload_asset(repo, release_id, pathlib.Path(extra), token)

    if args.publish:
        patch: dict[str, object] = {
            "draft": False,
            "prerelease": bool(args.prerelease),
            "make_latest": "false" if args.prerelease else "true",
        }
        if args.tag:
            try:
                notes = _gh_api_json(
                    "POST",
                    f"https://api.github.com/repos/{repo}/releases/generate-notes",
                    token,
                    {"tag_name": args.tag},
                )
                if isinstance(notes, dict) and notes.get("body"):
                    patch["body"] = notes["body"]
            except SystemExit:
                pass
        _gh_api_json(
            "PATCH",
            f"https://api.github.com/repos/{repo}/releases/{release_id}",
            token,
            patch,
        )
        print(f"Published GitHub Release {release_id} ({args.tag or ''})")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Package Whizzler v2 release archives")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-tests")
    sub = parser.add_subparsers(dest="cmd")

    pkg = sub.add_parser("package", help="Build a single target release tarball")
    pkg.add_argument("--tag", required=True)
    pkg.add_argument("--target", required=True)
    pkg.add_argument("--channel", required=True, choices=["stable", "nightly"])
    pkg.add_argument("--sha", required=True)
    pkg.add_argument("--toolchain", required=True)
    pkg.add_argument("--whizzler", required=True)
    pkg.add_argument("--whizzler-cc")
    pkg.add_argument("--metal-tscc", help="Optional Apple Silicon metal-tscc helper binary")
    pkg.add_argument("--whizzlerd", required=True)
    pkg.add_argument("--plugin", required=True)
    pkg.add_argument("--core-lib", help="Optional shared libwhizzler_core artifact")
    pkg.add_argument("--core-abi-version", type=int, default=1)
    pkg.add_argument("--adapters-json", help="Optional adapters catalog JSON to embed in manifest.json")
    pkg.add_argument("--adapter-meta", action="append", default=[], help="Adapter metadata JSON from package-adapter")
    pkg.add_argument("--driver-tag", help="Explicit rustc_driver-<hash> tag (auto-detected if omitted)")
    pkg.add_argument("--rustc-vv")
    pkg.add_argument("--rustc-vv-file")
    pkg.add_argument("--source-date-epoch")
    pkg.add_argument("--out-dir", required=True)
    pkg.add_argument("--repo-root")

    pa = sub.add_parser("package-adapter", help="Build a thin per-toolchain adapter tarball (no core lib)")
    pa.add_argument("--tag", required=True)
    pa.add_argument("--target", required=True)
    pa.add_argument("--toolchain", required=True)
    pa.add_argument("--core-abi-version", type=int, default=1)
    pa.add_argument("--plugin", required=True)
    pa.add_argument("--whizzlerd", help="Optional thin per-slot whizzlerd-v2 binary")
    pa.add_argument("--driver-tag", help="Explicit rustc_driver-<hash> tag (auto-detected if omitted)")
    pa.add_argument("--rustc-vv")
    pa.add_argument("--rustc-vv-file")
    pa.add_argument("--source-date-epoch")
    pa.add_argument("--out-dir", required=True)
    pa.add_argument("--meta-out", help="Write adapter manifest metadata JSON (sha256, blake3, abi, driver_tag)")

    cs = sub.add_parser("checksums", help="Generate and verify SHA256SUMS.txt")
    cs.add_argument("--dir", required=True)
    cs.add_argument("--verify-only", action="store_true")

    gp = sub.add_parser("gh-prepare", help="Create or update draft GitHub Release and print its id")
    gp.add_argument("--repo")
    gp.add_argument("--tag", required=True)
    gp.add_argument("--name", required=True)
    gp.add_argument("--sha")
    gp.add_argument("--prerelease", action="store_true")
    gp.add_argument("--out-id-file")

    gu = sub.add_parser("gh-upload", help="Upload one or more files directly to a GitHub Release")
    gu.add_argument("--repo")
    gu.add_argument("--release-id", required=True)
    gu.add_argument("files", nargs="+")

    gf = sub.add_parser("gh-finalize", help="Download tarballs from release, write SHA256SUMS, upload scripts, and publish")
    gf.add_argument("--repo")
    gf.add_argument("--release-id", required=True)
    gf.add_argument("--dir", required=True)
    gf.add_argument("--tag")
    gf.add_argument("--prerelease", action="store_true")
    gf.add_argument("--publish", action="store_true")
    gf.add_argument("--extra-file", action="append", default=[])

    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if args.cmd == "package":
        package_release(args)
        return 0
    if args.cmd == "package-adapter":
        package_adapter(args)
        return 0
    if args.cmd == "checksums":
        directory = pathlib.Path(args.dir)
        if not args.verify_only:
            write_checksums(directory)
        verify_checksums(directory)
        return 0
    if args.cmd == "gh-prepare":
        gh_prepare_release(args)
        return 0
    if args.cmd == "gh-upload":
        gh_upload_files(args)
        return 0
    if args.cmd == "gh-finalize":
        gh_finalize_release(args)
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
