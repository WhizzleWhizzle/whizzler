#!/usr/bin/env python3
"""Track A Multi-Tool Rust Build & Worktree Benchmark Harness.

Benchmarks 4 contenders (`cargo`, `kache`, `forge`, `whizzler` — intentionally
excluding `mbx`) across 4 public repository tiers (`omp-diff`, `ripgrep`,
`just`/`bat`, `helix`/`bevy`), cold debug/release builds, and mr-boxington-style
worktree/agent workflows, collecting 5-metric telemetry:
  1. Wall time (`elapsed_s`)
  2. CPU time (`cpu_s`, `cpu_daemon_s`, `cpu_total_s`)
  3. Peak memory (`peak_rss_mb`)
  4. APFS copy-on-write & hardlink deduplicated disk usage (`disk_dedup_mb`, `disk_logical_mb`)
  5. Binary size (`binary_size_mb`) + Whizzler LLVM fallbacks (`llvm_fallbacks`)

Outputs:
  - <out>/summary.tsv
  - <out>/track_a.json  (schema: whizzler.bench.track_a/1)

Examples:
  python3 bench/multi_tool.py --dry-run
  python3 bench/multi_tool.py --self-test
  python3 bench/multi_tool.py --smoke --out bench/out/multi_tool_smoke
  python3 bench/multi_tool.py --repos omp-diff,ripgrep,just,helix --modes defaults,matched
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import ctypes
import dataclasses
import datetime
import fcntl
import json
import os
import platform
import re
import resource
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "whizzler.bench.track_a/1"
NIGHTLY = "nightly-2026-11-13"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WHIZZLER_BIN = ROOT / "target/release/whizzler"
V2_RELEASE = ROOT / "v2/crates/wz-mir/target/release"
EXE = ".exe" if sys.platform == "win32" else ""
BACKEND_NAME = (
    "rustc_codegen_whizzler_v2.dll"
    if sys.platform == "win32"
    else f"librustc_codegen_whizzler_v2.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
DAEMON_NAME = f"whizzlerd-v2{EXE}"
DEFAULT_PLUGIN = V2_RELEASE / BACKEND_NAME
DEFAULT_WHIZZLERD = V2_RELEASE / DAEMON_NAME
STAGED_FORGE_BIN = Path("/tmp/wz-bench-tools/forge-0.2.3-mac/bin/forge")
STAGED_KACHE_BIN = Path("/tmp/wz-bench-tools/kache-2.5.1/kache")

ALL_TOOLS = ("cargo", "kache", "forge", "whizzler")
DISALLOWED_TOOLS = ("mbx", "mr-boxington")
ALL_MODES = ("defaults", "matched")
ALL_PROFILES = ("debug", "release")
WORKTREE_WORKFLOWS = (
    "worktree_seed",
    "fresh_worktree",
    "unchanged_test",
    "single_edit",
    "revert_edit",
    "parallel_4_edit",
    "parallel_4_revert",
    "same_size_mtime_edit",
    "same_size_mtime_revert",
)
COLD_WORKFLOWS = ("cold_debug", "cold_release")

TSV_COLUMNS = [
    "repo",
    "tier",
    "profile",
    "mode",
    "workflow",
    "tool",
    "elapsed_s",
    "cpu_s",
    "cpu_daemon_s",
    "cpu_total_s",
    "peak_rss_mb",
    "disk_dedup_mb",
    "disk_logical_mb",
    "binary_size_mb",
    "llvm_fallbacks",
    "status",
]

# macOS F_LOG2PHYS_EXT (sys/fcntl.h: #pragma pack(4) struct log2phys)
F_LOG2PHYS_EXT = 65
LOG2PHYS_FMT = "=Iqq"  # uint32 l2p_flags, int64 l2p_contigbytes, int64 l2p_devoffset
UF_COMPRESSED = 0x00000020
APFS_BLOCK_SIZE = 4096

# ---------------------------------------------------------------------------
# Repository Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepoSpec:
    name: str
    tier: str
    repo: str | None  # None for synthetic local smoke repo
    commit: str
    ref_label: str
    subdir: str | None = None
    workspace_root: bool = True  # True if subdir is a workspace member built from repo root
    build_args: tuple[str, ...] = ()
    test_args: tuple[str, ...] = ()
    bin_rel: str | None = None  # relative to target/<profile>/
    edit_rel: str | None = None  # relative to repo root
    same_size_edit_rel: str | None = None  # optional override for same_size_mtime_edit
    same_size_old: bytes | None = None
    same_size_new: bytes | None = None
    same_size_verify: str = "binary_contains"  # "test_fails_on_edit" | "stdout_contains" | "binary_contains"
    same_size_test_filter: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)


REPOS: dict[str, RepoSpec] = {
    "omp-diff": RepoSpec(
        name="omp-diff",
        tier="small",
        repo="https://github.com/can1357/oh-my-pi.git",
        commit="854bb63152b44c9b84b29624fcbbd90de7446596",
        ref_label="854bb63152b4",
        subdir="crates/diff",
        workspace_root=True,
        build_args=("-p", "omp-diff"),
        test_args=("-p", "omp-diff", "--lib"),
        bin_rel=None,
        edit_rel="crates/diff/src/lib.rs",
        same_size_old=b"let old = [1, 2, 3, 4, 5, 6, 7, 8];",
        same_size_new=b"let old = [1, 2, 3, 4, 5, 6, 7, 9];",
        same_size_verify="test_fails_on_edit",
        same_size_test_filter="myers_diff_coalesces_interleaved_insertions_and_deletions_across_diagonals",
    ),
    "ripgrep": RepoSpec(
        name="ripgrep",
        tier="medium",
        repo="https://github.com/BurntSushi/ripgrep.git",
        commit="68069f88a80c072663be2c3405aa0fc724d6a796",
        ref_label="16.0.0",
        build_args=("--bin", "rg"),
        test_args=("--bin", "rg"),
        bin_rel="rg",
        edit_rel="crates/core/main.rs",
        same_size_edit_rel="crates/core/flags/config.rs",
        same_size_old=b'assert_eq!(args, vec!["--context=0", "--smart-case", "-u", "--foo",]);',
        same_size_new=b'assert_eq!(args, vec!["--context=9", "--smart-case", "-u", "--foo",]);',
        same_size_verify="test_fails_on_edit",
        same_size_test_filter="flags::config::tests::basic",
    ),
    "just": RepoSpec(
        name="just",
        tier="large",
        repo="https://github.com/casey/just.git",
        commit="86955cf7350674082802c8e886f36769537e0d22",
        ref_label="1.59.0",
        build_args=("--bin", "just"),
        test_args=("--bin", "just"),
        bin_rel="just",
        edit_rel="src/main.rs",
        same_size_verify="binary_contains",
    ),
    "bat": RepoSpec(
        name="bat",
        tier="large",
        repo="https://github.com/sharkdp/bat.git",
        commit="a1a7917e6bdceb8ba0563254b339935df914c9db",
        ref_label="v0.27.0",
        build_args=("--bin", "bat"),
        test_args=("--bin", "bat"),
        bin_rel="bat",
        edit_rel="src/bin/bat/main.rs",
        same_size_verify="binary_contains",
    ),
    "helix": RepoSpec(
        name="helix",
        tier="heavy",
        repo="https://github.com/helix-editor/helix.git",
        commit="ac94841019910ff405f31a8668389a06a169e0e5",
        ref_label="25.07.1",
        build_args=("--bin", "hx"),
        test_args=("--bin", "hx"),
        bin_rel="hx",
        edit_rel="helix-term/src/main.rs",
        same_size_verify="binary_contains",
        extra_env={"HELIX_DISABLE_AUTO_GRAMMAR_BUILD": "1"},
    ),
    "bevy": RepoSpec(
        name="bevy",
        tier="heavy",
        repo="https://github.com/bevyengine/bevy.git",
        commit="f667c282dad2c1419afb5836ded22a3ec263970e",
        ref_label="v0.18.1",
        build_args=("--example", "3d_scene"),
        test_args=("--example", "3d_scene"),
        bin_rel="examples/3d_scene",
        edit_rel="examples/3d/3d_scene.rs",
        same_size_verify="binary_contains",
    ),
    "smoke": RepoSpec(
        name="smoke",
        tier="smoke",
        repo=None,
        commit="synthetic-v1",
        ref_label="synthetic",
        build_args=("--bin", "smoke-app"),
        test_args=("--bin", "smoke-app"),
        bin_rel="smoke-app",
        edit_rel="src/main.rs",
        same_size_old=b"WZ_SMOKE_TAG_AAAA",
        same_size_new=b"WZ_SMOKE_TAG_BBBB",
        same_size_verify="stdout_contains",
        same_size_test_filter="smoke_tag_prints_marker",
    ),
}

DEFAULT_REPOS = ("omp-diff", "ripgrep", "just", "helix")
DEFAULT_WORKTREE_REPOS = ("omp-diff", "ripgrep")

# ---------------------------------------------------------------------------
# macOS / POSIX Telemetry Helpers
# ---------------------------------------------------------------------------


class _ProcTaskInfo(ctypes.Structure):
    _fields_ = [
        ("pti_virtual_size", ctypes.c_uint64),
        ("pti_resident_size", ctypes.c_uint64),
        ("pti_total_user", ctypes.c_uint64),
        ("pti_total_system", ctypes.c_uint64),
        ("pti_threads_user", ctypes.c_uint64),
        ("pti_threads_system", ctypes.c_uint64),
        ("pti_policy", ctypes.c_int32),
        ("pti_faults", ctypes.c_int32),
        ("pti_pageins", ctypes.c_int32),
        ("pti_cow_faults", ctypes.c_int32),
        ("pti_messages_sent", ctypes.c_int32),
        ("pti_messages_received", ctypes.c_int32),
        ("pti_syscalls_mach", ctypes.c_int32),
        ("pti_syscalls_unix", ctypes.c_int32),
        ("pti_csw", ctypes.c_int32),
        ("pti_threadnum", ctypes.c_int32),
        ("pti_numrunning", ctypes.c_int32),
        ("pti_priority", ctypes.c_int32),
    ]


class _MachTimebaseInfo(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_DARWIN_LIBPROC: Any = None
_DARWIN_TICK_TO_SEC: float | None = None


def _init_darwin_proc() -> tuple[Any, float]:
    global _DARWIN_LIBPROC, _DARWIN_TICK_TO_SEC
    if _DARWIN_LIBPROC is None and sys.platform == "darwin":
        try:
            _DARWIN_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            tb = _MachTimebaseInfo()
            libc.mach_timebase_info(ctypes.byref(tb))
            _DARWIN_TICK_TO_SEC = (tb.numer / tb.denom) / 1e9 if tb.denom else 1e-9
        except OSError:
            _DARWIN_LIBPROC = False
            _DARWIN_TICK_TO_SEC = 1e-9
    return _DARWIN_LIBPROC, (_DARWIN_TICK_TO_SEC or 1e-9)


def _parse_ps_cputime(text: str) -> float:
    """Parse `ps -o cputime=` values like `0:05.34`, `1:02:03.45`, or `1-02:03:04`."""
    s = text.strip()
    if not s:
        return 0.0
    days = 0
    if "-" in s:
        d_str, s = s.split("-", 1)
        days = int(d_str)
    parts = s.split(":")
    if len(parts) == 2:
        mins, secs = int(parts[0]), float(parts[1])
        hours = 0
    elif len(parts) == 3:
        hours, mins, secs = int(parts[0]), int(parts[1]), float(parts[2])
    else:
        return float(s)
    return days * 86400.0 + hours * 3600.0 + mins * 60.0 + secs


def sample_pid_stats(pids: set[int]) -> dict[int, tuple[float, float]]:
    """Return {pid: (cpu_seconds, rss_mb)} for live PIDs."""
    if not pids:
        return {}
    result: dict[int, tuple[float, float]] = {}
    if sys.platform == "darwin":
        libproc, tick_to_sec = _init_darwin_proc()
        if libproc:
            for pid in pids:
                info = _ProcTaskInfo()
                ret = libproc.proc_pidinfo(pid, 4, 0, ctypes.byref(info), ctypes.sizeof(info))
                if ret == ctypes.sizeof(info):
                    cpu_s = (info.pti_total_user + info.pti_total_system) * tick_to_sec
                    rss_mb = info.pti_resident_size / (1024.0 * 1024.0)
                    result[pid] = (cpu_s, rss_mb)
            return result

    # Fallback via `ps`
    pid_arg = ",".join(str(p) for p in sorted(pids))
    p = subprocess.run(
        ["ps", "-o", "pid=,cputime=,rss=", "-p", pid_arg],
        capture_output=True,
        text=True,
    )
    if p.returncode == 0:
        for line in p.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    pid = int(parts[0])
                    cpu_s = _parse_ps_cputime(parts[1])
                    rss_mb = float(parts[2]) / 1024.0
                    result[pid] = (cpu_s, rss_mb)
                except ValueError:
                    continue
    return result


def find_pids_touching_dir(directory: Path) -> set[int]:
    """Find PIDs holding open files/sockets under a small runtime directory."""
    if not directory.is_dir():
        return set()
    p = subprocess.run(
        ["lsof", "-t", "+D", str(directory)],
        capture_output=True,
        text=True,
    )
    pids: set[int] = set()
    for line in p.stdout.splitlines():
        s = line.strip()
        if s.isdigit():
            pid = int(s)
            if pid != os.getpid():
                pids.add(pid)
    return pids


@dataclass
class RunMeasurement:
    elapsed_s: float
    cpu_s: float
    child_peak_rss_mb: float
    returncode: int
    stdout: str
    stderr: str


def run_measured(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: float = 1800.0,
) -> RunMeasurement:
    """Run a subprocess and collect exact wall time, child-tree CPU, and peak RSS.

    Uses `os.wait4` on POSIX for microsecond CPU resolution and exact child-tree
    `ru_maxrss` without perturbing command stdout/stderr.
    """
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=out_f,
            stderr=err_f,
        )
        if hasattr(os, "wait4"):
            deadline = t0 + timeout
            rusage = None
            status = 0
            while True:
                pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                if pid == proc.pid:
                    break
                if time.perf_counter() > deadline:
                    proc.kill()
                    _, status, rusage = os.wait4(proc.pid, 0)
                    raise subprocess.TimeoutExpired(cmd, timeout)
                time.sleep(0.005)
            elapsed_s = time.perf_counter() - t0
            if os.WIFEXITED(status):
                rc = os.WEXITSTATUS(status)
            elif os.WIFSIGNALED(status):
                rc = -os.WTERMSIG(status)
            else:
                rc = 1
            proc.returncode = rc
            cpu_s = (rusage.ru_utime + rusage.ru_stime) if rusage is not None else 0.0
            maxrss = rusage.ru_maxrss if rusage is not None else 0
            # macOS ru_maxrss is in bytes; Linux ru_maxrss is in KiB.
            peak_rss_mb = (
                maxrss / (1024.0 * 1024.0)
                if sys.platform == "darwin"
                else maxrss / 1024.0
            )
        else:
            rc = proc.wait(timeout=timeout)
            elapsed_s = time.perf_counter() - t0
            cpu_s = 0.0
            peak_rss_mb = 0.0

        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")
        return RunMeasurement(
            elapsed_s=elapsed_s,
            cpu_s=cpu_s,
            child_peak_rss_mb=peak_rss_mb,
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
        )


# ---------------------------------------------------------------------------
# APFS Clone & Hardlink Deduplicated Disk Footprint Measurement
# ---------------------------------------------------------------------------


@dataclass
class DiskUsage:
    dedup_bytes: int
    logical_bytes: int
    files_scanned: int
    unique_inodes: int

    @property
    def dedup_mb(self) -> float:
        return self.dedup_bytes / (1024.0 * 1024.0)

    @property
    def logical_mb(self) -> float:
        return self.logical_bytes / (1024.0 * 1024.0)


def _merge_intervals_bytes(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


def _file_physical_extents_darwin(path: Path, size: int) -> list[tuple[int, int]] | None:
    """Return block-aligned physical device extents [(start, end), ...] via F_LOG2PHYS_EXT."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    extents: list[tuple[int, int]] = []
    try:
        off = 0
        # Guard against pathological loops on unusual filesystems.
        max_iters = max(64, (size // APFS_BLOCK_SIZE) + 16)
        iters = 0
        while off < size and iters < max_iters:
            iters += 1
            req = struct.pack(LOG2PHYS_FMT, 0, size - off, off)
            try:
                res = fcntl.fcntl(fd, F_LOG2PHYS_EXT, req)
            except OSError:
                return None
            _, contig, devoff = struct.unpack(LOG2PHYS_FMT, res)
            if contig <= 0:
                break
            if devoff >= 0:
                start = (devoff // APFS_BLOCK_SIZE) * APFS_BLOCK_SIZE
                end = ((devoff + contig + APFS_BLOCK_SIZE - 1) // APFS_BLOCK_SIZE) * APFS_BLOCK_SIZE
                extents.append((start, end))
            off += contig
    finally:
        os.close(fd)
    return extents if extents else None


def measure_disk_usage(paths: list[Path], exclude_names: set[str] | None = None) -> DiskUsage:
    """Measure both logical allocated blocks and APFS-clone/hardlink-deduped disk usage.

    - `logical_bytes`: sum of `st_blocks * 512` across every regular file in `paths`
      (double-counts APFS CoW clones and hardlinks, matching naive expansion cost).
    - `dedup_bytes`: deduplicates hardlinks by `(st_dev, st_ino)` AND deduplicates
      APFS copy-on-write clones (including partial CoW divergence) by merging
      physical block extents returned by `F_LOG2PHYS_EXT` per device.
    """
    seen_inodes: set[tuple[int, int]] = set()
    extents_by_dev: dict[int, list[tuple[int, int]]] = {}
    fallback_dedup_bytes = 0
    logical_bytes = 0
    files_scanned = 0
    is_darwin = sys.platform == "darwin"
    excludes = exclude_names or set()

    def _visit_file(p: Path) -> None:
        nonlocal fallback_dedup_bytes, logical_bytes, files_scanned
        try:
            st = os.lstat(p)
        except OSError:
            return
        if not os.path.stat.S_ISREG(st.st_mode):
            return
        files_scanned += 1
        alloc_bytes = st.st_blocks * 512
        logical_bytes += alloc_bytes

        inode_key = (st.st_dev, st.st_ino)
        if inode_key in seen_inodes:
            return
        seen_inodes.add(inode_key)

        if alloc_bytes == 0 or st.st_size == 0:
            return

        if is_darwin:
            flags = getattr(st, "st_flags", 0)
            if not (flags & UF_COMPRESSED):
                exts = _file_physical_extents_darwin(p, st.st_size)
                if exts is not None:
                    extents_by_dev.setdefault(st.st_dev, []).extend(exts)
                    return
        fallback_dedup_bytes += alloc_bytes

    visited_roots: set[Path] = set()
    for raw_root in paths:
        if not raw_root.exists():
            continue
        root = raw_root.resolve()
        if root in visited_roots:
            continue
        visited_roots.add(root)
        if root.is_file():
            _visit_file(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            # Prune symlinks-to-dirs (e.g. symlinked forge backend/bin) and excluded dirs.
            dirnames[:] = [
                d
                for d in dirnames
                if d not in excludes and not os.path.islink(os.path.join(dirpath, d))
            ]
            for fn in filenames:
                fp = Path(dirpath) / fn
                if fp.is_symlink():
                    continue
                _visit_file(fp)

    dedup_bytes = fallback_dedup_bytes
    for intervals in extents_by_dev.values():
        dedup_bytes += _merge_intervals_bytes(intervals)

    return DiskUsage(
        dedup_bytes=dedup_bytes,
        logical_bytes=logical_bytes,
        files_scanned=files_scanned,
        unique_inodes=len(seen_inodes),
    )


# ---------------------------------------------------------------------------
# Environment & Tool Discovery
# ---------------------------------------------------------------------------


def detect_toolchain() -> dict[str, Any]:
    rustc_path = Path(
        subprocess.check_output(
            ["rustup", "which", "--toolchain", NIGHTLY, "rustc"], text=True
        ).strip()
    )
    cargo_path = rustc_path.parent / f"cargo{EXE}"
    sysroot = Path(
        subprocess.check_output([str(rustc_path), "--print", "sysroot"], text=True).strip()
    )
    rustc_ver = subprocess.check_output([str(rustc_path), "--version"], text=True).strip()
    cargo_ver = subprocess.check_output([str(cargo_path), "--version"], text=True).strip()
    return {
        "name": NIGHTLY,
        "bin_dir": str(rustc_path.parent),
        "rustc": str(rustc_path),
        "cargo": str(cargo_path),
        "sysroot": str(sysroot),
        "rustc_version": rustc_ver,
        "cargo_version": cargo_ver,
    }


def detect_sdkroot() -> str | None:
    if sys.platform != "darwin":
        return None
    # Prefer Xcode.app's MacOSX.sdk over xcrun --show-sdk-path (which may point to
    # CommandLineTools' newer .tbd format that Xcode's linker rejects).
    try:
        dev_dir = subprocess.check_output(
            ["xcode-select", "-p"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if dev_dir:
            xcode_sdk = Path(dev_dir) / "Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
            if xcode_sdk.is_dir():
                return str(xcode_sdk)
    except (OSError, subprocess.CalledProcessError):
        pass
    for cand in (
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
    ):
        if Path(cand).is_dir():
            return cand
    try:
        out = subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out and Path(out).is_dir():
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    for cand in ("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",):
        if Path(cand).is_dir():
            return cand
    return None


def _clean_path(raw_path: str, toolchain_bin_dir: str) -> str:
    """Prepend pinned toolchain dir and strip kache shim / global whizzler bin dirs."""
    cleaned: list[str] = [toolchain_bin_dir]
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        low = entry.lower()
        if "kache/shims" in low or "kache\\shims" in low or low.endswith("/.whizzler/bin") or low.endswith("\\.whizzler\\bin"):
            continue
        if entry not in cleaned:
            cleaned.append(entry)
    return os.pathsep.join(cleaned)


def sanitized_base_env(toolchain_bin_dir: str, sdkroot: str | None) -> dict[str, str]:
    """Build a clean environment stripping all compiler-cache & tool variables."""
    strip_prefixes = (
        "WHIZZLER",
        "__WHIZZLER",
        "CARGO_",
        "RUST",
        "KACHE_",
        "SCCACHE",
        "FORGE_",
    )
    strip_exact = {"HOST_CC", "HOST_CXX", "CC_KNOWN_WRAPPER_CUSTOM"}
    keep_exact = {"RUSTUP_HOME", "CARGO_HOME", "HOME", "USER", "PATH", "LANG", "LC_ALL", "TMPDIR", "DEVELOPER_DIR"}
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if ku in strip_exact:
            continue
        if ku in keep_exact or not ku.startswith(strip_prefixes):
            env[k] = v
    env["PATH"] = _clean_path(env.get("PATH", ""), toolchain_bin_dir)
    env["RUSTUP_TOOLCHAIN"] = NIGHTLY
    if sdkroot:
        env["SDKROOT"] = sdkroot
    # Explicitly clear wrapper env vars so host ~/.cargo/config.toml wrappers NEVER leak.
    env["CARGO_BUILD_RUSTC_WRAPPER"] = ""
    env["CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER"] = ""
    env["RUSTC_WRAPPER"] = ""
    env["RUSTC_WORKSPACE_WRAPPER"] = ""
    return env


def detect_machine_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
    }
    if sys.platform == "darwin":
        for key, sysctl_key in (
            ("cpu_brand", "machdep.cpu.brand_string"),
            ("hw_model", "hw.model"),
            ("memsize_bytes", "hw.memsize"),
            ("perf_cores", "hw.perflevel0.physicalcpu"),
            ("eff_cores", "hw.perflevel1.physicalcpu"),
        ):
            p = subprocess.run(["sysctl", "-n", sysctl_key], capture_output=True, text=True)
            if p.returncode == 0 and p.stdout.strip():
                val = p.stdout.strip()
                info[key] = int(val) if val.isdigit() else val
    return info


@dataclass
class ToolBinaries:
    cargo: Path
    kache: Path | None
    forge_home: Path | None
    forge_bin: Path | None
    whizzler_bin: Path | None
    whizzler_plugin: Path | None
    whizzlerd_bin: Path | None
    versions: dict[str, str | None] = field(default_factory=dict)


def discover_tools(args: argparse.Namespace, tc: dict[str, Any], env_base: dict[str, str]) -> ToolBinaries:
    cargo_bin = Path(tc["cargo"])

    if args.kache_bin:
        kache_path_str: str | None = str(args.kache_bin)
    elif STAGED_KACHE_BIN.is_file():
        kache_path_str = str(STAGED_KACHE_BIN)
    else:
        kache_path_str = shutil.which("kache", path=env_base.get("PATH", ""))
    kache_bin = Path(kache_path_str).resolve() if kache_path_str and Path(kache_path_str).is_file() else None

    if args.forge_bin:
        forge_bin_cand = args.forge_bin
    elif STAGED_FORGE_BIN.is_file():
        forge_bin_cand = STAGED_FORGE_BIN
    else:
        forge_bin_cand = Path.home() / ".forge/bin/forge"
    forge_bin = forge_bin_cand.resolve() if forge_bin_cand.is_file() else None
    forge_home_cand = args.forge_home if args.forge_home else (forge_bin.parent.parent if forge_bin else Path.home() / ".forge")
    forge_home = forge_home_cand.resolve() if forge_home_cand.is_dir() else None

    wz_bin = args.whizzler_bin.resolve() if args.whizzler_bin and args.whizzler_bin.is_file() else (
        DEFAULT_WHIZZLER_BIN.resolve() if DEFAULT_WHIZZLER_BIN.is_file() else None
    )
    wz_plugin = args.whizzler_plugin.resolve() if args.whizzler_plugin and args.whizzler_plugin.is_file() else (
        DEFAULT_PLUGIN.resolve() if DEFAULT_PLUGIN.is_file() else None
    )
    wz_daemon = args.whizzlerd_bin.resolve() if args.whizzlerd_bin and args.whizzlerd_bin.is_file() else (
        DEFAULT_WHIZZLERD.resolve() if DEFAULT_WHIZZLERD.is_file() else None
    )

    versions: dict[str, str | None] = {"cargo": tc["cargo_version"]}
    if kache_bin:
        p = subprocess.run([str(kache_bin), "--version"], capture_output=True, text=True, env=env_base)
        versions["kache"] = p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else "unknown"
    else:
        versions["kache"] = None

    if forge_bin:
        p = subprocess.run([str(forge_bin), "--version"], capture_output=True, text=True, env=env_base)
        versions["forge"] = p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else "unknown"
    else:
        versions["forge"] = None

    if wz_bin:
        p = subprocess.run([str(wz_bin), "--version"], capture_output=True, text=True, env=env_base)
        versions["whizzler"] = p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else "unknown"
    else:
        versions["whizzler"] = None

    return ToolBinaries(
        cargo=cargo_bin,
        kache=kache_bin,
        forge_home=forge_home,
        forge_bin=forge_bin,
        whizzler_bin=wz_bin,
        whizzler_plugin=wz_plugin,
        whizzlerd_bin=wz_daemon,
        versions=versions,
    )


# ---------------------------------------------------------------------------
# Isolated Tool Session Context
# ---------------------------------------------------------------------------


@dataclass
class ToolSession:
    tool: str
    iso_dir: Path
    env: dict[str, str]
    invoke_prefix: list[str]
    cache_dirs: list[Path]  # directories included in disk footprint (excluding static symlinks)
    mode: str
    jobs: int
    bins: ToolBinaries
    whizzler_home: Path | None = None
    kache_runtime_dir: Path | None = None
    forge_home: Path | None = None

    def build_command(
        self,
        subcmd: str,
        extra_args: list[str],
        release: bool = False,
        target_dir: Path | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        cmd = [*self.invoke_prefix, subcmd, "--offline"]
        if release:
            cmd.append("--release")
        if self.mode == "matched":
            cmd.extend(["-j", str(self.jobs)])
        cmd.extend(extra_args)

        run_env = dict(self.env)
        if target_dir is not None:
            run_env["CARGO_TARGET_DIR"] = str(target_dir)
        return cmd, run_env

    def daemon_pids(self) -> set[int]:
        """Discover PIDs of background daemons owned strictly by this isolated session."""
        pids: set[int] = set()
        if self.tool == "whizzler" and self.whizzler_home is not None:
            wz_bin = self.whizzler_home / "bin" / f"whizzler{EXE}"
            if wz_bin.is_file():
                p = subprocess.run(
                    [str(wz_bin), "pool", "list"],
                    env=self.env,
                    capture_output=True,
                    text=True,
                )
                if p.returncode == 0:
                    for line in p.stdout.splitlines():
                        m = re.match(r"^\s*\S+\s+\S+\s+\S+\s+(\d+)\s+", line)
                        if m:
                            pids.add(int(m.group(1)))
            pids |= find_pids_touching_dir(self.whizzler_home / "crew")
        elif self.tool == "kache" and self.kache_runtime_dir is not None:
            state_file = self.kache_runtime_dir / "daemon.state.json"
            if state_file.is_file():
                try:
                    data = json.loads(state_file.read_text(encoding="utf-8"))
                    if isinstance(data.get("pid"), int):
                        pids.add(data["pid"])
                except (OSError, json.JSONDecodeError):
                    pass
            pids |= find_pids_touching_dir(self.kache_runtime_dir)
        elif self.tool == "forge" and self.forge_home is not None:
            pids |= find_pids_touching_dir(self.forge_home / "scheduler")
        return pids

    def shutdown(self) -> None:
        """Stop any isolated daemons started by this session (never host daemons)."""
        if self.tool == "whizzler" and self.whizzler_home is not None:
            wz_bin = self.whizzler_home / "bin" / f"whizzler{EXE}"
            if wz_bin.is_file():
                subprocess.run(
                    [str(wz_bin), "pool", "shutdown"],
                    env=self.env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        elif self.tool == "kache" and self.bins.kache is not None:
            subprocess.run(
                [str(self.bins.kache), "daemon", "stop"],
                env=self.env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def _prepare_isolated_cargo_home(iso_dir: Path, base_env: dict[str, str]) -> Path:
    """Create an isolated CARGO_HOME symlinking host registry/git without host config.toml."""
    host_cargo_home = Path(base_env.get("CARGO_HOME") or (Path.home() / ".cargo")).resolve()
    iso_cargo_home = iso_dir / "cargo-home"
    iso_cargo_home.mkdir(parents=True, exist_ok=True)
    for sub in ("registry", "git"):
        src = host_cargo_home / sub
        dst = iso_cargo_home / sub
        if src.exists() and not dst.exists():
            dst.symlink_to(src, target_is_directory=True)
    return iso_cargo_home


def create_tool_session(
    tool: str,
    iso_dir: Path,
    base_env: dict[str, str],
    extra_env: dict[str, str],
    bins: ToolBinaries,
    mode: str,
    jobs: int,
    deploy_cwd: Path,
) -> ToolSession:
    iso_dir.mkdir(parents=True, exist_ok=True)
    scratch_tmp = iso_dir / "tmp"
    scratch_tmp.mkdir(exist_ok=True)
    iso_cargo_home = _prepare_isolated_cargo_home(iso_dir, base_env)
    env = dict(base_env, **extra_env)
    env["CARGO_HOME"] = str(iso_cargo_home)
    env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(scratch_tmp)
    env["CARGO_NET_OFFLINE"] = "true"
    env.pop("CARGO_BUILD_JOBS", None)

    if tool == "cargo":
        return ToolSession(
            tool="cargo",
            iso_dir=iso_dir,
            env=env,
            invoke_prefix=[str(bins.cargo)],
            cache_dirs=[],
            mode=mode,
            jobs=jobs,
            bins=bins,
        )

    if tool == "kache":
        if not bins.kache:
            raise RuntimeError("`kache` binary not found")
        cache_dir = iso_dir / "kache-cache"
        rt_dir = iso_dir / "kache-run"
        xdg_dir = iso_dir / "xdg"
        cache_dir.mkdir(parents=True, exist_ok=True)
        rt_dir.mkdir(parents=True, exist_ok=True)
        xdg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = iso_dir / "kache.toml"
        cfg_file.write_text(
            f'[cache]\nlocal_store = "{cache_dir.as_posix()}"\n',
            encoding="utf-8",
        )
        # Clear RUSTC_WRAPPER so Cargo honors CARGO_BUILD_RUSTC_WRAPPER=<kache>.
        env.pop("RUSTC_WRAPPER", None)
        env.pop("RUSTC_WORKSPACE_WRAPPER", None)
        env.pop("CARGO_BUILD_JOBS", None)
        env["PATH"] = os.pathsep.join([str(bins.kache.parent), env["PATH"]])
        env["CARGO_BUILD_RUSTC_WRAPPER"] = str(bins.kache)
        env["KACHE_CACHE_DIR"] = str(cache_dir)
        env["KACHE_RUNTIME_DIR"] = str(rt_dir)
        env["KACHE_CONFIG"] = str(cfg_file)
        env["XDG_CONFIG_HOME"] = str(xdg_dir)
        return ToolSession(
            tool="kache",
            iso_dir=iso_dir,
            env=env,
            invoke_prefix=[str(bins.cargo)],
            cache_dirs=[cache_dir],
            mode=mode,
            jobs=jobs,
            bins=bins,
            kache_runtime_dir=rt_dir,
        )

    if tool == "forge":
        if not bins.forge_bin or not bins.forge_home:
            raise RuntimeError("`forge` binary or ~/.forge installation not found")
        fhome = iso_dir / "forge-home"
        fhome.mkdir(parents=True, exist_ok=True)
        for part in ("bin", "backend", "manifest.json"):
            src = bins.forge_home / part
            dst = fhome / part
            if src.exists() and not dst.exists():
                dst.symlink_to(src)
        fstore = fhome / "store"
        fstore.mkdir(exist_ok=True)
        env["FORGE_HOME"] = str(fhome)
        env["FORGE_STORE"] = str(fstore)
        env["FORGE_OFFLINE"] = "1"
        if mode == "matched":
            env["FORGE_JOBS"] = str(jobs)
        return ToolSession(
            tool="forge",
            iso_dir=iso_dir,
            env=env,
            invoke_prefix=[str(fhome / "bin" / f"forge{EXE}")],
            cache_dirs=[fstore, fhome / "cache"],
            mode=mode,
            jobs=jobs,
            bins=bins,
            forge_home=fhome,
        )

    if tool == "whizzler":
        if not bins.whizzler_bin or not bins.whizzler_plugin:
            raise RuntimeError(
                f"Whizzler CLI ({bins.whizzler_bin}) or v2 plugin ({bins.whizzler_plugin}) not found"
            )
        whome = iso_dir / "whizzler-home"
        whome.mkdir(parents=True, exist_ok=True)
        env["WHIZZLER_HOME"] = str(whome)
        env["WHIZZLER_EXPLAIN"] = "1"
        if mode == "matched":
            env["WHIZZLER_CPU_CONCURRENCY"] = str(jobs)
        deploy_cmd = [
            str(bins.whizzler_bin),
            "kit",
            "deploy",
            "--plugin",
            str(bins.whizzler_plugin),
        ]
        if bins.whizzlerd_bin and bins.whizzlerd_bin.is_file():
            deploy_cmd.extend(["--whizzlerd", str(bins.whizzlerd_bin)])
        p = subprocess.run(deploy_cmd, cwd=deploy_cwd, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"whizzler kit deploy failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
        wz_bin = whome / "bin" / f"whizzler{EXE}"
        env["PATH"] = os.pathsep.join([str(whome / "bin"), env["PATH"]])
        return ToolSession(
            tool="whizzler",
            iso_dir=iso_dir,
            env=env,
            invoke_prefix=[str(wz_bin)],
            cache_dirs=[whome / "depot", whome / "cache"],
            mode=mode,
            jobs=jobs,
            bins=bins,
            whizzler_home=whome,
        )

    raise ValueError(f"Unsupported tool: {tool}")


def count_llvm_fallbacks(output: str) -> int:
    return sum(1 for line in output.splitlines() if "llvm fallback" in line.lower())


def run_with_daemon_telemetry(
    session: ToolSession,
    cmd: list[str],
    cwd: Path,
    run_env: dict[str, str],
) -> tuple[RunMeasurement, float, float]:
    """Execute `cmd` and return (RunMeasurement, cpu_daemon_s, daemon_rss_mb)."""
    before_pids = session.daemon_pids()
    before_stats = sample_pid_stats(before_pids)

    meas = run_measured(cmd, cwd, run_env)

    after_pids = session.daemon_pids()
    after_stats = sample_pid_stats(after_pids)

    cpu_daemon_s = 0.0
    daemon_rss_mb = 0.0
    for pid, (cpu_after, rss_after) in after_stats.items():
        daemon_rss_mb += rss_after
        if pid in before_stats:
            cpu_daemon_s += max(0.0, cpu_after - before_stats[pid][0])
        else:
            cpu_daemon_s += cpu_after
    return meas, cpu_daemon_s, daemon_rss_mb


# ---------------------------------------------------------------------------
# Repository Preparation (Clone, Synthetic Smoke, Prefetch)
# ---------------------------------------------------------------------------


def _git(args: list[str], cwd: Path, env: dict[str, str]) -> str:
    p = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({p.returncode}):\n{p.stderr}")
    return p.stdout


def create_synthetic_smoke_repo(dest: Path, env: dict[str, str]) -> None:
    """Create a tiny zero-dependency local git repo for fast self-test / smoke runs."""
    if (dest / ".git").exists():
        return
    (dest / "src").mkdir(parents=True, exist_ok=True)
    (dest / "Cargo.toml").write_text(
        '[package]\n'
        'name = "smoke-app"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n'
        '\n'
        '[workspace]\n',
        encoding="utf-8",
    )
    (dest / "src/helper.rs").write_text(
        "pub fn compute(n: u64) -> u64 {\n"
        "    let mut acc: u64 = 1;\n"
        "    for i in 1..=n {\n"
        "        acc = acc.wrapping_mul(31).wrapping_add(i);\n"
        "    }\n"
        "    acc\n"
        "}\n",
        encoding="utf-8",
    )
    (dest / "src/main.rs").write_text(
        "mod helper;\n"
        "\n"
        'pub const SMOKE_MARKER: &str = "WZ_SMOKE_TAG_AAAA";\n'
        "\n"
        "pub fn run_calc(x: u64) -> u64 {\n"
        "    helper::compute(x)\n"
        "}\n"
        "\n"
        "fn main() {\n"
        '    println!("{} {}", SMOKE_MARKER, run_calc(16));\n'
        "}\n"
        "\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n"
        "\n"
        "    #[test]\n"
        "    fn smoke_tag_prints_marker() {\n"
        '        println!("MARKER={}", SMOKE_MARKER);\n'
        "        assert!(run_calc(16) > 0);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    _git(["init", "-q"], dest, env)
    _git(["add", "."], dest, env)
    _git(
        [
            "-c", "user.name=whizzler-bench",
            "-c", "user.email=bench@whizzler.local",
            "commit", "-q", "-m", "initial synthetic smoke crate",
        ],
        dest,
        env,
    )


def prepare_repo(spec: RepoSpec, repos_root: Path, env_base: dict[str, str]) -> Path:
    """Clone (or reuse) pinned commit into `repos_root/<name>` and prefetch Cargo deps."""
    dest = repos_root / spec.name
    if spec.repo is None:
        create_synthetic_smoke_repo(dest, env_base)
        return dest

    git_env = dict(env_base)
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[prep] cloning {spec.name} ({spec.repo} @ {spec.ref_label} / {spec.commit[:12]})...", flush=True)
        _git(["init", "-q", str(dest)], dest.parent, git_env)
        _git(["-C", str(dest), "remote", "add", "origin", spec.repo], dest.parent, git_env)
        _git(["-C", str(dest), "fetch", "--depth", "1", "-q", "origin", spec.commit], dest.parent, git_env)
        _git(["-C", str(dest), "checkout", "-q", "FETCH_HEAD"], dest.parent, git_env)
    else:
        head = _git(["-C", str(dest), "rev-parse", "HEAD"], dest.parent, git_env).strip()
        if head != spec.commit:
            _git(["-C", str(dest), "fetch", "--depth", "1", "-q", "origin", spec.commit], dest.parent, git_env)
            _git(["-C", str(dest), "checkout", "-q", "-f", "FETCH_HEAD"], dest.parent, git_env)

    # Untimed offline dependency prefetch
    work_cwd = dest if (spec.workspace_root or not spec.subdir) else (dest / spec.subdir)
    fetch_env = dict(env_base, **spec.extra_env)
    fetch_env.pop("CARGO_NET_OFFLINE", None)
    cargo_cmd = ["cargo", "fetch", "--locked"] if (work_cwd / "Cargo.lock").is_file() else ["cargo", "fetch"]
    print(f"[prep] prefetching crates for {spec.name}...", flush=True)
    p = subprocess.run(cargo_cmd, cwd=work_cwd, env=fetch_env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cargo fetch failed for {spec.name} ({p.returncode}):\n{p.stderr[-1500:]}")
    return dest


def repo_build_cwd(worktree: Path, spec: RepoSpec) -> Path:
    if spec.subdir and not spec.workspace_root:
        return worktree / spec.subdir
    return worktree


# ---------------------------------------------------------------------------
# Leaf Edit & Same-Size-Mtime Edit Helpers
# ---------------------------------------------------------------------------


def resolve_edit_file(worktree: Path, spec: RepoSpec) -> Path:
    if spec.edit_rel:
        cand = worktree / spec.edit_rel
        if cand.is_file():
            return cand
    search_root = (worktree / spec.subdir) if spec.subdir else worktree
    for rel in ("src/lib.rs", "src/main.rs"):
        cand = search_root / rel
        if cand.is_file():
            return cand
    for rs in sorted(search_root.rglob("*.rs")):
        if "target" not in rs.parts:
            return rs
    raise RuntimeError(f"Could not find a .rs edit target in {worktree}")


def apply_leaf_edit(edit_path: Path, tag: str) -> bytes:
    """Append a real, type-checked Rust function to `edit_path` and return original bytes."""
    original = edit_path.read_bytes()
    ident = re.sub(r"[^a-zA-Z0-9_]", "_", tag)
    snippet = (
        f"\n#[allow(dead_code)]\n"
        f"fn __wz_bench_leaf_{ident}(x: u64) -> u64 {{ x.wrapping_add({abs(hash(tag)) % 997 + 1}) }}\n"
    ).encode("utf-8")
    edit_path.write_bytes(original + snippet)
    return original


def find_same_size_mutation(edit_path: Path, spec: RepoSpec) -> tuple[bytes, bytes]:
    """Return (old_bytes, new_bytes) with identical byte length present in `edit_path`."""
    content = edit_path.read_bytes()
    if spec.same_size_old and spec.same_size_new:
        assert len(spec.same_size_old) == len(spec.same_size_new), "same-size mutation lengths must match"
        if spec.same_size_old in content:
            return spec.same_size_old, spec.same_size_new

    # Auto-discover a unique ASCII string literal (>= 12 chars, no escapes) in the file.
    text = content.decode("utf-8", errors="ignore")
    for m in re.finditer(r'"([A-Za-z][A-Za-z0-9 _\-.:/]{11,60})"', text):
        lit = m.group(1)
        if "\\" in lit or "{" in lit or "}" in lit:
            continue
        old_b = lit.encode("utf-8")
        if content.count(old_b) != 1:
            continue
        # Flip the first letter's case/char to guarantee distinct bytes of identical length.
        first = chr(ord(lit[0]) + 1) if lit[0] not in ("Z", "z") else chr(ord(lit[0]) - 1)
        new_b = (first + lit[1:]).encode("utf-8")
        assert len(old_b) == len(new_b) and old_b != new_b
        return old_b, new_b

    raise RuntimeError(f"Could not locate a same-size verifiable literal in {edit_path}")


def write_same_size_preserve_mtime(path: Path, old_bytes: bytes, new_bytes: bytes) -> tuple[int, int]:
    """Replace `old_bytes` with `new_bytes` (exact same length) and restore exact mtime/atime."""
    assert len(old_bytes) == len(new_bytes), "replacement must preserve exact byte length"
    st = os.stat(path)
    data = path.read_bytes()
    assert old_bytes in data, f"expected bytes {old_bytes!r} not found in {path}"
    updated = data.replace(old_bytes, new_bytes, 1)
    assert len(updated) == len(data), "file size changed during same-size edit"
    path.write_bytes(updated)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    st_after = os.stat(path)
    assert st_after.st_size == st.st_size, "size mismatch after same-size write"
    assert st_after.st_mtime_ns == st.st_mtime_ns, "mtime mismatch after os.utime"
    return st.st_atime_ns, st.st_mtime_ns


def find_built_binary(target_dir: Path, profile: str, spec: RepoSpec) -> Path | None:
    if spec.bin_rel:
        cand = target_dir / profile / f"{spec.bin_rel}{EXE}"
        if cand.is_file():
            return cand
    return None


def find_test_executable(target_dir: Path, spec: RepoSpec) -> Path | None:
    """Locate the compiled test binary in Cargo 1.102+ (`debug/build/*/*/out/`) or legacy (`debug/deps/`)."""
    search_dirs: list[Path] = []
    deps_dir = target_dir / "debug" / "deps"
    if deps_dir.is_dir():
        search_dirs.append(deps_dir)
    build_dir = target_dir / "debug" / "build"
    if build_dir.is_dir():
        for out_dir in build_dir.glob("*/*/out"):
            if out_dir.is_dir():
                search_dirs.append(out_dir)

    if not search_dirs:
        return None

    prefixes = []
    if spec.bin_rel:
        prefixes.append(Path(spec.bin_rel).name.replace("-", "_"))
    prefixes.append(spec.name.replace("-", "_"))
    skip_suffixes = (".d", ".rlib", ".rmeta", ".o", ".a", ".dylib", ".so", ".dll", ".pdb", ".json")

    candidates: list[Path] = []
    for d in search_dirs:
        for p in d.iterdir():
            if not p.is_file() or p.suffix in skip_suffixes:
                continue
            if not os.access(p, os.X_OK):
                continue
            if any(p.name.startswith(pref + "-") or p.name == pref for pref in prefixes):
                candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda x: x.stat().st_mtime_ns, reverse=True)
    return candidates[0]


def verify_same_size_effect(
    target_dir: Path,
    spec: RepoSpec,
    expected_bytes: bytes,
    is_edited: bool,
    cwd: Path,
    env: dict[str, str],
) -> tuple[bool, str]:
    """Verify the built executable/test actually reflects the edited (or reverted) code."""
    exe = find_test_executable(target_dir, spec) or find_built_binary(target_dir, "debug", spec)
    if exe is None or not exe.is_file():
        return False, "no executable found to verify"

    if spec.same_size_verify == "stdout_contains":
        cmd = [str(exe)]
        if spec.same_size_test_filter:
            cmd.extend([spec.same_size_test_filter, "--nocapture"])
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        combined = p.stdout + p.stderr
        marker = expected_bytes.decode("utf-8", errors="replace")
        ran_any = ("running 0 tests" not in combined)
        ok = (p.returncode == 0) and ran_any and (marker in combined)
        return ok, f"rc={p.returncode} ran={ran_any} marker_present={marker in combined}"

    if spec.same_size_verify == "test_fails_on_edit":
        cmd = [str(exe)]
        if spec.same_size_test_filter:
            cmd.append(spec.same_size_test_filter)
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        combined = p.stdout + p.stderr
        ran_any = ("running 0 tests" not in combined)
        # When edited, the mutated assertion MUST fail cleanly (rc > 0, e.g. 101,
        # never a signal crash like SIGABRT -6) if the tool rebuilt.
        # When reverted, the original assertion MUST pass (rc == 0).
        ok = ran_any and ((p.returncode > 0) if is_edited else (p.returncode == 0))
        return ok, f"test_rc={p.returncode} ran={ran_any} expected_positive={is_edited}"

    # Default: binary_contains — check the literal bytes inside the built executable.
    blob = exe.read_bytes()
    present = expected_bytes in blob
    return present, f"bytes_in_binary={present} ({exe.name})"


# ---------------------------------------------------------------------------
# Row Recording & Benchmark Runners
# ---------------------------------------------------------------------------


def make_row(
    *,
    repo: str,
    tier: str,
    profile: str,
    mode: str,
    workflow: str,
    tool: str,
    elapsed_s: float,
    cpu_s: float,
    cpu_daemon_s: float,
    peak_rss_mb: float,
    disk: DiskUsage,
    binary_size_mb: float | None,
    llvm_fallbacks: int | None,
    status: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cpu_total_s = cpu_s + cpu_daemon_s
    row: dict[str, Any] = {
        "repo": repo,
        "tier": tier,
        "profile": profile,
        "mode": mode,
        "workflow": workflow,
        "tool": tool,
        "elapsed_s": round(elapsed_s, 4),
        "cpu_s": round(cpu_s, 4),
        "cpu_daemon_s": round(cpu_daemon_s, 4),
        "cpu_total_s": round(cpu_total_s, 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "disk_dedup_mb": round(disk.dedup_mb, 2),
        "disk_logical_mb": round(disk.logical_mb, 2),
        "binary_size_mb": round(binary_size_mb, 3) if binary_size_mb is not None else None,
        "llvm_fallbacks": llvm_fallbacks,
        "status": status,
    }
    if extra:
        row["detail"] = extra
    return row


def _log_row(row: dict[str, Any]) -> None:
    bin_s = f"{row['binary_size_mb']:.2f}MB" if row["binary_size_mb"] is not None else "-"
    fb_s = str(row["llvm_fallbacks"]) if row["llvm_fallbacks"] is not None else "-"
    print(
        f"  [{row['repo']}|{row['profile']}|{row['mode']}|{row['workflow']}|{row['tool']:8s}] "
        f"wall={row['elapsed_s']:.3f}s cpu={row['cpu_total_s']:.3f}s (daemon={row['cpu_daemon_s']:.3f}s) "
        f"rss={row['peak_rss_mb']:.1f}MB disk={row['disk_dedup_mb']:.1f}/{row['disk_logical_mb']:.1f}MB "
        f"bin={bin_s} fb={fb_s} status={row['status']}",
        flush=True,
    )


def run_cold_workflow(
    spec: RepoSpec,
    base_repo: Path,
    profile: str,
    mode: str,
    tool: str,
    jobs: int,
    workdir: Path,
    env_base: dict[str, str],
    bins: ToolBinaries,
) -> dict[str, Any]:
    """Run an isolated cold debug or cold release build for one (repo, profile, mode, tool)."""
    workflow = f"cold_{profile}"
    run_root = workdir / "cold" / spec.name / f"{profile}-{mode}-{tool}"
    if run_root.exists():
        shutil.rmtree(run_root, ignore_errors=True)
    run_root.mkdir(parents=True, exist_ok=True)

    wt_dir = run_root / "wt"
    target_dir = run_root / "target"
    iso_dir = run_root / "tool-iso"
    _git(["-C", str(base_repo), "worktree", "add", "--detach", "-q", str(wt_dir), "HEAD"], workdir, env_base)
    cwd = repo_build_cwd(wt_dir, spec)

    session: ToolSession | None = None
    try:
        session = create_tool_session(
            tool=tool,
            iso_dir=iso_dir,
            base_env=env_base,
            extra_env=spec.extra_env,
            bins=bins,
            mode=mode,
            jobs=jobs,
            deploy_cwd=cwd,
        )
        cmd, run_env = session.build_command(
            "build",
            list(spec.build_args),
            release=(profile == "release"),
            target_dir=target_dir,
        )
        meas, cpu_daemon_s, daemon_rss_mb = run_with_daemon_telemetry(session, cmd, cwd, run_env)
        disk = measure_disk_usage([target_dir, *session.cache_dirs])
        bin_path = find_built_binary(target_dir, profile, spec)
        bin_mb = (bin_path.stat().st_size / (1024.0 * 1024.0)) if bin_path else None
        fb = count_llvm_fallbacks(meas.stdout + "\n" + meas.stderr) if tool == "whizzler" else None
        status = "PASS" if meas.returncode == 0 else f"FAIL(rc={meas.returncode})"
        extra: dict[str, Any] = {
            "child_peak_rss_mb": round(meas.child_peak_rss_mb, 2),
            "daemon_rss_mb": round(daemon_rss_mb, 2),
            "files_scanned": disk.files_scanned,
            "unique_inodes": disk.unique_inodes,
        }
        if meas.returncode != 0:
            extra["stderr_tail"] = (meas.stderr or meas.stdout)[-1200:]
        row = make_row(
            repo=spec.name,
            tier=spec.tier,
            profile=profile,
            mode=mode,
            workflow=workflow,
            tool=tool,
            elapsed_s=meas.elapsed_s,
            cpu_s=meas.cpu_s,
            cpu_daemon_s=cpu_daemon_s,
            peak_rss_mb=meas.child_peak_rss_mb + daemon_rss_mb,
            disk=disk,
            binary_size_mb=bin_mb,
            llvm_fallbacks=fb,
            status=status,
            extra=extra,
        )
        _log_row(row)
        return row
    finally:
        if session is not None:
            session.shutdown()
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "remove", "--force", str(wt_dir)],
            env=env_base,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(run_root, ignore_errors=True)


def run_worktree_suite(
    spec: RepoSpec,
    base_repo: Path,
    mode: str,
    tool: str,
    jobs: int,
    selected_workflows: set[str],
    unchanged_runs: int,
    fresh_worktree_count: int,
    single_edit_count: int,
    workdir: Path,
    env_base: dict[str, str],
    bins: ToolBinaries,
) -> list[dict[str, Any]]:
    """Run mr-boxington-style debug worktree & agent workflows for one (repo, mode, tool)."""
    rows: list[dict[str, Any]] = []
    suite_root = workdir / "worktree" / spec.name / f"{mode}-{tool}"
    if suite_root.exists():
        shutil.rmtree(suite_root, ignore_errors=True)
    suite_root.mkdir(parents=True, exist_ok=True)

    wt_main = suite_root / "wt-main"
    tgt_main = suite_root / "target-main"
    iso_dir = suite_root / "tool-iso"
    created_worktrees: list[Path] = []

    def _add_worktree(dest: Path) -> Path:
        _git(["-C", str(base_repo), "worktree", "add", "--detach", "-q", str(dest), "HEAD"], workdir, env_base)
        created_worktrees.append(dest)
        return dest

    def _remove_worktree(dest: Path) -> None:
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "remove", "--force", str(dest)],
            env=env_base,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if dest in created_worktrees:
            created_worktrees.remove(dest)

    _add_worktree(wt_main)
    main_cwd = repo_build_cwd(wt_main, spec)
    session: ToolSession | None = None

    def _test_cmd(target_dir: Path) -> tuple[list[str], dict[str, str]]:
        assert session is not None
        return session.build_command(
            "test",
            ["--no-run", *spec.test_args],
            release=False,
            target_dir=target_dir,
        )

    def _test_bin_size(target_dir: Path) -> float | None:
        exe = find_test_executable(target_dir, spec) or find_built_binary(target_dir, "debug", spec)
        return (exe.stat().st_size / (1024.0 * 1024.0)) if exe and exe.is_file() else None

    try:
        session = create_tool_session(
            tool=tool,
            iso_dir=iso_dir,
            base_env=env_base,
            extra_env=spec.extra_env,
            bins=bins,
            mode=mode,
            jobs=jobs,
            deploy_cwd=main_cwd,
        )

        # 1. worktree_seed (always needed to seed the warm cache/depot for subsequent workflows)
        cmd, run_env = _test_cmd(tgt_main)
        meas, d_cpu, d_rss = run_with_daemon_telemetry(session, cmd, main_cwd, run_env)
        disk = measure_disk_usage([tgt_main, *session.cache_dirs])
        fb = count_llvm_fallbacks(meas.stdout + "\n" + meas.stderr) if tool == "whizzler" else None
        cold_ok = meas.returncode == 0
        if "worktree_seed" in selected_workflows:
            row = make_row(
                repo=spec.name,
                tier=spec.tier,
                profile="debug",
                mode=mode,
                workflow="worktree_seed",
                tool=tool,
                elapsed_s=meas.elapsed_s,
                cpu_s=meas.cpu_s,
                cpu_daemon_s=d_cpu,
                peak_rss_mb=meas.child_peak_rss_mb + d_rss,
                disk=disk,
                binary_size_mb=_test_bin_size(tgt_main),
                llvm_fallbacks=fb,
                status="PASS" if cold_ok else f"FAIL(rc={meas.returncode})",
                extra=None if cold_ok else {"stderr_tail": (meas.stderr or meas.stdout)[-1200:]},
            )
            _log_row(row)
            rows.append(row)
        if not cold_ok:
            return rows

        # 2. fresh_worktree (3x sequential fresh git worktrees against warm cache/depot)
        if "fresh_worktree" in selected_workflows:
            fw_walls, fw_cpus, fw_dcpus, fw_rsss, fw_fbs = [], [], [], [], []
            fw_wts: list[Path] = []
            fw_tgts: list[Path] = []
            all_ok = True
            for i in range(fresh_worktree_count):
                wt_i = _add_worktree(suite_root / f"wt-fresh-{i}")
                tgt_i = suite_root / f"target-fresh-{i}"
                fw_wts.append(wt_i)
                fw_tgts.append(tgt_i)
                c_i, e_i = _test_cmd(tgt_i)
                m_i, dc_i, dr_i = run_with_daemon_telemetry(session, c_i, repo_build_cwd(wt_i, spec), e_i)
                fw_walls.append(m_i.elapsed_s)
                fw_cpus.append(m_i.cpu_s)
                fw_dcpus.append(dc_i)
                fw_rsss.append(m_i.child_peak_rss_mb + dr_i)
                if tool == "whizzler":
                    fw_fbs.append(count_llvm_fallbacks(m_i.stdout + "\n" + m_i.stderr))
                if m_i.returncode != 0:
                    all_ok = False
            disk_fw = measure_disk_usage([tgt_main, *fw_tgts, *session.cache_dirs])
            row = make_row(
                repo=spec.name,
                tier=spec.tier,
                profile="debug",
                mode=mode,
                workflow="fresh_worktree",
                tool=tool,
                elapsed_s=statistics.median(fw_walls),
                cpu_s=statistics.median(fw_cpus),
                cpu_daemon_s=statistics.median(fw_dcpus),
                peak_rss_mb=max(fw_rsss),
                disk=disk_fw,
                binary_size_mb=_test_bin_size(fw_tgts[-1]),
                llvm_fallbacks=sum(fw_fbs) if tool == "whizzler" else None,
                status="PASS" if all_ok else "FAIL",
                extra={
                    "runs": fresh_worktree_count,
                    "samples_s": [round(x, 4) for x in fw_walls],
                    "total_elapsed_s": round(sum(fw_walls), 4),
                },
            )
            _log_row(row)
            rows.append(row)
            for wt_i, tgt_i in zip(fw_wts, fw_tgts):
                _remove_worktree(wt_i)
                shutil.rmtree(tgt_i, ignore_errors=True)

        # 3. unchanged_test (repeated no-op test --no-run xN)
        if "unchanged_test" in selected_workflows:
            u_walls, u_cpus, u_dcpus, u_rsss, u_fbs = [], [], [], [], []
            all_ok = True
            for _ in range(unchanged_runs):
                c_u, e_u = _test_cmd(tgt_main)
                m_u, dc_u, dr_u = run_with_daemon_telemetry(session, c_u, main_cwd, e_u)
                u_walls.append(m_u.elapsed_s)
                u_cpus.append(m_u.cpu_s)
                u_dcpus.append(dc_u)
                u_rsss.append(m_u.child_peak_rss_mb + dr_u)
                if tool == "whizzler":
                    u_fbs.append(count_llvm_fallbacks(m_u.stdout + "\n" + m_u.stderr))
                if m_u.returncode != 0:
                    all_ok = False
            disk_u = measure_disk_usage([tgt_main, *session.cache_dirs])
            row = make_row(
                repo=spec.name,
                tier=spec.tier,
                profile="debug",
                mode=mode,
                workflow="unchanged_test",
                tool=tool,
                elapsed_s=statistics.median(u_walls),
                cpu_s=statistics.median(u_cpus),
                cpu_daemon_s=statistics.median(u_dcpus),
                peak_rss_mb=max(u_rsss),
                disk=disk_u,
                binary_size_mb=_test_bin_size(tgt_main),
                llvm_fallbacks=sum(u_fbs) if tool == "whizzler" else None,
                status="PASS" if all_ok else "FAIL",
                extra={
                    "runs": unchanged_runs,
                    "samples_s": [round(x, 4) for x in u_walls],
                    "total_elapsed_s": round(sum(u_walls), 4),
                },
            )
            _log_row(row)
            rows.append(row)

        # 4. single_edit + 5. revert_edit
        if "single_edit" in selected_workflows or "revert_edit" in selected_workflows:
            edit_file = resolve_edit_file(wt_main, spec)
            original_bytes = edit_file.read_bytes()
            se_walls, se_cpus, se_dcpus, se_rsss, se_fbs = [], [], [], [], []
            se_ok = True
            for i in range(single_edit_count):
                edit_file.write_bytes(original_bytes)
                apply_leaf_edit(edit_file, f"single_{i}")
                c_s, e_s = _test_cmd(tgt_main)
                m_s, dc_s, dr_s = run_with_daemon_telemetry(session, c_s, main_cwd, e_s)
                se_walls.append(m_s.elapsed_s)
                se_cpus.append(m_s.cpu_s)
                se_dcpus.append(dc_s)
                se_rsss.append(m_s.child_peak_rss_mb + dr_s)
                if tool == "whizzler":
                    se_fbs.append(count_llvm_fallbacks(m_s.stdout + "\n" + m_s.stderr))
                if m_s.returncode != 0:
                    se_ok = False
            if "single_edit" in selected_workflows:
                disk_se = measure_disk_usage([tgt_main, *session.cache_dirs])
                row = make_row(
                    repo=spec.name,
                    tier=spec.tier,
                    profile="debug",
                    mode=mode,
                    workflow="single_edit",
                    tool=tool,
                    elapsed_s=statistics.median(se_walls),
                    cpu_s=statistics.median(se_cpus),
                    cpu_daemon_s=statistics.median(se_dcpus),
                    peak_rss_mb=max(se_rsss),
                    disk=disk_se,
                    binary_size_mb=_test_bin_size(tgt_main),
                    llvm_fallbacks=sum(se_fbs) if tool == "whizzler" else None,
                    status="PASS" if se_ok else "FAIL",
                    extra={
                        "runs": single_edit_count,
                        "edit_file": str(edit_file.relative_to(wt_main)),
                        "samples_s": [round(x, 4) for x in se_walls],
                    },
                )
                _log_row(row)
                rows.append(row)

            # Revert to original bytes
            edit_file.write_bytes(original_bytes)
            c_r, e_r = _test_cmd(tgt_main)
            m_r, dc_r, dr_r = run_with_daemon_telemetry(session, c_r, main_cwd, e_r)
            if "revert_edit" in selected_workflows:
                disk_r = measure_disk_usage([tgt_main, *session.cache_dirs])
                fb_r = count_llvm_fallbacks(m_r.stdout + "\n" + m_r.stderr) if tool == "whizzler" else None
                row = make_row(
                    repo=spec.name,
                    tier=spec.tier,
                    profile="debug",
                    mode=mode,
                    workflow="revert_edit",
                    tool=tool,
                    elapsed_s=m_r.elapsed_s,
                    cpu_s=m_r.cpu_s,
                    cpu_daemon_s=dc_r,
                    peak_rss_mb=m_r.child_peak_rss_mb + dr_r,
                    disk=disk_r,
                    binary_size_mb=_test_bin_size(tgt_main),
                    llvm_fallbacks=fb_r,
                    status="PASS" if m_r.returncode == 0 else f"FAIL(rc={m_r.returncode})",
                )
                _log_row(row)
                rows.append(row)

        # 6. parallel_4_edit + 7. parallel_4_revert
        if "parallel_4_edit" in selected_workflows or "parallel_4_revert" in selected_workflows:
            par_wts: list[Path] = []
            par_tgts: list[Path] = []
            par_originals: list[tuple[Path, bytes]] = []
            for i in range(4):
                wt_p = _add_worktree(suite_root / f"wt-par-{i}")
                tgt_p = suite_root / f"target-par-{i}"
                par_wts.append(wt_p)
                par_tgts.append(tgt_p)
                # Untimed warm build so each of the 4 worktrees starts as an active checkout
                c_w, e_w = _test_cmd(tgt_p)
                run_measured(c_w, repo_build_cwd(wt_p, spec), e_w)

            def _run_parallel_batch(tag_prefix: str | None) -> tuple[float, float, float, float, int | None, bool, list[float]]:
                before_stats = sample_pid_stats(session.daemon_pids())
                t0 = time.perf_counter()

                def _worker(idx: int) -> RunMeasurement:
                    c_p, e_p = _test_cmd(par_tgts[idx])
                    return run_measured(c_p, repo_build_cwd(par_wts[idx], spec), e_p)

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(_worker, range(4)))
                wall_s = time.perf_counter() - t0
                after_stats = sample_pid_stats(session.daemon_pids())
                d_cpu_batch = 0.0
                d_rss_batch = 0.0
                for pid, (cpu_a, rss_a) in after_stats.items():
                    d_rss_batch += rss_a
                    if pid in before_stats:
                        d_cpu_batch += max(0.0, cpu_a - before_stats[pid][0])
                    else:
                        d_cpu_batch += cpu_a
                cpu_sum = sum(r.cpu_s for r in results)
                rss_sum = sum(r.child_peak_rss_mb for r in results) + d_rss_batch
                fbs = (
                    sum(count_llvm_fallbacks(r.stdout + "\n" + r.stderr) for r in results)
                    if tool == "whizzler"
                    else None
                )
                ok = all(r.returncode == 0 for r in results)
                return wall_s, cpu_sum, d_cpu_batch, rss_sum, fbs, ok, [round(r.elapsed_s, 4) for r in results]

            # Apply 4 distinct leaf edits
            for i in range(4):
                ef = resolve_edit_file(par_wts[i], spec)
                orig = apply_leaf_edit(ef, f"par4_worker_{i}")
                par_originals.append((ef, orig))

            w_pe, c_pe, dc_pe, rss_pe, fb_pe, ok_pe, per_pe = _run_parallel_batch("edit")
            if "parallel_4_edit" in selected_workflows:
                disk_pe = measure_disk_usage([*par_tgts, *session.cache_dirs])
                row = make_row(
                    repo=spec.name,
                    tier=spec.tier,
                    profile="debug",
                    mode=mode,
                    workflow="parallel_4_edit",
                    tool=tool,
                    elapsed_s=w_pe,
                    cpu_s=c_pe,
                    cpu_daemon_s=dc_pe,
                    peak_rss_mb=rss_pe,
                    disk=disk_pe,
                    binary_size_mb=_test_bin_size(par_tgts[0]),
                    llvm_fallbacks=fb_pe,
                    status="PASS" if ok_pe else "FAIL",
                    extra={"workers": 4, "worker_elapsed_s": per_pe},
                )
                _log_row(row)
                rows.append(row)

            # Revert all 4 concurrently
            for ef, orig in par_originals:
                ef.write_bytes(orig)

            w_pr, c_pr, dc_pr, rss_pr, fb_pr, ok_pr, per_pr = _run_parallel_batch("revert")
            if "parallel_4_revert" in selected_workflows:
                disk_pr = measure_disk_usage([*par_tgts, *session.cache_dirs])
                row = make_row(
                    repo=spec.name,
                    tier=spec.tier,
                    profile="debug",
                    mode=mode,
                    workflow="parallel_4_revert",
                    tool=tool,
                    elapsed_s=w_pr,
                    cpu_s=c_pr,
                    cpu_daemon_s=dc_pr,
                    peak_rss_mb=rss_pr,
                    disk=disk_pr,
                    binary_size_mb=_test_bin_size(par_tgts[0]),
                    llvm_fallbacks=fb_pr,
                    status="PASS" if ok_pr else "FAIL",
                    extra={"workers": 4, "worker_elapsed_s": per_pr},
                )
                _log_row(row)
                rows.append(row)

            for wt_p, tgt_p in zip(par_wts, par_tgts):
                _remove_worktree(wt_p)
                shutil.rmtree(tgt_p, ignore_errors=True)

        # 8. same_size_mtime_edit + 9. same_size_mtime_revert
        if "same_size_mtime_edit" in selected_workflows or "same_size_mtime_revert" in selected_workflows:
            edit_file = (
                (wt_main / spec.same_size_edit_rel)
                if spec.same_size_edit_rel
                else resolve_edit_file(wt_main, spec)
            )
            old_b, new_b = find_same_size_mutation(edit_file, spec)
            # Ensure clean baseline build exists in tgt_main
            c_base, e_base = _test_cmd(tgt_main)
            run_measured(c_base, main_cwd, e_base)

            write_same_size_preserve_mtime(edit_file, old_b, new_b)
            c_se, e_se = _test_cmd(tgt_main)
            m_se, dc_se, dr_se = run_with_daemon_telemetry(session, c_se, main_cwd, e_se)
            verified_edit, detail_edit = (
                verify_same_size_effect(tgt_main, spec, new_b, True, main_cwd, e_se)
                if m_se.returncode == 0
                else (False, f"build rc={m_se.returncode}")
            )
            if "same_size_mtime_edit" in selected_workflows:
                disk_sm = measure_disk_usage([tgt_main, *session.cache_dirs])
                fb_sm = count_llvm_fallbacks(m_se.stdout + "\n" + m_se.stderr) if tool == "whizzler" else None
                row = make_row(
                    repo=spec.name,
                    tier=spec.tier,
                    profile="debug",
                    mode=mode,
                    workflow="same_size_mtime_edit",
                    tool=tool,
                    elapsed_s=m_se.elapsed_s,
                    cpu_s=m_se.cpu_s,
                    cpu_daemon_s=dc_se,
                    peak_rss_mb=m_se.child_peak_rss_mb + dr_se,
                    disk=disk_sm,
                    binary_size_mb=_test_bin_size(tgt_main),
                    llvm_fallbacks=fb_sm,
                    status="PASS" if verified_edit else "FAIL",
                    extra={"verify": detail_edit, "build_rc": m_se.returncode},
                )
                _log_row(row)
                rows.append(row)

            # Revert keeping exact same size AND exact same mtime
            write_same_size_preserve_mtime(edit_file, new_b, old_b)
            c_sr, e_sr = _test_cmd(tgt_main)
            m_sr, dc_sr, dr_sr = run_with_daemon_telemetry(session, c_sr, main_cwd, e_sr)
            if not verified_edit:
                verified_rev, detail_rev = False, "stale: prior same_size_mtime_edit did not rebuild"
            elif m_sr.returncode == 0:
                verified_rev, detail_rev = verify_same_size_effect(tgt_main, spec, old_b, False, main_cwd, e_sr)
            else:
                verified_rev, detail_rev = False, f"build rc={m_sr.returncode}"
            if "same_size_mtime_revert" in selected_workflows:
                disk_sr = measure_disk_usage([tgt_main, *session.cache_dirs])
                fb_sr = count_llvm_fallbacks(m_sr.stdout + "\n" + m_sr.stderr) if tool == "whizzler" else None
                row = make_row(
                    repo=spec.name,
                    tier=spec.tier,
                    profile="debug",
                    mode=mode,
                    workflow="same_size_mtime_revert",
                    tool=tool,
                    elapsed_s=m_sr.elapsed_s,
                    cpu_s=m_sr.cpu_s,
                    cpu_daemon_s=dc_sr,
                    peak_rss_mb=m_sr.child_peak_rss_mb + dr_sr,
                    disk=disk_sr,
                    binary_size_mb=_test_bin_size(tgt_main),
                    llvm_fallbacks=fb_sr,
                    status="PASS" if verified_rev else "FAIL",
                    extra={"verify": detail_rev, "build_rc": m_sr.returncode},
                )
                _log_row(row)
                rows.append(row)
    finally:
        if session is not None:
            session.shutdown()
        for wt in list(created_worktrees):
            _remove_worktree(wt)
        shutil.rmtree(suite_root, ignore_errors=True)

    return rows


# ---------------------------------------------------------------------------
# Summary & Artifact Writers
# ---------------------------------------------------------------------------


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
    for r in rows:
        key = (r["repo"], r["profile"], r["mode"], r["workflow"])
        grouped.setdefault(key, {})[r["tool"]] = r

    comparisons: list[dict[str, Any]] = []
    for (repo, profile, mode, workflow), by_tool in sorted(grouped.items()):
        entry: dict[str, Any] = {
            "repo": repo,
            "profile": profile,
            "mode": mode,
            "workflow": workflow,
            "elapsed_s": {t: r["elapsed_s"] for t, r in by_tool.items()},
            "cpu_total_s": {t: r["cpu_total_s"] for t, r in by_tool.items()},
            "disk_dedup_mb": {t: r["disk_dedup_mb"] for t, r in by_tool.items()},
            "status": {t: r["status"] for t, r in by_tool.items()},
        }
        wz = by_tool.get("whizzler")
        if wz and wz["elapsed_s"] > 0:
            speedups: dict[str, float] = {}
            for base_tool in ("cargo", "kache", "forge"):
                b = by_tool.get(base_tool)
                if b and b["elapsed_s"] > 0:
                    speedups[f"whizzler_vs_{base_tool}"] = round(b["elapsed_s"] / wz["elapsed_s"], 2)
            if speedups:
                entry["speedups"] = speedups
        comparisons.append(entry)

    same_size_rows = [r for r in rows if r["workflow"].startswith("same_size_mtime_")]
    same_size_by_tool: dict[str, dict[str, int]] = {}
    for r in same_size_rows:
        bucket = same_size_by_tool.setdefault(r["tool"], {"PASS": 0, "FAIL": 0})
        if r["status"] == "PASS":
            bucket["PASS"] += 1
        else:
            bucket["FAIL"] += 1

    return {
        "total_rows": len(rows),
        "passed_rows": sum(1 for r in rows if r["status"] == "PASS"),
        "failed_rows": sum(1 for r in rows if r["status"] != "PASS"),
        "same_size_mtime_by_tool": same_size_by_tool,
        "comparisons": comparisons,
    }


def write_outputs(
    out_dir: Path,
    rows: list[dict[str, Any]],
    machine: dict[str, Any],
    toolchain: dict[str, Any],
    bins: ToolBinaries,
    selected_repos: list[str],
    config: dict[str, Any],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / "summary.tsv"
    json_path = out_dir / "track_a.json"

    with tsv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(TSV_COLUMNS)
        for r in rows:
            writer.writerow([
                "" if r.get(col) is None else r[col]
                for col in TSV_COLUMNS
            ])

    payload = {
        "schema": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "machine": machine,
        "toolchain": toolchain,
        "tools": {
            t: {
                "version": bins.versions.get(t),
                "available": bins.versions.get(t) is not None,
                "path": str(
                    {
                        "cargo": bins.cargo,
                        "kache": bins.kache,
                        "forge": bins.forge_bin,
                        "whizzler": bins.whizzler_bin,
                    }[t]
                )
                if {
                    "cargo": bins.cargo,
                    "kache": bins.kache,
                    "forge": bins.forge_bin,
                    "whizzler": bins.whizzler_bin,
                }[t]
                else None,
            }
            for t in ALL_TOOLS
        },
        "repos": {
            name: {
                "tier": REPOS[name].tier,
                "repo": REPOS[name].repo,
                "commit": REPOS[name].commit,
                "ref_label": REPOS[name].ref_label,
                "subdir": REPOS[name].subdir,
            }
            for name in selected_repos
        },
        "config": config,
        "rows": rows,
        "summary": build_summary(rows),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return tsv_path, json_path


# ---------------------------------------------------------------------------
# Self-Test (APFS Clone/Hardlink Dedup + Telemetry Verification)
# ---------------------------------------------------------------------------


def run_apfs_dedup_self_test() -> None:
    """Verify APFS `cp -c` clones and `ln` hardlinks are counted ONCE in `disk_dedup_mb`."""
    print("[self-test] verifying APFS clone & hardlink deduplication...", flush=True)
    with tempfile.TemporaryDirectory(prefix="wz-apfs-test-") as tmp:
        td = Path(tmp)
        orig = td / "orig.bin"
        clone = td / "clone.bin"
        hardlink = td / "hardlink.bin"
        distinct = td / "distinct.bin"

        payload_size = 512 * 1024  # 512 KiB
        orig.write_bytes(os.urandom(payload_size))
        os.link(orig, hardlink)
        if sys.platform == "darwin":
            subprocess.run(["cp", "-c", str(orig), str(clone)], check=True)
        else:
            os.link(orig, clone)

        u_shared = measure_disk_usage([td])
        print(
            f"  orig+clone+hardlink (3 x 512 KiB): "
            f"logical={u_shared.logical_bytes} B ({u_shared.logical_mb:.3f} MiB), "
            f"dedup={u_shared.dedup_bytes} B ({u_shared.dedup_mb:.3f} MiB)",
            flush=True,
        )
        assert u_shared.logical_bytes >= 3 * payload_size, f"expected >= 3x logical bytes, got {u_shared.logical_bytes}"
        assert abs(u_shared.dedup_bytes - payload_size) <= APFS_BLOCK_SIZE, (
            f"APFS clone/hardlink double-counted! expected ~{payload_size}, got {u_shared.dedup_bytes}"
        )

        # Add a genuinely distinct 512 KiB file and verify dedup grows to 2x payload_size.
        distinct.write_bytes(os.urandom(payload_size))
        u_two = measure_disk_usage([td])
        print(
            f"  +distinct (4 x 512 KiB, 2 unique): "
            f"logical={u_two.logical_bytes} B, dedup={u_two.dedup_bytes} B",
            flush=True,
        )
        assert abs(u_two.dedup_bytes - 2 * payload_size) <= 2 * APFS_BLOCK_SIZE, (
            f"expected ~{2 * payload_size} dedup bytes, got {u_two.dedup_bytes}"
        )
    print("[self-test] APFS clone & hardlink deduplication PASSED.", flush=True)


# ---------------------------------------------------------------------------
# CLI Parsing & Main Entry Point
# ---------------------------------------------------------------------------


def _parse_csv_list(raw: list[str] | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    for item in raw:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--repos",
        nargs="+",
        help=f"Repos to benchmark (comma or space separated). Default: {','.join(DEFAULT_REPOS)}. "
        f"Available: {','.join(REPOS.keys())}",
    )
    p.add_argument(
        "--worktree-repos",
        nargs="+",
        help=f"Repos to run mr-boxington worktree workflows on. Default: {','.join(DEFAULT_WORKTREE_REPOS)} "
        "(intersected with --repos).",
    )
    p.add_argument(
        "--tools",
        nargs="+",
        default=[",".join(ALL_TOOLS)],
        help=f"Tools to benchmark (default: {','.join(ALL_TOOLS)}; mbx intentionally excluded).",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        default=["defaults"],
        help="Concurrency modes: defaults, matched (comma or space separated; default: defaults).",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 4,
        help="Matched -j/--jobs count for `matched` mode (default: CPU count).",
    )
    p.add_argument(
        "--profiles",
        nargs="+",
        default=["debug,release"],
        help="Cold build profiles: debug, release (default: debug,release).",
    )
    p.add_argument(
        "--workflows",
        nargs="+",
        default=["cold,worktree"],
        help="Workflow groups (`cold`, `worktree`) or specific workflow names.",
    )
    p.add_argument("--unchanged-runs", type=int, default=5, help="Iterations for unchanged_test (default: 5; e.g. 15).")
    p.add_argument("--fresh-worktrees", type=int, default=3, help="Sequential fresh worktrees (default: 3).")
    p.add_argument("--single-edits", type=int, default=1, help="Iterations for single_edit (default: 1).")
    p.add_argument("--workdir", type=Path, help="Directory for git clones and isolated benchmark scratch space.")
    p.add_argument("--keep-workdir", action="store_true", help="Keep temporary workdir after completion.")
    p.add_argument("--out", type=Path, default=Path("bench/out/multi_tool"), help="Output directory for TSV/JSON.")
    p.add_argument("--forge-bin", type=Path, help="Override path to forge binary (default: ~/.forge/bin/forge).")
    p.add_argument("--forge-home", type=Path, help="Override path to base Forge home (default: ~/.forge).")
    p.add_argument("--kache-bin", type=Path, help="Override path to kache binary.")
    p.add_argument("--whizzler-bin", type=Path, help="Override path to whizzler CLI binary.")
    p.add_argument("--whizzler-plugin", type=Path, help="Override path to librustc_codegen_whizzler_v2 plugin.")
    p.add_argument("--whizzlerd-bin", type=Path, help="Override path to whizzlerd-v2 daemon binary.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved matrix and exit without running builds.")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast end-to-end smoke run on synthetic `smoke` crate (or specified --repos) with small iteration counts.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run APFS dedup verification + synthetic smoke run and validate generated TSV/JSON schema.",
    )
    return p.parse_args(argv)


def expand_workflows(raw: list[str], profiles: list[str]) -> tuple[list[str], set[str]]:
    cold_selected: list[str] = []
    wt_selected: set[str] = set()
    valid_individual = set(COLD_WORKFLOWS) | set(WORKTREE_WORKFLOWS)
    for token in raw:
        if token == "cold":
            for p in profiles:
                wf = f"cold_{p}"
                if wf not in cold_selected:
                    cold_selected.append(wf)
        elif token == "worktree":
            wt_selected.update(WORKTREE_WORKFLOWS)
        elif token in COLD_WORKFLOWS:
            if token not in cold_selected:
                cold_selected.append(token)
        elif token == "cold_build":
            wt_selected.add("worktree_seed")
        elif token in WORKTREE_WORKFLOWS:
            wt_selected.add(token)
        else:
            raise SystemExit(
                f"Unknown workflow {token!r}. Valid groups: cold, worktree; "
                f"valid workflows: {', '.join(sorted(valid_individual))}"
            )
    return cold_selected, wt_selected


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        run_apfs_dedup_self_test()
        args.smoke = True

    tools = _parse_csv_list(args.tools)
    for t in tools:
        if t in DISALLOWED_TOOLS:
            raise SystemExit(f"Tool {t!r} is explicitly excluded from Track A (allowed: {', '.join(ALL_TOOLS)})")
        if t not in ALL_TOOLS:
            raise SystemExit(f"Unknown tool {t!r} (allowed: {', '.join(ALL_TOOLS)})")

    modes = _parse_csv_list(args.modes)
    for m in modes:
        if m not in ALL_MODES:
            raise SystemExit(f"Unknown mode {m!r} (allowed: {', '.join(ALL_MODES)})")

    profiles = _parse_csv_list(args.profiles)
    for pr in profiles:
        if pr not in ALL_PROFILES:
            raise SystemExit(f"Unknown profile {pr!r} (allowed: {', '.join(ALL_PROFILES)})")

    if args.smoke:
        repos = _parse_csv_list(args.repos) if args.repos else ["smoke"]
        wt_repos = _parse_csv_list(args.worktree_repos) if args.worktree_repos else list(repos)
        unchanged_runs = min(args.unchanged_runs, 3)
        fresh_wt_count = min(args.fresh_worktrees, 2)
        single_edits = 1
    else:
        repos = _parse_csv_list(args.repos) if args.repos else list(DEFAULT_REPOS)
        if args.worktree_repos:
            wt_repos = _parse_csv_list(args.worktree_repos)
        else:
            wt_repos = [r for r in DEFAULT_WORKTREE_REPOS if r in repos]
        unchanged_runs = args.unchanged_runs
        fresh_wt_count = args.fresh_worktrees
        single_edits = args.single_edits

    for r in repos + wt_repos:
        if r not in REPOS:
            raise SystemExit(f"Unknown repo {r!r} (available: {', '.join(REPOS.keys())})")
    for r in wt_repos:
        if r not in repos:
            repos.append(r)

    cold_workflows, wt_workflows = expand_workflows(_parse_csv_list(args.workflows), profiles)

    tc = detect_toolchain()
    sdkroot = detect_sdkroot()
    tc["sdkroot"] = sdkroot
    env_base = sanitized_base_env(tc["bin_dir"], sdkroot)
    bins = discover_tools(args, tc, env_base)
    machine = detect_machine_info()

    # Validate requested tools are installed
    missing = [t for t in tools if bins.versions.get(t) is None]
    if missing:
        raise SystemExit(
            f"Requested tool(s) not found: {', '.join(missing)}. "
            f"Detected versions: {json.dumps(bins.versions)}"
        )

    plan_summary = {
        "toolchain": tc["name"],
        "rustc": tc["rustc_version"],
        "tools": {t: bins.versions[t] for t in tools},
        "repos": repos,
        "worktree_repos": wt_repos if wt_workflows else [],
        "modes": modes,
        "jobs": args.jobs,
        "cold_workflows": cold_workflows,
        "worktree_workflows": [w for w in WORKTREE_WORKFLOWS if w in wt_workflows],
        "unchanged_runs": unchanged_runs,
        "fresh_worktrees": fresh_wt_count,
        "single_edits": single_edits,
        "out": str(args.out),
    }

    if args.dry_run:
        print(json.dumps({"dry_run": True, "plan": plan_summary, "machine": machine}, indent=2))
        return 0

    print("=== Track A Multi-Tool Rust Benchmark ===", flush=True)
    print(json.dumps(plan_summary, indent=2), flush=True)

    owns_workdir = args.workdir is None
    if args.workdir is not None:
        workdir = args.workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="wz-multi-tool-"))

    repos_root = workdir / "repos"
    repos_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    try:
        repo_paths: dict[str, Path] = {}
        for name in repos:
            repo_paths[name] = prepare_repo(REPOS[name], repos_root, env_base)

        # 1. Cold Debug & Cold Release Matrix
        if cold_workflows:
            print("\n--- Cold Build Matrix ---", flush=True)
            for name in repos:
                spec = REPOS[name]
                for wf in cold_workflows:
                    prof = wf.removeprefix("cold_")
                    for mode in modes:
                        for tool in tools:
                            try:
                                row = run_cold_workflow(
                                    spec=spec,
                                    base_repo=repo_paths[name],
                                    profile=prof,
                                    mode=mode,
                                    tool=tool,
                                    jobs=args.jobs,
                                    workdir=workdir,
                                    env_base=env_base,
                                    bins=bins,
                                )
                                rows.append(row)
                            except Exception as exc:
                                print(f"  ERROR [{name}|{prof}|{mode}|{wf}|{tool}]: {exc}", flush=True)
                                rows.append(
                                    make_row(
                                        repo=name,
                                        tier=spec.tier,
                                        profile=prof,
                                        mode=mode,
                                        workflow=wf,
                                        tool=tool,
                                        elapsed_s=0.0,
                                        cpu_s=0.0,
                                        cpu_daemon_s=0.0,
                                        peak_rss_mb=0.0,
                                        disk=DiskUsage(0, 0, 0, 0),
                                        binary_size_mb=None,
                                        llvm_fallbacks=None,
                                        status="ERROR",
                                        extra={"error": str(exc)},
                                    )
                                )

        # 2. mr-boxington-style Worktree & Agent Workflows
        if wt_workflows and wt_repos:
            print("\n--- Worktree & Agent Workflows (Debug) ---", flush=True)
            for name in wt_repos:
                spec = REPOS[name]
                for mode in modes:
                    for tool in tools:
                        try:
                            suite_rows = run_worktree_suite(
                                spec=spec,
                                base_repo=repo_paths[name],
                                mode=mode,
                                tool=tool,
                                jobs=args.jobs,
                                selected_workflows=wt_workflows,
                                unchanged_runs=unchanged_runs,
                                fresh_worktree_count=fresh_wt_count,
                                single_edit_count=single_edits,
                                workdir=workdir,
                                env_base=env_base,
                                bins=bins,
                            )
                            rows.extend(suite_rows)
                        except Exception as exc:
                            print(f"  ERROR [{name}|debug|{mode}|worktree|{tool}]: {exc}", flush=True)
                            rows.append(
                                make_row(
                                    repo=name,
                                    tier=spec.tier,
                                    profile="debug",
                                    mode=mode,
                                    workflow="worktree_suite",
                                    tool=tool,
                                    elapsed_s=0.0,
                                    cpu_s=0.0,
                                    cpu_daemon_s=0.0,
                                    peak_rss_mb=0.0,
                                    disk=DiskUsage(0, 0, 0, 0),
                                    binary_size_mb=None,
                                    llvm_fallbacks=None,
                                    status="ERROR",
                                    extra={"error": str(exc)},
                                )
                            )

        tsv_path, json_path = write_outputs(
            out_dir=args.out,
            rows=rows,
            machine=machine,
            toolchain=tc,
            bins=bins,
            selected_repos=repos,
            config=plan_summary,
        )
        print(f"\nWrote TSV:  {tsv_path}", flush=True)
        print(f"Wrote JSON: {json_path}", flush=True)

        if args.self_test:
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            assert parsed["schema"] == SCHEMA_VERSION
            assert len(parsed["rows"]) > 0
            nonzero_wall = any(r["elapsed_s"] > 0 for r in parsed["rows"])
            nonzero_cpu = any(r["cpu_total_s"] > 0 for r in parsed["rows"])
            nonzero_rss = any(r["peak_rss_mb"] > 0 for r in parsed["rows"])
            nonzero_disk = any(r["disk_dedup_mb"] > 0 for r in parsed["rows"])
            assert nonzero_wall and nonzero_cpu and nonzero_rss and nonzero_disk, (
                f"Expected non-zero telemetry: wall={nonzero_wall} cpu={nonzero_cpu} rss={nonzero_rss} disk={nonzero_disk}"
            )
            tsv_lines = tsv_path.read_text(encoding="utf-8").splitlines()
            assert tsv_lines[0] == "\t".join(TSV_COLUMNS), f"Unexpected TSV header: {tsv_lines[0]}"
            assert len(tsv_lines) == len(parsed["rows"]) + 1
            print(
                f"[self-test] Schema & telemetry verification PASSED "
                f"({len(parsed['rows'])} rows, all 5 metrics non-zero).",
                flush=True,
            )
    finally:
        if owns_workdir and not args.keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
