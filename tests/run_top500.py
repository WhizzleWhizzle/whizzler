#!/usr/bin/env python3
"""Top-500 (+ graphics/SIMD extras) verification & speed parity harness for Whizzler.

Portable across macOS ARM64, Linux x86_64, and Windows.
Fetches/pins the top 500 most-downloaded crates from crates.io (plus ARM64/SIMD
graphics extras `tiny-skia`, `wide`, and `fearless_simd`), builds each crate as
both a library and linked executable (`src/lib.rs` + `src/main.rs`) in Debug and
Release profiles with `whizzler` + `WHIZZLER_STRICT=1`, audits all produced
`.rlib`/`.o`/`.dylib`/`.so`/binary artifacts with `nm -u` for unresolved `llvm.*`
symbols, pairs each build against stock Cargo (offline after a shared `cargo fetch`,
defaulting to `warm-cache` depot mode: pre-warmed `cache/` metadata with a fresh
empty `depot/` per `(crate, profile)` for realistic fair cold timing), and exits
non-zero if any host-compatible crate fails, falls back to LLVM, or emits
unresolved `llvm.*` symbols.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

USER_AGENT = "whizzler-top500-verifier/2.0 (https://github.com/WhizzleWhizzle/whizzler)"
CRATES_IO_URL = "https://crates.io/api/v1/crates?sort=downloads&per_page=100&page={page}"
DEFAULT_TOOLCHAIN = "1.101.0"
DEFAULT_TIMEOUT_SECS = 300
DEFAULT_PROFILES = ("debug", "release")
VALID_PROFILES = ("debug", "release")

# Every fallback diagnostic the driver prints contains `LLVM fallback`:
#   [wz warn] LLVM fallback for <crate>: the whizzler plugin crashed (...)
#   [wz warn] LLVM fallback for <crate>: unsupported by the whizzler plugin (...)
#   [wz note] LLVM fallback for <crate>: marked LLVM-only by an earlier failure (...)
#   [wz note] LLVM fallback for host library <crate>: ...
#   [wz warn] LLVM fallback for the whole build: ...
#   [wz error] LLVM fallback refused for <crate>: ...   (WHIZZLER_STRICT=1)
FALLBACK_MARKERS = ("LLVM fallback",)

# Any unresolved symbol starting with `llvm.` or `_llvm.` indicates a lowered
# LLVM intrinsic leaked as an external call into an object/archive.
LLVM_UNDEF_RE = re.compile(r"^_?llvm\.")

# Graphics & SIMD extras (ranks 501-503) not present in the top-500 manifest.
# Versions match the cached registry versions tested on ARM64 / x86_64.
EXTRA_CRATES: tuple[CrateSpec, ...] = ()  # populated after CrateSpec definition

WINDOWS_CRATE_PREFIXES = (
    "winapi", "windows", "winreg", "miow", "schannel", "ntapi",
    "wio", "winsafe", "winrt", "wincolor", "concolor-query", "uds_windows",
)

LINUX_CRATE_PREFIXES = (
    "io-uring", "linux-raw-sys", "udev", "libudev", "wayland", "x11",
    "xcb", "inotify", "epoll", "procfs", "seccomp", "systemd", "libsystemd",
    "caps", "rtnetlink", "netlink", "vsock", "ashpd", "alsa", "gbm", "drm", "evdev",
)

MACOS_CRATE_PREFIXES = (
    "core-foundation", "core-graphics", "core-services", "core-text",
    "security-framework", "objc", "cocoa", "metal", "mach",
    "fsevent", "dispatch", "block", "icrate",
)


@dataclass
class CrateSpec:
    rank: int
    name: str
    version: str
    downloads: int


EXTRA_CRATES = (
    CrateSpec(rank=501, name="tiny-skia", version="0.12.0", downloads=0),
    CrateSpec(rank=502, name="wide", version="0.7.33", downloads=0),
    CrateSpec(rank=503, name="fearless_simd", version="1.2.0", downloads=0),
)


@dataclass
class AuditResult:
    hits: list[tuple[str, str]]
    artifacts_scanned: int
    compiled_artifacts_scanned: int
    probe_bin_present: bool
    nm_available: bool


@dataclass
class CrateResult:
    spec: CrateSpec
    profile: str
    status: str  # "pass" | "fallback" | "fail" | "skip"
    reason: str
    elapsed: float
    whizzler_secs: float | None = None
    cargo_secs: float | None = None
    speedup: float | None = None
    delta_secs: float | None = None
    artifacts_scanned: int = 0
    undef_llvm_symbols: list[str] = field(default_factory=list)
    stray_veto_markers: int = 0
    log_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.spec.rank,
            "name": self.spec.name,
            "version": self.spec.version,
            "profile": self.profile,
            "status": self.status,
            "reason": self.reason,
            "elapsed_secs": round(self.elapsed, 3),
            "whizzler_secs": round(self.whizzler_secs, 3) if self.whizzler_secs is not None else None,
            "cargo_secs": round(self.cargo_secs, 3) if self.cargo_secs is not None else None,
            "speedup": round(self.speedup, 3) if self.speedup is not None else None,
            "delta_secs": round(self.delta_secs, 3) if self.delta_secs is not None else None,
            "artifacts_scanned": self.artifacts_scanned,
            "undef_llvm_symbols": list(self.undef_llvm_symbols),
            "stray_veto_markers": self.stray_veto_markers,
            "log_tail": self.log_tail if self.status in ("fail", "fallback") else "",
        }


def fetch_top500(manifest_path: Path) -> list[CrateSpec]:
    crates: list[CrateSpec] = []
    seen: set[str] = set()
    rank = 1
    for page in range(1, 6):
        url = CRATES_IO_URL.format(page=page)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        last_err: Exception | None = None
        data: dict[str, Any] | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"failed to fetch {url}: {last_err}")

        for item in data.get("crates", []):
            name = item["id"]
            if name in seen:
                continue
            seen.add(name)
            version = (
                item.get("max_stable_version")
                or item.get("max_version")
                or item.get("newest_version")
                or ""
            )
            if not version:
                continue
            crates.append(
                CrateSpec(
                    rank=rank,
                    name=name,
                    version=version,
                    downloads=int(item.get("downloads", 0)),
                )
            )
            rank += 1
        if page < 5:
            time.sleep(0.25)

    payload = {
        "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": "https://crates.io/api/v1/crates?sort=downloads&per_page=100&page=1..5",
        "count": len(crates),
        "crates": [
            {
                "rank": c.rank,
                "name": c.name,
                "version": c.version,
                "downloads": c.downloads,
            }
            for c in crates
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return crates


def load_manifest(manifest_path: Path, refresh: bool, include_extras: bool = True) -> list[CrateSpec]:
    if refresh or not manifest_path.is_file():
        print(f"Fetching top-500 crates manifest from crates.io -> {manifest_path}", flush=True)
        crates = fetch_top500(manifest_path)
    else:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        crates = [
            CrateSpec(
                rank=int(c["rank"]),
                name=str(c["name"]),
                version=str(c["version"]),
                downloads=int(c.get("downloads", 0)),
            )
            for c in raw["crates"]
        ]
    if include_extras:
        present = {c.name.lower() for c in crates}
        for extra in EXTRA_CRATES:
            if extra.name.lower() not in present:
                crates.append(extra)
                present.add(extra.name.lower())
    return crates


def filter_crates(crates: list[CrateSpec], filter_expr: str) -> list[CrateSpec]:
    if not filter_expr.strip():
        return crates
    tokens = [tok.strip().lower() for tok in filter_expr.split(",") if tok.strip()]
    if not tokens:
        return crates
    exact_names = {c.name.lower() for c in crates}
    matched: list[CrateSpec] = []
    seen: set[str] = set()
    for c in crates:
        cname = c.name.lower()
        hit = False
        for tok in tokens:
            if tok in exact_names:
                if cname == tok:
                    hit = True
                    break
            elif tok in cname:
                hit = True
                break
        if hit and cname not in seen:
            matched.append(c)
            seen.add(cname)
    return matched


def parse_profiles(profiles_expr: str) -> list[str]:
    profiles: list[str] = []
    for raw in profiles_expr.split(","):
        p = raw.strip().lower()
        if not p:
            continue
        if p == "dev":
            p = "debug"
        if p not in VALID_PROFILES:
            raise ValueError(f"invalid profile '{raw.strip()}'; expected subset of {', '.join(VALID_PROFILES)}")
        if p not in profiles:
            profiles.append(p)
    if not profiles:
        raise ValueError("at least one profile (debug or release) must be specified")
    return profiles


def detect_fallback(output: str) -> str | None:
    for line in output.splitlines():
        for marker in FALLBACK_MARKERS:
            if marker in line:
                return line.strip()
    if "rustc_codegen_whizzler_v2" in output and (
        "panicked at" in output or "internal compiler error" in output
    ):
        for line in output.splitlines():
            if "panicked at" in line or "rustc_codegen_whizzler_v2" in line:
                return line.strip()
        return "rustc_codegen_whizzler_v2 ICE/panic"
    return None


def parse_nm_undefined_llvm_symbols(nm_stdout: str, artifact_label: str = "") -> list[tuple[str, str]]:
    """Parse `nm -u` output (Apple Mach-O `nm` or GNU ELF `nm`) for undefined `llvm.*` symbols.

    Returns deduplicated `(member_location, symbol)` pairs.
    """
    current_member = artifact_label
    hits: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in nm_stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.endswith(":"):
            hdr = line[:-1].strip()
            if hdr and not hdr.startswith("("):
                if artifact_label and hdr != artifact_label and artifact_label not in hdr:
                    current_member = f"{artifact_label}({hdr})"
                else:
                    current_member = hdr
            continue

        member = current_member
        rest = line
        if ": " in line:
            prefix, after = line.rsplit(": ", 1)
            member = prefix.strip() or current_member
            rest = after.strip()

        parts = rest.split()
        if not parts:
            continue
        if len(parts) == 1:
            sym = parts[0]
        elif len(parts) >= 2 and parts[-2] in ("U", "u", "w", "v"):
            sym = parts[-1]
        else:
            continue

        sym_base = sym.split("@", 1)[0]
        if LLVM_UNDEF_RE.match(sym_base):
            item = (member, sym)
            if item not in seen:
                seen.add(item)
                hits.append(item)
    return hits


AUDIT_ARTIFACT_SUFFIXES = (".rlib", ".o", ".dylib", ".so")


def audit_undefined_llvm_symbols(
    target_dir: Path,
    profile: str,
    host_os: str,
    probe_bin_name: str = "whizzler-top500-probe",
) -> AuditResult:
    """Run `nm -u` across all compiled `.rlib`/`.o`/`.dylib`/`.so` artifacts and the linked probe binary.

    Supports both Cargo's new build-dir layout (`<profile>/build/<crate>/<hash>/out/...`)
    and legacy layout (`<profile>/deps/...`), plus top-level `<profile>/*.rlib` and `probe_bin`.
    """
    profile_dir = target_dir / ("debug" if profile == "debug" else "release")
    exe_suffix = ".exe" if host_os == "Windows" else ""
    probe_bin = profile_dir / f"{probe_bin_name}{exe_suffix}"
    probe_bin_present = probe_bin.is_file()

    compiled_candidates: list[Path] = []
    seen_paths: set[Path] = set()

    def add_compiled(path: Path) -> None:
        if path.is_file() and path.suffix in AUDIT_ARTIFACT_SUFFIXES:
            norm = path.resolve()
            if norm not in seen_paths:
                seen_paths.add(norm)
                compiled_candidates.append(path)

    # 1. Legacy Cargo layout: <profile>/deps/
    deps_dir = profile_dir / "deps"
    if deps_dir.is_dir():
        for entry in sorted(deps_dir.iterdir()):
            add_compiled(entry)

    # 2. Nightly Cargo build-dir layout: <profile>/build/<crate>/<hash>/out/ (skip incremental/)
    build_dir = profile_dir / "build"
    if build_dir.is_dir():
        for root_str, dirnames, filenames in os.walk(build_dir):
            dirnames[:] = [d for d in sorted(dirnames) if d != "incremental"]
            root_path = Path(root_str)
            for fname in sorted(filenames):
                add_compiled(root_path / fname)

    # 3. Top-level <profile>/ artifacts (e.g. lib*.rlib)
    if profile_dir.is_dir():
        for entry in sorted(profile_dir.iterdir()):
            add_compiled(entry)

    nm_bin = shutil.which("nm")
    if not nm_bin:
        return AuditResult(
            hits=[],
            artifacts_scanned=0,
            compiled_artifacts_scanned=0,
            probe_bin_present=probe_bin_present,
            nm_available=False,
        )

    all_candidates: list[Path] = list(compiled_candidates)
    if probe_bin_present:
        norm_probe = probe_bin.resolve()
        if norm_probe not in seen_paths:
            seen_paths.add(norm_probe)
            all_candidates.append(probe_bin)

    hits: list[tuple[str, str]] = []
    seen_hits: set[tuple[str, str]] = set()
    scanned = 0
    compiled_scanned = 0
    compiled_set = {p.resolve() for p in compiled_candidates}

    for artifact in all_candidates:
        try:
            proc = subprocess.run(
                [nm_bin, "-u", str(artifact)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=30,
            )
        except Exception:
            continue
        scanned += 1
        if artifact.resolve() in compiled_set:
            compiled_scanned += 1
        # Note: Apple `nm` may exit non-zero on non-object archive members (e.g. `lib.rmeta`)
        # while still emitting every undefined symbol for all real object members on stdout.
        rel_label = str(artifact.relative_to(profile_dir))
        for member, sym in parse_nm_undefined_llvm_symbols(proc.stdout or "", rel_label):
            item = (member, sym)
            if item not in seen_hits:
                seen_hits.add(item)
                hits.append(item)

    return AuditResult(
        hits=hits,
        artifacts_scanned=scanned,
        compiled_artifacts_scanned=compiled_scanned,
        probe_bin_present=probe_bin_present,
        nm_available=True,
    )


def classify_skip_reason(crate_name: str, stock_output: str, host_os: str) -> str:
    low = stock_output.lower()
    if "cannot be used as a library" in low or "no library targets" in low or "is a binary crate" in low:
        return "bin-only"
    if host_os != "Windows" and (
        any(crate_name == p or crate_name.startswith(p + "-") or crate_name.startswith(p + "_") for p in WINDOWS_CRATE_PREFIXES)
        or "only supported on windows" in low
        or "target_os = \"windows\"" in low
    ):
        return "windows-only"
    if host_os != "Linux" and (
        any(crate_name == p or crate_name.startswith(p + "-") or crate_name.startswith(p + "_") for p in LINUX_CRATE_PREFIXES)
        or "only supported on linux" in low
        or "target_os = \"linux\"" in low
    ):
        return "linux-only"
    if host_os != "Darwin" and (
        any(crate_name == p or crate_name.startswith(p + "-") or crate_name.startswith(p + "_") for p in MACOS_CRATE_PREFIXES)
        or "only supported on macos" in low
        or "target_os = \"macos\"" in low
    ):
        return "macos-only"
    if "wasm32" in low or "only supported on wasm" in low:
        return "wasm-only"
    if (
        "pkg-config" in low
        or "openssl" in low
        or "libclang" in low
        or "protoc" in low
        or "cmake" in low
        or "failed to run custom build command" in low
    ):
        return "missing-sys-lib"
    return "stock-cargo-fails"


def tail_lines(text: str, n: int = 25) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-n:])


def sanitize_dir_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def resolve_toolchain_bin_dir(toolchain: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["rustup", "which", "--toolchain", toolchain, "rustc"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        if out:
            return str(Path(out).resolve().parent)
    except Exception:
        pass
    return None


def prepend_path(env: dict[str, str], bin_dir: str | None) -> None:
    if not bin_dir:
        return
    cur = env.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p and p != bin_dir]
    env["PATH"] = os.pathsep.join([bin_dir, *parts])


def strip_compiler_override_env(env: dict[str, str]) -> dict[str, str]:
    clean = dict(env)
    for k in list(clean.keys()):
        ku = k.upper()
        if (
            ku.startswith("WHIZZLER_")
            or ku.startswith("__WHIZZLER_")
            or ku.startswith("KACHE_")
            or ku.startswith("SCCACHE")
            or ku in (
                "RUSTC_WRAPPER",
                "RUSTC_WORKSPACE_WRAPPER",
                "CARGO_BUILD_RUSTC_WRAPPER",
                "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
                "WHIZZLERD_SOCK",
            )
        ):
            clean.pop(k, None)
    return clean


def resolve_whizzlerd_path(
    explicit: Path | None,
    whizzler_bin: Path,
    plugin_path: Path,
    exe_suffix: str,
) -> Path | None:
    if explicit is not None:
        return explicit.resolve()
    for env_key in ("WHIZZLER_POOL_EXE", "WHIZZLER_DAEMON_BIN"):
        raw = os.environ.get(env_key, "").strip()
        if raw and Path(raw).is_file():
            return Path(raw).resolve()
    leaf = f"whizzlerd-v2{exe_suffix}"
    candidates = [
        plugin_path.parent / leaf,
        whizzler_bin.parent / leaf,
        Path.home() / ".whizzler" / "bin" / leaf,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def cargo_command_prefix(toolchain: str, toolchain_bin_dir: str | None, host_os: str) -> list[str]:
    exe_suffix = ".exe" if host_os == "Windows" else ""
    if toolchain_bin_dir:
        direct_cargo = Path(toolchain_bin_dir) / f"cargo{exe_suffix}"
        if direct_cargo.is_file():
            return [str(direct_cargo)]
    return ["rustup", "run", toolchain, "cargo"]


def safe_rmtree(path: Path, retries: int = 5) -> None:
    """Remove a directory tree cleanly, retrying briefly if detached helpers race on files."""
    if not path.exists() and not path.is_symlink():
        return
    for attempt in range(retries):
        try:
            shutil.rmtree(path, ignore_errors=False)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt + 1 < retries:
                time.sleep(0.05 * (attempt + 1))
    shutil.rmtree(path, ignore_errors=True)


def _pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    if sys.platform == "win32":
        import ctypes

        SYNCHRONIZE = 0x00100000
        WAIT_TIMEOUT = 0x00000102
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            return False
        try:
            return k32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _wait_flock(lock_file: Path, deadline: float) -> None:
    if sys.platform == "win32":
        import msvcrt

        while time.monotonic() < deadline:
            fd: int | None = None
            try:
                fd = os.open(lock_file, os.O_RDWR)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                return
            except FileNotFoundError:
                return
            except OSError:
                time.sleep(0.025)
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        return
    try:
        import fcntl
    except ImportError:
        return
    while time.monotonic() < deadline:
        fd = None
        try:
            fd = os.open(lock_file, os.O_RDONLY)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return
        except BlockingIOError:
            time.sleep(0.025)
        except OSError:
            return
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass


def drain_detached_helpers(
    whizzler_home: Path,
    target_dir: Path | None = None,
    profile: str | None = None,
    *,
    cancel_pending: bool = False,
    timeout_secs: float = 3.0,
) -> None:
    """Wait for detached `__prewarm-pool`, `__note-hotedit`, and `__record-replay` helpers.

    Prevents background helpers spawned at build exit from contending with paired
    stock Cargo timing or racing with directory cleanup.
    """
    deadline = time.monotonic() + timeout_secs

    # 1. `__prewarm-pool`: crew/prewarm.*.json + crew/prewarm-*.lock
    crew_dir = whizzler_home / "crew"
    if crew_dir.is_dir():
        if cancel_pending:
            for job_file in crew_dir.glob("prewarm.*.json"):
                try:
                    job_file.unlink(missing_ok=True)
                except OSError:
                    pass
        for lock_file in sorted(crew_dir.glob("prewarm-*.lock")):
            _wait_flock(lock_file, deadline)
        if not cancel_pending:
            while time.monotonic() < deadline and any(crew_dir.glob("prewarm.*.json")):
                time.sleep(0.025)

    # 2. `__note-hotedit`: <target_dir>/<profile>/.whizzler-delta/hot-state.{pending,lock,job.*.json}
    if target_dir is not None:
        check_profiles = (profile,) if profile else VALID_PROFILES
        for prof in check_profiles:
            delta_dir = target_dir / ("debug" if prof == "debug" else "release") / ".whizzler-delta"
            if not delta_dir.is_dir():
                continue
            lock_file = delta_dir / "hot-state.lock"
            if lock_file.is_file():
                _wait_flock(lock_file, deadline)
            splice_dir = target_dir / ("debug" if prof == "debug" else "release") / ".wz-splice"
            if splice_dir.is_dir():
                for stage_lock in sorted(splice_dir.glob("*/image.prepared.lock")):
                    _wait_flock(stage_lock, deadline)
            pending_file = delta_dir / "hot-state.pending"
            while time.monotonic() < deadline:
                busy = False
                if pending_file.is_file():
                    try:
                        lines = pending_file.read_text(encoding="utf-8", errors="replace").splitlines()
                        pid = int(lines[1].strip()) if len(lines) >= 2 else 0
                        busy = _pid_alive(pid) if pid > 0 else True
                    except (OSError, ValueError):
                        busy = False
                if not busy and any(delta_dir.glob("hot-state.job.*.json")):
                    busy = True
                if not busy:
                    break
                time.sleep(0.025)
            if lock_file.is_file():
                _wait_flock(lock_file, deadline)
            splice_dir = target_dir / ("debug" if prof == "debug" else "release") / ".wz-splice"
            if splice_dir.is_dir():
                for stage_lock in sorted(splice_dir.glob("*/image.prepared.lock")):
                    _wait_flock(stage_lock, deadline)

    # 3. `__record-replay`: depot/ed1/dock/castjob*.json (removed on Drop when helper exits)
    dock_dir = whizzler_home / "depot" / "ed1" / "dock"
    if dock_dir.is_dir():
        while time.monotonic() < deadline and any(dock_dir.glob("castjob*.json")):
            time.sleep(0.025)


def shutdown_pool(
    whizzler_bin: Path,
    whizzler_home: Path,
    base_env: dict[str, str],
    *,
    target_dir: Path | None = None,
    profile: str | None = None,
) -> None:
    drain_detached_helpers(
        whizzler_home,
        target_dir=target_dir,
        profile=profile,
        cancel_pending=True,
    )
    env = strip_compiler_override_env(base_env)
    env["WHIZZLER_HOME"] = str(whizzler_home)
    try:
        subprocess.run(
            [str(whizzler_bin), "pool", "shutdown"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except Exception:
        pass


def dir_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            try:
                st = os.lstat(os.path.join(dirpath, fname))
                total += st.st_size
            except OSError:
                pass
    return total


def enforce_depot_budget(
    whizzler_bin: Path,
    whizzler_home: Path,
    max_depot_gb: float,
    base_env: dict[str, str],
    *,
    jobs: int,
) -> None:
    """Keep shared depot disk usage under `max_depot_gb` GiB during large chunked runs."""
    if max_depot_gb <= 0:
        return
    depot_dir = whizzler_home / "depot"
    limit_bytes = int(max_depot_gb * (1024**3))
    if dir_size_bytes(depot_dir) <= limit_bytes:
        return
    env = strip_compiler_override_env(base_env)
    env["WHIZZLER_HOME"] = str(whizzler_home)
    target_mb = max(64, int(max_depot_gb * 768))
    try:
        subprocess.run(
            [str(whizzler_bin), "depot", "trim", "--shrink-to", f"{target_mb}M"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    except Exception:
        pass
    if jobs == 1 and dir_size_bytes(depot_dir) > limit_bytes:
        drain_detached_helpers(whizzler_home, cancel_pending=False)
        try:
            subprocess.run(
                [str(whizzler_bin), "depot", "trim", "--all"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        except Exception:
            pass


def make_whizzler_env(
    *,
    whizzler_home: Path,
    target_dir: Path,
    plugin_path: Path,
    whizzlerd_path: Path | None,
    codegen: str,
    toolchain: str,
    toolchain_bin_dir: str | None,
    per_crate_jobs: int,
    offline_ready: bool,
    use_pool: bool,
    pool_cold: bool,
    no_lazy_libs: bool,
) -> dict[str, str]:
    env = strip_compiler_override_env(os.environ)
    prepend_path(env, toolchain_bin_dir)
    env["WHIZZLER_HOME"] = str(whizzler_home)
    plugin_key = "WHIZZLER_V2_PLUGIN" if (codegen == "whizzler-v2" or "whizzler_v2" in plugin_path.name) else "WHIZZLER_PLUGIN"
    env[plugin_key] = str(plugin_path)
    core_leaf = "whizzler_core.dll" if sys.platform == "win32" else (
        "libwhizzler_core.dylib" if sys.platform == "darwin" else "libwhizzler_core.so"
    )
    for core_cand in (plugin_path.parent / core_leaf, Path(__file__).resolve().parent.parent / "target" / "release" / core_leaf):
        if core_cand.is_file():
            env["WHIZZLER_CORE_LIB"] = str(core_cand)
            break
    core_manifest = plugin_path.parent / "core.manifest.json"
    if core_manifest.is_file():
        dst_manifest = whizzler_home / "backend" / "core.manifest.json"
        if not dst_manifest.is_file():
            dst_manifest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(core_manifest, dst_manifest)
    if whizzlerd_path is not None:
        env["WHIZZLER_POOL_EXE"] = str(whizzlerd_path)
    env["WHIZZLER_PLUGIN_ALLOW_UNTRUSTED"] = "1"
    env["WHIZZLER_STRICT"] = "1"
    if no_lazy_libs:
        env["WHIZZLER_LAZY_LIBS"] = "0"
    if not use_pool:
        env["WHIZZLER_POOL_OFF"] = "1"
    elif pool_cold:
        env["WHIZZLER_POOL_COLD"] = "1"
    env["WHIZZLER_CPU_CONCURRENCY"] = str(per_crate_jobs)
    env["RUSTUP_TOOLCHAIN"] = toolchain
    env["CARGO_TERM_COLOR"] = "never"
    env["CARGO_TARGET_DIR"] = str(target_dir)
    if offline_ready:
        env["CARGO_NET_OFFLINE"] = "true"
    return env


def prepare_warm_cache_template(
    workdir: Path,
    *,
    whizzler_bin: Path,
    plugin_path: Path,
    whizzlerd_path: Path | None,
    codegen: str,
    toolchain: str,
    toolchain_bin_dir: str | None,
    per_crate_jobs: int,
    timeout_secs: int,
    host_os: str,
    no_lazy_libs: bool,
) -> Path:
    """Run one tiny untimed warmup build and retain ONLY `WHIZZLER_HOME/cache/` (no `depot/`)."""
    warmup_root = workdir / "_warm_cache_warmup"
    safe_rmtree(warmup_root)
    crate_dir = warmup_root / "crate"
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(
        '[package]\nname = "whizzler-cache-warmup"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    (crate_dir / "src" / "lib.rs").write_text("pub fn _warmup() {}\n", encoding="utf-8")
    (crate_dir / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

    warmup_home, warmup_target = warmup_root / "whizzler_home", warmup_root / "target"
    warmup_home.mkdir(parents=True, exist_ok=True)
    env = make_whizzler_env(
        whizzler_home=warmup_home,
        target_dir=warmup_target,
        plugin_path=plugin_path,
        whizzlerd_path=whizzlerd_path,
        codegen=codegen,
        toolchain=toolchain,
        toolchain_bin_dir=toolchain_bin_dir,
        per_crate_jobs=per_crate_jobs,
        offline_ready=True,
        use_pool=False,
        pool_cold=False,
        no_lazy_libs=no_lazy_libs,
    )
    cmd = [str(whizzler_bin), "build", "--codegen", codegen, "--offline", "-j", str(per_crate_jobs)]
    if host_os == "Windows" and codegen != "whizzler-v2":
        cmd.append("--landing-pads")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=crate_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", timeout=min(timeout_secs, 120),
    )
    drain_detached_helpers(warmup_home, target_dir=warmup_target, profile="debug", cancel_pending=True)
    if proc.returncode != 0:
        out_tail = tail_lines(proc.stdout or "", 15)
        safe_rmtree(warmup_root)
        raise RuntimeError(f"warm-cache template warmup build failed (exit {proc.returncode}):\n{out_tail}")

    template_dir = workdir / "_warm_cache_template"
    safe_rmtree(template_dir)
    if (warmup_home / "cache").is_dir():
        shutil.copytree(warmup_home / "cache", template_dir, symlinks=True)
    else:
        template_dir.mkdir(parents=True, exist_ok=True)
    safe_rmtree(warmup_root)
    print(
        f"  warm-cache:    pre-warmed cache/ template ({dir_size_bytes(template_dir) / 1024.0:.1f} KiB, "
        f"0 depot entries) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return template_dir


def count_stray_veto_markers(whizzler_home: Path) -> int:
    veto_dir = whizzler_home / "depot" / "ed1" / "wz" / "veto"
    if not veto_dir.is_dir():
        return 0
    return sum(1 for _ in veto_dir.iterdir())


def fetch_crate_deps(
    crate_dir: Path,
    *,
    toolchain: str,
    toolchain_bin_dir: str | None,
    timeout_secs: int,
    host_os: str,
) -> tuple[bool, str]:
    """Resolve Cargo.lock and download crate sources untimed before builds."""
    fetch_env = strip_compiler_override_env(os.environ)
    prepend_path(fetch_env, toolchain_bin_dir)
    fetch_env["RUSTUP_TOOLCHAIN"] = toolchain
    fetch_env["CARGO_TERM_COLOR"] = "never"
    cargo_prefix = cargo_command_prefix(toolchain, toolchain_bin_dir, host_os)

    # Fast path: try offline first when already cached in ~/.cargo/registry.
    try:
        p_off = subprocess.run(
            [*cargo_prefix, "fetch", "--offline"],
            cwd=crate_dir,
            env=fetch_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=min(timeout_secs, 60),
        )
        if p_off.returncode == 0:
            return True, ""
    except subprocess.TimeoutExpired:
        pass

    try:
        p_on = subprocess.run(
            [*cargo_prefix, "fetch"],
            cwd=crate_dir,
            env=fetch_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_secs,
        )
        return p_on.returncode == 0, p_on.stdout or ""
    except subprocess.TimeoutExpired:
        return False, f"cargo fetch timed out ({timeout_secs}s)"


def build_crate_profile(
    spec: CrateSpec,
    profile: str,
    crate_dir: Path,
    *,
    offline_ready: bool,
    shared_whizzler_home: Path | None,
    warm_cache_template: Path | None,
    whizzler_bin: Path,
    plugin_path: Path,
    whizzlerd_path: Path | None,
    codegen: str,
    toolchain: str,
    toolchain_bin_dir: str | None,
    per_crate_jobs: int,
    timeout_secs: int,
    host_os: str,
    use_pool: bool,
    pool_cold: bool,
    no_lazy_libs: bool,
    compare_cargo: bool,
    link_check: bool,
) -> tuple[CrateResult, bool]:
    """Build one `(crate, profile)` pair. Returns `(result, keep_on_err)`."""
    t_total_start = time.monotonic()
    per_profile_home = shared_whizzler_home is None
    if per_profile_home:
        whizzler_home = crate_dir / f"whizzler_home_{profile}"
        safe_rmtree(whizzler_home)
        whizzler_home.mkdir(parents=True, exist_ok=True)
        if warm_cache_template is not None and warm_cache_template.is_dir():
            shutil.copytree(warm_cache_template, whizzler_home / "cache", symlinks=True)
    else:
        whizzler_home = shared_whizzler_home

    wz_target_dir = crate_dir / f"target_wz_{profile}"
    cargo_target_dir = crate_dir / f"target_cargo_{profile}"
    wz_env = make_whizzler_env(
        whizzler_home=whizzler_home,
        target_dir=wz_target_dir,
        plugin_path=plugin_path,
        whizzlerd_path=whizzlerd_path,
        codegen=codegen,
        toolchain=toolchain,
        toolchain_bin_dir=toolchain_bin_dir,
        per_crate_jobs=per_crate_jobs,
        offline_ready=offline_ready,
        use_pool=use_pool,
        pool_cold=pool_cold,
        no_lazy_libs=no_lazy_libs,
    )

    build_cmd = [str(whizzler_bin), "build", "--codegen", codegen]
    if offline_ready:
        build_cmd.append("--offline")
    if profile == "release":
        build_cmd.append("--release")
    build_cmd.extend(["-j", str(per_crate_jobs)])
    if host_os == "Windows" and codegen != "whizzler-v2":
        build_cmd.append("--landing-pads")

    stock_env = strip_compiler_override_env(os.environ)
    prepend_path(stock_env, toolchain_bin_dir)
    stock_env.update({
        "RUSTUP_TOOLCHAIN": toolchain,
        "CARGO_BUILD_RUSTC_WRAPPER": "",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER": "",
        "CARGO_TERM_COLOR": "never",
        "CARGO_TARGET_DIR": str(cargo_target_dir),
    })
    if offline_ready:
        stock_env["CARGO_NET_OFFLINE"] = "true"

    cargo_prefix = cargo_command_prefix(toolchain, toolchain_bin_dir, host_os)
    stock_cmd = [*cargo_prefix, "build"]
    if offline_ready:
        stock_cmd.append("--offline")
    if profile == "release":
        stock_cmd.append("--release")
    stock_cmd.extend(["-j", str(per_crate_jobs)])

    def make_result(status: str, reason: str, keep: bool, **kw: Any) -> tuple[CrateResult, bool]:
        return CrateResult(spec=spec, profile=profile, status=status, reason=reason, elapsed=time.monotonic() - t_total_start, **kw), keep

    def run_stock() -> tuple[int | None, float | None, str]:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                stock_cmd, cwd=crate_dir, env=stock_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", timeout=timeout_secs,
            )
            return proc.returncode, time.perf_counter() - t0, proc.stdout or ""
        except subprocess.TimeoutExpired:
            return None, None, f"stock cargo timed out ({timeout_secs}s)"

    pool_shut_down = False
    try:
        t_wz0 = time.perf_counter()
        try:
            wz_proc = subprocess.run(
                build_cmd, cwd=crate_dir, env=wz_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", timeout=timeout_secs,
            )
            wz_secs: float | None = time.perf_counter() - t_wz0
        except subprocess.TimeoutExpired:
            return make_result("fail", f"timeout ({timeout_secs}s)", True)

        # Drain detached helpers (`__prewarm-pool`, `__note-hotedit`, `__record-replay`)
        # and shut down per-profile pool workers BEFORE running stock Cargo or cleanup.
        if per_profile_home and use_pool:
            shutdown_pool(whizzler_bin, whizzler_home, os.environ, target_dir=wz_target_dir, profile=profile)
            pool_shut_down = True
        else:
            drain_detached_helpers(
                whizzler_home, target_dir=wz_target_dir, profile=profile, cancel_pending=per_profile_home,
            )

        wz_out = wz_proc.stdout or ""
        veto_count = count_stray_veto_markers(whizzler_home) if per_profile_home else 0

        fb = detect_fallback(wz_out)
        if fb is not None:
            return make_result(
                "fallback", fb[:200], True,
                whizzler_secs=wz_secs, stray_veto_markers=veto_count, log_tail=tail_lines(wz_out),
            )

        if wz_proc.returncode == 0:
            # Audit every compiled .rlib/.o/.dylib/.so and linked probe binary for undefined llvm.* symbols.
            artifacts_scanned = 0
            if link_check:
                audit = audit_undefined_llvm_symbols(wz_target_dir, profile, host_os)
                artifacts_scanned = audit.artifacts_scanned
                if not audit.probe_bin_present:
                    return make_result(
                        "fail", f"linked probe binary missing under {profile}/whizzler-top500-probe", True,
                        whizzler_secs=wz_secs, artifacts_scanned=artifacts_scanned,
                        stray_veto_markers=veto_count, log_tail=tail_lines(wz_out),
                    )
                if audit.nm_available and audit.compiled_artifacts_scanned == 0:
                    return make_result(
                        "fail", "nm -u audit scanned 0 compiled .rlib/.o artifacts (unexpected Cargo layout)", True,
                        whizzler_secs=wz_secs, artifacts_scanned=artifacts_scanned,
                        stray_veto_markers=veto_count, log_tail=tail_lines(wz_out),
                    )
                if audit.hits:
                    unique_syms = list(dict.fromkeys(sym for _, sym in audit.hits))
                    detail_lines = [f"{loc}: {sym}" for loc, sym in audit.hits[:40]]
                    preview = ", ".join(unique_syms[:5]) + (f", ... (+{len(unique_syms) - 5} more)" if len(unique_syms) > 5 else "")
                    return make_result(
                        "fail", f"undefined llvm.* symbols ({len(unique_syms)}): {preview}"[:200], True,
                        whizzler_secs=wz_secs, artifacts_scanned=artifacts_scanned,
                        undef_llvm_symbols=unique_syms, stray_veto_markers=veto_count,
                        log_tail="\n".join(detail_lines),
                    )

            cargo_secs = speedup = delta_secs = None
            if compare_cargo:
                stock_rc, stock_dt, _ = run_stock()
                if stock_rc == 0 and stock_dt is not None and wz_secs is not None and wz_secs > 0:
                    cargo_secs, speedup, delta_secs = stock_dt, stock_dt / wz_secs, wz_secs - stock_dt

            return make_result(
                "pass", "ok", False,
                whizzler_secs=wz_secs, cargo_secs=cargo_secs, speedup=speedup, delta_secs=delta_secs,
                artifacts_scanned=artifacts_scanned, stray_veto_markers=veto_count,
            )

        # Whizzler failed without fallback: verify against stock Cargo to separate host-incompatible crates.
        stock_rc, stock_dt, stock_out = run_stock()
        if stock_rc is None:
            return make_result(
                "fail", f"whizzler failed (exit {wz_proc.returncode}); stock cargo timed out", True,
                whizzler_secs=wz_secs, stray_veto_markers=veto_count, log_tail=tail_lines(wz_out),
            )
        if stock_rc != 0:
            return make_result(
                "skip", classify_skip_reason(spec.name, stock_out, host_os), False,
                whizzler_secs=wz_secs, cargo_secs=stock_dt, stray_veto_markers=veto_count,
            )
        first_err = next((ln.strip() for ln in wz_out.splitlines() if ln.lstrip().startswith("error")), "")
        return make_result(
            "fail", first_err[:200] if first_err else f"whizzler exited {wz_proc.returncode} (stock cargo passed)", True,
            whizzler_secs=wz_secs, cargo_secs=stock_dt, stray_veto_markers=veto_count, log_tail=tail_lines(wz_out),
        )
    finally:
        if per_profile_home and not pool_shut_down:
            if use_pool:
                shutdown_pool(whizzler_bin, whizzler_home, os.environ, target_dir=wz_target_dir, profile=profile)
            else:
                drain_detached_helpers(whizzler_home, target_dir=wz_target_dir, profile=profile, cancel_pending=True)


def build_one_crate(
    spec: CrateSpec,
    *,
    profiles: list[str],
    workdir: Path,
    shared_whizzler_home: Path | None,
    warm_cache_template: Path | None,
    whizzler_bin: Path,
    plugin_path: Path,
    whizzlerd_path: Path | None,
    codegen: str,
    toolchain: str,
    toolchain_bin_dir: str | None,
    per_crate_jobs: int,
    timeout_secs: int,
    keep_workdir: bool,
    host_os: str,
    use_pool: bool,
    pool_cold: bool,
    no_lazy_libs: bool,
    compare_cargo: bool,
    link_check: bool,
) -> list[CrateResult]:
    crate_dir = workdir / "crates" / f"{spec.rank:03d}_{sanitize_dir_name(spec.name)}"
    if crate_dir.exists():
        safe_rmtree(crate_dir)
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)

    cargo_toml = (
        "[package]\n"
        'name = "whizzler-top500-probe"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n'
        "\n"
        "[dependencies]\n"
        f'{spec.name} = "={spec.version}"\n'
    )
    (crate_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (crate_dir / "src" / "lib.rs").write_text("pub fn _probe() {}\n", encoding="utf-8")
    if link_check:
        (crate_dir / "src" / "main.rs").write_text(
            "fn main() {\n    let _ = core::hint::black_box(0usize);\n}\n",
            encoding="utf-8",
        )

    # Fetch once (untimed) so Cargo.lock is identical and download time is excluded
    # from both Whizzler and stock Cargo timings across all profiles.
    offline_ready, _ = fetch_crate_deps(
        crate_dir,
        toolchain=toolchain,
        toolchain_bin_dir=toolchain_bin_dir,
        timeout_secs=timeout_secs,
        host_os=host_os,
    )

    results: list[CrateResult] = []
    keep_on_err = False
    for profile in profiles:
        res, err_keep = build_crate_profile(
            spec,
            profile,
            crate_dir,
            offline_ready=offline_ready,
            shared_whizzler_home=shared_whizzler_home,
            warm_cache_template=warm_cache_template,
            whizzler_bin=whizzler_bin,
            plugin_path=plugin_path,
            whizzlerd_path=whizzlerd_path,
            codegen=codegen,
            toolchain=toolchain,
            toolchain_bin_dir=toolchain_bin_dir,
            per_crate_jobs=per_crate_jobs,
            timeout_secs=timeout_secs,
            host_os=host_os,
            use_pool=use_pool,
            pool_cold=pool_cold,
            no_lazy_libs=no_lazy_libs,
            compare_cargo=compare_cargo,
            link_check=link_check,
        )
        results.append(res)
        keep_on_err = keep_on_err or err_keep

    if not keep_workdir and not keep_on_err:
        safe_rmtree(crate_dir)
    return results


def compute_stats(results: list[CrateResult]) -> dict[str, Any]:
    passed = [r for r in results if r.status == "pass"]
    fallbacks = [r for r in results if r.status == "fallback"]
    failed = [r for r in results if r.status == "fail"]
    undef_llvm_failed = [r for r in failed if r.undef_llvm_symbols]
    skipped = [r for r in results if r.status == "skip"]
    host_compat = len(passed) + len(fallbacks) + len(failed)
    skip_counts = dict(collections.Counter(r.reason for r in skipped).most_common())

    timed = [
        r
        for r in passed
        if r.whizzler_secs is not None and r.cargo_secs is not None and r.whizzler_secs > 0
    ]
    total_wz = sum(r.whizzler_secs for r in timed if r.whizzler_secs is not None)
    total_cargo = sum(r.cargo_secs for r in timed if r.cargo_secs is not None)
    overall_speedup = (total_cargo / total_wz) if total_wz > 0 else None
    speedups = [r.speedup for r in timed if r.speedup is not None]
    median_speedup = statistics.median(speedups) if speedups else None
    slower = [
        r
        for r in timed
        if r.delta_secs is not None and r.delta_secs > 0
    ]
    slower.sort(key=lambda r: r.delta_secs or 0.0, reverse=True)
    top_outliers = [
        {
            "rank": r.spec.rank,
            "name": r.spec.name,
            "version": r.spec.version,
            "profile": r.profile,
            "whizzler_secs": round(r.whizzler_secs or 0.0, 3),
            "cargo_secs": round(r.cargo_secs or 0.0, 3),
            "delta_secs": round(r.delta_secs or 0.0, 3),
            "speedup": round(r.speedup or 0.0, 3),
        }
        for r in slower[:20]
    ]

    return {
        "total": len(results),
        "host_compatible": host_compat,
        "passed": len(passed),
        "fallbacks": len(fallbacks),
        "failed": len(failed),
        "undef_llvm_failed": len(undef_llvm_failed),
        "skipped": len(skipped),
        "skip_breakdown": skip_counts,
        "timed_count": len(timed),
        "total_whizzler_secs": round(total_wz, 3),
        "total_cargo_secs": round(total_cargo, 3),
        "overall_speedup": round(overall_speedup, 3) if overall_speedup is not None else None,
        "median_speedup": round(median_speedup, 3) if median_speedup is not None else None,
        "slower_count": len(slower),
        "top_slowest_outliers": top_outliers,
    }


def build_json_report(
    results: list[CrateResult],
    *,
    profiles: list[str],
    wall_secs: float,
    host_os: str,
    host_arch: str,
    toolchain: str,
    codegen: str,
    use_pool: bool,
    pool_cold: bool,
    no_lazy_libs: bool,
    compare_cargo: bool,
    depot_mode: str,
    link_check: bool,
    include_extras: bool,
    stray_veto_markers: int,
) -> dict[str, Any]:
    per_profile = {
        p: compute_stats([r for r in results if r.profile == p])
        for p in profiles
    }
    overall = compute_stats(results)
    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host_os": host_os,
        "host_arch": host_arch,
        "toolchain": toolchain,
        "codegen": codegen,
        "profiles": profiles,
        "pool_enabled": use_pool,
        "pool_cold": pool_cold,
        "lazy_libs_disabled": no_lazy_libs,
        "compare_cargo": compare_cargo,
        "depot_mode": depot_mode,
        "link_check": link_check,
        "include_extras": include_extras,
        "wall_secs": round(wall_secs, 3),
        "stray_veto_markers": stray_veto_markers,
        "overall": overall,
        "per_profile": per_profile,
        "results": [r.to_dict() for r in sorted(results, key=lambda x: (x.spec.rank, x.profile))],
    }


def format_summary_md(
    results: list[CrateResult],
    *,
    profiles: list[str],
    wall_secs: float,
    host_os: str,
    host_arch: str,
    toolchain: str,
    use_pool: bool,
    pool_cold: bool,
    no_lazy_libs: bool,
    compare_cargo: bool,
    depot_mode: str,
    link_check: bool,
) -> str:
    overall = compute_stats(results)
    fallbacks = [r for r in results if r.status == "fallback"]
    failed = [r for r in results if r.status == "fail"]
    undef_failed = [r for r in failed if r.undef_llvm_symbols]

    skip_breakdown = (
        ", ".join(f"{k}: {v}" for k, v in overall["skip_breakdown"].items()) or "none"
    )
    pool_desc = "forced-cold" if (use_pool and pool_cold) else ("enabled" if use_pool else "disabled")
    lazy_desc = "disabled (WHIZZLER_LAZY_LIBS=0)" if no_lazy_libs else "default"

    lines = [
        "# Whizzler Top-500 Crates Verification & Speed Parity Summary",
        "",
        f"- **Host**: `{host_os}` / `{host_arch}`",
        f"- **Toolchain**: `{toolchain}`",
        f"- **Profiles**: `{', '.join(profiles)}`",
        f"- **Pool**: `{pool_desc}` | **Lazy libs**: `{lazy_desc}` | **Depot mode**: `{depot_mode}` | **Link + `nm -u` audit**: `{'enabled' if link_check else 'disabled'}`",
        f"- **Wall time**: `{wall_secs:.1f}s`",
        "",
        "## Per-Profile Summary",
        "",
        "| Profile | Checked | Host-Compat | Passed | Fallbacks | Failed | Undef `llvm.*` | Skipped |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in profiles:
        st = compute_stats([r for r in results if r.profile == p])
        lines.append(
            f"| `{p}` | {st['total']} | {st['host_compatible']} | {st['passed']} | "
            f"{st['fallbacks']} | {st['failed']} | {st['undef_llvm_failed']} | {st['skipped']} |"
        )
    if len(profiles) > 1:
        lines.append(
            f"| **Total** | {overall['total']} | {overall['host_compatible']} | {overall['passed']} | "
            f"{overall['fallbacks']} | {overall['failed']} | {overall['undef_llvm_failed']} | {overall['skipped']} |"
        )
    lines.extend(["", f"**Skipped breakdown**: {skip_breakdown}", ""])

    if compare_cargo and overall["timed_count"] > 0:
        lines.extend([
            f"## Speed Parity vs Stock Cargo (`depot_mode={depot_mode}`)",
            "",
            "| Profile | Timed Crates | Total Whizzler | Total Cargo | Overall Speedup | Median Speedup | Slower Count |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for p in profiles:
            st = compute_stats([r for r in results if r.profile == p])
            ov_sp = f"{st['overall_speedup']:.2f}x" if st["overall_speedup"] is not None else "n/a"
            med_sp = f"{st['median_speedup']:.2f}x" if st["median_speedup"] is not None else "n/a"
            lines.append(
                f"| `{p}` | {st['timed_count']} | {st['total_whizzler_secs']:.2f}s | "
                f"{st['total_cargo_secs']:.2f}s | {ov_sp} | {med_sp} | {st['slower_count']} |"
            )
        if len(profiles) > 1:
            ov_sp = f"{overall['overall_speedup']:.2f}x" if overall["overall_speedup"] is not None else "n/a"
            med_sp = f"{overall['median_speedup']:.2f}x" if overall["median_speedup"] is not None else "n/a"
            lines.append(
                f"| **Total** | {overall['timed_count']} | {overall['total_whizzler_secs']:.2f}s | "
                f"{overall['total_cargo_secs']:.2f}s | {ov_sp} | {med_sp} | {overall['slower_count']} |"
            )
        lines.append("")

        outliers = overall["top_slowest_outliers"]
        if outliers:
            lines.extend([
                "## Top 20 Slowest Outliers (Whizzler slower than Cargo)",
                "",
                "| Rank | Crate | Version | Profile | Whizzler | Cargo | Delta | Speedup |",
                "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ])
            for o in outliers:
                lines.append(
                    f"| {o['rank']} | `{o['name']}` | `{o['version']}` | `{o['profile']}` | "
                    f"{o['whizzler_secs']:.2f}s | {o['cargo_secs']:.2f}s | +{o['delta_secs']:.2f}s | {o['speedup']:.2f}x |"
                )
            lines.append("")

    if undef_failed:
        lines.extend([
            "## Undefined `llvm.*` Symbol Failures",
            "",
            "| Rank | Crate | Version | Profile | Symbols |",
            "| ---: | --- | --- | --- | --- |",
        ])
        for r in sorted(undef_failed, key=lambda x: (x.spec.rank, x.profile)):
            syms = ", ".join(f"`{s}`" for s in r.undef_llvm_symbols[:10])
            if len(r.undef_llvm_symbols) > 10:
                syms += f" (+{len(r.undef_llvm_symbols) - 10} more)"
            lines.append(f"| {r.spec.rank} | `{r.spec.name}` | `{r.spec.version}` | `{r.profile}` | {syms} |")
        lines.append("")

    if fallbacks:
        lines.extend([
            "## Fallbacks",
            "",
            "| Rank | Crate | Version | Profile | Reason |",
            "| ---: | --- | --- | --- | --- |",
        ])
        for r in sorted(fallbacks, key=lambda x: (x.spec.rank, x.profile)):
            reason = r.reason.replace("|", "\\|")
            lines.append(f"| {r.spec.rank} | `{r.spec.name}` | `{r.spec.version}` | `{r.profile}` | {reason} |")
        lines.append("")

    if failed:
        lines.extend([
            "## Failures",
            "",
            "| Rank | Crate | Version | Profile | Reason |",
            "| ---: | --- | --- | --- | --- |",
        ])
        for r in sorted(failed, key=lambda x: (x.spec.rank, x.profile)):
            reason = r.reason.replace("|", "\\|")
            lines.append(f"| {r.spec.rank} | `{r.spec.name}` | `{r.spec.version}` | `{r.profile}` | {reason} |")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    host_os = platform.system()
    host_arch = platform.machine()
    if host_os == "Darwin":
        default_plugin = "librustc_codegen_whizzler_v2.dylib"
    elif host_os == "Windows":
        default_plugin = "rustc_codegen_whizzler_v2.dll"
    else:
        default_plugin = "librustc_codegen_whizzler_v2.so"
    exe_suffix = ".exe" if host_os == "Windows" else ""

    parser = argparse.ArgumentParser(
        description="Build top-500 crates (+ graphics/SIMD extras) with Whizzler in zero-fallback link & speed parity mode."
    )
    parser.add_argument("--limit", "--top-n", dest="limit", type=int, default=0, help="Max crates to build after --offset (default: 0 = all)")
    parser.add_argument("--offset", type=int, default=0, help="0-based start offset into the manifest for chunked runs (default: 0)")
    parser.add_argument("--filter", type=str, default="", help="Comma-separated crate names (exact match when present, else substring)")
    parser.add_argument("--no-extras", action="store_true", help="Exclude graphics/SIMD extras (tiny-skia, wide, fearless_simd)")
    parser.add_argument("--profiles", type=str, default=",".join(DEFAULT_PROFILES), help="Comma-separated build profiles (debug,release; default: debug,release)")
    parser.add_argument("--jobs", type=int, default=None, help="Concurrent crate builds (default: 1 with --compare-cargo, else min(4, cpu_count/2))")
    parser.add_argument("--per-crate-jobs", type=int, default=0, help="Cargo -j parallelism per crate (default: 0 = auto cpu_count / jobs)")
    parser.add_argument("--pool", action=argparse.BooleanOptionalAction, default=True, help="Enable Whizzler compile daemon pool using default heuristic (--no-pool sets WHIZZLER_POOL_OFF=1)")
    parser.add_argument("--pool-cold", action="store_true", default=False, help="Opt-in: force cold builds through the pool (WHIZZLER_POOL_COLD=1; default: off)")
    parser.add_argument("--no-lazy-libs", action="store_true", default=False, help="Opt-in: force WHIZZLER_LAZY_LIBS=0 (default: off, uses Whizzler default)")
    parser.add_argument("--compare-cargo", action=argparse.BooleanOptionalAction, default=True, help="Time paired stock Cargo builds alongside Whizzler (default: enabled)")
    parser.add_argument(
        "--depot-mode", choices=("isolated", "warm-cache", "shared"), default=None,
        help="Depot mode: warm-cache (pre-warmed cache/ + empty depot/; default with --compare-cargo), isolated (empty WHIZZLER_HOME), or shared (default with --no-compare-cargo)",
    )
    parser.add_argument("--warm-cache", action="store_const", const="warm-cache", dest="depot_mode", help="Alias for --depot-mode warm-cache")
    parser.add_argument("--shared-depot", action="store_const", const="shared", dest="depot_mode", help="Alias for --depot-mode shared")
    parser.add_argument("--isolated-depot", action="store_const", const="isolated", dest="depot_mode", help="Alias for --depot-mode isolated")
    parser.add_argument("--max-depot-gb", type=float, default=0.0, help="Optional max depot size in GiB for shared mode; trims when exceeded (default: 0 = unlimited)")
    parser.add_argument("--link-check", action=argparse.BooleanOptionalAction, default=True, help="Build linked src/main.rs binary and run nm -u unresolved llvm.* audit (default: enabled)")
    parser.add_argument("--workdir", type=Path, default=None, help="Working directory (default: temp dir)")
    parser.add_argument("--keep-workdir", action="store_true", help="Keep workdir after exit")
    parser.add_argument("--json", type=Path, default=None, help="Write detailed JSON report")
    parser.add_argument("--summary-md", type=Path, default=None, help="Write Markdown summary report")
    parser.add_argument("--manifest", type=Path, default=script_dir / "top500_crates.json", help="Path to crates JSON manifest (default: tests/top500_crates.json)")
    parser.add_argument("--whizzler", type=Path, default=repo_root / "target" / "release" / f"whizzler{exe_suffix}", help="Path to whizzler CLI binary")
    parser.add_argument("--plugin", type=Path, default=repo_root / "v2" / "crates" / "wz-mir" / "target" / "release" / default_plugin, help="Path to rustc_codegen_whizzler_v2 library")
    parser.add_argument("--whizzlerd", type=Path, default=None, help="Path to whizzlerd-v2 daemon binary (auto-discovered if omitted)")
    parser.add_argument("--codegen", type=str, choices=["whizzler", "whizzler-v2"], default="", help="Codegen backend selector (auto-detected from --plugin if omitted)")
    parser.add_argument("--toolchain", type=str, default=DEFAULT_TOOLCHAIN, help=f"Rustup toolchain (default: {DEFAULT_TOOLCHAIN})")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECS, help=f"Per-crate build timeout in seconds (default: {DEFAULT_TIMEOUT_SECS})")
    parser.add_argument("--refresh-list", "--refresh", dest="refresh_list", action="store_true", help="Re-fetch top-500 crates manifest from crates.io")
    args = parser.parse_args()

    try:
        profiles = parse_profiles(args.profiles)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    whizzler_bin = args.whizzler.resolve()
    plugin_path = args.plugin.resolve()
    codegen = args.codegen or ("whizzler-v2" if "whizzler_v2" in plugin_path.name else "whizzler")
    if not whizzler_bin.is_file():
        print(f"error: whizzler binary not found: {whizzler_bin}", file=sys.stderr)
        print("hint: cargo build --release -p whizzler-cargo-driver", file=sys.stderr)
        return 1
    if not plugin_path.is_file():
        print(f"error: backend plugin not found: {plugin_path}", file=sys.stderr)
        print(
            f"hint: rustup run {args.toolchain} cargo build --manifest-path v2/crates/wz-mir/Cargo.toml --release",
            file=sys.stderr,
        )
        return 1

    whizzlerd_path = resolve_whizzlerd_path(args.whizzlerd, whizzler_bin, plugin_path, exe_suffix)
    if args.whizzlerd is not None and (whizzlerd_path is None or not whizzlerd_path.is_file()):
        print(f"error: whizzlerd binary not found: {args.whizzlerd}", file=sys.stderr)
        return 1

    include_extras = not args.no_extras
    crates = load_manifest(args.manifest, refresh=args.refresh_list, include_extras=include_extras)
    if args.filter:
        crates = filter_crates(crates, args.filter)
    if args.offset > 0:
        crates = crates[args.offset :]
    if args.limit > 0:
        crates = crates[: args.limit]

    if not crates:
        print("error: no crates matched selection", file=sys.stderr)
        return 1

    if args.depot_mode is not None:
        depot_mode = args.depot_mode
    else:
        depot_mode = "warm-cache" if args.compare_cargo else "shared"

    cpu_count = os.cpu_count() or 4
    if args.jobs is None:
        jobs = 1 if args.compare_cargo else min(4, max(1, cpu_count // 2))
    else:
        jobs = max(1, args.jobs)
    per_crate_jobs = args.per_crate_jobs if args.per_crate_jobs > 0 else max(1, cpu_count // jobs)

    created_temp = args.workdir is None
    if args.workdir is not None:
        workdir = args.workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="whizzler-top500-"))

    shared_whizzler_home: Path | None = None
    warm_cache_template: Path | None = None
    if depot_mode == "shared":
        shared_whizzler_home = workdir / "whizzler_home"
        shared_whizzler_home.mkdir(parents=True, exist_ok=True)

    toolchain_bin_dir = resolve_toolchain_bin_dir(args.toolchain)

    print(
        f"Running Whizzler Top-500 verification: {len(crates)} crates x {profiles} "
        f"(jobs={jobs}, per-crate -j {per_crate_jobs}), toolchain={args.toolchain}, "
        f"host={host_os}/{host_arch}",
        flush=True,
    )
    print(f"  whizzler:      {whizzler_bin}", flush=True)
    print(f"  plugin:        {plugin_path}", flush=True)
    print(f"  whizzlerd:     {whizzlerd_path or '(auto/none)'}", flush=True)
    pool_label = "forced-cold" if (args.pool and args.pool_cold) else ("on" if args.pool else "off")
    lazy_label = "off (WHIZZLER_LAZY_LIBS=0)" if args.no_lazy_libs else "default"
    print(
        f"  options:       pool={pool_label}, lazy_libs={lazy_label}, "
        f"compare_cargo={'on' if args.compare_cargo else 'off'}, "
        f"depot={depot_mode}, link_check={'on' if args.link_check else 'off'}, "
        f"extras={'on' if include_extras else 'off'}",
        flush=True,
    )
    if depot_mode == "shared":
        budget_note = f", max_depot={args.max_depot_gb:g} GiB" if args.max_depot_gb > 0 else ""
        print(f"  WHIZZLER_HOME: {shared_whizzler_home} (shared{budget_note})", flush=True)
    elif depot_mode == "warm-cache":
        print(f"  WHIZZLER_HOME: per-(crate,profile) warm-cache/ + empty depot/ under {workdir / 'crates'}", flush=True)
    else:
        print(f"  WHIZZLER_HOME: per-(crate,profile) isolated under {workdir / 'crates'}", flush=True)

    if depot_mode == "warm-cache":
        try:
            warm_cache_template = prepare_warm_cache_template(
                workdir,
                whizzler_bin=whizzler_bin,
                plugin_path=plugin_path,
                whizzlerd_path=whizzlerd_path,
                codegen=codegen,
                toolchain=args.toolchain,
                toolchain_bin_dir=toolchain_bin_dir,
                per_crate_jobs=per_crate_jobs,
                timeout_secs=args.timeout,
                host_os=host_os,
                no_lazy_libs=args.no_lazy_libs,
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            if created_temp and not args.keep_workdir:
                safe_rmtree(workdir)
            return 1

    t_start = time.monotonic()
    results: list[CrateResult] = []
    lock = threading.Lock()
    done_crates = 0
    total_crates = len(crates)
    shared_veto_markers = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [
                pool.submit(
                    build_one_crate,
                    spec,
                    profiles=profiles,
                    workdir=workdir,
                    shared_whizzler_home=shared_whizzler_home,
                    warm_cache_template=warm_cache_template,
                    whizzler_bin=whizzler_bin,
                    plugin_path=plugin_path,
                    whizzlerd_path=whizzlerd_path,
                    codegen=codegen,
                    toolchain=args.toolchain,
                    toolchain_bin_dir=toolchain_bin_dir,
                    per_crate_jobs=per_crate_jobs,
                    timeout_secs=args.timeout,
                    keep_workdir=args.keep_workdir,
                    host_os=host_os,
                    use_pool=args.pool,
                    pool_cold=args.pool_cold,
                    no_lazy_libs=args.no_lazy_libs,
                    compare_cargo=args.compare_cargo,
                    link_check=args.link_check,
                )
                for spec in crates
            ]
            for fut in concurrent.futures.as_completed(futs):
                crate_results = fut.result()
                with lock:
                    done_crates += 1
                    for res in crate_results:
                        results.append(res)
                        tag = res.status.upper().ljust(8)
                        prof = res.profile.ljust(7)
                        if res.status == "pass":
                            if res.whizzler_secs is not None and res.cargo_secs is not None and res.speedup is not None:
                                timing = (
                                    f" (wz={res.whizzler_secs:.2f}s vs cargo={res.cargo_secs:.2f}s, "
                                    f"{res.speedup:.2f}x, delta={res.delta_secs:+.2f}s)"
                                )
                            elif res.whizzler_secs is not None:
                                timing = f" ({res.whizzler_secs:.2f}s)"
                            else:
                                timing = f" ({res.elapsed:.1f}s)"
                            extra = timing
                        else:
                            extra = f" ({res.reason}, {res.elapsed:.1f}s)"
                        print(
                            f"[{done_crates:3d}/{total_crates:3d}] {tag} [{prof}] "
                            f"#{res.spec.rank:03d} {res.spec.name}@{res.spec.version}{extra}",
                            flush=True,
                        )
                        if res.status in ("fallback", "fail") and res.log_tail:
                            print("    --- log tail ---", flush=True)
                            for ln in res.log_tail.splitlines()[-10:]:
                                print(f"    {ln}", flush=True)
                            print("    ----------------", flush=True)
                    if shared_whizzler_home is not None and args.max_depot_gb > 0:
                        enforce_depot_budget(
                            whizzler_bin,
                            shared_whizzler_home,
                            args.max_depot_gb,
                            os.environ,
                            jobs=jobs,
                        )
    finally:
        if shared_whizzler_home is not None:
            if args.pool:
                shutdown_pool(whizzler_bin, shared_whizzler_home, os.environ)
            else:
                drain_detached_helpers(shared_whizzler_home, cancel_pending=True)
            shared_veto_markers = count_stray_veto_markers(shared_whizzler_home)
        if warm_cache_template is not None and not args.keep_workdir:
            safe_rmtree(warm_cache_template)
        if created_temp and not args.keep_workdir:
            safe_rmtree(workdir)

    wall = time.monotonic() - t_start
    total_stray_vetos = shared_veto_markers + sum(r.stray_veto_markers for r in results)
    overall = compute_stats(results)

    print("\n=== Top-500 Summary ===", flush=True)
    for p in profiles:
        st = compute_stats([r for r in results if r.profile == p])
        speed_note = ""
        if args.compare_cargo and st["timed_count"] > 0 and st["overall_speedup"] is not None:
            med = f"{st['median_speedup']:.2f}x" if st["median_speedup"] is not None else "n/a"
            speed_note = (
                f" | wz={st['total_whizzler_secs']:.2f}s vs cargo={st['total_cargo_secs']:.2f}s "
                f"({st['overall_speedup']:.2f}x overall, {med} median, {st['slower_count']} slower)"
            )
        print(
            f"  [{p:7s}] pass={st['passed']}/{st['host_compatible']} "
            f"fb={st['fallbacks']} fail={st['failed']} undef_llvm={st['undef_llvm_failed']} "
            f"skip={st['skipped']}{speed_note}",
            flush=True,
        )
    print(f"passed / host_compatible : {overall['passed']} / {overall['host_compatible']}", flush=True)
    print(f"fallbacks                : {overall['fallbacks']}", flush=True)
    print(f"failed                   : {overall['failed']} (undef llvm.*: {overall['undef_llvm_failed']})", flush=True)
    print(f"skipped                  : {overall['skipped']} ({overall['skip_breakdown']})", flush=True)
    if args.compare_cargo and overall["timed_count"] > 0:
        ov_sp = f"{overall['overall_speedup']:.2f}x" if overall["overall_speedup"] is not None else "n/a"
        med_sp = f"{overall['median_speedup']:.2f}x" if overall["median_speedup"] is not None else "n/a"
        print(
            f"timing ({depot_mode:8s})        : wz={overall['total_whizzler_secs']:.2f}s vs "
            f"cargo={overall['total_cargo_secs']:.2f}s (overall={ov_sp}, median={med_sp}, "
            f"timed={overall['timed_count']}, slower={overall['slower_count']})",
            flush=True,
        )
        outliers = overall["top_slowest_outliers"]
        if outliers:
            print("\nTop slowest outliers (Whizzler > Cargo):", flush=True)
            for o in outliers:
                print(
                    f"  #{o['rank']:03d} {o['name']}@{o['version']} [{o['profile']}]: "
                    f"wz={o['whizzler_secs']:.2f}s vs cargo={o['cargo_secs']:.2f}s "
                    f"(+{o['delta_secs']:.2f}s, {o['speedup']:.2f}x)",
                    flush=True,
                )
    print(f"wall time                : {wall:.1f}s", flush=True)
    if total_stray_vetos:
        print(f"ERROR: found {total_stray_vetos} unexpected LLVM-only markers in the depot (ed1/wz/veto)!", flush=True)

    if args.json is not None:
        report = build_json_report(
            results,
            profiles=profiles,
            wall_secs=wall,
            host_os=host_os,
            host_arch=host_arch,
            toolchain=args.toolchain,
            codegen=codegen,
            use_pool=args.pool,
            pool_cold=args.pool_cold,
            no_lazy_libs=args.no_lazy_libs,
            compare_cargo=args.compare_cargo,
            depot_mode=depot_mode,
            link_check=args.link_check,
            include_extras=include_extras,
            stray_veto_markers=total_stray_vetos,
        )
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.json}", flush=True)

    if args.summary_md is not None:
        md = format_summary_md(
            results,
            profiles=profiles,
            wall_secs=wall,
            host_os=host_os,
            host_arch=host_arch,
            toolchain=args.toolchain,
            use_pool=args.pool,
            pool_cold=args.pool_cold,
            no_lazy_libs=args.no_lazy_libs,
            compare_cargo=args.compare_cargo,
            depot_mode=depot_mode,
            link_check=args.link_check,
        )
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(md, encoding="utf-8")
        print(f"Wrote summary markdown to {args.summary_md}", flush=True)

    if overall["fallbacks"] or overall["failed"] or total_stray_vetos:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
