#!/usr/bin/env python3
"""Top-500 crates.io verification harness for Whizzler (0 fallbacks).

Portable across macOS ARM64 and Linux x86_64.
Fetches/pins the top 500 most-downloaded crates from crates.io, builds each
crate in --release mode with `whizzler` + `WHIZZLER_STRICT=1` sharing one
isolated `WHIZZLER_HOME` depot, verifies any non-fallback failure against stock
`cargo build --release` so only genuinely host-incompatible crates are skipped,
and exits non-zero if any host-compatible crate fails or falls back to LLVM.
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
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

USER_AGENT = "whizzler-top500-verifier/1.0 (https://github.com/WhizzleWhizzle/whizzler)"
CRATES_IO_URL = "https://crates.io/api/v1/crates?sort=downloads&per_page=100&page={page}"
DEFAULT_TOOLCHAIN = "nightly-2026-11-13"
DEFAULT_TIMEOUT_SECS = 300

# Every fallback diagnostic the driver prints contains `LLVM fallback`:
#   [wz warn] LLVM fallback for <crate>: the whizzler plugin crashed (...)
#   [wz warn] LLVM fallback for <crate>: unsupported by the whizzler plugin (...)
#   [wz note] LLVM fallback for <crate>: marked LLVM-only by an earlier failure (...)
#   [wz note] LLVM fallback for host library <crate>: ...
#   [wz warn] LLVM fallback for the whole build: ...
#   [wz error] LLVM fallback refused for <crate>: ...   (WHIZZLER_STRICT=1)
FALLBACK_MARKERS = ("LLVM fallback",)

WINDOWS_CRATE_PREFIXES = (
    "winapi",
    "windows",
    "winreg",
    "miow",
    "schannel",
    "ntapi",
    "wio",
    "winsafe",
    "winrt",
    "wincolor",
    "concolor-query",
    "uds_windows",
)

LINUX_CRATE_PREFIXES = (
    "io-uring",
    "linux-raw-sys",
    "udev",
    "libudev",
    "wayland",
    "x11",
    "xcb",
    "inotify",
    "epoll",
    "procfs",
    "seccomp",
    "systemd",
    "libsystemd",
    "caps",
    "rtnetlink",
    "netlink",
    "vsock",
    "ashpd",
    "alsa",
    "gbm",
    "drm",
    "evdev",
)

MACOS_CRATE_PREFIXES = (
    "core-foundation",
    "core-graphics",
    "core-services",
    "core-text",
    "security-framework",
    "objc",
    "cocoa",
    "metal",
    "mach",
    "fsevent",
    "dispatch",
    "block",
    "icrate",
)


@dataclass
class CrateSpec:
    rank: int
    name: str
    version: str
    downloads: int


@dataclass
class CrateResult:
    spec: CrateSpec
    status: str  # "pass" | "fallback" | "fail" | "skip"
    reason: str
    elapsed: float
    log_tail: str = ""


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


def load_manifest(manifest_path: Path, refresh: bool) -> list[CrateSpec]:
    if refresh or not manifest_path.is_file():
        print(f"Fetching top-500 crates manifest from crates.io -> {manifest_path}", flush=True)
        return fetch_top500(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [
        CrateSpec(
            rank=int(c["rank"]),
            name=str(c["name"]),
            version=str(c["version"]),
            downloads=int(c.get("downloads", 0)),
        )
        for c in raw["crates"]
    ]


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


def build_one_crate(
    spec: CrateSpec,
    *,
    workdir: Path,
    whizzler_home: Path,
    whizzler_bin: Path,
    plugin_path: Path,
    codegen: str,
    toolchain: str,
    toolchain_bin_dir: str | None,
    per_crate_jobs: int,
    timeout_secs: int,
    keep_workdir: bool,
    host_os: str,
) -> CrateResult:
    t0 = time.monotonic()
    crate_dir = workdir / "crates" / f"{spec.rank:03d}_{sanitize_dir_name(spec.name)}"
    if crate_dir.exists():
        shutil.rmtree(crate_dir, ignore_errors=True)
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

    env = os.environ.copy()
    prepend_path(env, toolchain_bin_dir)
    env["WHIZZLER_HOME"] = str(whizzler_home)
    if codegen == "whizzler-v2":
        env["WHIZZLER_V2_PLUGIN"] = str(plugin_path)
    else:
        env["WHIZZLER_PLUGIN"] = str(plugin_path)
    env["WHIZZLER_PLUGIN_ALLOW_UNTRUSTED"] = "1"
    env["WHIZZLER_STRICT"] = "1"
    env["WHIZZLER_LAZY_LIBS"] = "0"
    env["WHIZZLER_POOL_OFF"] = "1"
    env["WHIZZLER_CPU_CONCURRENCY"] = str(per_crate_jobs)
    env["RUSTUP_TOOLCHAIN"] = toolchain
    env["CARGO_TERM_COLOR"] = "never"
    env["CARGO_TARGET_DIR"] = str(crate_dir / "target")

    def cleanup_if_needed(keep_on_err: bool) -> None:
        if not keep_workdir and not keep_on_err:
            shutil.rmtree(crate_dir, ignore_errors=True)

    build_cmd = [str(whizzler_bin), "build", "--codegen", codegen, "--release", "-j", str(per_crate_jobs)]
    if host_os == "Windows" and codegen != "whizzler-v2":
        build_cmd.append("--landing-pads")
    try:
        proc = subprocess.run(
            build_cmd,
            cwd=crate_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_secs,
        )
    except subprocess.TimeoutExpired:
        cleanup_if_needed(keep_on_err=True)
        return CrateResult(
            spec=spec,
            status="fail",
            reason=f"timeout ({timeout_secs}s)",
            elapsed=time.monotonic() - t0,
        )

    out = proc.stdout or ""
    fb = detect_fallback(out)
    if fb is not None:
        cleanup_if_needed(keep_on_err=True)
        return CrateResult(
            spec=spec,
            status="fallback",
            reason=fb[:200],
            elapsed=time.monotonic() - t0,
            log_tail=tail_lines(out),
        )

    if proc.returncode == 0:
        cleanup_if_needed(keep_on_err=False)
        return CrateResult(
            spec=spec,
            status="pass",
            reason="ok",
            elapsed=time.monotonic() - t0,
        )

    # Whizzler failed without triggering a fallback marker.
    # Verify against stock `cargo build --release` on the exact same crate to
    # distinguish genuinely host-incompatible crates from Whizzler bugs.
    stock_env = os.environ.copy()
    prepend_path(stock_env, toolchain_bin_dir)
    for k in list(stock_env.keys()):
        if (
            k.startswith("WHIZZLER_")
            or k.startswith("__WHIZZLER_")
            or k in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "WHIZZLERD_SOCK")
        ):
            stock_env.pop(k, None)
    stock_env["CARGO_TERM_COLOR"] = "never"
    stock_env["CARGO_TARGET_DIR"] = str(crate_dir / "target_stock")

    try:
        stock = subprocess.run(
            [
                "rustup",
                "run",
                toolchain,
                "cargo",
                "build",
                "--release",
                "-j",
                str(per_crate_jobs),
            ],
            cwd=crate_dir,
            env=stock_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_secs,
        )
    except subprocess.TimeoutExpired:
        cleanup_if_needed(keep_on_err=True)
        return CrateResult(
            spec=spec,
            status="fail",
            reason=f"whizzler failed (exit {proc.returncode}); stock cargo timed out",
            elapsed=time.monotonic() - t0,
            log_tail=tail_lines(out),
        )

    stock_out = stock.stdout or ""
    if stock.returncode != 0:
        skip_reason = classify_skip_reason(spec.name, stock_out, host_os)
        cleanup_if_needed(keep_on_err=False)
        return CrateResult(
            spec=spec,
            status="skip",
            reason=skip_reason,
            elapsed=time.monotonic() - t0,
        )

    # Stock cargo succeeded, but Whizzler failed -> genuine Whizzler failure!
    first_err = ""
    for line in out.splitlines():
        if line.lstrip().startswith("error"):
            first_err = line.strip()
            break
    cleanup_if_needed(keep_on_err=True)
    return CrateResult(
        spec=spec,
        status="fail",
        reason=first_err[:200] if first_err else f"whizzler exited {proc.returncode} (stock cargo passed)",
        elapsed=time.monotonic() - t0,
        log_tail=tail_lines(out),
    )


def format_summary_md(
    results: list[CrateResult],
    wall_secs: float,
    host_os: str,
    host_arch: str,
    toolchain: str,
) -> str:
    passed = [r for r in results if r.status == "pass"]
    fallbacks = [r for r in results if r.status == "fallback"]
    failed = [r for r in results if r.status == "fail"]
    skipped = [r for r in results if r.status == "skip"]
    host_compat = len(passed) + len(fallbacks) + len(failed)

    skip_counts = collections.Counter(r.reason for r in skipped)
    skip_breakdown = ", ".join(f"{k}: {v}" for k, v in skip_counts.most_common()) or "none"

    lines = [
        "# Whizzler Top-500 Crates Verification Summary",
        "",
        f"- **Host**: `{host_os}` / `{host_arch}`",
        f"- **Toolchain**: `{toolchain}`",
        f"- **Wall time**: `{wall_secs:.1f}s`",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Total crates checked | {len(results)} |",
        f"| Host-compatible | {host_compat} |",
        f"| Passed | {len(passed)} |",
        f"| Fallbacks | {len(fallbacks)} |",
        f"| Failed | {len(failed)} |",
        f"| Skipped | {len(skipped)} |",
        "",
        f"**Skipped breakdown**: {skip_breakdown}",
        "",
    ]

    if fallbacks:
        lines.append("## Fallbacks")
        lines.append("")
        lines.append("| Rank | Crate | Version | Reason |")
        lines.append("| ---: | --- | --- | --- |")
        for r in sorted(fallbacks, key=lambda x: x.spec.rank):
            reason = r.reason.replace("|", "\\|")
            lines.append(f"| {r.spec.rank} | `{r.spec.name}` | `{r.spec.version}` | {reason} |")
        lines.append("")

    if failed:
        lines.append("## Failures")
        lines.append("")
        lines.append("| Rank | Crate | Version | Reason |")
        lines.append("| ---: | --- | --- | --- |")
        for r in sorted(failed, key=lambda x: x.spec.rank):
            reason = r.reason.replace("|", "\\|")
            lines.append(f"| {r.spec.rank} | `{r.spec.name}` | `{r.spec.version}` | {reason} |")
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
        description="Build top-500 crates.io crates with Whizzler in zero-fallback mode."
    )
    parser.add_argument("--limit", type=int, default=500, help="Max crates to build (default: 500)")
    parser.add_argument("--filter", type=str, default="", help="Only build crates matching substring")
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, max(1, (os.cpu_count() or 4) // 2)),
        help="Concurrent crate builds (default: min(4, cpu_count/2))",
    )
    parser.add_argument("--workdir", type=Path, default=None, help="Working directory (default: temp dir)")
    parser.add_argument("--keep-workdir", action="store_true", help="Keep workdir after exit")
    parser.add_argument("--summary-md", type=Path, default=None, help="Write Markdown summary report")
    parser.add_argument(
        "--whizzler",
        type=Path,
        default=repo_root / "target" / "release" / f"whizzler{exe_suffix}",
        help="Path to whizzler CLI binary",
    )
    parser.add_argument(
        "--plugin",
        type=Path,
        default=repo_root / "v2" / "crates" / "wz-mir" / "target" / "release" / default_plugin,
        help="Path to rustc_codegen_whizzler_v2 shared library (.dylib, .so, or .dll)",
    )
    parser.add_argument(
        "--codegen",
        type=str,
        choices=["whizzler", "whizzler-v2"],
        default="",
        help="Codegen backend selector passed to whizzler (auto-detected from --plugin name if omitted)",
    )
    parser.add_argument(
        "--toolchain",
        type=str,
        default=DEFAULT_TOOLCHAIN,
        help=f"Rustup toolchain (default: {DEFAULT_TOOLCHAIN})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECS,
        help=f"Per-crate build timeout in seconds (default: {DEFAULT_TIMEOUT_SECS})",
    )
    parser.add_argument(
        "--refresh-list",
        action="store_true",
        help="Re-fetch tests/top500_crates.json from crates.io",
    )
    args = parser.parse_args()

    whizzler_bin = args.whizzler.resolve()
    plugin_path = args.plugin.resolve()
    codegen = args.codegen or ("whizzler-v2" if "whizzler_v2" in plugin_path.name else "whizzler")
    if not whizzler_bin.is_file():
        print(f"error: whizzler binary not found: {whizzler_bin}", file=sys.stderr)
        print(
            "hint: cargo build --release -p whizzler-conductor",
            file=sys.stderr,
        )
        return 1
    if not plugin_path.is_file():
        print(f"error: backend plugin not found: {plugin_path}", file=sys.stderr)
        print(
            f"hint: rustup run {args.toolchain} cargo build --manifest-path v2/crates/wz-mir/Cargo.toml --release",
            file=sys.stderr,
        )
        return 1

    manifest_path = script_dir / "top500_crates.json"
    crates = load_manifest(manifest_path, refresh=args.refresh_list)
    if args.filter:
        needle = args.filter.lower()
        crates = [c for c in crates if needle in c.name.lower()]
    if args.limit > 0:
        crates = crates[: args.limit]

    if not crates:
        print("error: no crates matched selection", file=sys.stderr)
        return 1

    created_temp = args.workdir is None
    if args.workdir is not None:
        workdir = args.workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="whizzler-top500-"))

    whizzler_home = workdir / "whizzler_home"
    whizzler_home.mkdir(parents=True, exist_ok=True)

    toolchain_bin_dir = resolve_toolchain_bin_dir(args.toolchain)
    jobs = max(1, args.jobs)
    per_crate_jobs = max(1, (os.cpu_count() or 4) // jobs)

    print(
        f"Running Whizzler Top-500 verification: {len(crates)} crates, "
        f"jobs={jobs} (per-crate -j {per_crate_jobs}), toolchain={args.toolchain}, "
        f"host={host_os}/{host_arch}",
        flush=True,
    )
    print(f"  whizzler:      {whizzler_bin}", flush=True)
    print(f"  plugin:        {plugin_path}", flush=True)
    print(f"  WHIZZLER_HOME: {whizzler_home}", flush=True)

    t_start = time.monotonic()
    results: list[CrateResult] = []
    lock = threading.Lock()
    done_count = 0
    total = len(crates)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [
                pool.submit(
                    build_one_crate,
                    spec,
                    workdir=workdir,
                    whizzler_home=whizzler_home,
                    whizzler_bin=whizzler_bin,
                    plugin_path=plugin_path,
                    codegen=codegen,
                    toolchain=args.toolchain,
                    toolchain_bin_dir=toolchain_bin_dir,
                    per_crate_jobs=per_crate_jobs,
                    timeout_secs=args.timeout,
                    keep_workdir=args.keep_workdir,
                    host_os=host_os,
                )
                for spec in crates
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                with lock:
                    done_count += 1
                    results.append(res)
                    tag = res.status.upper().ljust(8)
                    extra = f" ({res.reason}, {res.elapsed:.1f}s)" if res.status != "pass" else f" ({res.elapsed:.1f}s)"
                    print(
                        f"[{done_count:3d}/{total:3d}] {tag} #{res.spec.rank:03d} {res.spec.name}@{res.spec.version}{extra}",
                        flush=True,
                    )
                    if res.status in ("fallback", "fail") and res.log_tail:
                        print("    --- log tail ---", flush=True)
                        for ln in res.log_tail.splitlines()[-10:]:
                            print(f"    {ln}", flush=True)
                        print("    ----------------", flush=True)
    finally:
        # LLVM-only markers live in the depot's veto area (strict mode never writes one).
        veto_dir = whizzler_home / "depot" / "ed1" / "wz" / "veto"
        stray_markers = list(veto_dir.iterdir()) if veto_dir.is_dir() else []
        if created_temp and not args.keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)

    wall = time.monotonic() - t_start
    passed = [r for r in results if r.status == "pass"]
    fallbacks = [r for r in results if r.status == "fallback"]
    failed = [r for r in results if r.status == "fail"]
    skipped = [r for r in results if r.status == "skip"]
    host_compat = len(passed) + len(fallbacks) + len(failed)
    skip_counts = collections.Counter(r.reason for r in skipped)

    print("\n=== Top-500 Summary ===", flush=True)
    print(f"passed / host_compatible : {len(passed)} / {host_compat}", flush=True)
    print(f"fallbacks                : {len(fallbacks)}", flush=True)
    print(f"failed                   : {len(failed)}", flush=True)
    print(f"skipped                  : {len(skipped)} ({dict(skip_counts)})", flush=True)
    print(f"wall time                : {wall:.1f}s", flush=True)
    if stray_markers:
        print(f"ERROR: found {len(stray_markers)} unexpected LLVM-only markers in the depot (ed1/wz/veto)!", flush=True)

    if args.summary_md is not None:
        md = format_summary_md(results, wall, host_os, host_arch, args.toolchain)
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(md, encoding="utf-8")
        print(f"Wrote summary markdown to {args.summary_md}", flush=True)

    if fallbacks or failed or stray_markers:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
