"""Shared unprivileged hardware-counter and peak-RSS collector for Whizzler runtime benchmarks.

Provides:
- External subprocess capture (`measure_subprocess`) for whole-program harnesses:
  - macOS: `/usr/bin/time -l` (instructions retired, cycles elapsed, peak RSS, peak footprint)
    while stripping the trailing `time -l` block from captured stderr.
  - Linux: `os.wait4` for exact child `ru_maxrss` + opportunistic `perf stat -x,` for
    `instructions:u` and `cycles:u` (gracefully `None` when `perf` is unavailable/restricted).
  - Windows: Win32 `GetProcessMemoryInfo` (`PeakWorkingSetSize`) + `QueryProcessCycleTime`.
- Docker Linux musl wrapper builder (`build_docker_hw_wrapper`) so minimal `debian:bookworm-slim`
  containers capture exact `wait4` peak RSS and opportunistic `perf_event_open` counters with
  zero extra container packages.
- Shared aggregation (`summarize_hw_samples`, `attach_hw_vs_llvm`), TSV/CLI formatters, and
  key=value / TSV parsers for in-process `bench/hw_counters.rs` output.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

DEFAULT_HW_RUNS = 3

HW_TSV_HEADERS = ("instructions", "cycles", "ipc", "peak_rss_kb")

_MACOS_TIME_HEADER_RE = re.compile(
    r"^\s*\d+\.\d+\s+real\s+\d+\.\d+\s+user\s+\d+\.\d+\s+sys\s*$"
)
_MACOS_METRIC_PATTERNS = {
    "peak_rss_bytes": re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$"),
    "instructions": re.compile(r"^\s*(\d+)\s+instructions retired\s*$"),
    "cycles": re.compile(r"^\s*(\d+)\s+cycles elapsed\s*$"),
    "peak_footprint_bytes": re.compile(r"^\s*(\d+)\s+peak memory footprint\s*$"),
}
_MACOS_KNOWN_LINE_RE = re.compile(
    r"^\s*\d+\s+(?:"
    r"maximum resident set size|average shared memory size|average unshared data size|"
    r"average unshared stack size|page reclaims|page faults|swaps|"
    r"block input operations|block output operations|messages sent|messages received|"
    r"signals received|voluntary context switches|involuntary context switches|"
    r"instructions retired|cycles elapsed|peak memory footprint"
    r")\s*$"
)

_LINUX_PERF_OK: bool | None = None


@dataclass(frozen=True)
class HwSample:
    """One runtime hardware-counter and memory sample."""

    instructions: int | None = None
    cycles: int | None = None
    peak_rss_bytes: int | None = None
    peak_footprint_bytes: int | None = None
    elapsed_ns: int | None = None
    source: str = "unavailable"


@dataclass(frozen=True)
class SubprocessOutcome:
    """Result of running a subprocess under external hardware measurement."""

    returncode: int
    stdout: bytes
    stderr: bytes
    hw: HwSample


def parse_macos_time_l(stderr_bytes: bytes) -> tuple[bytes, HwSample]:
    """Parse `/usr/bin/time -l` metrics from stderr and return `(clean_stderr, HwSample)`."""
    text = stderr_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n")
    lines = text.splitlines(keepends=True)

    # Locate the last `<real> real <user> user <sys> sys` block written by `/usr/bin/time -l`.
    header_idx: int | None = None
    for idx in range(len(lines) - 1, -1, -1):
        if _MACOS_TIME_HEADER_RE.match(lines[idx]):
            header_idx = idx
            break

    if header_idx is None:
        return stderr_bytes, HwSample(source="macos_time_l_missing")

    tail = lines[header_idx + 1 :]
    if tail and not all(_MACOS_KNOWN_LINE_RE.match(ln) or not ln.strip() for ln in tail):
        # Trailing non-time output appeared after header; still parse matching lines safely.
        pass

    found: dict[str, int | None] = {
        "instructions": None,
        "cycles": None,
        "peak_rss_bytes": None,
        "peak_footprint_bytes": None,
    }
    for ln in tail:
        for key, pat in _MACOS_METRIC_PATTERNS.items():
            m = pat.match(ln)
            if m:
                found[key] = int(m.group(1))
                break

    clean_stderr = "".join(lines[:header_idx]).encode("utf-8")
    return clean_stderr, HwSample(
        instructions=found["instructions"],
        cycles=found["cycles"],
        peak_rss_bytes=found["peak_rss_bytes"],
        peak_footprint_bytes=found["peak_footprint_bytes"],
        source="macos_time_l",
    )


def parse_linux_perf_csv(text: str) -> tuple[int | None, int | None]:
    """Parse `perf stat -x, -e instructions:u,cycles:u` output into `(instructions, cycles)`."""
    insns: int | None = None
    cycles: int | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 3:
            continue
        val_s, event = cols[0], cols[2].lower()
        if not val_s or val_s.startswith("<"):
            continue
        try:
            val = int(round(float(val_s)))
        except ValueError:
            continue
        if "instruction" in event:
            insns = val
        elif "cycle" in event:
            cycles = val
    return insns, cycles


def parse_kv_metrics(text: str, default_source: str = "kv") -> HwSample:
    """Parse `instructions=<n|-> cycles=<n|-> peak_rss_bytes=<n|-> [source=<s>]` text."""
    kv: dict[str, str] = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k.strip()] = v.strip()

    def _opt_int(key: str) -> int | None:
        raw = kv.get(key)
        if not raw or raw in ("-", "none", "null", "None"):
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    return HwSample(
        instructions=_opt_int("instructions"),
        cycles=_opt_int("cycles"),
        peak_rss_bytes=_opt_int("peak_rss_bytes"),
        peak_footprint_bytes=_opt_int("peak_footprint_bytes"),
        elapsed_ns=_opt_int("elapsed_ns"),
        source=kv.get("source", default_source),
    )


def parse_opt_int_field(raw: str) -> int | None:
    """Parse an integer or `-` sentinel from TSV/whitespace harness output."""
    tok = raw.strip()
    if not tok or tok in ("-", "none", "null", "None"):
        return None
    val = int(tok)
    if val < 0:
        raise ValueError(f"negative hardware counter value: {raw!r}")
    return val


def _linux_perf_available() -> bool:
    global _LINUX_PERF_OK
    if _LINUX_PERF_OK is not None:
        return _LINUX_PERF_OK
    if not sys.platform.startswith("linux") or not shutil.which("perf"):
        _LINUX_PERF_OK = False
        return False
    try:
        proc = subprocess.run(
            ["perf", "stat", "-x,", "-e", "instructions:u,cycles:u", "--", "/bin/true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        insns, cycles = parse_linux_perf_csv(proc.stderr)
        _LINUX_PERF_OK = proc.returncode == 0 and (insns is not None or cycles is not None)
    except (OSError, subprocess.SubprocessError):
        _LINUX_PERF_OK = False
    return _LINUX_PERF_OK


@lru_cache(maxsize=1)
def callgrind_available() -> bool:
    if not sys.platform.startswith("linux") or not shutil.which("valgrind"):
        return False
    try:
        probe = subprocess.run(
            ["valgrind", "--tool=callgrind", "--version"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        )
        return probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def add_hw_options(parser):
    parser.add_argument("--hw-backend", choices=("auto", "native", "callgrind"), default="native")
    parser.add_argument("--hw-agg", choices=("median", "min"), default="median")
    parser.add_argument("--hw-warmup", type=int, default=0, help="Discard this many counter passes")
    parser.add_argument("--hw-repeats", type=int, default=0, help="Inner counter repeats (0 uses backend default)")


def resolve_hw_backend(backend: str) -> str:
    if backend != "auto":
        return backend
    if sys.platform.startswith("linux") and not _linux_perf_available() and callgrind_available():
        return "callgrind"
    return "native"


def hw_meta(args, repeats, whizzler_rows):
    rows = list(whizzler_rows)
    counts = [row.get("hw_instructions") for row in rows]
    return {
        "backend": args.hw_backend, "agg": args.hw_agg, "warmup": args.hw_warmup,
        "repeats": repeats,
        "source": next((r["hw_source"] for r in rows if r.get("hw_source")), "unavailable"),
        "instructions_supported": bool(rows) and all(
            type(n) in (int, float) and math.isfinite(n) and n > 0 for n in counts
        ),
    }


def parse_callgrind_ir(text: str) -> int:
    """Read the Ir column of a single Callgrind profile."""
    fields = {}
    for line in text.splitlines():
        key, sep, value = line.strip().partition(":")
        if sep and key in ("events", "summary"):
            if key in fields:
                raise ValueError(f"duplicate Callgrind {key}")
            fields[key] = value.split()
            if len(fields) == 2:
                break
    events = fields.get("events", [])
    values = fields.get("summary", [])
    if events.count("Ir") != 1:
        raise ValueError("missing or malformed Callgrind events: expected one Ir column")
    if len(values) != len(events) or not all(v.isdecimal() for v in values):
        raise ValueError(f"missing or malformed Callgrind summary: {values}")
    ir = int(values[events.index("Ir")])
    if ir <= 0:
        raise ValueError("Callgrind Ir must be positive, check the collection symbol")
    return ir


# Rust v0 root crate (optional disambiguator) and legacy main::main.
RUST_MAIN = r"^_{1,2}(?:RNvC(?:s[0-9A-Za-z]*_)?4main4main|ZN4main4main17h[0-9a-f]+E)(?:\.llvm\.[0-9A-Fa-f]+)?$"


def resolve_elf_symbol(binary: Path, pattern: str) -> str:
    regex = re.compile(pattern)
    for flags in (["-P"], []):
        proc = subprocess.run(
            ["nm", "--defined-only", *flags, str(binary)], capture_output=True, text=True, timeout=30,
        )
        if proc.returncode == 0:
            break
    else:
        raise ValueError(f"nm failed for {binary}: {proc.stderr[-1000:]}")
    matches = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            symbol = parts[0] if flags else parts[-1]
            if regex.search(symbol):
                matches.add(symbol)
    if len(matches) == 1:
        return matches.pop()
    mains = sorted((s for s in matches if re.fullmatch(RUST_MAIN, s)), key=len)
    if mains and (len(mains) == 1 or len(mains[0]) < len(mains[1])):
        return mains[0]
    raise ValueError(f"{binary}: {len(matches)} symbols matching {pattern!r}: {sorted(matches)[:5]}")


def measure_callgrind(
    cmd: list[str],
    *,
    toggle_collect: str | None = None,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 300.0,
    capture_stdout: bool = True,
    check: bool = True,
) -> SubprocessOutcome:
    with tempfile.NamedTemporaryFile(prefix="wz-callgrind-", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        options = [
            "valgrind", "--tool=callgrind", "--cache-sim=no", "--branch-sim=no",
            "--collect-jumps=no", "--dump-instr=no", "--demangle=no",
            f"--callgrind-out-file={path}",
        ]
        if toggle_collect is not None:
            options.extend(["--collect-atstart=no", f"--toggle-collect={toggle_collect}"])
        start = time.perf_counter_ns()
        proc = subprocess.run(
            [*options, *cmd], cwd=cwd, env=env, timeout=timeout,
            stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        elapsed = time.perf_counter_ns() - start
        stderr = proc.stderr or b""
        if check and proc.returncode:
            tail = stderr.decode(errors="replace")[-2000:]
            raise RuntimeError(f"Callgrind {cmd} exited {proc.returncode}:\n{tail}")
        ir = parse_callgrind_ir(path.read_text(encoding="utf-8", errors="replace"))
        sample = HwSample(instructions=ir, elapsed_ns=elapsed, source="callgrind")
        return SubprocessOutcome(proc.returncode, proc.stdout or b"", stderr, sample)
    finally:
        path.unlink(missing_ok=True)


def _wait4_subprocess(
    cmd: list[str],
    *,
    cwd: Path | str | None,
    env: dict[str, str] | None,
    input_bytes: bytes | None,
    timeout: float,
    capture_stdout: bool,
) -> tuple[int, bytes, bytes, int | None, int]:
    """Run a POSIX subprocess and capture exact child `ru_maxrss` bytes via `os.wait4`."""
    t0 = time.perf_counter_ns()
    with (
        tempfile.TemporaryFile() as out_f,
        tempfile.TemporaryFile() as err_f,
        tempfile.TemporaryFile() as in_f,
    ):
        stdin_arg = None
        if input_bytes is not None:
            in_f.write(input_bytes)
            in_f.flush()
            in_f.seek(0)
            stdin_arg = in_f
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=stdin_arg,
            stdout=out_f if capture_stdout else subprocess.DEVNULL,
            stderr=err_f,
        )
        deadline = time.perf_counter() + timeout
        rusage = None
        status = 0
        while True:
            pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
            if pid == proc.pid:
                break
            if time.perf_counter() > deadline:
                proc.kill()
                os.wait4(proc.pid, 0)
                raise subprocess.TimeoutExpired(cmd, timeout)
            time.sleep(0.002)
        elapsed_ns = time.perf_counter_ns() - t0
        if os.WIFEXITED(status):
            rc = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            rc = -os.WTERMSIG(status)
        else:
            rc = 1
        maxrss_bytes: int | None = None
        if rusage is not None and rusage.ru_maxrss > 0:
            maxrss_bytes = (
                int(rusage.ru_maxrss)
                if sys.platform == "darwin"
                else int(rusage.ru_maxrss) * 1024
            )
        out_bytes = b""
        if capture_stdout:
            out_f.seek(0)
            out_bytes = out_f.read()
        err_f.seek(0)
        err_bytes = err_f.read()
        return rc, out_bytes, err_bytes, maxrss_bytes, elapsed_ns


def _measure_windows(
    cmd: list[str],
    *,
    cwd: Path | str | None,
    env: dict[str, str] | None,
    input_bytes: bytes | None,
    timeout: float,
    capture_stdout: bool,
) -> SubprocessOutcome:
    """Measure peak working set and CPU cycles on Windows via Win32 APIs."""
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    t0 = time.perf_counter_ns()
    with (
        tempfile.TemporaryFile() as out_f,
        tempfile.TemporaryFile() as err_f,
        tempfile.TemporaryFile() as in_f,
    ):
        stdin_arg = None
        if input_bytes is not None:
            in_f.write(input_bytes)
            in_f.flush()
            in_f.seek(0)
            stdin_arg = in_f
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=stdin_arg,
            stdout=out_f if capture_stdout else subprocess.DEVNULL,
            stderr=err_f,
        )
        handle = int(proc._handle)  # type: ignore[attr-defined]
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        wait_ms = max(1, int(timeout * 1000))
        res = k32.WaitForSingleObject(wintypes.HANDLE(handle), wintypes.DWORD(wait_ms))
        if res == 0x00000102:  # WAIT_TIMEOUT
            proc.kill()
            proc.wait()
            raise subprocess.TimeoutExpired(cmd, timeout)
        elapsed_ns = time.perf_counter_ns() - t0

        peak_rss: int | None = None
        cycles: int | None = None
        try:
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if k32.K32GetProcessMemoryInfo(wintypes.HANDLE(handle), ctypes.byref(pmc), pmc.cb):
                peak_rss = int(pmc.PeakWorkingSetSize)
            cyc = ctypes.c_ulonglong(0)
            if k32.QueryProcessCycleTime(wintypes.HANDLE(handle), ctypes.byref(cyc)):
                cycles = int(cyc.value)
        except (AttributeError, OSError):
            pass

        rc = proc.wait()
        out_bytes = b""
        if capture_stdout:
            out_f.seek(0)
            out_bytes = out_f.read()
        err_f.seek(0)
        err_bytes = err_f.read()
        return SubprocessOutcome(
            returncode=rc,
            stdout=out_bytes,
            stderr=err_bytes,
            hw=HwSample(
                instructions=None,
                cycles=cycles,
                peak_rss_bytes=peak_rss,
                elapsed_ns=elapsed_ns,
                source="win32_psapi",
            ),
        )


def measure_subprocess(
    cmd: list[str],
    *,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    input_bytes: bytes | None = None,
    timeout: float = 180.0,
    capture_stdout: bool = True,
    check: bool = True,
) -> SubprocessOutcome:
    """Run `cmd` once externally and capture retired instructions, cycles, and peak RSS."""
    str_cmd = [str(c) for c in cmd]
    if sys.platform == "darwin" and Path("/usr/bin/time").is_file():
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            ["/usr/bin/time", "-l", *str_cmd],
            cwd=cwd,
            env=env,
            input=input_bytes,
            stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        elapsed_ns = time.perf_counter_ns() - t0
        clean_err, parsed = parse_macos_time_l(proc.stderr or b"")
        hw = HwSample(
            instructions=parsed.instructions,
            cycles=parsed.cycles,
            peak_rss_bytes=parsed.peak_rss_bytes,
            peak_footprint_bytes=parsed.peak_footprint_bytes,
            elapsed_ns=elapsed_ns,
            source=parsed.source,
        )
        outcome = SubprocessOutcome(
            returncode=proc.returncode,
            stdout=proc.stdout if capture_stdout and proc.stdout is not None else b"",
            stderr=clean_err,
            hw=hw,
        )
    elif sys.platform.startswith("linux") and hasattr(os, "wait4"):
        rc, out_b, err_b, rss_b, elapsed_ns = _wait4_subprocess(
            str_cmd,
            cwd=cwd,
            env=env,
            input_bytes=input_bytes,
            timeout=timeout,
            capture_stdout=capture_stdout,
        )
        insns: int | None = None
        cycles: int | None = None
        source = "linux_wait4"
        if rc == 0 and _linux_perf_available():
            with tempfile.NamedTemporaryFile(prefix="wz-perf-", suffix=".csv", delete=False) as tf:
                perf_path = Path(tf.name)
            try:
                p_res = subprocess.run(
                    [
                        "perf",
                        "stat",
                        "-x,",
                        "-e",
                        "instructions:u,cycles:u",
                        "-o",
                        str(perf_path),
                        "--",
                        *str_cmd,
                    ],
                    cwd=cwd,
                    env=env,
                    input=input_bytes,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout,
                )
                if p_res.returncode == 0 and perf_path.is_file():
                    insns, cycles = parse_linux_perf_csv(
                        perf_path.read_text(encoding="utf-8", errors="replace")
                    )
                    if insns is not None or cycles is not None:
                        source = "linux_perf_wait4"
            except (OSError, subprocess.SubprocessError):
                pass
            finally:
                perf_path.unlink(missing_ok=True)
        outcome = SubprocessOutcome(
            returncode=rc,
            stdout=out_b,
            stderr=err_b,
            hw=HwSample(
                instructions=insns,
                cycles=cycles,
                peak_rss_bytes=rss_b,
                elapsed_ns=elapsed_ns,
                source=source,
            ),
        )
    elif sys.platform == "win32":
        outcome = _measure_windows(
            str_cmd,
            cwd=cwd,
            env=env,
            input_bytes=input_bytes,
            timeout=timeout,
            capture_stdout=capture_stdout,
        )
    else:
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            str_cmd,
            cwd=cwd,
            env=env,
            input=input_bytes,
            stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        elapsed_ns = time.perf_counter_ns() - t0
        outcome = SubprocessOutcome(
            returncode=proc.returncode,
            stdout=proc.stdout if capture_stdout and proc.stdout is not None else b"",
            stderr=proc.stderr or b"",
            hw=HwSample(elapsed_ns=elapsed_ns, source="unavailable"),
        )

    if check and outcome.returncode != 0:
        err_tail = outcome.stderr.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"Command {str_cmd} exited {outcome.returncode}:\n{err_tail}")
    return outcome


def summarize_hw_samples(
    samples: list[HwSample],
    *,
    divisor: float = 1.0,
    agg: str = "median",
) -> dict[str, Any]:
    """Aggregate additive counters by median or minimum, keeping median peak RSS.

    `divisor` normalizes additive counters (`instructions`, `cycles`) per call or per seed.
    `peak_rss_bytes` / `peak_rss_kb` is a memory watermark and is never divided by `divisor`.
    """
    if agg not in ("median", "min"):
        raise ValueError(f"invalid hardware aggregation: {agg!r}")
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}")
    insns_vals = [s.instructions for s in samples if s.instructions is not None]
    cycles_vals = [s.cycles for s in samples if s.cycles is not None]
    rss_vals = [s.peak_rss_bytes for s in samples if s.peak_rss_bytes is not None]
    sources = [s.source for s in samples if s.source]

    aggregate = min if agg == "min" else statistics.median
    insns = aggregate(insns_vals) if insns_vals else None
    cycles = aggregate(cycles_vals) if cycles_vals else None
    med_rss_raw = statistics.median(rss_vals) if rss_vals else None

    def normalize(value):
        if value is None:
            return None
        return int(round(value)) if divisor == 1.0 else round(value / divisor, 1)

    hw_insns = normalize(insns)
    hw_cycles = normalize(cycles)
    hw_ipc = round(insns / cycles, 3) if insns is not None and cycles and cycles > 0 else None
    peak_rss_bytes = int(round(med_rss_raw)) if med_rss_raw is not None else None
    peak_rss_kb = round(med_rss_raw / 1024.0, 1) if med_rss_raw is not None else None

    return {
        "hw_instructions": hw_insns,
        "hw_cycles": hw_cycles,
        "hw_ipc": hw_ipc,
        "peak_rss_kb": peak_rss_kb,
        "peak_rss_bytes": peak_rss_bytes,
        "hw_source": sources[-1] if sources else "unavailable",
        "hw_agg": agg,
        "hw_runs": len(samples),
    }


def attach_hw_vs_llvm(
    contenders: dict[str, dict[str, Any]],
    baseline_key: str = "cargo_llvm",
) -> None:
    """Attach additive instruction/cycle/RSS ratio fields relative to `baseline_key`."""
    base = contenders.get(baseline_key)
    if not base or base.get("status", "ok") != "ok":
        return
    base_insns = base.get("hw_instructions")
    base_cycles = base.get("hw_cycles")
    base_rss = base.get("peak_rss_kb")
    for entry in contenders.values():
        if entry.get("status", "ok") != "ok":
            continue
        ci = entry.get("hw_instructions")
        if isinstance(ci, (int, float)) and isinstance(base_insns, (int, float)) and base_insns > 0:
            entry["hw_insns_vs_llvm"] = round(ci / base_insns, 3)
        cc = entry.get("hw_cycles")
        if isinstance(cc, (int, float)) and isinstance(base_cycles, (int, float)) and base_cycles > 0:
            entry["hw_cycles_vs_llvm"] = round(cc / base_cycles, 3)
        cr = entry.get("peak_rss_kb")
        if isinstance(cr, (int, float)) and isinstance(base_rss, (int, float)) and base_rss > 0:
            entry["peak_rss_vs_llvm"] = round(cr / base_rss, 3)


def compare_hw_runs(engines, measure, expected, *, runs, warmup, repeats, agg, scope):
    """Rotate engines, checking every pass, including discarded warmups."""
    order = list(engines)
    samples = {engine: [] for engine in order}
    for trial in range(-warmup, runs):
        if trial == 0:
            order = list(engines)
        for engine in order:
            checksum, sample = measure(engine)
            if expected is None:
                expected = checksum
            if checksum != expected:
                raise ValueError(f"{engine} counter pass {trial}: got {checksum}, expected {expected}")
            if trial >= 0:
                samples[engine].append(sample)
        order = order[1:] + order[:1]
    summary = {}
    for engine, values in samples.items():
        metrics = summarize_hw_samples(values, divisor=float(repeats), agg=agg)
        metrics.update(hw_scope=scope, hw_repeats=repeats)
        summary[engine] = metrics
    if "llvm" in summary:
        attach_hw_vs_llvm(summary, baseline_key="llvm")
    return summary


def format_count_compact(val: int | float | None) -> str:
    """Format an instruction or cycle count concisely (e.g. `142.3M`, `84.2K`, `512`)."""
    if val is None:
        return "-"
    av = abs(val)
    if av >= 1e9:
        return f"{val / 1e9:.2f}B"
    if av >= 1e6:
        return f"{val / 1e6:.2f}M"
    if av >= 1e3:
        return f"{val / 1e3:.1f}K"
    return f"{int(val)}" if isinstance(val, int) or float(val).is_integer() else f"{val:.1f}"


def format_rss_compact(peak_rss_kb: float | None) -> str:
    """Format peak RSS in KB/MB cleanly for CLI tables."""
    if peak_rss_kb is None:
        return "-"
    if peak_rss_kb >= 1024.0:
        return f"{peak_rss_kb / 1024.0:.1f}MB"
    return f"{peak_rss_kb:.0f}KB"


def format_hw_inline(metrics: dict[str, Any]) -> str:
    """Render a compact one-line CLI suffix for hardware metrics."""
    insns = format_count_compact(metrics.get("hw_instructions"))
    cycles = format_count_compact(metrics.get("hw_cycles"))
    ipc_v = metrics.get("hw_ipc")
    ipc = f"{ipc_v:.2f}" if isinstance(ipc_v, (int, float)) else "-"
    rss = format_rss_compact(metrics.get("peak_rss_kb"))
    return f"insns={insns} cyc={cycles} ipc={ipc} rss={rss}"


def hw_tsv_cells(entry: dict[str, Any]) -> list[str]:
    """Format the 4 additive TSV columns (`instructions`, `cycles`, `ipc`, `peak_rss_kb`)."""
    insns = entry.get("hw_instructions")
    cycles = entry.get("hw_cycles")
    ipc = entry.get("hw_ipc")
    rss = entry.get("peak_rss_kb")
    return [
        str(int(round(insns))) if isinstance(insns, (int, float)) else "-",
        str(int(round(cycles))) if isinstance(cycles, (int, float)) else "-",
        f"{ipc:.3f}" if isinstance(ipc, (int, float)) else "-",
        f"{rss:.1f}" if isinstance(rss, (int, float)) else "-",
    ]


# Zero-dependency Linux musl wrapper compiled on demand for Docker `linux/amd64` containers.
# Usage: _wz_hw_wrap <metrics_out_path> -- <program> [args...]
DOCKER_HW_WRAPPER_RS = r"""
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;

#[repr(C)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i64,
}

#[repr(C)]
struct Rusage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    ru_maxrss: i64,
    ru_rest: [i64; 13],
}

#[repr(C)]
struct PerfEventAttr {
    ty: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
    config1: u64,
    config2: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    sample_max_stack: u16,
    reserved_2: u16,
    aux_sample_size: u32,
    reserved_3: u32,
    sig_data: u64,
    config3: u64,
}

#[cfg(target_arch = "x86_64")]
const SYS_PERF_EVENT_OPEN: i64 = 298;
#[cfg(target_arch = "aarch64")]
const SYS_PERF_EVENT_OPEN: i64 = 241;

unsafe extern "C" {
    fn pipe(fds: *mut i32) -> i32;
    fn fork() -> i32;
    fn read(fd: i32, buf: *mut u8, count: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn execvp(file: *const core::ffi::c_char, argv: *const *const core::ffi::c_char) -> i32;
    fn _exit(status: i32) -> !;
    fn wait4(pid: i32, status: *mut i32, options: i32, rusage: *mut Rusage) -> i32;
    fn syscall(num: i64, ...) -> i64;
}

fn open_perf(pid: i32, config: u64) -> Option<i32> {
    let mut attr: PerfEventAttr = unsafe { std::mem::zeroed() };
    attr.ty = 0; // PERF_TYPE_HARDWARE
    attr.size = std::mem::size_of::<PerfEventAttr>() as u32;
    attr.config = config;
    // disabled (0) | inherit (1) | exclude_kernel (5) | exclude_hv (6) | enable_on_exec (14)
    attr.flags = (1 << 0) | (1 << 1) | (1 << 5) | (1 << 6) | (1 << 14);
    let fd = unsafe {
        syscall(
            SYS_PERF_EVENT_OPEN,
            &attr as *const PerfEventAttr,
            pid as i64,
            -1i64,
            -1i64,
            0u64,
        )
    };
    if fd >= 0 { Some(fd as i32) } else { None }
}

fn read_perf(fd: Option<i32>) -> Option<u64> {
    let fd = fd?;
    let mut val: u64 = 0;
    let n = unsafe { read(fd, (&mut val as *mut u64).cast::<u8>(), 8) };
    unsafe { close(fd) };
    if n == 8 { Some(val) } else { None }
}

fn main() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if args.len() < 3 || args[1] != "--" {
        eprintln!("usage: _wz_hw_wrap <metrics_out> -- <cmd> [args...]");
        std::process::exit(2);
    }
    let out_path = &args[0];
    let c_args: Vec<CString> = args[2..]
        .iter()
        .map(|a| CString::new(a.as_bytes()).expect("nul in arg"))
        .collect();
    let mut ptrs: Vec<*const core::ffi::c_char> = c_args.iter().map(|c| c.as_ptr()).collect();
    ptrs.push(std::ptr::null());

    let mut fds = [0i32; 2];
    if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
        std::process::exit(126);
    }
    let pid = unsafe { fork() };
    if pid < 0 {
        std::process::exit(126);
    }
    if pid == 0 {
        unsafe {
            close(fds[1]);
            let mut b = 0u8;
            let _ = read(fds[0], &mut b, 1);
            close(fds[0]);
            execvp(ptrs[0], ptrs.as_ptr());
            _exit(127);
        }
    }

    unsafe { close(fds[0]) };
    let fd_insns = open_perf(pid, 1); // PERF_COUNT_HW_INSTRUCTIONS
    let fd_cycles = open_perf(pid, 0); // PERF_COUNT_HW_CPU_CYCLES
    unsafe { close(fds[1]) }; // Unblock child execvp

    let mut status: i32 = 0;
    let mut ru: Rusage = unsafe { std::mem::zeroed() };
    let waited = unsafe { wait4(pid, &mut status, 0, &mut ru) };
    let insns = read_perf(fd_insns);
    let cycles = read_perf(fd_cycles);
    let rss_bytes = if waited == pid && ru.ru_maxrss > 0 {
        Some((ru.ru_maxrss as u64).saturating_mul(1024))
    } else {
        None
    };
    let source = if insns.is_some() || cycles.is_some() {
        "linux_docker_perf_wait4"
    } else {
        "linux_docker_wait4"
    };
    let fmt = |v: Option<u64>| v.map_or_else(|| "-".to_string(), |n| n.to_string());
    let line = format!(
        "instructions={} cycles={} peak_rss_bytes={} source={}\n",
        fmt(insns),
        fmt(cycles),
        fmt(rss_bytes),
        source
    );
    let _ = std::fs::write(out_path, line);
    let code = if (status & 0x7f) == 0 {
        (status >> 8) & 0xff
    } else {
        128 + (status & 0x7f)
    };
    std::process::exit(code);
}
"""


def build_docker_hw_wrapper(
    out_path: Path,
    target: str,
    env: dict[str, str],
) -> Path | None:
    """Compile the tiny static musl wrapper binary for Docker Linux containers, or None on failure."""
    src_path = out_path.with_suffix(".rs")
    src_path.write_text(DOCKER_HW_WRAPPER_RS, encoding="utf-8")
    rustc = shutil.which("rustc", path=env.get("PATH"))
    if not rustc:
        return None
    cmd = [
        rustc,
        "--edition=2024",
        "-C",
        "opt-level=2",
        "--target",
        target,
        "-C",
        "linker=rust-lld",
        "-C",
        "linker-flavor=ld.lld",
        str(src_path),
        "-o",
        str(out_path),
    ]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not out_path.is_file():
        return None
    out_path.chmod(0o755)
    return out_path
