#!/usr/bin/env python3
"""Rotate all cold debug build orders with fresh Cargo state and compiler homes."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import hashlib
import itertools
import json
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import multi_tool as track

RG_COMMIT = "669cb4c755db20b26c3af3d923c042ae224c7496"


@contextlib.contextmanager
def trial_directory():
    root = Path(tempfile.mkdtemp(prefix="wc-", dir="/tmp")).resolve()
    try:
        yield root
    finally:
        # A successful command may still have a cache publisher finishing.
        # Keep default build behavior and allow it to settle outside the timer.
        for attempt in range(6):
            time.sleep(0.15 * (attempt + 1))
            try:
                shutil.rmtree(root)
                break
            except OSError as error:
                if attempt == 5 or error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise


def timeline(rows):
    """Match phases to compiler invocations by tag. Concurrent units overlap."""
    starts = [int(r[1]) for r in rows if r[0] == "build"]
    if len(starts) != 1:
        raise RuntimeError("expected a single recorded cold build")
    phases = {(r[5], r[2]): (int(r[3]), int(r[4]))
              for r in rows if r[0] == "phase" and len(r) >= 6}
    units = []
    for r in rows:
        if r[0] != "unit":
            continue
        if r[6] != "miss":
            raise RuntimeError(f"unexpected depot hit for {r[1]}")
        start, end = int(r[4]), int(r[5])
        backend = phases.get((r[9], "backend"))
        link = phases.get((r[9], "link"))
        unit = dict(crate=r[1], start_ms=(start - starts[0]) / 1000,
                    end_ms=(end - starts[0]) / 1000)
        if backend:
            unit.update(pre_backend_ms=(backend[0] - start) / 1000,
                        backend_ms=(backend[1] - backend[0]) / 1000)
        if link:
            unit["link_ms"] = (link[1] - link[0]) / 1000
        units.append(unit)
    if not any(u["crate"] == "rg" and "link_ms" in u for u in units):
        raise RuntimeError("missing ripgrep compiler and linker timings")
    return sorted(units, key=lambda u: u["start_ms"])


def verify(binary, work, env):
    def run(*args, data=b""):
        return subprocess.check_output([binary, "--no-config", *args], input=data, cwd=work, env=env)

    if not run("--version").startswith(b"ripgrep 16.0.0"):
        raise RuntimeError("wrong ripgrep version")
    if run("-n", "^wz-hit$", data=b"ignore\nwz-hit\nwz-hitx\n") != b"2:wz-hit\n":
        raise RuntimeError("incorrect anchored search")
    if run("-o", r"\p{Greek}+", data="plain\n123Δοκιμή!\n".encode()) != "Δοκιμή\n".encode():
        raise RuntimeError("incorrect Unicode match")
    if run("-H", "-g", "*.txt", "--sort", "path", "wz-hit", "probe") != b"probe/a.txt:wz-hit\n":
        raise RuntimeError("incorrect directory filter")


def check_transition(cmd, work, env, binary):
    """Verify the first edit after a cold build updates the same target."""
    main = work / "crates/core/main.rs"
    original = main.read_text()
    anchor = "fn main() -> ExitCode {"
    marker = "wz-cold-transition-verified"
    if original.count(anchor) != 1 or marker.encode() in binary.read_bytes():
        raise RuntimeError("invalid transition fixture")
    main.write_text(original.replace(anchor, anchor + f'\n    std::hint::black_box("{marker}");'))
    # Keep diagnostic traces limited to the original cold build.
    plain_env = dict(env)
    plain_env.pop("WHIZZLER_TIMINGS_LOG", None)
    proc = subprocess.run(cmd, cwd=work, env=plain_env, capture_output=True, text=True)
    if proc.returncode or track.count_llvm_fallbacks(proc.stdout + proc.stderr):
        raise RuntimeError(f"first rebuild failed after cold build\n{proc.stderr[-2000:]}")
    if marker.encode() not in binary.read_bytes():
        raise RuntimeError("stale executable after first edit")
    verify(binary, work, plain_env)


def measure(label, src, base, bins, brr, jobs, trace):
    with trial_directory() as iso:
        work = iso / "src"
        shutil.copytree(src, work, ignore=shutil.ignore_patterns(".git", "target"))
        (work / "probe").mkdir()
        for name in ["a.txt", "b.log"]:
            (work / "probe" / name).write_bytes(b"wz-hit\n")
        engine = "cargo" if label == "brr" else "whizzler"
        if engine == "whizzler":
            # Some Linux shells use umask 002. Kit deployment requires a private home.
            (iso / "whizzler-home").mkdir(mode=0o700)
        extra = {} if label == "brr" else {"WHIZZLER_STRICT": "1"}
        if trace and label != "brr":
            extra["WHIZZLER_TIMINGS_LOG"] = str(trace)
        session = track.create_tool_session(engine, iso, base, extra, bins, "matched", jobs, work)
        try:
            if label == "brr":
                session.invoke_prefix = [str(brr)]
            args = ["--locked", "-p", "ripgrep", "--bin", "rg"]
            target = iso / "target"
            cmd, env = session.build_command("build", args, target_dir=target)
            start = time.perf_counter()
            proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
            elapsed = time.perf_counter() - start
            log = proc.stdout + proc.stderr
            if proc.returncode or (engine == "whizzler" and track.count_llvm_fallbacks(log)):
                raise RuntimeError(f"{label} failed or fell back to LLVM\n{log[-3000:]}")
            binary = target / "debug" / "rg"
            verify(binary, work, env)
            row = dict(tool=label, wall_s=elapsed, binary_bytes=binary.stat().st_size)
            if trace and engine == "whizzler":
                rows = [s.split("\t") for s in trace.read_text().splitlines()]
                for phase in ("cold-metadata", "cold-wide"):
                    row[phase] = [r[1] for r in rows if r[0] == "phase" and r[2] == phase]
                if bool(row["cold-metadata"] or row["cold-wide"]) != (label == "whizzler"):
                    raise RuntimeError(f"unexpected cold dependency routing for {label}")
                row["units"] = timeline(rows)
                for r in rows:
                    if r[:3] == ["phase", "whizzler-frontend", "plan"]:
                        row["plan_ms"] = (int(r[4]) - int(r[3])) / 1000
                if label == "whizzler":
                    check_transition(cmd, work, env, binary)
                    row["ordinary_edit_verified"] = True
            return row
        finally:
            session.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Clean git checkout of ripgrep 16.0.0")
    parser.add_argument("--baseline-cli", type=Path, help="Earlier Whizzler driver to compare with the same backend")
    parser.add_argument("--brr", type=Path, help="Path to BRR launcher")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--cycles", type=int, default=1, help="Each cycle covers every tool order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", action="store_true", help="Diagnostic runs only, write per-build TSVs")
    args = parser.parse_args()
    if min(args.jobs, args.cycles) < 1:
        parser.error("jobs and cycles must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tc = track.detect_toolchain()
    env = track.sanitized_base_env(tc["bin_dir"], track.detect_sdkroot())
    env = {k: v for k, v in env.items() if not k.startswith("BRR_")}
    env["CARGO_PROFILE_DEV_DEBUG"] = "line-tables-only"
    backend = track.ROOT / "v2/crates/wz-mir/target/release"
    cli = track.ROOT / "target/release/whizzler"
    bins = track.ToolBinaries(Path(tc["cargo"]), None, None, None, cli,
                              backend / track.BACKEND_NAME, backend / track.DAEMON_NAME)
    tools = ["whizzler"]
    drivers = {"whizzler": bins}
    if args.baseline_cli:
        baseline = args.baseline_cli.resolve(strict=True)
        if baseline.samefile(cli):
            parser.error("expected a distinct baseline driver")
        drivers["baseline"] = dataclasses.replace(bins, whizzler_bin=baseline)
        tools.append("baseline")
    brr = args.brr.resolve() if args.brr else None
    if brr:
        tools.append("brr")

    def output(cmd, cwd=None):
        return subprocess.check_output(cmd, cwd=cwd, env=env, text=True).strip()

    report = dict(rustc=tc["rustc_version"], cargo=tc["cargo_version"], ripgrep=RG_COMMIT,
                  host=platform.platform(), jobs=args.jobs, debug=env["CARGO_PROFILE_DEV_DEBUG"],
                  trace=args.trace, samples=[], artifacts={})
    core = "libwhizzler_core.dylib" if platform.system() == "Darwin" else "libwhizzler_core.so"
    for artifact in [cli, bins.whizzler_plugin, bins.whizzlerd_bin, cli.parent / core]:
        report["artifacts"][artifact.name] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if args.baseline_cli:
        previous = hashlib.sha256(baseline.read_bytes()).hexdigest()
        if previous == report["artifacts"][cli.name]:
            parser.error("baseline and current driver are byte-identical")
        report["artifacts"]["baseline_cli"] = previous
    if brr:
        report["brr"] = dict(flags=output([brr, "--flags"]), cargo=output([brr, "--version"]),
                             mold=output(["mold", "--version"]))
    with tempfile.TemporaryDirectory(prefix="wc-src-") as tmp:
        src = args.source or track.prepare_repo(track.REPOS["ripgrep"], Path(tmp), env)
        if output(["git", "rev-parse", "HEAD"], src) != RG_COMMIT or output(["git", "status", "--porcelain"], src):
            parser.error("expected an unmodified ripgrep 16.0.0 checkout")
        for n, order in enumerate(list(itertools.permutations(tools)) * args.cycles, 1):
            for label in order:
                trace = args.out.with_suffix(f".{n}.{label}.tsv") if args.trace else None
                if trace and trace.exists():
                    parser.error(f"trace already exists: {trace}")
                binaries = bins if label == "brr" else drivers[label]
                row = measure(label, src, env, binaries, brr, args.jobs, trace.resolve() if trace else None)
                row["trial"] = n
                report["samples"].append(row)
                print(f"{n} {label:12} {row['wall_s']:.4f} s", flush=True)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
    times = {k: statistics.median(r["wall_s"] for r in report["samples"] if r["tool"] == k) for k in tools}
    report["median_s"] = times
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(times)


if __name__ == "__main__":
    main()
