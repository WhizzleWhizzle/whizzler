"""Matched dev builds of rg with Cargo, Whizzler and optionally rustc-brr."""
from __future__ import annotations

import argparse
import errno
import itertools
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import multi_tool as track


REPO = track.REPOS["ripgrep"]
LIB = "crates/ignore/src/walk.rs"
MAIN = "crates/core/main.rs"
ANCHORS = {
    LIB: "pub fn build(&self) -> Walk {",
    MAIN: "fn run(result: crate::flags::ParseResult<HiArgs>) -> anyhow::Result<ExitCode> {",
}
BUILD_ARGS = ["--locked", "-p", "ripgrep", "--bin", "rg"]
TOOLS = ("cargo", "whizzler")
BRR_DEV_DEBUG = "line-tables-only"


def scenarios(source: Path, trial: int, executable_only: bool = False):
    """One edit per build. Generate from pristine files so probes never accumulate."""
    originals = {name: (source / name).read_text() for name in ANCHORS}
    for name, anchor in ANCHORS.items():
        if originals[name].count(anchor) != 1:
            raise ValueError(f"Expected exactly one edit site in {name}: {anchor}")
    yield "clean", None, None, ()
    active = {}
    for scenario, name, letter, gap in (
        ("library_first", LIB, "a", ""),
        ("library_body", LIB, "b", ""),
        ("library_lines", LIB, "c", "\n"),
        ("executable_body", MAIN, "d", ""),
    ):
        if executable_only and name == LIB:
            continue
        if executable_only:
            scenario = "executable_first"
        marker = f"wz-brr-{trial:06d}-{letter}"
        probe = f'\n    std::hint::black_box("{marker}");{gap}'
        anchor = ANCHORS[name]
        active[name] = marker
        yield scenario, name, originals[name].replace(anchor, anchor + probe), tuple(active.values())


def validate(binary: Path, markers: tuple[str, ...], cwd: Path, env: dict) -> None:
    """Keep all binary I/O and execution outside the measured build interval."""
    if not binary.is_file():
        raise RuntimeError(f"Build produced no executable at {binary}")
    image = binary.read_bytes()
    for marker in markers:
        if marker.encode() not in image:
            raise RuntimeError(f"Stale executable {binary}: missing {marker}")
    version = subprocess.check_output([binary, "--version"], cwd=cwd, env=env, timeout=15)
    if not version.startswith(f"ripgrep {REPO.ref_label}".encode()):
        raise RuntimeError(f"Unexpected rg version: {version!r}")
    # --version returns before WalkBuilder::build. Exercise both edited paths too.
    result = subprocess.check_output(
        [binary, "--no-config", "-j1", "-F", "-x", "wz-hit", "probe.txt"],
        cwd=cwd, env=env, timeout=15,
    )
    if result != b"wz-hit\n":
        raise RuntimeError(f"Unexpected rg search output: {result!r}")


def measure(session: track.ToolSession, work: Path, markers: tuple[str, ...]) -> float:
    target = session.iso_dir / "target"
    cmd, env = session.build_command("build", BUILD_ARGS, target_dir=target)
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    log = proc.stdout + proc.stderr
    if proc.returncode:
        raise RuntimeError(f"{cmd} exited {proc.returncode}\n{log[-4000:]}")
    if session.tool == "whizzler" and track.count_llvm_fallbacks(log):
        raise RuntimeError(f"Unexpected LLVM fallback\n{log[-4000:]}")
    validate(target / "debug" / f"rg{track.EXE}", markers, work, env)
    return elapsed


def tool_order(trial: int, include_brr: bool) -> tuple[str, ...]:
    tools = (*TOOLS, "brr") if include_brr else TOOLS
    orders = list(itertools.permutations(tools))
    return orders[(trial - 1) % len(orders)]


@contextmanager
def trial_directory(base: Path):
    """Allow late worker writes to settle after pool shutdown, outside the timer."""
    folder = Path(tempfile.mkdtemp(dir=base))
    try:
        yield folder
    finally:
        for attempt in range(5):
            try:
                shutil.rmtree(folder)
                break
            except OSError as exc:
                if exc.errno != errno.ENOTEMPTY or attempt == 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))


def paired_trial(source: Path, root: Path, trial: int, jobs: int, bins, env,
                 brr: Path | None = None, executable_only: bool = False) -> list[dict]:
    rows = []
    order = tool_order(trial, brr is not None)
    if brr is not None:
        # BRR's launcher requests line tables by default. Match its debug-info
        # setting on the other two builds, including their dependencies.
        env = dict(env, CARGO_PROFILE_DEV_DEBUG=BRR_DEV_DEBUG)
    with ExitStack() as stack:
        sessions = {}
        for tool in order:
            home = root / tool
            work = home / "src"
            shutil.copytree(source, work, ignore=shutil.ignore_patterns(".git", "target"))
            (work / "probe.txt").write_text("not-a-match\nwz-hit\n")
            extra = {"WHIZZLER_STRICT": "1"} if tool == "whizzler" else {}
            # BRR wraps its own Cargo. Give it an isolated Cargo home too, including
            # the scheduler's .unit-times history, and invoke the actual launcher.
            base = "cargo" if tool == "brr" else tool
            session = track.create_tool_session(base, home, env, extra, bins, "matched", jobs, work)
            if tool == "brr":
                session.tool = tool
                session.invoke_prefix = [str(brr)]
            stack.callback(session.shutdown)
            sessions[tool] = session

        for scenario, filename, content, markers in scenarios(source, trial, executable_only):
            for tool, session in sessions.items():
                work = session.iso_dir / "src"
                if filename:
                    (work / filename).write_text(content)
                try:
                    seconds = measure(session, work, markers)
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    raise RuntimeError(f"trial {trial} {tool} {scenario}: {exc}") from exc
                rows.append(dict(trial=trial, tool=tool, scenario=scenario,
                                 seconds=seconds, markers=markers))
                print(f"[{trial}] {scenario:18} {tool:9} {seconds:.4f} s", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {}
    tools = dict.fromkeys(row["tool"] for row in rows)
    for scenario in dict.fromkeys(row["scenario"] for row in rows):
        times = {
            tool: statistics.median(row["seconds"] for row in rows
                                    if row["tool"] == tool and row["scenario"] == scenario)
            for tool in tools
        }
        summary[scenario] = {**times, "speedup": times["cargo"] / times["whizzler"]}
        if "brr" in times:
            summary[scenario]["brr_speedup"] = times["cargo"] / times["brr"]
            summary[scenario]["brr_vs_whizzler"] = times["whizzler"] / times["brr"]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=6, help="fresh trials, rotating tool order")
    parser.add_argument("--brr", type=Path, help="path to the built rustc-brr launcher on Linux")
    parser.add_argument("--executable-only", action="store_true",
                        help="edit main.rs immediately after the clean build, skipping library edits")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--build-root", type=Path, default=track.ROOT,
                        help="Whizzler checkout containing the release builds")
    parser.add_argument("--out", type=Path, default=track.ROOT / "bench/out/ripgrep_brr.json")
    args = parser.parse_args()
    if args.trials < 1 or args.jobs < 1:
        parser.error("--trials and --jobs must be positive")
    # Group-writable kit directories are rejected by Whizzler on shared hosts.
    os.umask(0o077)
    tc = track.detect_toolchain()
    env = track.sanitized_base_env(tc["bin_dir"], track.detect_sdkroot())
    env = {k: v for k, v in env.items() if not k.startswith("BRR_")}
    brr_info = None
    if args.brr:
        args.brr = args.brr.resolve()
        rustc = args.brr.parent / "rustc/bin/rustc"
        if not args.brr.is_file() or not rustc.is_file() or not shutil.which("mold", path=env["PATH"]):
            parser.error("--brr requires the built launcher, its private compiler and mold on PATH")
        flags = subprocess.check_output([args.brr, "--flags"], env=env, text=True).strip()
        if "-Zinterface-hash" not in flags.split():
            parser.error("--brr did not report BRR compiler flags")
        def version_of(tool):
            return subprocess.check_output([tool, "--version"], env=env, text=True).strip()
        brr_info = dict(flags=flags, rustc=version_of(rustc), cargo=version_of(args.brr),
                        mold=version_of("mold"))
    root = args.build_root.resolve()
    cli = root / "target/release" / f"whizzler{track.EXE}"
    backend = root / "v2/crates/wz-mir/target/release"
    plugin, daemon = backend / track.BACKEND_NAME, backend / track.DAEMON_NAME
    for artifact in (cli, plugin, daemon):
        if not artifact.is_file():
            parser.error(f"Build the release kit first, missing {artifact}")
    bins = track.ToolBinaries(cargo=Path(tc["cargo"]), kache=None, forge_home=None,
                              forge_bin=None, whizzler_bin=cli, whizzler_plugin=plugin,
                              whizzlerd_bin=daemon)
    rows = []
    # Short paths keep the private daemon sockets within the Unix path limit.
    with tempfile.TemporaryDirectory(prefix="brr-", dir="/tmp") as tmp:
        base = Path(tmp).resolve()
        source = track.prepare_repo(REPO, base, env)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        for trial in range(1, args.trials + 1):
            with trial_directory(base) as folder:
                rows.extend(paired_trial(source, folder, trial, args.jobs, bins, env,
                                         args.brr, args.executable_only))

    summary = summarize(rows)
    version = subprocess.check_output([cli, "--version"], env=env, text=True).strip()
    report = dict(ripgrep=REPO.ref_label, commit=commit, toolchain=tc["rustc_version"],
                  cargo=tc["cargo_version"], whizzler=version, brr=brr_info, machine=track.detect_machine_info(),
                  build_args=["build", "--offline", "-j", str(args.jobs), *BUILD_ARGS],
                  dev_debug=BRR_DEV_DEBUG if args.brr else None,
                  whizzler_strict=True, jobs=args.jobs, trials=args.trials,
                  samples=rows, medians_s=summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.brr:
        print("BRR vs WZ = Whizzler time / BRR time. Above 1 means BRR was faster.")
    print("Median wall time     Cargo       Whizzler   vs Cargo" + ("        BRR   vs Cargo   BRR vs WZ" if args.brr else ""))
    for scenario, t in summary.items():
        other = (f"   {t['brr']:8.4f} s   {t['brr_speedup']:.2f}x"
                 f"       {t['brr_vs_whizzler']:.2f}x") if args.brr else ""
        print(f"{scenario:18} {t['cargo']:8.4f} s   {t['whizzler']:8.4f} s   {t['speedup']:.2f}x{other}")
    print(f"Validated results: {args.out}")


if __name__ == "__main__":
    main()
