"""Native live-reload protocol and accounting for live_reload.py --native."""
from collections import defaultdict, deque
import json
import math
import os
from pathlib import Path
import platform
import queue
import shutil
import signal
import statistics
import subprocess
import tempfile
import threading
import time

TRACE = "wz-native-timing "
PROBE_SECONDS = 0.002
MAIN = "src/main.rs"
LIB = "labels/src/lib.rs"
MANIFEST = "Cargo.toml"


def emit(**fields):
    print(json.dumps(dict(mode="native", **fields)), flush=True)


def variants(root, edits):
    """One first-use pair per path, then interleave different warm inputs."""
    app = (root / MAIN).read_text()
    lib = (root / LIB).read_text()
    cargo = (root / MANIFEST).read_text()
    for index in range(edits + 1):
        yield "query", index, MAIN, app.replace("q0:", f"q{index + 1}:")
        yield "generic", index, LIB, lib.replace("+ 1", f"+ {index + 2}")
    yield "signature", 1, MAIN, app.replace(
        '-> String {\n    format!("q0:{}", term.trim())', '-> usize {\n    term.len()')
    yield "feature", 1, MANIFEST, cargo.replace("default = []", 'default = ["banner"]')
    yield "startup", 1, MAIN, app.replace('"off"', '"new"')
    yield "invalid", 1, MAIN, app.replace('format!("q0:{}", term.trim())', 'false')


def oracle(work, env):
    """Run ordinary Rust outside the live session, including coverage cases."""
    p = subprocess.run(["cargo", "run", "--offline", "--quiet"], cwd=work, env=env,
                       text=True, input="\n", capture_output=True, timeout=120)
    if p.returncode:
        raise RuntimeError(f"Cargo reference failed ({p.returncode}):\n{p.stderr}")
    tag, _, _, count, value = p.stdout.strip().split(maxsplit=4)
    if (tag, count) != ("frame", "0"):
        raise RuntimeError(f"unexpected reference output: {p.stdout}")
    return value


def prepare(root, fixture, env, edits):
    work = root / "oracle"
    shutil.copytree(fixture, work, ignore=shutil.ignore_patterns("target", "Cargo.lock"))
    base = oracle(work, env)
    cases = []
    for kind, index, relative, text in variants(fixture, edits):
        path = work / relative
        original = path.read_text()
        if original == text:
            raise ValueError(f"fixture no longer contains the {kind} edit")
        path.write_text(text)
        expected = None if kind == "invalid" else oracle(work, env)
        if expected == base:
            raise ValueError(f"{kind} produced no observable change")
        cases.append((kind, index, relative, text, expected))
        path.write_text(original)
    return base, cases


class Session:
    def __init__(self, work, command, env, timeout):
        self.work = work
        self.timeout = timeout
        self.events = queue.Queue()
        self.log = deque(maxlen=10)
        self.identity = None
        self.frames = self.revision = 0
        self.started = time.monotonic_ns()
        self.proc = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, start_new_session=True)
        for stream in (self.proc.stdout, self.proc.stderr):
            threading.Thread(target=self.read, args=(stream,), daemon=True).start()

    def read(self, stream):
        with stream:
            for line in stream:
                self.events.put((time.monotonic_ns(), line.rstrip()))
        self.events.put((time.monotonic_ns(), None))

    def event(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("native probe timed out\n" + "\n".join(self.log))
        try:
            when, line = self.events.get(timeout=remaining)
        except queue.Empty:
            raise TimeoutError("native probe timed out\n" + "\n".join(self.log)) from None
        if line is None:
            raise RuntimeError("native process exited early\n" + "\n".join(self.log))
        if not line.startswith("frame "):
            self.log.append(line)
        return when, line

    def frame(self, line):
        _, pid, addr, seq, value = line.split(maxsplit=4)
        if self.identity is None:
            self.identity = (pid, addr)
        if self.identity != (pid, addr) or int(seq) != self.frames:
            raise RuntimeError(f"lost native state at frame {self.frames}: {line}")
        self.frames += 1
        return value

    def attach(self, expected):
        deadline = time.monotonic() + 120
        while "Attached native PID" not in self.event(deadline)[1]:
            pass
        self.probe()
        while True:
            when, line = self.event(deadline)
            if line.startswith("frame "):
                if self.frame(line) != expected:
                    raise RuntimeError("launch did not match Cargo")
                return when

    def probe(self):
        self.proc.stdin.write("\n")
        self.proc.stdin.flush()

    def save(self, path, text, old, expected):
        # Stage outside the watched tree. Publish one complete save with a
        # single rename. There is never more than one outstanding probe.
        staged = self.work.parent / "save"
        staged.write_text(text)
        self.revision += 1
        self.trace = None
        reason = None
        first = None
        deadline = time.monotonic() + self.timeout
        wall = time.time_ns()
        start = time.monotonic_ns()
        staged.replace(self.work / path)
        while True:
            after = self.trace is not None
            self.probe()
            while True:
                when, line = self.event(deadline)
                if line.startswith("frame "):
                    value = self.frame(line)
                    break
                if line.startswith(TRACE):
                    trace = json.loads(line[len(TRACE):])
                    if self.trace or trace["revision"] != self.revision:
                        raise RuntimeError(f"unexpected native revision: {line}")
                    self.trace = trace
                elif "kept the previous version" in line:
                    reason = line
                elif self.revision == 1 and self.trace is None and any(s in line for s in
                        ("Reloaded native", "Restored native", "Unchanged the original")):
                    raise RuntimeError("missing native timing trace; rebuild this checkout's driver")
            if value == expected and value != old:
                if first is None:
                    first = when
            elif value != old or first is not None:
                raise RuntimeError(f"stale or mixed output: {value}, wanted {old} or {expected}")
            # The first correct frame may beat the stderr acknowledgement.
            # Always verify one additional action issued *after* the decision.
            if after:
                outcome = self.trace["outcome"]
                if outcome in ("reloaded", "restored"):
                    if first is None:
                        raise RuntimeError(f"acknowledged {outcome} without new behavior")
                    break
                if first is not None or outcome not in ("rejected", "unchanged"):
                    raise RuntimeError(f"unexpected decision: {outcome}")
                if outcome == "unchanged" or reason:
                    break
            if time.monotonic() >= deadline:
                raise TimeoutError("no native decision\n" + "\n".join(self.log))
            time.sleep(PROBE_SECONDS)
        return measurements(self.trace, wall, start, first, reason)

    def close(self):
        self.proc.stdin.close()
        try:
            code = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.send_signal(signal.SIGINT)
            try:
                code = self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise
        if code:
            raise RuntimeError(f"driver exited {code}\n" + "\n".join(self.log))


def measurements(trace, wall, start, first, reason):
    phases = trace["phases_ns"]
    # Use the wall clock solely to estimate the two edges outside the
    # driver. A frame may precede the host's acknowledgement (negative tail).
    decision = trace["end_us"] * 1000 - wall
    elapsed = first - start if first is not None else None
    edges = {"save_to_scan": decision - sum(phases.values())}
    # Concurrent work (the full Cargo check) overlaps guest compilation.
    # Only the join wait is part of the exclusive sum above.
    phases = {**phases, **trace.get("concurrent_ns", {})}
    if elapsed is not None:
        edges["ack_to_output"] = elapsed - decision
    return dict(revision=trace["revision"], outcome=trace["outcome"], reason=reason,
                save_to_decision_ms=decision / 1e6,
                save_to_use_ms=elapsed / 1e6 if elapsed is not None else None,
                phases_ms={k: v / 1e6 for k, v in phases.items()},
                estimated_ms={k: v / 1e6 for k, v in edges.items()})


def summary(rows):
    successful = [row for row in rows if row["save_to_use_ms"] is not None]
    times = sorted(row["save_to_use_ms"] for row in successful)
    stats = defaultdict(list)
    for row in rows:
        for key in ("phases_ms", "estimated_ms"):
            for name, ms in row[key].items():
                stats[name].append(ms)
    result = dict(attempts=len(rows), applied=len(times), coverage_misses=len(rows) - len(times),
                  within_target=sum(r["save_to_use_ms"] < r["target_ms"] for r in successful),
                  phase_median_ms={k: round(statistics.median(v), 4) for k, v in stats.items()},
                  phase_samples={k: len(v) for k, v in stats.items()})
    result["latency_misses"] = len(times) - result["within_target"]
    if times:
        result.update(p50_ms=statistics.median(times),
                      p95_ms=times[math.ceil(.95 * len(times)) - 1], max_ms=times[-1])
    return result


def report(groups):
    edits = []
    for (cohort, operation, kind), rows in groups.items():
        for row in rows:
            if row["save_to_use_ms"] is None:
                emit(event="coverage_miss", cohort=cohort, operation=operation, case=kind,
                     session=row["session"], index=row["index"], revision=row.get("revision"),
                     outcome=row["outcome"], reason=row.get("reason"))
            elif row["save_to_use_ms"] >= row["target_ms"]:
                emit(event="latency_miss", cohort=cohort, operation=operation, case=kind,
                     session=row["session"], index=row["index"], revision=row.get("revision"),
                     save_to_use_ms=row["save_to_use_ms"], target_ms=row["target_ms"])
        emit(event="summary", cohort=cohort, operation=operation, case=kind,
             target_ms=rows[0]["target_ms"], **summary(rows))
        if cohort != "warm" or operation == "undo":
            continue
        edits.extend(rows)
        # Pair only successful changes with the actual return to launch
        # code for that save. A reset after a refusal isn't an undo.
        undos = {(r["session"], r["index"]): r["save_to_use_ms"]
                 for r in groups.get((cohort, "undo", kind), [])}
        deltas = []
        for row in rows:
            undo = undos.get((row["session"], row["index"]))
            if undo is not None and row["save_to_use_ms"] is not None:
                deltas.append(row["save_to_use_ms"] - undo)
        if deltas:
            emit(event="paired", case=kind, cohort=cohort, pairs=len(deltas),
                 median_edit_minus_undo_ms=statistics.median(deltas))
    if edits:
        cases = {r["case"] for r in edits}
        applied = {r["case"] for r in edits if r["save_to_use_ms"] is not None}
        emit(event="coverage", cohort="warm", cases=sorted(cases),
             never_applied=sorted(cases - applied), **summary(edits))


def exercise(session, session_id, base, cases, groups):
    ready = session.attach(base)
    emit(event="launch", session=session_id, pid=session.identity[0],
         launch_ms=(ready - session.started) / 1e6)
    for kind, index, relative, text, expected in cases:
        original = (session.work / relative).read_text()
        old = base
        for undo in (False, True):
            control = kind == "invalid" or (undo and old == base)
            operation = ("reset" if control else "undo") if undo else kind
            cohort = "control" if control else "first" if index == 0 else "warm"
            target = 100 if kind == "query" or operation == "undo" else 1000
            row = dict(event="sample", session=session_id, case=kind, index=index,
                       operation=operation, cohort=cohort, target_ms=None if control else target)
            try:
                result = session.save(relative, original if undo else text,
                                      old, base if undo else expected)
                row.update(result)
                if undo and result["outcome"] != ("unchanged" if control else "restored"):
                    raise RuntimeError("original state was not restored")
                if not undo and expected is None and result["outcome"] != "rejected":
                    raise RuntimeError("invalid input was not rejected")
                if not undo and result["outcome"] == "restored":
                    raise RuntimeError("a real edit restored launch code")
            except Exception as exc:
                row.update(outcome="error", reason=str(exc), save_to_use_ms=None,
                           phases_ms={}, estimated_ms={})
                raise
            finally:
                if "outcome" in row:
                    emit(**row)
                    if not control:
                        groups[(cohort, operation, kind)].append(row)
            if not undo and result["save_to_use_ms"] is not None:
                old = expected


def run(args, exe, fixture):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("WHIZZLER", "__WHIZZLER")) and k not in (
               "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET", "CARGO_BUILD_BUILD_DIR",
               "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER")}
    env.update(NO_COLOR="1", CARGO_TERM_COLOR="never", CARGO_NET_OFFLINE="true")
    # A shell can export a newer CommandLineTools SDK than the selected
    # Xcode linker understands. Use the same SDK for the oracle and driver.
    if (platform.system() == "Darwin" and
            env.get("SDKROOT", "").startswith("/Library/Developer/CommandLineTools/")):
        env.pop("SDKROOT")
        env["SDKROOT"] = subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True, env=env).strip()
    command = [exe, "live", "--native", "--offline"]
    if args.whole_crate:
        command.append("--whole-crate")
    if args.debounce_ms is not None:
        command.append(f"--debounce={args.debounce_ms}ms")
    emit(event="config", command=command, sessions=args.sessions, edits=args.edits,
         probe_delay_ms=PROBE_SECONDS * 1000, platform=platform.platform(),
         sdk=env.get("SDKROOT"), rustc=subprocess.check_output(["rustc", "-V"], text=True).strip())
    groups = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="wz-native-bench-") as tmp:
        root = Path(tmp)
        base, cases = prepare(root, fixture, env, args.edits)
        try:
            for i in range(args.sessions):
                work = root / f"work-{i}"
                shutil.copytree(fixture, work, ignore=shutil.ignore_patterns("target", "Cargo.lock"))
                live = Session(work, command, dict(env, WHIZZLER_TIME="1",
                               WHIZZLER_HOME=str(root / f"home-{i}")), args.timeout)
                try:
                    exercise(live, i, base, cases, groups)
                finally:
                    live.close()
        finally:
            report(groups)
