#!/usr/bin/env python3
"""Measure standard dev live --patch in disposable copies of the frozen apps.

Run a smoke test with python3 bench/live_warm.py --case cli --samples 4.
Use --trace to diagnose stages in a separate run. Only a complete standard
run of 100 measured saves per case can pass the latency gate.
"""
import argparse
from collections import Counter, deque
import contextlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time

CASES = ("cli", "library", "http", "egui", "restart")
PULSE = ("pulse", "pulse-restart")
RESTART = ("restart", "pulse-restart")
WORKLOADS = Path(__file__).resolve().parent / "workloads"
TRACE = re.compile(r"wz-live-trace rev=(\d+) phase=([a-z0-9_]+) us=(\d+)")
STATUS = ("Running ", "Patched ", "Switched ")
REFUSAL = "Escalating to True Restart: "
SWITCH_STATUS = re.compile(
    r"Switched \S+ to revision ([0-9]+) \(draining revision ([0-9]+)\) — readiness "
    r"(?:(verified by (?:handoff READY|TCP probe))|unverified(?: \(process survived startup\))?)"
)


def unverified(row):
    status = row.get("status") or ""
    if "readiness unverified" in status:
        return True
    if row.get("route") != "restart":
        return False
    match = SWITCH_STATUS.fullmatch(status)
    return not match or not match[3] or match[1] != str(row.get("revision"))


def percentile(rows, fraction):
    # Misses occupy the tail, including fallback and unverified switches.
    if not rows:
        return None
    times = sorted(r["ms"] if r["eligible"] else math.inf for r in rows)
    result = times[math.ceil(fraction * len(times)) - 1]
    return result if math.isfinite(result) else None


def diagnostics(rows, limit):
    # These are observations, independent of whether a row earned a passing time.
    observed = {}
    for field in ("status_ms", "visible_ms", "interactive_ms"):
        values = sorted(r[field] for r in rows if r.get(field) is not None)
        if values:
            observed[field] = dict(samples=len(values), p50=values[math.ceil(.5 * len(values)) - 1],
                                   p95=values[math.ceil(.95 * len(values)) - 1])
    return dict(routes=dict(Counter(r.get("route", "no response") for r in rows)),
                refusals=dict(Counter(r["refusal"] for r in rows if r.get("refusal"))),
                incorrect=sum(not r["correct"] for r in rows),
                unexpected_route=sum(not r["route_ok"] for r in rows if r.get("route")),
                unverified=sum(map(unverified, rows)),
                missing_action=sum("action_error" in r for r in rows),
                slow=sum(r["eligible"] and r["ms"] >= limit for r in rows),
                observed=observed)


def summary(case, rows, trace=False, warmups=(), requested=None):
    limit = 3000 if case in RESTART else 1000
    complete = requested is None or len(rows) == requested
    p95 = percentile(rows, .95) if complete else None
    valid = complete and all(r["correct"] and r["route_ok"] and not r.get("missing_stages")
                             for r in (*warmups, *rows))
    passed = valid and len(rows) == 100 and not trace and p95 is not None and p95 < limit
    return dict(case=case, samples=len(rows), complete=complete, valid=valid,
                p50_ms=percentile(rows, .5) if complete else None,
                p95_ms=p95, misses=sum(not r["eligible"] or r["ms"] >= limit for r in rows),
                patched=sum(r.get("route") == "patch" for r in rows), passed=passed,
                diagnostics=diagnostics(rows, limit), warmup_diagnostics=diagnostics(warmups, limit))


def attach_trace(row, stages):
    spans = stages.get(row["revision"], {})
    row["stages_us"] = spans
    required = {"scan", "debounce", "routing"}
    if row.get("route") == "patch":
        required.update(("patch_pool", "patch_select", "patch_verify", "patch_ack"))
        if not any(name.startswith("rustc_") for name in spans):
            required.add("rustc_attempt")
    elif row.get("route") == "restart":
        required.update(("queue", "build", "stage_copy", "spawn", "readiness", "switch"))
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            required.add("signing")
    row["missing_stages"] = sorted(required.difference(spans))


class Driver:
    def __init__(self, cmd, cwd, env):
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.events = queue.Queue()
        self.log = deque(maxlen=20)
        self.pending = []
        self.stages = {}
        self.refusal = None
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        with self.proc.stdout as out:
            for line in out:
                self.events.put((time.monotonic_ns(), line.strip()))
        self.events.put((time.monotonic_ns(), None))

    def event(self, stamp, line):
        if line is None:
            raise RuntimeError("live exited unexpectedly")
        self.log.append(line)
        if match := TRACE.search(line):
            rev, phase, us = match.groups()
            self.stages.setdefault(int(rev), {}).setdefault(phase, []).append(int(us))
        elif REFUSAL in line:
            self.refusal = line.split(REFUSAL, 1)[1]
        elif (line.startswith((*STATUS, "frame ", "ready ", "held "))
              or (line.startswith("Pulse pid=") and " tick=" in line)):
            self.pending.append((stamp, line))
        elif any(key in line for key in ("build failed", "rejected cutover", "panicked at",
                                          "failed to start", "exited (",
                                          "checkpoint failed", "handoff socket error")):
            raise RuntimeError(line)

    def wait(self, prefix):
        # The successor can print its first frame before the driver switches.
        while True:
            for i, (stamp, line) in enumerate(self.pending):
                if line.startswith(prefix):
                    self.pending.pop(i)
                    self.received = stamp
                    return line
                if line.startswith(STATUS):
                    raise RuntimeError(f"unexpected driver event {line}")
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"waiting for {prefix}")
            try:
                self.event(*self.events.get(timeout=left))
            except queue.Empty:
                raise TimeoutError(f"waiting for {prefix}") from None

    def send(self, text):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def close(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self.reader.join(timeout=1)
        while not self.events.empty():
            stamp, line = self.events.get_nowait()
            if line and TRACE.search(line):
                self.event(stamp, line)
        if self.proc.returncode:
            raise RuntimeError(f"live exited with {self.proc.returncode}")


def save(work, edits):
    staged = []
    for index, (path, data) in enumerate(edits.items()):
        temp = work.parent / f"save-{index}"
        temp.write_bytes(data)
        staged.append((temp, path))
    start = time.monotonic_ns()
    for temp, path in staged:
        temp.replace(path)
    return start


def wait_for_retirement(old_pid, deadline):
    # Switched precedes retirement. Both egui processes inherit the same stdin.
    if os.name != "posix":
        raise RuntimeError("checking egui retirement requires POSIX signal 0")
    while (left := deadline - time.monotonic()) > 0:
        try:
            os.kill(old_pid, 0)
        except ProcessLookupError:
            if time.monotonic() < deadline:
                return
            break
        time.sleep(min(0.01, left))
    raise TimeoutError(f"previous egui process {old_pid} did not retire")


def measure(driver, probe, case, revision, work, timeout):
    alternate = revision % 2 == 0
    row = dict(revision=revision, correct=False, route_ok=False, eligible=False, ms=None)
    old_pid = probe.pid
    driver.refusal = None
    driver.deadline = time.monotonic() + timeout
    start = save(work, probe.edit(alternate))
    phase = "switch"
    try:
        status = driver.wait(("Switched ", "Patched "))
        patched = status.startswith("Patched ")
        row.update(route="patch" if patched else "restart", status=status,
                   status_ms=(driver.received - start) / 1e6,
                   refusal=driver.refusal, route_ok=patched == (case not in RESTART))
        if patched:
            if f"PID {old_pid} kept" not in status:
                raise AssertionError(f"wrong patch PID in {status}")
        else:
            if f"revision {revision} " not in status:
                raise AssertionError(f"wrong revision in {status}")
            phase = "initial frame 0"
            probe.start(driver.wait, alternate)
            if old_pid == probe.pid:
                raise AssertionError("restart retained PID")
            if case in ("egui", "restart"):
                phase = "retirement"
                wait_for_retirement(old_pid, driver.deadline)
        phase = "click response"
        result = probe.invoke(driver.send, driver.wait, alternate)
        if case in PULSE:
            # Record the visible tick independently of the interactive test.
            row["visible_ms"] = (driver.received - start) / 1e6
        if case == "pulse-restart" and not patched:
            if __package__:
                from .live_pulse_action import pause
            else:
                from live_pulse_action import pause
            try:
                row["action"] = pause(driver.proc, probe.pid, old_pid, revision,
                                      min(driver.deadline, time.monotonic() + 5))
                row["interactive_ms"] = (time.monotonic_ns() - start) / 1e6
            except (OSError, RuntimeError, ValueError) as exc:
                row["action_error"] = str(exc)
        elapsed = (time.monotonic_ns() - start) / 1e6
        if elapsed > timeout * 1000:
            raise TimeoutError("late response")
        row.update(correct=True, pid=probe.pid, result=result, ms=elapsed,
                   eligible=row["route_ok"] and not unverified(row)
                   and (case != "pulse-restart" or "interactive_ms" in row))
    except (TimeoutError, RuntimeError, AssertionError, ValueError, OSError) as exc:
        context = f"{phase}: " if case in ("egui", "restart") else ""
        row["error"] = f"{type(exc).__name__} {context}{exc}"
    return row


def snapshot(driver, probe):
    # Sample outside the timed loop. Do not attribute a shared compiler pool
    # or the harness itself to the two long-running processes.
    rows = subprocess.check_output(
        ["ps", "-o", "pid=,rss=,time=", "-p", f"{driver.proc.pid},{probe.pid}"], text=True,
    )
    result = {}
    for row in rows.splitlines():
        pid, rss, cpu = row.split()
        role = "driver" if int(pid) == driver.proc.pid else "app"
        result[role] = dict(pid=int(pid), rss_kib=int(rss), cpu_time=cpu)
    return result


def live_env(trace=False):
    env = dict(os.environ, NO_COLOR="1", CARGO_TERM_COLOR="never")
    for key in ("CARGO_TARGET_DIR", "CARGO_BUILD_BUILD_DIR", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "WHIZZLER_LIVE_DEBOUNCE",
                "WHIZZLER_LIVE_TRACE", "WHIZZLER_LIVE_DISPATCH", "CARGO_PROFILE_DEV_OPT_LEVEL"):
        env.pop(key, None)
    if trace:
        env["WHIZZLER_LIVE_TRACE"] = "1"
    return env


def run_case(args, case):
    if __package__:
        from . import live_pulse
        from .live_probes import Probe
    else:
        import live_pulse
        from live_probes import Probe
    fixture = "live-egui" if case in ("egui", "restart") else "live-apps"
    env = live_env(args.trace)
    with tempfile.TemporaryDirectory(prefix="wz-warm-") as temp:
        work = Path(temp) / "app"
        if case in PULSE:
            live_pulse.prepare(args.pulse_root, work, env)
            probe = live_pulse.Pulse(case, work)
        else:
            shutil.copytree(WORKLOADS / fixture, work, ignore=shutil.ignore_patterns("target"))
            probe = Probe(case, work)
        cmd = [args.whizzler, "live", "--patch", "--locked", "--offline", *probe.args()]
        rows = []
        launched = time.monotonic_ns()
        driver = Driver(cmd, work, env)
        with contextlib.closing(driver):
            try:
                driver.deadline = time.monotonic() + args.startup_timeout
                driver.wait("Running ")
                probe.start(driver.wait)
                probe.invoke(driver.send, driver.wait, False)
                startup_ms = (time.monotonic_ns() - launched) / 1e6
                binary = work / "target" / "debug" / probe.args()[1]
                size = binary.stat().st_size if binary.is_file() else None
                warmups = []
                for revision in (2, 3):
                    warmup = measure(driver, probe, case, revision, work, args.timeout)
                    warmups.append(warmup)
                    if not warmup["correct"]:
                        raise RuntimeError(f"warm-up failed {warmup}")
                before = snapshot(driver, probe)
                for revision in range(4, 4 + args.samples):
                    row = measure(driver, probe, case, revision, work, args.timeout)
                    rows.append(row)
                    if not row["correct"]:
                        break
                after = snapshot(driver, probe) if rows[-1]["correct"] else {}
            except Exception as exc:
                raise RuntimeError(f"{case} failed\n" + "\n".join(driver.log)) from exc
        for row in [*warmups, *rows]:
            if args.trace:
                attach_trace(row, driver.stages)
        tree = subprocess.run(["cargo", "tree", "--locked", "--offline", "--prefix", "none",
                               "--edges", "normal,build", "--format", "{p}"], cwd=work,
                              env=env, capture_output=True, text=True, check=True)
        packages = {line.removesuffix(" (*)") for line in tree.stdout.splitlines()}
        return dict(summary=summary(case, rows, args.trace, warmups, args.samples),
                    rows=rows, warmups=warmups, trace=args.trace,
                    startup_ms=startup_ms, executable_bytes=size, workspace_packages=len(packages),
                    host=platform.system(), arch=platform.machine(), before=before, after=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whizzler", default="whizzler")
    parser.add_argument("--case", action="append", choices=CASES + PULSE)
    parser.add_argument("--pulse-root", type=Path, help="parent of pinned NSH and Pulse trees")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    exe = shutil.which(args.whizzler)
    if not exe or min(args.samples, args.timeout, args.startup_timeout) <= 0:
        parser.error("need an executable, positive samples and timeouts")
    args.whizzler = str(Path(exe).resolve())
    failures = False
    for case in args.case or CASES:
        try:
            result = run_case(args, case)
        except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
            result = dict(case=case, error=str(exc))
            failures = True
        else:
            if args.samples == 100 and not args.trace:
                failures |= not result["summary"]["passed"]
            failures |= not result["summary"]["valid"]
        print(json.dumps(result, allow_nan=False), flush=True)
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
