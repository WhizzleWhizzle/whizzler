#!/usr/bin/env python3
"""Exercise an installed driver, matching backend and daemon with live --patch.

Run python3 bench/test_live_phase2.py [--case async] on macOS arm64 or Linux
x86_64. Cargo fetch resolves Tokio once in a temporary copy. All live builds
are locked and offline. Set CARGO_NET_OFFLINE=true to use only cached crates.
"""
import argparse
from collections import deque
import json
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

FIXTURE = Path(__file__).resolve().parent / "workloads/live-phase2"
PATCH = re.compile(
    r"Patched live-phase2 \((\d+) boundaries, (\d+) widened, gen (\d+), PID (\d+) kept,"
)


def sample(plain=10, capture=9, route=30, raw=40, callback=50, concrete=60,
           unchecked=70, vtable=80, eight=255, nine=255):
    return [plain, capture, route, raw, callback, concrete, unchecked, vtable,
            *(eight + nine - 2 * i for i in range(8)), nine - 8]


# Last field is the exact boundary count or the expected reason for True Restart.
EDITS = {
    "phase1": ("    10\n", "    11\n", sample(plain=11), 1),
    "closure": ("delta + 3", "delta + _other", sample(capture=13), 1),
    "handler": ("    30\n", "    31\n", sample(route=31), 1),
    "eight": ("eight(x: u8)", "eight(x: u16)", sample(eight=65535), 8),
    "nine": ("nine(x: u8)", "nine(x: u16)", sample(nine=65535), "more than 8"),
    "raw": ("40", "41", sample(raw=41), "raw pointer"),
    "callback": ("|| 50", "|| 51", sample(callback=51), "function pointer"),
    "concrete": ("        60\n", "        61\n", sample(concrete=61), "concrete future"),
    "unsafe": ("new_unchecked(70)", "new_unchecked(71)", sample(unchecked=71), "unsafe"),
    "vtable": ("|| 80", "|| 81", sample(vtable=81), "vtable"),
}


class Session:
    def __init__(self, exe, work, env, timeout):
        self.work = work
        self.timeout = timeout
        self.events = queue.Queue()
        self.log = deque(maxlen=30)
        self.pid = None
        self.seq = 0
        self.generation = 0
        self.proc = subprocess.Popen(
            [exe, "live", "--patch", "--offline", "--locked", "--bin", "live-phase2"],
            cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        with self.proc.stdout as stream:
            for line in stream:
                self.events.put(line.strip())
        self.events.put(None)

    def wait(self, *expected):
        deadline = time.monotonic() + self.timeout
        found = {}
        while len(found) < len(expected):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"waiting for {set(expected) - found.keys()}")
            try:
                line = self.events.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"waiting for {set(expected) - found.keys()}") from None
            if line is None:
                raise RuntimeError("live exited early")
            self.log.append(line)
            if line.startswith("frame "):
                kind = "frame"
            elif "Escalating to True Restart:" in line:
                kind = "fallback"
            elif re.match(r"(Running|Switched|Patched) live-phase2\b", line):
                kind = line.split()[0]
            elif any(s in line for s in ("panicked at", "build failed", "rejected cutover",
                                         "exited (", "failed to start")):
                raise RuntimeError(line)
            else:
                continue
            if kind not in expected or kind in found:
                raise AssertionError(f"expected {expected}, got {line}")
            found[kind] = line
        return found

    def frame(self, line, expected, restart=False):
        _, pid, seq, reply = line.split(maxsplit=3)
        if restart:
            if pid == self.pid:
                raise AssertionError("True Restart reused the old PID")
            self.seq = 0
        elif self.pid is not None and pid != self.pid:
            raise AssertionError(f"app PID changed from {self.pid} to {pid}")
        if int(seq) != self.seq:
            raise AssertionError(f"expected frame {self.seq}, got {seq}")
        self.pid = pid
        self.seq += 1
        actual = json.loads(reply)
        if expected is None:
            return actual
        if actual != expected:
            if isinstance(actual, list) and isinstance(expected, list):
                for index, (got, want) in enumerate(zip(actual, expected)):
                    if got != want:
                        raise AssertionError(f"frame {seq} item {index}: {got} != {want}")
            raise AssertionError(f"frame {seq}: unexpected result {reply[:200]}")

    def send(self, command):
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def request(self, command, expected=None):
        self.send(command)
        return self.frame(self.wait("frame")["frame"], expected)

    def publish(self, file, text, boundaries, phase1=False, active=False):
        # Stage outside the watched tree, then publish one complete save.
        staged = self.work.parent / "next.rs"
        staged.write_text(text)
        staged.replace(self.work / "src" / file)
        if isinstance(boundaries, str):
            reason = self.wait("fallback")["fallback"]
            if boundaries not in reason.lower():
                raise AssertionError(f"expected {boundaries!r}, got {reason}")
            print(reason, flush=True)
            return
        progress = None
        if active:
            # The start frame already guarantees an old poll is on the stack.
            # A fast patch can win the race with this traffic checkpoint.
            self.send("progress")
            events = self.wait("frame", "Patched")
            progress = self.frame(events["frame"], None)
            line = events["Patched"]
        else:
            line = self.wait("Patched")["Patched"]
        match = PATCH.match(line)
        if not match:
            raise AssertionError(f"missing publication counts: {line}")
        slots, widened, generation, pid = map(int, match.groups())
        self.generation += 1
        if ((slots, generation, pid) != (boundaries, self.generation, int(self.pid))
                or (widened == 0) != phase1):
            raise AssertionError(f"unexpected patch decision: {line}")
        print(line, flush=True)
        return progress

    def close(self):
        self.proc.send_signal(signal.SIGINT)
        self.proc.stdin.close()
        try:
            code = self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        if code:
            raise RuntimeError(f"driver exited with {code}")


def stress(live, edits):
    source = (FIXTURE / "src/tasks.rs").read_text()
    if source.count("17") != 2:
        raise ValueError("expected one array length and one poll literal")
    expected = []
    for generation in range(edits + 1):
        stamp = 17 + 32 * generation
        if generation:
            before = live.request(f"start {stamp - 32} {stamp}")
            during = live.publish("tasks.rs", source.replace("17", str(stamp)), 2, active=True)
            after = live.request("stop")
            if not 0 < before < during < after:
                raise AssertionError(f"active traffic stalled: {before}, {during}, {after}")
            print(f"gen {generation} old poll held through a new batch, "
                  f"active task counts: {before}, {during}, {after}", flush=True)
        expected.extend([[stamp + 1 if i % 4 < 2 else 0, stamp] for i in range(64)])
        live.request("park", len(expected))
    # Every cohort, including the first patched slab, is still pending here.
    live.request("finish", expected)
    live.request("probe", sample())
    print(f"verified {len(expected)} poll/cancel and Drop pairs", flush=True)


def exercise(live, case, edits):
    # Either startup frame or supervisor readiness may arrive first.
    live.frame(live.wait("Running", "frame")["frame"], sample())
    if case == "async":
        stress(live, edits)
        return
    original = (FIXTURE / "src/logic.rs").read_text()
    old, new, expected, decision = EDITS[case]
    if original.count(old) != 1:
        raise ValueError(f"missing or ambiguous {case} edit")
    live.publish("logic.rs", original.replace(old, new), decision, phase1=case == "phase1")
    if isinstance(decision, str):
        live.frame(live.wait("Switched", "frame")["frame"], expected, restart=True)
    else:
        live.request("probe", expected)


def run_session(exe, work, env, timeout, action):
    live = Session(exe, work, env, timeout)
    try:
        action(live)
    except Exception:
        print("\n".join(live.log), flush=True)
        raise
    finally:
        live.close()


def build_ordinary(exe, work, env, timeout):
    subprocess.run(
        [exe, "build", "--offline", "--locked", "--bin", "live-phase2"],
        cwd=work, env=env, check=True, timeout=timeout,
    )
    binary = work / "target/debug/live-phase2"
    if not binary.is_file():
        raise AssertionError(f"missing built binary: {binary}")
    return binary


def assert_live_runtime(binary, expected, timeout, label):
    system = platform.system()
    if system == "Darwin":
        out = subprocess.check_output(["otool", "-L", str(binary)], text=True, timeout=timeout)
        linked = any("libwhizzler_core" in line for line in out.splitlines()[1:])
        sections = subprocess.check_output(["otool", "-l", str(binary)], text=True, timeout=timeout)
        slots = re.search(r"sectname\s+__wz_jt\s+segname\s+\S+\s+addr\s+\S+\s+size\s+(0x\w+)", sections)
    elif system == "Linux":
        out = subprocess.check_output(["readelf", "-d", str(binary)], text=True, timeout=timeout)
        linked = any("NEEDED" in line and "libwhizzler_core" in line for line in out.splitlines())
        sections = subprocess.check_output(["readelf", "-SW", str(binary)], text=True, timeout=timeout)
        slots = re.search(r"\]\s+wz_jt\s+PROGBITS\s+\S+\s+\S+\s+([0-9a-fA-F]+)", sections)
    else:
        raise RuntimeError(f"unsupported platform for runtime dependency check: {system}")
    if linked != expected:
        want = "depend on" if expected else "not depend on"
        raise AssertionError(f"{label} should {want} live runtime ({binary}):\n{out}")
    size = int(slots[1], 16) if slots else 0
    if size % 8 or bool(size) != expected:
        raise AssertionError(f"{label}: unexpected dispatch slot section size {size} in {binary}")


def verify_ordinary_output(binary, work, env, timeout):
    out = subprocess.check_output(
        [str(binary)], cwd=work, env=env, input="", text=True, timeout=timeout,
    ).strip()
    parts = out.split(maxsplit=3)
    if len(parts) != 4 or parts[0] != "frame" or parts[2] != "0" or json.loads(parts[3]) != sample():
        raise AssertionError(f"unexpected ordinary binary output: {out[:200]}")


def bump_mtime(path, after_ns):
    deadline = time.monotonic() + 5.0
    while path.stat().st_mtime_ns <= after_ns:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"mtime did not advance for {path}")
        time.sleep(0.02)
        os.utime(path, None)


def incremental_scope(binary, label):
    root = binary.parent / "incremental"
    scopes = {p.parents[2] for p in root.rglob("live_phase2-*/s-*/work-products.bin")}
    if len(scopes) != 1:
        raise AssertionError(f"{label}: expected one live_phase2 incremental directory, got {scopes}")
    return scopes.pop()


def run_mixed(exe, template, work, env, timeout, edits):
    logic = work / "src/logic.rs"
    # Keep incremental enabled even on the first, cold build.
    env = dict(env, CARGO_INCREMENTAL="1")
    binary = build_ordinary(exe, work, env, timeout)
    assert_live_runtime(binary, False, timeout, "initial ordinary build")
    verify_ordinary_output(binary, work, env, timeout)
    cold_scope = incremental_scope(binary, "ordinary before live")
    run_session(exe, work, env, timeout, lambda live: exercise(live, "phase1", edits))
    assert_live_runtime(binary, True, timeout, "live build")
    live_scope = incremental_scope(binary, "live before ordinary")
    if live_scope == cold_scope:
        raise AssertionError("ordinary and live builds used the same incremental directory")

    # Reverse: restore source without changing mtime, then run a fresh ordinary build.
    shutil.copy2(template / "src/logic.rs", logic)
    binary = build_ordinary(exe, work, env, timeout)
    assert_live_runtime(binary, False, timeout, "ordinary build after live")
    verify_ordinary_output(binary, work, env, timeout)
    # A cold Cargo build can use the unscoped root before the daemon is warm.
    # Compare the two warm ordinary builds on either side of live reuse.
    ordinary = incremental_scope(binary, "ordinary after live")
    if ordinary == live_scope or (cold_scope.name.startswith("wz-") and ordinary != cold_scope):
        raise AssertionError("ordinary build did not select its own incremental directory")

    # Live-to-live reuse with an mtime bump on unchanged source.
    run_session(
        exe, work, env, timeout,
        lambda live: live.frame(live.wait("Running", "frame")["frame"], sample()),
    )
    assert_live_runtime(binary, True, timeout, "live build before reuse")
    after_ns = max(binary.stat().st_mtime_ns, logic.stat().st_mtime_ns)
    shutil.copyfile(template / "src/logic.rs", logic)
    bump_mtime(logic, after_ns)
    run_session(exe, work, env, timeout, lambda live: exercise(live, "phase1", edits))
    assert_live_runtime(binary, True, timeout, "reused live build")
    if incremental_scope(binary, "live after reuse") != live_scope:
        raise AssertionError("live build did not reuse its own incremental directory")

    shutil.copy2(template / "src/logic.rs", logic)
    binary = build_ordinary(exe, work, env, timeout)
    assert_live_runtime(binary, False, timeout, "ordinary after live reuse")
    verify_ordinary_output(binary, work, env, timeout)
    if incremental_scope(binary, "ordinary after live reuse") != ordinary:
        raise AssertionError("warm ordinary build did not reuse its own incremental directory")


def lib_source(value):
    return f"pub fn some_function() -> u64 {{\n    {value}\n}}\n"


def exercise_cross_crate(live):
    live.frame(live.wait("Running", "frame")["frame"], sample())
    for value in (11, 10):
        live.publish("lib.rs", lib_source(value), 1, phase1=True)
        live.request("probe", sample(plain=value))


def run_cross_crate(exe, work, env, timeout):
    lib = work / "src/lib.rs"
    if lib.exists():
        raise ValueError(f"unexpected pre-existing {lib}")
    lib.write_text(lib_source(10))
    logic = work / "src/logic.rs"
    original = logic.read_text()
    if original.count("    10\n") != 1:
        raise ValueError("missing or ambiguous cross-crate plain expression")
    logic.write_text(original.replace("    10\n", "    live_phase2::some_function()\n"))
    run_session(exe, work, env, timeout, exercise_cross_crate)


def run_undo(exe, work, env, timeout):
    src = work / "src"
    entries = (src / "logic/entries.rs").read_text()

    def pair(f, g):
        return entries.replace("eight(5) + nine(5)", str(f)).replace("eight(6) + nine(6)", str(g))

    def expected(f, g, **kwargs):
        values = sample(**kwargs)
        values[13:15] = [f, g]  # entries::f and entries::g in the probe frame
        return values

    (src / "logic/entries.rs").write_text(pair(10, 20))
    (src / "lib.rs").write_text(lib_source(10))
    logic = (src / "logic.rs").read_text().replace("    10\n", "    live_phase2::some_function()\n")
    (src / "logic.rs").write_text(logic)

    def exercise_undo(live):
        live.frame(live.wait("Running", "frame")["frame"], expected(10, 20))

        def publish_pair(f, g, boundaries):
            live.publish("logic/entries.rs", pair(f, g), boundaries, phase1=True)
            live.request("probe", expected(f, g))

        publish_pair(11, 20, 1)
        publish_pair(10, 21, 2)  # One save must restore f and change g.
        publish_pair(10, 20, 1)

        # Keep f patched through a widened edit and its undo in another file.
        publish_pair(11, 20, 1)
        old, new, _, _ = EDITS["closure"]
        live.publish("logic.rs", logic.replace(old, new), 1)
        live.request("probe", expected(11, 20, capture=13))
        live.publish("logic.rs", logic, 1)
        live.request("probe", expected(11, 20))
        publish_pair(10, 21, 2)

        # Replayed binary paths must not mask an edit owned by the library.
        live.publish("lib.rs", lib_source(11), "mixed or ambiguous library sources")
        live.frame(live.wait("Switched", "frame")["frame"], expected(10, 21, plain=11), restart=True)

    run_session(exe, work, env, timeout, exercise_undo)


def exercise_private_undo(live):
    live.frame(live.wait("Running", "frame")["frame"], sample())
    source = (live.work / "src/logic.rs").read_text()
    old, new, expected, count = EDITS["eight"]
    live.publish("logic.rs", source.replace(old, new), count)
    live.request("probe", expected)
    live.publish("logic.rs", source, count)
    live.request("probe", sample())

    # Even after restoring the launch signature, all eight installed callers
    # still hold private copies. Replacing just the launch slot loses this edit.
    changed = source.replace("u64::from(!x)", "u64::from(!x) + 1", 1)
    live.publish("logic.rs", changed, count)
    live.request("probe", sample(eight=256))


def run_calling_roots(exe, work, env, timeout):
    path = work / "src/logic/entries.rs"
    source = path.read_text().replace("eight(5) + nine(5)", "g() + 1")
    source = source.replace("eight(6) + nine(6)", "20")
    path.write_text(source)

    def exercise_call(live):
        initial = sample()
        initial[13:15] = [21, 20]
        live.frame(live.wait("Running", "frame")["frame"], initial)
        # A direct call within the patch could bypass g's slot on later saves.
        changed = source.replace("g() + 1", "g() + 2").replace("    20\n", "    21\n")
        live.publish("logic/entries.rs", changed, "call between patch boundaries")
        expected = sample()
        expected[13:15] = [23, 21]
        live.frame(live.wait("Switched", "frame")["frame"], expected, restart=True)
        live.publish("logic/entries.rs", changed.replace("    21\n", "    22\n"), 1, phase1=True)
        expected[13:15] = [24, 22]
        live.request("probe", expected)

    run_session(exe, work, env, timeout, exercise_call)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whizzler", default="whizzler")
    parser.add_argument("--timeout", type=float, default=180, help="seconds per event")
    parser.add_argument("--edits", type=int, default=4, help="successive async patches (minimum 2)")
    cases = [*EDITS, "async", "mixed", "cross-crate", "undo", "private-undo", "calling-roots"]
    parser.add_argument("--case", action="append", choices=cases)
    args = parser.parse_args()
    exe = shutil.which(args.whizzler)
    if not exe or args.timeout <= 0 or args.edits < 2:
        parser.error("need a Whizzler executable, positive timeout and at least two edits")
    resolved = str(Path(exe).resolve())
    env = dict(os.environ, CARGO_TERM_COLOR="never", NO_COLOR="1", CARGO_PROFILE_DEV_OPT_LEVEL="0")
    for key in ("CARGO_TARGET_DIR", "CARGO_BUILD_BUILD_DIR", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "WHIZZLER_LIVE_DEBOUNCE",
                "WHIZZLER_LIVE_DISPATCH"):
        env.pop(key, None)
    print(platform.system(), platform.machine(), resolved, flush=True)
    with tempfile.TemporaryDirectory(prefix="wz-phase2-") as tmp:
        template = Path(tmp) / "template"
        shutil.copytree(FIXTURE, template, ignore=shutil.ignore_patterns("target", "Cargo.lock"))
        subprocess.run(["cargo", "fetch"], cwd=template, env=env, check=True, timeout=args.timeout)
        inputs = {p: (template / p).read_bytes() for p in ("Cargo.toml", "Cargo.lock")}
        for case in args.case or cases:
            print(f"running {case}", flush=True)
            # Reusing a patched target can skip recipe capture on the next startup.
            with tempfile.TemporaryDirectory(dir=tmp, prefix=f"{case}-") as case_dir:
                work = Path(case_dir) / "app"
                shutil.copytree(template, work, ignore=shutil.ignore_patterns("target"))
                if case == "mixed":
                    run_mixed(resolved, template, work, env, args.timeout, args.edits)
                elif case == "cross-crate":
                    run_cross_crate(resolved, work, env, args.timeout)
                elif case == "undo":
                    run_undo(resolved, work, env, args.timeout)
                elif case == "private-undo":
                    run_session(resolved, work, env, args.timeout, exercise_private_undo)
                elif case == "calling-roots":
                    run_calling_roots(resolved, work, env, args.timeout)
                else:
                    run_session(resolved, work, env, args.timeout,
                                lambda live: exercise(live, case, args.edits))
                for name, original in inputs.items():
                    if (work / name).read_bytes() != original:
                        raise AssertionError(f"live changed {name}")
            print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    main()
