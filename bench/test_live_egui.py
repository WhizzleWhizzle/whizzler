"""Check an already mounted egui view with the installed dev live driver."""
from collections import deque
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import live_report, live_warm as warm
    from .live_probes import Probe
else:
    import live_report
    import live_warm as warm
    from live_probes import Probe


COOPERATIVE_CASE = "restart-cooperative"
RUNNING_HANDOFF = re.compile(
    r"Running \S+ \(revision 1\) — readiness verified by handoff READY"
)


def cooperative_env(trace=False):
    env = warm.live_env(trace=trace)
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    return env


def check_headless_args(args):
    if args.count("--") != 1 or list(args[-2:]) != ["--", "--headless"]:
        raise ValueError(f"cooperative egui must pass -- --headless as argv[1], got {args!r}")


def _cooperative_unverified(row):
    if warm.unverified(row):
        return True
    status = row.get("status") or ""
    revision = row.get("revision")
    match = warm.SWITCH_STATUS.fullmatch(status)
    return (
        not match
        or type(revision) is not int
        or (match[1], match[2], match[3])
        != (str(revision), str(revision - 1), "verified by handoff READY")
    )


def verify_cooperative_startup(driver, probe, timeout):
    driver.deadline = time.monotonic() + timeout
    if driver.pending:
        raise AssertionError(f"unexpected pending events before startup: {driver.pending!r}")
    probe.start(driver.wait, False)
    frame0_ns = driver.received
    pid = probe.pid
    if type(pid) is not int or pid <= 0 or probe.count != 0:
        raise AssertionError(f"unexpected startup state pid={pid!r} count={probe.count!r}")
    frame1 = driver.wait("frame ")
    frame1_ns = driver.received
    expected_frame1 = f'frame {pid} 1 "Counter 1 (PID {pid})"'
    if frame1 != expected_frame1:
        raise AssertionError(f"expected {expected_frame1!r}, got {frame1!r}")
    status = driver.wait("Running ")
    status_ns = driver.received
    if not RUNNING_HANDOFF.fullmatch(status):
        raise AssertionError(f"unverified or mismatched startup status: {status!r}")
    if driver.pending:
        raise AssertionError(f"unexpected pending events before startup click: {driver.pending!r}")
    click_sent_ns = time.monotonic_ns()
    driver.send("click")
    frame2 = driver.wait("frame ")
    frame2_ns = driver.received
    expected_frame2 = f'frame {pid} 2 "Counter 2 (PID {pid})"'
    if frame2 != expected_frame2:
        raise AssertionError(f"expected {expected_frame2!r}, got {frame2!r}")
    if driver.pending:
        raise AssertionError(f"unexpected pending events after startup click: {driver.pending!r}")
    if not (frame0_ns <= frame1_ns <= status_ns <= click_sent_ns <= frame2_ns):
        raise AssertionError("non-monotonic startup clocks")
    return pid


def measure_cooperative_save(driver, probe, revision, work, timeout):
    alternate = revision % 2 == 0
    expected_count = 10 if alternate else 0
    old_pid = probe.pid
    row = dict(
        revision=revision,
        route="restart",
        status=None,
        status_ms=None,
        ready_frame_ms=None,
        retired_ms=None,
        refusal=None,
        route_ok=False,
        correct=False,
        pid=None,
        result=None,
        ms=None,
        eligible=False,
    )
    driver.refusal = None
    save_deadline = time.monotonic() + timeout
    driver.deadline = save_deadline
    phase = "pending before save"
    try:
        if driver.pending:
            raise AssertionError(f"unexpected pending events before save: {driver.pending!r}")
        saved = warm.save(work, probe.edit(alternate))

        phase = "pre-ready frame 0"
        probe.start(driver.wait, alternate)
        frame0_ns = driver.received
        pid = probe.pid
        if type(pid) is not int or pid <= 0 or pid == old_pid:
            raise AssertionError(f"unexpected PID transition {old_pid} -> {pid}")
        if probe.count != expected_count:
            raise AssertionError(f"expected initial count {expected_count}, got {probe.count}")

        phase = "pre-ready frame 1"
        frame1 = driver.wait("frame ")
        frame1_ns = driver.received
        expected_frame1 = f'frame {pid} 1 "Counter {expected_count + 1} (PID {pid})"'
        if frame1 != expected_frame1:
            raise AssertionError(f"expected {expected_frame1!r}, got {frame1!r}")
        row["ready_frame_ms"] = (frame1_ns - saved) / 1e6

        phase = "switch"
        status = driver.wait("Switched ")
        status_ns = driver.received
        row["status"] = status
        row["status_ms"] = (status_ns - saved) / 1e6
        row["refusal"] = driver.refusal
        match = warm.SWITCH_STATUS.fullmatch(status)
        if (not match
                or (match[1], match[2], match[3])
                != (str(revision), str(revision - 1), "verified by handoff READY")):
            raise AssertionError(f"unverified or mismatched switch status: {status!r}")
        row["route_ok"] = True

        phase = "retirement"
        warm.wait_for_retirement(old_pid, save_deadline)
        retired_ns = time.monotonic_ns()
        row["retired_ms"] = (retired_ns - saved) / 1e6

        phase = "pending before click"
        if driver.pending:
            raise AssertionError(f"unexpected pending events before click: {driver.pending!r}")

        phase = "post-switch click"
        click_sent_ns = time.monotonic_ns()
        driver.send("click")
        frame2 = driver.wait("frame ")
        frame2_ns = driver.received
        expected_frame2 = f'frame {pid} 2 "Counter {expected_count + 2} (PID {pid})"'
        if frame2 != expected_frame2:
            raise AssertionError(f"expected {expected_frame2!r}, got {frame2!r}")

        phase = "pending after click"
        if driver.pending:
            raise AssertionError(f"unexpected pending events after click: {driver.pending!r}")

        phase = "monotonic clocks"
        if not (saved <= frame0_ns <= frame1_ns <= status_ns <= retired_ns
                <= click_sent_ns <= frame2_ns):
            raise AssertionError(
                "non-monotonic clocks: "
                f"saved={saved} frame0={frame0_ns} frame1={frame1_ns} "
                f"status={status_ns} retired={retired_ns} "
                f"click_sent={click_sent_ns} frame2={frame2_ns}"
            )
        elapsed = (frame2_ns - saved) / 1e6
        if elapsed > timeout * 1000:
            raise TimeoutError("late response")
        row.update(correct=True, pid=pid, result=frame2, ms=elapsed, eligible=True)
    except (TimeoutError, RuntimeError, AssertionError, ValueError, OSError) as exc:
        row["error"] = f"{type(exc).__name__} {phase}: {exc}"
    return row


def cooperative_summary(rows, warmups=(), requested=None):
    limit = 3000
    planned = len(rows) if requested is None else requested
    complete = len(rows) == planned
    checked = [
        dict(r, eligible=bool(r["eligible"] and r["correct"] and r["route_ok"]
                              and not _cooperative_unverified(r)))
        for r in rows
    ]
    checked_warmups = [
        dict(r, eligible=bool(r["eligible"] and r["correct"] and r["route_ok"]
                              and not _cooperative_unverified(r)))
        for r in warmups
    ]
    p50 = warm.percentile(checked, 0.5) if complete else None
    p95 = warm.percentile(checked, 0.95) if complete else None
    valid = (
        complete
        and len(checked_warmups) == 2
        and all(r["eligible"] for r in (*checked_warmups, *checked))
    )
    passed = valid and p95 is not None and p95 < limit
    ok_ms = sorted(r["ms"] for r in checked if r["eligible"])
    observed = {}
    for field in ("ready_frame_ms", "status_ms", "retired_ms", "ms"):
        values = sorted(r[field] for r in checked if r.get(field) is not None)
        if values:
            observed[field] = dict(
                samples=len(values),
                p50=values[math.ceil(0.5 * len(values)) - 1],
                p95=values[math.ceil(0.95 * len(values)) - 1],
            )
    return dict(
        case=COOPERATIVE_CASE,
        samples=len(checked),
        planned=planned,
        complete=complete,
        valid=valid,
        correct=sum(r["correct"] for r in checked),
        misses=sum(not r["eligible"] or r["ms"] >= limit for r in checked) + (planned - len(checked)),
        unverified=sum(map(_cooperative_unverified, checked)),
        within_3s=sum(ms <= 3000 for ms in ok_ms),
        within_5s=sum(ms <= 5000 for ms in ok_ms),
        within_10s=sum(ms <= 10000 for ms in ok_ms),
        p50_ms=p50,
        p95_ms=p95,
        passed=passed,
        observed=observed,
    )


@unittest.skipUnless(__name__ == "__main__" or os.getenv("WZ_LIVE_TEST_DRIVER"),
                     "requires a matching installed driver, backend and daemon")
class LiveEguiTests(unittest.TestCase):
    def test_mounted_actions_undo_and_capture_change(self):
        self.run_app(cooperative=False)

    @unittest.skipUnless(os.getenv("WZ_LIVE_EGUI_HANDOFF") == "1", "opt-in handoff diagnostic")
    def test_cooperative_restart(self):
        self.run_app(cooperative=True)

    def run_app(self, *, cooperative):
        exe = shutil.which(os.getenv("WZ_LIVE_TEST_DRIVER", "whizzler"))
        self.assertIsNotNone(exe, "put the installed whizzler on PATH")
        temp = tempfile.TemporaryDirectory(prefix="wz-live-egui-")
        self.addCleanup(temp.cleanup)
        work = Path(temp.name) / "app"
        shutil.copytree(warm.WORKLOADS / "live-egui", work, ignore=shutil.ignore_patterns("target"))
        env = cooperative_env() if cooperative else warm.live_env()
        if cooperative:
            self.enable_handoff(work, env)
        probe = Probe("restart" if cooperative else "egui", work)
        if cooperative:
            check_headless_args(probe.args())
        cmd = [str(Path(exe).resolve()), "live", "--patch", "--locked", "--offline", *probe.args()]
        launched = time.monotonic_ns()
        driver = warm.Driver(cmd, work, env)
        self.addCleanup(driver.close)
        try:
            if cooperative:
                self.check_handoff(work, driver, probe, env, launched)
            else:
                self.exercise(work, driver, probe)
        except Exception as exc:
            self.fail(f"{exc}\n" + "\n".join(driver.log))

    def enable_handoff(self, work, env):
        # Only the diagnostic copy cooperates. Keep the frozen timing inputs intact.
        client = warm.WORKLOADS.parents[1] / "crates/whizzler-live"
        subprocess.run(["cargo", "add", "--offline", "--path", str(client)],
                       cwd=work, env=env, check=True)
        path = work / "src/headless.rs"
        source = path.read_text()
        loop = '''    let mut window = Window::default();
    let pid = std::process::id();
    let commands = std::iter::once(Ok("idle".to_owned())).chain(std::io::stdin().lines());
    for (seq, line) in commands.enumerate() {'''
        self.assertEqual(source.count(loop), 1)
        startup = r'''    let mut session = whizzler_live::HandoffSession::connect_from_env()
        .unwrap().expect("missing live handoff");
    if let Some(ckpt) = whizzler_live::Checkpoint::load_from_env(1).unwrap() {
        assert_eq!(ckpt.payload.as_slice(), b"egui-coop");
    }
    let mut window = Window::default();
    let pid = std::process::id();
    let commands = std::io::stdin().lines();
    window.send(&mut app, "idle");
    let initial = window.title.clone();
    println!("frame {pid} 0 \"{initial}\"");
    window.send(&mut app, "click");
    assert!([0, 10].into_iter().any(|n| initial == format!("Counter {n} (PID {pid})")
        && window.title == format!("Counter {} (PID {pid})", n + 1)));
    println!("frame {pid} 1 \"{}\"", window.title);
    std::io::Write::flush(&mut std::io::stdout()).unwrap();
    session.notify_ready().unwrap();
    let drain = session.spawn_control_loop(
        |gen_num| Ok(Some(whizzler_live::Checkpoint::new(1, gen_num, b"egui-coop".to_vec()))),
        || {},
    ).unwrap();
    for (seq, line) in (2_usize..).zip(commands) {
        if drain.is_draining() { break; }'''
        path.write_text(source.replace(loop, startup))

    def check_handoff(self, work, driver, probe, env, launched):
        startup_timeout = float(os.getenv("WZ_LIVE_EGUI_HANDOFF_STARTUP_TIMEOUT", "900"))
        verify_cooperative_startup(driver, probe, startup_timeout)
        startup_ms = (time.monotonic_ns() - launched) / 1e6
        raw_saves = os.getenv("WZ_LIVE_EGUI_HANDOFF_SAVES", "").strip()
        if not raw_saves:
            for revision in (2, 3):
                row = measure_cooperative_save(driver, probe, revision, work, 180)
                self.assertTrue(row["correct"], row)
                self.assertTrue(row["eligible"], row)
                self.assertTrue(row["refusal"], row)
            return

        samples = int(raw_saves)
        self.assertGreater(samples, 0)
        timeout = float(os.getenv("WZ_LIVE_EGUI_HANDOFF_TIMEOUT", "90"))
        binary = work / "target" / "debug" / probe.args()[1]
        size = binary.stat().st_size if binary.is_file() else None
        warmups = []
        for revision in (2, 3):
            row = measure_cooperative_save(driver, probe, revision, work, timeout)
            warmups.append(row)
            self.assertTrue(row["correct"] and row["eligible"], f"warm-up failed: {row}")
            self.assertTrue(row["refusal"], f"warm-up missing refusal: {row}")
        before = warm.snapshot(driver, probe)
        rows = []
        for revision in range(4, 4 + samples):
            row = measure_cooperative_save(driver, probe, revision, work, timeout)
            rows.append(row)
            if not row["correct"]:
                break
        after = warm.snapshot(driver, probe) if rows and rows[-1]["correct"] else {}
        tree = subprocess.run(
            ["cargo", "tree", "--locked", "--offline", "--prefix", "none",
             "--edges", "normal,build", "--format", "{p}"],
            cwd=work, env=env, capture_output=True, text=True, check=True,
        )
        packages = {line.removesuffix(" (*)") for line in tree.stdout.splitlines()}
        summary = cooperative_summary(rows, warmups=warmups, requested=samples)
        record = dict(
            summary=summary,
            rows=rows,
            warmups=warmups,
            trace=False,
            startup_ms=startup_ms,
            executable_bytes=size,
            workspace_packages=len(packages),
            host=platform.system(),
            arch=platform.machine(),
            before=before,
            after=after,
        )
        out = os.getenv("WZ_LIVE_EGUI_HANDOFF_OUT", "").strip()
        if out:
            out_path = Path(out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
        print(
            f"[cooperative-egui] samples={summary['samples']}/{summary['planned']} "
            f"correct={summary['correct']} unverified={summary['unverified']} "
            f"<=3s={summary['within_3s']} <=5s={summary['within_5s']} <=10s={summary['within_10s']} "
            f"p50/p95={summary['p50_ms']}/{summary['p95_ms']} ms",
            file=sys.stderr,
            flush=True,
        )
        self.assertTrue(summary["valid"], summary)

    def exercise(self, work, driver, probe):
        def frame(command, seq, count):
            driver.send(command)
            self.assertEqual(driver.wait("frame "),
                             f'frame {probe.pid} {seq} "Counter {count} (PID {probe.pid})"')

        def patch(generation, alternate):
            driver.deadline = time.monotonic() + 90
            saved = warm.save(work, probe.edit(alternate))
            status = driver.wait("Patched ")
            self.assertGreaterEqual(driver.received, saved)
            self.assertIsNone(driver.refusal)
            self.assertIn(f"gen {generation}, PID {probe.pid} kept,", status)

        driver.deadline = time.monotonic() + 900
        self.assertIn("(revision 1)", driver.wait("Running "))
        probe.start(driver.wait)
        driver.deadline = time.monotonic() + 10
        frame("click", 1, 1)
        frame("space", 2, 2)

        patch(1, True)
        frame("idle", 3, 2)
        frame("click", 4, 4)
        frame("space", 5, 6)

        patch(2, False)
        frame("idle", 6, 6)
        frame("space", 7, 7)
        frame("click", 8, 8)

        # Add persistent state to the mounted closure in a single Rust save.
        main = work / "src/main.rs"
        source = main.read_bytes()
        init = b"let mut count = 0;"
        action = b"count = action::increment(count);"
        self.assertEqual(source.count(init), 1)
        self.assertEqual(source.count(action), 1)
        changed = source.replace(init, init + b"\n    let mut bonus = 2_u64;")
        changed = changed.replace(
            action, b"count = action::increment(count) + bonus;\n                    bonus += 1;"
        )
        old_pid = probe.pid
        driver.deadline = time.monotonic() + 180
        saved = warm.save(work, {main: changed})
        self.assertIn("to revision 4 ", driver.wait("Switched "))
        self.assertTrue(driver.refusal)
        probe.start(driver.wait)
        self.assertGreaterEqual(driver.received, saved)

        warm.wait_for_retirement(old_pid, time.monotonic() + 10)
        driver.deadline = time.monotonic() + 10
        frame("click", 1, 3)
        frame("space", 2, 7)
        frame("idle", 3, 7)


class _FakeClock:
    def __init__(self, start_ns=0, step_ns=125_000_000, ns_overrides=()):
        self.now = start_ns
        self.step_ns = step_ns
        self.ns_overrides = deque(ns_overrides)
        self.deadline_fn = None

    def monotonic(self):
        return self.now / 1e9

    def monotonic_ns(self):
        return self.ns_overrides.popleft() if self.ns_overrides else self.now

    def advance_to(self, stamp_ns):
        if stamp_ns > self.now:
            self.now = stamp_ns

    def sleep(self, seconds):
        assert seconds > 0
        if self.deadline_fn is not None:
            assert seconds <= self.deadline_fn() - self.monotonic() + 1e-12
        self.now += self.step_ns


class _FakeEventQueue:
    def __init__(self, items, clock):
        self._items = deque(items)
        self._clock = clock

    def put(self, item):
        self._items.append(item)

    def get(self, timeout=None):
        if self._items:
            stamp, line = self._items.popleft()
            self._clock.advance_to(stamp)
            return stamp, line
        if timeout is not None and timeout > 0:
            self._clock.now += int(round(timeout * 1e9))
        raise queue.Empty


class _FakeProbe:
    FRAME0 = re.compile(r'^frame (\d+) 0 "Counter (\d+) \(PID (\d+)\)"$')

    def __init__(self, pid=21, count=0):
        self.pid = pid
        self.count = count

    def edit(self, alternate):
        return {Path("src/main.rs"): f"count={10 if alternate else 0}".encode()}

    def start(self, wait, alternate=False):
        line = wait("frame ")
        match = self.FRAME0.fullmatch(line)
        if not match or match[1] != match[3]:
            raise ValueError(f"unexpected frame 0: {line}")
        self.pid = int(match[1])
        self.count = int(match[2])


def _offline_driver(events=(), pending=(), clock=None, deadline=1.0):
    driver = warm.Driver.__new__(warm.Driver)
    driver.pending = list(pending)
    driver.stages = {}
    driver.log = deque(maxlen=20)
    driver.refusal = None
    driver.deadline = deadline
    driver.events = _FakeEventQueue(events, clock) if clock is not None else queue.Queue()
    if clock is None:
        for item in events:
            driver.events.put(item)
    return driver


class CooperativeEguiUnitTests(unittest.TestCase):
    def _run_save(self, *, revision=2, old_pid=21, new_pid=22, timeout=1.0, saved_ns=0,
                  events=None, pending=(), retire_at_ns=625_000_000,
                  post_click_frame="default", extra_post_click_pending=(), ns_overrides=()):
        count = 10 if revision % 2 == 0 else 0
        if events is None:
            events = [
                (125_000_000, f'frame {new_pid} 0 "Counter {count} (PID {new_pid})"'),
                (250_000_000, f'frame {new_pid} 1 "Counter {count + 1} (PID {new_pid})"'),
                (500_000_000, f"Switched live-egui to revision {revision} "
                              f"(draining revision {revision - 1}) "
                              "— readiness verified by handoff READY"),
            ]
        if post_click_frame == "default":
            post_click_frame = (
                875_000_000,
                f'frame {new_pid} 2 "Counter {count + 2} (PID {new_pid})"',
            )

        clock = _FakeClock(start_ns=saved_ns, ns_overrides=ns_overrides)
        driver = _offline_driver(events=events, pending=pending, clock=clock, deadline=-1.0)
        expected_deadline = saved_ns / 1e9 + timeout
        clock.deadline_fn = lambda: driver.deadline
        probe = _FakeProbe(pid=old_pid)
        order, clicks = [], []
        state = {"switched": False, "retired": False}

        def tracked_wait(prefix):
            self.assertAlmostEqual(driver.deadline, expected_deadline, places=9)
            line = warm.Driver.wait(driver, prefix)
            if line.startswith("Switched "):
                state["switched"] = True
                order.append("switched")
            elif line.startswith("frame "):
                seq = line.split()[2]
                order.append(f"frame{seq}")
            return line

        def send(text):
            self.assertAlmostEqual(driver.deadline, expected_deadline, places=9)
            clicks.append((text, state["switched"], state["retired"], clock.now))
            order.append(("send", text))
            for item in extra_post_click_pending:
                driver.events.put(item)
            if post_click_frame is not None:
                driver.events.put(post_click_frame)

        def check_pid(pid, sig):
            self.assertAlmostEqual(driver.deadline, expected_deadline, places=9)
            self.assertEqual((pid, sig), (old_pid, 0))
            if retire_at_ns is not None and clock.now >= retire_at_ns:
                state["retired"] = True
                order.append(("retired", pid))
                raise ProcessLookupError

        driver.wait = tracked_wait
        driver.send = send
        this_mod = sys.modules[__name__]
        with patch.object(warm, "save", return_value=saved_ns), \
                patch.object(warm, "time", clock), \
                patch.object(this_mod, "time", clock), \
                patch.object(warm, "os") as fake_os:
            fake_os.name = "posix"
            fake_os.kill.side_effect = check_pid
            row = measure_cooperative_save(driver, probe, revision, Path("/unused"), timeout)
        self.assertAlmostEqual(driver.deadline, expected_deadline, places=9)
        return row, clicks, order, driver, clock

    def test_rejects_running_or_switched_ahead_of_pre_ready_frames(self):
        switched = (
            "Switched live-egui to revision 2 (draining revision 1) "
            "— readiness verified by handoff READY"
        )
        for label, events, expected_phase in [
            ("switched before frame 0", [(100_000_000, switched)], "pre-ready frame 0"),
            (
                "switched before frame 1",
                [
                    (100_000_000, 'frame 22 0 "Counter 10 (PID 22)"'),
                    (200_000_000, switched),
                ],
                "pre-ready frame 1",
            ),
        ]:
            with self.subTest(label=label):
                row, clicks, _, _, _ = self._run_save(events=events)
                self.assertFalse(row["correct"])
                self.assertFalse(row["eligible"])
                self.assertEqual(clicks, [])
                self.assertIn(expected_phase, row["error"])
                self.assertIn("unexpected driver event", row["error"])

        running = "Running live-egui (revision 1) — readiness verified by handoff READY"
        for label, events in [
            ("running before frame 0", [(100_000_000, running)]),
            (
                "running before frame 1",
                [
                    (100_000_000, 'frame 21 0 "Counter 0 (PID 21)"'),
                    (200_000_000, running),
                ],
            ),
        ]:
            with self.subTest(label=label):
                clock = _FakeClock()
                driver = _offline_driver(events=events, clock=clock)
                probe = _FakeProbe(pid=None)
                this_mod = sys.modules[__name__]
                with patch.object(warm, "time", clock), patch.object(this_mod, "time", clock):
                    with self.assertRaisesRegex(RuntimeError, "unexpected driver event"):
                        verify_cooperative_startup(driver, probe, 1.0)

    def test_pre_ready_frame1_never_credited_as_post_switch_click(self):
        row, clicks, order, driver, _ = self._run_save()
        self.assertTrue(row["correct"], row)
        self.assertTrue(row["route_ok"])
        self.assertTrue(row["eligible"])
        self.assertEqual(row["pid"], 22)
        self.assertEqual(row["result"], 'frame 22 2 "Counter 12 (PID 22)"')
        self.assertEqual(row["ready_frame_ms"], 250.0)
        self.assertEqual(row["status_ms"], 500.0)
        self.assertEqual(row["retired_ms"], 625.0)
        self.assertEqual(row["ms"], 875.0)
        self.assertEqual(len(clicks), 1)
        self.assertEqual(clicks[0][:3], ("click", True, True))
        self.assertEqual(order, ["frame0", "frame1", "switched", ("retired", 21), ("send", "click"), "frame2"])
        self.assertEqual(driver.pending, [])

        # Missing post-switch frame 2 must time out instead of crediting pre-READY frame 1.
        missing, clicks2, _, _, _ = self._run_save(post_click_frame=None)
        self.assertFalse(missing["correct"])
        self.assertFalse(missing["eligible"])
        self.assertIsNone(missing["ms"])
        self.assertEqual(len(clicks2), 1)
        self.assertIn("post-switch click", missing["error"])

    def test_single_shared_save_deadline_and_monotonic_clocks(self):
        # Slow retirement exhausts the original save deadline without sending a click.
        stuck, clicks, _, _, _ = self._run_save(timeout=1.0, retire_at_ns=None)
        self.assertFalse(stuck["correct"])
        self.assertFalse(stuck["eligible"])
        self.assertEqual(clicks, [])
        self.assertIn("TimeoutError retirement:", stuck["error"])

        # Post-switch click arriving after timeout * 1000 ms fails as late response.
        late, _, _, _, _ = self._run_save(
            timeout=1.0,
            post_click_frame=(1_050_000_000, 'frame 22 2 "Counter 12 (PID 22)"'),
        )
        self.assertFalse(late["correct"])
        self.assertIn("late response", late["error"])

        # Non-monotonic timestamps fail in monotonic clocks.
        for label, overrides, events in [
            ("frame0 before saved", (), [
                (-1, 'frame 22 0 "Counter 10 (PID 22)"'),
                (250_000_000, 'frame 22 1 "Counter 11 (PID 22)"'),
                (500_000_000, "Switched live-egui to revision 2 (draining revision 1) "
                              "— readiness verified by handoff READY"),
            ]),
            ("retired before status", (400_000_000, 700_000_000), None),
            ("click_sent after frame2", (625_000_000, 900_000_000), None),
        ]:
            with self.subTest(label=label):
                bad, _, _, _, _ = self._run_save(events=events, ns_overrides=overrides)
                self.assertFalse(bad["correct"])
                self.assertFalse(bad["eligible"])
                self.assertIn("monotonic clocks", bad["error"])

    def test_rejects_bad_pid_revision_readiness_pending_and_counts(self):
        # PID reuse
        reused, clicks, _, _, _ = self._run_save(old_pid=21, new_pid=21)
        self.assertFalse(reused["correct"])
        self.assertEqual(clicks, [])
        self.assertIn("PID transition", reused["error"])

        # Bad Switched status variants
        for label, status in [
            ("wrong revision", "Switched live-egui to revision 9 (draining revision 1) — readiness verified by handoff READY"),
            ("wrong draining rev", "Switched live-egui to revision 2 (draining revision 9) — readiness verified by handoff READY"),
            ("unverified", "Switched live-egui to revision 2 (draining revision 1) — readiness unverified (process survived startup)"),
            ("tcp probe instead of handoff READY", "Switched live-egui to revision 2 (draining revision 1) — readiness verified by TCP probe"),
            ("doubled status", "Switched live-egui to revision 2 (draining revision 1) — readiness unverified; Switched live-egui to revision 2 (draining revision 1) — readiness verified by handoff READY"),
        ]:
            with self.subTest(status=label):
                events = [
                    (125_000_000, 'frame 22 0 "Counter 10 (PID 22)"'),
                    (250_000_000, 'frame 22 1 "Counter 11 (PID 22)"'),
                    (500_000_000, status),
                ]
                bad, clicks, _, _, _ = self._run_save(events=events)
                self.assertFalse(bad["correct"])
                self.assertFalse(bad["route_ok"])
                self.assertEqual(clicks, [])
                self.assertIn("switch:", bad["error"])

        # Non-empty pending: before save, before click (stray frame ahead of Switched), after click
        stale_before, clicks, _, _, _ = self._run_save(
            pending=[(50_000_000, 'frame 21 3 "Counter 3 (PID 21)"')]
        )
        self.assertFalse(stale_before["correct"])
        self.assertEqual(clicks, [])
        self.assertIn("pending before save", stale_before["error"])

        stray_before_click, clicks, _, _, _ = self._run_save(
            events=[
                (125_000_000, 'frame 22 0 "Counter 10 (PID 22)"'),
                (250_000_000, 'frame 22 1 "Counter 11 (PID 22)"'),
                (300_000_000, 'frame 22 9 "Counter 99 (PID 22)"'),
                (500_000_000, "Switched live-egui to revision 2 (draining revision 1) "
                              "— readiness verified by handoff READY"),
            ]
        )
        self.assertFalse(stray_before_click["correct"])
        self.assertEqual(clicks, [])
        self.assertIn("pending before click", stray_before_click["error"])

        stray_after_click, _, _, _, _ = self._run_save(
            extra_post_click_pending=[(860_000_000, "ready 99")]
        )
        self.assertFalse(stray_after_click["correct"])
        self.assertIn("pending after click", stray_after_click["error"])

        # Wrong alternating counts (0 on even rev 2; 10 on odd rev 3)
        for rev, bad_count in [(2, 0), (3, 10)]:
            with self.subTest(rev=rev, bad_count=bad_count):
                events = [
                    (125_000_000, f'frame 22 0 "Counter {bad_count} (PID 22)"'),
                    (250_000_000, f'frame 22 1 "Counter {bad_count + 1} (PID 22)"'),
                    (500_000_000, f"Switched live-egui to revision {rev} (draining revision {rev - 1}) "
                                  "— readiness verified by handoff READY"),
                ]
                bad, clicks, _, _, _ = self._run_save(revision=rev, events=events)
                self.assertFalse(bad["correct"])
                self.assertEqual(clicks, [])
                self.assertIn("pre-ready frame 0", bad["error"])

    def test_live_report_rejects_cooperative_case_and_summary_metrics(self):
        def make_row(rev, ms, readiness="verified by handoff READY"):
            return dict(
                revision=rev,
                route="restart",
                status=f"Switched live-egui to revision {rev} (draining revision {rev - 1}) "
                       f"— readiness {readiness}",
                status_ms=ms * 0.6,
                ready_frame_ms=ms * 0.5,
                retired_ms=ms * 0.8,
                refusal="non-patchable file `README.md` modified",
                route_ok=True,
                correct=True,
                pid=100 + rev,
                result=f'frame {100 + rev} 2 "Counter {12 if rev % 2 == 0 else 2} (PID {100 + rev})"',
                ms=ms,
                eligible=True,
            )

        warmups = [make_row(2, 1200.0), make_row(3, 1100.0)]
        rows = [make_row(rev, 2000.0 if rev < 8 else 4500.0) for rev in range(4, 14)]
        summary = cooperative_summary(rows, warmups=warmups, requested=10)
        self.assertEqual(summary["case"], COOPERATIVE_CASE)
        self.assertTrue(summary["valid"])
        self.assertFalse(summary["passed"])  # p95 is 4500 >= 3000
        self.assertEqual(summary["within_3s"], 4)
        self.assertEqual(summary["within_5s"], 10)
        self.assertEqual(summary["within_10s"], 10)
        self.assertEqual(summary["misses"], 6)
        self.assertEqual(summary["unverified"], 0)
        self.assertEqual(summary["observed"]["retired_ms"]["samples"], 10)

        # TCP probe must count as unverified and invalidate summary even if caller sets eligible=True.
        tcp_rows = [make_row(4, 500.0, readiness="verified by TCP probe")]
        tcp_summary = cooperative_summary(tcp_rows, warmups=warmups, requested=1)
        self.assertEqual(tcp_summary["unverified"], 1)
        self.assertFalse(tcp_summary["valid"])
        self.assertFalse(tcp_summary["passed"])

        # live_report.report must reject restart-cooperative on both required hosts.
        for host, arch in [("Darwin", "arm64"), ("Linux", "x86_64")]:
            run = dict(
                host=host,
                arch=arch,
                trace=False,
                summary=summary,
                rows=rows,
                warmups=warmups,
                before={},
                after={},
            )
            with self.subTest(host=host, arch=arch):
                with self.assertRaisesRegex(ValueError, "unexpected or duplicate case"):
                    live_report.report([run], lambda _: None)

    def test_fast_fail_events_headless_env_and_args(self):
        for bad_line in (
            "checkpoint failed (socket closed); keeping live-egui revision 2 active",
            "handoff socket error (permission denied)",
        ):
            with self.subTest(line=bad_line):
                driver = _offline_driver()
                with self.assertRaisesRegex(RuntimeError, re.escape(bad_line)):
                    driver.event(1, bad_line)

        with patch.dict(os.environ, {"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0"}):
            env = cooperative_env()
        self.assertNotIn("DISPLAY", env)
        self.assertNotIn("WAYLAND_DISPLAY", env)

        check_headless_args(["--bin", "live-egui", "--", "--headless"])
        for bad_args in (
            ["--bin", "live-egui"],
            ["--bin", "live-egui", "--", "--foo", "--headless"],
            ["--bin", "live-egui", "--", "--foo", "--", "--headless"],
            ["--bin", "live-egui", "--headless"],
        ):
            with self.subTest(args=bad_args):
                with self.assertRaises(ValueError):
                    check_headless_args(bad_args)

    def test_verify_cooperative_startup_paths(self):
        this_mod = sys.modules[__name__]
        running = "Running live-egui (revision 1) — readiness verified by handoff READY"

        def run_startup(events, *, pending=(), post_click=(400_000_000, 'frame 21 2 "Counter 2 (PID 21)"'),
                        extra_post=(), ns_overrides=()):
            clock = _FakeClock(ns_overrides=ns_overrides)
            driver = _offline_driver(events=events, pending=pending, clock=clock)
            probe = _FakeProbe(pid=None)
            clicks = []

            def send(text):
                clicks.append(text)
                for item in extra_post:
                    driver.events.put(item)
                if post_click is not None:
                    driver.events.put(post_click)

            driver.send = send
            with patch.object(warm, "time", clock), patch.object(this_mod, "time", clock):
                pid = verify_cooperative_startup(driver, probe, 1.0)
            return pid, clicks, driver

        good_events = [
            (100_000_000, 'frame 21 0 "Counter 0 (PID 21)"'),
            (200_000_000, 'frame 21 1 "Counter 1 (PID 21)"'),
            (300_000_000, running),
        ]
        pid, clicks, driver = run_startup(good_events)
        self.assertEqual(pid, 21)
        self.assertEqual(clicks, ["click"])
        self.assertEqual(driver.pending, [])

        with self.assertRaisesRegex(AssertionError, "unverified or mismatched startup status"):
            run_startup([
                good_events[0],
                good_events[1],
                (300_000_000, "Running live-egui (revision 1) — readiness unverified (process survived startup)"),
            ])
        with self.assertRaisesRegex(AssertionError, "pending events before startup"):
            run_startup(good_events, pending=[(50_000_000, "ready 99")])
        with self.assertRaisesRegex(AssertionError, "pending events before startup click"):
            run_startup([good_events[0], good_events[1], (250_000_000, "ready 99"), good_events[2]])
        with self.assertRaisesRegex(AssertionError, "pending events after startup click"):
            run_startup(good_events, extra_post=[(350_000_000, "ready 99")])
        with self.assertRaisesRegex(AssertionError, "non-monotonic startup clocks"):
            run_startup(good_events, ns_overrides=(500_000_000,))


if __name__ == "__main__":
    unittest.main()
