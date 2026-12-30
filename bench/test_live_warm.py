"""Regression tests for warm-save measurements. Run with python3 bench/test_live_warm.py."""
from pathlib import Path
import queue
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import live_pulse, live_pulse_action, live_warm as warm
else:
    import live_pulse
    import live_pulse_action
    import live_warm as warm


class WarmTests(unittest.TestCase):
    def test_diagnostics_cannot_credit_unverified_or_partial_runs(self):
        row = dict(correct=True, route_ok=True, eligible=False, ms=250, route="restart",
                   status="readiness unverified", status_ms=120, interactive_ms=240,
                   refusal="non-patchable file")
        failed = dict(correct=False, route_ok=False, eligible=False, ms=None)
        result = warm.summary("pulse-restart", [row, failed], warmups=[row], requested=100)
        detail = result["diagnostics"]
        self.assertEqual(detail["routes"], {"restart": 1, "no response": 1})
        self.assertEqual(detail["refusals"], {"non-patchable file": 1})
        self.assertEqual(detail["unverified"], 1)
        self.assertEqual(detail["incorrect"], 1)
        self.assertEqual(detail["observed"]["interactive_ms"], dict(samples=1, p50=240, p95=240))
        self.assertEqual(result["misses"], 2)
        self.assertIsNone(result["p95_ms"])
        self.assertFalse(result["passed"])

    def _measure_switch(self, *, case="restart", stuck=False, missing=None,
                        readiness="readiness verified by handoff READY", patched=False):
        driver, probe = Mock(spec=warm.Driver), Mock(pid=21)
        now = 0
        retired = False
        clicks = []

        def wait(prefix):
            nonlocal now
            if prefix == ("Switched ", "Patched "):
                now = driver.received = 750_000_000
                if patched:
                    return "Patched app (PID 21 kept)"
                return f"Switched app to revision 2 (draining revision 1) — {readiness}"
            if missing == ("click" if clicks else "frame 0"):
                raise TimeoutError("waiting for frame ")
            driver.received = now
            return f"frame {probe.pid} {len(clicks)}"

        def start(wait, alternate):
            probe.pid = 22
            wait("frame ")

        def invoke(send, wait, alternate):
            send("click")
            return wait("frame ")

        def check_pid(pid, sig):
            nonlocal retired
            self.assertEqual((pid, sig), (21, 0))
            if not stuck and now >= 875_000_000:
                retired = True
                raise ProcessLookupError

        def sleep(seconds):
            nonlocal now
            self.assertGreater(seconds, 0)
            self.assertLessEqual(seconds, driver.deadline - now / 1e9)
            now += 125_000_000  # Simulate scheduling delay without real sleeps.

        driver.wait.side_effect = wait
        driver.send.side_effect = lambda text: clicks.append((text, retired))
        probe.start.side_effect = start
        probe.invoke.side_effect = invoke
        with patch.object(warm, "save", return_value=0), patch.object(warm, "time") as clock, \
                patch.object(warm, "os") as process:
            process.name = "posix"
            process.kill.side_effect = check_pid
            clock.monotonic.side_effect = lambda: now / 1e9
            clock.monotonic_ns.side_effect = lambda: now
            clock.sleep.side_effect = sleep
            row = warm.measure(driver, probe, case, 2, None, 1)
        self.assertEqual(driver.deadline, 1)
        if patched or case not in ("egui", "restart"):
            process.kill.assert_not_called()
        return row, clicks, now

    def test_restart_click_waits_for_retirement_inside_save_time(self):
        for case, readiness, eligible in (
            ("restart", "readiness verified by handoff READY", True),
            ("restart", "readiness unverified (process survived startup)", False),
            ("egui", "readiness verified by handoff READY", False),
        ):
            with self.subTest(case=case, readiness=readiness):
                row, clicks, _ = self._measure_switch(case=case, readiness=readiness)
                self.assertEqual(clicks, [("click", True)])
                self.assertTrue(row["correct"], row)
                self.assertEqual(row["route_ok"], case == "restart")
                self.assertEqual(row["eligible"], eligible)
                self.assertEqual((row["status_ms"], row["ms"]), (750, 875))

    def test_stuck_predecessor_exhausts_original_deadline_without_click(self):
        row, clicks, now = self._measure_switch(stuck=True)
        self.assertEqual(clicks, [])
        self.assertEqual(now, 1_000_000_000)
        self.assertRegex(row["error"], r"TimeoutError .*retir")
        self.assertFalse(row["correct"])
        self.assertFalse(row["eligible"])
        self.assertIsNone(row["ms"])

    def test_restart_frame_timeouts_identify_the_missing_frame(self):
        for missing, expected in (("frame 0", []), ("click", [("click", True)])):
            with self.subTest(missing=missing):
                row, clicks, _ = self._measure_switch(missing=missing)
                self.assertEqual(clicks, expected)
                self.assertIn("TimeoutError", row["error"])
                self.assertIn(missing, row["error"].lower())
                self.assertFalse(row["correct"])
                self.assertFalse(row["eligible"])
                self.assertIsNone(row["ms"])

    def test_no_retirement_wait_for_egui_patch_or_cli_switch(self):
        for case, patched in (("egui", True), ("cli", False)):
            with self.subTest(case=case):
                row, _, now = self._measure_switch(case=case, patched=patched)
                self.assertTrue(row["correct"], row)
                self.assertEqual(row["eligible"], patched)
                self.assertEqual(now, 750_000_000)

    def test_pulse_restart_requires_action_and_verified_cutover(self):
        switched = "Switched Pulse to revision 2 (draining revision 1)"
        ready = switched + " — readiness verified by handoff READY"
        tcp = switched + " — readiness verified by TCP probe"
        for status, action, eligible in [
            (switched, True, False),
            (switched + " — readiness unverified (process survived startup)", True, False),
            (switched + " — READY", True, False),
            (ready + " pending", True, False),
            (ready, False, False),
            (ready, True, True),
            (tcp, True, True),
        ]:
            driver = Mock()
            driver.wait.return_value = status
            driver.received = time.monotonic_ns()
            probe = Mock(pid=21)
            probe.start.side_effect = lambda *_: setattr(probe, "pid", 22)
            probe.invoke.return_value = "Pulse pid=22 tick=1 interval=120s checks=1"
            with patch.object(warm, "save", return_value=driver.received), \
                    patch.object(live_pulse_action, "pause", return_value="Paused") as pause:
                if not action:
                    pause.side_effect = RuntimeError("no control")
                row = warm.measure(driver, probe, "pulse-restart", 2, None, 10)
                self.assertEqual(pause.call_args.args[:4], (driver.proc, 22, 21, 2))
                self.assertEqual(row["eligible"], eligible)
                self.assertEqual("interactive_ms" in row, action)
                self.assertEqual("action_error" in row, not action)
                self.assertEqual(warm.diagnostics([row], 3000)["unverified"],
                                 int(status not in (ready, tcp)))

    def test_verified_cutover_only_counts_for_the_named_revision(self):
        for signal in ("handoff READY", "TCP probe"):
            status = f"Switched app to revision 12 (draining revision 2) — readiness verified by {signal}"
            row = dict(route="restart", status=status, revision=12)
            self.assertFalse(warm.unverified(row))
            for other in (None, 1, 2, 13):
                self.assertTrue(warm.unverified(dict(row, revision=other)))

    def test_warmup_fallback_and_incomplete_run(self):
        success = dict(correct=True, eligible=True, route_ok=True, ms=40, route="patch")
        fallback = dict(success, route_ok=False, route="restart")
        result = warm.summary("cli", [success] * 100, warmups=[fallback, success])
        self.assertFalse(result["valid"])
        self.assertFalse(result["passed"])
        timeout = dict(success, eligible=False, correct=False, ms=None)
        result = warm.summary("cli", [success] * 19 + [timeout], requested=100)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["p95_ms"])

    def test_trace_requires_stages_from_this_revision(self):
        row = dict(correct=True, eligible=True, route_ok=True, ms=40, route="patch", revision=4)
        stages = dict.fromkeys(("scan", "debounce", "routing", "patch_pool", "rustc_unpruned",
                                "patch_select", "patch_verify", "patch_ack"), [1])
        for trace in ({}, {3: stages}, {4: {"scan": [1]}}):
            warm.attach_trace(row, trace)
            self.assertFalse(warm.summary("cli", [row], trace=True)["valid"])
        warm.attach_trace(row, {4: stages})
        self.assertTrue(warm.summary("cli", [row], trace=True)["valid"])

    def test_pulse_skips_in_flight_tick_but_rejects_pid_change(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            (work / "src").mkdir()
            (work / "src/cadence.rs").write_bytes(b"let seconds = 120;")
            probe = live_pulse.Pulse("pulse", work)
            lines = iter(["Pulse pid=42 tick=1 interval=120s checks=1",
                          "Pulse pid=42 tick=30 interval=120s checks=1",
                          "Pulse pid=42 tick=31 interval=90s checks=1",
                          "Pulse pid=63 tick=1 interval=120s checks=1"])
            def wait(_):
                return next(lines)
            probe.start(wait)
            self.assertIn("tick=1 ", probe.invoke(None, wait, False))
            self.assertIn("tick=31 ", probe.invoke(None, wait, True))
            with self.assertRaisesRegex(ValueError, "lost continuity"):
                probe.invoke(None, wait, False)

    def test_nearest_rank_and_strict_threshold(self):
        rows = [dict(correct=True, eligible=True, route_ok=True, ms=999, route="patch")
                for _ in range(100)]
        for row in rows[:5]:
            row["ms"] = 1000
        self.assertTrue(warm.summary("cli", rows)["passed"])
        self.assertFalse(warm.summary("cli", rows, trace=True)["passed"])
        self.assertFalse(warm.summary("cli", rows[5:])["passed"])
        rows[5]["ms"] = 1000
        self.assertFalse(warm.summary("cli", rows)["passed"])
        for row in rows:
            row.update(ms=3000, route="restart")
        self.assertFalse(warm.summary("restart", rows)["passed"])

    def test_unverified_counts_as_miss_and_incorrect_never_passes(self):
        rows = [dict(correct=True, eligible=True, route_ok=True, ms=100) for _ in range(100)]
        rows[0].update(correct=False, eligible=False, ms=None)
        self.assertFalse(warm.summary("cli", rows)["passed"])
        rows[0].update(correct=True, route_ok=False, ms=150)
        self.assertFalse(warm.summary("cli", rows)["passed"])
        for row in rows[:6]:
            row.update(correct=True, route_ok=True, eligible=False)
        result = warm.summary("restart", rows)
        self.assertEqual(result["misses"], 6)
        self.assertIsNone(result["p95_ms"])
        self.assertFalse(result["passed"])

    def test_trace_and_frame_before_switch(self):
        driver = warm.Driver.__new__(warm.Driver)
        driver.pending, driver.stages, driver.log = [], {}, []
        driver.deadline = time.monotonic() + 1
        driver.events = queue.Queue()
        for i, line in enumerate(["ready 10", "wz-live-trace rev=3 phase=build us=15",
                                  "wz-live-trace rev=2 phase=build us=6",
                                  "Switched app to revision 3"]):
            driver.events.put((i, line))
        self.assertIn("revision 3", driver.wait(("Switched ", "Patched ")))
        self.assertEqual(driver.received, 3)
        self.assertEqual(driver.wait("ready "), "ready 10")
        self.assertEqual(driver.stages, {2: {"build": [6]}, 3: {"build": [15]}})

    def test_atomic_save_leaves_no_temp_files_in_tree(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root) / "app"
            work.mkdir()
            edits = {work / "a": b"1", work / "b": b"2"}
            warm.save(work, edits)
            self.assertEqual({p: p.read_bytes() for p in work.iterdir()}, edits)


if __name__ == "__main__":
    unittest.main()
