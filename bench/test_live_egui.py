"""Check an already mounted egui view with the installed dev live driver."""
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest

if __package__:
    from . import live_warm as warm
    from .live_probes import Probe
else:
    import live_warm as warm
    from live_probes import Probe


@unittest.skipUnless(__name__ == "__main__" or os.getenv("WZ_LIVE_TEST_DRIVER"),
                     "requires a matching installed driver, backend and daemon")
class LiveEguiTests(unittest.TestCase):
    def test_mounted_actions_undo_and_capture_change(self):
        exe = shutil.which(os.getenv("WZ_LIVE_TEST_DRIVER", "whizzler"))
        self.assertIsNotNone(exe, "put the installed whizzler on PATH")
        temp = tempfile.TemporaryDirectory(prefix="wz-live-egui-")
        self.addCleanup(temp.cleanup)
        work = Path(temp.name) / "app"
        shutil.copytree(warm.WORKLOADS / "live-egui", work, ignore=shutil.ignore_patterns("target"))
        probe = Probe("egui", work)
        cmd = [str(Path(exe).resolve()), "live", "--patch", "--locked", "--offline", *probe.args()]
        driver = warm.Driver(cmd, work, warm.live_env())
        self.addCleanup(driver.close)
        try:
            self.exercise(work, driver, probe)
        except Exception as exc:
            self.fail(f"{exc}\n" + "\n".join(driver.log))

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

        # Switched precedes retirement. Both processes inherit the same stdin.
        driver.deadline = time.monotonic() + 10
        while time.monotonic() < driver.deadline:
            try:
                os.kill(old_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            self.fail(f"previous egui process {old_pid} did not retire")
        driver.deadline = time.monotonic() + 10
        frame("click", 1, 3)
        frame("space", 2, 7)
        frame("idle", 3, 7)


if __name__ == "__main__":
    unittest.main()
