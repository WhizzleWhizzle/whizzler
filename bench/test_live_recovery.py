"""Run with an installed driver and a populated Cargo cache on either live platform."""
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import unittest

if __package__:
    from .live_probes import Probe
    from .live_warm import Driver, WORKLOADS, live_env, save
else:
    from live_probes import Probe
    from live_warm import Driver, WORKLOADS, live_env, save


class RecoveryDriver(Driver):
    expected_failure = None

    def event(self, stamp, line):
        if line and line.startswith("Rebuilding "):
            self.pending.append((stamp, line))
        if line and self.expected_failure and self.expected_failure.fullmatch(line):
            self.expected_failure = None
            self.log.append(line)
            self.pending.append((stamp, line))
            return
        super().event(stamp, line)


class CommandDriver(Driver):
    def event(self, stamp, line):
        super().event(stamp, line)
        if line and line.endswith("completed successfully, still watching for edits"):
            self.pending.append((stamp, line))


@unittest.skipUnless(__name__ == "__main__" or os.getenv("WZ_LIVE_TEST_DRIVER"),
                     "requires a matching installed driver, backend and daemon")
class CompletedCommand(unittest.TestCase):
    def test_one_shot_reexecutes_on_edit_and_undo(self):
        temp = tempfile.TemporaryDirectory(prefix="wz-command-")
        self.addCleanup(temp.cleanup)
        work = Path(temp.name) / "app"
        shutil.copytree(WORKLOADS / "live-apps", work, ignore=shutil.ignore_patterns("target"))
        cli = Probe("cli", work)
        exe = os.getenv("WZ_LIVE_TEST_DRIVER", "whizzler")
        d = CommandDriver([exe, "live", "--patch", "--locked", "--offline", *cli.args(),
                           "--", "--once", "2"], work, live_env())
        self.addCleanup(d.close)
        seen = set()
        for revision, price in enumerate((4703, 4704, 4703), 1):
            d.deadline = time.monotonic() + 90
            if revision > 1:
                save(work, cli.edit(revision == 2))
            line = d.wait("frame ")
            self.assertRegex(line, rf"^frame [1-9][0-9]* 1 {price}$")
            pid = int(line.split()[1])
            self.assertNotIn(pid, seen)
            seen.add(pid)
            note = d.wait("[wz note] live-cli (revision ")
            self.assertIn(f"(revision {revision}) completed successfully", note)
            self.assertIsNone(d.refusal)


@unittest.skipUnless(__name__ == "__main__" or os.getenv("WZ_LIVE_TEST_DRIVER"),
                     "requires a matching installed driver, backend and daemon")
class LiveRecovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="wz-recovery-")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "app"
        shutil.copytree(WORKLOADS / "live-apps", self.work, ignore=shutil.ignore_patterns("target"))
        self.cli = Probe("cli", self.work)
        self.price, self.original = next(iter(self.cli.edit(False).items()))
        env = live_env()
        exe = os.getenv("WZ_LIVE_TEST_DRIVER", "whizzler")
        cmd = [exe, "live", "--patch", "--locked", "--offline", *self.cli.args()]
        self.driver = d = RecoveryDriver(cmd, self.work, env)
        self.addCleanup(d.close)
        d.deadline = time.monotonic() + 900
        self.assertIn("(revision 1)", d.wait("Running "))
        self.cli.start(d.wait)
        self.cli.invoke(d.send, d.wait, False)
        d.deadline = time.monotonic() + 90

    def check_patch(self, status, generation):
        self.assertIsNone(self.driver.refusal)
        self.assertIn(f"gen {generation}, PID {self.cli.pid} kept,", status)

    def check_frame(self, line, totals):
        self.cli.seq += 1
        self.assertIn(line, [f"frame {self.cli.pid} {self.cli.seq} {n}" for n in totals])

    def check_prices(self, fee, rate):
        for units in (2, 0, 7):
            self.driver.send(str(units))
            self.check_frame(self.driver.wait("frame "), [fee + units * rate])

    def test_failed_rebuild_preserves_active_patch_then_undo(self):
        d = self.driver
        save(self.work, self.cli.edit(True))
        self.check_patch(d.wait("Patched "), 1)
        self.cli.invoke(d.send, d.wait, True)

        # Revision 3 must fail without consuming a patch generation.
        d.expected_failure = re.compile(
            r"\[wz warn\] revision 3 build failed "
            r"\(build exited with exit status: [1-9]\d*\); keeping active live-cli running"
        )
        save(self.work, {self.price: self.original.replace(b"2301", b"missing_fee")})
        self.assertEqual(d.wait("Rebuilding "),
                         f"Rebuilding live-cli revision 3 in background — PID {self.cli.pid} still running")
        d.wait("[wz warn] revision 3 build failed ")
        self.assertIsNotNone(d.refusal)
        self.cli.invoke(d.send, d.wait, True)
        self.check_prices(2302, 1201)

        d.refusal = None
        save(self.work, self.cli.edit(False))
        self.check_patch(d.wait("Patched "), 2)
        self.cli.invoke(d.send, d.wait, False)
        self.check_prices(2301, 1201)

    def test_failed_cutover_preserves_active_patch_then_undo(self):
        d = self.driver
        save(self.work, self.cli.edit(True))
        self.check_patch(d.wait("Patched "), 1)
        self.cli.invoke(d.send, d.wait, True)

        # A new static forces True Restart. Exit before printing ready or reading stdin.
        main = self.price.with_name("main.rs")
        original = main.read_bytes()
        entry = b"fn main() -> io::Result<()> {"
        self.assertEqual(original.count(entry), 1)
        failing = original.replace(
            entry,
            b"static STARTUP_EXIT: i32 = 37;\n\n" + entry
            + b"\n    if STARTUP_EXIT != 0 { process::exit(STARTUP_EXIT); }",
        )
        warning = (
            "[wz warn] revision 3 rejected cutover (successor exited early (exit status: 37)); "
            "keeping active live-cli running"
        )
        d.expected_failure = re.compile(re.escape(warning))
        save(self.work, {main: failing})
        d.wait(warning)
        self.assertTrue(d.refusal)
        self.check_prices(2302, 1201)

        d.refusal = None
        save(self.work, {main: original, **self.cli.edit(False)})
        self.check_patch(d.wait("Patched "), 2)
        self.check_prices(2301, 1201)

    @unittest.skipUnless(os.name == "posix", "requires Unix handoff sockets")
    def test_live_successor_closing_before_ready_preserves_state_then_edit_and_undo(self):
        d = self.driver
        main = self.price.with_name("main.rs")
        original = main.read_bytes()
        entry = b"fn main() -> io::Result<()> {"
        self.assertEqual(original.count(entry), 1)
        # A new static forces True Restart. Keep the socket alive for accept
        # on macOS, but deliver EOF after HELLO without sending READY.
        failing = original.replace(entry, b'''static HANDOFF_ENV: &str = "WHIZZLER_HANDOFF_SOCK";

fn main() -> io::Result<()> {
    if let Some(path) = env::var_os(HANDOFF_ENV) {
        use std::io::Write;
        let mut stream = std::os::unix::net::UnixStream::connect(path)?;
        let generation = env::var("WHIZZLER_LIVE_GENERATION").unwrap();
        writeln!(stream, "HELLO {} {generation}", process::id())?;
        stream.shutdown(std::net::Shutdown::Write)?;
        std::thread::sleep(std::time::Duration::from_secs(120));
        return Ok(());
    }''')
        warning = (
            "[wz warn] revision 2 rejected cutover (successor closed handoff before READY); "
            "keeping active live-cli running"
        )
        d.expected_failure = re.compile(re.escape(warning))
        save(self.work, {main: failing})
        d.wait(warning)
        self.assertTrue(d.refusal)
        self.check_prices(2301, 1201)

        d.refusal = None
        save(self.work, {main: original, **self.cli.edit(True)})
        self.check_patch(d.wait("Patched "), 1)
        self.check_prices(2302, 1201)
        save(self.work, self.cli.edit(False))
        self.check_patch(d.wait("Patched "), 2)
        self.check_prices(2301, 1201)

    def test_burst_only_publishes_last_save(self):
        d = self.driver
        for fee in (b"2311", b"2322", b"2333"):
            save(self.work, {self.price: self.original.replace(b"2301", fee)})
        save(self.work, self.cli.edit(True))

        # One outstanding request can cross the acknowledgement in either direction.
        allowed = (4703, 4704)
        while True:
            d.send("2")
            line = d.wait(("frame ", "Patched "))
            if line.startswith("Patched "):
                self.check_patch(line, 1)
                self.check_frame(d.wait("frame "), allowed)
                break
            self.check_frame(line, allowed)
            if line.endswith(" 4704"):
                allowed = (4704,)
            time.sleep(0.005)
        self.cli.invoke(d.send, d.wait, True)
        self.check_prices(2302, 1201)

    def test_burst_across_crates_never_publishes_one_edit_alone(self):
        d = self.driver
        rates = Probe("library", self.work)
        save(self.work, self.cli.edit(True))
        save(self.work, rates.edit(True))
        status = d.wait(("Patched ", "Switched "))
        if status.startswith("Switched "):
            self.assertIn("to revision 2 (draining revision 1)", status)
            self.cli.start(d.wait)
        else:
            self.check_patch(status, 1)
        # Two units distinguish old (4703), CLI only (4704), rates only (4705)
        # and both (4706). The first published version must contain both edits.
        self.check_prices(2302, 1202)

    def test_workspace_library_undo_then_inline_requires_restart(self):
        d = self.driver
        rates = Probe("library", self.work)
        for generation, alternate in enumerate((True, False, True), 1):
            save(self.work, rates.edit(alternate))
            self.check_patch(d.wait("Patched "), generation)
            self.check_prices(2301, 1202 if alternate else 1201)

        # Once the function can be inlined, a linked slot no longer proves
        # every consumer will execute the new code.
        path, original = next(iter(rates.edit(False).items()))
        save(self.work, {path: b"#[inline(always)]\n" + original})
        self.assertIn("to revision 5 ", d.wait("Switched "))
        self.assertIsNotNone(d.refusal)
        self.cli.start(d.wait)
        self.check_prices(2301, 1201)


if __name__ == "__main__":
    unittest.main()
