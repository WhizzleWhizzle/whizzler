import errno
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cold_debug as cold


class ColdDebugTests(unittest.TestCase):
    STUB_TRACE = ("phase\trg\tlink\t2600\t2800\tid2\n"
                  "unit\trg\tx\tbin\t1400\t3000\tmiss\twhizzler-v2\tdepot\tid2\n"
                  "build\t1000\t3100\t0\n")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "src"
        self.source.mkdir()
        (self.source / "target").mkdir()
        self.trace = self.root / "trace.tsv"
        self.session = Mock()
        self.seen = []

        def command(subcmd, args, target_dir):
            self.assertFalse(target_dir.exists())
            self.assertFalse((target_dir.parent / "src" / "target").exists())
            self.seen.append(target_dir)
            (target_dir / "debug").mkdir(parents=True)
            (target_dir / "debug/rg").write_bytes(b"stub")
            return [subcmd, *args], {}

        self.session.build_command.side_effect = command

    def measure(self, label="whizzler", log="", code=0):
        result = subprocess.CompletedProcess([], code, "", log)
        with patch.object(cold.track, "create_tool_session", return_value=self.session), \
             patch.object(cold.subprocess, "run", return_value=result), \
             patch.object(cold, "check_transition"), patch.object(cold, "verify"):
            return cold.measure(label, self.source, {}, None, None, 8, self.trace)

    def test_default_and_baseline_use_same_command_and_fresh_targets(self):
        self.trace.write_text(self.STUB_TRACE + "phase\tfoo\tcold-wide\t1\t1\n")
        self.assertEqual(self.measure()["cold-wide"], ["foo"])
        args = self.session.build_command.call_args.args
        self.assertEqual(args, ("build", ["--locked", "-p", "ripgrep", "--bin", "rg"]))
        self.trace.write_text(self.STUB_TRACE)
        self.measure("baseline")
        self.assertEqual(args, self.session.build_command.call_args.args)
        self.assertNotEqual(*self.seen)
        self.assertTrue(all(not path.exists() for path in self.seen))

    def test_trace_pairs_overlapping_invocations_by_tag_and_rejects_hits(self):
        data = self.STUB_TRACE + ("phase\trg\tbackend\t1800\t2600\tid2\n"
                                  "phase\trg\tbackend\t1100\t1600\tid1\n"
                                  "unit\trg\tx\tlib\t1000\t1700\tmiss\twhizzler-v2\tdepot\tid1\n")
        rows = [line.split("\t") for line in data.splitlines()]
        first, second = cold.timeline(rows)
        self.assertEqual(first["backend_ms"], 0.5)
        self.assertNotIn("link_ms", first)
        self.assertEqual(second["pre_backend_ms"], 0.4)
        self.assertEqual(second["link_ms"], 0.2)
        rows[-1][6] = "hit"
        with self.assertRaisesRegex(RuntimeError, "depot hit"):
            cold.timeline(rows)

    def test_failed_build_or_unexpected_cold_routing_is_not_reported(self):
        self.trace.write_text("")
        for log, code in [("", 101), ("LLVM fallback", 0), ("", 0)]:
            with self.assertRaises(RuntimeError):
                self.measure(log=log, code=code)
        self.assertEqual(self.session.shutdown.call_count, 3)
        self.trace.write_text("phase\tfoo\tcold-metadata\t1\t1\n")
        with self.assertRaises(RuntimeError):
            self.measure("baseline")

    def test_wrong_search_output_is_rejected(self):
        with patch.object(cold.subprocess, "check_output", side_effect=[b"ripgrep 16.0.0", b"miss"]):
            with self.assertRaisesRegex(RuntimeError, "anchored"):
                cold.verify("rg", self.root, os.environ)

    def test_transition_rejects_stale_binary_and_preserves_command(self):
        core = self.source / "crates/core"
        core.mkdir(parents=True)
        (core / "main.rs").write_text("fn main() -> ExitCode { }")
        binary = self.root / "rg"
        binary.write_bytes(b"stale")
        with patch.object(cold.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run:
            with self.assertRaisesRegex(RuntimeError, "stale executable"):
                cold.check_transition(["whizzler", "build", "--locked"], self.source, {}, binary)
            self.assertEqual(run.call_args.args[0], ["whizzler", "build", "--locked"])

    def test_retries_shutdown_write_race_only(self):
        cleanup = shutil.rmtree
        calls = []

        def interrupted(root):
            calls.append(root)
            if len(calls) == 1:
                raise OSError(errno.ENOTEMPTY, "pending write")
            cleanup(root)

        with patch.object(cold.shutil, "rmtree", side_effect=interrupted), patch.object(cold.time, "sleep"):
            with cold.trial_directory() as tmp:
                self.assertTrue(tmp.is_dir())
        self.assertEqual(calls, [tmp, tmp])
        self.assertFalse(tmp.exists())


if __name__ == "__main__":
    unittest.main()
