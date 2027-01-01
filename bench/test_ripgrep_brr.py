"""Run with python3 -m unittest discover -s bench -p test_ripgrep_brr.py."""
import errno
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ripgrep_brr as brr


class RipgrepBenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "pristine"
        for name, anchor in brr.ANCHORS.items():
            path = self.src / name
            path.parent.mkdir(parents=True)
            path.write_text(anchor + "\n    body()\n}\n")

    def test_edits_replace_probes_and_only_lines_shifts_the_warm_library(self):
        clean, first, body, lines, top = brr.scenarios(self.src, 1)
        self.assertEqual(clean, ("clean", None, None, ()))
        self.assertEqual(first[2].replace(first[3][0], body[3][0]), body[2])
        self.assertEqual(lines[2].count("\n"), body[2].count("\n") + 1)
        self.assertEqual(lines[2].count("black_box"), 1)
        self.assertEqual(top[1], brr.MAIN)
        self.assertEqual(top[3][0], lines[3][0])
        self.assertIn(top[3][1], top[2])
        self.assertNotIn(top[3][1], list(brr.scenarios(self.src, 2))[-1][2])

    def test_executable_only_reuses_the_same_edit_without_library_changes(self):
        clean, top = brr.scenarios(self.src, 1, executable_only=True)
        full = list(brr.scenarios(self.src, 1))
        self.assertEqual(clean, full[0])
        self.assertEqual(top[0], "executable_first")
        self.assertEqual(top[1:3], full[-1][1:3])
        self.assertEqual(top[3], full[-1][3][1:])

    def test_cleanup_retries_late_writes_without_repeating_trial(self):
        remove = shutil.rmtree
        def late_write(path):
            if cleanup.call_count == 1:
                (path / "late").touch()
                raise OSError(errno.ENOTEMPTY, "worker wrote during cleanup")
            remove(path)

        with patch.object(shutil, "rmtree", side_effect=late_write) as cleanup, \
                patch.object(brr.time, "sleep"):
            with brr.trial_directory(self.root) as folder:
                self.assertTrue(folder.is_dir())
        self.assertEqual(cleanup.call_count, 2)
        self.assertFalse(folder.exists())

    def test_cleanup_reports_persistent_and_unrelated_errors(self):
        for code, attempts in ((errno.ENOTEMPTY, 5), (errno.EIO, 1)):
            with patch.object(shutil, "rmtree", side_effect=OSError(code, "failed")) as cleanup, \
                    patch.object(brr.time, "sleep"):
                with self.assertRaises(OSError) as raised:
                    with brr.trial_directory(self.root):
                        pass
            self.assertEqual(raised.exception.errno, code)
            self.assertEqual(cleanup.call_count, attempts)

    def test_bad_anchor_stops_before_build(self):
        for text in ("", brr.ANCHORS[brr.LIB] * 2):
            (self.src / brr.LIB).write_text(text)
            with self.assertRaisesRegex(ValueError, "edit site"):
                next(brr.scenarios(self.src, 1))

    def test_stale_binary_missing_either_probe_fails(self):
        binary = self.root / "rg"
        for present, missing in (("library", "main"), ("main", "library")):
            binary.write_bytes(present.encode())
            with self.assertRaisesRegex(RuntimeError, f"missing {missing}"):
                brr.validate(binary, ("library", "main"), self.root, {})

    def test_search_is_checked_even_after_version_and_marker_match(self):
        binary = self.root / "rg"
        binary.write_bytes(b"probe")
        version = f"ripgrep {brr.REPO.ref_label}\n".encode()
        with patch.object(subprocess, "check_output", side_effect=[version, b"wrong\n"]):
            with self.assertRaisesRegex(RuntimeError, "search output"):
                brr.validate(binary, ("probe",), self.root, {})

    def test_failed_build_or_fallback_cannot_report_a_time(self):
        session = brr.track.ToolSession("whizzler", self.root, {}, ["whizzler"], [], "matched", 3, None)
        for status, message in ((1, "build failed"), (0, "LLVM fallback")):
            result = subprocess.CompletedProcess([], status, "", message)
            with patch.object(subprocess, "run", return_value=result), patch.object(brr, "validate") as validate:
                with self.assertRaisesRegex(RuntimeError, message):
                    brr.measure(session, self.src, ())
                validate.assert_not_called()

    def test_paired_commands_inputs_isolation_and_order(self):
        calls = []

        def session(tool, home, env, extra, bins, mode, jobs, work):
            self.assertEqual(extra, {"WHIZZLER_STRICT": "1"} if tool == "whizzler" else {})
            self.assertNotIn("CARGO_PROFILE_DEV_DEBUG", env)
            return brr.track.ToolSession(tool, home, extra, [tool], [], mode, jobs, bins)

        def run(cmd, cwd, env, **kwargs):
            sources = tuple((cwd / name).read_bytes() for name in brr.ANCHORS)
            calls.append((cmd, env["CARGO_TARGET_DIR"], sources))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch("builtins.print"), patch.object(brr.track, "create_tool_session", session), \
                patch.object(subprocess, "run", run), patch.object(brr, "validate") as validate:
            rows = []
            for trial in (1, 2):
                rows.extend(brr.paired_trial(self.src, self.root / str(trial), trial, 3, None, {}))
        self.assertEqual(len(rows), 20)
        self.assertEqual(validate.call_count, len(rows))
        self.assertEqual(len({target for _, target, _ in calls}), 4)
        for index in range(0, len(calls), 2):
            a, b = calls[index:index + 2]
            self.assertEqual((a[0][0], b[0][0]), brr.TOOLS if index < 10 else brr.TOOLS[::-1])
            self.assertEqual(a[0][1:], ["build", "--offline", "-j", "3", "--locked",
                                         "-p", "ripgrep", "--bin", "rg"])
            self.assertEqual(a[0][1:], b[0][1:])
            self.assertNotEqual(a[1], b[1])
            self.assertEqual(a[2], b[2])
        self.assertEqual(calls[0][2], calls[10][2])
        self.assertEqual(calls[6][2][0], calls[8][2][0])
        self.assertNotEqual(calls[6][2][1], calls[8][2][1])
        self.assertNotIn("black_box", (self.src / brr.LIB).read_text())

    def test_speedups_use_separate_medians(self):
        rows = [
            dict(scenario=case, tool=tool, seconds=t)
            for case, cargo, whizzler in (("clean", [8, 12], [5, 5]), ("warm", [1, 2], [3, 3]))
            for tool, times in (("cargo", cargo), ("whizzler", whizzler))
            for t in times
        ]
        result = brr.summarize(rows)
        self.assertEqual(result["clean"]["speedup"], 2)
        self.assertEqual(result["warm"]["speedup"], 0.5)
        self.assertNotIn("brr_vs_whizzler", result["warm"])

    def test_three_way_runs_real_launcher_with_identical_inputs(self):
        orders = [brr.tool_order(i, True) for i in range(1, 7)]
        self.assertEqual(len(set(orders)), 6)
        for order in orders:
            self.assertCountEqual(order, ("cargo", "whizzler", "brr"))

        def session(tool, home, env, extra, bins, mode, jobs, work):
            self.assertEqual(env["CARGO_PROFILE_DEV_DEBUG"], "line-tables-only")
            return brr.track.ToolSession(tool, home, extra, [tool], [], mode, jobs, bins)

        calls = []
        def measure(s, work, markers):
            cmd, env = s.build_command("build", brr.BUILD_ARGS, target_dir=s.iso_dir / "target")
            calls.append((cmd, env["CARGO_TARGET_DIR"], markers,
                          [(work / path).read_bytes() for path in brr.ANCHORS]))
            return {"cargo": 4, "whizzler": 2, "brr": 1}[s.tool]

        with patch("builtins.print"), patch.object(brr.track, "create_tool_session", session), \
                patch.object(brr, "measure", measure):
            rows = brr.paired_trial(self.src, self.root / "three", 1, 4, None, {}, Path("/kit/brr"))
        self.assertEqual(len(rows), 15)
        for i in range(0, 15, 3):
            group = calls[i:i + 3]
            self.assertEqual([c[0][0] for c in group], ["cargo", "whizzler", "/kit/brr"])
            self.assertEqual(len({c[1] for c in group}), 3)
            for cmd, _, markers, sources in group:
                self.assertEqual(cmd[1:], group[0][0][1:])
                self.assertEqual((markers, sources), group[0][2:])
        for times in brr.summarize(rows).values():
            self.assertEqual(times["brr_speedup"], 4)
            self.assertEqual(times["speedup"], 2)
            self.assertEqual(times["brr_vs_whizzler"], 2)


if __name__ == "__main__":
    unittest.main()
