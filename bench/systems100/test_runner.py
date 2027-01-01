"""Fast runner checks. The Cargo tests exercise the workloads themselves."""

import importlib.util
from pathlib import Path
import re
import subprocess
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("systems100_runner", ROOT / "__main__.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class RunnerTests(unittest.TestCase):
    def test_documented_cases(self):
        readme = (ROOT / "README.md").read_text()
        links = re.findall(r"\[`(\w+)`\]\((src/\w+\.rs)\)", readme)
        self.assertEqual([name for name, _ in links], list(suite.load_cases()))
        for name, path in links:
            group, case = name.split("_", 1)
            self.assertEqual(path, f"src/{group}.rs")
            self.assertIn(f"pub fn {case}(", (ROOT / path).read_text())

    def test_registry(self):
        cases = suite.load_cases()
        self.assertEqual(len(cases), 100)
        self.assertTrue(all(0 <= c < 2**64 for c in cases.values()))
        self.assertEqual(len(suite.select(cases, category="TOKIO")), 10)
        self.assertEqual(suite.select(cases, case="json_typed"), ["json_typed"])
        with self.assertRaises(ValueError):
            suite.select(cases, category="unknown")
        with self.assertRaises(ValueError):
            suite.select(cases, case="json")

    def test_alternate_and_normalize(self):
        engines = {"llvm": "a", "whizzler": "b"}
        # The first two calls are verification only. The timed pairs are AB and BA.
        with patch.object(suite, "run", side_effect=[
            (9, 99999), (9, 99999), (9, 1000), (9, 6000), (9, 2000), (9, 3000),
        ]) as run:
            result = suite.compare(engines, "case", 23, 2, 2, 42)
        self.assertEqual(result, (9, {"llvm": 1.0, "whizzler": 2.0}))
        self.assertEqual([c.args[0] for c in run.call_args_list], list("ababba"))

    def test_wrong_reference_fails_even_with_one_engine(self):
        with patch.object(suite, "run", return_value=(7, 123)):
            with self.assertRaisesRegex(ValueError, "expected 42"):
                suite.compare({"llvm": "a"}, "case", 17, 1, 0, 42)

    def test_differential_and_timed_drift(self):
        for bad_pass in (0, 1, 2):
            with self.subTest(bad_pass=bad_pass):
                answers = [(7, 100)] * (2 * bad_pass + 1) + [(8, 100)]
                with patch.object(suite, "run", side_effect=answers):
                    with self.assertRaisesRegex(ValueError, f"pass {bad_pass}"):
                        suite.compare({"llvm": "a", "whizzler": "b"}, "case", 1, 1, 2, 42)

    def test_invalid_output(self):
        for output in ("", "oops", "4 -1", "-1 0", "1 2 3"):
            with patch.object(subprocess, "check_output", return_value=output):
                with self.assertRaises(ValueError):
                    suite.run("binary", "case", 17, 1)

    def test_run_counters_and_sentinels(self):
        with patch.object(
            subprocess,
            "check_output",
            return_value="99 1234 50000 25000 4194304 in_process_macos\n",
        ):
            chk, ns, sample = suite.run_counters("binary", "case", 17, 1)
        self.assertEqual((chk, ns), (99, 1234))
        self.assertEqual(sample.instructions, 50000)
        self.assertEqual(sample.cycles, 25000)
        self.assertEqual(sample.peak_rss_bytes, 4194304)
        self.assertEqual(sample.source, "in_process_macos")

        with patch.object(
            subprocess,
            "check_output",
            return_value="99 1234 - - 2097152 in_process_linux_rusage\n",
        ):
            _, _, sample2 = suite.run_counters("binary", "case", 17, 1)
        self.assertIsNone(sample2.instructions)
        self.assertIsNone(sample2.cycles)
        self.assertEqual(sample2.peak_rss_bytes, 2097152)

    def test_invalid_counter_output(self):
        for output in ("", "1 2", "1 2 3 4 5", "1 2 -5 10 100 src", "-1 0 1 1 1 src"):
            with patch.object(subprocess, "check_output", return_value=output):
                with self.assertRaises(ValueError):
                    suite.run_counters("binary", "case", 17, 1)

    def test_compare_counters_rotation_and_normalization(self):
        hw = suite.hw_metrics.HwSample
        engines = {"llvm": "a", "whizzler": "b"}
        seq = [
            (9, 1000, hw(instructions=2000, cycles=1000, peak_rss_bytes=4096 * 1024, source="m")),
            (9, 1000, hw(instructions=1500, cycles=750, peak_rss_bytes=3072 * 1024, source="m")),
            (9, 1000, hw(instructions=1700, cycles=850, peak_rss_bytes=3072 * 1024, source="m")),
            (9, 1000, hw(instructions=2200, cycles=1100, peak_rss_bytes=4096 * 1024, source="m")),
        ]
        with patch.object(suite, "run_counters", side_effect=seq) as rc:
            res = suite.compare_counters(engines, "case", 17, 2, 2, 9)
        self.assertEqual([c.args[0] for c in rc.call_args_list], list("abba"))
        self.assertEqual(res["llvm"]["hw_instructions"], 1050.0)
        self.assertEqual(res["whizzler"]["hw_instructions"], 800.0)
        self.assertEqual(res["llvm"]["peak_rss_kb"], 4096.0)
        self.assertEqual(res["whizzler"]["peak_rss_kb"], 3072.0)

    def test_warmup_and_min(self):
        hw = suite.hw_metrics.HwSample
        seq = [(9, 1, hw(instructions=n)) for n in (1, 80, 60)]
        with patch.object(suite, "run_counters", side_effect=seq) as run:
            res = suite.compare_counters({"llvm": "a"}, "case", 17, 1, 2, 7,
                                         hw_warmup=1, hw_agg="min", hw_repeats=2)
        self.assertEqual([c.args[-1] for c in run.call_args_list], [2, 2, 2])
        self.assertEqual(res["llvm"]["hw_instructions"], 30)
        self.assertEqual(res["llvm"]["hw_runs"], 2)
        self.assertEqual(res["llvm"]["hw_scope"], "in_process")

    def test_callgrind_scope_and_repeat_parity(self):
        hw = suite.hw_metrics
        engines = {"llvm": "a", "whizzler": "b"}
        a, b = [hw.SubprocessOutcome(0, s, b"", hw.HwSample(200)) for s in (b"8 1", b"9 1")]
        with patch.object(hw, "measure_callgrind", return_value=a) as capture:
            res = suite.compare_counters(engines, "case", 17, 1, 1, 9, hw_backend="callgrind", hw_repeats=2)
            self.assertEqual(res["whizzler"]["hw_instructions"], 100)
            self.assertEqual(res["whizzler"]["hw_scope"], "work_trampoline")
            capture.assert_called_with(["b", "--callgrind", "case", "17", "2"],
                                       toggle_collect="wz_s100_work_trampoline")
            with self.assertRaisesRegex(ValueError, "expected 9"):
                suite.compare_counters(engines, "case", 17, 1, 1, 9, hw_backend="callgrind")
            capture.side_effect = [a, b]
            with self.assertRaisesRegex(ValueError, "expected 8"):
                suite.compare_counters(engines, "case", 17, 2, 1, 9, hw_backend="callgrind")

    def test_compare_counters_checksum_drift(self):
        hw = suite.hw_metrics.HwSample
        with patch.object(suite, "run_counters", return_value=(8, 100, hw(source="m"))):
            with self.assertRaisesRegex(ValueError, "counter pass 0"):
                suite.compare_counters({"llvm": "a"}, "case", 17, 1, 1, 9)


if __name__ == "__main__":
    unittest.main()
