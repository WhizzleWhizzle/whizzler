"""Structural and integrity tests for bench/paired200/."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("paired200_runner", ROOT / "__main__.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class CounterTests(unittest.TestCase):
    def report(self, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            argv = ["paired200", "--engines", "llvm,whizzler", "--trials", "1", "--seed", "17", "18",
                    "--json", str(path), *flags]
            cases = [{"name": "case", "category": "test", "id": 1}]
            with patch.object(sys, "argv", argv), patch.object(suite, "load_manifest", return_value=cases), \
                    patch.object(suite, "prepare_tools"), patch.object(suite, "build_case",
                    return_value={"llvm": Path("a"), "whizzler": Path("b")}), \
                    patch.object(suite, "run_binary", return_value=(9, 2000)):
                suite.main()
            return json.loads(path.read_text())

    def test_native_passes_and_metadata(self):
        hw = suite.hw_metrics
        outputs = [hw.SubprocessOutcome(0, b"11 999999", b"", hw.HwSample(n, source="pmu"))
                   for n in (1, 1, 200, 180, 150, 220)] * 2
        with patch.object(hw, "measure_subprocess", side_effect=outputs) as capture:
            report = self.report("--hw-runs", "2", "--hw-warmup", "1", "--hw-agg", "min")
        calls = [c.args[0] for c in capture.call_args_list]
        self.assertEqual([c[0] for c in calls], list("ababba") * 2)
        self.assertTrue(all(c[2] == "10" for c in calls))
        row = report["rows"][0]
        self.assertEqual((row["repeat"], row["checksum"], row["median_us"]["whizzler"]), (1, 9, 2))
        wz = row["hw"]["whizzler"]
        self.assertEqual((wz["hw_instructions"], wz["hw_insns_vs_llvm"]), (15, 0.75))
        self.assertEqual(wz["hw_scope"], "process_external")
        self.assertEqual(report["summary"]["hw_meta"], {
            "backend": "native", "agg": "min", "warmup": 1, "repeats": 10,
            "source": "pmu", "instructions_supported": True,
        })

    def test_callgrind_once_per_binary_and_parity(self):
        hw = suite.hw_metrics
        out = hw.SubprocessOutcome(0, b"9 999999", b"", hw.HwSample(50, source="callgrind"))
        with patch.object(hw, "resolve_elf_symbol", side_effect=["sym_a", "sym_b"]) as resolve, \
                patch.object(hw, "measure_callgrind", return_value=out) as capture:
            report = self.report("--hw-backend", "callgrind", "--hw-runs", "1")
        self.assertEqual(resolve.call_count, 2)
        self.assertEqual([c.kwargs["toggle_collect"] for c in capture.call_args_list], ["sym_a", "sym_b"] * 2)
        self.assertEqual(capture.call_args.args[0], ["b", "18", "1"])
        self.assertEqual(report["rows"][1]["hw"]["whizzler"]["hw_scope"], "main_symbol")
        self.assertEqual(report["summary"]["hw_meta"]["source"], "callgrind")
        self.assertTrue(report["summary"]["hw_meta"]["instructions_supported"])

    def test_counter_drift_or_missing_instructions(self):
        hw = suite.hw_metrics
        a, b = [hw.SubprocessOutcome(0, s, b"", hw.HwSample()) for s in (b"10 1", b"11 1")]
        with patch.object(hw, "measure_subprocess", side_effect=[a, b]), self.assertRaisesRegex(ValueError, "expected 10"):
            self.report("--hw-runs", "1")
        with patch.object(hw, "measure_subprocess", return_value=a), self.assertRaisesRegex(ValueError, "expected 9"):
            self.report("--hw-runs", "1", "--hw-repeats", "1")
        with patch.object(hw, "measure_subprocess", return_value=a):
            self.assertFalse(self.report("--hw-runs", "1")["summary"]["hw_meta"]["instructions_supported"])
        with patch.object(hw, "measure_subprocess") as capture:
            for flags in ([], ["--verify-only", "--hw-runs", "1"]):
                self.assertNotIn("hw", self.report(*flags)["rows"][0])
            capture.assert_not_called()


class Paired200IntegrityTest(unittest.TestCase):
    def test_manifest_and_folders(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())
        self.assertEqual(len(manifest), 200)
        names = [e["name"] for e in manifest]
        self.assertEqual(len(set(names)), 200)

        for entry in manifest:
            name = entry["name"]
            folder = ROOT / name
            self.assertTrue(folder.is_dir(), f"Missing folder {name}")
            self.assertTrue((folder / "main.rs").is_file(), f"Missing main.rs in {name}")
            self.assertTrue((folder / "package.blood").is_file(), f"Missing package.blood in {name}")
            self.assertTrue(
                (folder / "src" / f"{name}.blood").is_file(),
                f"Missing src/{name}.blood in {name}",
            )
            self.assertTrue((folder / "README.md").is_file(), f"Missing README.md in {name}")
            self.assertIn(f"case_{name}", (folder / "main.rs").read_text())
            self.assertIn(f"case_{name}", (folder / "src" / f"{name}.blood").read_text())

    def test_no_csv_files(self):
        csvs = list(ROOT.rglob("*.csv"))
        self.assertEqual(csvs, [], f"Unexpected CSV files found: {csvs}")

    def test_readme_table_and_links(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())
        readme = (ROOT / "README.md").read_text()
        self.assertIn("| Name | Rust time | Blood time | Whizzler time |", readme)
        self.assertNotIn("overfitting", readme.lower())
        self.assertNotIn("validation", readme.lower())
        self.assertNotIn("tuning", readme.lower())
        for entry in manifest:
            self.assertIn(f"]({entry['name']}/)", readme)


if __name__ == "__main__":
    unittest.main()
