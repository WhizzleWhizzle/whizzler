#!/usr/bin/env python3
"""Unit tests for Whizzler's canonical benchmark CSVs and multi-sheet XLSX workbook."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import schema  # noqa: E402
import workbook  # noqa: E402


class TestCanonicalWorkbook(unittest.TestCase):
    def test_committed_csvs_match_schema(self) -> None:
        errors = workbook.validate_all(HERE)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_expected_row_counts(self) -> None:
        self.assertEqual(len(workbook.read_sheet_csv("00_summary", HERE)), 8)
        self.assertEqual(len(workbook.read_sheet_csv("01_compile_top100", HERE)), 100)
        self.assertEqual(len(workbook.read_sheet_csv("02_compile_workspaces25", HERE)), 25)
        self.assertEqual(len(workbook.read_sheet_csv("03_runtime_systems100", HERE)), 100)
        self.assertEqual(len(workbook.read_sheet_csv("04_runtime_algorithms200", HERE)), 200)
        self.assertEqual(len(workbook.read_sheet_csv("05_runtime_apps", HERE)), 20)

    def test_xlsx_structure_banners_and_formulas(self) -> None:
        xlsx_path = HERE / workbook.WORKBOOK_FILENAME
        self.assertTrue(xlsx_path.exists(), f"Missing {xlsx_path}")
        wb = openpyxl.load_workbook(xlsx_path, data_only=False)
        self.assertEqual(wb.sheetnames, [s.sheet_name for s in schema.SHEET_SPECS])

        for spec in schema.SHEET_SPECS:
            ws = wb[spec.sheet_name]
            self.assertEqual(ws.cell(1, 1).value, "/// WHAT WE'RE TESTING")
            headers = [ws.cell(2, c).value for c in range(1, len(spec.columns) + 1)]
            self.assertEqual(headers, spec.column_names)

        # Verify 00_summary uses live Excel formulas linked to child sheets
        summary_ws = wb["00_summary"]
        total_col = schema.SPECS_BY_NAME["00_summary"].column_names.index("total_targets") + 1
        meas_col = schema.SPECS_BY_NAME["00_summary"].column_names.index("measured_targets") + 1
        self.assertTrue(str(summary_ws.cell(3, total_col).value).startswith("=COUNTA('01_compile_top100'!"))
        self.assertTrue(str(summary_ws.cell(3, meas_col).value).startswith("=COUNTIF('01_compile_top100'!"))

    def test_upsert_roundtrip_updates_summary_and_xlsx(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wz-wb-test-") as tmp:
            td = Path(tmp)
            for spec in schema.SHEET_SPECS:
                shutil.copy2(HERE / spec.csv_name, td / spec.csv_name)

            workbook.upsert_rows(
                "01_compile_top100",
                [
                    {
                        "rank": 1,
                        "crate": "hashbrown",
                        "cargo_cold_debug_s": 1.250,
                        "whizzler_cold_debug_s": 0.625,
                        "cold_debug_x": 2.00,
                        "llvm_fallbacks": 0,
                        "undef_llvm_syms": 0,
                        "parity_ok": True,
                        "status": "verified",
                        "host": "Apple M4 Pro (macOS ARM64)",
                        "rustc": "1.101.0",
                        "commit": "47d215f3",
                        "measured_at": "2027-01-02",
                    }
                ],
                results_dir=td,
                rebuild=True,
            )

            self.assertEqual(workbook.validate_all(td), [])
            rows = workbook.read_sheet_csv("01_compile_top100", td)
            self.assertEqual(len(rows), 100)
            self.assertEqual(rows[0]["crate"], "hashbrown")
            self.assertEqual(rows[0]["status"], "verified")
            self.assertEqual(rows[0]["cold_debug_x"], "2.00")

            summary = {r["sheet"]: r for r in workbook.read_sheet_csv("00_summary", td)}
            self.assertEqual(summary["01_compile_top100"]["measured_targets"], "1")
            self.assertEqual(summary["01_compile_top100"]["wins"], "1")
            self.assertTrue((td / workbook.WORKBOOK_FILENAME).exists())


if __name__ == "__main__":
    unittest.main()
