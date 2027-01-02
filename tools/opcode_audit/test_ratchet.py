# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Unit tests for tools.opcode_audit.ratchet."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools.opcode_audit.ratchet import (
    apply_ratchet_update,
    diff_gap_set,
    empty_baseline,
    evaluate_report,
    load_baseline,
    render_markdown,
    save_baseline,
)


class RatchetTests(unittest.TestCase):
    def test_diff_gap_set_partitions_cleanly(self) -> None:
        diff = diff_gap_set(["b", "c"], ["a", "b"])
        self.assertEqual(diff["known_gaps"], ["b"])
        self.assertEqual(diff["regressions"], ["c"])
        self.assertEqual(diff["newly_fixed"], ["a"])

    def test_roundtrip_baseline_sorted_and_deduped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "expected_gaps.json"
            save_baseline(
                p,
                {
                    "ir_matrix": {"x86_64": ["z", "a", "a"], "arm64": ["m"]},
                    "intrinsics": {"gaps": ["k2", "k1"]},
                    "isa_diff": {"x86_64": ["f2", "f1"], "arm64": []},
                },
            )
            loaded = load_baseline(p)
            self.assertEqual(loaded["ir_matrix"]["x86_64"], ["a", "z"])
            self.assertEqual(loaded["intrinsics"]["gaps"], ["k1", "k2"])
            self.assertEqual(loaded["isa_diff"]["x86_64"], ["f1", "f2"])
            raw = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema_version"], 1)

    def test_evaluate_pass_regression_and_strict_ratchet(self) -> None:
        baseline = empty_baseline()
        baseline["ir_matrix"]["x86_64"] = ["x86_64|avx1_only|O0|VecMaskedLoad|V256_F32"]
        baseline["intrinsics"]["gaps"] = ["x86_64_v3|O0|_mm_foo"]
        baseline["isa_diff"]["arm64"] = ["arm64|SVE|fabs|fabs z0.s, p0/m, z1.s"]

        report = evaluate_report(
            ir_results={
                "x86_64": {
                    "total_cells": 100,
                    "passed": 99,
                    "expected_gaps": ["x86_64|avx1_only|O0|VecMaskedLoad|V256_F32"],
                    "unexpected_failures": [],
                    "elapsed_ms": 120,
                }
            },
            intrinsic_results={
                "total_intrinsics": 500,
                "total_passed": 500,
                "elapsed_s": 4.2,
                "gaps": [],
                "tiers": {
                    "x86_64_v3": {
                        "status": "ok",
                        "undefined_llvm_syms": [],
                        "invalid_disasm": [],
                    }
                },
            },
            isa_results={
                "arm64": {
                    "status": "ok",
                    "oracle": "arm_a64_xml",
                    "total_valid_forms": 1000,
                    "supported_forms": 999,
                    "missing_forms": ["arm64|SVE|fabs|fabs z0.s, p0/m, z1.s"],
                    "panics": [],
                }
            },
            baseline=baseline,
            elapsed_s=5.0,
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["regressions"], [])
        self.assertEqual(report["newly_fixed"], ["intrinsics: x86_64_v3|O0|_mm_foo"])
        md = render_markdown(report)
        self.assertIn("Newly Passing", md)
        self.assertIn("99/100 (99.0%)", md)

        strict = evaluate_report(
            ir_results=None,
            intrinsic_results={
                "total_intrinsics": 500,
                "total_passed": 500,
                "elapsed_s": 1.0,
                "gaps": [],
                "tiers": {},
            },
            isa_results=None,
            baseline=baseline,
            elapsed_s=1.0,
            strict_ratchet=True,
        )
        self.assertEqual(strict["status"], "FAIL")

    def test_update_baseline_preserves_unrun_layers(self) -> None:
        base = empty_baseline()
        base["isa_diff"]["x86_64"] = ["keep_me"]
        updated = apply_ratchet_update(
            base,
            ir_results={
                "x86_64": {"expected_gaps": ["g1"], "unexpected_failures": ["g2"]},
            },
            intrinsic_results=None,
            isa_results=None,
        )
        self.assertEqual(updated["ir_matrix"]["x86_64"], ["g1", "g2"])
        self.assertEqual(updated["isa_diff"]["x86_64"], ["keep_me"])

    def test_update_baseline_preserves_on_error_and_subset_arches(self) -> None:
        base = empty_baseline()
        base["isa_diff"]["x86_64"] = ["x86_64|SSE2|addpd|addpd xmm0, xmm1"]
        base["isa_diff"]["arm64"] = ["arm64|SVE|fabs|fabs z0.s, p0/m, z1.s"]
        base["intrinsics"]["gaps"] = [
            "arm64_neon_m1|O0|vaddq_f16",
            "arm64_neon_m4|O0|vaddq_f16",
            "x86_64_v3|O0|_mm256_maskload_ps",
        ]
        updated = apply_ratchet_update(
            base,
            ir_results=None,
            intrinsic_results={
                "gaps": ["arm64_neon_m1|O0|@bucket:neon_f16"],
                "tiers": {
                    "arm64_neon_m1": {"status": "ok", "opt_levels": {"O0": {}}},
                    "arm64_neon_m4": {"status": "error", "error": "boom", "opt_levels": {"O0": {}}},
                },
            },
            isa_results={
                "x86_64": {"status": "error", "error": "llvm-mc missing", "missing_forms": []},
                "arm64": {"status": "skipped_no_cache", "missing_forms": []},
            },
        )
        self.assertEqual(updated["isa_diff"]["x86_64"], base["isa_diff"]["x86_64"])
        self.assertEqual(updated["isa_diff"]["arm64"], base["isa_diff"]["arm64"])
        self.assertEqual(
            updated["intrinsics"]["gaps"],
            [
                "arm64_neon_m1|O0|@bucket:neon_f16",
                "arm64_neon_m4|O0|vaddq_f16",
                "x86_64_v3|O0|_mm256_maskload_ps",
            ],
        )

    def test_strict_ratchet_scoped_to_executed_tiers(self) -> None:
        base = empty_baseline()
        base["intrinsics"]["gaps"] = [
            "arm64_neon_m1|O0|@bucket:neon_f16",
            "x86_64_v3|O0|_mm256_maskload_ps",
        ]
        rep = evaluate_report(
            ir_results=None,
            intrinsic_results={
                "total_intrinsics": 100,
                "total_passed": 90,
                "elapsed_s": 1.0,
                "gaps": ["arm64_neon_m1|O0|@bucket:neon_f16"],
                "tiers": {
                    "arm64_neon_m1": {
                        "status": "ok",
                        "opt_levels": {"O0": {}},
                        "undefined_llvm_syms": [],
                        "invalid_disasm": [],
                    }
                },
            },
            isa_results=None,
            baseline=base,
            elapsed_s=1.0,
            strict_ratchet=True,
        )
        self.assertEqual(rep["status"], "PASS")
        self.assertEqual(rep["newly_fixed"], [])

    def test_skipped_coverage_fails_unless_allow_skipped(self) -> None:
        base = empty_baseline()
        base["intrinsics"]["gaps"] = [
            "arm64_neon_m1|O0|@bucket:neon_f16",
            "x86_64_v3|O0|_mm256_maskload_ps",
        ]
        for allow_skipped, expected in ((False, "FAIL"), (True, "PASS")):
            rep = evaluate_report(
                ir_results=None,
                intrinsic_results={
                    "total_intrinsics": 0,
                    "total_passed": 0,
                    "elapsed_s": 0.1,
                    "gaps": [],
                    "tiers": {
                        "arm64_sve2": {
                            "status": "skipped_missing_target",
                            "undefined_llvm_syms": [],
                            "invalid_disasm": [],
                        }
                    },
                },
                isa_results={
                    "arm64": {"status": "skipped_no_cache", "oracle": "arm_a64_xml"}
                },
                baseline=base,
                elapsed_s=0.1,
                strict_ratchet=True,
                allow_skipped=allow_skipped,
            )
            self.assertEqual(rep["status"], expected)
            self.assertEqual(rep["newly_fixed"], [])
            self.assertEqual(rep["regressions"], [])

    def test_mixed_ok_and_error_intrinsic_tiers_no_false_regressions(self) -> None:
        base = empty_baseline()
        base["intrinsics"]["gaps"] = [
            "arm64_neon_m1|O0|@bucket:neon_f16",
            "arm64_neon_m4|O0|@bucket:neon_f16",
        ]
        rep = evaluate_report(
            ir_results=None,
            intrinsic_results={
                "total_intrinsics": 100,
                "total_passed": 90,
                "elapsed_s": 1.0,
                "gaps": [
                    "arm64_neon_m1|O0|@bucket:neon_f16",
                    "arm64_neon_m4|O0|@bucket:neon_f16",
                ],
                "tiers": {
                    "arm64_neon_m1": {
                        "status": "ok",
                        "opt_levels": {"O0": {}},
                        "undefined_llvm_syms": [],
                        "invalid_disasm": [],
                    },
                    "arm64_neon_m4": {
                        "status": "error",
                        "error": "final recompile failed",
                        "opt_levels": {"O0": {}},
                        "undefined_llvm_syms": [],
                        "invalid_disasm": [],
                    },
                },
            },
            isa_results=None,
            baseline=base,
            elapsed_s=1.0,
        )
        self.assertEqual(rep["status"], "FAIL")
        self.assertEqual(rep["regressions"], [])
        self.assertTrue(any("arm64_neon_m4" in e for e in rep["errors"]))

    def test_verify_objects_fails_closed_when_tools_missing(self) -> None:
        from tools.opcode_audit import intrinsic_sweep as isw

        tc = isw.ToolchainInfo(
            rustc=Path("rustc"),
            sysroot=Path("."),
            rustc_version="test",
            core_arch_src=Path("."),
            plugin=Path("plugin.so"),
            core_lib=Path("core.so"),
            llvm_nm=None,
            llvm_objdump=None,
            base_env={},
        )
        tier = isw.TIERS[0]
        undef, invalid, tool_errs = isw._verify_objects(tc, tier, [Path("dummy.o")])
        self.assertEqual(undef, [])
        self.assertEqual(invalid, [])
        self.assertEqual(len(tool_errs), 2)
        self.assertTrue(any("llvm-nm" in e for e in tool_errs))
        self.assertTrue(any("llvm-objdump" in e for e in tool_errs))

    def test_verify_objects_arm64_literal_pool_and_tail_call_detection(self) -> None:
        from unittest import mock
        from tools.opcode_audit import intrinsic_sweep as isw

        tc = isw.ToolchainInfo(
            rustc=Path("rustc"),
            sysroot=Path("."),
            rustc_version="test",
            core_arch_src=Path("."),
            plugin=Path("plugin.so"),
            core_lib=Path("core.so"),
            llvm_nm=Path("/usr/bin/llvm-nm"),
            llvm_objdump=Path("/usr/bin/llvm-objdump"),
            base_env={},
        )
        disasm = "\n".join(
            [
                "0000000000000000 <fn_bad_with_backward_pool>:",
                "       0: 9c0000c0 \tldr\tq0, 0x18 <fn_bad_with_backward_pool+0x18>",
                "       8: deadbeef \t<unknown>",
                "       c: d65f03c0 \tret",
                "      18: 03020100 \t<unknown>",
                "      1c: 18ffff40 \tldr\tw0, 0x4 <fn_bad_with_backward_pool+0x4>",
                "0000000000000040 <fn_good_literal_pool>:",
                "      40: 9c000107 \tldr\tq7, 0x60 <fn_good_literal_pool+0x20>",
                "      44: d65f03c0 \tret",
                "\t\t...",
                "      60: 03020100 \t<unknown>",
                "      64: 17161514 \tb\t0xfffffffffc5882e4 <other+0xfffffffffc5852e0>",
                "0000000000000080 <fn_bad_cold_block>:",
                "      80: d65f03c0 \tret",
                "      84: deadbeef \t<unknown>",
                "      88: 94000000 \tbl\t0x88 <core_panic>",
            ]
        )

        def fake_run(cmd, **_kwargs):
            proc = mock.Mock()
            proc.returncode = 0
            proc.stderr = ""
            proc.stdout = "" if "llvm-nm" in cmd[0] else disasm
            return proc

        with mock.patch("tools.opcode_audit.intrinsic_sweep.subprocess.run", side_effect=fake_run):
            undef, invalid, tool_errs = isw._verify_objects(tc, isw.TIERS[0], [Path("a.o")])

        self.assertEqual(undef, [])
        self.assertEqual(tool_errs, [])
        self.assertTrue(any("fn_bad_with_backward_pool" in s for s in invalid), invalid)
        self.assertTrue(any("fn_bad_cold_block" in s for s in invalid), invalid)
        self.assertFalse(any("fn_good_literal_pool" in s for s in invalid), invalid)

    def test_errored_ir_and_isa_arches_do_not_emit_false_newly_fixed(self) -> None:
        base = empty_baseline()
        base["ir_matrix"]["arm64"] = ["arm64|baseline|O0|Add|F128"]
        base["isa_diff"]["x86_64"] = ["x86_64|SSE2|addpd|addpd xmm0, xmm1"]
        rep = evaluate_report(
            ir_results={
                "arm64": {
                    "total_cells": 0,
                    "passed": 0,
                    "expected_gaps": [],
                    "unexpected_failures": [],
                    "error": "compile failed",
                }
            },
            intrinsic_results=None,
            isa_results={
                "x86_64": {
                    "status": "error",
                    "oracle": "uops.info",
                    "total_valid_forms": 0,
                    "supported_forms": 0,
                    "missing_forms": [],
                    "panics": [],
                    "error": "asm_probe build failed",
                }
            },
            baseline=base,
            elapsed_s=0.1,
        )
        self.assertEqual(rep["status"], "FAIL")
        self.assertEqual(rep["newly_fixed"], [])
        self.assertEqual(len(rep["errors"]), 2)


if __name__ == "__main__":
    unittest.main()
