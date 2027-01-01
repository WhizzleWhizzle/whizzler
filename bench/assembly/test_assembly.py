"""Unit tests for the assembly reader and comparison checks. No backend required."""
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import disasm

bench = runpy.run_path(str(Path(__file__).with_name("__main__.py")))


class AssemblyTest(unittest.TestCase):
    def test_arm64_symbols_and_offsets(self):
        lines = """
sample: file format mach-o arm64
Disassembly of section __TEXT,__text:
0000000100000010 <_wz_count>:
100000010: 3ce96811    ldr q17, [x0, x9]
100000014: 54ffff01    b.ne 0x100000010 <_wz_count>
100000018: ffffffff    <unknown>
10000001c: 12345678    .long 0x12345678
Disassembly of section __TEXT,__stubs:
100000020: 94000000    bl 0x0
0000000100000024 <<foo::Test<u8>>::find>:
100000024: d65f03c0    ret
"""
        first, last = disasm.functions(lines.splitlines())
        self.assertEqual(first[:2], ("_wz_count", 0x100000010))
        self.assertEqual(last[0], "<foo::Test<u8>>::find")
        body = first[2]
        stats = disasm.summary(body)
        self.assertEqual((stats["bytes"], stats["instructions"], stats["unknown"]), (16, 2, 2))
        self.assertEqual((stats["branches"], stats["calls"]), (1, 0))
        self.assertEqual(body[1].offset, 4)
        self.assertEqual(body[1].normalized(), "b.ne <_wz_count>")
        self.assertIn("13  +0004", disasm.annotated(body, {4: 13}))

    def test_x86_variable_length_retains_branch_offsets(self):
        lines = """
0000000000001000 <wz_find>:
  1000: 48 89 d8              movq %rbx, %rax
  1003: 75 02                 jne 0x1007 <wz_find+0x7>
  1005: ff d0                 callq *%rax
  1007: c3                    retq
"""
        _, _, body = next(disasm.functions(lines.splitlines()))
        self.assertEqual([i.offset for i in body], [0, 3, 5, 7])
        self.assertEqual(body[1].normalized(), "jne <wz_find+0x7>")
        stats = disasm.summary(body)
        self.assertEqual((stats["bytes"], stats["branches"], stats["calls"]), (8, 1, 1))

    def test_link_padding_must_be_absent_from_the_original_object(self):
        ret = disasm.Instruction(0, "d65f03c0", "ret", "")
        zero = disasm.Instruction(4, "00000000", "udf", "#0x0")
        trap = disasm.Instruction(4, "d4200000", "brk", "#0x0")
        self.assertEqual(disasm.kernel_extent([ret, zero], [ret]), ([ret], 4))
        self.assertEqual(disasm.kernel_extent([ret, trap], [ret]), ([ret, trap], 0))
        for original in [[], [ret, zero], [trap]]:
            self.assertEqual(disasm.kernel_extent([ret, zero], original), ([ret, zero], 0))
        a = disasm.Instruction(0, "90000000", "adrp", "x0, 0")
        b = disasm.Instruction(0, "90000020", "adrp", "x0, 4096")
        end = disasm.Instruction(4, ret.encoding, "ret", "")
        pad = disasm.Instruction(8, zero.encoding, zero.op, zero.args)
        self.assertEqual(disasm.kernel_extent([b, end, pad], [a, end]), ([b, end], 4))
        self.assertEqual(disasm.kernel_extent([a, zero], [a]), ([a, zero], 0))

    def test_compare_distinguishes_code_changes_from_moves_and_name_collisions(self):
        def symbol(name, digest, address):
            return dict(symbol=name, bytes=4, instructions=1, assembly_sha256=digest, address=address)

        before = [symbol("moved", "a", "10"), symbol("edited", "b", "14"),
                  symbol("gone", "b", "18"), symbol("alias", "c", "1c")]
        after = [symbol("moved", "a", "20"), symbol("edited", "d", "24"),
                 symbol("new", "b", "28"), symbol("alias", "c", "2c"), symbol("alias", "c", "30")]
        status = {row["symbol"]: row["status"] for row in disasm.changes(before, after)}
        self.assertEqual(status, {"moved": "same", "edited": "changed", "gone": "removed",
                                  "new": "added", "alias": "ambiguous"})

    def test_sample_matches_only_unique_leaf_symbols_in_the_right_build(self):
        report = """
Call graph:
  404 hot  (in test-bin) + 1,2,...
Sort by top of stack, same collapsed (when >= 5):
        hot  (in test-bin)        31
        read  (in libsystem_kernel.dylib)        12
        cold  (in test-bin)        6
Binary Images:
       0x100000 - 0x110000 +test-bin (0) <ABCDE> /bin/test-bin
"""
        nm = "0010 T _hot\n0011 T _read\n0012 t _cold\n0030 t _cold"
        rows = disasm.top_of_stack(report, "abcde", nm)
        self.assertEqual(rows, [(31, "test-bin", "hot", 16),
                                (12, "libsystem_kernel.dylib", "read", None),
                                (6, "test-bin", "cold", None)])
        with self.assertRaisesRegex(ValueError, "UUID"):
            disasm.top_of_stack(report, "bad", nm)
        with self.assertRaisesRegex(ValueError, "no collapsed"):
            disasm.top_of_stack("Binary Images:" + report.split("Binary Images:")[1], "abcde", nm)


class MeasurementTest(unittest.TestCase):
    def test_native_warmup_and_min(self):
        args = SimpleNamespace(size=64, hw_runs=2, hw_warmup=1, hw_backend="native", hw_agg="min")
        run = bench["measure_counters"]
        outputs = [SimpleNamespace(stdout=f"wz_sum\t1\t42\t{n}\t6\t1024\tpmu\n".encode())
                   for n in (1, 80, 60)]
        with patch.dict(run.__globals__, invoke=lambda cmd, env: outputs.pop(0)):
            samples = run(args, Path("."), {}, ["whizzler"], ["wz_sum"], 2, {"wz_sum": "42"})
        result = bench["counter_summary"](args, samples["wz_sum"]["whizzler"], 2)
        self.assertEqual(result["hw_instructions"], 30)
        self.assertEqual(result["hw_runs"], 2)
        self.assertEqual(result["hw_scope"], "in_process")

    def test_callgrind_counts_initial_call_and_checks_answer(self):
        args = SimpleNamespace(size=64, hw_runs=1, hw_warmup=0, hw_backend="callgrind", hw_agg="median")
        hw = bench["hw_metrics"]
        run = bench["measure_counters"]
        out = hw.SubprocessOutcome(0, b"wz_sum\t1\t42\n", b"", hw.HwSample(instructions=90))
        with patch.object(hw, "measure_callgrind", return_value=out) as capture:
            samples = run(args, Path("."), {}, ["whizzler"], ["wz_sum"], 2, {"wz_sum": "42"})
            self.assertEqual(capture.call_args.kwargs["toggle_collect"], "wz_sum")
            self.assertEqual(capture.call_args.args[0][1:], ["run", "64", "2", "wz_sum"])
            with self.assertRaises(ValueError):
                run(args, Path("."), {}, ["whizzler"], ["wz_sum"], 2, {"wz_sum": "43"})
        result = bench["counter_summary"](args, samples["wz_sum"]["whizzler"], 2)
        self.assertEqual(result["hw_instructions"], 30)
        self.assertEqual((result["hw_repeats"], result["hw_scope"]), (2, "kernel_symbol"))

    def test_paired_order(self):
        for names in [["llvm", "whizzler"], ["llvm", "before", "whizzler"]]:
            cycle = [tuple(bench["order"](names, i)) for i in range(6)]
            self.assertEqual(len(set(cycle)), 2 if len(names) == 2 else 6)
            for i in range(0, len(cycle), 2):
                self.assertEqual(cycle[i], cycle[i + 1][::-1])
        self.assertEqual(bench["wins"]([5, 2, 3], [1, 7, 3]), 1)

    def test_rejects_bad_or_missing_rows(self):
        bench["compare"](b"ok\n", b"ok\n", "test")
        for bad in [b"bad\n", b"", b"ok", b"ok\nextra\n"]:
            with self.assertRaises(ValueError):
                bench["compare"](b"ok\n", bad, "test")

    def test_recognizes_optimizer_log(self):
        rows = bench["pass_times"]("header\n  runroll  0.12 ms  9 runs  unchanged: 0.02 ms  4 runs\n")
        self.assertEqual(rows, [dict(name="runroll", ms=0.12, runs=9, unchanged_ms=0.02, unchanged_runs=4)])


if __name__ == "__main__":
    unittest.main()
