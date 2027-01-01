"""Unit and host smoke tests for bench/hw_metrics.py and bench/hw_counters.rs."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import hw_metrics  # noqa: E402


SAMPLE_MACOS_TIME_L = (
    b"warning: user program wrote this to stderr\n"
    b"        0.12 real         0.11 user         0.01 sys\n"
    b"            14827520  maximum resident set size\n"
    b"                   0  average shared memory size\n"
    b"                   0  average unshared data size\n"
    b"                   0  average unshared stack size\n"
    b"                 912  page reclaims\n"
    b"                   2  page faults\n"
    b"                   0  swaps\n"
    b"                   0  block input operations\n"
    b"                   0  block output operations\n"
    b"                   0  messages sent\n"
    b"                   0  messages received\n"
    b"                   0  signals received\n"
    b"                   3  voluntary context switches\n"
    b"                  19  involuntary context switches\n"
    b"           220525069  instructions retired\n"
    b"           106636572  cycles elapsed\n"
    b"             6406552  peak memory footprint\n"
)


class CallgrindTests(unittest.TestCase):
    def test_min_uses_independent_minima_and_median_rss(self):
        samples = [hw_metrics.HwSample(100, 80, 4096), hw_metrics.HwSample(140, 50, 2048)]
        result = hw_metrics.summarize_hw_samples(samples, agg="min", divisor=2)
        self.assertEqual(result["hw_agg"], "min")
        self.assertEqual(result["hw_instructions"], 50)
        self.assertEqual(result["hw_cycles"], 25)
        self.assertEqual(result["hw_ipc"], 2.0)
        self.assertEqual(result["peak_rss_bytes"], 3072)
        self.assertEqual(hw_metrics.summarize_hw_samples(samples)["hw_agg"], "median")
        with self.assertRaises(ValueError):
            hw_metrics.summarize_hw_samples([], agg="mean")

    def test_ir_column(self):
        self.assertEqual(hw_metrics.parse_callgrind_ir("events: Ir\nsummary: 123"), 123)
        text = "events: Irefs Dr Ir Dw\nsummary: 10 0 456 2\ntotals: 9 8 7 6\n"
        self.assertEqual(hw_metrics.parse_callgrind_ir(text), 456)
        for bad in ("summary: 1", "events: Ir", "events: Irmiss\nsummary: 2",
                    "events: Dr Ir\nsummary: 1", "events: Ir Ir\nsummary: 1 2",
                    "events: Ir\nsummary: -1", "events: Ir\nsummary: 0", "events: Ir\nsummary: oops"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hw_metrics.parse_callgrind_ir(bad)

    def test_rust_main_and_nm_fallback(self):
        v0 = "_RNvCs123abc_4main4main"
        legacy = "_ZN4main4main17h1234567890abcdefE"
        noise = "_RNvCs123abc_4main5main0 t 0 1\n_RNvCs123abc_4main14driftsort_main t 1 1\n"
        binary = Path("prog")
        with patch.object(subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, noise + f"{v0} t 10 3\n")
            self.assertEqual(hw_metrics.resolve_elf_symbol(binary, hw_metrics.RUST_MAIN), v0)
            run.return_value = subprocess.CompletedProcess([], 0, noise)
            with self.assertRaisesRegex(ValueError, "prog"):
                hw_metrics.resolve_elf_symbol(binary, hw_metrics.RUST_MAIN)
            run.side_effect = [subprocess.CompletedProcess([], 1),
                               subprocess.CompletedProcess([], 0, f"0010 t {legacy}\n")]
            self.assertEqual(hw_metrics.resolve_elf_symbol(binary, hw_metrics.RUST_MAIN), legacy)
            self.assertEqual(run.call_args.args[0], ["nm", "--defined-only", "prog"])

    def test_probe_and_auto(self):
        hw_metrics.callgrind_available.cache_clear()
        self.addCleanup(hw_metrics.callgrind_available.cache_clear)
        with patch.object(sys, "platform", "linux"), patch.object(shutil, "which", return_value="valgrind"), \
                patch.object(hw_metrics, "_linux_perf_available") as perf, patch.object(subprocess, "run") as run:
            run.return_value.returncode = 0
            perf.return_value = True
            self.assertEqual(hw_metrics.resolve_hw_backend("auto"), "native")
            run.assert_not_called()
            perf.return_value = False
            self.assertEqual(hw_metrics.resolve_hw_backend("auto"), "callgrind")
            self.assertTrue(hw_metrics.callgrind_available())
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], ["valgrind", "--tool=callgrind", "--version"])

    def test_callgrind_output_and_cleanup(self):
        paths = []

        def run(cmd, **kwargs):
            path = Path(next(x.split("=", 1)[1] for x in cmd if x.startswith("--callgrind-out-file=")))
            paths.append(path)
            self.assertTrue(path.exists())
            path.write_text("events: Ir\nsummary: 81\n")
            return subprocess.CompletedProcess(cmd, int(cmd[-1] == "fail"), b"42 123\n", b"diagnostic")

        with patch.object(subprocess, "run", side_effect=run) as mock_run:
            out = hw_metrics.measure_callgrind(["prog", "17"], toggle_collect="kernel")
            cmd = mock_run.call_args.args[0]
            self.assertEqual(cmd[-4:], ["--collect-atstart=no", "--toggle-collect=kernel", "prog", "17"])
            self.assertIn("--demangle=no", cmd)
            self.assertEqual(out.stdout, b"42 123\n")
            self.assertEqual((out.hw.instructions, out.hw.source), (81, "callgrind"))
            self.assertIsNone(out.hw.cycles)
            self.assertIsNone(out.hw.peak_rss_bytes)
            with self.assertRaisesRegex(RuntimeError, "diagnostic"):
                hw_metrics.measure_callgrind(["fail"])
            self.assertNotIn("--collect-atstart=no", mock_run.call_args.args[0])
        self.assertEqual(len(set(paths)), 2)
        self.assertFalse(any(p.exists() for p in paths))


class HwMetricsParserTests(unittest.TestCase):
    def test_parse_macos_time_l_preserves_program_stderr(self) -> None:
        clean_err, sample = hw_metrics.parse_macos_time_l(SAMPLE_MACOS_TIME_L)
        self.assertEqual(clean_err, b"warning: user program wrote this to stderr\n")
        self.assertEqual(sample.instructions, 220_525_069)
        self.assertEqual(sample.cycles, 106_636_572)
        self.assertEqual(sample.peak_rss_bytes, 14_827_520)
        self.assertEqual(sample.peak_footprint_bytes, 6_406_552)
        self.assertEqual(sample.source, "macos_time_l")

    def test_parse_macos_time_l_missing_header(self) -> None:
        raw = b"plain stderr\n"
        clean_err, sample = hw_metrics.parse_macos_time_l(raw)
        self.assertEqual(clean_err, raw)
        self.assertIsNone(sample.instructions)
        self.assertIsNone(sample.cycles)
        self.assertIsNone(sample.peak_rss_bytes)

    def test_parse_linux_perf_csv(self) -> None:
        csv_text = (
            "# started on Mon\n"
            "142300000,,instructions:u,45123000,100.00,2.45,insn per cycle\n"
            "58100000,,cycles:u,45123000,100.00,,\n"
        )
        insns, cycles = hw_metrics.parse_linux_perf_csv(csv_text)
        self.assertEqual(insns, 142_300_000)
        self.assertEqual(cycles, 58_100_000)

    def test_parse_linux_perf_csv_restricted(self) -> None:
        csv_text = (
            "<not supported>,,instructions:u,0,100.00,,\n"
            "<not counted>,,cycles:u,0,100.00,,\n"
        )
        insns, cycles = hw_metrics.parse_linux_perf_csv(csv_text)
        self.assertIsNone(insns)
        self.assertIsNone(cycles)

    def test_parse_kv_metrics(self) -> None:
        s = hw_metrics.parse_kv_metrics(
            "instructions=1000 cycles=- peak_rss_bytes=2097152 source=linux_docker_wait4\n"
        )
        self.assertEqual(s.instructions, 1000)
        self.assertIsNone(s.cycles)
        self.assertEqual(s.peak_rss_bytes, 2_097_152)
        self.assertEqual(s.source, "linux_docker_wait4")

    def test_summarize_hw_samples_and_divisor(self) -> None:
        samples = [
            hw_metrics.HwSample(instructions=1000, cycles=500, peak_rss_bytes=2048 * 1024, source="test"),
            hw_metrics.HwSample(instructions=1200, cycles=600, peak_rss_bytes=4096 * 1024, source="test"),
            hw_metrics.HwSample(instructions=1100, cycles=550, peak_rss_bytes=3072 * 1024, source="test"),
        ]
        whole = hw_metrics.summarize_hw_samples(samples)
        self.assertEqual(whole["hw_instructions"], 1100)
        self.assertEqual(whole["hw_cycles"], 550)
        self.assertEqual(whole["hw_ipc"], 2.0)
        self.assertEqual(whole["peak_rss_kb"], 3072.0)
        self.assertEqual(whole["peak_rss_bytes"], 3072 * 1024)
        self.assertEqual(whole["hw_runs"], 3)

        # Divisor scales additive counters per call, never peak RSS.
        per_call = hw_metrics.summarize_hw_samples(samples, divisor=10.0)
        self.assertEqual(per_call["hw_instructions"], 110.0)
        self.assertEqual(per_call["hw_cycles"], 55.0)
        self.assertEqual(per_call["hw_ipc"], 2.0)
        self.assertEqual(per_call["peak_rss_kb"], 3072.0)

    def test_summarize_all_none_and_tsv_cells(self) -> None:
        s = hw_metrics.summarize_hw_samples([hw_metrics.HwSample(source="unavailable")])
        self.assertIsNone(s["hw_instructions"])
        self.assertIsNone(s["hw_cycles"])
        self.assertIsNone(s["hw_ipc"])
        self.assertIsNone(s["peak_rss_kb"])
        self.assertEqual(hw_metrics.hw_tsv_cells(s), ["-", "-", "-", "-"])

    def test_attach_hw_vs_llvm(self) -> None:
        contenders = {
            "cargo_llvm": {
                "status": "ok",
                "hw_instructions": 1000,
                "hw_cycles": 500,
                "peak_rss_kb": 4000.0,
            },
            "whizzler_v2": {
                "status": "ok",
                "hw_instructions": 750,
                "hw_cycles": 400,
                "peak_rss_kb": 3600.0,
            },
        }
        hw_metrics.attach_hw_vs_llvm(contenders)
        self.assertEqual(contenders["whizzler_v2"]["hw_insns_vs_llvm"], 0.75)
        self.assertEqual(contenders["whizzler_v2"]["hw_cycles_vs_llvm"], 0.8)
        self.assertEqual(contenders["whizzler_v2"]["peak_rss_vs_llvm"], 0.9)

    def test_runtime_arena_write_summary_tsv_columns(self) -> None:
        import runtime_arena

        report = {
            "workloads": {
                "bfs_maze": {
                    "platforms": {
                        "macos_arm64": {
                            "contenders": {
                                "whizzler_v2": {
                                    "status": "ok",
                                    "median_ms": 60.0,
                                    "min_ms": 58.0,
                                    "vs_llvm": 1.8,
                                    "binary_size_kb": 440.0,
                                    "trace_match": True,
                                    "hw_instructions": 987654321,
                                    "hw_cycles": 345678901,
                                    "hw_ipc": 2.857,
                                    "peak_rss_kb": 2048.5,
                                },
                                "forge": {"status": "skipped"},
                            }
                        },
                        "linux_x86_64": {"status": "skipped", "contenders": {}},
                    }
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            tsv_path = Path(tmp) / "runtime_summary.tsv"
            runtime_arena.write_summary_tsv(report, tsv_path)
            lines = [ln.split("\t") for ln in tsv_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(
            lines[0],
            [
                "workload", "platform", "tool", "median_ms", "min_ms",
                "vs_llvm", "binary_size_kb", "parity", "status",
                "instructions", "cycles", "ipc", "peak_rss_kb",
            ],
        )
        self.assertEqual(len(lines[1]), 13)
        self.assertEqual(lines[1][9:], ["987654321", "345678901", "2.857", "2048.5"])
        self.assertEqual(len(lines[2]), 13)
        self.assertEqual(lines[2][9:], ["-", "-", "-", "-"])
        self.assertEqual(len(lines[3]), 13)
        self.assertEqual(lines[3][9:], ["-", "-", "-", "-"])


class HostSmokeTests(unittest.TestCase):
    def test_measure_subprocess_on_host(self) -> None:
        out = hw_metrics.measure_subprocess(
            [sys.executable, "-c", "print(sum(range(50000)))"]
        )
        self.assertEqual(out.returncode, 0)
        self.assertEqual(out.stdout.decode().strip(), "1249975000")
        self.assertEqual(out.stderr, b"")
        self.assertIsNotNone(out.hw.peak_rss_bytes)
        self.assertGreater(out.hw.peak_rss_bytes or 0, 0)
        if sys.platform == "darwin":
            self.assertIsNotNone(out.hw.instructions)
            self.assertIsNotNone(out.hw.cycles)
            self.assertGreater(out.hw.instructions or 0, 0)
            self.assertGreater(out.hw.cycles or 0, 0)

    def test_rust_hw_counters_compiles_and_runs(self) -> None:
        rustc = shutil.which("rustc")
        if not rustc:
            self.skipTest("rustc not found on PATH")
        harness = (
            f'#[path = "{BENCH_DIR / "hw_counters.rs"}"]\n'
            "mod hw_counters;\n"
            "use std::hint::black_box;\n"
            "fn main() {\n"
            "    let guard = hw_counters::CounterGuard::start();\n"
            "    let mut acc = 0u64;\n"
            "    for i in 0..200_000u64 { acc = acc.wrapping_add(black_box(i)); }\n"
            "    black_box(acc);\n"
            "    let snap = guard.stop();\n"
            '    println!("instructions={} cycles={} peak_rss_bytes={} source={}",\n'
            "        hw_counters::format_opt_u64(snap.instructions),\n"
            "        hw_counters::format_opt_u64(snap.cycles),\n"
            "        hw_counters::format_opt_u64(snap.peak_rss_bytes),\n"
            "        snap.source);\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="wz-hw-rs-") as tmp:
            td = Path(tmp)
            src = td / "probe.rs"
            exe = td / ("probe.exe" if sys.platform == "win32" else "probe")
            src.write_text(harness, encoding="utf-8")
            env = os.environ.copy()
            cmd = [rustc, "--edition=2024", "-C", "opt-level=2", str(src), "-o", str(exe)]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
            if res.returncode != 0 and sys.platform == "darwin" and sdk.is_dir():
                res = subprocess.run(cmd, env=dict(env, SDKROOT=str(sdk)), capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"rustc failed:\n{res.stderr}")
            run_out = subprocess.check_output([str(exe)], text=True).strip()
            parsed = hw_metrics.parse_kv_metrics(run_out)
            self.assertIsNotNone(parsed.peak_rss_bytes)
            self.assertGreater(parsed.peak_rss_bytes or 0, 0)
            if sys.platform == "darwin":
                self.assertEqual(parsed.source, "in_process_macos")
                self.assertGreater(parsed.instructions or 0, 100_000)
                self.assertGreater(parsed.cycles or 0, 10_000)


if __name__ == "__main__":
    unittest.main()
