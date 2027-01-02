#!/usr/bin/env python3
"""Unit tests for scripts/pr_gate.py."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr_gate  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(root: Path) -> None:
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "Test User")
    _git(root, "config", "user.email", "test@example.com")


class PrGateTests(unittest.TestCase):
    def test_file_count_limit_enforced_strictly_at_25(self) -> None:
        files_25 = [f"crates/f{i}.rs" for i in range(25)]
        files_26 = [f"crates/f{i}.rs" for i in range(26)]
        self.assertEqual(pr_gate.check_file_count(files_25, 25), [])
        errs = pr_gate.check_file_count(files_26, 25)
        self.assertEqual(len(errs), 1)
        self.assertIn("26 files", errs[0])
        self.assertIn("25", errs[0])

    def test_compiler_scope_detection(self) -> None:
        self.assertFalse(pr_gate.touches_compiler_scope(["README.md", "docs/benchmarks.md"]))
        self.assertTrue(pr_gate.touches_compiler_scope(["v2/crates/wz-mir/src/abi.rs"]))
        self.assertTrue(pr_gate.touches_compiler_scope(["crates/whizzler-cargo-driver/src/lib.rs"]))
        self.assertTrue(pr_gate.touches_compiler_scope(["Cargo.lock"]))
        for path in ("bench/lib/hw_metrics.py", "bench/lib/hw_counters.rs"):
            self.assertIn(path, pr_gate.COMPILER_EXACT)
            self.assertTrue(pr_gate.touches_compiler_scope([path]))

    def test_git_diff_and_line_cap_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            _init_repo(repo)
            legacy = repo / "legacy.rs"
            legacy.write_text("// line\n" * 2050, encoding="utf-8")
            small = repo / "small.rs"
            small.write_text("fn ok() {}\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")
            base_sha = _git(repo, "rev-parse", "HEAD")

            # Branch modifying legacy file without growing + adding 24 files -> 25 total (PASS).
            _git(repo, "checkout", "-b", "pr-ok")
            legacy.write_text("// line\n" * 2049, encoding="utf-8")
            for i in range(24):
                (repo / f"m{i}.rs").write_text("fn f() {}\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "ok pr")
            ok_sha = _git(repo, "rev-parse", "HEAD")

            self.assertEqual(
                pr_gate.main(["--repo", str(repo), "--base", base_sha, "--head", ok_sha, "--max-files", "25"]),
                0,
            )

            # Adding a 26th file fails the 25-file PR gate.
            (repo / "m24.rs").write_text("fn extra() {}\n", encoding="utf-8")
            _git(repo, "add", "m24.rs")
            _git(repo, "commit", "-m", "too many files")
            too_many_sha = _git(repo, "rev-parse", "HEAD")
            self.assertEqual(
                pr_gate.main(["--repo", str(repo), "--base", base_sha, "--head", too_many_sha, "--max-files", "25"]),
                1,
            )

            # Growing a legacy >=2000-line file fails the line cap.
            _git(repo, "checkout", "-b", "pr-grow-legacy", base_sha)
            legacy.write_text("// line\n" * 2051, encoding="utf-8")
            _git(repo, "add", "legacy.rs")
            _git(repo, "commit", "-m", "grow legacy")
            grow_sha = _git(repo, "rev-parse", "HEAD")
            self.assertEqual(
                pr_gate.main(["--repo", str(repo), "--base", base_sha, "--head", grow_sha, "--max-files", "25"]),
                1,
            )

            # New source file >= 2000 lines fails the line cap.
            _git(repo, "checkout", "-b", "pr-huge-new", base_sha)
            (repo / "huge.rs").write_text("// line\n" * 2000, encoding="utf-8")
            _git(repo, "add", "huge.rs")
            _git(repo, "commit", "-m", "huge new file")
            huge_sha = _git(repo, "rev-parse", "HEAD")
            self.assertEqual(
                pr_gate.main(["--repo", str(repo), "--base", base_sha, "--head", huge_sha, "--max-files", "25"]),
                1,
            )

    def test_paired200_regression_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.json"
            bad = Path(td) / "bad.json"
            good.write_text(
                json.dumps(
                    {
                        "summary": {
                            "count": 200,
                            "whizzler_wins": 186,
                            "total_speedup": 1.3761,
                            "total_whizzler_ms": 50.955,
                            "total_llvm_ms": 70.117,
                        }
                    }
                ),
                encoding="utf-8",
            )
            bad.write_text(
                json.dumps(
                    {
                        "summary": {
                            "count": 200,
                            "whizzler_wins": 149,
                            "total_speedup": 1.1276,
                            "total_whizzler_ms": 63.029,
                            "total_llvm_ms": 71.072,
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(pr_gate.check_paired200_report(good)[0], [])
            bad_errs = pr_gate.check_paired200_report(bad)[0]
            self.assertEqual(len(bad_errs), 2)

    def test_assembly_systems100_and_crates_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Assembly SIMD kernel gate
            asm_ok = root / "asm_ok.json"
            asm_bad = root / "asm_bad.json"
            kernels_ok = {
                k: {"llvm": {"median_ns": 10000.0}, "whizzler": {"median_ns": 1000.0}}
                for k in pr_gate.REQUIRED_SIMD_KERNELS
            }
            asm_ok.write_text(json.dumps({"checks": 30312, "kernels": kernels_ok}), encoding="utf-8")
            self.assertEqual(pr_gate.check_assembly_report(asm_ok)[0], [])

            kernels_bad = dict(kernels_ok)
            kernels_bad["wz_find"] = {"llvm": {"median_ns": 1000.0}, "whizzler": {"median_ns": 950.0}}
            asm_bad.write_text(json.dumps({"checks": 30312, "kernels": kernels_bad}), encoding="utf-8")
            self.assertEqual(len(pr_gate.check_assembly_report(asm_bad, min_simd_speedup=1.5)[0]), 1)

            # systems100 geomean gate
            s100_ok = root / "s100_ok.json"
            s100_bad = root / "s100_bad.json"
            s100_ok.write_text(
                json.dumps(
                    {
                        "rows": [
                            {"case": f"c{i}", "seed": 17, "us": {"llvm": 100.0, "whizzler": 95.0}}
                            for i in range(100)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(pr_gate.check_systems100_report(s100_ok, min_geomean=0.95)[0], [])
            s100_bad.write_text(
                json.dumps(
                    {
                        "rows": [
                            {"case": f"c{i}", "seed": 17, "us": {"llvm": 80.0, "whizzler": 100.0}}
                            for i in range(100)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(pr_gate.check_systems100_report(s100_bad, min_geomean=0.90)[0]), 1)

            # Flagship 4 crates compile-time gate (release + debug)
            crates_rel = root / "crates_rel.json"
            crates_rel.write_text(
                json.dumps(
                    {
                        "projects": {
                            name: {
                                "cold_release_s": {"cargo": 20.0, "whizzler": 10.0},
                                "release_replay_s": {"replayed": True},
                                "llvm_fallbacks": {"release": [], "debug": []},
                            }
                            for name in ("serde_json", "ripgrep", "just", "bat")
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                pr_gate.main(
                    [
                        "--check-crates",
                        str(crates_rel),
                        "--crates-profile",
                        "release",
                        "--expected-projects",
                        "serde_json,ripgrep,just,bat",
                        "--min-compile-speedup",
                        "1.35",
                        "--require-replay",
                    ]
                ),
                0,
            )

            # Regression + fallback failure in debug
            crates_dbg_bad = root / "crates_dbg_bad.json"
            crates_dbg_bad.write_text(
                json.dumps(
                    {
                        "projects": {
                            "serde_json": {
                                "cold_debug_s": {"cargo": 10.0, "whizzler": 12.0},
                                "llvm_fallbacks": {"release": [], "debug": ["LLVM fallback: x"]},
                            },
                            "ripgrep": {
                                "cold_debug_s": {"cargo": 10.0, "whizzler": 11.0},
                                "llvm_fallbacks": {"release": [], "debug": []},
                            },
                            "just": {
                                "cold_debug_s": {"cargo": 10.0, "whizzler": 11.0},
                                "llvm_fallbacks": {"release": [], "debug": []},
                            },
                            "bat": {
                                "cold_debug_s": {"cargo": 10.0, "whizzler": 11.0},
                                "llvm_fallbacks": {"release": [], "debug": []},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            errs_dbg, _ = pr_gate.check_crates_report(
                crates_dbg_bad,
                profile="debug",
                expected_projects=["serde_json", "ripgrep", "just", "bat"],
                min_speedup=1.0,
            )
            self.assertEqual(len(errs_dbg), 2)

    def test_paired200_and_debug_warning_bands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p200_warn = root / "p200_warn.json"
            p200_warn.write_text(
                json.dumps(
                    {
                        "summary": {
                            "count": 200,
                            "whizzler_wins": 167,
                            "total_speedup": 1.386,
                            "total_whizzler_ms": 99.14,
                            "total_llvm_ms": 137.38,
                        }
                    }
                ),
                encoding="utf-8",
            )
            errs, summary = pr_gate.check_paired200_report(
                p200_warn, min_wins=165, warn_wins=170, min_speedup=1.33
            )
            self.assertEqual(errs, [])
            self.assertEqual(len(summary["warnings"]), 1)
            self.assertIn("167/200", summary["warnings"][0])

            # Below 1.33x fails even with >= 170 wins.
            p200_slow = root / "p200_slow.json"
            p200_slow.write_text(
                json.dumps(
                    {
                        "summary": {
                            "count": 200,
                            "whizzler_wins": 174,
                            "total_speedup": 1.326,
                            "total_whizzler_ms": 89.54,
                            "total_llvm_ms": 118.73,
                        }
                    }
                ),
                encoding="utf-8",
            )
            slow_errs, slow_sum = pr_gate.check_paired200_report(
                p200_slow, min_wins=165, warn_wins=170, min_speedup=1.33
            )
            self.assertEqual(len(slow_errs), 1)
            self.assertEqual(slow_sum["warnings"], [])

            # Linux debug 0.98x passes with warning under [0.97x, 1.00x).
            crates_warn = root / "crates_warn.json"
            crates_warn.write_text(
                json.dumps(
                    {
                        "projects": {
                            name: {
                                "cold_debug_s": {"cargo": 9.8, "whizzler": 10.0},
                                "llvm_fallbacks": {"release": [], "debug": []},
                            }
                            for name in ("serde_json", "ripgrep", "just", "bat")
                        }
                    }
                ),
                encoding="utf-8",
            )
            c_errs, c_sum = pr_gate.check_crates_report(
                crates_warn,
                profile="debug",
                expected_projects=["serde_json", "ripgrep", "just", "bat"],
                min_speedup=0.97,
                warn_speedup=1.00,
            )
            self.assertEqual(c_errs, [])
            self.assertEqual(len(c_sum["warnings"]), 1)
            self.assertIn("0.98x", c_sum["warnings"][0])

            # Below 0.97x hard-fails without duplicate warning.
            c_fail, c_fail_sum = pr_gate.check_crates_report(
                crates_warn,
                profile="debug",
                expected_projects=["serde_json", "ripgrep", "just", "bat"],
                min_speedup=0.99,
                warn_speedup=1.00,
            )
            self.assertEqual(len(c_fail), 1)
            self.assertEqual(c_fail_sum["warnings"], [])

    def test_whizzle_webhook_sent_on_warning_and_nonfatal_on_failure(self) -> None:
        received: list[dict] = []
        status_code = [200]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                received.append(json.loads(body))
                self.send_response(status_code[0])
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                warn_report = root / "p200_warn.json"
                warn_report.write_text(
                    json.dumps(
                        {
                            "summary": {
                                "count": 200,
                                "whizzler_wins": 168,
                                "total_speedup": 1.38,
                                "total_whizzler_ms": 90.0,
                                "total_llvm_ms": 124.2,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                clean_report = root / "p200_clean.json"
                clean_report.write_text(
                    json.dumps(
                        {
                            "summary": {
                                "count": 200,
                                "whizzler_wins": 180,
                                "total_speedup": 1.40,
                                "total_whizzler_ms": 80.0,
                                "total_llvm_ms": 112.0,
                            }
                        }
                    ),
                    encoding="utf-8",
                )

                env_patch = {
                    "WHIZZLE_PR_GATE_WEBHOOK_URL": f"http://127.0.0.1:{port}/hook",
                    "GITHUB_REPOSITORY": "WhizzleWhizzle/whizzler",
                    "PR_NUMBER": "50",
                    "GITHUB_HEAD_REF": "pr/arm64-narrow-jump-tables",
                    "GITHUB_RUN_ID": "52914522265",
                }
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    # Clean run: passes and sends no webhook.
                    rc_clean = pr_gate.main(
                        [
                            "--check-paired200",
                            str(clean_report),
                            "--min-wins",
                            "165",
                            "--warn-wins",
                            "170",
                            "--min-speedup",
                            "1.33",
                            "--label",
                            "macOS ARM64",
                        ]
                    )
                    self.assertEqual(rc_clean, 0)
                    self.assertEqual(received, [])

                    # Warning run: passes and sends Whizzle JSON payload.
                    rc_warn = pr_gate.main(
                        [
                            "--check-paired200",
                            str(warn_report),
                            "--min-wins",
                            "165",
                            "--warn-wins",
                            "170",
                            "--min-speedup",
                            "1.33",
                            "--label",
                            "macOS ARM64",
                        ]
                    )
                    self.assertEqual(rc_warn, 0)
                    self.assertEqual(len(received), 1)
                    payload = received[0]
                    self.assertIn("macOS ARM64", payload["title"])
                    self.assertIn("PR #50", payload["title"])
                    self.assertIn("168/200", payload["text"])
                    self.assertIn("actions/runs/52914522265", payload["url"])
                    self.assertEqual(payload["url_label"], "View Actions run")

                    # Webhook outage does not fail a passing PR gate.
                    status_code[0] = 500
                    rc_outage = pr_gate.main(
                        [
                            "--check-paired200",
                            str(warn_report),
                            "--min-wins",
                            "165",
                            "--warn-wins",
                            "170",
                            "--min-speedup",
                            "1.33",
                            "--label",
                            "macOS ARM64",
                        ]
                    )
                    self.assertEqual(rc_outage, 0)
        finally:
            server.shutdown()
            server.server_close()


class InstructionGateTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.baseline = self.root / "main.json"
        self.summary = self.root / "summary.md"
        self.env = {
            "GITHUB_STEP_SUMMARY": str(self.summary),
            "GITHUB_ACTIONS": "true",
            "WHIZZLE_PR_GATE_WEBHOOK_URL": "https://example.invalid/hook",
        }
        self.asm = {
            "checks": 30312,
            "kernels": {
                name: {
                    "whizzler": {
                        "median_ns": 50, "hw_instructions": 10000,
                        "hw_source": "callgrind", "hw_scope": "kernel_symbol",
                        "hw_agg": "min", "hw_repeats": 3,
                    },
                    "llvm": {"median_ns": 100, "hw_instructions": 12000},
                }
                for name in pr_gate.REQUIRED_SIMD_KERNELS
            },
        }

        def rows(key, count, seed):
            return [
                {
                    key: f"c{i}", "seed": seed,
                    "us": {"whizzler": 100, "llvm": 110},
                    "hw": {
                        "whizzler": {"hw_instructions": 10000},
                        "llvm": {"hw_instructions": 12000},
                    },
                }
                for i in range(count)
            ]

        self.paired = {
            "summary": {
                "count": 200, "whizzler_wins": 180, "total_speedup": 1.3,
                "hw_meta": {"source": "callgrind", "scope": "main_symbol", "agg": "min", "repeats": 2},
            },
            "rows": rows("name", 200, 17),
        }
        self.systems = {
            "hw_meta": {"hw_source": "callgrind", "hw_scope": "work_trampoline"},
            "rows": rows("case", 100, 101),
        }
        self.reports = {"assembly": self.asm, "paired200": self.paired, "systems100": self.systems}
        self.export()

    def report(self, suite):
        path = self.root / f"{suite}.json"
        path.write_text(json.dumps(self.reports[suite]), encoding="utf-8")
        return str(path)

    def export(self, os_id="linux-x64"):
        args = ["--build-insn-baseline", str(self.baseline), "--os-id", os_id, "--commit", "abc123"]
        for suite in self.reports:
            args.extend([f"--{suite}-report", self.report(suite)])
        self.assertEqual(pr_gate.main(args), 0)
        return json.loads(self.baseline.read_text(encoding="utf-8"))

    def check(self, expected, *extra, suites=("paired200",), mode="require", baseline=True):
        args = ["--insn-mode", mode, *extra]
        if baseline:
            args.extend(["--insn-baseline", str(self.baseline)])
        for suite in suites:
            args.extend([f"--check-{suite}", self.report(suite)])
        self.summary.write_text("", encoding="utf-8")
        with (
            mock.patch.dict(os.environ, self.env),
            mock.patch.object(pr_gate, "send_whizzle_webhook", return_value=(True, "OK")) as send,
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
            mock.patch("sys.stderr", new_callable=io.StringIO) as err,
        ):
            self.assertEqual(pr_gate.main(args), expected, err.getvalue())
        self.output = out.getvalue()
        self.errors = err.getvalue()
        self.payload = send.call_args.args[1] if send.called else None
        return self.summary.read_text(encoding="utf-8")

    def test_export_and_check_all_suites(self):
        # Prefer seed 17 over earlier measurements. CI times systems100 at 101.
        self.paired["rows"].insert(0, {"name": "c0", "seed": 42})
        doc = self.export()
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["os_id"], "linux-x64")
        self.assertEqual(doc["commit"], "abc123")
        self.assertTrue(doc["created_at"].endswith("+00:00"))
        for suite, scope, repeats, seed, count in (
            ("assembly", "kernel_symbol", 3, None, 7),
            ("paired200", "main_symbol", 2, 17, 200),
            ("systems100", "work_trampoline", 1, 101, 100),
        ):
            entry = doc["suites"][suite]
            self.assertIs(entry["instructions_supported"], True)
            self.assertEqual(entry["hw_source"], "callgrind")
            self.assertEqual(entry["hw_scope"], scope)
            self.assertEqual(entry["hw_repeats"], repeats)
            self.assertEqual(entry.get("seed"), seed)
            self.assertEqual(len(entry["cases"]), count)
            self.assertEqual(set(entry["cases"].values()), {10000})
            self.assertEqual(set(entry["llvm_cases"].values()), {12000})
        self.paired["summary"]["hw_meta"]["repeats"] = 4
        summary = self.check(0, suites=self.reports)
        self.assertEqual(summary.count("**PASS**"), 3)
        self.assertIn("abc123", summary)
        self.assertIn("callgrind/work_trampoline", summary)
        self.assertIsNone(self.payload)

    def test_unavailable_counters_and_required_coverage(self):
        self.asm["kernels"]["wz_sum"]["whizzler"]["hw_instructions"] = 0
        self.paired["rows"][1]["name"] = "c0"
        self.systems["rows"][0]["hw"] = {}
        doc = self.export("macos-arm64")
        for suite, entry in doc["suites"].items():
            self.assertIs(entry["instructions_supported"], False)
            self.assertEqual(entry["cases"], {})
            self.check(1, "--allow-insn-increase", suites=(suite,))
            self.assertIn("positive finite", self.errors)
        for value in (True, "10000", -1, float("nan"), float("inf")):
            self.asm["kernels"]["wz_sum"]["whizzler"]["hw_instructions"] = value
            self.check(1, "--allow-insn-increase", suites=("assembly",))
            self.assertIn("positive finite", self.errors)

    def test_limits_and_warning_webhook(self):
        case = self.paired["rows"][0]["hw"]["whizzler"]
        case["hw_instructions"] = 10100
        self.assertIn("**PASS**", self.check(0))
        self.assertIsNone(self.payload)
        for count in (10150, 10200):
            case["hw_instructions"] = count
            summary = self.check(0)
            self.assertIn("**WARN**", summary)
            self.assertIn("::warning", self.output)
            self.assertIn("c0", self.payload["text"])
        case["hw_instructions"] = 10250
        self.assertIn("**FAIL**", self.check(1))
        self.assertIn("c0 +2.500%", self.errors)
        self.assertNotIn("geomean", self.errors)
        self.check(0, "--max-insn-case-pct", "2.5", "--warn-insn-case-pct", "2.5")
        self.assertIsNone(self.payload)

    def test_geomean_and_override(self):
        for row in self.paired["rows"]:
            row["hw"]["whizzler"]["hw_instructions"] = 10040
        self.check(1)
        self.assertIn("geomean +0.400%", self.errors)
        self.check(0, "--max-insn-geomean-pct", "0.4")
        for row in self.paired["rows"]:
            row["hw"]["whizzler"]["hw_instructions"] = 10050
        self.assertIn("Total +0.500%", self.check(0, "--allow-insn-increase"))
        self.assertIn("[allow-insn-increase override]", self.payload["text"])
        self.assertIn("geomean +0.500%", self.payload["text"])
        self.paired["rows"][0]["hw"]["whizzler"]["hw_instructions"] = 10250
        summary = self.check(0, "--allow-insn-increase")
        self.assertIn("**OVERRIDE**", summary)
        self.assertIn("allow-insn-increase", summary)
        self.assertEqual(self.payload["text"].count("[allow-insn-increase override]"), 2)
        self.assertIn("c0 +2.500%", self.payload["text"])
        self.check(1, "--allow-insn-increase", "--min-wins", "181")
        self.assertIn("below gate minimum", self.errors)
        self.assertIn("FAILED", self.payload["title"])
        self.paired["summary"]["count"] = 199
        self.check(1, "--allow-insn-increase")
        self.assertIn("count=199", self.errors)

    def test_invalid_baselines_never_overridden(self):
        message = (
            "Missing or invalid main instruction baseline for paired200; trigger "
            "workflow_dispatch on main to refresh pr-gate-insns-linux-x64 before merging."
        )
        self.check(1, "--allow-insn-increase", baseline=False)
        self.assertIn(message, self.errors)
        self.baseline.unlink()
        self.check(1, "--allow-insn-increase")
        self.assertIn(message, self.errors)
        for raw in ("{", "null", '{"schema_version": 2}', '{"schema_version": 1, "suites": {}}'):
            self.baseline.write_text(raw, encoding="utf-8")
            self.check(1, "--allow-insn-increase")
            self.assertIn(message, self.errors)
        for key, value in (
            ("hw_source", "perf"), ("hw_scope", "process"), ("seed", 101),
            ("instructions_supported", False), ("cases", {}), ("cases", {"c0": 0}),
        ):
            doc = self.export()
            doc["suites"]["paired200"][key] = value
            self.baseline.write_text(json.dumps(doc), encoding="utf-8")
            self.check(1, "--allow-insn-increase")
            self.assertIn(message, self.errors)
            self.assertIsNone(self.payload)

    def test_opportunistic_per_suite_floors(self):
        floors = (
            "--fallback-min-simd-speedup", "2.1", "--fallback-min-wins", "181",
            "--fallback-min-speedup", "1.4", "--fallback-min-geomean", "1.2",
        )
        self.check(0, *floors, suites=self.reports, mode="opportunistic")
        self.check(1, *floors, mode="opportunistic", baseline=False)
        self.assertIn("pr-gate-insns-macos-arm64", self.errors)
        self.paired["rows"][0]["hw"]["whizzler"]["hw_instructions"] = 10250
        self.check(1, *floors, mode="opportunistic")
        self.assertIn("c0 +2.500%", self.errors)
        self.paired["rows"][0]["hw"] = {}
        self.check(0, mode="opportunistic", baseline=False)
        self.asm["kernels"]["wz_find"]["whizzler"]["hw_instructions"] = 0
        self.systems["rows"][0]["hw"] = {}
        summary = self.check(
            1, *floors, "--allow-insn-increase", suites=self.reports, mode="opportunistic", baseline=False
        )
        self.assertEqual(summary.count("PMU unavailable"), 3)
        for floor in ("2.10x", "181/200", "1.40x", "1.20x"):
            self.assertIn(floor, self.errors)
            self.assertIn(floor, summary)
        self.assertNotIn("Instructions", self.check(0, *floors, suites=self.reports, mode="off"))

    def test_case_coverage_and_matched_totals(self):
        doc = self.export()
        del doc["suites"]["paired200"]["cases"]["c0"]
        self.baseline.write_text(json.dumps(doc), encoding="utf-8")
        self.paired["rows"][0]["hw"]["whizzler"]["hw_instructions"] = 900000
        summary = self.check(0)
        self.assertIn("New cases excluded from comparison: c0", summary)
        self.assertIn("Total +0.000%", summary)
        self.paired["rows"][1]["name"] = "replacement"
        self.check(1, "--allow-insn-increase")
        self.assertIn("missing baseline cases in PR: c1", self.errors)
        self.assertIsNone(self.payload)


class CompletenessGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.report_path = self.root / "completeness.json"
        self.summary_path = self.root / "summary.md"

    def tearDown(self):
        self.tmp.cleanup()

    def _sample_report(self, **overrides):
        doc = {
            "schema_version": 1,
            "generated_at": "2027-01-02T00:00:00+00:00",
            "elapsed_s": 12.4,
            "status": "PASS",
            "regressions": [],
            "newly_fixed": ["ir_matrix.x86_64: x86_64|avx1_only|O0|VecMaskedLoad|V256_F32"],
            "errors": [],
            "layers": {
                "ir_matrix": {
                    "status": "PASS",
                    "arches": {
                        "x86_64": {
                            "status": "PASS",
                            "total_cells": 500,
                            "passed": 495,
                            "known_gaps": ["a", "b"],
                            "regressions": [],
                        }
                    },
                },
                "intrinsics": {
                    "status": "PASS",
                    "total_intrinsics": 1000,
                    "total_passed": 998,
                    "known_gaps": ["x", "y"],
                    "regressions": [],
                    "undefined_llvm_syms": [],
                    "invalid_disasm": [],
                },
                "isa_diff": {
                    "status": "PASS",
                    "arches": {
                        "arm64": {
                            "status": "PASS",
                            "oracle": "arm_a64_xml",
                            "total_valid_forms": 1200,
                            "supported_forms": 1150,
                            "known_gaps": ["k"],
                            "regressions": [],
                            "panics": [],
                        }
                    },
                },
            },
        }
        doc.update(overrides)
        return doc

    def test_completeness_pass_and_summary(self):
        self.report_path.write_text(json.dumps(self._sample_report()), encoding="utf-8")
        with (
            mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(self.summary_path)}),
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
            mock.patch("sys.stderr", new_callable=io.StringIO) as err,
        ):
            rc = pr_gate.main(["--check-completeness", str(self.report_path), "--label", "macos-arm64"])
        self.assertEqual(rc, 0, err.getvalue())
        self.assertIn("layers=3 regressions=0 newly_fixed=1 status=PASS", out.getvalue())
        summary = self.summary_path.read_text(encoding="utf-8")
        self.assertIn("Opcode, Intrinsic & ISA Completeness (macos-arm64)", summary)
        self.assertIn("495/500 (99.0%)", summary)

    def test_completeness_regression_and_invalid_encoding_fail(self):
        doc = self._sample_report(
            status="FAIL",
            regressions=["ir_matrix.x86_64: x86_64|x86_64_v3|O0|Add|I32"],
        )
        doc["layers"]["intrinsics"]["undefined_llvm_syms"] = ["x86_64_v3:llvm.x86.foo"]
        doc["layers"]["isa_diff"]["arches"]["arm64"]["panics"] = ["bad_inst"]
        self.report_path.write_text(json.dumps(doc), encoding="utf-8")
        errs, summary = pr_gate.check_completeness_report(self.report_path)
        self.assertEqual(summary["regressions"], 1)
        self.assertTrue(any("x86_64|x86_64_v3|O0|Add|I32" in e for e in errs))
        self.assertTrue(any("llvm.x86.foo" in e for e in errs))
        self.assertTrue(any("bad_inst" in e for e in errs))

    def test_completeness_missing_or_bad_schema_fails(self):
        errs, _ = pr_gate.check_completeness_report(self.root / "missing.json")
        self.assertTrue(errs)
        for bad in (
            {"schema_version": 99},
            {"schema_version": True, "layers": {"ir_matrix": {"arches": {}}}},
            {**self._sample_report(), "regressions": "not-a-list"},
            {**self._sample_report(), "errors": 42},
        ):
            self.report_path.write_text(json.dumps(bad), encoding="utf-8")
            errs, _ = pr_gate.check_completeness_report(self.report_path)
            self.assertTrue(errs, f"expected error for {bad!r}")

    def test_completeness_rejects_skipped_unless_allowed(self):
        doc = self._sample_report()
        doc["layers"]["isa_diff"]["arches"]["arm64"]["status"] = "skipped_no_cache"
        doc["layers"]["intrinsics"]["tiers"] = {
            "arm64_sve2": {"status": "skipped_missing_target"}
        }
        self.report_path.write_text(json.dumps(doc), encoding="utf-8")
        errs, _ = pr_gate.check_completeness_report(self.report_path)
        self.assertTrue(any("isa_diff.arm64" in e for e in errs))
        self.assertTrue(any("intrinsics.arm64_sve2" in e for e in errs))
        errs_allowed, _ = pr_gate.check_completeness_report(
            self.report_path, allow_skipped=True
        )
        self.assertEqual(errs_allowed, [])


if __name__ == "__main__":
    unittest.main()
