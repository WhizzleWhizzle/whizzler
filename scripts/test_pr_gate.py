#!/usr/bin/env python3
"""Unit tests for scripts/pr_gate.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
