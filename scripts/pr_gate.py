#!/usr/bin/env python3
"""Pull Request size, line-cap, and benchmark regression gate for Whizzler.

Enforces repository PR merge requirements in CI:
  1. Hard cap on changed files per PR (default: <= 25 files).
  2. Strict < 2,000 lines-per-file cap on added/modified source files (matching
     `.githooks/pre-commit`: new or under-limit files must stay <= 1,999 lines;
     legacy files already >= 2,000 lines at merge-base may not grow).
  3. Optional `paired200` runtime/parity floor validation (`--check-paired200`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_MAX_FILES = 25
DEFAULT_MAX_LINES = 1999

SOURCE_EXTENSIONS = {
    ".rs", ".py", ".sh", ".bash", ".zsh",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp",
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".go", ".rb", ".swift", ".m", ".mm",
}

COMPILER_PREFIXES = (
    "v2/",
    "crates/",
    "bench/paired200/",
    "bench/systems100/",
    "bench/assembly/",
    "bench/workloads/",
)
COMPILER_EXACT = {
    "Cargo.toml",
    "Cargo.lock",
    "scripts/pr_gate.py",
    ".github/workflows/pr-gate.yml",
}


def is_source_file(rel_path: str) -> bool:
    return Path(rel_path).suffix.lower() in SOURCE_EXTENSIONS


def touches_compiler_scope(files: list[str]) -> bool:
    for f in files:
        if f in COMPILER_EXACT or f.startswith(COMPILER_PREFIXES):
            return True
    return False


def git_output(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def git_blob_line_count(repo: Path, rev: str, rel_path: str) -> int | None:
    proc = subprocess.run(
        ["git", "cat-file", "-p", f"{rev}:{rel_path}"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.count(b"\n")


def list_changed_files(repo: Path, base: str, head: str) -> list[str]:
    out = git_output(repo, ["diff", "--name-only", "-z", f"{base}...{head}"])
    return [entry for entry in out.split("\0") if entry]


def list_added_or_modified_files(repo: Path, base: str, head: str) -> list[str]:
    out = git_output(
        repo,
        ["diff", "--name-only", "--diff-filter=AM", "-z", f"{base}...{head}"],
    )
    return [entry for entry in out.split("\0") if entry]


def check_file_count(changed_files: list[str], max_files: int) -> list[str]:
    count = len(changed_files)
    if count <= max_files:
        return []
    preview = "\n".join(f"  - {p}" for p in changed_files[:40])
    extra = (
        f"\n  ... and {count - 40} more file(s)"
        if count > 40
        else ""
    )
    return [
        f"PR changes {count} files, exceeding the maximum allowed {max_files} files.\n"
        f"PRs touching more than {max_files} files are not acceptable to merge.\n"
        f"Split this change into focused PRs of <= {max_files} files each:\n"
        f"{preview}{extra}"
    ]


def check_line_limits(
    repo: Path,
    base: str,
    head: str,
    am_files: list[str],
    max_lines: int = DEFAULT_MAX_LINES,
) -> list[str]:
    merge_base = git_output(repo, ["merge-base", base, head]).strip()
    violations: list[str] = []
    for rel in am_files:
        if not is_source_file(rel):
            continue
        head_lines = git_blob_line_count(repo, head, rel)
        if head_lines is None or head_lines <= max_lines:
            continue
        base_lines = git_blob_line_count(repo, merge_base, rel) or 0
        if base_lines > max_lines:
            if head_lines > base_lines:
                violations.append(
                    f"{rel}: {head_lines} lines (legacy file was {base_lines} lines; "
                    f"cannot grow >= {max_lines + 1} — split new code into a submodule)"
                )
        else:
            violations.append(
                f"{rel}: {head_lines} lines (exceeds cap of {max_lines} lines — must be < {max_lines + 1})"
            )
    return violations


def check_paired200_report(
    report_path: Path,
    *,
    expected_count: int = 200,
    min_wins: int = 175,
    min_speedup: float = 1.25,
) -> tuple[list[str], dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    count = int(summary.get("count", 0))
    wins = int(summary.get("whizzler_wins", 0))
    speedup = float(summary.get("total_speedup", 0.0))
    errors: list[str] = []
    if count != expected_count:
        errors.append(f"paired200 count={count}, expected {expected_count}")
    if wins < min_wins:
        errors.append(
            f"paired200 whizzler_wins={wins}/{count} is below gate minimum {min_wins}/{expected_count}"
        )
    if speedup < min_speedup:
        errors.append(
            f"paired200 total_speedup={speedup:.4f}x is below gate minimum {min_speedup:.2f}x"
        )
    return errors, summary


def write_github_outputs(outputs: dict[str, str]) -> None:
    out_file = os.environ.get("GITHUB_OUTPUT")
    if not out_file:
        return
    with Path(out_file).open("a", encoding="utf-8") as fh:
        for k, v in outputs.items():
            fh.write(f"{k}={v}\n")


def write_step_summary(lines: list[str]) -> None:
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_file:
        return
    with Path(summary_file).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Whizzler PR size, line-cap, and benchmark gate.")
    p.add_argument("--repo", type=Path, default=Path("."), help="Path to git repository root.")
    p.add_argument("--base", type=str, help="Base commit/ref for PR diff.")
    p.add_argument("--head", type=str, default="HEAD", help="Head commit/ref for PR diff.")
    p.add_argument(
        "--max-files",
        type=int,
        default=DEFAULT_MAX_FILES,
        help=f"Maximum changed files allowed in a PR (default: {DEFAULT_MAX_FILES}).",
    )
    p.add_argument(
        "--max-lines",
        type=int,
        default=DEFAULT_MAX_LINES,
        help=f"Maximum lines allowed per new/under-limit source file (default: {DEFAULT_MAX_LINES}).",
    )
    p.add_argument(
        "--check-paired200",
        type=Path,
        default=None,
        help="Validate a paired200 JSON report against the runtime regression floor.",
    )
    p.add_argument("--min-wins", type=int, default=175, help="Minimum paired200 wins vs LLVM.")
    p.add_argument("--min-speedup", type=float, default=1.25, help="Minimum paired200 total speedup.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    errors: list[str] = []
    summary_lines: list[str] = []

    if args.base:
        repo = args.repo.resolve()
        changed = list_changed_files(repo, args.base, args.head)
        am_files = list_added_or_modified_files(repo, args.base, args.head)
        compiler_touched = touches_compiler_scope(changed)

        write_github_outputs(
            {
                "changed_files": str(len(changed)),
                "touches_compiler": "true" if compiler_touched else "false",
            }
        )

        file_errs = check_file_count(changed, args.max_files)
        line_errs = check_line_limits(repo, args.base, args.head, am_files, args.max_lines)
        errors.extend(file_errs)
        errors.extend(line_errs)

        status = "PASS" if not (file_errs or line_errs) else "FAIL"
        print(
            f"[pr-gate] files={len(changed)}/{args.max_files} "
            f"line_violations={len(line_errs)} touches_compiler={compiler_touched} status={status}"
        )
        summary_lines.extend(
            [
                "### PR Gate — Size & Hygiene",
                "",
                "| Check | Measured | Limit | Status |",
                "| --- | ---: | ---: | --- |",
                f"| Changed files | {len(changed)} | <= {args.max_files} | {'PASS' if not file_errs else 'FAIL'} |",
                f"| Source line cap (< {args.max_lines + 1}) | {len(line_errs)} violation(s) | 0 | {'PASS' if not line_errs else 'FAIL'} |",
                f"| Compiler/bench scope | `{'yes' if compiler_touched else 'no'}` | — | — |",
                "",
            ]
        )

    if args.check_paired200 is not None:
        p_errs, p_sum = check_paired200_report(
            args.check_paired200,
            min_wins=args.min_wins,
            min_speedup=args.min_speedup,
        )
        errors.extend(p_errs)
        wins = p_sum.get("whizzler_wins", 0)
        count = p_sum.get("count", 0)
        speedup = p_sum.get("total_speedup", 0.0)
        wz_ms = p_sum.get("total_whizzler_ms", 0.0)
        llvm_ms = p_sum.get("total_llvm_ms", 0.0)
        status = "PASS" if not p_errs else "FAIL"
        print(
            f"[pr-gate] paired200 wins={wins}/{count} (min {args.min_wins}) "
            f"speedup={speedup:.4f}x (min {args.min_speedup:.2f}x) "
            f"time={wz_ms:.2f}ms vs {llvm_ms:.2f}ms status={status}"
        )
        summary_lines.extend(
            [
                "### PR Gate — paired200 Runtime Floor",
                "",
                "| Metric | Measured | Gate | Status |",
                "| --- | ---: | ---: | --- |",
                f"| Wins vs LLVM | {wins}/{count} | >= {args.min_wins}/200 | {'PASS' if wins >= args.min_wins and count == 200 else 'FAIL'} |",
                f"| Total speedup | {speedup:.4f}x ({wz_ms:.2f} ms vs {llvm_ms:.2f} ms) | >= {args.min_speedup:.2f}x | {'PASS' if speedup >= args.min_speedup else 'FAIL'} |",
                "",
            ]
        )

    if summary_lines:
        write_step_summary(summary_lines)

    if errors:
        for err in errors:
            print(f"[pr-gate] ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
