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
from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_MAX_FILES = 25
DEFAULT_MAX_LINES = 1999

REQUIRED_SIMD_KERNELS = (
    "wz_bit_distance",
    "wz_sum",
    "wz_count",
    "wz_digits",
    "wz_find",
    "wz_delimiters",
    "wz_min_plus",
)

SOURCE_EXTENSIONS = {
    ".rs", ".py", ".sh", ".bash", ".zsh",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp",
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".go", ".rb", ".swift", ".m", ".mm",
}

COMPILER_PREFIXES = (
    "v2/",
    "crates/",
    "bench/runtime/algorithms200/",
    "bench/runtime/systems100/",
    "bench/internal/micro/assembly/",
    "bench/live/fixtures/",
    "bench/lib/",
)
COMPILER_EXACT = {
    "Cargo.toml",
    "Cargo.lock",
    "bench/compile/workspaces25/crates.py",
    "bench/lib/hw_metrics.py",
    "bench/lib/hw_counters.rs",
    "scripts/pr_gate.py",
    ".github/workflows/pr-gate.yml",
}

COMPLETENESS_PREFIXES = (
    "tools/opcode_audit/",
)


def is_source_file(rel_path: str) -> bool:
    return Path(rel_path).suffix.lower() in SOURCE_EXTENSIONS


def touches_compiler_scope(files: list[str]) -> bool:
    for f in files:
        if f in COMPILER_EXACT or f.startswith(COMPILER_PREFIXES) or f.startswith(COMPLETENESS_PREFIXES):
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
    warn_wins: int = 0,
    warn_speedup: float = 0.0,
) -> tuple[list[str], dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    summary = dict(data.get("summary", {}))
    count = int(summary.get("count", 0))
    wins = int(summary.get("whizzler_wins", 0))
    speedup = float(summary.get("total_speedup", 0.0))
    errors: list[str] = []
    warnings: list[str] = []
    if count != expected_count:
        errors.append(f"paired200 count={count}, expected {expected_count}")
    if wins < min_wins:
        errors.append(
            f"paired200 whizzler_wins={wins}/{count} is below gate minimum {min_wins}/{expected_count}"
        )
    elif warn_wins > min_wins and wins < warn_wins:
        warnings.append(
            f"paired200 whizzler_wins={wins}/{count} is below warning threshold "
            f"{warn_wins}/{expected_count} (hard floor {min_wins}/{expected_count})"
        )
    if speedup < min_speedup:
        errors.append(
            f"paired200 total_speedup={speedup:.4f}x is below gate minimum {min_speedup:.2f}x"
        )
    elif warn_speedup > min_speedup and speedup < warn_speedup:
        warnings.append(
            f"paired200 total_speedup={speedup:.4f}x is below warning threshold "
            f"{warn_speedup:.2f}x (hard floor {min_speedup:.2f}x)"
        )
    summary["warnings"] = warnings
    return errors, summary


def check_assembly_report(
    report_path: Path,
    *,
    min_checks: int = 30312,
    min_simd_speedup: float = 1.5,
) -> tuple[list[str], dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    checks = int(data.get("checks", 0))
    kernels = data.get("kernels", {})
    errors: list[str] = []
    if checks < min_checks:
        errors.append(f"assembly checks={checks}, expected >= {min_checks}")
    kernel_rows: list[dict] = []
    for k in REQUIRED_SIMD_KERNELS:
        entry = kernels.get(k)
        if not isinstance(entry, dict) or "llvm" not in entry or "whizzler" not in entry:
            errors.append(f"assembly missing kernel {k}")
            continue
        ll_ns = float(entry["llvm"].get("median_ns", 0.0))
        wz_ns = float(entry["whizzler"].get("median_ns", 0.0))
        speedup = (ll_ns / wz_ns) if wz_ns > 0.0 else 0.0
        kernel_rows.append({"name": k, "llvm_ns": ll_ns, "whizzler_ns": wz_ns, "speedup": speedup})
        if speedup < min_simd_speedup:
            errors.append(
                f"assembly kernel {k} speedup={speedup:.2f}x ({wz_ns:.1f}ns vs {ll_ns:.1f}ns LLVM) "
                f"is below gate minimum {min_simd_speedup:.2f}x"
            )
    return errors, {"checks": checks, "kernels": kernel_rows}


def check_systems100_report(
    report_path: Path,
    *,
    expected_count: int = 100,
    min_geomean: float = 0.90,
    min_wins: int = 0,
) -> tuple[list[str], dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    errors: list[str] = []
    # Keep seed 17 (or first seen entry per case) for timing summary.
    by_case: dict[str, tuple[float, float]] = {}
    for r in rows:
        name = r.get("case")
        us = r.get("us") or {}
        if not name or "llvm" not in us or "whizzler" not in us:
            continue
        if name not in by_case or r.get("seed") == 17:
            by_case[name] = (float(us["llvm"]), float(us["whizzler"]))
    count = len(by_case)
    if count != expected_count:
        errors.append(f"systems100 timed count={count}, expected {expected_count}")
    ratios: list[float] = []
    wins = 0
    tot_ll = 0.0
    tot_wz = 0.0
    for name, (ll_us, wz_us) in sorted(by_case.items()):
        if ll_us <= 0.0 or wz_us <= 0.0:
            errors.append(f"systems100 invalid timing for {name}: llvm={ll_us}, whizzler={wz_us}")
            continue
        tot_ll += ll_us
        tot_wz += wz_us
        ratio = ll_us / wz_us
        ratios.append(ratio)
        if ratio >= 1.0:
            wins += 1
    geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else 0.0
    total_speedup = (tot_ll / tot_wz) if tot_wz > 0.0 else 0.0
    if geomean < min_geomean:
        errors.append(
            f"systems100 geomean={geomean:.4f}x is below gate minimum {min_geomean:.2f}x"
        )
    if wins < min_wins:
        errors.append(
            f"systems100 wins={wins}/{count} is below gate minimum {min_wins}/{expected_count}"
        )
    return errors, {
        "count": count,
        "wins": wins,
        "geomean": geomean,
        "total_speedup": total_speedup,
        "total_llvm_ms": tot_ll / 1000.0,
        "total_whizzler_ms": tot_wz / 1000.0,
    }


def check_crates_report(
    report_path: Path,
    *,
    profile: str,
    expected_projects: list[str],
    min_speedup: float,
    warn_speedup: float = 0.0,
    require_replay: bool = False,
) -> tuple[list[str], dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    projects = data.get("projects", {})
    key = "cold_release_s" if profile == "release" else "cold_debug_s"
    errors: list[str] = []
    warnings: list[str] = []
    rows: list[dict] = []
    tot_cargo = 0.0
    tot_wz = 0.0
    total_fallbacks = 0
    for name in expected_projects:
        entry = projects.get(name)
        if not isinstance(entry, dict):
            errors.append(f"crates({profile}) missing project {name}")
            continue
        if "error" in entry:
            errors.append(f"crates({profile}) project {name} failed: {entry['error']}")
            continue
        fbs = (entry.get("llvm_fallbacks") or {}).get(profile) or []
        total_fallbacks += len(fbs)
        if fbs:
            errors.append(f"crates({profile}) project {name} had {len(fbs)} LLVM fallback(s)")
        timings = entry.get(key)
        if not isinstance(timings, dict) or not timings.get("cargo") or not timings.get("whizzler"):
            errors.append(f"crates({profile}) project {name} missing {key}")
            continue
        c_s = float(timings["cargo"])
        w_s = float(timings["whizzler"])
        tot_cargo += c_s
        tot_wz += w_s
        replayed = None
        if profile == "release":
            rep = entry.get("release_replay_s") or {}
            replayed = bool(rep.get("replayed", False))
            if require_replay and not replayed:
                errors.append(f"crates(release) project {name} did not restore whole tree on replay")
        rows.append(
            {
                "name": name,
                "cargo_s": c_s,
                "whizzler_s": w_s,
                "speedup": c_s / w_s if w_s > 0.0 else 0.0,
                "fallbacks": len(fbs),
                "replayed": replayed,
            }
        )
    agg_speedup = (tot_cargo / tot_wz) if tot_wz > 0.0 else 0.0
    if len(rows) == len(expected_projects):
        if agg_speedup < min_speedup:
            errors.append(
                f"crates({profile}) aggregate speedup={agg_speedup:.2f}x "
                f"({tot_wz:.1f}s vs {tot_cargo:.1f}s Cargo) is below gate minimum {min_speedup:.2f}x"
            )
        elif warn_speedup > min_speedup and agg_speedup < warn_speedup:
            warnings.append(
                f"crates({profile}) aggregate speedup={agg_speedup:.2f}x "
                f"({tot_wz:.1f}s vs {tot_cargo:.1f}s Cargo) is below warning threshold "
                f"{warn_speedup:.2f}x (hard floor {min_speedup:.2f}x)"
            )
    return errors, {
        "profile": profile,
        "rows": rows,
        "total_cargo_s": tot_cargo,
        "total_whizzler_s": tot_wz,
        "aggregate_speedup": agg_speedup,
        "total_fallbacks": total_fallbacks,
        "warnings": warnings,
    }


# Each suite has separate wall-clock floors, even in a combined invocation.
INSN_FLOORS = {
    "assembly": ("min_simd_speedup",),
    "paired200": ("min_wins", "min_speedup"),
    "systems100": ("min_geomean",),
}


def valid_count(value: object) -> bool:
    # JSON booleans are ints in Python. Reject them and non-finite numbers.
    return type(value) in (int, float) and 0 < value <= sys.float_info.max


def instruction_suite(suite: str, data: dict) -> dict:
    """Normalize the same selected measurements for publication and PR checks."""
    meta = (data.get("summary", {}) if suite == "paired200" else data).get("hw_meta") or {}
    seed = None
    if suite == "assembly":
        expected = len(REQUIRED_SIMD_KERNELS)
        kernels = data.get("kernels", {})
        samples = {name: kernels.get(name) or {} for name in REQUIRED_SIMD_KERNELS}
    else:
        expected = 200 if suite == "paired200" else 100
        key = "name" if suite == "paired200" else "case"
        selected: dict[str, dict] = {}
        for row in data.get("rows", []):
            name = row.get(key)
            if isinstance(name, str) and name and (name not in selected or row.get("seed") == 17):
                selected[name] = row
        samples = {name: row.get("hw") or {} for name, row in selected.items()}
        seed = next(iter(selected.values()), {}).get("seed")

    first = next(iter(samples.values()), {}).get("whizzler") or {}

    def field(key: str, default):
        return meta.get(f"hw_{key}") or meta.get(key) or first.get(f"hw_{key}", default)

    def counts(engine: str) -> dict[str, float]:
        result = {}
        for name, sample in samples.items():
            value = (sample.get(engine) or {}).get("hw_instructions")
            if valid_count(value):
                result[name] = float(value)
        return result

    cases = counts("whizzler")
    supported = len(cases) == len(samples) == expected
    return {
        "instructions_supported": supported,
        "hw_source": field("source", ""),
        "hw_scope": field("scope", ""),
        "hw_agg": field("agg", "min"),
        "hw_repeats": field("repeats", 1),
        **({"seed": seed} if seed is not None else {}),
        "cases": cases if supported else {},
        "llvm_cases": counts("llvm") if supported else {},
    }


def build_insn_baseline(args: argparse.Namespace) -> None:
    suites = {}
    for suite in INSN_FLOORS:
        path = getattr(args, f"{suite}_report")
        if path is not None:
            suites[suite] = instruction_suite(suite, json.loads(path.read_text(encoding="utf-8")))
    if not args.os_id or not suites:
        raise ValueError("--build-insn-baseline requires --os-id and at least one suite report")
    baseline = {
        "schema_version": 1,
        "os_id": args.os_id,
        "commit": args.commit,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "suites": suites,
    }
    args.build_insn_baseline.write_text(
        json.dumps(baseline, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_insn_baseline(args: argparse.Namespace, suite: str, current: dict) -> tuple[str, dict] | None:
    if args.insn_baseline is None:
        return None
    try:
        doc = json.loads(args.insn_baseline.read_text(encoding="utf-8"))
        if type(doc["schema_version"]) is not int or doc["schema_version"] != 1:
            return None
        if not isinstance(doc.get("commit", ""), str):
            return None
        if args.os_id and doc["os_id"] != args.os_id:
            return None
        base = doc["suites"][suite]
        cases = base["cases"]
        if base["instructions_supported"] is not True or not isinstance(cases, dict) or not cases:
            return None
        if not all(name and valid_count(value) for name, value in cases.items()):
            return None
        for key in ("hw_source", "hw_scope"):
            if not isinstance(base[key], str) or not base[key].strip() or base[key] != current[key]:
                return None
        base_seed = base.get("seed")
        curr_seed = current.get("seed")
        if base_seed is not None and type(base_seed) is not int:
            return None
        if base_seed != curr_seed:
            return None
        return doc.get("commit") or "unknown", cases
    except (OSError, ValueError, KeyError, TypeError):
        return None


def compare_instructions(
    args: argparse.Namespace, suite: str, current: dict, commit: str, base: dict
) -> tuple[list[str], list[str], list[str]]:
    cases = current["cases"]
    new_cases = sorted(cases.keys() - base.keys())
    ratios = {name: cases[name] / count for name, count in base.items()}
    geomean = math.exp(math.fsum(math.log(r) for r in ratios.values()) / len(ratios))
    total = sum(cases[name] for name in base) / sum(base.values())
    ranked = sorted(ratios, key=ratios.__getitem__, reverse=True)
    errors: list[str] = []
    warnings: list[str] = []

    # Compare ratios directly so e.g. (1.02 - 1) * 100 doesn't exceed 2%.
    if geomean > 1 + args.max_insn_geomean_pct / 100:
        errors.append(
            f"{suite} instruction geomean {geomean - 1:+.3%} exceeds {args.max_insn_geomean_pct:+g}%"
        )
    failures = 0
    for name in ranked:
        ratio = ratios[name]
        detail = f"{suite} instructions {name} {ratio - 1:+.3%}"
        if ratio > 1 + args.max_insn_case_pct / 100:
            failures += 1
            if failures <= 10:
                errors.append(f"{detail} exceeds {args.max_insn_case_pct:+g}%")
        elif ratio > 1 + args.warn_insn_case_pct / 100:
            warnings.append(f"{detail} exceeds warning threshold {args.warn_insn_case_pct:+g}%")
    if failures > 10:
        errors.append(f"{suite} instructions: {failures - 10} additional cases above limit")

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    if errors and args.allow_insn_increase:
        status = "OVERRIDE"
        warnings.extend(f"[allow-insn-increase override] {err}" for err in errors)
        errors = []

    lines = [
        f"**{status}** · Geomean {geomean - 1:+.3%} · Total {total - 1:+.3%} · "
        f"main `{commit}` · `{current['hw_source']}/{current['hw_scope']}`",
        "",
        "| Case | Main | PR | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ranked[:5]:
        lines.append(f"| `{name}` | {base[name]:,.2f} | {cases[name]:,.2f} | {ratios[name] - 1:+.3%} |")
    if new_cases:
        lines.extend(["", "New cases excluded from comparison: " + ", ".join(new_cases)])
    if status == "OVERRIDE":
        lines.extend(["", "Instruction increases allowed by `allow-insn-increase`."])
    return errors, warnings, lines


def check_instructions(
    args: argparse.Namespace, suite: str, current: dict
) -> tuple[list[str], list[str], list[str]]:
    """Only measured regressions reach the label override in compare_instructions."""
    if not current["instructions_supported"]:
        if args.insn_mode == "opportunistic":
            for floor in INSN_FLOORS[suite]:
                fallback = getattr(args, f"fallback_{floor}")
                if fallback is not None:
                    setattr(args, floor, fallback)
            return [], [], ["PMU unavailable — strict wall-clock fallback active."]
        error = f"{suite} requires positive finite Whizzler instruction counts for every case"
    else:
        baseline = load_insn_baseline(args, suite, current)
        if baseline is None:
            os_id = args.os_id or ("linux-x64" if args.insn_mode == "require" else "macos-arm64")
            error = (
                f"Missing or invalid main instruction baseline for {suite}; trigger "
                f"workflow_dispatch on main to refresh pr-gate-insns-{os_id} before merging."
            )
        else:
            commit, base = baseline
            missing = sorted(base.keys() - current["cases"].keys())
            if not missing:
                return compare_instructions(args, suite, current, commit, base)
            error = f"{suite} missing baseline cases in PR: {', '.join(missing)}"
    return [error], [], [f"**FAIL** — {error}"]


def build_whizzle_warning_payload(
    warnings: list[str],
    *,
    label: str = "",
    failed: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env_map = os.environ if env is None else env
    repo = (env_map.get("GITHUB_REPOSITORY") or "").strip()
    pr_num = (env_map.get("PR_NUMBER") or "").strip()
    if not pr_num:
        ref = (env_map.get("GITHUB_REF") or "").strip()
        if ref.startswith("refs/pull/"):
            parts = ref.split("/")
            if len(parts) >= 3 and parts[2].isdigit():
                pr_num = parts[2]
    branch = (env_map.get("GITHUB_HEAD_REF") or env_map.get("GITHUB_REF_NAME") or "").strip()
    pr_title = (env_map.get("PR_TITLE") or "").strip()
    server = (env_map.get("GITHUB_SERVER_URL") or "https://github.com").rstrip("/")
    pr_url = (env_map.get("PR_URL") or "").strip()
    if not pr_url and repo and pr_num:
        pr_url = f"{server}/{repo}/pull/{pr_num}"
    run_id = (env_map.get("GITHUB_RUN_ID") or "").strip()
    run_url = f"{server}/{repo}/actions/runs/{run_id}" if (repo and run_id) else ""

    status = "FAILED" if failed else "PASS with warning"
    scope = f" ({label})" if label else ""
    title = f"PR Gate warning{scope} [{status}]"
    context_parts: list[str] = []
    if repo:
        context_parts.append(repo)
    if pr_num:
        context_parts.append(f"PR #{pr_num}")
    if branch:
        context_parts.append(f"({branch})")
    if context_parts:
        title = f"{title} — {' '.join(context_parts)}"

    lines: list[str] = []
    if pr_title:
        lines.append(f"Title: {pr_title}")
    for warn in warnings:
        lines.append(f"- {warn}")
    if pr_url and run_url:
        lines.append(f"PR: {pr_url}")

    payload: dict[str, str] = {
        "title": title,
        "text": "\n".join(lines) if lines else title,
    }
    if run_url:
        payload["url"] = run_url
        payload["url_label"] = "View Actions run"
    elif pr_url:
        payload["url"] = pr_url
        payload["url_label"] = "View pull request"
    return payload


def send_whizzle_webhook(
    webhook_url: str,
    payload: Mapping[str, str] | str,
    *,
    timeout: float = 10.0,
) -> tuple[bool, str]:
    parsed = urllib.parse.urlparse(webhook_url)
    is_https = parsed.scheme == "https" and bool(parsed.netloc)
    is_local_http = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1")
    if not (is_https or is_local_http):
        return False, "unsupported webhook URL scheme"

    body = {"text": payload} if isinstance(payload, str) else dict(payload)
    encoded = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=encoded,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "whizzler-pr-gate/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            if 200 <= code < 300:
                return True, f"HTTP {code}"
            return False, f"HTTP {code}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return False, f"network error ({type(exc.reason).__name__})"
    except TimeoutError:
        return False, "timeout"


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


def check_completeness_report(
    report_path: Path, *, allow_skipped: bool = False
) -> tuple[list[str], dict]:
    """Validate a tools.opcode_audit JSON report against zero regressions."""
    errors: list[str] = []
    summary: dict = {"rows": [], "regressions": 0, "newly_fixed": 0}
    if not report_path.is_file():
        return [f"Missing completeness report: {report_path}"], summary
    try:
        doc = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Invalid completeness report {report_path}: {exc}"], summary
    if (
        not isinstance(doc, dict)
        or type(doc.get("schema_version")) is not int
        or doc.get("schema_version") != 1
    ):
        return [f"Unsupported completeness report schema in {report_path}"], summary

    layers = doc.get("layers")
    if not isinstance(layers, dict) or not layers:
        return [f"Completeness report {report_path} has no evaluated layers"], summary

    def _fmt_cov(passed: int, total: int) -> str:
        if total <= 0:
            return "—"
        return f"{passed}/{total} ({(100.0 * passed / total):.1f}%)"

    if isinstance(layers.get("ir_matrix"), dict):
        for arch, info in sorted(layers["ir_matrix"].get("arches", {}).items()):
            if not isinstance(info, dict):
                continue
            summary["rows"].append(
                {
                    "layer": "IR Matrix",
                    "scope": arch,
                    "coverage": _fmt_cov(int(info.get("passed", 0)), int(info.get("total_cells", 0))),
                    "known_gaps": len(info.get("known_gaps", [])),
                    "regressions": len(info.get("regressions", [])),
                    "status": str(info.get("status", "UNKNOWN")),
                }
            )
    if isinstance(layers.get("intrinsics"), dict):
        info = layers["intrinsics"]
        summary["rows"].append(
            {
                "layer": "Intrinsics",
                "scope": "core::arch + simd_*",
                "coverage": _fmt_cov(
                    int(info.get("total_passed", 0)), int(info.get("total_intrinsics", 0))
                ),
                "known_gaps": len(info.get("known_gaps", [])),
                "regressions": len(info.get("regressions", [])),
                "status": str(info.get("status", "UNKNOWN")),
            }
        )
        for sym in info.get("undefined_llvm_syms", []):
            errors.append(f"completeness intrinsics undefined llvm symbol: {sym}")
        for enc in info.get("invalid_disasm", []):
            errors.append(f"completeness intrinsics invalid encoding: {enc}")
        tiers = info.get("tiers")
        if isinstance(tiers, dict):
            for tname, tinfo in sorted(tiers.items()):
                if not isinstance(tinfo, dict):
                    continue
                tstatus = str(tinfo.get("status", "ok"))
                if tstatus == "error":
                    errors.append(
                        f"completeness intrinsics.{tname} error: {tinfo.get('error', 'compile error')}"
                    )
                elif not allow_skipped and tstatus.startswith("skipped"):
                    errors.append(f"completeness intrinsics.{tname} was skipped ({tstatus})")
    if isinstance(layers.get("isa_diff"), dict):
        for arch, info in sorted(layers["isa_diff"].get("arches", {}).items()):
            if not isinstance(info, dict):
                continue
            summary["rows"].append(
                {
                    "layer": "ISA Diff",
                    "scope": f"{arch} ({info.get('oracle', '')})".strip(),
                    "coverage": _fmt_cov(
                        int(info.get("supported_forms", 0)), int(info.get("total_valid_forms", 0))
                    ),
                    "known_gaps": len(info.get("known_gaps", [])),
                    "regressions": len(info.get("regressions", [])),
                    "status": str(info.get("status", "UNKNOWN")),
                }
            )
            for panic in info.get("panics", []):
                errors.append(f"completeness isa_diff.{arch} encoder panic: {panic}")
            if not allow_skipped and str(info.get("status", "")).startswith("skipped"):
                errors.append(f"completeness isa_diff.{arch} was skipped ({info.get('status')})")

    regressions = doc.get("regressions", [])
    newly_fixed = doc.get("newly_fixed", [])
    hard_errors = doc.get("errors", [])
    if not isinstance(regressions, list) or not isinstance(newly_fixed, list) or not isinstance(hard_errors, list):
        return [f"Invalid completeness report list fields in {report_path}"], summary
    summary["regressions"] = len(regressions)
    summary["newly_fixed"] = len(newly_fixed)

    for hard in hard_errors:
        errors.append(f"completeness error: {hard}")
    for reg in regressions[:30]:
        errors.append(f"completeness regression: {reg}")
    if len(regressions) > 30:
        errors.append(f"completeness regression: ... and {len(regressions) - 30} more")
    if doc.get("status") != "PASS" and not errors:
        errors.append(f"completeness report status is {doc.get('status')!r}, expected 'PASS'")

    return errors, summary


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
    p.add_argument("--warn-wins", type=int, default=0, help="Warn if paired200 wins pass --min-wins but fall below this.")
    p.add_argument("--min-speedup", type=float, default=1.25, help="Minimum paired200 total speedup.")
    p.add_argument("--warn-speedup", type=float, default=0.0, help="Warn if paired200 speedup passes --min-speedup but falls below this.")
    p.add_argument("--check-assembly", type=Path, default=None, help="Validate bench/assembly results.json.")
    p.add_argument("--min-simd-speedup", type=float, default=1.5, help="Minimum per-kernel assembly SIMD speedup.")
    p.add_argument("--check-systems100", type=Path, default=None, help="Validate bench/systems100 JSON report.")
    p.add_argument("--min-geomean", type=float, default=0.90, help="Minimum systems100 geomean speedup.")
    p.add_argument("--min-s100-wins", type=int, default=0, help="Minimum systems100 wins vs LLVM.")
    p.add_argument("--build-insn-baseline", type=Path, help="Export suite instruction counts to JSON.")
    p.add_argument("--os-id", default="", help="Baseline platform ID, e.g. linux-x64.")
    p.add_argument("--commit", default="")
    p.add_argument("--assembly-report", type=Path)
    p.add_argument("--paired200-report", type=Path)
    p.add_argument("--systems100-report", type=Path)
    p.add_argument("--insn-mode", choices=("off", "require", "opportunistic"), default="off")
    p.add_argument("--insn-baseline", type=Path, help="Main instruction baseline for this platform.")
    p.add_argument("--max-insn-geomean-pct", type=float, default=0.3)
    p.add_argument("--warn-insn-case-pct", type=float, default=1.0)
    p.add_argument("--max-insn-case-pct", type=float, default=2.0)
    p.add_argument("--allow-insn-increase", action="store_true")
    p.add_argument("--fallback-min-simd-speedup", type=float)
    p.add_argument("--fallback-min-wins", type=int)
    p.add_argument("--fallback-min-speedup", type=float)
    p.add_argument("--fallback-min-geomean", type=float)
    p.add_argument("--check-crates", type=Path, default=None, help="Validate bench/compile/workspaces25/crates.py JSON report.")
    p.add_argument(
        "--check-completeness",
        type=Path,
        default=None,
        help="Validate tools.opcode_audit JSON report against zero ratchet regressions.",
    )
    p.add_argument("--crates-profile", choices=["release", "debug"], default="release")
    p.add_argument("--expected-projects", type=str, default="serde_json,ripgrep,just,bat")
    p.add_argument("--min-compile-speedup", type=float, default=1.0, help="Minimum aggregate compile speedup vs Cargo.")
    p.add_argument(
        "--warn-compile-speedup",
        type=float,
        default=0.0,
        help="Warn if aggregate compile speedup passes --min-compile-speedup but falls below this.",
    )
    p.add_argument("--require-replay", action="store_true", help="Require whole-tree replay on release flagship crates.")
    p.add_argument("--label", type=str, default="", help="Optional platform label for step summary headings.")
    p.add_argument(
        "--whizzle-webhook-url",
        type=str,
        default="",
        help="Optional Whizzle channel webhook URL for warnings (defaults to WHIZZLE_PR_GATE_WEBHOOK_URL env var).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.build_insn_baseline is not None:
        try:
            build_insn_baseline(args)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"[pr-gate] ERROR: cannot build instruction baseline: {exc}", file=sys.stderr)
            return 1
        return 0

    errors: list[str] = []
    warnings: list[str] = []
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

    tag = f" ({args.label})" if args.label else ""
    instruction_lines: list[str] = []
    if args.insn_mode != "off":
        for suite in INSN_FLOORS:
            path = getattr(args, f"check_{suite}")
            if path is None:
                continue
            current = instruction_suite(suite, json.loads(path.read_text(encoding="utf-8")))
            insn_errors, insn_warnings, lines = check_instructions(args, suite, current)
            errors.extend(insn_errors)
            warnings.extend(insn_warnings)
            print(f"[pr-gate] {suite}{tag} instructions: {lines[0]}")
            instruction_lines.extend([f"### PR Gate — {suite} Instructions{tag}", "", *lines, ""])

    if args.check_assembly is not None:
        a_errs, a_sum = check_assembly_report(
            args.check_assembly, min_simd_speedup=args.min_simd_speedup
        )
        errors.extend(a_errs)
        status = "PASS" if not a_errs else "FAIL"
        print(
            f"[pr-gate] assembly{tag} checks={a_sum['checks']} "
            f"kernels={len(a_sum['kernels'])}/{len(REQUIRED_SIMD_KERNELS)} status={status}"
        )
        summary_lines.extend(
            [
                f"### PR Gate — Assembly & SIMD Kernels{tag}",
                "",
                "| Kernel | LLVM (ns) | Whizzler (ns) | Speedup | Gate | Status |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for kr in a_sum["kernels"]:
            ok = kr["speedup"] >= args.min_simd_speedup
            summary_lines.append(
                f"| `{kr['name']}` | {kr['llvm_ns']:.1f} | {kr['whizzler_ns']:.1f} | "
                f"{kr['speedup']:.2f}x | >= {args.min_simd_speedup:.2f}x | {'PASS' if ok else 'FAIL'} |"
            )
        summary_lines.append("")

    if args.check_paired200 is not None:
        p_errs, p_sum = check_paired200_report(
            args.check_paired200,
            min_wins=args.min_wins,
            min_speedup=args.min_speedup,
            warn_wins=args.warn_wins,
            warn_speedup=args.warn_speedup,
        )
        p_warns = p_sum.get("warnings", [])
        errors.extend(p_errs)
        warnings.extend(p_warns)
        wins = p_sum.get("whizzler_wins", 0)
        count = p_sum.get("count", 0)
        speedup = p_sum.get("total_speedup", 0.0)
        wz_ms = p_sum.get("total_whizzler_ms", 0.0)
        llvm_ms = p_sum.get("total_llvm_ms", 0.0)
        status = "FAIL" if p_errs else ("WARN" if p_warns else "PASS")
        warn_wins_note = f", warn < {args.warn_wins}" if args.warn_wins > args.min_wins else ""
        warn_spd_note = f", warn < {args.warn_speedup:.2f}x" if args.warn_speedup > args.min_speedup else ""
        print(
            f"[pr-gate] paired200{tag} wins={wins}/{count} (min {args.min_wins}{warn_wins_note}) "
            f"speedup={speedup:.4f}x (min {args.min_speedup:.2f}x{warn_spd_note}) "
            f"time={wz_ms:.2f}ms vs {llvm_ms:.2f}ms status={status}"
        )
        wins_status = (
            "FAIL"
            if wins < args.min_wins or count != 200
            else ("WARN" if args.warn_wins > args.min_wins and wins < args.warn_wins else "PASS")
        )
        spd_status = (
            "FAIL"
            if speedup < args.min_speedup
            else ("WARN" if args.warn_speedup > args.min_speedup and speedup < args.warn_speedup else "PASS")
        )
        wins_gate = (
            f">= {args.min_wins}/200 (warn < {args.warn_wins})"
            if args.warn_wins > args.min_wins
            else f">= {args.min_wins}/200"
        )
        spd_gate = (
            f">= {args.min_speedup:.2f}x (warn < {args.warn_speedup:.2f}x)"
            if args.warn_speedup > args.min_speedup
            else f">= {args.min_speedup:.2f}x"
        )
        summary_lines.extend(
            [
                f"### PR Gate — paired200 Runtime Floor{tag}",
                "",
                "| Metric | Measured | Gate | Status |",
                "| --- | ---: | ---: | --- |",
                f"| Wins vs LLVM | {wins}/{count} | {wins_gate} | {wins_status} |",
                f"| Total speedup | {speedup:.4f}x ({wz_ms:.2f} ms vs {llvm_ms:.2f} ms) | {spd_gate} | {spd_status} |",
                "",
            ]
        )

    if args.check_systems100 is not None:
        s_errs, s_sum = check_systems100_report(
            args.check_systems100,
            min_geomean=args.min_geomean,
            min_wins=args.min_s100_wins,
        )
        errors.extend(s_errs)
        status = "PASS" if not s_errs else "FAIL"
        print(
            f"[pr-gate] systems100{tag} count={s_sum['count']}/100 wins={s_sum['wins']}/100 "
            f"geomean={s_sum['geomean']:.4f}x (min {args.min_geomean:.2f}x) "
            f"total={s_sum['total_speedup']:.4f}x status={status}"
        )
        summary_lines.extend(
            [
                f"### PR Gate — systems100 Parity & Runtime Floor{tag}",
                "",
                "| Metric | Measured | Gate | Status |",
                "| --- | ---: | ---: | --- |",
                f"| Cases timed | {s_sum['count']}/100 | 100/100 | {'PASS' if s_sum['count'] == 100 else 'FAIL'} |",
                f"| Geomean speedup | {s_sum['geomean']:.4f}x | >= {args.min_geomean:.2f}x | {'PASS' if s_sum['geomean'] >= args.min_geomean else 'FAIL'} |",
                f"| Wins vs LLVM | {s_sum['wins']}/100 | >= {args.min_s100_wins}/100 | {'PASS' if s_sum['wins'] >= args.min_s100_wins else 'FAIL'} |",
                "",
            ]
        )

    if args.check_completeness is not None:
        comp_errs, comp_sum = check_completeness_report(args.check_completeness)
        errors.extend(comp_errs)
        status = "PASS" if not comp_errs else "FAIL"
        print(
            f"[pr-gate] completeness{tag} layers={len(comp_sum['rows'])} "
            f"regressions={comp_sum['regressions']} newly_fixed={comp_sum['newly_fixed']} "
            f"status={status}"
        )
        summary_lines.extend(
            [
                f"### PR Gate — Opcode, Intrinsic & ISA Completeness{tag}",
                "",
                "| Layer | Scope | Coverage | Known gaps | Regressions | Status |",
                "| --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in comp_sum["rows"]:
            summary_lines.append(
                f"| {row['layer']} | `{row['scope']}` | {row['coverage']} | "
                f"{row['known_gaps']} | {row['regressions']} | {row['status']} |"
            )
        summary_lines.append("")

    if args.check_crates is not None:
        expected = [p.strip() for p in args.expected_projects.split(",") if p.strip()]
        c_errs, c_sum = check_crates_report(
            args.check_crates,
            profile=args.crates_profile,
            expected_projects=expected,
            min_speedup=args.min_compile_speedup,
            warn_speedup=args.warn_compile_speedup,
            require_replay=args.require_replay,
        )
        c_warns = c_sum.get("warnings", [])
        errors.extend(c_errs)
        warnings.extend(c_warns)
        status = "FAIL" if c_errs else ("WARN" if c_warns else "PASS")
        warn_note = (
            f", warn < {args.warn_compile_speedup:.2f}x"
            if args.warn_compile_speedup > args.min_compile_speedup
            else ""
        )
        print(
            f"[pr-gate] flagship-{args.crates_profile}{tag} "
            f"total={c_sum['total_whizzler_s']:.2f}s vs {c_sum['total_cargo_s']:.2f}s Cargo "
            f"({c_sum['aggregate_speedup']:.2f}x, min {args.min_compile_speedup:.2f}x{warn_note}) "
            f"fallbacks={c_sum['total_fallbacks']} status={status}"
        )
        summary_lines.extend(
            [
                f"### PR Gate — Flagship 4 Compile Time ({args.crates_profile}){tag}",
                "",
                "| Project | Cargo (s) | Whizzler (s) | Speedup | Fallbacks | Replay |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for cr in c_sum["rows"]:
            rep_s = "—" if cr["replayed"] is None else ("PASS" if cr["replayed"] else "FAIL")
            summary_lines.append(
                f"| `{cr['name']}` | {cr['cargo_s']:.2f} | {cr['whizzler_s']:.2f} | "
                f"{cr['speedup']:.2f}x | {cr['fallbacks']} | {rep_s} |"
            )
        summary_lines.extend(
            [
                f"| **Total ({len(c_sum['rows'])}/{len(expected)})** | **{c_sum['total_cargo_s']:.2f}** | "
                f"**{c_sum['total_whizzler_s']:.2f}** | **{c_sum['aggregate_speedup']:.2f}x** "
                f"(min {args.min_compile_speedup:.2f}x{warn_note}) | "
                f"**{c_sum['total_fallbacks']}** | **{status}** |",
                "",
            ]
        )

    summary_lines.extend(instruction_lines)
    if summary_lines:
        write_step_summary(summary_lines)

    if warnings:
        for warn in warnings:
            print(f"[pr-gate] WARNING: {warn}", file=sys.stderr)
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::warning title=PR Gate{tag}::{warn}")
        webhook_url = (
            args.whizzle_webhook_url or os.environ.get("WHIZZLE_PR_GATE_WEBHOOK_URL", "")
        ).strip()
        if webhook_url:
            payload = build_whizzle_warning_payload(
                warnings,
                label=args.label,
                failed=bool(errors),
            )
            ok, detail = send_whizzle_webhook(webhook_url, payload)
            if ok:
                print(f"[pr-gate] Sent {len(warnings)} warning(s) to Whizzle ({detail})")
            else:
                print(
                    f"[pr-gate] WARNING: failed to notify Whizzle webhook ({detail})",
                    file=sys.stderr,
                )
        else:
            print(
                "[pr-gate] WHIZZLE_PR_GATE_WEBHOOK_URL not set; skipping Whizzle notification.",
                file=sys.stderr,
            )

    if errors:
        for err in errors:
            print(f"[pr-gate] ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
