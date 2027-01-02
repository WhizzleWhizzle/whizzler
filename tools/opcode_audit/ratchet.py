# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Ratchet allowlist comparison and JSON/Markdown gap reporting for opcode_audit."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent / "expected_gaps.json"


def empty_baseline() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "ir_matrix": {"x86_64": [], "arm64": []},
        "intrinsics": {"gaps": []},
        "isa_diff": {"x86_64": [], "arm64": []},
    }


def load_baseline(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return empty_baseline()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"baseline {path} must be a JSON object")
    base = empty_baseline()
    for arch in ("x86_64", "arm64"):
        ir_vals = raw.get("ir_matrix", {}).get(arch, [])
        isa_vals = raw.get("isa_diff", {}).get(arch, [])
        if isinstance(ir_vals, list):
            base["ir_matrix"][arch] = sorted({str(x) for x in ir_vals})
        if isinstance(isa_vals, list):
            base["isa_diff"][arch] = sorted({str(x) for x in isa_vals})
    int_vals = raw.get("intrinsics", {}).get("gaps", [])
    if isinstance(int_vals, list):
        base["intrinsics"]["gaps"] = sorted({str(x) for x in int_vals})
    return base


def save_baseline(path: Path, baseline: Mapping[str, Any]) -> None:
    normalized = {
        "schema_version": SCHEMA_VERSION,
        "ir_matrix": {
            "x86_64": sorted({str(x) for x in baseline.get("ir_matrix", {}).get("x86_64", [])}),
            "arm64": sorted({str(x) for x in baseline.get("ir_matrix", {}).get("arm64", [])}),
        },
        "intrinsics": {
            "gaps": sorted({str(x) for x in baseline.get("intrinsics", {}).get("gaps", [])}),
        },
        "isa_diff": {
            "x86_64": sorted({str(x) for x in baseline.get("isa_diff", {}).get("x86_64", [])}),
            "arm64": sorted({str(x) for x in baseline.get("isa_diff", {}).get("arm64", [])}),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf-8")


def diff_gap_set(observed: list[str], allowlisted: list[str]) -> dict[str, Any]:
    obs_set = {str(x) for x in observed}
    allow_set = {str(x) for x in allowlisted}
    return {
        "observed_count": len(obs_set),
        "allowlisted_count": len(allow_set),
        "known_gaps": sorted(obs_set & allow_set),
        "regressions": sorted(obs_set - allow_set),
        "newly_fixed": sorted(allow_set - obs_set),
    }


def _executed_intrinsic_prefixes(intrinsic_results: Mapping[str, Any]) -> set[str]:
    """Return `(tier|O<opt>|)` prefixes that actually ran with status == 'ok'."""
    prefixes: set[str] = set()
    for tname, tinfo in intrinsic_results.get("tiers", {}).items():
        if not isinstance(tinfo, Mapping) or tinfo.get("status") != "ok":
            continue
        opt_map = tinfo.get("opt_levels")
        if isinstance(opt_map, Mapping) and opt_map:
            for opt_key in opt_map:
                prefixes.add(f"{tname}|{opt_key}|")
        else:
            prefixes.add(f"{tname}|")
    return prefixes


def evaluate_report(
    *,
    ir_results: Mapping[str, Any] | None,
    intrinsic_results: Mapping[str, Any] | None,
    isa_results: Mapping[str, Any] | None,
    baseline: Mapping[str, Any],
    elapsed_s: float,
    strict_ratchet: bool = False,
    allow_skipped: bool = False,
) -> dict[str, Any]:
    """Compare all executed layer results against the ratchet baseline."""
    layers: dict[str, Any] = {}
    all_regressions: list[str] = []
    all_newly_fixed: list[str] = []
    hard_errors: list[str] = []

    if ir_results is not None:
        ir_layer: dict[str, Any] = {"arches": {}, "total_cells": 0, "passed": 0}
        for arch, res in sorted(ir_results.items()):
            allow = baseline.get("ir_matrix", {}).get(arch, [])
            total_cells = int(res.get("total_cells", 0))
            passed = int(res.get("passed", 0))
            if res.get("error") and total_cells == 0:
                diff = {
                    "observed_count": 0,
                    "allowlisted_count": len(allow),
                    "known_gaps": [],
                    "regressions": [],
                    "newly_fixed": [],
                }
            else:
                observed = sorted(
                    set(res.get("expected_gaps", [])) | set(res.get("unexpected_failures", []))
                )
                diff = diff_gap_set(observed, allow)
            ir_layer["total_cells"] += total_cells
            ir_layer["passed"] += passed
            ir_layer["arches"][arch] = {
                "status": "FAIL" if diff["regressions"] or res.get("error") else "PASS",
                "total_cells": total_cells,
                "passed": passed,
                "elapsed_ms": res.get("elapsed_ms", 0),
                "error": res.get("error"),
                **diff,
            }
            if res.get("error"):
                hard_errors.append(f"ir_matrix.{arch}: {res['error']}")
            all_regressions.extend(f"ir_matrix.{arch}: {g}" for g in diff["regressions"])
            all_newly_fixed.extend(f"ir_matrix.{arch}: {g}" for g in diff["newly_fixed"])
        ir_layer["status"] = (
            "FAIL"
            if any(a["status"] == "FAIL" for a in ir_layer["arches"].values())
            else "PASS"
        )
        layers["ir_matrix"] = ir_layer

    if intrinsic_results is not None:
        tiers = intrinsic_results.get("tiers", {})
        executed_prefixes = _executed_intrinsic_prefixes(intrinsic_results)
        raw_allow = baseline.get("intrinsics", {}).get("gaps", [])
        if executed_prefixes:
            scoped_allow = [
                g for g in raw_allow if any(str(g).startswith(p) for p in executed_prefixes)
            ]
            observed = [
                str(g)
                for g in intrinsic_results.get("gaps", [])
                if any(str(g).startswith(p) for p in executed_prefixes)
            ]
        elif not tiers:
            scoped_allow = list(raw_allow)
            observed = list(intrinsic_results.get("gaps", []))
        else:
            scoped_allow = []
            observed = []
        diff = diff_gap_set(observed, scoped_allow)
        undef_llvm: list[str] = []
        invalid_disasm: list[str] = []
        skipped_tiers: list[str] = []
        for tname, tinfo in sorted(tiers.items()):
            tstatus = str(tinfo.get("status", "ok"))
            for sym in tinfo.get("undefined_llvm_syms", []):
                undef_llvm.append(f"{tname}:{sym}")
            inv = tinfo.get("invalid_disasm", [])
            if isinstance(inv, list):
                for line in inv:
                    invalid_disasm.append(f"{tname}:{line}")
            elif isinstance(inv, int) and inv > 0:
                invalid_disasm.append(f"{tname}:{inv} invalid encodings")
            if tstatus == "error":
                hard_errors.append(f"intrinsics.{tname}: {tinfo.get('error', 'compile error')}")
            elif tstatus.startswith("skipped"):
                skipped_tiers.append(f"{tname} ({tstatus})")
        if skipped_tiers and not allow_skipped:
            hard_errors.append(
                f"intrinsics: skipped tier(s) require --allow-skipped: {', '.join(skipped_tiers)}"
            )
        if undef_llvm:
            hard_errors.append(
                f"intrinsics: {len(undef_llvm)} undefined llvm.* symbol(s) in emitted objects"
            )
        if invalid_disasm:
            hard_errors.append(
                f"intrinsics: {len(invalid_disasm)} invalid instruction encoding(s) in llvm-objdump"
            )
        all_regressions.extend(f"intrinsics: {g}" for g in diff["regressions"])
        all_newly_fixed.extend(f"intrinsics: {g}" for g in diff["newly_fixed"])
        layers["intrinsics"] = {
            "status": (
                "FAIL"
                if diff["regressions"]
                or undef_llvm
                or invalid_disasm
                or (skipped_tiers and not allow_skipped)
                or any(t.get("status") == "error" for t in tiers.values())
                else "PASS"
            ),
            "total_intrinsics": int(intrinsic_results.get("total_intrinsics", 0)),
            "total_passed": int(intrinsic_results.get("total_passed", 0)),
            "elapsed_s": float(intrinsic_results.get("elapsed_s", 0.0)),
            "undefined_llvm_syms": sorted(undef_llvm),
            "invalid_disasm": sorted(invalid_disasm),
            "tiers": tiers,
            **diff,
        }

    if isa_results is not None:
        isa_layer: dict[str, Any] = {"arches": {}, "total_valid_forms": 0, "supported_forms": 0}
        for arch, res in sorted(isa_results.items()):
            res_status = str(res.get("status", "ok"))
            if res_status.startswith("skipped"):
                if not allow_skipped:
                    hard_errors.append(
                        f"isa_diff.{arch}: {res_status} (pass --allow-skipped or warm ISA cache)"
                    )
                isa_layer["arches"][arch] = {
                    "status": res_status if allow_skipped else "FAIL",
                    "oracle": res.get("oracle", ""),
                    "total_valid_forms": 0,
                    "supported_forms": 0,
                    "observed_count": 0,
                    "allowlisted_count": len(baseline.get("isa_diff", {}).get(arch, [])),
                    "known_gaps": [],
                    "regressions": [],
                    "newly_fixed": [],
                    "panics": [],
                    "by_extension": {},
                }
                continue
            allow = baseline.get("isa_diff", {}).get(arch, [])
            total_forms = int(res.get("total_valid_forms", 0))
            supported_forms = int(res.get("supported_forms", 0))
            panics = list(res.get("panics", []))
            if res_status == "error" or (res.get("error") and total_forms == 0):
                diff = {
                    "observed_count": 0,
                    "allowlisted_count": len(allow),
                    "known_gaps": [],
                    "regressions": [],
                    "newly_fixed": [],
                }
            else:
                observed = list(res.get("missing_forms", []))
                diff = diff_gap_set(observed, allow)
            isa_layer["total_valid_forms"] += total_forms
            isa_layer["supported_forms"] += supported_forms
            if panics:
                hard_errors.append(f"isa_diff.{arch}: {len(panics)} encoder panic(s)")
            if res.get("error"):
                hard_errors.append(f"isa_diff.{arch}: {res['error']}")
            all_regressions.extend(f"isa_diff.{arch}: {g}" for g in diff["regressions"])
            all_newly_fixed.extend(f"isa_diff.{arch}: {g}" for g in diff["newly_fixed"])
            isa_layer["arches"][arch] = {
                "status": "FAIL" if diff["regressions"] or panics or res.get("error") else "PASS",
                "oracle": res.get("oracle", ""),
                "total_valid_forms": total_forms,
                "supported_forms": supported_forms,
                "unique_mnemonics_total": int(res.get("unique_mnemonics_total", 0)),
                "unique_mnemonics_supported": int(res.get("unique_mnemonics_supported", 0)),
                "elapsed_s": float(res.get("elapsed_s", 0.0)),
                "panics": panics,
                "by_extension": res.get("by_extension", {}),
                **diff,
            }
        isa_layer["status"] = (
            "FAIL"
            if any(a["status"] == "FAIL" for a in isa_layer["arches"].values())
            else "PASS"
        )
        layers["isa_diff"] = isa_layer

    if strict_ratchet and all_newly_fixed:
        hard_errors.append(
            f"strict ratchet enabled: {len(all_newly_fixed)} stale allowlist entry(ies) now pass"
        )

    overall_fail = bool(all_regressions or hard_errors)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed_s, 3),
        "status": "FAIL" if overall_fail else "PASS",
        "regressions": all_regressions,
        "newly_fixed": all_newly_fixed,
        "errors": hard_errors,
        "layers": layers,
    }


def apply_ratchet_update(
    baseline: Mapping[str, Any],
    *,
    ir_results: Mapping[str, Any] | None,
    intrinsic_results: Mapping[str, Any] | None,
    isa_results: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Produce an updated baseline incorporating observed gaps for executed layers."""
    updated = {
        "schema_version": SCHEMA_VERSION,
        "ir_matrix": {
            "x86_64": list(baseline.get("ir_matrix", {}).get("x86_64", [])),
            "arm64": list(baseline.get("ir_matrix", {}).get("arm64", [])),
        },
        "intrinsics": {
            "gaps": list(baseline.get("intrinsics", {}).get("gaps", [])),
        },
        "isa_diff": {
            "x86_64": list(baseline.get("isa_diff", {}).get("x86_64", [])),
            "arm64": list(baseline.get("isa_diff", {}).get("arm64", [])),
        },
    }
    if ir_results is not None:
        for arch, res in ir_results.items():
            if arch in updated["ir_matrix"] and not res.get("error"):
                obs = sorted(
                    set(res.get("expected_gaps", [])) | set(res.get("unexpected_failures", []))
                )
                updated["ir_matrix"][arch] = obs
    if intrinsic_results is not None:
        executed_prefixes = _executed_intrinsic_prefixes(intrinsic_results)
        if executed_prefixes:
            preserved = [
                g
                for g in updated["intrinsics"]["gaps"]
                if not any(str(g).startswith(p) for p in executed_prefixes)
            ]
            fresh = [
                str(x)
                for x in intrinsic_results.get("gaps", [])
                if any(str(x).startswith(p) for p in executed_prefixes)
            ]
            updated["intrinsics"]["gaps"] = sorted(set(preserved) | set(fresh))
    if isa_results is not None:
        for arch, res in isa_results.items():
            if arch in updated["isa_diff"] and res.get("status") == "ok" and not res.get("error"):
                updated["isa_diff"][arch] = sorted({str(x) for x in res.get("missing_forms", [])})
    return updated


def _pct(num: int, den: int) -> str:
    if den <= 0:
        return "—"
    return f"{(100.0 * num / den):.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# Whizzler Completeness Audit — **{report.get('status', 'UNKNOWN')}**",
        "",
        f"Elapsed: `{report.get('elapsed_s', 0.0):.2f}s` · "
        f"Regressions: `{len(report.get('regressions', []))}` · "
        f"Newly fixed (ratchet): `{len(report.get('newly_fixed', []))}`",
        "",
        "| Layer | Scope | Coverage | Known gaps | Regressions | Status |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    layers = report.get("layers", {})
    if "ir_matrix" in layers:
        for arch, info in sorted(layers["ir_matrix"].get("arches", {}).items()):
            p = info.get("passed", 0)
            t = info.get("total_cells", 0)
            lines.append(
                f"| IR Matrix | `{arch}` | {p}/{t} ({_pct(p, t)}) | "
                f"{len(info.get('known_gaps', []))} | {len(info.get('regressions', []))} | "
                f"{info.get('status', 'UNKNOWN')} |"
            )
    if "intrinsics" in layers:
        info = layers["intrinsics"]
        p = info.get("total_passed", 0)
        t = info.get("total_intrinsics", 0)
        lines.append(
            f"| Intrinsics | `core::arch` + `simd_*` | {p}/{t} ({_pct(p, t)}) | "
            f"{len(info.get('known_gaps', []))} | {len(info.get('regressions', []))} | "
            f"{info.get('status', 'UNKNOWN')} |"
        )
    if "isa_diff" in layers:
        for arch, info in sorted(layers["isa_diff"].get("arches", {}).items()):
            p = info.get("supported_forms", 0)
            t = info.get("total_valid_forms", 0)
            oracle = info.get("oracle", "")
            lines.append(
                f"| ISA Diff | `{arch}` ({oracle}) | {p}/{t} ({_pct(p, t)}) | "
                f"{len(info.get('known_gaps', []))} | {len(info.get('regressions', []))} | "
                f"{info.get('status', 'UNKNOWN')} |"
            )
    lines.append("")

    if report.get("errors"):
        lines.extend(["## Hard Errors", ""])
        for err in report["errors"]:
            lines.append(f"- {err}")
        lines.append("")

    if report.get("regressions"):
        lines.extend(["## New Regressions (Blocked by Ratchet)", ""])
        for item in report["regressions"][:50]:
            lines.append(f"- `{item}`")
        if len(report["regressions"]) > 50:
            lines.append(f"- ... and {len(report['regressions']) - 50} more")
        lines.append("")

    if report.get("newly_fixed"):
        lines.extend(
            [
                "## Newly Passing (Ready to Ratchet Down)",
                "",
                "Run `python3 -m tools.opcode_audit --update-baseline` to tighten `expected_gaps.json`:",
                "",
            ]
        )
        for item in report["newly_fixed"][:30]:
            lines.append(f"- `{item}`")
        if len(report["newly_fixed"]) > 30:
            lines.append(f"- ... and {len(report['newly_fixed']) - 30} more")
        lines.append("")

    return "\n".join(lines)
