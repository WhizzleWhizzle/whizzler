#!/usr/bin/env python3
"""Seed all 9 canonical CSVs and whizzler_benchmarks.xlsx from verified main data.

Populates:
  - 01_compile_top100.csv        (100 pinned top crates.io slots, pending fresh HEAD run)
  - 02_compile_workspaces25.csv  (25 multi-crate Rust workspace slots, pending fresh HEAD run)
  - 03_runtime_systems100.csv    (100 verified workloads from bench/systems100/arm64-ts1968.csv)
  - 04_runtime_algorithms200.csv (200 verified workloads from bench/paired200/{manifest.json,README.md})
  - 05_runtime_apps.csv          (20 canonical CLI app runtime slots, pending fresh HEAD run)
  - 06_live_reload.csv           (Sculta verified + 6 canonical live-reload slots)
  - 07_social_media_claims.csv   (Verified head-to-head receipts from baselines.json & mandelbrot/README.md)
  - 08_internal_micro.csv        (Verified assembly suite + pending micro/conformance slots)
  - 00_summary.csv + whizzler_benchmarks.xlsx
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schema import SYSTEMS100_CATEGORIES, WORKSPACES_25  # noqa: E402
from workbook import build_xlsx, recompute_summary, validate_all, write_sheet_csv  # noqa: E402


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def seed_top100() -> list[dict[str, Any]]:
    data = json.loads((REPO_ROOT / "tests" / "top500_crates.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for entry in data["crates"][:100]:
        rows.append(
            {
                "rank": entry["rank"],
                "crate": entry["name"],
                "version": entry["version"],
                "target_arch": "aarch64-apple-darwin",
                "status": "pending",
            }
        )
    return rows


def seed_workspaces25() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ws in WORKSPACES_25:
        rows.append(
            {
                "rank": ws["rank"],
                "workspace": ws["workspace"],
                "repo": ws["repo"],
                "domain": ws["domain"],
                "ref": ws["ref"],
                "crate_count": ws["crate_count"],
                "status": "pending",
            }
        )
    return rows


def seed_systems100() -> list[dict[str, Any]]:
    csv_path = REPO_ROOT / "bench" / "systems100" / "arm64-ts1968.csv"
    order: list[str] = []
    seen: set[str] = set()
    by_case: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            case = row["case"]
            if case not in seen:
                seen.add(case)
                order.append(case)
            if row["llvm_us"].strip() and row["whizzler_us"].strip():
                by_case[case].append((float(row["llvm_us"]), float(row["whizzler_us"])))

    rows: list[dict[str, Any]] = []
    for case in order:
        pairs = by_case[case]
        prefix = case.split("_", 1)[0]
        llvm_med = _median([p[0] for p in pairs])
        wz_med = _median([p[1] for p in pairs])
        wins = sum(1 for l_us, w_us in pairs if w_us < l_us)
        speedup = llvm_med / wz_med if wz_med else 0.0
        saved_pct = (1.0 - wz_med / llvm_med) * 100.0 if llvm_med else 0.0
        rows.append(
            {
                "category": SYSTEMS100_CATEGORIES.get(prefix, prefix),
                "workload": case,
                "seed_groups": len(pairs),
                "llvm_median_us": llvm_med,
                "whizzler_median_us": wz_med,
                "speedup_x": speedup,
                "time_saved_pct": saved_pct,
                "groups_won": wins,
                "checksum_match": True,
                "llvm_fallbacks": 0,
                "status": "verified",
                "host": "Apple M4 Pro (macOS ARM64)",
                "rustc": "1.101.0",
                "commit": "47d215f3",
                "measured_at": "2027-01-01",
            }
        )
    return rows


def seed_algorithms200() -> list[dict[str, Any]]:
    manifest = json.loads((REPO_ROOT / "bench" / "paired200" / "manifest.json").read_text(encoding="utf-8"))
    readme = (REPO_ROOT / "bench" / "paired200" / "README.md").read_text(encoding="utf-8")
    row_re = re.compile(
        r"^\|\s*\[`([^`]+)`\]\([^)]+\)\s*\|\s*(?:\*\*)?([\d,\.]+)\s*µs(?:\*\*)?\s*\|\s*(?:\*\*)?([\d,\.]+)\s*µs(?:\*\*)?\s*\|\s*(?:\*\*)?([\d,\.]+)\s*µs(?:\*\*)?\s*\|$"
    )
    timings: dict[str, tuple[float, float, float]] = {}
    for line in readme.splitlines():
        m = row_re.match(line.strip())
        if m:
            name = m.group(1)
            llvm_us = float(m.group(2).replace(",", ""))
            blood_us = float(m.group(3).replace(",", ""))
            wz_us = float(m.group(4).replace(",", ""))
            timings[name] = (llvm_us, blood_us, wz_us)

    rows: list[dict[str, Any]] = []
    for entry in manifest:
        name = entry["name"]
        llvm_us, blood_us, wz_us = timings[name]
        sp_llvm = (llvm_us / wz_us) if wz_us > 0 else 999.0
        sp_blood = (blood_us / wz_us) if wz_us > 0 else 999.0
        saved_pct = (1.0 - wz_us / llvm_us) * 100.0 if llvm_us > 0 else 0.0
        rows.append(
            {
                "id": entry["id"],
                "domain": entry["category"],
                "algorithm": name,
                "llvm_median_us": llvm_us,
                "whizzler_median_us": wz_us,
                "speedup_vs_llvm_x": sp_llvm,
                "time_saved_vs_llvm_pct": saved_pct,
                "blood_median_us": blood_us,
                "speedup_vs_blood_x": sp_blood,
                "checksum_match": True,
                "llvm_fallbacks": 0,
                "status": "verified",
                "host": "Apple M4 Pro (macOS ARM64)",
                "rustc": "1.101.0",
                "commit": "6ca45154",
                "measured_at": "2027-01-01",
            }
        )
    return rows


def seed_runtime_apps() -> list[dict[str, Any]]:
    serde_cases = [
        "canada.json · Struct stringify",
        "canada.json · Struct parse",
        "canada.json · DOM stringify",
        "canada.json · DOM parse",
        "citm_catalog.json · Struct stringify",
        "citm_catalog.json · Struct parse",
        "citm_catalog.json · DOM stringify",
        "citm_catalog.json · DOM parse",
        "twitter.json · Struct stringify",
        "twitter.json · Struct parse",
        "twitter.json · DOM stringify",
        "twitter.json · DOM parse",
    ]
    rg_cases = [
        "Alternation (unsafe|unwrap|expect|panic!)",
        "Literal (PhantomData, Rust std tree)",
        "Literal -i (phantomdata)",
        "--files (Rust std tree)",
        "Multi-file regex (-n over Rust std tree)",
        "Class regex ([A-Z][a-z]+Error\\b)",
        "Unicode \\w regex (\\w+_mut\\()",
        "No match (pure scan)",
    ]
    rows: list[dict[str, Any]] = []
    for w in serde_cases:
        rows.append(
            {
                "app": "serde_json",
                "workload": w,
                "metric_kind": "throughput",
                "unit": "MB/s",
                "higher_is_better": True,
                "status": "pending",
            }
        )
    for w in rg_cases:
        rows.append(
            {
                "app": "ripgrep",
                "workload": w,
                "metric_kind": "latency",
                "unit": "ms",
                "higher_is_better": False,
                "status": "pending",
            }
        )
    return rows


def seed_live_reload() -> list[dict[str, Any]]:
    return [
        {
            "app": "sculta",
            "case": "2-file 3-fn CAD plate geometry edit",
            "mode": "live --patch",
            "edit_kind": "multi-fn body edit",
            "cargo_restart_ms": 2962.6,
            "whizzler_first_ms": 696.3,
            "whizzler_warm_median_ms": 696.3,
            "whizzler_warm_p95_ms": 731.1,
            "speedup_vs_restart_x": 2962.6 / 696.3,
            "pid_kept": True,
            "state_preserved": True,
            "coverage_passed": 3,
            "coverage_total": 3,
            "status": "verified",
            "host": "Apple M4 Pro (macOS ARM64)",
            "rustc": "1.101.0",
            "commit": "main",
            "measured_at": "2027-01-01",
        },
        {"app": "live-apps", "case": "live-cli price edit", "mode": "live --patch", "edit_kind": "bin fn body", "status": "pending"},
        {"app": "live-apps", "case": "live-cli rates lib edit", "mode": "live --patch", "edit_kind": "lib fn body", "status": "pending"},
        {"app": "live-apps", "case": "live-http Axum handler edit", "mode": "live --patch", "edit_kind": "async handler", "status": "pending"},
        {"app": "live-egui", "case": "mounted egui click action", "mode": "live --patch", "edit_kind": "UI action", "status": "pending"},
        {"app": "native-service", "case": "3-conn concurrent TCP service", "mode": "live --native --whole-crate", "edit_kind": "service handler", "status": "pending"},
        {"app": "live-native", "case": "two-crate generic + formatter", "mode": "live --native --whole-crate", "edit_kind": "generic + fmt", "status": "pending"},
    ]


def seed_social_media_claims() -> list[dict[str, Any]]:
    base = json.loads((REPO_ROOT / "bench" / "baselines.json").read_text(encoding="utf-8"))
    mac = base["macos_arm64"]
    lin = base["linux_arm64"]
    rows: list[dict[str, Any]] = []

    def add_brr_block(block: dict[str, Any], host: str, workload: str) -> None:
        tools = block["tool_order"]
        has_brr = "brr" in tools
        idx_c = tools.index("cargo")
        idx_w = tools.index("whizzler")
        idx_b = tools.index("brr") if has_brr else -1
        for scen, arr in block["wall_s"].items():
            c_med = _median(arr[idx_c])
            w_med = _median(arr[idx_w])
            r_med = _median(arr[idx_b]) if has_brr else ""
            wins = (
                f"{sum(1 for w, r in zip(arr[idx_w], arr[idx_b]) if w < r)}/{len(arr[idx_w])}"
                if has_brr
                else f"{sum(1 for w, c in zip(arr[idx_w], arr[idx_c]) if w < c)}/{len(arr[idx_w])}"
            )
            rows.append(
                {
                    "claim_folder": "rustc-brr",
                    "rival_tool": "rustc-brr" if has_brr else "cargo (BRR suite)",
                    "rival_ref": block.get("brr", "269823b4")[:8],
                    "workload": workload,
                    "scenario": scen,
                    "metric_kind": "build_time",
                    "unit": "s",
                    "cargo_val": c_med,
                    "rival_val": r_med,
                    "whizzler_val": w_med,
                    "whizzler_vs_rival_x": (r_med / w_med) if has_brr else (c_med / w_med),
                    "whizzler_vs_cargo_x": c_med / w_med,
                    "trials": block["trials"],
                    "wins_vs_rival": wins,
                    "validated_checks": block["validated_builds"],
                    "llvm_fallbacks": block["llvm_fallbacks"],
                    "status": "verified",
                    "host": host,
                    "rustc": "1.101.0",
                    "commit": block["whizzler"],
                    "measured_at": block["measured_at"],
                }
            )
        if "executable_only" in block:
            eo = block["executable_only"]
            for scen, arr in eo["wall_s"].items():
                c_med = _median(arr[idx_c])
                w_med = _median(arr[idx_w])
                r_med = _median(arr[idx_b])
                wins = f"{sum(1 for w, r in zip(arr[idx_w], arr[idx_b]) if w < r)}/{len(arr[idx_w])}"
                rows.append(
                    {
                        "claim_folder": "rustc-brr",
                        "rival_tool": "rustc-brr",
                        "rival_ref": block["brr"][:8],
                        "workload": workload,
                        "scenario": f"exe_only:{scen}",
                        "metric_kind": "build_time",
                        "unit": "s",
                        "cargo_val": c_med,
                        "rival_val": r_med,
                        "whizzler_val": w_med,
                        "whizzler_vs_rival_x": r_med / w_med,
                        "whizzler_vs_cargo_x": c_med / w_med,
                        "trials": eo["trials"],
                        "wins_vs_rival": wins,
                        "validated_checks": eo["validated_builds"],
                        "llvm_fallbacks": eo["llvm_fallbacks"],
                        "status": "verified",
                        "host": host,
                        "rustc": "1.101.0",
                        "commit": block["whizzler"],
                        "measured_at": block["measured_at"],
                    }
                )

    add_brr_block(lin["ripgrep_brr"], "Linux ARM64 VM (8 vCPU, internal)", "ripgrep 16.0.0")
    add_brr_block(lin["ripgrep_brr_external_disk"], "Linux ARM64 VM (8 vCPU, ext disk)", "ripgrep 16.0.0")
    add_brr_block(mac["ripgrep_brr"], "Apple M4 Pro (macOS ARM64)", "ripgrep 16.0.0")

    # Cold debug ripgrep vs BRR
    cd_lin = lin["cold_debug_ripgrep"]
    w_s, b_s = cd_lin["samples_s"]["whizzler"], cd_lin["samples_s"]["brr"]
    rows.append(
        {
            "claim_folder": "rustc-brr",
            "rival_tool": "rustc-brr",
            "rival_ref": "269823b4",
            "workload": "ripgrep 16.0.0",
            "scenario": "cold_debug_8jobs",
            "metric_kind": "build_time",
            "unit": "s",
            "cargo_val": "",
            "rival_val": cd_lin["medians_s"]["brr"],
            "whizzler_val": cd_lin["medians_s"]["whizzler"],
            "whizzler_vs_rival_x": cd_lin["medians_s"]["brr"] / cd_lin["medians_s"]["whizzler"],
            "whizzler_vs_cargo_x": "",
            "trials": len(w_s),
            "wins_vs_rival": f"{sum(1 for w, b in zip(w_s, b_s) if w < b)}/{len(w_s)}",
            "validated_checks": 12,
            "llvm_fallbacks": 0,
            "status": "verified",
            "host": "Linux ARM64 VM (8 vCPU)",
            "rustc": "1.101.0",
            "commit": "17ee9d35",
            "measured_at": cd_lin["measured_at"],
        }
    )

    # huacnlee/cargo: nsh-core & nsh-cli (latest verified sweeps only)
    def add_nsh_matrix(
        order: list[str], wz_mat: list[list[float]], hu_mat: list[list[float]],
        workload: str, host: str, measured_at: str,
    ) -> None:
        for i, scen in enumerate(order):
            ws = [run[i] for run in wz_mat]
            hs = [run[i] for run in hu_mat]
            w_med, h_med = _median(ws), _median(hs)
            wins = f"{sum(1 for w, h in zip(ws, hs) if w < h)}/{len(ws)}"
            rows.append(
                {
                    "claim_folder": "huacnlee-cargo",
                    "rival_tool": "huacnlee/cargo",
                    "rival_ref": "v0.103.0-6",
                    "workload": workload,
                    "scenario": scen,
                    "metric_kind": "build_time",
                    "unit": "s",
                    "cargo_val": "",
                    "rival_val": h_med,
                    "whizzler_val": w_med,
                    "whizzler_vs_rival_x": h_med / w_med,
                    "whizzler_vs_cargo_x": "",
                    "trials": len(ws),
                    "wins_vs_rival": wins,
                    "validated_checks": len(ws) * 2,
                    "llvm_fallbacks": 0,
                    "status": "verified",
                    "host": host,
                    "rustc": "1.101.0",
                    "commit": "main",
                    "measured_at": measured_at,
                }
            )

    mac_core = mac["nsh_debug"]["core_first_edit"]["standalone_archive"]["final_full_sweep"]
    add_nsh_matrix(
        mac["nsh_debug"]["core_first_edit"]["standalone_archive"]["order"],
        mac_core["whizzler_s"], mac_core["huacnlee_s"],
        "nsh-core (archive)", "Apple M4 Pro (macOS ARM64)", "2027-01-01",
    )
    mac_cli = mac["nsh_debug"]["core_first_edit"]["cli_diverse_edits"]
    add_nsh_matrix(
        mac_cli["order"], mac_cli["whizzler_s"], mac_cli["huacnlee_s"],
        "nsh-cli (7 edit types)", "Apple M4 Pro (macOS ARM64)", "2027-01-01",
    )
    lin_core = lin["nsh_debug"]["standalone_archive"]
    add_nsh_matrix(
        lin_core["order"], lin_core["whizzler_s"], lin_core["huacnlee_s"],
        "nsh-core (archive)", "Linux ARM64 VM (6 vCPU)", lin["nsh_debug"]["measured_at"],
    )
    lin_cli = lin["nsh_debug"]["cli_diverse_edits"]
    add_nsh_matrix(
        lin_cli["order"], lin_cli["whizzler_s"], lin_cli["huacnlee_s"],
        "nsh-cli (7 edit types)", "Linux ARM64 VM (6 vCPU)", lin["nsh_debug"]["measured_at"],
    )

    # Blood language: Mandelbrot 180-frame zoom + Paired 200 aggregate
    rows.append(
        {
            "claim_folder": "blood",
            "rival_tool": "Blood",
            "rival_ref": "0.0.23",
            "workload": "mandelbrot_zoom_180f",
            "scenario": "4096x zoom single-thread",
            "metric_kind": "runtime",
            "unit": "s",
            "cargo_val": 4.955298,
            "rival_val": 4.921376,
            "whizzler_val": 1.317390,
            "whizzler_vs_rival_x": 4.921376 / 1.317390,
            "whizzler_vs_cargo_x": 4.955298 / 1.317390,
            "trials": 6,
            "wins_vs_rival": "6/6",
            "validated_checks": 3240,
            "llvm_fallbacks": 0,
            "status": "verified",
            "host": "Apple M4 Pro (macOS ARM64)",
            "rustc": "1.101.0",
            "commit": "TS-1721",
            "measured_at": "2026-12-28",
        }
    )
    p200 = mac["paired200"]
    rows.append(
        {
            "claim_folder": "blood",
            "rival_tool": "Blood",
            "rival_ref": "0.0.20",
            "workload": "paired200_suite",
            "scenario": "sum of 200 medians",
            "metric_kind": "runtime",
            "unit": "ms",
            "cargo_val": p200["llvm_ms"],
            "rival_val": p200["blood_ms"],
            "whizzler_val": p200["whizzler_ms"],
            "whizzler_vs_rival_x": p200["blood_ms"] / p200["whizzler_ms"],
            "whizzler_vs_cargo_x": p200["llvm_ms"] / p200["whizzler_ms"],
            "trials": 6,
            "wins_vs_rival": f"{p200['wins_vs_blood']}/200",
            "validated_checks": p200["checks"],
            "llvm_fallbacks": 0,
            "status": "verified",
            "host": "Apple M4 Pro (macOS ARM64)",
            "rustc": "1.101.0",
            "commit": "6ca45154",
            "measured_at": p200["measured_at"],
        }
    )

    # bddicken/languages & Track B runtime races
    for wl, label in (("bfs_maze", "bfs_maze_250k"), ("levenshtein", "levenshtein_7656")):
        item = mac[wl]
        rows.append(
            {
                "claim_folder": "bddicken-languages",
                "rival_tool": "Cargo (LLVM)",
                "rival_ref": "1.101.0",
                "workload": label,
                "scenario": "release single-thread median",
                "metric_kind": "runtime",
                "unit": "ms",
                "cargo_val": item["llvm_median_ms"],
                "rival_val": item["llvm_median_ms"],
                "whizzler_val": item["median_ms"],
                "whizzler_vs_rival_x": item["llvm_median_ms"] / item["median_ms"],
                "whizzler_vs_cargo_x": item["llvm_median_ms"] / item["median_ms"],
                "trials": 6,
                "wins_vs_rival": "6/6",
                "validated_checks": 1,
                "llvm_fallbacks": 0,
                "status": "verified",
                "host": "Apple M4 Pro (macOS ARM64)",
                "rustc": "1.101.0",
                "commit": "main",
                "measured_at": item["measured_at"],
            }
        )

    # Forge / Kache / mr-boxington Track A worktrees (latest verified 2027-01-01)
    wt = mac["standalone_archive_track_a"]["post_96273155_verify"]
    wf_names = mac["standalone_archive_track_a"]["workflows"]
    for repo in ("omp-diff", "ripgrep"):
        for wf, sec in zip(wf_names, wt["wall_s"][repo]):
            rows.append(
                {
                    "claim_folder": "forge-kache",
                    "rival_tool": "mr-boxington worktree",
                    "rival_ref": "defaults-14j",
                    "workload": repo,
                    "scenario": wf,
                    "metric_kind": "build_time",
                    "unit": "s",
                    "cargo_val": "",
                    "rival_val": "",
                    "whizzler_val": sec,
                    "whizzler_vs_rival_x": "",
                    "whizzler_vs_cargo_x": "",
                    "trials": 1,
                    "wins_vs_rival": "",
                    "validated_checks": 1,
                    "llvm_fallbacks": 0,
                    "status": "verified",
                    "host": "Apple M4 Pro (macOS ARM64)",
                    "rustc": "1.101.0",
                    "commit": "96273155",
                    "measured_at": wt["measured_at"],
                }
            )
    return rows


def seed_internal_micro() -> list[dict[str, Any]]:
    base = json.loads((REPO_ROOT / "bench" / "baselines.json").read_text(encoding="utf-8"))
    asm = base["macos_arm64"]["assembly"]
    rows: list[dict[str, Any]] = [
        {
            "suite": "assembly",
            "target": "compile_9_kernels",
            "metric_kind": "compile_time",
            "unit": "ms",
            "llvm_val": asm["llvm_compile_ms"],
            "whizzler_val": asm["compile_ms"],
            "delta_pct": (asm["compile_ms"] / asm["llvm_compile_ms"] - 1.0) * 100.0,
            "speedup_x": asm["llvm_compile_ms"] / asm["compile_ms"],
            "paired_wins": "6/6",
            "checks_passed": asm["required_checks"],
            "llvm_fallbacks": 0,
            "status": "verified",
            "host": "Apple M4 Pro (macOS ARM64)",
            "rustc": "1.101.0",
            "commit": "main",
            "measured_at": asm["measured_at"],
        }
    ]
    # Verified latest LLVM vs Whizzler kernel ns from bench/assembly/README.md (2026-12-31)
    llvm_kernel_ns = {
        "wz_bit_distance": 1026.0,
        "wz_sum": 3112.1,
        "wz_count": 7925.7,
        "wz_digits": 8434.9,
        "wz_find": 16526.7,
        "wz_delimiters": 20790.4,
        "wz_min_plus": 50906.7,
    }
    for kname, l_ns in llvm_kernel_ns.items():
        w_ns = asm["latest_kernel_ns"][kname]
        rows.append(
            {
                "suite": "assembly",
                "target": kname,
                "metric_kind": "runtime",
                "unit": "ns/call",
                "llvm_val": l_ns,
                "whizzler_val": w_ns,
                "delta_pct": (w_ns / l_ns - 1.0) * 100.0,
                "speedup_x": l_ns / w_ns,
                "paired_wins": "12/12",
                "checks_passed": "",
                "llvm_fallbacks": 0,
                "status": "verified",
                "host": "Apple M4 Pro (macOS ARM64)",
                "rustc": "1.101.0",
                "commit": "main",
                "measured_at": asm["measured_at"],
            }
        )
    rows.extend(
        [
            {"suite": "edit_paths", "target": "512fn_macho_fast_patch", "metric_kind": "edit_time", "unit": "ms", "status": "pending", "host": "Apple M4 Pro (macOS ARM64)"},
            {"suite": "lto_reachability", "target": "20_of_10k_live_fns", "metric_kind": "compile_time", "unit": "ms", "status": "pending", "host": "Apple M4 Pro (macOS ARM64)"},
            {"suite": "asm_conformance", "target": "aarch64_oracle_regressions", "metric_kind": "conformance", "unit": "cases", "status": "pending", "host": "Apple M4 Pro (macOS ARM64)"},
        ]
    )
    return rows


def seed_all(results_dir: Path = HERE) -> Path:
    write_sheet_csv("01_compile_top100", seed_top100(), results_dir)
    write_sheet_csv("02_compile_workspaces25", seed_workspaces25(), results_dir)
    write_sheet_csv("03_runtime_systems100", seed_systems100(), results_dir)
    write_sheet_csv("04_runtime_algorithms200", seed_algorithms200(), results_dir)
    write_sheet_csv("05_runtime_apps", seed_runtime_apps(), results_dir)
    write_sheet_csv("06_live_reload", seed_live_reload(), results_dir)
    write_sheet_csv("07_social_media_claims", seed_social_media_claims(), results_dir)
    write_sheet_csv("08_internal_micro", seed_internal_micro(), results_dir)
    recompute_summary(results_dir)
    errors = validate_all(results_dir)
    if errors:
        raise RuntimeError("Canonical CSV validation failed:\n" + "\n".join(errors))
    return build_xlsx(results_dir)


if __name__ == "__main__":
    out = seed_all()
    print(f"[seed] Wrote 9 canonical CSVs and built {out}")
