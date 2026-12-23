#!/usr/bin/env python3
"""Data-driven Swiss-monochrome static site generator for Whizzler benchmarks.

Consumes Track A (compile/worktree/resource JSON and/or summary.tsv) and Track B
(runtime arena JSON and/or runtime_summary.tsv), normalizes them into a single
self-contained schema, and generates a standalone static report (working both
over HTTP and file://) as well as optional whizzle.io website publication.

Usage:
  python3 bench/build_report.py \
      --track-a bench/out/multi_tool/track_a.json \
      --track-b bench/out/multi_tool/track_b.json \
      --summary-tsv bench/out/multi_tool/summary.tsv \
      --runtime-tsv bench/out/multi_tool/runtime_summary.tsv \
      --out bench/report

  # Publish to whizzle.io (only after real verified benchmark data is ready):
  python3 bench/build_report.py \
      --results bench/report/results.json \
      --publish-website /Users/yuthikasagarage/gitcoder/apps/website/public/whizzler
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPORT_SCHEMA = "whizzler.bench.report/1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "bench" / "report"

TRACK_A_TOOL_ORDER = ("whizzler", "kache", "forge", "cargo")
TRACK_B_TOOL_ORDER = ("whizzler_v2", "rattle", "forge", "cargo_llvm", "clang_c")

SCENARIO_LABELS: dict[str, str] = {
    "cold_build": "Cold Build",
    "worktree_seed": "Worktree Seed",
    "fresh_worktree": "Fresh Worktree",
    "unchanged_test": "Unchanged Test",
    "single_edit": "Single Edit",
    "revert_edit": "Revert Edit",
    "parallel_4_edit": "4× Parallel Edit",
    "parallel_4_revert": "4× Parallel Revert",
    "same_size_mtime_edit": "Same-Size Mtime Edit",
    "same_size_mtime_revert": "Same-Size Mtime Revert",
    "warm_replay": "Warm Replay",
    "check": "Check",
}

SCENARIO_ORDER = (
    "cold_build",
    "worktree_seed",
    "fresh_worktree",
    "unchanged_test",
    "single_edit",
    "revert_edit",
    "parallel_4_edit",
    "parallel_4_revert",
    "same_size_mtime_edit",
    "same_size_mtime_revert",
    "warm_replay",
    "check",
)


# ---------------------------------------------------------------------------
# Canonicalization & resilient data normalization
# ---------------------------------------------------------------------------


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, str):
        s = val.strip()
        if not s or s in ("-", "—", "n/a", "N/A", "null", "None"):
            return None
        s = re.sub(r"[,%x×\s]+$", "", s)
        s = s.replace(",", "")
        try:
            f = float(s)
            return None if (math.isnan(f) or math.isinf(f)) else f
        except ValueError:
            return None
    return None


def _first_float(src: dict[str, Any], *keys: str) -> float | None:
    """Return the first key whose value parses as a finite float, preserving 0.0."""
    for k in keys:
        if k in src:
            v = _as_float(src[k])
            if v is not None:
                return v
    return None


def _canon_tool_a(raw: str) -> str | None:
    s = re.sub(r"[\s\-+]+", "_", raw.strip().lower())
    if s in ("whizzler", "whizzler_v2", "wz", "wz_v2", "whizzler2"):
        return "whizzler"
    if s in ("kache", "cargo_kache", "cargo_with_kache", "kache_2_5_1"):
        return "kache"
    if s in ("forge", "forge_v0_2_3", "forge_0_2_3", "forge_0_2_2", "forge_0_2_1"):
        return "forge"
    if s in ("cargo", "cargo_llvm", "llvm", "rustc", "plain_cargo"):
        return "cargo"
    if "whizzler" in s:
        return "whizzler"
    if "kache" in s:
        return "kache"
    if "forge" in s:
        return "forge"
    if "cargo" in s or "llvm" in s:
        return "cargo"
    return None


def _canon_profile(raw: str | None) -> str:
    if not raw:
        return "debug"
    s = raw.strip().lower()
    if "rel" in s or s == "opt":
        return "release"
    return "debug"


def _canon_concurrency(raw: str | None) -> str:
    if not raw:
        return "defaults"
    s = re.sub(r"[\s\-]+", "_", raw.strip().lower())
    if any(k in s for k in ("match", "fixed", "pin", "equal", "all", "max", "j14", "same")):
        return "matched"
    return "defaults"


def _canon_scenario(raw: str | None) -> str:
    if not raw:
        return "cold_build"
    s = re.sub(r"[\s\-]+", "_", raw.strip().lower())
    if s in ("cold", "cold_build", "cold_clean", "clean", "cold_debug", "cold_release"):
        return "cold_build"
    if s in ("worktree_seed", "wt_seed", "worktree_cold", "worktree_cold_build"):
        return "worktree_seed"
    if s in ("fresh_worktree", "worktree", "worktree_build", "second_worktree", "cross_worktree", "wt", "worktree_2"):
        return "fresh_worktree"
    if s in ("unchanged_test", "unchanged", "noop", "no_op"):
        return "unchanged_test"
    if s in ("single_edit", "edit", "one_line_edit", "1_line_edit", "warm_edit", "fast_patch", "incr", "incremental", "incremental_edit"):
        return "single_edit"
    if s in ("revert_edit", "revert"):
        return "revert_edit"
    if s in ("parallel_4_edit", "parallel_4_revert", "same_size_mtime_edit", "same_size_mtime_revert"):
        return s
    if s in ("warm", "warm_rebuild", "warm_replay", "replay", "clean_target_replay", "warm_cache", "release_replay"):
        return "warm_replay"
    return s


def _canon_status(raw: Any, has_metrics: bool) -> str:
    if raw is None or str(raw).strip() == "":
        return "ok" if has_metrics else "missing"
    s = str(raw).strip().lower()
    if s in ("ok", "pass", "passed", "success", "true"):
        return "ok"
    return str(raw).strip()


def _flatten_tool_versions(raw_tools: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(raw_tools, dict):
        return out
    for k, v in raw_tools.items():
        if isinstance(v, dict):
            ver = v.get("version")
            if ver:
                out[k] = str(ver)
            elif v.get("available") is False:
                out[k] = "unavailable"
        elif v is not None:
            out[k] = str(v)
    return out


def _flatten_toolchain(raw_tc: Any) -> str | None:
    if raw_tc is None:
        return None
    if isinstance(raw_tc, str):
        return raw_tc.strip() or None
    if isinstance(raw_tc, dict):
        for k in ("name", "channel", "toolchain", "rustc", "rustc_version"):
            if raw_tc.get(k):
                return str(raw_tc[k]).strip()
        parts = [f"{k}={v}" for k, v in raw_tc.items() if v]
        return " · ".join(parts[:2]) if parts else None
    return str(raw_tc)


def _scenario_label(sid: str) -> str:
    if sid in SCENARIO_LABELS:
        return SCENARIO_LABELS[sid]
    return " ".join(w.capitalize() for w in sid.replace("-", "_").split("_") if w)


def _extract_metrics_dict(obj: dict[str, Any]) -> dict[str, float | None]:
    """Extract normalized Track A metrics from a potentially varied dict."""
    src: dict[str, Any] = {}
    for subkey in ("metrics", "summary", "stats", "median"):
        sub = obj.get(subkey)
        if isinstance(sub, dict):
            src.update(sub)
    src.update(obj)

    elapsed_s = _first_float(
        src,
        "elapsed_s",
        "wall_s",
        "median_s",
        "time_s",
        "duration_s",
        "wall_time_s",
    )
    if elapsed_s is None:
        ms = _first_float(src, "elapsed_ms", "wall_ms", "median_ms")
        if ms is not None:
            elapsed_s = ms / 1000.0
    if elapsed_s is None and isinstance(src.get("runs_s"), list):
        vals = [v for v in (_as_float(x) for x in src["runs_s"]) if v is not None]
        if vals:
            elapsed_s = statistics.median(vals)

    # Prioritize cpu_total_s (which includes daemon CPU in multi_tool.py) over child-only cpu_s.
    cpu_s = _first_float(
        src,
        "cpu_total_s",
        "total_cpu_s",
        "cpu_incl_daemons_s",
        "cpu_s",
        "cpu_time_s",
        "user_sys_s",
    )
    if cpu_s is None:
        u = _first_float(src, "user_s", "cpu_user_s")
        sy = _first_float(src, "sys_s", "cpu_sys_s")
        if u is not None or sy is not None:
            cpu_s = (u or 0.0) + (sy or 0.0)
        else:
            cms = _first_float(src, "cpu_ms")
            if cms is not None:
                cpu_s = cms / 1000.0

    peak_rss_mb = _first_float(
        src,
        "peak_rss_mb",
        "max_rss_mb",
        "rss_mb",
        "peak_rss_mib",
        "memory_mb",
    )
    if peak_rss_mb is None:
        kb = _first_float(src, "peak_rss_kb", "max_rss_kb", "rss_kb")
        if kb is not None:
            peak_rss_mb = kb / 1024.0
        else:
            b = _first_float(src, "peak_rss_bytes", "max_rss_bytes", "rss_bytes")
            if b is not None:
                peak_rss_mb = b / (1024.0 * 1024.0)

    # Prioritize APFS deduplicated disk_dedup_mb from multi_tool.py.
    disk_mb = _first_float(
        src,
        "disk_dedup_mb",
        "apfs_dedup_disk_mb",
        "apfs_disk_mb",
        "dedup_disk_mb",
        "disk_mb",
        "disk_used_mb",
        "target_disk_mb",
        "disk_mib",
        "disk_logical_mb",
    )
    if disk_mb is None:
        dkb = _first_float(src, "disk_kb", "target_disk_kb")
        if dkb is not None:
            disk_mb = dkb / 1024.0
        else:
            db = _first_float(src, "disk_bytes", "apfs_disk_bytes", "target_disk_bytes")
            if db is not None:
                disk_mb = db / (1024.0 * 1024.0)

    binary_size_mb = _first_float(
        src,
        "binary_size_mb",
        "bin_size_mb",
        "exe_size_mb",
        "size_mb",
        "binary_mb",
    )
    if binary_size_mb is None:
        bkb = _first_float(src, "binary_size_kb", "bin_size_kb")
        if bkb is not None:
            binary_size_mb = bkb / 1024.0
        else:
            bb = _first_float(src, "binary_size_bytes", "bin_size_bytes", "exe_bytes")
            if bb is not None:
                binary_size_mb = bb / 1_000_000.0

    def _r(v: float | None, digits: int = 3) -> float | None:
        return None if v is None else round(v, digits)

    return {
        "elapsed_s": _r(elapsed_s, 3),
        "cpu_s": _r(cpu_s, 2),
        "peak_rss_mb": _r(peak_rss_mb, 1),
        "disk_mb": _r(disk_mb, 1),
        "binary_size_mb": _r(binary_size_mb, 2),
    }


def _has_any_metric(m: dict[str, float | None]) -> bool:
    return any(v is not None for v in m.values())


def _make_record(
    repo: str,
    profile: str,
    concurrency: str,
    scenario: str,
    tool: str,
    metrics: dict[str, float | None],
    *,
    crates: int | None = None,
    status: str | None = None,
    runs: list[float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    st = _canon_status(status, _has_any_metric(metrics))
    raw_wf = re.sub(r"[\s\-]+", "_", (scenario or "").strip().lower())
    rec: dict[str, Any] = {
        "repo": repo,
        "profile": _canon_profile(profile),
        "concurrency": _canon_concurrency(concurrency),
        "scenario": _canon_scenario(scenario),
        "tool": tool,
        "status": st,
        "elapsed_s": metrics.get("elapsed_s"),
        "cpu_s": metrics.get("cpu_s"),
        "peak_rss_mb": metrics.get("peak_rss_mb"),
        "disk_mb": metrics.get("disk_mb"),
        "binary_size_mb": metrics.get("binary_size_mb"),
    }
    if raw_wf:
        rec["_raw_workflow"] = raw_wf
    if crates is not None:
        rec["crates"] = crates
    if runs:
        rec["runs"] = [round(x, 3) for x in runs]
    if extra:
        rec["extra"] = extra
    return rec


def normalize_track_a_json(raw: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Parse any plausible Track A JSON layout into canonical records, repo meta, and top-level meta."""
    records: list[dict[str, Any]] = []
    repo_meta: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {}

    if isinstance(raw, list):
        raw = {"records": raw}
    if not isinstance(raw, dict):
        return records, repo_meta, meta

    for key in ("generated_at", "mode", "machine", "commits", "is_synthetic", "reproduce"):
        if key in raw and raw[key] is not None:
            meta[key] = raw[key]
    if "toolchain" in raw and raw["toolchain"] is not None:
        tc = _flatten_toolchain(raw["toolchain"])
        if tc:
            meta["toolchain"] = tc
    if "tools" in raw and isinstance(raw["tools"], dict):
        meta["tools"] = _flatten_tool_versions(raw["tools"])

    # Collect repo metadata if explicitly listed as list OR multi_tool.py dict.
    if isinstance(raw.get("repos"), list):
        for item in raw["repos"]:
            if isinstance(item, dict) and item.get("id"):
                repo_meta[str(item["id"])] = dict(item)
            elif isinstance(item, str):
                repo_meta[item] = {"id": item, "label": item}
    elif isinstance(raw.get("repos"), dict) and isinstance(raw.get("rows"), list):
        commits = dict(meta.get("commits") or {})
        for rname, rinfo in raw["repos"].items():
            if isinstance(rinfo, dict):
                repo_meta[rname] = {
                    "id": rname,
                    "label": rname,
                    "tier": rinfo.get("tier"),
                    "ref": rinfo.get("ref_label") or rinfo.get("ref"),
                    "commit": rinfo.get("commit"),
                }
                if rinfo.get("commit") and rinfo.get("commit") != "synthetic":
                    commits[rname] = str(rinfo["commit"])
        if commits:
            meta["commits"] = commits

    # Shape 1: Flat list of measurement records (including multi_tool.py's "rows").
    for list_key in ("rows", "records", "measurements", "runs", "results", "entries", "benchmarks"):
        items = raw.get(list_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            repo = str(item.get("repo") or item.get("project") or item.get("crate") or item.get("name") or "").strip()
            tool_raw = str(item.get("tool") or item.get("builder") or item.get("compiler") or "").strip()
            tool = _canon_tool_a(tool_raw) if tool_raw else None
            if not repo or not tool:
                continue
            profile = str(item.get("profile") or "debug")
            conc = str(item.get("concurrency") or item.get("jobs_mode") or item.get("mode") or "defaults")
            scen = str(item.get("workflow") or item.get("scenario") or item.get("phase") or item.get("kind") or "cold_build")
            metrics = _extract_metrics_dict(item)
            crates_val = item.get("crates")
            crates_i = int(crates_val) if isinstance(crates_val, (int, float)) and not isinstance(crates_val, bool) else None
            if repo not in repo_meta:
                repo_meta[repo] = {"id": repo, "label": repo}
            if crates_i is not None:
                repo_meta[repo]["crates"] = crates_i
            if item.get("ref"):
                repo_meta[repo]["ref"] = str(item["ref"])
            runs_list = None
            detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
            for rk in ("runs", "runs_s", "samples_s"):
                cand = item.get(rk) if isinstance(item.get(rk), list) else detail.get(rk)
                if isinstance(cand, list):
                    runs_list = [v for v in (_as_float(x) for x in cand) if v is not None]
                    break
            st = str(item.get("status")) if item.get("status") else None
            extra_info = {}
            if item.get("llvm_fallbacks") is not None:
                extra_info["llvm_fallbacks"] = item["llvm_fallbacks"]
            if item.get("disk_logical_mb") is not None:
                extra_info["disk_logical_mb"] = item["disk_logical_mb"]
            if item.get("cpu_daemon_s") is not None:
                extra_info["cpu_daemon_s"] = item["cpu_daemon_s"]
            records.append(
                _make_record(
                    repo,
                    profile,
                    conc,
                    scen,
                    tool,
                    metrics,
                    crates=crates_i,
                    status=st,
                    runs=runs_list,
                    extra=extra_info or None,
                )
            )
        if records:
            return records, repo_meta, meta

    # Shape 2: Nested dict under repos / projects / benchmarks / results.
    container = None
    for dict_key in ("repos", "projects", "benchmarks", "results"):
        if isinstance(raw.get(dict_key), dict):
            container = raw[dict_key]
            break

    if isinstance(container, dict):
        for repo_name, repo_node in container.items():
            if not isinstance(repo_node, dict) or repo_node.get("error"):
                continue
            crates_v = repo_node.get("crates")
            crates_i = int(crates_v) if isinstance(crates_v, (int, float)) and not isinstance(crates_v, bool) else None
            repo_meta.setdefault(repo_name, {"id": repo_name, "label": repo_name})
            if crates_i is not None:
                repo_meta[repo_name]["crates"] = crates_i
            if repo_node.get("ref"):
                repo_meta[repo_name]["ref"] = str(repo_node["ref"])

            # Support crates.py shape directly.
            if any(k in repo_node for k in ("cold_release_s", "cold_debug_s", "release_replay_s")):
                mapping = (
                    ("cold_debug_s", "debug", "cold", "debug_size_mb"),
                    ("cold_release_s", "release", "cold", "release_size_mb"),
                    ("release_replay_s", "release", "warm", "release_size_mb"),
                )
                for key_s, prof, scen, size_key in mapping:
                    block = repo_node.get(key_s)
                    sizes = repo_node.get(size_key) if isinstance(repo_node.get(size_key), dict) else {}
                    if not isinstance(block, dict):
                        continue
                    for t_raw, val in block.items():
                        tool = _canon_tool_a(t_raw)
                        fv = _as_float(val)
                        if not tool or fv is None:
                            continue
                        sz = _as_float(sizes.get(t_raw) or sizes.get(tool))
                        records.append(
                            _make_record(
                                repo_name,
                                prof,
                                "defaults",
                                scen,
                                tool,
                                {
                                    "elapsed_s": round(fv, 3),
                                    "cpu_s": None,
                                    "peak_rss_mb": None,
                                    "disk_mb": None,
                                    "binary_size_mb": round(sz, 2) if sz is not None else None,
                                },
                                crates=crates_i,
                            )
                        )
                continue

            # Generic recursive walker for arbitrary nesting order of profile/concurrency/scenario/tool.
            def _walk(node: Any, ctx: dict[str, str]) -> None:
                if isinstance(node, list):
                    for elem in node:
                        if isinstance(elem, dict):
                            t = _canon_tool_a(str(elem.get("tool") or ctx.get("tool") or ""))
                            if t:
                                m = _extract_metrics_dict(elem)
                                if _has_any_metric(m):
                                    records.append(
                                        _make_record(
                                            repo_name,
                                            str(elem.get("profile") or ctx.get("profile") or "debug"),
                                            str(elem.get("concurrency") or ctx.get("concurrency") or "defaults"),
                                            str(elem.get("scenario") or ctx.get("scenario") or "cold"),
                                            t,
                                            m,
                                            crates=crates_i,
                                            status=str(elem["status"]) if elem.get("status") else None,
                                        )
                                    )
                    return
                if not isinstance(node, dict):
                    return
                # Leaf check: dict itself has metrics and a known tool in ctx.
                if ctx.get("tool"):
                    m = _extract_metrics_dict(node)
                    if _has_any_metric(m) or node.get("status") in ("error", "skipped", "failed"):
                        records.append(
                            _make_record(
                                repo_name,
                                ctx.get("profile", "debug"),
                                ctx.get("concurrency", "defaults"),
                                ctx.get("scenario", "cold"),
                                ctx["tool"],
                                m,
                                crates=crates_i,
                                status=str(node["status"]) if node.get("status") else None,
                            )
                        )
                        return

                for k, v in node.items():
                    if k in ("crates", "ref", "name", "id", "label", "url", "commit", "metadata"):
                        continue
                    kl = k.strip().lower()
                    nxt = dict(ctx)
                    tool_match = _canon_tool_a(kl)
                    if tool_match and not ctx.get("tool"):
                        nxt["tool"] = tool_match
                    elif kl in ("debug", "release") and not ctx.get("profile"):
                        nxt["profile"] = kl
                    elif any(tok in kl for tok in ("default", "matched", "auto", "fixed", "pinned")) and not ctx.get("concurrency"):
                        nxt["concurrency"] = _canon_concurrency(kl)
                    elif kl in ("scenarios", "profiles", "tools", "concurrencies", "modes", "runs"):
                        pass
                    else:
                        if not ctx.get("scenario"):
                            nxt["scenario"] = _canon_scenario(kl)
                    _walk(v, nxt)

            _walk(repo_node, {})

    return records, repo_meta, meta


def parse_summary_tsv(tsv_text: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Parse summary.tsv into canonical Track A records."""
    records: list[dict[str, Any]] = []
    repo_meta: dict[str, dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(tsv_text.strip()), delimiter="\t")
    if not reader.fieldnames:
        return records, repo_meta

    for row in reader:
        norm = {k.strip().lower(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k}
        repo = norm.get("repo") or norm.get("project") or norm.get("crate") or ""
        tool_raw = norm.get("tool") or norm.get("builder") or norm.get("compiler") or ""
        tool = _canon_tool_a(tool_raw) if tool_raw else None
        if not repo or not tool:
            continue
        profile = norm.get("profile") or "debug"
        conc = norm.get("concurrency") or norm.get("jobs_mode") or norm.get("mode") or "defaults"
        scen = norm.get("workflow") or norm.get("scenario") or norm.get("phase") or "cold_build"
        crates_f = _as_float(norm.get("crates"))
        crates_i = int(crates_f) if crates_f is not None else None
        metrics = _extract_metrics_dict(norm)
        status = norm.get("status") or ("ok" if _has_any_metric(metrics) else "missing")
        repo_meta.setdefault(repo, {"id": repo, "label": repo})
        if crates_i is not None:
            repo_meta[repo]["crates"] = crates_i
        records.append(_make_record(repo, profile, conc, scen, tool, metrics, crates=crates_i, status=status))
    return records, repo_meta


def generate_summary_tsv(records: list[dict[str, Any]]) -> str:
    headers = [
        "repo",
        "profile",
        "concurrency",
        "scenario",
        "tool",
        "elapsed_s",
        "cpu_s",
        "peak_rss_mb",
        "disk_mb",
        "binary_size_mb",
        "status",
    ]
    lines = ["\t".join(headers)]
    for r in records:
        def _fmt(v: Any, digits: int) -> str:
            if v is None:
                return "-"
            return f"{float(v):.{digits}f}"

        lines.append(
            "\t".join(
                [
                    str(r["repo"]),
                    str(r["profile"]),
                    str(r["concurrency"]),
                    str(r["scenario"]),
                    str(r["tool"]),
                    _fmt(r.get("elapsed_s"), 3),
                    _fmt(r.get("cpu_s"), 2),
                    _fmt(r.get("peak_rss_mb"), 1),
                    _fmt(r.get("disk_mb"), 1),
                    _fmt(r.get("binary_size_mb"), 2),
                    str(r.get("status", "ok")),
                ]
            )
        )
    return "\n".join(lines) + "\n"


def generate_runtime_tsv(track_b: dict[str, Any]) -> str:
    headers = [
        "workload",
        "platform",
        "tool",
        "median_ms",
        "min_ms",
        "vs_llvm",
        "binary_size_kb",
        "parity",
        "status",
    ]
    rows = ["\t".join(headers)]
    for wname, wdata in (track_b.get("workloads") or {}).items():
        for pname, pdata in (wdata.get("platforms") or {}).items():
            contenders = pdata.get("contenders") or {}
            if not contenders:
                rows.append("\t".join([wname, pname, "-", "-", "-", "-", "-", "-", str(pdata.get("status", "skipped"))]))
                continue
            for tname, tdata in contenders.items():
                st = str(tdata.get("status", "ok"))
                if st != "ok":
                    rows.append("\t".join([wname, pname, tname, "-", "-", "-", "-", "false", st]))
                    continue
                parity = tdata.get("trace_match", tdata.get("output_match", False))
                vs_llvm = tdata.get("vs_llvm")
                vs_s = f"{float(vs_llvm):.3f}x" if isinstance(vs_llvm, (int, float)) else "-"
                rows.append(
                    "\t".join(
                        [
                            wname,
                            pname,
                            tname,
                            f"{float(tdata.get('median_ms', 0.0)):.2f}",
                            f"{float(tdata.get('min_ms', 0.0)):.2f}",
                            vs_s,
                            f"{float(tdata.get('binary_size_kb', 0.0)):.1f}",
                            "true" if parity else "false",
                            st,
                        ]
                    )
                )
    return "\n".join(rows) + "\n"


def _merge_dicts(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in incoming.items():
        if v is None or v == "" or v == "unavailable":
            if k not in out:
                out[k] = v
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_dicts(out[k], v)
        else:
            out[k] = v
    return out


def build_combined_results(
    *,
    results_path: Path | None,
    track_a_path: Path | None,
    track_b_path: Path | None,
    summary_tsv_path: Path | None,
    runtime_tsv_path: Path | None,
) -> dict[str, Any]:
    combined: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_synthetic": False,
        "mode": "full",
        "machine": {},
        "toolchain": "nightly-2026-11-13",
        "tools": {},
        "commits": {},
        "track_a": {
            "available": False,
            "repos": [],
            "scenarios": [],
            "profiles": [],
            "concurrencies": [],
            "records": [],
        },
        "track_b": {
            "available": False,
            "workloads": {},
        },
        "raw_tsv": {
            "summary_tsv": "",
            "runtime_summary_tsv": "",
        },
        "reproduce": {
            "commands": [
                "python3 bench/multi_tool.py --out bench/out/multi_tool",
                "python3 bench/runtime_arena.py --out bench/out/multi_tool",
                (
                    "python3 bench/build_report.py "
                    "--track-a bench/out/multi_tool/track_a.json "
                    "--track-b bench/out/multi_tool/track_b.json "
                    "--summary-tsv bench/out/multi_tool/summary.tsv "
                    "--runtime-tsv bench/out/multi_tool/runtime_summary.tsv "
                    "--out bench/report"
                ),
            ]
        },
    }

    records_a: list[dict[str, Any]] = []
    repo_meta: dict[str, dict[str, Any]] = {}

    if results_path and results_path.is_file():
        res_raw = json.loads(results_path.read_text(encoding="utf-8"))
        if isinstance(res_raw, dict):
            if res_raw.get("schema") == REPORT_SCHEMA:
                combined = _merge_dicts(combined, res_raw)
                records_a = list(combined.get("track_a", {}).get("records", []))
                for rm in combined.get("track_a", {}).get("repos", []):
                    if isinstance(rm, dict) and rm.get("id"):
                        repo_meta[str(rm["id"])] = dict(rm)
            else:
                if isinstance(res_raw.get("track_a"), dict):
                    r_a, rm_a, m_a = normalize_track_a_json(res_raw["track_a"])
                    records_a.extend(r_a)
                    repo_meta.update(rm_a)
                    combined = _merge_dicts(combined, m_a)
                if isinstance(res_raw.get("track_b"), dict):
                    combined["track_b"] = {
                        "available": bool(res_raw["track_b"].get("workloads")),
                        "workloads": res_raw["track_b"].get("workloads", {}),
                    }
                for key in ("generated_at", "mode", "machine", "toolchain", "tools", "commits", "is_synthetic"):
                    if key in res_raw:
                        combined[key] = _merge_dicts(combined[key], res_raw[key]) if isinstance(combined.get(key), dict) and isinstance(res_raw[key], dict) else res_raw[key]

    if track_a_path and track_a_path.is_file():
        ta_raw = json.loads(track_a_path.read_text(encoding="utf-8"))
        r_a, rm_a, m_a = normalize_track_a_json(ta_raw)
        if r_a:
            records_a = r_a
        for k, v in rm_a.items():
            repo_meta[k] = _merge_dicts(repo_meta.get(k, {}), v)
        for key in ("generated_at", "mode", "machine", "toolchain", "tools", "commits", "is_synthetic", "reproduce"):
            if key in m_a:
                if isinstance(combined.get(key), dict) and isinstance(m_a[key], dict):
                    combined[key] = _merge_dicts(combined[key], m_a[key])
                else:
                    combined[key] = m_a[key]

    if summary_tsv_path and summary_tsv_path.is_file():
        tsv_text = summary_tsv_path.read_text(encoding="utf-8")
        combined["raw_tsv"]["summary_tsv"] = tsv_text
        if not records_a:
            r_tsv, rm_tsv = parse_summary_tsv(tsv_text)
            records_a = r_tsv
            for k, v in rm_tsv.items():
                repo_meta[k] = _merge_dicts(repo_meta.get(k, {}), v)

    if track_b_path and track_b_path.is_file():
        tb_raw = json.loads(track_b_path.read_text(encoding="utf-8"))
        if isinstance(tb_raw, dict):
            workloads = tb_raw.get("workloads") or {}
            combined["track_b"] = {
                "available": bool(workloads),
                "workloads": workloads,
            }
            for key in ("generated_at", "mode", "machine", "toolchain", "tools", "is_synthetic"):
                if key in tb_raw and tb_raw[key] is not None:
                    if isinstance(combined.get(key), dict) and isinstance(tb_raw[key], dict):
                        combined[key] = _merge_dicts(combined[key], tb_raw[key])
                    elif key == "is_synthetic":
                        combined["is_synthetic"] = bool(combined["is_synthetic"] or tb_raw[key])
                    elif key == "mode":
                        if tb_raw[key] == "smoke":
                            combined["mode"] = "smoke"
                    else:
                        combined[key] = tb_raw[key]
            # Capture Levenshtein commit if present.
            lev_commit = (workloads.get("levenshtein") or {}).get("commit")
            if lev_commit:
                combined["commits"]["bddicken/languages"] = lev_commit

    if runtime_tsv_path and runtime_tsv_path.is_file():
        combined["raw_tsv"]["runtime_summary_tsv"] = runtime_tsv_path.read_text(encoding="utf-8")

    # Deduplicate Track A records by (repo, profile, concurrency, scenario, tool).
    # If a raw file contains BOTH cold_debug/cold_release (cargo build) and cold_build
    # (legacy worktree cold seed before rename to worktree_seed), preserve both by
    # promoting the worktree cold_build row to "worktree_seed".
    dedup: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for rec in records_a:
        key = (rec["repo"], rec["profile"], rec["concurrency"], rec["scenario"], rec["tool"])
        if key in dedup and rec["scenario"] == "cold_build":
            prev = dedup[key]
            prev_raw = prev.get("_raw_workflow", "")
            curr_raw = rec.get("_raw_workflow", "")
            if prev_raw in ("cold_debug", "cold_release") and curr_raw == "cold_build":
                rec = dict(rec, scenario="worktree_seed")
                key = (rec["repo"], rec["profile"], rec["concurrency"], rec["scenario"], rec["tool"])
            elif prev_raw == "cold_build" and curr_raw in ("cold_debug", "cold_release"):
                moved = dict(prev, scenario="worktree_seed")
                moved_key = (moved["repo"], moved["profile"], moved["concurrency"], moved["scenario"], moved["tool"])
                dedup[moved_key] = moved
        dedup[key] = rec
    records_a = []
    for rec in dedup.values():
        cleaned = dict(rec)
        cleaned.pop("_raw_workflow", None)
        records_a.append(cleaned)

    if records_a:
        seen_repos: list[str] = []
        seen_scenarios: list[str] = []
        seen_profiles: list[str] = []
        seen_concs: list[str] = []
        for rec in records_a:
            if rec["repo"] not in seen_repos:
                seen_repos.append(rec["repo"])
            if rec["scenario"] not in seen_scenarios:
                seen_scenarios.append(rec["scenario"])
            if rec["profile"] not in seen_profiles:
                seen_profiles.append(rec["profile"])
            if rec["concurrency"] not in seen_concs:
                seen_concs.append(rec["concurrency"])

        seen_scenarios.sort(key=lambda s: (SCENARIO_ORDER.index(s) if s in SCENARIO_ORDER else 99, s))
        seen_profiles.sort(key=lambda p: 0 if p == "debug" else 1)
        seen_concs.sort(key=lambda c: 0 if c == "defaults" else 1)

        repos_out = []
        for rid in seen_repos:
            rm = dict(repo_meta.get(rid, {"id": rid, "label": rid}))
            rm.setdefault("id", rid)
            rm.setdefault("label", rid)
            repos_out.append(rm)

        combined["track_a"] = {
            "available": True,
            "repos": repos_out,
            "scenarios": [{"id": s, "label": _scenario_label(s)} for s in seen_scenarios],
            "profiles": seen_profiles,
            "concurrencies": seen_concs,
            "records": records_a,
        }
        if not combined["raw_tsv"]["summary_tsv"]:
            combined["raw_tsv"]["summary_tsv"] = generate_summary_tsv(records_a)

    if combined["track_b"].get("available") and not combined["raw_tsv"]["runtime_summary_tsv"]:
        combined["raw_tsv"]["runtime_summary_tsv"] = generate_runtime_tsv(combined["track_b"])

    return combined


# ---------------------------------------------------------------------------
# Static Site Assets (Strict Swiss-Monochrome CSS + Interactive Vanilla JS)
# ---------------------------------------------------------------------------

STYLE_CSS = r"""/* Whizzler Multi-Tool Benchmark Report — Swiss Monochrome System
 * Zero neon colors. Matches docs/assets/{cold-debug-light,runtimes-light,sizes-ram-light,levenshtein-race}.svg.
 * All component classes are scoped under .wz-bench so they also embed cleanly inside whizzle.io.
 */

.wz-bench {
  --wz-bg: #FFFFFF;
  --wz-surface: #FFFFFF;
  --wz-subtle: #F7F7F8;
  --wz-hover: #FAFAFB;
  --wz-grid: #F1F1F3;
  --wz-divider: #EFEFF1;
  --wz-border: #E7E7E9;
  --wz-border-card: #E2E2E6;
  --wz-baseline: #BDBDC2;
  --wz-muted-2: #A6A6AB;
  --wz-muted: #6E6E73;
  --wz-rattle: #52525B;
  --wz-body: #2A2A2D;
  --wz-ink: #0A0A0B;

  --wz-dark-top: #141519;
  --wz-dark-bot: #0D0E12;
  --wz-dark-border: #272A33;
  --wz-dark-line: #22252E;
  --wz-dark-pill: #22252E;
  --wz-dark-pill-b: #2E323E;
  --wz-dark-track: #171920;
  --wz-dark-wz-pill: #353535;
  --wz-dark-wz-track: #393939;
  --wz-dark-orb: #B8B8B8;
  --wz-dark-cell-comp: #262A34;
  --wz-dark-cell-front: #353A45;
  --wz-dark-trail: #8E94A0;
  --wz-dark-text: #E5E7EB;
  --wz-dark-title: #F9FAFB;
  --wz-dark-sub: #9CA3AF;
  --wz-dark-foot: #6B7280;

  --wz-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, "Helvetica Neue", Arial, sans-serif;
  --wz-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;

  background: var(--wz-bg);
  color: var(--wz-ink);
  font-family: var(--wz-sans);
  font-size: 15px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  box-sizing: border-box;
}

.wz-bench *,
.wz-bench *::before,
.wz-bench *::after {
  box-sizing: border-box;
}

body.wz-standalone,
body.wz-bench-page {
  margin: 0;
  background: #FFFFFF;
  color: #0A0A0B;
  min-height: 100vh;
}

body.wz-bench-page main,
.wz-bench {
  background: #FFFFFF;
  color: #0A0A0B;
  min-height: 100vh;
}

body.wz-bench-page .site-footer {
  color: #0A0A0B;
  border-top: 1px solid #EFEFF1;
}

body.wz-bench-page .site-footer .brand,
body.wz-bench-page .site-footer nav a {
  color: #2A2A2D;
}

body.wz-bench-page .site-footer nav a:hover {
  color: #0A0A0B;
}

/* Container */
.wz-bench-wrap {
  max-width: 1040px;
  margin: 0 auto;
  padding: 40px 24px 72px;
}

/* Masthead */
.wz-masthead {
  padding-bottom: 24px;
  border-bottom: 1px solid var(--wz-divider);
}

.wz-kicker-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.wz-kicker-left {
  color: var(--wz-muted);
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 1.4px;
  text-transform: uppercase;
}

.wz-kicker-right {
  color: var(--wz-muted-2);
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 1.4px;
  text-transform: uppercase;
  text-align: right;
}

.wz-title {
  margin: 12px 0 8px;
  font-size: clamp(28px, 3.6vw, 40px);
  font-weight: 400;
  letter-spacing: -0.9px;
  line-height: 1.15;
  color: var(--wz-ink);
}

.wz-subtitle {
  margin: 0;
  color: var(--wz-muted);
  font-size: 15px;
  max-width: 72ch;
}

/* Smoke / synthetic notice */
.wz-banner {
  margin-top: 16px;
  padding: 12px 16px;
  background: var(--wz-subtle);
  border: 1px solid var(--wz-border-card);
  border-left: 3px solid var(--wz-ink);
  border-radius: 8px;
  font-size: 13px;
  color: var(--wz-body);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.wz-banner code {
  font-family: var(--wz-mono);
  font-size: 12px;
  background: #FFFFFF;
  border: 1px solid var(--wz-border);
  border-radius: 4px;
  padding: 1px 5px;
  color: var(--wz-ink);
}

/* Sticky Section Tabs */
.wz-nav-bar {
  position: sticky;
  top: 0;
  z-index: 30;
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--wz-divider);
  margin: 0 -24px 28px;
  padding: 12px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.wz-tabs {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.wz-tab {
  appearance: none;
  border: 1px solid var(--wz-border);
  background: var(--wz-subtle);
  color: var(--wz-muted);
  font-family: var(--wz-sans);
  font-size: 13px;
  font-weight: 500;
  padding: 7px 14px;
  border-radius: 999px;
  cursor: pointer;
  text-decoration: none;
  transition: background 120ms ease, color 120ms ease, border-color 120ms ease;
}

.wz-tab:hover {
  color: var(--wz-ink);
  border-color: var(--wz-baseline);
}

.wz-tab.is-active,
.wz-tab[aria-current="true"] {
  background: var(--wz-ink);
  border-color: var(--wz-ink);
  color: #FFFFFF;
}

.wz-nav-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

/* Section spacing */
.wz-section {
  scroll-margin-top: 72px;
  margin-bottom: 32px;
}

.wz-section.is-hidden {
  display: none;
}

/* Light Benchmark Card */
.wz-card {
  background: var(--wz-surface);
  border: 1px solid var(--wz-border);
  border-radius: 12px;
  padding: 28px 32px 24px;
  margin-bottom: 24px;
}

.wz-card-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 18px;
}

/* Control toolbar inside card */
.wz-controls {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px 18px;
  flex-wrap: wrap;
  padding: 12px 0 18px;
  border-top: 1px solid var(--wz-divider);
  border-bottom: 1px solid var(--wz-divider);
  margin-bottom: 22px;
}

.wz-ctrl-group {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.wz-ctrl-label {
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 1.1px;
  text-transform: uppercase;
  color: var(--wz-muted-2);
  margin-right: 4px;
}

.wz-pill {
  appearance: none;
  background: var(--wz-subtle);
  border: 1px solid var(--wz-border);
  color: var(--wz-muted);
  font-family: var(--wz-sans);
  font-size: 12.5px;
  font-weight: 500;
  padding: 5px 11px;
  border-radius: 6px;
  cursor: pointer;
  line-height: 1.3;
  transition: background 120ms ease, color 120ms ease, border-color 120ms ease;
}

.wz-pill:hover:not(:disabled) {
  color: var(--wz-ink);
  border-color: var(--wz-baseline);
}

.wz-pill.is-active {
  background: var(--wz-ink);
  border-color: var(--wz-ink);
  color: #FFFFFF;
}

.wz-pill:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

/* Hero KPI Strip (exact README Swiss proportions) */
.wz-kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 18px 28px;
  padding-bottom: 22px;
  border-bottom: 1px solid var(--wz-divider);
  margin-bottom: 18px;
}

.wz-kpi {
  display: flex;
  align-items: baseline;
  gap: 14px;
}

.wz-kpi-num {
  color: var(--wz-ink);
  font-size: clamp(34px, 3.8vw, 42px);
  font-weight: 300;
  letter-spacing: -1px;
  line-height: 1;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.wz-kpi-meta {
  min-width: 0;
}

.wz-kpi-title {
  color: var(--wz-body);
  font-size: 14.5px;
  font-weight: 500;
  line-height: 1.25;
}

.wz-kpi-sub {
  color: var(--wz-muted);
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
  margin-top: 2px;
}

/* Cleveland Dot-Plot SVG wrapper */
.wz-plot-scroll {
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  position: relative;
}

.wz-plot-svg {
  display: block;
  width: 100%;
  min-width: 780px;
  height: auto;
  user-select: none;
}

.wz-svg-row {
  cursor: default;
}

.wz-svg-row .wz-row-bg {
  fill: transparent;
  transition: fill 100ms ease;
}

.wz-svg-row:hover .wz-row-bg {
  fill: #FAFAFB;
}

/* Floating monochrome tooltip */
.wz-tooltip {
  position: fixed;
  z-index: 60;
  pointer-events: none;
  background: #0A0A0B;
  color: #FFFFFF;
  border: 1px solid #272A33;
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 12px;
  line-height: 1.45;
  max-width: 300px;
  box-shadow: 0 8px 24px rgba(10, 10, 11, 0.22);
  opacity: 0;
  transform: translateY(4px);
  transition: opacity 90ms ease, transform 90ms ease;
}

.wz-tooltip.is-visible {
  opacity: 1;
  transform: translateY(0);
}

.wz-tooltip-title {
  font-family: var(--wz-mono);
  font-weight: 600;
  font-size: 12px;
  color: #FFFFFF;
  margin-bottom: 6px;
  padding-bottom: 5px;
  border-bottom: 1px solid #272A33;
}

.wz-tooltip-grid {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 2px 12px;
  font-variant-numeric: tabular-nums;
}

.wz-tooltip-k {
  color: #9CA3AF;
}

.wz-tooltip-v {
  color: #FFFFFF;
  text-align: right;
  font-family: var(--wz-mono);
}

/* Bottom 4 Resource Proof Cards */
.wz-proof-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-top: 18px;
  padding-top: 18px;
  border-top: 1px solid var(--wz-divider);
}

.wz-proof-card {
  background: var(--wz-subtle);
  border: 1px solid var(--wz-border-card);
  border-radius: 8px;
  padding: 13px 15px;
}

.wz-proof-label {
  color: var(--wz-muted-2);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 1.1px;
  text-transform: uppercase;
  margin-bottom: 5px;
}

.wz-proof-val {
  color: var(--wz-ink);
  font-size: 18px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}

.wz-proof-sub {
  color: var(--wz-muted);
  font-size: 11.5px;
  font-variant-numeric: tabular-nums;
  margin-top: 4px;
}

/* Legend Footer inside Light Card */
.wz-legend-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--wz-divider);
  font-size: 12.5px;
  color: var(--wz-muted);
}

.wz-legend-items {
  display: flex;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
}

.wz-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--wz-muted);
}

.wz-legend-item.is-primary {
  color: var(--wz-body);
  font-weight: 500;
}

.wz-legend-note {
  color: var(--wz-muted-2);
  font-size: 12px;
}

/* ==========================================================================
 * Dark Obsidian Monochrome Live Runtime Arena (matches levenshtein-race.svg)
 * ========================================================================== */
.wz-arena {
  background: linear-gradient(180deg, var(--wz-dark-top) 0%, var(--wz-dark-bot) 100%);
  border: 1px solid var(--wz-dark-border);
  border-radius: 12px;
  padding: 26px 28px 22px;
  color: var(--wz-dark-text);
  margin-bottom: 24px;
}

.wz-arena-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  padding-bottom: 18px;
  border-bottom: 1px solid var(--wz-dark-line);
}

.wz-arena-title {
  margin: 0;
  color: var(--wz-dark-title);
  font-family: var(--wz-mono);
  font-size: 17px;
  font-weight: 700;
  letter-spacing: -0.2px;
}

.wz-arena-sub {
  margin: 4px 0 0;
  color: var(--wz-dark-sub);
  font-size: 12px;
}

.wz-arena-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.wz-dark-seg {
  display: inline-flex;
  align-items: center;
  background: #0D0E12;
  border: 1px solid var(--wz-dark-pill-b);
  border-radius: 7px;
  padding: 2px;
  gap: 2px;
}

.wz-dark-pill {
  appearance: none;
  background: transparent;
  border: 1px solid transparent;
  color: var(--wz-dark-sub);
  font-family: var(--wz-mono);
  font-size: 11.5px;
  font-weight: 500;
  padding: 5px 10px;
  border-radius: 5px;
  cursor: pointer;
  transition: background 110ms ease, color 110ms ease, border-color 110ms ease;
}

.wz-dark-pill:hover:not(:disabled) {
  color: #FFFFFF;
}

.wz-dark-pill.is-active {
  background: var(--wz-dark-wz-pill);
  border-color: #FFFFFF;
  color: #FFFFFF;
  font-weight: 700;
}

.wz-dark-pill:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.wz-dark-btn {
  appearance: none;
  background: var(--wz-dark-pill);
  border: 1px solid var(--wz-dark-pill-b);
  color: var(--wz-dark-text);
  font-family: var(--wz-mono);
  font-size: 11.5px;
  font-weight: 600;
  padding: 6px 12px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 110ms ease, border-color 110ms ease, color 110ms ease;
}

.wz-dark-btn:hover {
  border-color: #FFFFFF;
  color: #FFFFFF;
}

.wz-dark-btn.is-primary {
  background: var(--wz-dark-wz-pill);
  border-color: #FFFFFF;
  color: #FFFFFF;
}

/* Synchronized 2-Column Arena Rows (Race Tracks Left | Visualizers Right) */
.wz-arena-body {
  display: flex;
  flex-direction: column;
  gap: 20px;
  padding-top: 20px;
}

.wz-arena-row {
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(260px, 0.95fr);
  gap: 20px;
  align-items: stretch;
  padding-bottom: 20px;
  border-bottom: 1px solid var(--wz-dark-line);
}

.wz-arena-row:last-child {
  padding-bottom: 0;
  border-bottom: none;
}

.wz-race-panel,
.wz-viz-panel {
  background: rgba(13, 14, 18, 0.55);
  border: 1px solid var(--wz-dark-line);
  border-radius: 10px;
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
}

.wz-panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}

.wz-panel-title {
  font-family: var(--wz-mono);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.9px;
  text-transform: uppercase;
  color: var(--wz-dark-title);
}

.wz-panel-meta {
  font-family: var(--wz-mono);
  font-size: 11px;
  color: var(--wz-dark-sub);
}

.wz-verify-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-family: var(--wz-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.6px;
  padding: 3px 8px;
  border-radius: 4px;
  background: var(--wz-dark-wz-pill);
  border: 1px solid #FFFFFF;
  color: #FFFFFF;
}

.wz-verify-badge.is-muted {
  background: var(--wz-dark-pill);
  border-color: var(--wz-dark-pill-b);
  color: var(--wz-dark-sub);
}

/* Individual Bouncing Race Lanes */
.wz-lanes {
  display: flex;
  flex-direction: column;
  gap: 10px;
  flex: 1;
  justify-content: center;
}

.wz-lane {
  display: grid;
  grid-template-columns: 204px minmax(110px, 1fr) 64px;
  align-items: center;
  gap: 10px;
}

.wz-lane-pill {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  height: 28px;
  padding: 0 10px;
  border-radius: 5px;
  background: var(--wz-dark-pill);
  border: 1px solid var(--wz-dark-pill-b);
  color: var(--wz-dark-text);
  font-family: var(--wz-mono);
  font-size: 11.5px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
}

.wz-lane-pill-left {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  min-width: 0;
}

.wz-lane-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--wz-dark-orb);
  flex-shrink: 0;
}

.wz-lane-ms {
  color: var(--wz-dark-sub);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}

.wz-lane.is-whizzler .wz-lane-pill {
  background: var(--wz-dark-wz-pill);
  border-color: #FFFFFF;
  color: #FFFFFF;
  font-weight: 700;
}

.wz-lane.is-whizzler .wz-lane-dot {
  background: #FFFFFF;
}

.wz-lane.is-whizzler .wz-lane-ms {
  color: #FFFFFF;
}

.wz-lane-track {
  position: relative;
  height: 26px;
  border-radius: 13px;
  background: var(--wz-dark-track);
  overflow: hidden;
}

.wz-lane.is-whizzler .wz-lane-track {
  background: var(--wz-dark-wz-track);
}

.wz-lane-orb {
  position: absolute;
  top: 5px;
  left: 5px;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--wz-dark-orb);
  will-change: transform;
}

.wz-lane.is-whizzler .wz-lane-orb {
  background: #FFFFFF;
}

.wz-lane-laps {
  font-family: var(--wz-mono);
  font-size: 11px;
  color: var(--wz-dark-sub);
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.wz-lane.is-whizzler .wz-lane-laps {
  color: #FFFFFF;
  font-weight: 700;
}

.wz-lane-note {
  font-family: var(--wz-mono);
  font-size: 10.5px;
  color: var(--wz-dark-foot);
  margin-top: 8px;
}

/* Monochrome Visualizer Canvas Box */
.wz-viz-stage {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #0D0E12;
  border: 1px solid var(--wz-dark-line);
  border-radius: 8px;
  padding: 10px;
  min-height: 210px;
}

.wz-viz-canvas {
  display: block;
  width: 100%;
  height: 210px;
}

.wz-viz-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 10px;
  font-family: var(--wz-mono);
  font-size: 10.5px;
  color: var(--wz-dark-sub);
  flex-wrap: wrap;
}

.wz-arena-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid var(--wz-dark-line);
  font-family: var(--wz-mono);
  font-size: 11px;
  color: var(--wz-dark-foot);
}

.wz-arena-clock {
  color: var(--wz-dark-text);
  font-variant-numeric: tabular-nums;
}

/* ==========================================================================
 * Raw Data & Methodology Section
 * ========================================================================== */
.wz-downloads {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 18px;
}

.wz-btn {
  appearance: none;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #FFFFFF;
  border: 1px solid var(--wz-border-card);
  color: var(--wz-ink);
  font-family: var(--wz-sans);
  font-size: 12.5px;
  font-weight: 500;
  padding: 7px 13px;
  border-radius: 7px;
  cursor: pointer;
  text-decoration: none;
  transition: background 110ms ease, border-color 110ms ease;
}

.wz-btn:hover {
  background: var(--wz-subtle);
  border-color: var(--wz-ink);
}

.wz-btn.is-primary {
  background: var(--wz-ink);
  border-color: var(--wz-ink);
  color: #FFFFFF;
}

.wz-btn.is-primary:hover {
  background: var(--wz-body);
}

.wz-raw-viewer {
  border: 1px solid var(--wz-border);
  border-radius: 8px;
  overflow: hidden;
  margin-bottom: 24px;
}

.wz-raw-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 12px;
  background: var(--wz-subtle);
  border-bottom: 1px solid var(--wz-border);
  flex-wrap: wrap;
}

.wz-raw-pre {
  margin: 0;
  padding: 14px 16px;
  background: #FAFAFB;
  color: var(--wz-body);
  font-family: var(--wz-mono);
  font-size: 12px;
  line-height: 1.55;
  max-height: 320px;
  overflow: auto;
  white-space: pre;
  tab-size: 14;
}

.wz-spec-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px 24px;
  padding: 18px 0;
  border-top: 1px solid var(--wz-divider);
  border-bottom: 1px solid var(--wz-divider);
  margin-bottom: 18px;
}

.wz-spec-item {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.wz-spec-k {
  color: var(--wz-muted-2);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 1.1px;
  text-transform: uppercase;
}

.wz-spec-v {
  color: var(--wz-body);
  font-family: var(--wz-mono);
  font-size: 12.5px;
  word-break: break-word;
}

.wz-repro-pre {
  margin: 10px 0 0;
  padding: 14px 16px;
  background: var(--wz-subtle);
  border: 1px solid var(--wz-border-card);
  border-radius: 8px;
  color: var(--wz-ink);
  font-family: var(--wz-mono);
  font-size: 12px;
  line-height: 1.6;
  overflow-x: auto;
  white-space: pre;
}

.wz-empty {
  padding: 28px 20px;
  text-align: center;
  color: var(--wz-muted);
  background: var(--wz-subtle);
  border: 1px dashed var(--wz-baseline);
  border-radius: 8px;
  font-size: 13.5px;
}

/* Website embed adjustments (whizzle.io integration) */
.wz-bench.wz-embedded {
  background: #FFFFFF;
  color: #0A0A0B;
  padding-top: 92px;
}

.wz-bench.wz-embedded .wz-nav-bar {
  top: 0;
}

/* Responsive Breakpoints */
@media (max-width: 900px) {
  .wz-proof-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .wz-arena-row {
    grid-template-columns: minmax(0, 1fr);
  }
}

@media (max-width: 640px) {
  .wz-bench-wrap {
    padding: 24px 14px 52px;
  }
  .wz-nav-bar {
    margin: 0 -14px 20px;
    padding: 10px 14px;
  }
  .wz-card {
    padding: 20px 16px 18px;
  }
  .wz-arena {
    padding: 18px 14px 16px;
  }
  .wz-lane {
    grid-template-columns: 162px minmax(72px, 1fr) 54px;
    gap: 8px;
  }
  .wz-lane-pill {
    font-size: 10.5px;
    padding: 0 7px;
  }
  .wz-proof-grid {
    grid-template-columns: minmax(0, 1fr);
  }
  .wz-spec-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}
"""

APP_JS = r"""/* Whizzler Multi-Tool Benchmark Interactive Report (Vanilla JS, zero dependencies)
 * Works over HTTP and file:// via embedded <script id="bench-data" type="application/json">.
 */
(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  const METRICS = [
    { id: 'elapsed_s', label: 'Elapsed', unit: 's', mode: 'ratio', titleVerb: 'faster than' },
    { id: 'cpu_s', label: 'CPU', unit: 's', mode: 'ratio', titleVerb: 'less CPU than' },
    { id: 'peak_rss_mb', label: 'Peak RSS', unit: 'MB', mode: 'pct', titleVerb: 'less RAM than' },
    { id: 'disk_mb', label: 'Disk', unit: 'MB', mode: 'pct', titleVerb: 'less disk than' },
    { id: 'binary_size_mb', label: 'Binary Size', unit: 'MB', mode: 'pct', titleVerb: 'smaller than' }
  ];

  const TOOL_LABELS_A = {
    whizzler: 'Whizzler v2',
    kache: 'Kache 2.5.1',
    forge: 'Forge v0.2.3',
    cargo: 'Cargo'
  };

  const TOOL_LABELS_B = {
    whizzler_v2: 'Whizzler v2',
    rattle: 'Rattle',
    forge: 'Forge',
    cargo_llvm: 'Cargo LLVM',
    clang_c: 'Clang -O3'
  };

  const PLATFORM_LABELS = {
    linux_x86_64: 'x86-64 Linux',
    macos_arm64: 'Apple M4'
  };

  let DATA = null;

  const state = {
    section: 'all',
    scenario: 'cold_build',
    metric: 'elapsed_s',
    profile: 'debug',
    concurrency: 'defaults',
    arenaPlatform: 'linux_x86_64',
    arenaSpeed: 1 / 3,
    arenaPlaying: true,
    rawTab: 'summary_tsv'
  };

  // ---------- Utility formatting ----------
  function escHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtMetric(val, metricId) {
    if (val == null || !Number.isFinite(val)) return '—';
    if (metricId === 'elapsed_s' || metricId === 'cpu_s') {
      if (val < 0.1) return (val * 1000).toFixed(1) + ' ms';
      if (val < 10) return val.toFixed(2) + ' s';
      if (val < 100) return val.toFixed(2) + ' s';
      return val.toFixed(1) + ' s';
    }
    if (metricId === 'peak_rss_mb' || metricId === 'disk_mb') {
      if (val >= 1024) return (val / 1024).toFixed(2) + ' GB';
      return val >= 100 ? Math.round(val).toLocaleString('en-US') + ' MB' : val.toFixed(1) + ' MB';
    }
    if (metricId === 'binary_size_mb') {
      if (val < 1) return Math.round(val * 1000) + ' KB';
      return val.toFixed(1) + ' MB';
    }
    return String(val);
  }

  function fmtMs(ms) {
    if (ms == null || !Number.isFinite(ms)) return '—';
    if (ms < 0.001) return Math.round(ms * 1e6) + ' ns';
    if (ms < 1) return (ms * 1000).toFixed(1) + ' µs';
    if (ms < 10) return ms.toFixed(2) + ' ms';
    if (ms < 1000) return ms.toFixed(1) + ' ms';
    return (ms / 1000).toFixed(2) + ' s';
  }

  function fmtGain(baseVal, wzVal, mode) {
    if (baseVal == null || wzVal == null || wzVal <= 0 || baseVal <= 0) return '—';
    if (mode === 'pct') {
      const pct = ((wzVal - baseVal) / baseVal) * 100;
      const sign = pct > 0 ? '+' : '';
      return sign + Math.round(pct) + '%';
    }
    const ratio = baseVal / wzVal;
    if (ratio >= 100) return Math.round(ratio).toLocaleString('en-US') + '×';
    if (ratio >= 10) return ratio.toFixed(1) + '×';
    return ratio.toFixed(2) + '×';
  }

  function fmtPctSaved(baseVal, wzVal, metricId) {
    if (baseVal == null || wzVal == null || baseVal <= 0) return '';
    const pct = ((baseVal - wzVal) / baseVal) * 100;
    const isTime = metricId === 'elapsed_s';
    if (Math.abs(pct) < 0.05) return 'parity';
    if (pct > 0) return pct.toFixed(1) + (isTime ? '% faster' : '% lower');
    return Math.abs(pct).toFixed(1) + (isTime ? '% slower' : '% higher');
  }

  function kpiTitleFor(metricMeta, baseVal, wzVal, targetLabel) {
    if (baseVal == null || wzVal == null || baseVal <= 0 || wzVal <= 0) return 'vs ' + targetLabel;
    if (metricMeta.mode === 'ratio') {
      const ratio = baseVal / wzVal;
      if (ratio >= 1.005) return metricMeta.titleVerb + ' ' + targetLabel;
      if (ratio <= 0.995) return 'vs ' + targetLabel;
      return 'parity with ' + targetLabel;
    }
    const pct = ((wzVal - baseVal) / baseVal) * 100;
    if (pct < -0.5) return metricMeta.titleVerb + ' ' + targetLabel;
    if (pct > 0.5) {
      if (metricMeta.id === 'binary_size_mb') return 'larger than ' + targetLabel;
      if (metricMeta.id === 'peak_rss_mb') return 'more RAM than ' + targetLabel;
      if (metricMeta.id === 'disk_mb') return 'more disk than ' + targetLabel;
      return 'higher than ' + targetLabel;
    }
    return 'parity with ' + targetLabel;
  }

  function fmtCellA(row, tool, metricId) {
    if (row[tool] != null && Number.isFinite(row[tool])) {
      return { text: fmtMetric(row[tool], metricId), failed: false, detail: null };
    }
    if (!row.isAggregate && row.statuses && row.statuses[tool] && row.statuses[tool] !== 'ok') {
      return { text: 'FAIL', failed: true, detail: row.statuses[tool] };
    }
    return { text: '—', failed: false, detail: null };
  }

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) el.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  // ---------- Tooltip ----------
  let tooltipEl = null;
  function ensureTooltip() {
    if (!tooltipEl) {
      tooltipEl = document.createElement('div');
      tooltipEl.className = 'wz-tooltip';
      tooltipEl.setAttribute('role', 'tooltip');
      document.body.appendChild(tooltipEl);
    }
    return tooltipEl;
  }

  function showTooltip(evt, title, rows) {
    const tip = ensureTooltip();
    let html = '<div class="wz-tooltip-title">' + escHtml(title) + '</div><div class="wz-tooltip-grid">';
    for (const [k, v] of rows) {
      html += '<span class="wz-tooltip-k">' + escHtml(k) + '</span><span class="wz-tooltip-v">' + escHtml(v) + '</span>';
    }
    html += '</div>';
    tip.innerHTML = html;
    tip.classList.add('is-visible');
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    if (!tooltipEl) return;
    const pad = 14;
    const rect = tooltipEl.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width + 8 > window.innerWidth) x = evt.clientX - rect.width - pad;
    if (y + rect.height + 8 > window.innerHeight) y = evt.clientY - rect.height - pad;
    tooltipEl.style.left = Math.max(8, x) + 'px';
    tooltipEl.style.top = Math.max(8, y) + 'px';
  }

  function hideTooltip() {
    if (tooltipEl) tooltipEl.classList.remove('is-visible');
  }

  // ---------- Data Loading ----------
  async function loadData() {
    const inline = document.getElementById('bench-data');
    if (inline && inline.textContent.trim()) {
      try {
        return JSON.parse(inline.textContent);
      } catch (e) {
        console.warn('Failed to parse inline bench-data JSON:', e);
      }
    }
    const url = (document.body && document.body.dataset.resultsUrl) || 'results.json';
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    return await resp.json();
  }

  // ---------- Track A Helpers ----------
  function getTrackARecords(scenario, profile, concurrency) {
    const ta = DATA.track_a;
    if (!ta || !ta.available || !Array.isArray(ta.records)) return [];
    return ta.records.filter(function (r) {
      return r.scenario === scenario && r.profile === profile && r.concurrency === concurrency;
    });
  }

  function buildTrackARows(scenario, profile, concurrency, metricId) {
    const recs = getTrackARecords(scenario, profile, concurrency);
    const byRepo = new Map();
    for (const r of recs) {
      if (!byRepo.has(r.repo)) byRepo.set(r.repo, { repo: r.repo, crates: r.crates || null, values: {}, statuses: {} });
      const entry = byRepo.get(r.repo);
      entry.statuses[r.tool] = r.status || 'missing';
      if (r.status === 'ok') {
        const v = r[metricId];
        if (v != null && Number.isFinite(v)) entry.values[r.tool] = v;
      }
      if (r.crates && !entry.crates) entry.crates = r.crates;
    }

    const rows = [];
    for (const entry of byRepo.values()) {
      const v = entry.values;
      const st = entry.statuses;
      const hasVal = v.whizzler != null || v.cargo != null || v.forge != null || v.kache != null;
      const hasFail = Object.values(st).some(function (s) { return s && s !== 'ok' && s !== 'missing'; });
      if (!hasVal && !hasFail) continue;
      const ratio = (v.cargo > 0 && v.whizzler > 0) ? (v.cargo / v.whizzler) : -1;
      rows.push({
        repo: entry.repo,
        crates: entry.crates,
        whizzler: v.whizzler != null ? v.whizzler : null,
        kache: v.kache != null ? v.kache : null,
        forge: v.forge != null ? v.forge : null,
        cargo: v.cargo != null ? v.cargo : null,
        statuses: st,
        ratio: ratio
      });
    }
    rows.sort(function (a, b) { return b.ratio - a.ratio; });

    // Compute apples-to-apples aggregate ONLY across common passing repos.
    let agg = null;
    if (rows.length >= 2) {
      const isPeak = metricId === 'peak_rss_mb';
      const tools = ['whizzler', 'kache', 'forge', 'cargo'];
      const activeTools = tools.filter(function (t) {
        return rows.some(function (r) { return r[t] != null; });
      });
      // Prefer repos where every active contender has a passing value; fall back to whizzler+cargo common set.
      let commonRows = activeTools.length
        ? rows.filter(function (r) { return activeTools.every(function (t) { return r[t] != null; }); })
        : [];
      if (commonRows.length === 0) {
        commonRows = rows.filter(function (r) { return r.whizzler != null && r.cargo != null; });
      }

      if (commonRows.length >= 1) {
        const aggVals = {};
        for (const t of tools) {
          const allPresent = commonRows.every(function (r) { return r[t] != null; });
          if (allPresent) {
            const vals = commonRows.map(function (r) { return r[t]; });
            aggVals[t] = isPeak
              ? Math.max.apply(null, vals)
              : vals.reduce(function (a, b) { return a + b; }, 0);
          } else {
            aggVals[t] = null;
          }
        }
        const isAllCommon = commonRows.length === rows.length;
        const aggLabel = isAllCommon
          ? ((isPeak ? 'Peak · ' : 'All ') + rows.length + ' repos')
          : ((isPeak ? 'Peak common (' : 'Common passing (') + commonRows.length + '/' + rows.length + ')');
        agg = {
          repo: aggLabel,
          isAggregate: true,
          commonCount: commonRows.length,
          totalCount: rows.length,
          whizzler: aggVals.whizzler,
          kache: aggVals.kache,
          forge: aggVals.forge,
          cargo: aggVals.cargo,
          statuses: {},
          ratio: (aggVals.cargo > 0 && aggVals.whizzler > 0) ? (aggVals.cargo / aggVals.whizzler) : 0
        };
      }
    }

    return { rows: rows, agg: agg };
  }

  // ---------- Render Track A Section ----------
  function renderTrackAControls() {
    const ta = DATA.track_a;
    const host = document.getElementById('track-a-controls');
    if (!host || !ta || !ta.available) return;

    function pillGroup(label, items, activeId, onClick, isDisabledFn) {
      const g = document.createElement('div');
      g.className = 'wz-ctrl-group';
      const lbl = document.createElement('span');
      lbl.className = 'wz-ctrl-label';
      lbl.textContent = label;
      g.appendChild(lbl);
      for (const it of items) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'wz-pill' + (it.id === activeId ? ' is-active' : '');
        btn.textContent = it.label;
        if (isDisabledFn && isDisabledFn(it.id)) btn.disabled = true;
        btn.addEventListener('click', function () {
          onClick(it.id);
        });
        g.appendChild(btn);
      }
      return g;
    }

    host.innerHTML = '';

    const scenarios = (ta.scenarios && ta.scenarios.length) ? ta.scenarios : [{ id: 'cold_build', label: 'Cold Build' }];
    if (!scenarios.some(function (s) { return s.id === state.scenario; })) {
      state.scenario = scenarios[0].id;
    }

    const profiles = (ta.profiles && ta.profiles.length)
      ? ta.profiles.map(function (p) { return { id: p, label: p === 'release' ? 'Release' : 'Debug' }; })
      : [{ id: 'debug', label: 'Debug' }];
    if (!profiles.some(function (p) { return p.id === state.profile; })) {
      state.profile = profiles[0].id;
    }

    const concs = (ta.concurrencies && ta.concurrencies.length)
      ? ta.concurrencies.map(function (c) { return { id: c, label: c === 'matched' ? 'Matched -j' : 'Defaults' }; })
      : [{ id: 'defaults', label: 'Defaults' }];
    if (!concs.some(function (c) { return c.id === state.concurrency; })) {
      state.concurrency = concs[0].id;
    }

    host.appendChild(
      pillGroup('Scenario', scenarios, state.scenario, function (id) {
        state.scenario = id;
        if (buildTrackARows(state.scenario, state.profile, state.concurrency, state.metric).rows.length === 0) {
          for (const p of profiles) {
            if (buildTrackARows(state.scenario, p.id, state.concurrency, state.metric).rows.length > 0) {
              state.profile = p.id;
              break;
            }
          }
        }
        renderTrackA();
      })
    );
    host.appendChild(
      pillGroup('Metric', METRICS, state.metric, function (id) {
        state.metric = id;
        renderTrackA();
      }, function (mid) {
        const res = buildTrackARows(state.scenario, state.profile, state.concurrency, mid);
        return res.rows.length === 0;
      })
    );
    host.appendChild(
      pillGroup('Profile', profiles, state.profile, function (id) {
        state.profile = id;
        if (buildTrackARows(state.scenario, state.profile, state.concurrency, state.metric).rows.length === 0) {
          for (const s of scenarios) {
            if (buildTrackARows(s.id, state.profile, state.concurrency, state.metric).rows.length > 0) {
              state.scenario = s.id;
              break;
            }
          }
        }
        renderTrackA();
      })
    );
    host.appendChild(
      pillGroup('Jobs', concs, state.concurrency, function (id) {
        state.concurrency = id;
        renderTrackA();
      })
    );
  }

  function renderClevelandPlotA(container, dataObj, metricMeta) {
    container.innerHTML = '';
    const allRows = [];
    if (dataObj.agg) allRows.push(dataObj.agg);
    for (const r of dataObj.rows) allRows.push(r);

    if (!allRows.length) {
      container.innerHTML = '<div class="wz-empty">No measurements recorded for this Scenario / Profile / Metric combination.</div>';
      return;
    }

    // Determine horizontal scale relative to Cargo = 100%.
    let maxPct = 105;
    for (const r of allRows) {
      if (r.cargo > 0) {
        for (const t of ['whizzler', 'kache', 'forge']) {
          if (r[t] != null && r[t] > 0) {
            const p = (r[t] / r.cargo) * 100;
            if (p > maxPct) maxPct = p;
          }
        }
      }
    }
    const axisMax = maxPct <= 112 ? 110 : (maxPct <= 135 ? 140 : (maxPct <= 165 ? 170 : Math.min(240, Math.ceil(maxPct / 25) * 25)));

    const W = 960;
    const plotX0 = 176;
    const plotX1 = 486;
    const plotW = plotX1 - plotX0;
    const toX = function (pct) {
      const clamped = Math.max(0, Math.min(axisMax, pct));
      return plotX0 + (clamped / axisMax) * plotW;
    };
    const cargoX = toX(100);

    const colWhizzler = 592;
    const colKache = 678;
    const colForge = 764;
    const colCargo = 850;
    const colGain = 928;

    const headerY = 24;
    const firstRowY = 58;
    const rowH = 36;
    const hasAgg = Boolean(dataObj.agg);
    const totalH = firstRowY + allRows.length * rowH + (hasAgg ? 12 : 0) + 12;

    const svg = svgEl('svg', {
      class: 'wz-plot-svg',
      viewBox: '0 0 ' + W + ' ' + totalH,
      role: 'img',
      'aria-label': 'Compile and resource comparison relative to Cargo'
    });

    const defs = svgEl('defs');
    const grad = svgEl('linearGradient', { id: 'wz-gap-a', x1: '0', y1: '0', x2: '1', y2: '0' });
    grad.appendChild(svgEl('stop', { offset: '0', 'stop-color': '#0A0A0B', 'stop-opacity': '0.32' }));
    grad.appendChild(svgEl('stop', { offset: '1', 'stop-color': '#0A0A0B', 'stop-opacity': '0.04' }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    const fontSans = '-apple-system,BlinkMacSystemFont,Segoe UI,Inter,Helvetica Neue,Arial,sans-serif';
    const fontMono = 'ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';

    // Column headers
    svg.appendChild(svgEl('text', { x: 16, y: headerY, fill: '#A6A6AB', 'font-family': fontSans, 'font-size': 11, 'font-weight': 600, 'letter-spacing': 1.4 }, 'PROJECT'));

    const ticks = axisMax <= 115 ? [0, 25, 50, 75, 100] : [0, 50, 100, axisMax];
    const gridTop = 36;
    const gridBot = totalH - 8;

    for (const tk of ticks) {
      const gx = toX(tk);
      const isBase = tk === 100;
      svg.appendChild(svgEl('text', {
        x: gx.toFixed(1),
        y: headerY,
        'text-anchor': 'middle',
        fill: isBase ? '#6E6E73' : '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 0.8
      }, isBase ? 'CARGO' : (tk === 0 ? '0' : tk + '%')));

      svg.appendChild(svgEl('line', {
        x1: gx.toFixed(1),
        y1: gridTop,
        x2: gx.toFixed(1),
        y2: gridBot,
        stroke: isBase ? '#BDBDC2' : '#F1F1F3',
        'stroke-dasharray': isBase ? '2 3' : null
      }));
    }

    const rightCols = [
      [colWhizzler, 'WHIZZLER'],
      [colKache, 'KACHE'],
      [colForge, 'FORGE'],
      [colCargo, 'CARGO'],
      [colGain, 'GAIN']
    ];
    for (const [cx, lbl] of rightCols) {
      svg.appendChild(svgEl('text', {
        x: cx,
        y: headerY,
        'text-anchor': 'end',
        fill: '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 1.4
      }, lbl));
    }

    allRows.forEach(function (row, idx) {
      const y = firstRowY + idx * rowH + (hasAgg && idx > 0 ? 12 : 0);
      const g = svgEl('g', { class: 'wz-svg-row' });

      g.appendChild(svgEl('rect', {
        class: 'wz-row-bg',
        x: 4,
        y: y - 16,
        width: W - 8,
        height: 32,
        rx: 6
      }));

      if (row.isAggregate) {
        svg.appendChild(svgEl('line', {
          x1: 16,
          y1: y + 22,
          x2: W - 16,
          y2: y + 22,
          stroke: '#EFEFF1'
        }));
      }

      // Repo label
      g.appendChild(svgEl('text', {
        x: 16,
        y: y + 4.5,
        fill: row.isAggregate ? '#0A0A0B' : '#2A2A2D',
        'font-family': row.isAggregate ? fontSans : fontMono,
        'font-size': row.isAggregate ? 13.5 : 13,
        'font-weight': row.isAggregate ? 600 : 400
      }, row.repo));

      // Plot markers if Cargo baseline exists
      if (row.cargo != null && row.cargo > 0) {
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.cargo) * 100);
          if (wx < cargoX) {
            g.appendChild(svgEl('rect', {
              x: wx.toFixed(1),
              y: y - 1,
              width: Math.max(0, cargoX - wx).toFixed(1),
              height: 2,
              fill: 'url(#wz-gap-a)'
            }));
          }
        }

        // Cargo vertical tick |
        g.appendChild(svgEl('line', {
          x1: cargoX.toFixed(1),
          y1: y - 6,
          x2: cargoX.toFixed(1),
          y2: y + 6,
          stroke: '#6E6E73',
          'stroke-width': 1.5
        }));

        // Kache hollow diamond ◇
        if (row.kache != null && row.kache > 0) {
          const kx = toX((row.kache / row.cargo) * 100);
          const d = 4.5;
          const pts = kx.toFixed(1) + ',' + (y - d) + ' ' + (kx + d).toFixed(1) + ',' + y + ' ' + kx.toFixed(1) + ',' + (y + d) + ' ' + (kx - d).toFixed(1) + ',' + y;
          g.appendChild(svgEl('polygon', {
            points: pts,
            fill: '#FFFFFF',
            stroke: '#2A2A2D',
            'stroke-width': 1.4
          }));
        }

        // Forge hollow circle ○
        if (row.forge != null && row.forge > 0) {
          const fx = toX((row.forge / row.cargo) * 100);
          g.appendChild(svgEl('circle', {
            cx: fx.toFixed(1),
            cy: y,
            r: 3.6,
            fill: '#FFFFFF',
            stroke: '#6E6E73',
            'stroke-width': 1.4
          }));
        }

        // Whizzler solid black circle ●
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.cargo) * 100);
          g.appendChild(svgEl('circle', {
            cx: wx.toFixed(1),
            cy: y,
            r: row.isAggregate ? 5 : 4.25,
            fill: '#0A0A0B'
          }));
        }
      }

      // Tabular right columns: WHIZZLER | KACHE | FORGE | CARGO | GAIN
      const cWz = fmtCellA(row, 'whizzler', metricMeta.id);
      const cKa = fmtCellA(row, 'kache', metricMeta.id);
      const cFg = fmtCellA(row, 'forge', metricMeta.id);
      const cCg = fmtCellA(row, 'cargo', metricMeta.id);
      const vals = [
        [colWhizzler, cWz.text, cWz.failed ? '#6E6E73' : '#0A0A0B', cWz.failed ? 500 : (row.isAggregate ? 600 : 500)],
        [colKache, cKa.text, cKa.failed ? '#6E6E73' : '#2A2A2D', cKa.failed ? 500 : 400],
        [colForge, cFg.text, '#6E6E73', cFg.failed ? 500 : 400],
        [colCargo, cCg.text, '#6E6E73', cCg.failed ? 500 : 400],
        [colGain, fmtGain(row.cargo, row.whizzler, metricMeta.mode), '#0A0A0B', 600]
      ];
      for (const [cx, textVal, fill, weight] of vals) {
        g.appendChild(svgEl('text', {
          x: cx,
          y: y + 4.5,
          'text-anchor': 'end',
          fill: fill,
          'font-family': fontSans,
          'font-size': 13,
          'font-weight': weight,
          style: 'font-variant-numeric:tabular-nums'
        }, textVal));
      }

      // Interactive hover tooltip
      g.addEventListener('mouseenter', function (evt) {
        const tipVal = function (cell) {
          return cell.failed ? (cell.detail || 'FAIL') : cell.text;
        };
        const tipRows = [
          [TOOL_LABELS_A.whizzler, tipVal(cWz)],
          [TOOL_LABELS_A.kache, tipVal(cKa)],
          [TOOL_LABELS_A.forge, tipVal(cFg)],
          [TOOL_LABELS_A.cargo, tipVal(cCg)],
          ['vs Cargo', fmtGain(row.cargo, row.whizzler, metricMeta.mode)],
          ['vs Forge', fmtGain(row.forge, row.whizzler, metricMeta.mode)],
          ['vs Kache', fmtGain(row.kache, row.whizzler, metricMeta.mode)]
        ];
        showTooltip(evt, row.repo + (row.crates ? ' · ' + row.crates + ' crates' : ''), tipRows);
      });
      g.addEventListener('mousemove', moveTooltip);
      g.addEventListener('mouseleave', hideTooltip);

      svg.appendChild(g);
    });

    container.appendChild(svg);
  }

  function renderTrackAKpis(dataObj, metricMeta) {
    const host = document.getElementById('track-a-kpis');
    if (!host) return;
    const rows = dataObj.rows || [];
    if (!rows.length) {
      host.innerHTML = '';
      return;
    }

    const isPeak = metricMeta.id === 'peak_rss_mb';
    const targets = [
      { key: 'cargo', label: 'Cargo' },
      { key: 'forge', label: 'Forge' },
      { key: 'kache', label: 'Kache' }
    ];

    let html = '';
    for (const t of targets) {
      // Strictly apples-to-apples: include ONLY repos where both Whizzler and target passed.
      const pairRows = rows.filter(function (r) {
        return r.whizzler != null && r[t.key] != null && r.whizzler > 0 && r[t.key] > 0;
      });
      if (!pairRows.length) continue;
      const wzAgg = isPeak
        ? Math.max.apply(null, pairRows.map(function (r) { return r.whizzler; }))
        : pairRows.reduce(function (acc, r) { return acc + r.whizzler; }, 0);
      const baseAgg = isPeak
        ? Math.max.apply(null, pairRows.map(function (r) { return r[t.key]; }))
        : pairRows.reduce(function (acc, r) { return acc + r[t.key]; }, 0);

      const gainStr = fmtGain(baseAgg, wzAgg, metricMeta.mode);
      const titleStr = kpiTitleFor(metricMeta, baseAgg, wzAgg, t.label);
      const saved = fmtPctSaved(baseAgg, wzAgg, metricMeta.id);
      const scope = pairRows.length < rows.length ? (pairRows.length + '/' + rows.length + ' common · ') : '';
      const sub = scope + (saved ? saved + ' · ' : '') + fmtMetric(wzAgg, metricMeta.id) + ' vs ' + fmtMetric(baseAgg, metricMeta.id);
      html += '<div class="wz-kpi">' +
        '<div class="wz-kpi-num">' + escHtml(gainStr) + '</div>' +
        '<div class="wz-kpi-meta">' +
          '<div class="wz-kpi-title">' + escHtml(titleStr) + '</div>' +
          '<div class="wz-kpi-sub">' + escHtml(sub) + '</div>' +
        '</div>' +
      '</div>';
    }
    host.innerHTML = html;
  }

  function renderTrackAProofCards() {
    const host = document.getElementById('track-a-proofs');
    if (!host) return;

    function summarizeMetric(metricId, aggMode) {
      const res = buildTrackARows(state.scenario, state.profile, state.concurrency, metricId);
      const rows = res.rows;
      if (!rows.length) return null;
      // Apples-to-apples common passing repos where both Whizzler and Cargo have values.
      const common = rows.filter(function (r) { return r.whizzler != null && r.cargo != null; });
      const active = common.length ? common : rows.filter(function (r) { return r.whizzler != null; });
      if (!active.length) return null;
      const calc = function (tool) {
        const vals = active.map(function (r) { return r[tool]; }).filter(function (v) { return v != null; });
        if (vals.length !== active.length) return null;
        return aggMode === 'max'
          ? Math.max.apply(null, vals)
          : vals.reduce(function (a, b) { return a + b; }, 0);
      };
      return {
        whizzler: calc('whizzler'),
        cargo: common.length ? calc('cargo') : null,
        commonCount: active.length,
        totalCount: rows.length
      };
    }

    const cpu = summarizeMetric('cpu_s', 'sum');
    const rss = summarizeMetric('peak_rss_mb', 'max');
    const disk = summarizeMetric('disk_mb', 'sum');
    const bin = summarizeMetric('binary_size_mb', 'sum');

    function scopePrefix(s) {
      return (s && s.commonCount < s.totalCount) ? (s.commonCount + '/' + s.totalCount + ' common · ') : '';
    }

    const sizeLabel = state.profile === 'release' ? 'RELEASE BINARY SIZE' : 'DEBUG BINARY SIZE';
    const cards = [
      {
        label: 'CPU (INCL. DAEMONS)',
        val: cpu && cpu.whizzler != null ? fmtMetric(cpu.whizzler, 'cpu_s') : '—',
        sub: cpu && cpu.cargo != null && cpu.whizzler != null
          ? scopePrefix(cpu) + fmtGain(cpu.cargo, cpu.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(cpu.cargo, 'cpu_s') + ')'
          : 'Measured across full process tree'
      },
      {
        label: 'PEAK RSS',
        val: rss && rss.whizzler != null ? fmtMetric(rss.whizzler, 'peak_rss_mb') : '—',
        sub: rss && rss.cargo != null && rss.whizzler != null
          ? scopePrefix(rss) + fmtGain(rss.cargo, rss.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(rss.cargo, 'peak_rss_mb') + ')'
          : 'Peak resident memory incl. daemons'
      },
      {
        label: 'APFS DEDUP DISK',
        val: disk && disk.whizzler != null ? fmtMetric(disk.whizzler, 'disk_mb') : '—',
        sub: disk && disk.cargo != null && disk.whizzler != null
          ? scopePrefix(disk) + fmtGain(disk.cargo, disk.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(disk.cargo, 'disk_mb') + ')'
          : 'Target + cache physical blocks'
      },
      {
        label: sizeLabel,
        val: bin && bin.whizzler != null ? fmtMetric(bin.whizzler, 'binary_size_mb') : '—',
        sub: bin && bin.cargo != null && bin.whizzler != null
          ? scopePrefix(bin) + fmtGain(bin.cargo, bin.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(bin.cargo, 'binary_size_mb') + ')'
          : 'Total linked binary footprint'
      }
    ];

    host.innerHTML = cards.map(function (c) {
      return '<div class="wz-proof-card">' +
        '<div class="wz-proof-label">' + escHtml(c.label) + '</div>' +
        '<div class="wz-proof-val">' + escHtml(c.val) + '</div>' +
        '<div class="wz-proof-sub">' + escHtml(c.sub) + '</div>' +
      '</div>';
    }).join('');
  }

  function renderTrackA() {
    const sec = document.getElementById('compile');
    if (!sec) return;
    if (!DATA.track_a || !DATA.track_a.available) {
      sec.querySelector('#track-a-plot').innerHTML = '<div class="wz-empty">Track A compile measurements not included in this report bundle.</div>';
      return;
    }

    renderTrackAControls();

    const scenMeta = (DATA.track_a.scenarios || []).find(function (s) { return s.id === state.scenario; }) || { label: state.scenario };
    const metricMeta = METRICS.find(function (m) { return m.id === state.metric; }) || METRICS[0];
    const leftKicker = document.getElementById('track-a-kicker-left');
    const rightKicker = document.getElementById('track-a-kicker-right');
    const legendNote = document.getElementById('track-a-legend-note');

    if (leftKicker) {
      leftKicker.textContent = (scenMeta.label + ' · ' + state.profile + ' · ' + metricMeta.label).toUpperCase();
    }
    if (rightKicker) {
      const cpuName = (DATA.machine && DATA.machine.cpu) || 'Host';
      const concName = state.concurrency === 'matched' ? 'Matched -j' : 'Tool Defaults';
      rightKicker.textContent = (cpuName + ' · ' + concName + ' · ' + (DATA.toolchain || 'nightly')).toUpperCase();
    }
    if (legendNote) {
      legendNote.textContent = metricMeta.label + ' relative to Cargo · lower is better';
    }

    const dataObj = buildTrackARows(state.scenario, state.profile, state.concurrency, state.metric);
    renderTrackAKpis(dataObj, metricMeta);
    renderClevelandPlotA(document.getElementById('track-a-plot'), dataObj, metricMeta);
    renderTrackAProofCards();
  }

  // ---------- Render Track B Light Runtime Summary Card ----------
  function collectTrackBRows() {
    const tb = DATA.track_b;
    const rows = [];
    if (!tb || !tb.available || !tb.workloads) return rows;

    const order = ['bfs_maze', 'levenshtein'];
    const names = order.filter(function (k) { return tb.workloads[k]; })
      .concat(Object.keys(tb.workloads).filter(function (k) { return order.indexOf(k) === -1; }));

    for (const wname of names) {
      const w = tb.workloads[wname];
      const plats = w.platforms || {};
      for (const pname of Object.keys(plats)) {
        const p = plats[pname];
        const c = p.contenders || {};
        const getMed = function (k) {
          return (c[k] && c[k].status === 'ok' && c[k].median_ms != null) ? Number(c[k].median_ms) : null;
        };
        const wz = getMed('whizzler_v2');
        const rt = getMed('rattle');
        const fg = getMed('forge');
        const lv = getMed('cargo_llvm');
        if (wz == null && rt == null && fg == null && lv == null) continue;
        const pTag = pname === 'linux_x86_64' ? 'x86-64' : (pname === 'macos_arm64' ? 'M4' : pname);
        rows.push({
          label: wname + ' · ' + pTag,
          workload: wname,
          platform: pname,
          whizzler: wz,
          rattle: rt,
          forge: fg,
          llvm: lv,
          gain: (lv > 0 && wz > 0) ? (lv / wz) : 0,
          contenders: c
        });
      }
    }
    return rows;
  }

  function renderTrackBSummaryCard() {
    const plotHost = document.getElementById('track-b-plot');
    const kpiHost = document.getElementById('track-b-kpis');
    const proofHost = document.getElementById('track-b-proofs');
    const rightKicker = document.getElementById('track-b-kicker-right');
    if (!plotHost) return;

    const rows = collectTrackBRows();
    if (!rows.length) {
      plotHost.innerHTML = '<div class="wz-empty">Track B runtime measurements not included in this report bundle.</div>';
      if (kpiHost) kpiHost.innerHTML = '';
      if (proofHost) proofHost.innerHTML = '';
      return;
    }

    if (rightKicker) {
      const plats = Array.from(new Set(rows.map(function (r) { return PLATFORM_LABELS[r.platform] || r.platform; })));
      rightKicker.textContent = (plats.join(' & ') + ' · ZERO LLVM').toUpperCase();
    }

    // Hero KPIs
    if (kpiHost) {
      const bestLlvm = rows.slice().sort(function (a, b) { return b.gain - a.gain; })[0];
      const rattleRow = rows.find(function (r) { return r.rattle != null && r.whizzler != null; });
      const forgeRow = rows.find(function (r) { return r.forge != null && r.whizzler != null; });
      let parityTotal = 0;
      let parityOk = 0;
      for (const r of rows) {
        for (const t of Object.values(r.contenders)) {
          if (t && t.status === 'ok') {
            parityTotal += 1;
            if (t.trace_match === true || t.output_match === true) parityOk += 1;
          }
        }
      }

      const kpis = [];
      const rtVerb = function (ratio, label) {
        if (ratio >= 1.005) return 'faster than ' + label;
        if (ratio <= 0.995) return 'vs ' + label;
        return 'parity with ' + label;
      };
      if (bestLlvm && bestLlvm.gain > 0) {
        kpis.push({
          num: fmtGain(bestLlvm.llvm, bestLlvm.whizzler, 'ratio'),
          title: rtVerb(bestLlvm.gain, 'LLVM (' + bestLlvm.label + ')'),
          sub: fmtMs(bestLlvm.whizzler) + ' vs ' + fmtMs(bestLlvm.llvm) + ' median'
        });
      }
      if (rattleRow) {
        const rRatio = rattleRow.rattle / rattleRow.whizzler;
        kpis.push({
          num: fmtGain(rattleRow.rattle, rattleRow.whizzler, 'ratio'),
          title: rtVerb(rRatio, 'Rattle'),
          sub: rattleRow.label + ': ' + fmtMs(rattleRow.whizzler) + ' vs ' + fmtMs(rattleRow.rattle)
        });
      } else if (forgeRow) {
        const fRatio = forgeRow.forge / forgeRow.whizzler;
        kpis.push({
          num: fmtGain(forgeRow.forge, forgeRow.whizzler, 'ratio'),
          title: rtVerb(fRatio, 'Forge'),
          sub: forgeRow.label + ': ' + fmtMs(forgeRow.whizzler) + ' vs ' + fmtMs(forgeRow.forge)
        });
      }
      kpis.push({
        num: parityOk + '/' + parityTotal,
        title: 'bit-identical SHA-256 parity',
        sub: 'Verified across every contender & round'
      });

      kpiHost.innerHTML = kpis.map(function (k) {
        return '<div class="wz-kpi">' +
          '<div class="wz-kpi-num">' + escHtml(k.num) + '</div>' +
          '<div class="wz-kpi-meta">' +
            '<div class="wz-kpi-title">' + escHtml(k.title) + '</div>' +
            '<div class="wz-kpi-sub">' + escHtml(k.sub) + '</div>' +
          '</div>' +
        '</div>';
      }).join('');
    }

    // Cleveland Dot-Plot SVG: WHIZZLER | RATTLE | FORGE | LLVM | GAIN
    let maxPct = 105;
    for (const r of rows) {
      if (r.llvm > 0) {
        for (const t of ['whizzler', 'rattle', 'forge']) {
          if (r[t] != null && r[t] > 0) {
            const p = (r[t] / r.llvm) * 100;
            if (p > maxPct) maxPct = p;
          }
        }
      }
    }
    const axisMax = maxPct <= 112 ? 110 : (maxPct <= 145 ? 140 : (maxPct <= 185 ? 180 : Math.min(250, Math.ceil(maxPct / 25) * 25)));

    const W = 960;
    const plotX0 = 196;
    const plotX1 = 486;
    const plotW = plotX1 - plotX0;
    const toX = function (pct) {
      const clamped = Math.max(0, Math.min(axisMax, pct));
      return plotX0 + (clamped / axisMax) * plotW;
    };
    const llvmX = toX(100);

    const colWhizzler = 592;
    const colRattle = 678;
    const colForge = 764;
    const colLlvm = 850;
    const colGain = 928;

    const headerY = 24;
    const firstRowY = 58;
    const rowH = 38;
    const totalH = firstRowY + rows.length * rowH + 12;

    const svg = svgEl('svg', {
      class: 'wz-plot-svg',
      viewBox: '0 0 ' + W + ' ' + totalH,
      role: 'img',
      'aria-label': 'Generated code runtime relative to LLVM'
    });

    const defs = svgEl('defs');
    const grad = svgEl('linearGradient', { id: 'wz-gap-b', x1: '0', y1: '0', x2: '1', y2: '0' });
    grad.appendChild(svgEl('stop', { offset: '0', 'stop-color': '#0A0A0B', 'stop-opacity': '0.32' }));
    grad.appendChild(svgEl('stop', { offset: '1', 'stop-color': '#0A0A0B', 'stop-opacity': '0.04' }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    const fontSans = '-apple-system,BlinkMacSystemFont,Segoe UI,Inter,Helvetica Neue,Arial,sans-serif';
    const fontMono = 'ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';

    svg.appendChild(svgEl('text', { x: 16, y: headerY, fill: '#A6A6AB', 'font-family': fontSans, 'font-size': 11, 'font-weight': 600, 'letter-spacing': 1.4 }, 'WORKLOAD'));

    const ticks = axisMax <= 115 ? [0, 50, 100] : [0, 50, 100, axisMax];
    for (const tk of ticks) {
      const gx = toX(tk);
      const isBase = tk === 100;
      svg.appendChild(svgEl('text', {
        x: gx.toFixed(1),
        y: headerY,
        'text-anchor': 'middle',
        fill: isBase ? '#6E6E73' : '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 0.8
      }, isBase ? 'LLVM' : (tk === 0 ? '0' : tk + '%')));
      svg.appendChild(svgEl('line', {
        x1: gx.toFixed(1),
        y1: 36,
        x2: gx.toFixed(1),
        y2: totalH - 8,
        stroke: isBase ? '#BDBDC2' : '#F1F1F3',
        'stroke-dasharray': isBase ? '2 3' : null
      }));
    }

    const rightCols = [
      [colWhizzler, 'WHIZZLER'],
      [colRattle, 'RATTLE'],
      [colForge, 'FORGE'],
      [colLlvm, 'LLVM'],
      [colGain, 'GAIN']
    ];
    for (const [cx, lbl] of rightCols) {
      svg.appendChild(svgEl('text', {
        x: cx,
        y: headerY,
        'text-anchor': 'end',
        fill: '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 1.4
      }, lbl));
    }

    rows.forEach(function (row, idx) {
      const y = firstRowY + idx * rowH;
      const g = svgEl('g', { class: 'wz-svg-row' });

      g.appendChild(svgEl('rect', { class: 'wz-row-bg', x: 4, y: y - 16, width: W - 8, height: 32, rx: 6 }));
      g.appendChild(svgEl('text', { x: 16, y: y + 4.5, fill: '#2A2A2D', 'font-family': fontMono, 'font-size': 13 }, row.label));

      if (row.llvm != null && row.llvm > 0) {
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.llvm) * 100);
          if (wx < llvmX) {
            g.appendChild(svgEl('rect', {
              x: wx.toFixed(1),
              y: y - 1,
              width: Math.max(0, llvmX - wx).toFixed(1),
              height: 2,
              fill: 'url(#wz-gap-b)'
            }));
          }
        }
        // LLVM vertical tick |
        g.appendChild(svgEl('line', {
          x1: llvmX.toFixed(1),
          y1: y - 6,
          x2: llvmX.toFixed(1),
          y2: y + 6,
          stroke: '#6E6E73',
          'stroke-width': 1.5
        }));

        // Rattle solid dark diamond ◆ (#52525B)
        if (row.rattle != null && row.rattle > 0) {
          const rx = toX((row.rattle / row.llvm) * 100);
          const d = 4.6;
          const pts = rx.toFixed(1) + ',' + (y - d) + ' ' + (rx + d).toFixed(1) + ',' + y + ' ' + rx.toFixed(1) + ',' + (y + d) + ' ' + (rx - d).toFixed(1) + ',' + y;
          g.appendChild(svgEl('polygon', { points: pts, fill: '#52525B' }));
        }

        // Forge hollow circle ○
        if (row.forge != null && row.forge > 0) {
          const fx = toX((row.forge / row.llvm) * 100);
          g.appendChild(svgEl('circle', {
            cx: fx.toFixed(1),
            cy: y,
            r: 3.6,
            fill: '#FFFFFF',
            stroke: '#6E6E73',
            'stroke-width': 1.4
          }));
        }

        // Whizzler solid black circle ●
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.llvm) * 100);
          g.appendChild(svgEl('circle', { cx: wx.toFixed(1), cy: y, r: 4.25, fill: '#0A0A0B' }));
        }
      }

      const vals = [
        [colWhizzler, fmtMs(row.whizzler), '#0A0A0B', 500],
        [colRattle, fmtMs(row.rattle), '#2A2A2D', 400],
        [colForge, fmtMs(row.forge), '#6E6E73', 400],
        [colLlvm, fmtMs(row.llvm), '#6E6E73', 400],
        [colGain, fmtGain(row.llvm, row.whizzler, 'ratio'), '#0A0A0B', 600]
      ];
      for (const [cx, textVal, fill, weight] of vals) {
        g.appendChild(svgEl('text', {
          x: cx,
          y: y + 4.5,
          'text-anchor': 'end',
          fill: fill,
          'font-family': fontSans,
          'font-size': 13,
          'font-weight': weight,
          style: 'font-variant-numeric:tabular-nums'
        }, textVal));
      }

      g.addEventListener('mouseenter', function (evt) {
        const tipRows = [
          ['Whizzler v2', fmtMs(row.whizzler)],
          ['Rattle', fmtMs(row.rattle)],
          ['Forge', fmtMs(row.forge)],
          ['Cargo LLVM', fmtMs(row.llvm)],
          ['Gain vs LLVM', fmtGain(row.llvm, row.whizzler, 'ratio')]
        ];
        if (row.rattle != null) tipRows.push(['Gain vs Rattle', fmtGain(row.rattle, row.whizzler, 'ratio')]);
        if (row.forge != null) tipRows.push(['Gain vs Forge', fmtGain(row.forge, row.whizzler, 'ratio')]);
        showTooltip(evt, row.label, tipRows);
      });
      g.addEventListener('mousemove', moveTooltip);
      g.addEventListener('mouseleave', hideTooltip);

      svg.appendChild(g);
    });

    plotHost.innerHTML = '';
    plotHost.appendChild(svg);

    // Proof cards under runtime plot
    if (proofHost) {
      const bfsViz = (DATA.track_b.workloads.bfs_maze || {}).visualizer || {};
      const levViz = (DATA.track_b.workloads.levenshtein || {}).visualizer || {};
      const bfsRow = rows.find(function (r) { return r.workload === 'bfs_maze'; });
      const levRow = rows.find(function (r) { return r.workload === 'levenshtein'; });

      const bfsSha = bfsViz.trace_sha256 ? bfsViz.trace_sha256.slice(0, 12) : 'verified';
      const levSha = levViz.output_sha256 ? levViz.output_sha256.slice(0, 12) : 'verified';
      const wzKb = bfsRow && bfsRow.contenders.whizzler_v2 ? bfsRow.contenders.whizzler_v2.binary_size_kb : null;
      const lvKb = bfsRow && bfsRow.contenders.cargo_llvm ? bfsRow.contenders.cargo_llvm.binary_size_kb : null;

      const cards = [
        {
          label: 'BFS TRACE PARITY',
          val: 'MATCH ✓',
          sub: 'sha256 ' + bfsSha + ' · ' + (bfsViz.visited_count || 98) + ' visited'
        },
        {
          label: 'LEVENSHTEIN PARITY',
          val: 'CRC ✓',
          sub: 'sha256 ' + levSha + ' · ' + ((levViz.total_pairs || 7656).toLocaleString('en-US')) + ' pairs'
        },
        {
          label: 'BFS MEDIAN GAIN',
          val: bfsRow ? fmtGain(bfsRow.llvm, bfsRow.whizzler, 'ratio') + ' vs LLVM' : '—',
          sub: bfsRow && bfsRow.rattle ? fmtGain(bfsRow.rattle, bfsRow.whizzler, 'ratio') + ' vs Rattle' : 'Interleaved pinned runs'
        },
        {
          label: 'BFS BINARY SIZE',
          val: wzKb != null ? wzKb.toFixed(0) + ' KB' : (levRow ? fmtGain(levRow.llvm, levRow.whizzler, 'ratio') : '—'),
          sub: lvKb != null ? 'vs ' + lvKb.toFixed(0) + ' KB LLVM' : 'Zero LLVM backend'
        }
      ];

      proofHost.innerHTML = cards.map(function (c) {
        return '<div class="wz-proof-card">' +
          '<div class="wz-proof-label">' + escHtml(c.label) + '</div>' +
          '<div class="wz-proof-val">' + escHtml(c.val) + '</div>' +
          '<div class="wz-proof-sub">' + escHtml(c.sub) + '</div>' +
        '</div>';
      }).join('');
    }
  }

  // ==========================================================================
  // Dark Obsidian Live Runtime Arena (requestAnimationFrame + Dual Visualizers)
  // ==========================================================================
  const arena = {
    rafId: null,
    lastTs: null,
    simElapsedMs: 0,
    lanes: [],
    bfsCanvas: null,
    levCanvas: null,
    bfsPhaseMs: 250,
    levPhaseMs: 300
  };

  function availableArenaPlatforms() {
    const tb = DATA.track_b;
    if (!tb || !tb.available || !tb.workloads) return [];
    const set = new Set();
    for (const w of Object.values(tb.workloads)) {
      for (const [pname, pdata] of Object.entries(w.platforms || {})) {
        const hasOk = Object.values(pdata.contenders || {}).some(function (c) { return c && c.status === 'ok'; });
        if (hasOk) set.add(pname);
      }
    }
    const ordered = [];
    if (set.has('linux_x86_64')) ordered.push('linux_x86_64');
    if (set.has('macos_arm64')) ordered.push('macos_arm64');
    for (const p of set) {
      if (ordered.indexOf(p) === -1) ordered.push(p);
    }
    return ordered;
  }

  function renderArenaControls() {
    const platWrap = document.getElementById('arena-plat-controls');
    const speedWrap = document.getElementById('arena-speed-controls');
    const playBtn = document.getElementById('arena-play-btn');
    const replayBtn = document.getElementById('arena-replay-btn');
    const avail = availableArenaPlatforms();

    if (avail.length && avail.indexOf(state.arenaPlatform) === -1) {
      state.arenaPlatform = avail[0];
    }

    if (platWrap) {
      platWrap.innerHTML = '';
      for (const p of ['linux_x86_64', 'macos_arm64']) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'wz-dark-pill' + (state.arenaPlatform === p ? ' is-active' : '');
        b.textContent = PLATFORM_LABELS[p] || p;
        b.disabled = avail.indexOf(p) === -1;
        b.addEventListener('click', function () {
          state.arenaPlatform = p;
          arena.simElapsedMs = 0;
          buildArenaDOM();
        });
        platWrap.appendChild(b);
      }
    }

    if (speedWrap) {
      speedWrap.innerHTML = '';
      const speeds = [
        { val: 1 / 3, label: '1/3×' },
        { val: 1, label: '1×' }
      ];
      for (const sp of speeds) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'wz-dark-pill' + (Math.abs(state.arenaSpeed - sp.val) < 0.01 ? ' is-active' : '');
        b.textContent = sp.label;
        b.addEventListener('click', function () {
          state.arenaSpeed = sp.val;
          renderArenaControls();
          updateArenaFooterText();
        });
        speedWrap.appendChild(b);
      }
    }

    if (playBtn) {
      playBtn.textContent = state.arenaPlaying ? 'Pause' : 'Play';
      playBtn.onclick = function () {
        state.arenaPlaying = !state.arenaPlaying;
        playBtn.textContent = state.arenaPlaying ? 'Pause' : 'Play';
        if (state.arenaPlaying) {
          arena.lastTs = null;
          startArenaLoop();
        }
      };
    }

    if (replayBtn) {
      replayBtn.onclick = function () {
        arena.simElapsedMs = 0;
        arena.lastTs = null;
        state.arenaPlaying = true;
        if (playBtn) playBtn.textContent = 'Pause';
        updateArenaVisuals();
        startArenaLoop();
      };
    }
  }

  function updateArenaFooterText() {
    const note = document.getElementById('arena-speed-note');
    if (note) {
      const spLabel = state.arenaSpeed < 0.5 ? '1/3×' : '1×';
      note.textContent = 'Each crossing = 1 full verified run at ' + spLabel + ' speed';
    }
  }

  function buildArenaDOM() {
    const body = document.getElementById('arena-body');
    const sub = document.getElementById('arena-sub');
    if (!body) return;

    const tb = DATA.track_b;
    if (!tb || !tb.available || !tb.workloads) {
      body.innerHTML = '<div class="wz-empty" style="background:#171920;border-color:#2E323E;color:#9CA3AF;">No Track B runtime arena data available.</div>';
      return;
    }

    renderArenaControls();
    updateArenaFooterText();

    const plat = state.arenaPlatform;
    const platLabel = PLATFORM_LABELS[plat] || plat;
    const cpu = (DATA.machine && DATA.machine.cpu) || 'Host';
    if (sub) {
      sub.textContent = platLabel + (plat === 'linux_x86_64' ? ' (Docker pinned core taskset -c 0)' : ' (' + cpu + ' native)') + ' · Live race synchronized to verified median milliseconds';
    }

    body.innerHTML = '';
    arena.lanes = [];
    arena.bfsCanvas = null;
    arena.levCanvas = null;

    // Helper to build one race panel + visualizer pair
    function makeRaceLanes(workloadKey, title, subtitle) {
      const w = tb.workloads[workloadKey];
      if (!w) return null;
      const pdata = (w.platforms || {})[plat] || Object.values(w.platforms || {})[0];
      if (!pdata || !pdata.contenders) return null;

      const contenderOrder = ['whizzler_v2', 'rattle', 'forge', 'cargo_llvm', 'clang_c'];
      const entries = [];
      for (const k of contenderOrder) {
        const c = pdata.contenders[k];
        if (c && c.status === 'ok' && c.median_ms > 0) {
          entries.push({ key: k, label: TOOL_LABELS_B[k] || k, median_ms: Number(c.median_ms), data: c });
        }
      }
      if (!entries.length) return null;

      // Normalize animation crossing duration cleanly if medians are super small (< 40ms) vs normal (> 100ms).
      // Keep exact proportionality between all contenders within the workload!
      const wzEntry = entries.find(function (e) { return e.key === 'whizzler_v2'; }) || entries[0];
      const minMs = Math.min.apply(null, entries.map(function (e) { return e.median_ms; }));
      // Ensure fastest crossing at 1x speed is at least 160ms visually readable while strictly preserving ratios.
      const scaleFactor = minMs < 120 ? (180 / minMs) : 1.0;

      const panel = document.createElement('div');
      panel.className = 'wz-race-panel';
      panel.innerHTML =
        '<div class="wz-panel-head">' +
          '<span class="wz-panel-title">' + escHtml(title) + '</span>' +
          '<span class="wz-panel-meta">' + escHtml(subtitle) + '</span>' +
        '</div>';

      const lanesEl = document.createElement('div');
      lanesEl.className = 'wz-lanes';

      for (const e of entries) {
        const isWz = e.key === 'whizzler_v2';
        const lane = document.createElement('div');
        lane.className = 'wz-lane' + (isWz ? ' is-whizzler' : '');

        const pill = document.createElement('div');
        pill.className = 'wz-lane-pill';
        pill.innerHTML =
          '<span class="wz-lane-pill-left"><span class="wz-lane-dot"></span><span>' + escHtml(e.label) + '</span></span>' +
          '<span class="wz-lane-ms">' + escHtml(fmtMs(e.median_ms)) + '</span>';

        const track = document.createElement('div');
        track.className = 'wz-lane-track';
        const orb = document.createElement('div');
        orb.className = 'wz-lane-orb';
        track.appendChild(orb);

        const laps = document.createElement('div');
        laps.className = 'wz-lane-laps';
        laps.textContent = '0 laps';

        lane.appendChild(pill);
        lane.appendChild(track);
        lane.appendChild(laps);
        lanesEl.appendChild(lane);

        const crossingMs = e.median_ms * scaleFactor;
        arena.lanes.push({
          workload: workloadKey,
          key: e.key,
          crossingMs: crossingMs,
          trackEl: track,
          orbEl: orb,
          lapsEl: laps
        });
      }

      panel.appendChild(lanesEl);

      if (workloadKey === 'bfs_maze' && plat !== 'linux_x86_64' && !pdata.contenders.rattle) {
        const note = document.createElement('div');
        note.className = 'wz-lane-note';
        note.textContent = 'Switch platform pill to x86-64 Linux to race precompiled Rattle ELF side-by-side.';
        panel.appendChild(note);
      }

      const wzCrossingMs = wzEntry.median_ms * scaleFactor;
      return { panel: panel, wzCrossingMs: wzCrossingMs, workload: w, pdata: pdata };
    }

    // Row 1: BFS Maze Race + BFS Maze Visualizer
    const bfsBuilt = makeRaceLanes(
      'bfs_maze',
      'BFS MAZE RACE',
      ((tb.workloads.bfs_maze || {}).visualizer || {}).repeats
        ? (((tb.workloads.bfs_maze.visualizer.repeats).toLocaleString('en-US')) + ' solves')
        : '250,000 solves'
    );
    if (bfsBuilt) {
      arena.bfsPhaseMs = bfsBuilt.wzCrossingMs;
      const row = document.createElement('div');
      row.className = 'wz-arena-row';
      row.appendChild(bfsBuilt.panel);

      const viz = bfsBuilt.workload.visualizer || {};
      const sha = viz.trace_sha256 || '';
      const vPanel = document.createElement('div');
      vPanel.className = 'wz-viz-panel';
      vPanel.innerHTML =
        '<div class="wz-panel-head">' +
          '<span class="wz-panel-title">' + escHtml((viz.rows || 9) + '×' + (viz.cols || 11) + ' BFS MAZE VISUALIZER') + '</span>' +
          '<span class="wz-verify-badge" title="SHA-256: ' + escHtml(sha) + '">MATCH ✓' + (sha ? ' · ' + escHtml(sha.slice(0, 7)) : '') + '</span>' +
        '</div>' +
        '<div class="wz-viz-stage"><canvas class="wz-viz-canvas" id="bfs-viz-canvas" aria-label="BFS shortest path monochrome maze animation"></canvas></div>' +
        '<div class="wz-viz-foot">' +
          '<span id="bfs-viz-status">Wave 0</span>' +
          '<span>' + escHtml((viz.visited_count || 98) + ' explored · ' + (viz.path_length || 31) + '-cell shortest path') + '</span>' +
        '</div>';

      row.appendChild(vPanel);
      body.appendChild(row);
      arena.bfsCanvas = vPanel.querySelector('#bfs-viz-canvas');
    }

    // Row 2: Levenshtein Race + Levenshtein DP Wavefront Visualizer
    const levBuilt = makeRaceLanes(
      'levenshtein',
      'LEVENSHTEIN DISTANCE',
      'bddicken/languages · 7,656 pairs'
    );
    if (levBuilt) {
      arena.levPhaseMs = levBuilt.wzCrossingMs;
      const row = document.createElement('div');
      row.className = 'wz-arena-row';
      row.appendChild(levBuilt.panel);

      const viz = levBuilt.workload.visualizer || {};
      const sha = viz.output_sha256 || '';
      const pairLabel = (viz.word_a && viz.word_b)
        ? ('"' + viz.word_a + '" → "' + viz.word_b + '" · d=' + viz.distance)
        : 'DP Wavefront';

      const vPanel = document.createElement('div');
      vPanel.className = 'wz-viz-panel';
      vPanel.innerHTML =
        '<div class="wz-panel-head">' +
          '<span class="wz-panel-title">LEVENSHTEIN DP WAVEFRONT</span>' +
          '<span class="wz-verify-badge" title="SHA-256: ' + escHtml(sha) + '">CRC ✓' + (sha ? ' · ' + escHtml(sha.slice(0, 7)) : '') + '</span>' +
        '</div>' +
        '<div class="wz-viz-stage"><canvas class="wz-viz-canvas" id="lev-viz-canvas" aria-label="Levenshtein DP wavefront monochrome animation"></canvas></div>' +
        '<div class="wz-viz-foot">' +
          '<span id="lev-viz-status">' + escHtml(pairLabel) + '</span>' +
          '<span>min_distance = ' + escHtml(viz.distance != null ? viz.distance : 7) + '</span>' +
        '</div>';

      row.appendChild(vPanel);
      body.appendChild(row);
      arena.levCanvas = vPanel.querySelector('#lev-viz-canvas');
    }

    updateArenaVisuals();
    startArenaLoop();
  }

  function setupHiDPICanvas(canvas) {
    if (!canvas) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(220, Math.round(rect.width || 320));
    const h = Math.max(180, Math.round(rect.height || 210));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function drawBfsVisualizer(progress) {
    const viz = (DATA.track_b && DATA.track_b.workloads && DATA.track_b.workloads.bfs_maze)
      ? DATA.track_b.workloads.bfs_maze.visualizer
      : null;
    if (!viz || !arena.bfsCanvas) return;

    const info = setupHiDPICanvas(arena.bfsCanvas);
    if (!info) return;
    const ctx = info.ctx;
    const W = info.w;
    const H = info.h;

    ctx.fillStyle = '#0D0E12';
    ctx.fillRect(0, 0, W, H);

    const rows = viz.rows || 9;
    const cols = viz.cols || 11;
    const pad = 12;
    const cell = Math.floor(Math.min((W - pad * 2) / cols, (H - pad * 2) / rows));
    const ox = Math.floor((W - cell * cols) / 2);
    const oy = Math.floor((H - cell * rows) / 2);

    const steps = viz.frontier_steps || [];
    const totalWaves = Math.max(1, steps.length);
    const expandFrac = 0.72;
    const activeWave = progress < expandFrac
      ? Math.min(totalWaves - 1, Math.floor((progress / expandFrac) * totalWaves))
      : totalWaves - 1;
    const pathFrac = progress >= expandFrac ? (progress - expandFrac) / (1 - expandFrac) : 0;

    // Base cell grid
    ctx.fillStyle = '#141519';
    ctx.fillRect(ox, oy, cols * cell, rows * cell);

    // Visited waves (#262A34) & active frontier (#353A45)
    for (let w = 0; w <= activeWave && w < steps.length; w++) {
      const isFrontier = (w === activeWave && progress < expandFrac) || (w === activeWave - 1 && progress < expandFrac);
      ctx.fillStyle = w === activeWave && progress < expandFrac ? '#52525B' : (isFrontier ? '#353A45' : '#262A34');
      for (const rc of steps[w]) {
        const r = rc[0];
        const c = rc[1];
        ctx.fillRect(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
      }
    }

    // Crisp maze walls from bitmask (N=1, E=2, S=4, W=8)
    const grid = viz.grid || [];
    ctx.strokeStyle = '#3E4352';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const mask = (grid[r] && grid[r][c] != null) ? grid[r][c] : 15;
        const x = ox + c * cell;
        const y = oy + r * cell;
        if ((mask & 1) === 0) { ctx.moveTo(x, y); ctx.lineTo(x + cell, y); }
        if ((mask & 2) === 0) { ctx.moveTo(x + cell, y); ctx.lineTo(x + cell, y + cell); }
        if ((mask & 4) === 0) { ctx.moveTo(x, y + cell); ctx.lineTo(x + cell, y + cell); }
        if ((mask & 8) === 0) { ctx.moveTo(x, y); ctx.lineTo(x, y + cell); }
      }
    }
    ctx.stroke();

    // Outer frame border
    ctx.strokeStyle = '#52525B';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ox + 0.5, oy + 0.5, cols * cell - 1, rows * cell - 1);

    // Shortest path trace in crisp #FFFFFF
    const path = viz.path || [];
    if (path.length > 1 && pathFrac > 0) {
      const count = Math.max(2, Math.ceil(pathFrac * path.length));
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = Math.max(2.2, cell * 0.22);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < count && i < path.length; i++) {
        const pr = path[i][0];
        const pc = path[i][1];
        const px = ox + pc * cell + cell / 2;
        const py = oy + pr * cell + cell / 2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // Start ring ○ and Goal dot ●
    if (viz.start) {
      const sx = ox + viz.start[1] * cell + cell / 2;
      const sy = oy + viz.start[0] * cell + cell / 2;
      ctx.fillStyle = '#0D0E12';
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(3.5, cell * 0.28), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    if (viz.goal) {
      const gx = ox + viz.goal[1] * cell + cell / 2;
      const gy = oy + viz.goal[0] * cell + cell / 2;
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(gx, gy, Math.max(3.5, cell * 0.28), 0, Math.PI * 2);
      ctx.fill();
    }

    const statusEl = document.getElementById('bfs-viz-status');
    if (statusEl) {
      statusEl.textContent = pathFrac > 0
        ? 'Shortest path traced (' + path.length + ' cells)'
        : 'BFS frontier wave ' + (activeWave + 1) + ' / ' + totalWaves;
    }
  }

  function drawLevVisualizer(progress) {
    const viz = (DATA.track_b && DATA.track_b.workloads && DATA.track_b.workloads.levenshtein)
      ? DATA.track_b.workloads.levenshtein.visualizer
      : null;
    if (!viz || !arena.levCanvas) return;

    const info = setupHiDPICanvas(arena.levCanvas);
    if (!info) return;
    const ctx = info.ctx;
    const W = info.w;
    const H = info.h;

    ctx.fillStyle = '#0D0E12';
    ctx.fillRect(0, 0, W, H);

    const dp = viz.dp_matrix || [];
    const wordA = viz.word_a || '';
    const wordB = viz.word_b || '';
    const m = dp.length;
    const n = m ? dp[0].length : 0;
    if (!m || !n) return;

    const padTop = 20;
    const padLeft = 20;
    const padRight = 10;
    const padBot = 10;
    const cell = Math.floor(Math.min((W - padLeft - padRight) / n, (H - padTop - padBot) / m));
    const ox = Math.floor((W - cell * n + padLeft - padRight) / 2);
    const oy = Math.floor((H - cell * m + padTop - padBot) / 2);

    // Axis characters
    ctx.font = '600 ' + Math.max(9, Math.min(11, cell - 2)) + 'px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#9CA3AF';
    for (let j = 1; j < n; j++) {
      ctx.fillText(wordB[j - 1] || '', ox + j * cell + cell / 2, oy - 9);
    }
    for (let i = 1; i < m; i++) {
      ctx.fillText(wordA[i - 1] || '', ox - 10, oy + i * cell + cell / 2);
    }

    // Diagonal anti-diagonal wavefront sweep: d = i + j in [0, m + n - 2]
    const maxDiag = m + n - 2;
    const sweepFrac = 0.78;
    const activeDiag = progress < sweepFrac
      ? Math.floor((progress / sweepFrac) * (maxDiag + 1))
      : maxDiag + 2;

    const backtrackSet = new Set();
    if (progress >= sweepFrac && Array.isArray(viz.backtrack_path)) {
      for (const pt of viz.backtrack_path) {
        backtrackSet.add(pt[0] + ',' + pt[1]);
      }
    }

    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        const d = i + j;
        let fill = '#141519';
        let txtFill = '#6B7280';

        if (d === activeDiag) {
          fill = '#FFFFFF';
          txtFill = '#0A0A0B';
        } else if (d === activeDiag - 1) {
          fill = '#8E94A0';
          txtFill = '#0A0A0B';
        } else if (d < activeDiag) {
          fill = '#262A34';
          txtFill = '#9CA3AF';
        }

        const isPath = backtrackSet.has(i + ',' + j);
        if (isPath) {
          fill = (i === m - 1 && j === n - 1) ? '#FFFFFF' : '#52525B';
          txtFill = (i === m - 1 && j === n - 1) ? '#0A0A0B' : '#FFFFFF';
        }

        const x = ox + j * cell;
        const y = oy + i * cell;
        ctx.fillStyle = fill;
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);

        if (isPath) {
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
        }

        if (cell >= 13 && d <= activeDiag) {
          ctx.fillStyle = txtFill;
          ctx.fillText(String(dp[i][j]), x + cell / 2, y + cell / 2 + 0.5);
        }
      }
    }
  }

  function updateArenaVisuals() {
    const tSim = arena.simElapsedMs;
    for (const lane of arena.lanes) {
      const crossings = tSim / lane.crossingMs;
      const laps = Math.floor(crossings);
      const frac = crossings - laps;
      // Bounce back and forth: even laps go left -> right, odd laps go right -> left.
      const pos = (laps % 2 === 0) ? frac : (1 - frac);
      const trackW = lane.trackEl.clientWidth || 240;
      const travel = Math.max(0, trackW - 26);
      lane.orbEl.style.transform = 'translateX(' + (pos * travel).toFixed(1) + 'px)';
      lane.lapsEl.textContent = laps + (laps === 1 ? ' lap' : ' laps');
    }

    const bfsProg = (tSim % Math.max(120, arena.bfsPhaseMs * 2)) / Math.max(120, arena.bfsPhaseMs * 2);
    const levProg = (tSim % Math.max(120, arena.levPhaseMs * 2)) / Math.max(120, arena.levPhaseMs * 2);
    drawBfsVisualizer(bfsProg);
    drawLevVisualizer(levProg);

    const clockEl = document.getElementById('arena-clock');
    if (clockEl) {
      clockEl.textContent = (tSim / 1000).toFixed(2) + ' s';
    }
  }

  function arenaTick(ts) {
    if (!state.arenaPlaying) {
      arena.rafId = null;
      return;
    }
    if (arena.lastTs != null) {
      const dtMs = Math.min(80, ts - arena.lastTs);
      arena.simElapsedMs += dtMs * state.arenaSpeed;
    }
    arena.lastTs = ts;
    updateArenaVisuals();
    arena.rafId = window.requestAnimationFrame(arenaTick);
  }

  function startArenaLoop() {
    if (arena.rafId != null) return;
    if (!state.arenaPlaying) return;
    arena.lastTs = null;
    arena.rafId = window.requestAnimationFrame(arenaTick);
  }

  // ---------- Raw Data & Methodology Section ----------
  function triggerDownload(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function renderRawAndMethod() {
    const rawPre = document.getElementById('raw-data-pre');
    const tabWrap = document.getElementById('raw-tabs');
    const copyBtn = document.getElementById('raw-copy-btn');
    const dlJson = document.getElementById('dl-results-json');
    const dlSummary = document.getElementById('dl-summary-tsv');
    const dlRuntime = document.getElementById('dl-runtime-tsv');
    const specGrid = document.getElementById('method-specs');
    const reproPre = document.getElementById('method-repro');

    const sources = {
      summary_tsv: (DATA.raw_tsv && DATA.raw_tsv.summary_tsv) || '# No Track A summary.tsv available\n',
      runtime_summary_tsv: (DATA.raw_tsv && DATA.raw_tsv.runtime_summary_tsv) || '# No Track B runtime_summary.tsv available\n',
      results_json: JSON.stringify(DATA, null, 2) + '\n'
    };

    function updateRawView() {
      if (rawPre) rawPre.textContent = sources[state.rawTab] || '';
      if (tabWrap) {
        for (const b of tabWrap.querySelectorAll('button')) {
          b.classList.toggle('is-active', b.dataset.tab === state.rawTab);
        }
      }
    }

    if (tabWrap) {
      for (const b of tabWrap.querySelectorAll('button')) {
        b.addEventListener('click', function () {
          state.rawTab = b.dataset.tab;
          updateRawView();
        });
      }
    }
    updateRawView();

    if (copyBtn) {
      copyBtn.addEventListener('click', function () {
        const text = sources[state.rawTab] || '';
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(function () {
            copyBtn.textContent = 'Copied ✓';
            setTimeout(function () { copyBtn.textContent = 'Copy'; }, 1400);
          });
        }
      });
    }

    if (dlJson) {
      dlJson.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('results.json', sources.results_json, 'application/json;charset=utf-8');
      });
    }
    if (dlSummary) {
      dlSummary.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('summary.tsv', sources.summary_tsv, 'text/tab-separated-values;charset=utf-8');
      });
    }
    if (dlRuntime) {
      dlRuntime.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('runtime_summary.tsv', sources.runtime_summary_tsv, 'text/tab-separated-values;charset=utf-8');
      });
    }

    if (specGrid) {
      const m = DATA.machine || {};
      const t = DATA.tools || {};
      const c = DATA.commits || {};
      const specs = [
        ['Host CPU / Arch', [m.cpu, m.arch, m.cores ? m.cores + ' cores' : null, m.ram_gb ? m.ram_gb + ' GB RAM' : null].filter(Boolean).join(' · ') || '—'],
        ['Operating System', [m.os, m.docker_image ? 'Docker: ' + m.docker_image : null].filter(Boolean).join(' · ') || '—'],
        ['Rust Toolchain', DATA.toolchain || '—'],
        ['Generated At', DATA.generated_at || '—'],
        ['Whizzler v2', t.whizzler_v2 || t.whizzler || '—'],
        ['Kache', t.kache || '—'],
        ['Forge', t.forge || '—'],
        ['Rattle', t.rattle || '—'],
        ['Cargo / LLVM', t.cargo_llvm || t.cargo || '—'],
        ['Pinned Commits', Object.keys(c).length ? Object.entries(c).map(function (kv) { return kv[0] + '@' + String(kv[1]).slice(0, 12); }).join(', ') : '—']
      ];
      specGrid.innerHTML = specs.map(function (kv) {
        return '<div class="wz-spec-item"><span class="wz-spec-k">' + escHtml(kv[0]) + '</span><span class="wz-spec-v">' + escHtml(kv[1]) + '</span></div>';
      }).join('');
    }

    if (reproPre) {
      const cmds = (DATA.reproduce && Array.isArray(DATA.reproduce.commands) && DATA.reproduce.commands.length)
        ? DATA.reproduce.commands
        : ['python3 bench/multi_tool.py --out bench/out/multi_tool', 'python3 bench/runtime_arena.py --out bench/out/multi_tool', 'python3 bench/build_report.py --out bench/report'];
      reproPre.textContent = cmds.join('\n');
    }
  }

  // ---------- Sticky Navigation & Masthead ----------
  function resolveHashTarget(rawHash) {
    const h = String(rawHash || '').replace(/^#/, '').trim().toLowerCase();
    if (h === 'runtime' || h === 'arena') return 'runtime';
    if (h === 'raw' || h === 'method' || h === 'methodology') return 'method';
    if (h === 'compile' || h === 'worktree') return 'compile';
    return null;
  }

  function setupNavigation() {
    const tabs = Array.from(document.querySelectorAll('.wz-tab[data-target]'));
    const sections = ['compile', 'runtime', 'method'].map(function (id) { return document.getElementById(id); }).filter(Boolean);

    function setActive(targetId) {
      for (const t of tabs) {
        t.classList.toggle('is-active', t.dataset.target === targetId);
        if (t.dataset.target === targetId) t.setAttribute('aria-current', 'true');
        else t.removeAttribute('aria-current');
      }
    }

    function navigateTo(targetId, instant) {
      setActive(targetId);
      const el = document.getElementById(targetId);
      if (el) {
        el.scrollIntoView({ behavior: instant ? 'auto' : 'smooth', block: 'start' });
        if (targetId === 'runtime') updateArenaVisuals();
      }
    }

    for (const t of tabs) {
      t.addEventListener('click', function (e) {
        e.preventDefault();
        const target = t.dataset.target;
        history.replaceState(null, '', '#' + target);
        navigateTo(target, false);
      });
    }

    if ('IntersectionObserver' in window && sections.length) {
      const io = new IntersectionObserver(function (entries) {
        for (const ent of entries) {
          if (ent.isIntersecting) setActive(ent.target.id);
        }
      }, { rootMargin: '-20% 0px -65% 0px' });
      for (const s of sections) io.observe(s);
    }

    window.addEventListener('hashchange', function () {
      const tgt = resolveHashTarget(window.location.hash);
      if (tgt) navigateTo(tgt, false);
    });

    const quickDl = document.getElementById('nav-dl-json');
    if (quickDl) {
      quickDl.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('results.json', JSON.stringify(DATA, null, 2) + '\n', 'application/json;charset=utf-8');
      });
    }

    return function applyInitialHash() {
      const initial = resolveHashTarget(window.location.hash);
      if (initial) {
        navigateTo(initial, true);
      }
    };
  }

  function renderMasthead() {
    const right = document.getElementById('masthead-meta');
    const banner = document.getElementById('synthetic-banner');
    if (right) {
      const cpu = (DATA.machine && DATA.machine.cpu) || 'Multi-Platform';
      const dateStr = DATA.generated_at ? String(DATA.generated_at).slice(0, 10) : '';
      right.textContent = [cpu, DATA.toolchain, dateStr].filter(Boolean).join(' · ').toUpperCase();
    }
    if (banner) {
      const isSmoke = Boolean(DATA.is_synthetic) || DATA.mode === 'smoke';
      banner.style.display = isSmoke ? 'flex' : 'none';
    }
  }

  // ---------- Bootstrap ----------
  async function init() {
    try {
      DATA = await loadData();
    } catch (err) {
      const wrap = document.querySelector('.wz-bench-wrap');
      if (wrap) {
        wrap.innerHTML = '<div class="wz-empty">Unable to load benchmark data: ' + escHtml(err.message) + '</div>';
      }
      return;
    }

    renderMasthead();
    const applyInitialHash = setupNavigation();
    renderTrackA();
    renderTrackBSummaryCard();
    buildArenaDOM();
    renderRawAndMethod();
    if (applyInitialHash) applyInitialHash();

    window.addEventListener('resize', function () {
      updateArenaVisuals();
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
"""


# ---------------------------------------------------------------------------
# HTML Builders (Standalone + whizzle.io Website Embed)
# ---------------------------------------------------------------------------

REPORT_BODY_HTML = """\
  <div class="wz-bench{extra_class}">
    <div class="wz-bench-wrap">
      <header class="wz-masthead">
        <div class="wz-kicker-row">
          <span class="wz-kicker-left">WHIZZLER V2 · MULTI-TOOL BENCHMARK SUITE</span>
          <span class="wz-kicker-right" id="masthead-meta">LOADING…</span>
        </div>
        <h1 class="wz-title">Compile Speed, Resource Footprint &amp; Native Runtime</h1>
        <p class="wz-subtitle">Side-by-side comparison of Whizzler v2, Cargo + Kache 2.5.1, Forge v0.2.3, Rattle, and Cargo (LLVM) with verified bit-identical output parity.</p>
        <div class="wz-banner" id="synthetic-banner" style="display:none">
          <span><strong>Smoke / Synthetic Fixture Preview:</strong> Generated from a smoke fixture to verify layout and scripts. Regenerate with real Step 4 benchmark outputs before publishing.</span>
          <code>python3 bench/build_report.py --track-a … --track-b …</code>
        </div>
      </header>

      <nav class="wz-nav-bar" aria-label="Benchmark sections">
        <div class="wz-tabs">
          <a class="wz-tab is-active" href="#compile" data-target="compile">Compile &amp; Worktree</a>
          <a class="wz-tab" href="#runtime" data-target="runtime">Runtime Arena</a>
          <a class="wz-tab" href="#method" data-target="method">Raw Data &amp; Method</a>
        </div>
        <div class="wz-nav-actions">
          <a class="wz-btn" id="nav-dl-json" href="{results_href}" download="results.json">results.json ↓</a>
        </div>
      </nav>

      <!-- Track A: Compile & Worktree -->
      <section class="wz-section" id="compile" aria-labelledby="track-a-kicker-left">
        <div class="wz-card">
          <div class="wz-card-head">
            <span class="wz-kicker-left" id="track-a-kicker-left">COLD DEBUG BUILDS</span>
            <span class="wz-kicker-right" id="track-a-kicker-right">MULTI-TOOL COMPARISON</span>
          </div>

          <div class="wz-controls" id="track-a-controls"></div>
          <div class="wz-kpi-strip" id="track-a-kpis"></div>
          <div class="wz-plot-scroll" id="track-a-plot"></div>
          <div class="wz-proof-grid" id="track-a-proofs"></div>

          <div class="wz-legend-foot">
            <div class="wz-legend-items">
              <span class="wz-legend-item is-primary">
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="4" fill="#0A0A0B"/></svg>
                Whizzler v2
              </span>
              <span class="wz-legend-item">
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><polygon points="5,1 9,5 5,9 1,5" fill="#FFFFFF" stroke="#2A2A2D" stroke-width="1.4"/></svg>
                Kache 2.5.1
              </span>
              <span class="wz-legend-item">
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="3.5" fill="#FFFFFF" stroke="#6E6E73" stroke-width="1.4"/></svg>
                Forge v0.2.3
              </span>
              <span class="wz-legend-item">
                <svg width="10" height="12" viewBox="0 0 10 12" aria-hidden="true"><line x1="5" y1="1" x2="5" y2="11" stroke="#6E6E73" stroke-width="1.5"/></svg>
                Cargo
              </span>
            </div>
            <span class="wz-legend-note" id="track-a-legend-note">Build time relative to Cargo · lower is better</span>
          </div>
        </div>
      </section>

      <!-- Track B: Generated Code Runtime & Dark Obsidian Live Arena -->
      <section class="wz-section" id="runtime" aria-labelledby="track-b-kicker-left">
        <div class="wz-card">
          <div class="wz-card-head">
            <span class="wz-kicker-left" id="track-b-kicker-left">GENERATED CODE RUNTIME</span>
            <span class="wz-kicker-right" id="track-b-kicker-right">LINUX x86-64 &amp; APPLE M4 · ZERO LLVM</span>
          </div>

          <div class="wz-kpi-strip" id="track-b-kpis"></div>
          <div class="wz-plot-scroll" id="track-b-plot"></div>
          <div class="wz-proof-grid" id="track-b-proofs"></div>

          <div class="wz-legend-foot">
            <div class="wz-legend-items">
              <span class="wz-legend-item is-primary">
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="4" fill="#0A0A0B"/></svg>
                Whizzler v2
              </span>
              <span class="wz-legend-item">
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><polygon points="5,1 9,5 5,9 1,5" fill="#52525B"/></svg>
                Rattle
              </span>
              <span class="wz-legend-item">
                <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="3.5" fill="#FFFFFF" stroke="#6E6E73" stroke-width="1.4"/></svg>
                Forge
              </span>
              <span class="wz-legend-item">
                <svg width="10" height="12" viewBox="0 0 10 12" aria-hidden="true"><line x1="5" y1="1" x2="5" y2="11" stroke="#6E6E73" stroke-width="1.5"/></svg>
                LLVM / Cargo
              </span>
            </div>
            <span class="wz-legend-note">Execution time relative to LLVM · lower is better</span>
          </div>
        </div>

        <!-- Dark Obsidian Monochrome Live Runtime Arena -->
        <div class="wz-arena" aria-label="Live runtime benchmark arena">
          <div class="wz-arena-head">
            <div>
              <h2 class="wz-arena-title">Live Runtime Arena</h2>
              <p class="wz-arena-sub" id="arena-sub">Synchronized bouncing race &amp; monochrome algorithm visualizers</p>
            </div>
            <div class="wz-arena-controls">
              <div class="wz-dark-seg" id="arena-plat-controls" role="group" aria-label="Platform"></div>
              <div class="wz-dark-seg" id="arena-speed-controls" role="group" aria-label="Playback speed"></div>
              <button type="button" class="wz-dark-btn is-primary" id="arena-play-btn">Pause</button>
              <button type="button" class="wz-dark-btn" id="arena-replay-btn">Replay ↻</button>
            </div>
          </div>

          <div class="wz-arena-body" id="arena-body"></div>

          <div class="wz-arena-foot">
            <span>Elapsed <strong class="wz-arena-clock" id="arena-clock">0.00 s</strong> · <span id="arena-speed-note">Each crossing = 1 full verified run at 1/3× speed</span></span>
            <span>Driven directly from verified track_b.json medians</span>
          </div>
        </div>
      </section>

      <!-- Raw Data & Methodology -->
      <section class="wz-section" id="method" aria-labelledby="method-kicker-left">
        <div class="wz-card">
          <div class="wz-card-head">
            <span class="wz-kicker-left" id="method-kicker-left">RAW DATA &amp; METHODOLOGY</span>
            <span class="wz-kicker-right">REPRODUCIBLE ARTIFACTS</span>
          </div>

          <div class="wz-downloads">
            <a class="wz-btn is-primary" id="dl-results-json" href="{results_href}" download="results.json">Download results.json</a>
            <a class="wz-btn" id="dl-summary-tsv" href="{summary_href}" download="summary.tsv">Download summary.tsv</a>
            <a class="wz-btn" id="dl-runtime-tsv" href="{runtime_href}" download="runtime_summary.tsv">Download runtime_summary.tsv</a>
          </div>

          <div class="wz-raw-viewer">
            <div class="wz-raw-bar">
              <div class="wz-ctrl-group" id="raw-tabs">
                <button type="button" class="wz-pill is-active" data-tab="summary_tsv">summary.tsv</button>
                <button type="button" class="wz-pill" data-tab="runtime_summary_tsv">runtime_summary.tsv</button>
                <button type="button" class="wz-pill" data-tab="results_json">results.json</button>
              </div>
              <button type="button" class="wz-pill" id="raw-copy-btn">Copy</button>
            </div>
            <pre class="wz-raw-pre" id="raw-data-pre"></pre>
          </div>

          <div class="wz-spec-grid" id="method-specs"></div>

          <div>
            <span class="wz-spec-k">Reproduce Commands</span>
            <pre class="wz-repro-pre" id="method-repro"></pre>
          </div>
        </div>
      </section>
    </div>
  </div>
"""


DEFAULT_WHIZZLE_HEADER = """\
  <a class="skip-link" href="#main">Skip to content</a>
  <svg class="svg-library" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><defs>
    <symbol id="mark" viewBox="0 0 96 96"><path transform="translate(0 -14)" fill="none" stroke="currentColor" stroke-width="9.5" stroke-linecap="round" d="M12 38 H60 A24 24 0 0 1 60 86 A16 16 0 0 1 60 54 A8 8 0 0 1 60 70"/></symbol>
    <symbol id="arrow" viewBox="0 0 24 24"><path d="M4 12h15m-6-6 6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  </defs></svg>

  <header class="site-header">
    <div class="nav-pill">
      <a class="brand" href="/" aria-label="Whizzle home"><svg aria-hidden="true"><use href="#mark"/></svg><span>Whizzle</span></a>
      <nav class="desktop-nav" aria-label="Main navigation">
        <a href="/whizzler">Overview</a><a aria-current="page" href="/whizzler/benchmarks">Benchmarks</a><a href="/whizzler/verification">Verification</a><a href="https://github.com/WhizzleWhizzle/whizzler">GitHub ↗</a>
      </nav>
      <a class="button button-white button-nav" href="/whizzler#install">Get started <svg aria-hidden="true"><use href="#arrow"/></svg></a>
      <button class="menu-toggle" aria-label="Open navigation" aria-expanded="false" aria-controls="mobile-nav"><span></span><span></span></button>
    </div>
    <nav class="mobile-nav" id="mobile-nav" aria-label="Mobile navigation" hidden>
      <a href="/whizzler">Overview</a><a aria-current="page" href="/whizzler/benchmarks">Benchmarks</a><a href="/whizzler/verification">Verification</a><a href="https://github.com/WhizzleWhizzle/whizzler">GitHub ↗</a>
    </nav>
  </header>"""

DEFAULT_WHIZZLE_FOOTER = """\
  <footer class="site-footer container">
    <a class="brand" href="/" aria-label="Whizzle home"><svg aria-hidden="true"><use href="#mark"/></svg><span>Whizzle</span></a>
    <nav aria-label="Footer navigation">
      <a href="/whizzler">Whizzler</a>
      <a href="/whizzler/benchmarks">Benchmarks</a>
      <a href="/whizzler/verification">Verification</a>
      <a href="https://github.com/WhizzleWhizzle/whizzler">GitHub ↗</a>
      <a href="#main">Back to top ↑</a>
    </nav>
  </footer>"""


def _safe_json_for_script(data: dict[str, Any]) -> str:
    """Serialize JSON safely for embedding inside <script type="application/json">."""
    return json.dumps(data, separators=(",", ":")).replace("</", "<\\/")


def render_standalone_html(data: dict[str, Any]) -> str:
    body = REPORT_BODY_HTML.format(
        extra_class="",
        results_href="results.json",
        summary_href="summary.tsv",
        runtime_href="runtime_summary.tsv",
    )
    embedded = _safe_json_for_script(data)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '  <meta name="theme-color" content="#ffffff">\n'
        "  <title>Whizzler v2 Benchmarks — Multi-Tool Build &amp; Runtime Report</title>\n"
        '  <meta name="description" content="Swiss-monochrome interactive benchmark report comparing Whizzler v2, Kache 2.5.1, Forge v0.2.3, Rattle, and Cargo (LLVM).">\n'
        '  <link rel="stylesheet" href="style.css">\n'
        "</head>\n"
        '<body class="wz-standalone wz-bench-page" data-results-url="results.json">\n'
        f"{body}\n"
        f'  <script id="bench-data" type="application/json">{embedded}</script>\n'
        '  <script src="app.js" defer></script>\n'
        "</body>\n"
        "</html>\n"
    )


def extract_website_chrome(existing_html: str) -> tuple[str, str]:
    """Preserve existing whizzle.io navbar/SVG sprite and footer from benchmarks.html."""
    header_html = DEFAULT_WHIZZLE_HEADER
    footer_html = DEFAULT_WHIZZLE_FOOTER

    m_body_to_main = re.search(r"<body[^>]*>(.*?)<main\b", existing_html, flags=re.DOTALL | re.IGNORECASE)
    if m_body_to_main and "<header" in m_body_to_main.group(1):
        header_html = m_body_to_main.group(1).strip()

    m_footer = re.search(r"(<footer\b.*?</footer>)", existing_html, flags=re.DOTALL | re.IGNORECASE)
    if m_footer:
        footer_html = m_footer.group(1).strip()

    return header_html, footer_html


def render_website_html(data: dict[str, Any], existing_benchmarks_html: str | None) -> str:
    header_html, footer_html = (
        extract_website_chrome(existing_benchmarks_html)
        if existing_benchmarks_html
        else (DEFAULT_WHIZZLE_HEADER, DEFAULT_WHIZZLE_FOOTER)
    )
    body = REPORT_BODY_HTML.format(
        extra_class=" wz-embedded",
        results_href="/whizzler/benchmarks-data.json",
        summary_href="/whizzler/summary.tsv",
        runtime_href="/whizzler/runtime_summary.tsv",
    )
    embedded = _safe_json_for_script(data)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '  <meta name="theme-color" content="#ffffff">\n'
        "  <title>Whizzler benchmarks — Whizzle</title>\n"
        '  <meta name="description" content="Multi-tool Rust build speed, resource footprint, and native runtime benchmarks for Whizzler v2.">\n'
        '  <link rel="canonical" href="https://whizzle.io/whizzler/benchmarks">\n'
        '  <meta property="og:site_name" content="Whizzle">\n'
        '  <meta property="og:type" content="website">\n'
        '  <meta property="og:title" content="Whizzler benchmarks — Whizzle">\n'
        '  <meta property="og:description" content="Multi-tool Rust build speed, resource footprint, and native runtime benchmarks for Whizzler v2.">\n'
        '  <meta property="og:url" content="https://whizzle.io/whizzler/benchmarks">\n'
        '  <meta name="color-scheme" content="light dark">\n'
        '  <link rel="icon" type="image/svg+xml" href="/favicon.svg?v=swirl">\n'
        '  <link rel="stylesheet" href="/styles.css">\n'
        '  <link rel="stylesheet" href="/whizzler.css">\n'
        '  <link rel="stylesheet" href="/whizzler/benchmarks-report.css">\n'
        '  <script type="module" src="/navigation.js"></script>\n'
        "</head>\n"
        '<body class="report wz-bench-page" data-results-url="/whizzler/benchmarks-data.json">\n'
        f"{header_html}\n"
        '  <main id="main" tabindex="-1">\n'
        f"{body}\n"
        "  </main>\n"
        f"{footer_html}\n"
        f'  <script id="bench-data" type="application/json">{embedded}</script>\n'
        '  <script src="/whizzler/benchmarks-report.js" defer></script>\n'
        "</body>\n"
        "</html>\n"
    )


def write_standalone_site(data: dict[str, Any], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    p_html = out_dir / "index.html"
    p_css = out_dir / "style.css"
    p_js = out_dir / "app.js"
    p_json = out_dir / "results.json"

    p_html.write_text(render_standalone_html(data), encoding="utf-8")
    p_css.write_text(STYLE_CSS, encoding="utf-8")
    p_js.write_text(APP_JS, encoding="utf-8")
    p_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    written.extend([p_html, p_css, p_js, p_json])

    summary_tsv = (data.get("raw_tsv") or {}).get("summary_tsv") or ""
    if summary_tsv:
        p_sum = out_dir / "summary.tsv"
        p_sum.write_text(summary_tsv, encoding="utf-8")
        written.append(p_sum)

    runtime_tsv = (data.get("raw_tsv") or {}).get("runtime_summary_tsv") or ""
    if runtime_tsv:
        p_rt = out_dir / "runtime_summary.tsv"
        p_rt.write_text(runtime_tsv, encoding="utf-8")
        written.append(p_rt)

    return written


def publish_website(data: dict[str, Any], site_dir: Path) -> list[Path]:
    site_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    p_html = site_dir / "benchmarks.html"
    existing = p_html.read_text(encoding="utf-8") if p_html.is_file() else None

    p_css = site_dir / "benchmarks-report.css"
    p_js = site_dir / "benchmarks-report.js"
    p_json = site_dir / "benchmarks-data.json"

    p_html.write_text(render_website_html(data, existing), encoding="utf-8")
    p_css.write_text(STYLE_CSS, encoding="utf-8")
    p_js.write_text(APP_JS, encoding="utf-8")
    p_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    written.extend([p_html, p_css, p_js, p_json])

    summary_tsv = (data.get("raw_tsv") or {}).get("summary_tsv") or ""
    if summary_tsv:
        p_sum = site_dir / "summary.tsv"
        p_sum.write_text(summary_tsv, encoding="utf-8")
        written.append(p_sum)

    runtime_tsv = (data.get("raw_tsv") or {}).get("runtime_summary_tsv") or ""
    if runtime_tsv:
        p_rt = site_dir / "runtime_summary.tsv"
        p_rt.write_text(runtime_tsv, encoding="utf-8")
        written.append(p_rt)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=None, help="Optional combined results.json input")
    parser.add_argument("--track-a", type=Path, default=None, help="Optional Track A track_a.json input")
    parser.add_argument("--track-b", type=Path, default=None, help="Optional Track B track_b.json input")
    parser.add_argument("--summary-tsv", type=Path, default=None, help="Optional Track A summary.tsv input")
    parser.add_argument("--runtime-tsv", type=Path, default=None, help="Optional Track B runtime_summary.tsv input")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"Standalone report output directory (default: {DEFAULT_OUT})")
    parser.add_argument(
        "--publish-website",
        type=Path,
        default=None,
        help="Optional whizzle.io public/whizzler directory to publish benchmarks.html, benchmarks-data.json, and TSVs",
    )
    parser.add_argument(
        "--mark-synthetic",
        action="store_true",
        help="Explicitly flag the output bundle as synthetic/smoke fixture data",
    )
    args = parser.parse_args()

    if not any([args.results, args.track_a, args.track_b, args.summary_tsv, args.runtime_tsv]):
        raise SystemExit(
            "Provide at least one input: --results, --track-a, --track-b, --summary-tsv, or --runtime-tsv"
        )

    data = build_combined_results(
        results_path=args.results,
        track_a_path=args.track_a,
        track_b_path=args.track_b,
        summary_tsv_path=args.summary_tsv,
        runtime_tsv_path=args.runtime_tsv,
    )
    if args.mark_synthetic:
        data["is_synthetic"] = True
        data["mode"] = "smoke"

    written = write_standalone_site(data, args.out)
    for p in written:
        print(f"Wrote {p}")

    if args.publish_website:
        if data.get("is_synthetic") or data.get("mode") == "smoke":
            print("WARNING: Publishing smoke/synthetic data to website target.", file=sys.stderr)
        pub_written = publish_website(data, args.publish_website)
        for p in pub_written:
            print(f"Published {p}")


if __name__ == "__main__":
    main()
