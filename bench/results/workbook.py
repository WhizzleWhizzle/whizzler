#!/usr/bin/env python3
"""Canonical CSV manager and Alpine-styled multi-sheet XLSX workbook builder.

Usage:
  python3 bench/results/workbook.py --build
  python3 bench/results/workbook.py --validate
  python3 bench/results/workbook.py --upsert 01_compile_top100 run.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schema import ALLOWED_STATUSES, ColumnSpec, SHEET_SPECS, SPECS_BY_NAME, SheetSpec  # noqa: E402

WORKBOOK_FILENAME = "whizzler_benchmarks.xlsx"

# Whizzler Alpine screenprint palette (matching docs/assets/whizzler-alpine.png & sculta-patch.png)
COLOR_ESPRESSO = "1B130F"
COLOR_CRIMSON = "A92614"
COLOR_STONE = "5C4D43"
COLOR_PARCHMENT_TEXT = "F5E9CE"
COLOR_SAND_HEADER = "EAD9B7"
COLOR_ZEBRA = "FBF4E4"
COLOR_WHITE = "FFFFFF"
COLOR_BORDER = "D5C3A1"
COLOR_WIN_BG = "E5F2E5"
COLOR_WIN_FG = "1D5E2A"
COLOR_LOSS_BG = "FBE4E1"
COLOR_LOSS_FG = "9C2214"
COLOR_PENDING_BG = "F2ECE1"
COLOR_PENDING_FG = "6E5D52"
COLOR_PARTIAL_BG = "FDF3DC"
COLOR_PARTIAL_FG = "8A5A00"


def format_csv_value(val: Any, col: ColumnSpec) -> str:
    if val is None or val == "":
        return ""
    if col.kind == "bool":
        if isinstance(val, bool):
            return "true" if val else "false"
        s = str(val).strip().lower()
        if s in ("true", "1", "yes"):
            return "true"
        if s in ("false", "0", "no"):
            return "false"
        return s
    if col.kind == "int":
        return str(int(round(float(val))))
    if col.kind == "float":
        f = float(val)
        if col.fmt == "0.00":
            return f"{f:.2f}"
        if col.fmt.startswith("#,##0.000") or col.fmt == "0.000" or col.fmt == '0.000"x"':
            return f"{f:.3f}"
        if col.fmt in ('0.00"x"', "#,##0.00"):
            return f"{f:.2f}"
        if col.fmt in ("#,##0.0", '0.0"%"'):
            return f"{f:.1f}"
        return f"{f:.3f}"
    return str(val).strip()


def parse_typed_value(raw: str, col: ColumnSpec) -> Any:
    s = raw.strip()
    if s == "":
        return None
    if col.kind == "int":
        return int(s)
    if col.kind == "float":
        return float(s)
    if col.kind == "bool":
        return s.lower() == "true"
    return s


def read_sheet_csv(sheet_name: str, results_dir: Path = HERE) -> list[dict[str, str]]:
    spec = SPECS_BY_NAME[sheet_name]
    path = results_dir / spec.csv_name
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def write_sheet_csv(sheet_name: str, rows: list[dict[str, Any]], results_dir: Path = HERE) -> Path:
    spec = SPECS_BY_NAME[sheet_name]
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / spec.csv_name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(spec.column_names)
        for row in rows:
            writer.writerow([format_csv_value(row.get(c.name, ""), c) for c in spec.columns])
    return path


def _row_key(row: dict[str, Any], spec: SheetSpec) -> tuple[str, ...]:
    col_map = {c.name: c for c in spec.columns}
    return tuple(format_csv_value(row.get(k, ""), col_map[k]) for k in spec.key_cols)


def upsert_rows(
    sheet_name: str,
    incoming_rows: list[dict[str, Any]],
    results_dir: Path = HERE,
    *,
    rebuild: bool = True,
) -> Path:
    """Merge incoming benchmark rows into a canonical sheet CSV by primary key."""
    if sheet_name not in SPECS_BY_NAME or sheet_name == "00_summary":
        raise ValueError(f"Cannot upsert into sheet {sheet_name!r}")
    spec = SPECS_BY_NAME[sheet_name]
    existing = read_sheet_csv(sheet_name, results_dir)
    index: dict[tuple[str, ...], int] = {}
    merged: list[dict[str, Any]] = []
    for row in existing:
        key = _row_key(row, spec)
        index[key] = len(merged)
        merged.append(dict(row))

    for inc in incoming_rows:
        key = _row_key(inc, spec)
        if not any(key):
            raise ValueError(f"Incoming row for {sheet_name} is missing primary key {spec.key_cols}")
        if key in index:
            target = merged[index[key]]
            for c in spec.columns:
                if c.name in inc and inc[c.name] is not None and inc[c.name] != "":
                    target[c.name] = inc[c.name]
        else:
            merged.append({c.name: inc.get(c.name, "") for c in spec.columns})
            index[key] = len(merged) - 1

    path = write_sheet_csv(sheet_name, merged, results_dir)
    if rebuild:
        recompute_summary(results_dir)
        build_xlsx(results_dir)
    return path


def validate_sheet(spec: SheetSpec, results_dir: Path = HERE) -> list[str]:
    errors: list[str] = []
    path = results_dir / spec.csv_name
    if not path.exists():
        return [f"Missing canonical CSV: {path}"]
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return [f"Empty CSV: {path}"]
        if header != spec.column_names:
            return [f"{spec.csv_name}: header mismatch.\n  expected: {spec.column_names}\n  actual:   {header}"]
        seen_keys: set[tuple[str, ...]] = set()
        col_indices = {c.name: i for i, c in enumerate(spec.columns)}
        for lineno, vals in enumerate(reader, start=2):
            if len(vals) != len(spec.columns):
                errors.append(f"{spec.csv_name}:{lineno}: expected {len(spec.columns)} cols, got {len(vals)}")
                continue
            key = tuple(vals[col_indices[k]].strip() for k in spec.key_cols)
            if any(k == "" for k in key):
                errors.append(f"{spec.csv_name}:{lineno}: blank primary key {spec.key_cols}={key}")
            elif key in seen_keys:
                errors.append(f"{spec.csv_name}:{lineno}: duplicate primary key {spec.key_cols}={key}")
            seen_keys.add(key)
            for idx, col in enumerate(spec.columns):
                raw = vals[idx].strip()
                if raw == "":
                    continue
                if col.name == "status" and raw not in ALLOWED_STATUSES:
                    errors.append(f"{spec.csv_name}:{lineno}: invalid status {raw!r}")
                elif col.kind == "int":
                    try:
                        int(raw)
                    except ValueError:
                        errors.append(f"{spec.csv_name}:{lineno}: col {col.name} not int: {raw!r}")
                elif col.kind == "float":
                    try:
                        float(raw)
                    except ValueError:
                        errors.append(f"{spec.csv_name}:{lineno}: col {col.name} not float: {raw!r}")
                elif col.kind == "bool" and raw.lower() not in ("true", "false"):
                    errors.append(f"{spec.csv_name}:{lineno}: col {col.name} not bool: {raw!r}")
    return errors


def validate_all(results_dir: Path = HERE) -> list[str]:
    errors: list[str] = []
    for spec in SHEET_SPECS:
        errors.extend(validate_sheet(spec, results_dir))
    return errors


def _float_or_none(row: dict[str, str], key: str) -> float | None:
    s = row.get(key, "").strip()
    return float(s) if s else None


def _summarize_sheet(spec: SheetSpec, rows: list[dict[str, str]]) -> dict[str, Any]:
    total = len(rows)
    verified = [r for r in rows if r.get("status") == "verified"]
    measured = len(verified)
    fallbacks = sum(int(r["llvm_fallbacks"]) for r in verified if r.get("llvm_fallbacks", "").strip())

    parity_col = next(
        (c.name for c in spec.columns if c.name in ("parity_ok", "checksum_match", "output_match", "pid_kept")),
        None,
    )
    if measured == 0:
        parity_str = "pending"
    elif parity_col:
        passed = sum(1 for r in verified if r.get(parity_col, "").lower() == "true")
        parity_str = f"{passed}/{measured}"
    else:
        checks = sum(int(r["validated_checks"]) for r in verified if r.get("validated_checks", "").strip())
        if not checks:
            checks = sum(int(r["checks_passed"]) for r in verified if r.get("checks_passed", "").strip())
        parity_str = f"{checks:,} checks" if checks else f"{measured}/{measured}"

    whizzler_hl: float | str = ""
    base_hl: float | str = ""
    unit = ""
    speedup: float | str = ""
    wins: int | str = ""
    losses: int | str = ""

    if measured > 0:
        if spec.sheet_name == "01_compile_top100":
            ws = [v for r in verified if (v := _float_or_none(r, "whizzler_cold_debug_s")) is not None]
            bs = [v for r in verified if (v := _float_or_none(r, "cargo_cold_debug_s")) is not None]
            if ws and bs and len(ws) == len(bs):
                whizzler_hl, base_hl, unit = sum(ws), sum(bs), "total cold debug s"
                speedup = base_hl / whizzler_hl if whizzler_hl else ""
                wins = sum(1 for w, b in zip(ws, bs) if w <= b)
                losses = len(ws) - wins
        elif spec.sheet_name == "02_compile_workspaces25":
            ws = [v for r in verified if (v := _float_or_none(r, "whizzler_cold_release_s")) is not None]
            bs = [v for r in verified if (v := _float_or_none(r, "cargo_cold_release_s")) is not None]
            if ws and bs and len(ws) == len(bs):
                whizzler_hl, base_hl, unit = sum(ws), sum(bs), "total cold rel s"
                speedup = base_hl / whizzler_hl if whizzler_hl else ""
                wins = sum(1 for w, b in zip(ws, bs) if w <= b)
                losses = len(ws) - wins
        elif spec.sheet_name == "03_runtime_systems100":
            ws = [v for r in verified if (v := _float_or_none(r, "whizzler_median_us")) is not None]
            bs = [v for r in verified if (v := _float_or_none(r, "llvm_median_us")) is not None]
            if ws and bs and len(ws) == len(bs):
                whizzler_hl, base_hl, unit = sum(ws) / 1000.0, sum(bs) / 1000.0, "sum medians ms"
                speedup = base_hl / whizzler_hl if whizzler_hl else ""
                wins = sum(1 for w, b in zip(ws, bs) if w < b)
                losses = len(ws) - wins
        elif spec.sheet_name == "04_runtime_algorithms200":
            ws = [v for r in verified if (v := _float_or_none(r, "whizzler_median_us")) is not None]
            bs = [v for r in verified if (v := _float_or_none(r, "llvm_median_us")) is not None]
            if ws and bs and len(ws) == len(bs):
                whizzler_hl, base_hl, unit = sum(ws) / 1000.0, sum(bs) / 1000.0, "sum medians ms"
                speedup = base_hl / whizzler_hl if whizzler_hl else ""
                wins = sum(1 for w, b in zip(ws, bs) if w < b)
                losses = len(ws) - wins
        elif spec.sheet_name == "05_runtime_apps":
            xs = [v for r in verified if (v := _float_or_none(r, "speedup_x")) is not None]
            if xs:
                unit = "paired ratio"
                wins = sum(1 for x in xs if x >= 1.0)
                losses = len(xs) - wins
        elif spec.sheet_name == "06_live_reload":
            pairs = [
                (w, c)
                for r in verified
                if (w := _float_or_none(r, "whizzler_warm_median_ms")) is not None
                and (c := _float_or_none(r, "cargo_restart_ms")) is not None
            ]
            if pairs:
                whizzler_hl = pairs[0][0]
                base_hl = pairs[0][1]
                unit = "save-to-use ms"
                speedup = base_hl / whizzler_hl if whizzler_hl else ""
                wins = sum(1 for w, c in pairs if w < c)
                losses = len(pairs) - wins
        elif spec.sheet_name == "07_social_media_claims":
            xs = [v for r in verified if (v := _float_or_none(r, "whizzler_vs_rival_x")) is not None]
            if xs:
                unit = "head-to-head scenarios"
                wins = sum(1 for x in xs if x >= 1.0)
                losses = len(xs) - wins
        elif spec.sheet_name == "08_internal_micro":
            xs = [v for r in verified if (v := _float_or_none(r, "speedup_x")) is not None]
            if xs:
                asm_row = next((r for r in verified if r.get("suite") == "assembly" and r.get("target") == "compile_9_kernels"), None)
                if asm_row:
                    whizzler_hl = float(asm_row["whizzler_val"])
                    base_hl = float(asm_row["llvm_val"])
                    unit = "asm compile ms"
                    speedup = base_hl / whizzler_hl if whizzler_hl else ""
                wins = sum(1 for x in xs if x >= 1.0)
                losses = len(xs) - wins

    hosts = sorted({r.get("host", "") for r in verified if r.get("host", "")})
    rustcs = sorted({r.get("rustc", "") for r in verified if r.get("rustc", "")})
    commits = sorted({r.get("commit", "") for r in verified if r.get("commit", "")})
    dates = sorted({r.get("measured_at", "") for r in verified if r.get("measured_at", "")})
    status = "verified" if measured == total and total > 0 else ("pending" if measured == 0 else "partial")

    return {
        "sheet": spec.sheet_name,
        "pillar": spec.pillar,
        "suite_folder": spec.suite_folder,
        "what_is_tested": spec.what_is_tested,
        "metrics_measured": spec.metrics_measured,
        "total_targets": total,
        "measured_targets": measured,
        "whizzler_headline": whizzler_hl,
        "baseline_headline": base_hl,
        "headline_unit": unit,
        "speedup_x": speedup,
        "wins": wins,
        "losses": losses,
        "llvm_fallbacks": fallbacks if measured > 0 else "",
        "parity_ok": parity_str,
        "status": status,
        "host": hosts[0] if len(hosts) == 1 else ("multi-host" if hosts else ""),
        "rustc": rustcs[-1] if rustcs else "",
        "commit": commits[-1] if commits else "",
        "measured_at": dates[-1] if dates else "",
    }


def recompute_summary(results_dir: Path = HERE) -> Path:
    rows: list[dict[str, Any]] = []
    for spec in SHEET_SPECS:
        if spec.sheet_name == "00_summary":
            continue
        sheet_rows = read_sheet_csv(spec.sheet_name, results_dir)
        rows.append(_summarize_sheet(spec, sheet_rows))
    return write_sheet_csv("00_summary", rows, results_dir)


def _group_spans(spec: SheetSpec) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    start = 1
    current = spec.columns[0].group
    for idx, col in enumerate(spec.columns, start=1):
        if col.group != current:
            spans.append((current, start, idx - 1))
            start = idx
            current = col.group
    spans.append((current, start, len(spec.columns)))
    return spans


def build_xlsx(results_dir: Path = HERE, out_path: Path | None = None) -> Path:
    """Compile all 9 canonical CSVs into one styled multi-sheet XLSX workbook."""
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    thin_side = Side(style="thin", color=COLOR_BORDER)
    dark_side = Side(style="medium", color=COLOR_ESPRESSO)
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    header_border = Border(left=thin_side, right=thin_side, top=dark_side, bottom=dark_side)

    group_fills = {
        "testing": PatternFill("solid", fgColor=COLOR_ESPRESSO),
        "measuring": PatternFill("solid", fgColor=COLOR_CRIMSON),
        "verification": PatternFill("solid", fgColor=COLOR_STONE),
    }
    banner_font = Font(name="Helvetica Neue", size=10, bold=True, color=COLOR_PARCHMENT_TEXT)
    header_fill = PatternFill("solid", fgColor=COLOR_SAND_HEADER)
    header_font = Font(name="Helvetica Neue", size=10, bold=True, color=COLOR_ESPRESSO)
    data_font = Font(name="Helvetica Neue", size=10, color=COLOR_ESPRESSO)
    bold_font = Font(name="Helvetica Neue", size=10, bold=True, color=COLOR_ESPRESSO)
    zebra_fill = PatternFill("solid", fgColor=COLOR_ZEBRA)
    white_fill = PatternFill("solid", fgColor=COLOR_WHITE)
    win_fill = PatternFill("solid", fgColor=COLOR_WIN_BG)
    win_font = Font(name="Helvetica Neue", size=10, bold=True, color=COLOR_WIN_FG)
    loss_fill = PatternFill("solid", fgColor=COLOR_LOSS_BG)
    loss_font = Font(name="Helvetica Neue", size=10, bold=True, color=COLOR_LOSS_FG)
    pending_fill = PatternFill("solid", fgColor=COLOR_PENDING_BG)
    pending_font = Font(name="Helvetica Neue", size=10, italic=True, color=COLOR_PENDING_FG)
    partial_fill = PatternFill("solid", fgColor=COLOR_PARTIAL_BG)
    partial_font = Font(name="Helvetica Neue", size=10, bold=True, color=COLOR_PARTIAL_FG)

    # Pre-index column letters for live Excel formulas on 00_summary.
    sheet_meta: dict[str, tuple[int, str, str, str]] = {}
    for spec in SHEET_SPECS:
        if spec.sheet_name == "00_summary":
            continue
        rows = read_sheet_csv(spec.sheet_name, results_dir)
        last_row = max(3, len(rows) + 2)
        key_letter = get_column_letter(spec.column_names.index(spec.key_cols[0]) + 1)
        status_letter = get_column_letter(spec.column_names.index("status") + 1)
        fb_letter = (
            get_column_letter(spec.column_names.index("llvm_fallbacks") + 1)
            if "llvm_fallbacks" in spec.column_names
            else ""
        )
        sheet_meta[spec.sheet_name] = (last_row, key_letter, status_letter, fb_letter)

    for spec in SHEET_SPECS:
        ws = wb.create_sheet(title=spec.sheet_name)
        ws.views.sheetView[0].showGridLines = True

        # Row 1: Grouped section banner ("WHAT WE'RE TESTING" | "WHAT WE'RE MEASURING" | "VERIFICATION & PROVENANCE")
        ws.row_dimensions[1].height = 24
        for group, c1, c2 in _group_spans(spec):
            if c2 > c1:
                ws.merge_cells(start_row=1, start_column=c1, end_row=1, end_column=c2)
            label = (
                "/// WHAT WE'RE TESTING"
                if group == "testing"
                else (spec.measuring_banner if group == "measuring" else "VERIFICATION & PROVENANCE")
            )
            cell = ws.cell(row=1, column=c1, value=label)
            cell.fill = group_fills[group]
            cell.font = banner_font
            cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
            for c in range(c1, c2 + 1):
                ws.cell(row=1, column=c).fill = group_fills[group]

        # Row 2: Machine-readable CSV column headers (always left-aligned to clear auto-filter arrows)
        rows = read_sheet_csv(spec.sheet_name, results_dir)
        ws.row_dimensions[2].height = 24
        for idx, col in enumerate(spec.columns, start=1):
            cell = ws.cell(row=2, column=idx, value=col.name)
            cell.fill = header_fill
            cell.font = header_font
            cell.border = header_border
            cell.alignment = Alignment(horizontal="left", vertical="center")
            max_val_len = max((len(str(r.get(col.name, ""))) for r in rows), default=0)
            target_w = max(col.width, len(col.name) + 5, min(max_val_len + 3, 46))
            ws.column_dimensions[get_column_letter(idx)].width = target_w

        # Row 3+: Typed rows
        for r_offset, row in enumerate(rows, start=3):
            ws.row_dimensions[r_offset].height = 38 if spec.sheet_name == "00_summary" else 20
            row_fill = zebra_fill if r_offset % 2 == 1 else white_fill
            is_pending = row.get("status") == "pending"
            target_sheet = row.get("sheet", "") if spec.sheet_name == "00_summary" else ""

            for idx, col in enumerate(spec.columns, start=1):
                raw = row.get(col.name, "")
                val: Any = parse_typed_value(raw, col)

                # Wire live Excel formulas on 00_summary for target counts & fallbacks
                if spec.sheet_name == "00_summary" and target_sheet in sheet_meta:
                    last_r, key_col, st_col, fb_col = sheet_meta[target_sheet]
                    if col.name == "total_targets":
                        val = f"=COUNTA('{target_sheet}'!{key_col}3:{key_col}{last_r})"
                    elif col.name == "measured_targets":
                        val = f"=COUNTIF('{target_sheet}'!{st_col}3:{st_col}{last_r},\"verified\")"
                    elif col.name == "llvm_fallbacks" and fb_col:
                        val = f"=SUM('{target_sheet}'!{fb_col}3:{fb_col}{last_r})"

                cell = ws.cell(row=r_offset, column=idx, value=val)
                cell.border = cell_border
                cell.fill = row_fill
                cell.font = bold_font if idx <= spec.freeze_col else data_font
                if col.kind in ("int", "float"):
                    cell.number_format = col.fmt
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    wrap = spec.sheet_name == "00_summary" and col.name in ("what_is_tested", "metrics_measured")
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=wrap)

                # Subtle semantic highlights on speedup ratios and status
                if col.name.endswith("_x") and isinstance(val, (int, float)):
                    if val >= 1.0:
                        cell.fill = win_fill
                        cell.font = win_font
                    else:
                        cell.fill = loss_fill
                        cell.font = loss_font
                elif col.name == "status":
                    if raw == "verified":
                        cell.fill = win_fill
                        cell.font = win_font
                    elif raw == "partial":
                        cell.fill = partial_fill
                        cell.font = partial_font
                    elif raw == "pending":
                        cell.fill = pending_fill
                        cell.font = pending_font
                    elif raw == "failed":
                        cell.fill = loss_fill
                        cell.font = loss_font
                elif is_pending and col.group == "measuring" and val is None:
                    cell.fill = pending_fill

        last_col_letter = get_column_letter(len(spec.columns))
        last_data_row = max(2, len(rows) + 2)
        ws.auto_filter.ref = f"A2:{last_col_letter}{last_data_row}"
        ws.freeze_panes = f"{get_column_letter(spec.freeze_col + 1)}3"

    dest = out_path or (results_dir / WORKBOOK_FILENAME)
    wb.save(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Whizzler benchmark CSVs and build multi-sheet XLSX.")
    parser.add_argument("--dir", type=Path, default=HERE, help="Results directory containing canonical CSVs.")
    parser.add_argument("--validate", action="store_true", help="Validate all canonical CSVs against schema.py.")
    parser.add_argument("--build", action="store_true", help="Validate, recompute 00_summary.csv, and rebuild XLSX.")
    parser.add_argument("--upsert", nargs=2, metavar=("SHEET", "JSON_PATH"), help="Upsert rows from JSON list into SHEET.")
    args = parser.parse_args(argv)

    if args.upsert:
        sheet_name, json_path = args.upsert
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload["rows"]
        upsert_rows(sheet_name, rows, args.dir, rebuild=True)
        print(f"[workbook] Upserted {len(rows)} row(s) into {sheet_name} and rebuilt {WORKBOOK_FILENAME}")
        return 0

    if args.build or not args.validate:
        recompute_summary(args.dir)
        errors = validate_all(args.dir)
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        out = build_xlsx(args.dir)
        print(f"[workbook] Validated 9 canonical CSVs and built {out}")
        return 0

    errors = validate_all(args.dir)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"[workbook] OK — all 9 canonical CSVs in {args.dir} match schema.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
