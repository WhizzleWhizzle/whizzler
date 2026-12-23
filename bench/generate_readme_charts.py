#!/usr/bin/env python3
"""Generate 2x Retina Apple Keynote-style benchmark charts and spec cards for README.md.

Uses self-contained HTML+SVG/CSS rendered through headless Google Chrome at
device-scale-factor=2 so macOS SF Pro Display / SF Pro Text typography,
tabular numerals, and anti-aliased gradients match Whizzfer's Apple Keynote style.

All numbers come from verified Whizzler v2.0.0 measurements in
bench/out/multi_tool/{summary.tsv,runtime_summary.tsv} and docs/benchmarks.md.
"""

from __future__ import annotations

import html
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "assets"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
]

FONT_STACK = (
    '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", '
    '"Helvetica Neue", Arial, sans-serif'
)


def find_chrome() -> str:
    for cand in CHROME_CANDIDATES:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Google Chrome or Chromium not found; required for 2x Retina PNG rendering."
    )


def wrap_svg_html(svg_markup: str, width: int = 1200, height: int = 640) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    background: #F5F5F7;
    font-family: {FONT_STACK};
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  svg {{
    display: block;
    width: {width}px;
    height: {height}px;
  }}
</style>
</head>
<body>
{svg_markup}
</body>
</html>
"""


def render_horizontal_bars(
    *,
    title: str,
    subtitle: str,
    hero_label: str,
    base_label: str,
    x_axis_label: str,
    x_max: float,
    x_ticks: list[tuple[float, str]],
    rows: list[dict],
    footnote: str,
) -> str:
    """Build a 1200x640 Apple Keynote horizontal comparison chart SVG."""
    axis_x = 316.0
    chart_right = 948.0
    chart_w = chart_right - axis_x
    top_y = 186.0
    bottom_y = 528.0
    callout_x = 1068.0

    n = len(rows)
    usable_h = bottom_y - top_y
    step = usable_h / n

    def sx(val: float) -> float:
        return axis_x + max(0.0, min(val, x_max)) / x_max * chart_w

    row_parts: list[str] = []
    for i, r in enumerate(rows):
        cy = top_y + step * (i + 0.5)
        hero_val = float(r["hero"])
        base_val = float(r["base"])
        hero_end = sx(hero_val)
        base_end = sx(base_val)
        hero_w = max(8.0, hero_end - axis_x)
        base_w = max(8.0, base_end - axis_x)

        bar_hero_y = cy - 15.0
        bar_base_y = cy + 8.0

        hero_txt = r["hero_text"]
        base_txt = r["base_text"]
        hero_txt_x = hero_end + 13.0
        base_txt_x = base_end + 12.0

        leader_svg = ""
        if hero_val <= base_val:
            est_hero_w = len(hero_txt) * 8.2 + 12.0
            leader_x1 = hero_txt_x + est_hero_w
            leader_x2 = base_end - 2.0
            if leader_x2 - leader_x1 > 16.0:
                leader_svg = (
                    f'<line x1="{leader_x1:.1f}" y1="{bar_hero_y + 6.5:.1f}" '
                    f'x2="{leader_x2:.1f}" y2="{bar_hero_y + 6.5:.1f}" '
                    f'stroke="#9CA7E6" stroke-width="2" stroke-linecap="round" '
                    f'stroke-dasharray="1.5 8" />'
                )
        else:
            est_txt_w = len(base_txt) * 7.8 + 10.0
            leader_x1 = base_txt_x + est_txt_w
            leader_x2 = hero_end - 2.0
            if leader_x2 - leader_x1 > 16.0:
                leader_svg = (
                    f'<line x1="{leader_x1:.1f}" y1="{bar_base_y + 4.5:.1f}" '
                    f'x2="{leader_x2:.1f}" y2="{bar_base_y + 4.5:.1f}" '
                    f'stroke="#9CA7E6" stroke-width="2" stroke-linecap="round" '
                    f'stroke-dasharray="1.5 8" />'
                )

        callout = html.escape(r["callout"])
        callout_size = 33 if len(r["callout"]) >= 5 else 38
        callout_sub = r.get("callout_sub", "")
        callout_sub_svg = ""
        if callout_sub:
            callout_sub_svg = (
                f'<text x="{callout_x:.1f}" y="{cy + 22.0:.1f}" text-anchor="middle" '
                f'font-size="12.5" font-weight="500" fill="#6E6E73">'
                f'{html.escape(callout_sub)}</text>'
            )
            callout_y = cy + 2.0
        else:
            callout_y = cy + 10.0

        row_parts.append(
            f"""
    <text x="{axis_x - 18:.1f}" y="{cy - 4:.1f}" text-anchor="end"
          font-size="16" font-weight="600" fill="#1D1D1F">{html.escape(r["label"])}</text>
    <text x="{axis_x - 18:.1f}" y="{cy + 16:.1f}" text-anchor="end"
          font-size="13" font-weight="400" fill="#6E6E73">{html.escape(r["sub"])}</text>

    <rect x="{axis_x + 1:.1f}" y="{bar_hero_y:.1f}" width="{hero_w:.1f}" height="13" rx="6.5"
          fill="url(#wzHorizGrad)" />
    <text x="{hero_end + 13:.1f}" y="{bar_hero_y + 11.5:.1f}" text-anchor="start"
          font-size="14.5" font-weight="600" fill="#1D1D1F">{html.escape(r["hero_text"])}</text>

    <rect x="{axis_x + 1:.1f}" y="{bar_base_y:.1f}" width="{base_w:.1f}" height="9" rx="4.5"
          fill="#A1A1A6" />
    <text x="{base_txt_x:.1f}" y="{bar_base_y + 9.0:.1f}" text-anchor="start"
          font-size="13.5" font-weight="400" fill="#6E6E73">{html.escape(base_txt)}</text>
    {leader_svg}

    <text x="{callout_x:.1f}" y="{callout_y:.1f}" text-anchor="middle"
          font-size="{callout_size}" font-weight="700" letter-spacing="-0.025em"
          fill="#3559D4">{callout}</text>
    {callout_sub_svg}
"""
        )

    tick_parts: list[str] = []
    for tv, tlabel in x_ticks:
        tx = sx(tv)
        tick_parts.append(
            f'<text x="{tx:.1f}" y="{bottom_y + 22:.1f}" text-anchor="middle" '
            f'font-size="12.5" font-weight="400" fill="#6E6E73">{html.escape(tlabel)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="640" viewBox="0 0 1200 640">
  <defs>
    <linearGradient id="wzHorizGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#4AC7F0" />
      <stop offset="48%" stop-color="#2962FF" />
      <stop offset="100%" stop-color="#6128D7" />
    </linearGradient>
    <linearGradient id="wzLegendGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#4AC7F0" />
      <stop offset="100%" stop-color="#5B33E0" />
    </linearGradient>
  </defs>

  <rect width="1200" height="640" fill="#F5F5F7" />

  <text x="600" y="84" text-anchor="middle" font-size="43" font-weight="700"
        letter-spacing="-0.03em" fill="#1D1D1F">{html.escape(title)}</text>
  <text x="600" y="117" text-anchor="middle" font-size="17.5" font-weight="400"
        fill="#6E6E73">{html.escape(subtitle)}</text>

  <rect x="742" y="154" width="28" height="8" rx="4" fill="url(#wzLegendGrad)" />
  <text x="779" y="162.5" text-anchor="start" font-size="14" font-weight="600"
        fill="#1D1D1F">{html.escape(hero_label)}</text>
  <rect x="920" y="155" width="28" height="6.5" rx="3.25" fill="#A1A1A6" />
  <text x="957" y="162.5" text-anchor="start" font-size="14" font-weight="400"
        fill="#6E6E73">{html.escape(base_label)}</text>

  <line x1="{axis_x:.1f}" y1="{top_y - 4:.1f}" x2="{axis_x:.1f}" y2="{bottom_y:.1f}"
        stroke="#1D1D1F" stroke-width="1.5" />
  <line x1="{axis_x:.1f}" y1="{bottom_y:.1f}" x2="{chart_right:.1f}" y2="{bottom_y:.1f}"
        stroke="#1D1D1F" stroke-width="1.5" />

  {''.join(row_parts)}
  {''.join(tick_parts)}

  <text x="{(axis_x + chart_right) / 2:.1f}" y="{bottom_y + 49:.1f}" text-anchor="middle"
        font-size="14.5" font-weight="500" fill="#515154">{html.escape(x_axis_label)}</text>

  <text x="1132" y="606" text-anchor="end" font-size="11.5" font-weight="400"
        fill="#86868B">{html.escape(footnote)}</text>
</svg>
"""


def render_two_panel_pillars(
    *,
    title: str,
    subtitle: str,
    left_panel: dict,
    right_panel: dict,
    footnote: str,
) -> str:
    """Build a 1200x640 2-panel side-by-side vertical pillar chart."""

    def panel_svg(cfg: dict, ox: float) -> str:
        axis_x = ox + 112.0
        axis_r = ox + 478.0
        axis_top = 238.0
        axis_bot = 506.0
        plot_h = axis_bot - axis_top
        y_max = float(cfg["y_max"])

        def sy(v: float) -> float:
            return axis_bot - max(0.0, min(v, y_max)) / y_max * plot_h

        bar_w = 46.0
        b1_cx = axis_x + 84.0
        b2_cx = axis_x + 270.0
        b1_x = b1_cx - bar_w / 2.0
        b2_x = b2_cx - bar_w / 2.0

        b1_val = float(cfg["bar1_val"])
        b2_val = float(cfg["bar2_val"])
        b1_top = sy(b1_val)
        b2_top = sy(b2_val)
        b1_h = axis_bot - b1_top
        b2_h = axis_bot - b2_top

        def pillar_path(x: float, y: float, w: float, h: float, r: float = 10.0) -> str:
            r = min(r, w / 2.0, h)
            return (
                f"M {x:.1f},{y + h:.1f} "
                f"L {x:.1f},{y + r:.1f} "
                f"Q {x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
                f"L {x + w - r:.1f},{y:.1f} "
                f"Q {x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
                f"L {x + w:.1f},{y + h:.1f} Z"
            )

        ticks_svg = []
        for tv, tlbl in cfg["y_ticks"]:
            ty = sy(tv)
            ticks_svg.append(
                f'<text x="{axis_x - 12:.1f}" y="{ty + 4:.1f}" text-anchor="end" '
                f'font-size="12.5" fill="#6E6E73">{html.escape(tlbl)}</text>'
            )

        high_y = min(b1_top, b2_top)
        low_y = max(b1_top, b2_top)
        mid_x = (b1_cx + b2_cx) / 2.0

        if b1_top < b2_top:
            bracket_x = mid_x - 48.0
            h1_x1, h1_x2 = b1_x + bar_w + 10.0, b2_cx - 26.0
            h2_x1, h2_x2 = bracket_x, b2_x - 10.0
            callout_x = mid_x + 20.0
        else:
            bracket_x = mid_x + 48.0
            h1_x1, h1_x2 = b1_x + bar_w + 10.0, bracket_x
            h2_x1, h2_x2 = b1_cx + 26.0, b2_x - 10.0
            callout_x = mid_x - 20.0

        callout_y = (high_y + low_y) / 2.0 + 10.0
        callout_sub = cfg.get("callout_sub", "")
        callout_sub_svg = ""
        if callout_sub:
            callout_sub_svg = (
                f'<text x="{callout_x:.1f}" y="{callout_y + 20:.1f}" text-anchor="middle" '
                f'font-size="13" font-weight="500" fill="#6E6E73">{html.escape(callout_sub)}</text>'
            )

        b1_fill = "url(#wzVertGrad)" if cfg.get("bar1_hero", True) else "#A1A1A6"
        b2_fill = "url(#wzVertGrad)" if not cfg.get("bar1_hero", True) else "#A1A1A6"
        b1_val_color = "#1D1D1F" if cfg.get("bar1_hero", True) else "#515154"
        b1_val_weight = "700" if cfg.get("bar1_hero", True) else "500"
        b2_val_color = "#1D1D1F" if not cfg.get("bar1_hero", True) else "#515154"
        b2_val_weight = "700" if not cfg.get("bar1_hero", True) else "500"

        return f"""
  <text x="{ox + 286:.1f}" y="182" text-anchor="middle" font-size="18.5" font-weight="600"
        fill="#1D1D1F">{html.escape(cfg["title"])}</text>
  <text x="{ox + 286:.1f}" y="203" text-anchor="middle" font-size="13.5" font-weight="400"
        fill="#6E6E73">{html.escape(cfg["subtitle"])}</text>

  <text x="{ox + 62:.1f}" y="{(axis_top + axis_bot) / 2:.1f}" text-anchor="middle"
        transform="rotate(-90 {ox + 62:.1f} {(axis_top + axis_bot) / 2:.1f})"
        font-size="13.5" font-weight="500" fill="#515154">{html.escape(cfg["y_label"])}</text>

  <line x1="{axis_x:.1f}" y1="{axis_top:.1f}" x2="{axis_x:.1f}" y2="{axis_bot:.1f}"
        stroke="#1D1D1F" stroke-width="1.5" />
  <line x1="{axis_x:.1f}" y1="{axis_bot:.1f}" x2="{axis_r:.1f}" y2="{axis_bot:.1f}"
        stroke="#1D1D1F" stroke-width="1.5" />
  {''.join(ticks_svg)}

  <path d="{pillar_path(b1_x, b1_top, bar_w, b1_h)}" fill="{b1_fill}" />
  <text x="{b1_cx:.1f}" y="{b1_top - 12:.1f}" text-anchor="middle"
        font-size="15.5" font-weight="{b1_val_weight}" fill="{b1_val_color}">{html.escape(cfg["bar1_value_text"])}</text>

  <path d="{pillar_path(b2_x, b2_top, bar_w, b2_h)}" fill="{b2_fill}" />
  <text x="{b2_cx:.1f}" y="{b2_top - 12:.1f}" text-anchor="middle"
        font-size="15.5" font-weight="{b2_val_weight}" fill="{b2_val_color}">{html.escape(cfg["bar2_value_text"])}</text>

  <line x1="{h1_x1:.1f}" y1="{b1_top:.1f}" x2="{h1_x2:.1f}" y2="{b1_top:.1f}"
        stroke="#9CA7E6" stroke-width="2" stroke-linecap="round" stroke-dasharray="1.5 7.5" />
  <line x1="{h2_x1:.1f}" y1="{b2_top:.1f}" x2="{h2_x2:.1f}" y2="{b2_top:.1f}"
        stroke="#9CA7E6" stroke-width="2" stroke-linecap="round" stroke-dasharray="1.5 7.5" />
  <line x1="{bracket_x:.1f}" y1="{high_y + 4:.1f}" x2="{bracket_x:.1f}" y2="{low_y - 4:.1f}"
        stroke="#9CA7E6" stroke-width="2" stroke-linecap="round" stroke-dasharray="1.5 7.5" />

  <text x="{callout_x:.1f}" y="{callout_y:.1f}" text-anchor="middle"
        font-size="38" font-weight="700" letter-spacing="-0.025em" fill="#3559D4">{html.escape(cfg["callout"])}</text>
  {callout_sub_svg}

  <text x="{b1_cx:.1f}" y="{axis_bot + 25:.1f}" text-anchor="middle"
        font-size="14.5" font-weight="600" fill="#1D1D1F">{html.escape(cfg["bar1_label"])}</text>
  <text x="{b1_cx:.1f}" y="{axis_bot + 43:.1f}" text-anchor="middle"
        font-size="12.5" font-weight="400" fill="#6E6E73">{html.escape(cfg["bar1_sub"])}</text>

  <text x="{b2_cx:.1f}" y="{axis_bot + 25:.1f}" text-anchor="middle"
        font-size="14.5" font-weight="500" fill="#515154">{html.escape(cfg["bar2_label"])}</text>
  <text x="{b2_cx:.1f}" y="{axis_bot + 43:.1f}" text-anchor="middle"
        font-size="12.5" font-weight="400" fill="#6E6E73">{html.escape(cfg["bar2_sub"])}</text>
"""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="640" viewBox="0 0 1200 640">
  <defs>
    <linearGradient id="wzVertGrad" x1="0%" y1="100%" x2="0%" y2="0%">
      <stop offset="0%" stop-color="#4AC7F0" />
      <stop offset="48%" stop-color="#2962FF" />
      <stop offset="100%" stop-color="#6128D7" />
    </linearGradient>
  </defs>

  <rect width="1200" height="640" fill="#F5F5F7" />

  <text x="600" y="84" text-anchor="middle" font-size="43" font-weight="700"
        letter-spacing="-0.03em" fill="#1D1D1F">{html.escape(title)}</text>
  <text x="600" y="117" text-anchor="middle" font-size="17.5" font-weight="400"
        fill="#6E6E73">{html.escape(subtitle)}</text>

  <line x1="600" y1="196" x2="600" y2="540" stroke="#D2D2D7" stroke-width="1" />

  {panel_svg(left_panel, 48.0)}
  {panel_svg(right_panel, 610.0)}

  <text x="1132" y="606" text-anchor="end" font-size="11.5" font-weight="400"
        fill="#86868B">{html.escape(footnote)}</text>
</svg>
"""


def render_apple_table_card(
    *,
    eyebrow: str,
    caption: str,
    columns: list[dict],
    rows: list[list[dict]],
    footer: str = "",
    height: int = 440,
) -> str:
    """Build an Apple Keynote-style 2x Retina comparison table card (1200 x height)."""
    th_cells: list[str] = []
    for col in columns:
        cls = ["th-cell"]
        if col.get("align") == "right":
            cls.append("num")
        if col.get("hero"):
            cls.append("hero-col")
        width_attr = f' style="width:{col["width"]}"' if col.get("width") else ""
        sub = col.get("sub", "")
        sub_html = f'<span class="th-sub">{html.escape(sub)}</span>' if sub else ""
        th_cells.append(
            f'<th class="{" ".join(cls)}"{width_attr}>'
            f'<span class="th-main">{html.escape(col["label"])}</span>{sub_html}</th>'
        )

    body_rows: list[str] = []
    for row in rows:
        tds: list[str] = []
        for idx, cell in enumerate(row):
            col = columns[idx]
            cls = ["td-cell"]
            if col.get("align") == "right":
                cls.append("num")
            if col.get("hero"):
                cls.append("hero-col")

            kind = cell.get("kind", "text")
            if kind == "title":
                sub = cell.get("sub", "")
                sub_html = f'<div class="cell-sub">{html.escape(sub)}</div>' if sub else ""
                inner = f'<div class="cell-title">{html.escape(cell["text"])}</div>{sub_html}'
            elif kind == "pill":
                tone = cell.get("tone", "blue")
                note = cell.get("note", "")
                note_html = f'<span class="pill-note">{html.escape(note)}</span>' if note else ""
                inner = f'<span class="pill pill-{tone}">{html.escape(cell["text"])}</span>{note_html}'
            elif kind == "highlights":
                parts: list[str] = []
                for item in cell["items"]:
                    if item.get("pill"):
                        tone = item.get("tone", "blue")
                        parts.append(
                            f'<span class="pill pill-{tone}">{html.escape(item["pill"])}</span>'
                        )
                    if item.get("text"):
                        parts.append(f'<span class="hl-text">{html.escape(item["text"])}</span>')
                inner = f'<div class="hl-wrap">{"".join(parts)}</div>'
            elif kind == "hero_val":
                sub = cell.get("sub", "")
                sub_html = f'<div class="hero-sub">{html.escape(sub)}</div>' if sub else ""
                accent = " hero-accent" if cell.get("accent") else ""
                inner = f'<div class="hero-num{accent}">{html.escape(cell["text"])}</div>{sub_html}'
            else:
                muted = " muted" if cell.get("muted") else ""
                strong = " strong" if cell.get("strong") else ""
                inner = f'<span class="plain{muted}{strong}">{html.escape(cell["text"])}</span>'

            tds.append(f'<td class="{" ".join(cls)}">{inner}</td>')
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    footer_html = (
        f'<div class="card-footer">{footer}</div>' if footer else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px;
    height: {height}px;
    overflow: hidden;
    background: #F5F5F7;
    font-family: {FONT_STACK};
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .frame {{
    width: 1200px;
    height: {height}px;
    padding: 24px 36px 24px 36px;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .top-bar {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 12px;
    padding: 0 4px;
  }}
  .eyebrow {{
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #3559D4;
  }}
  .caption {{
    font-size: 12.5px;
    font-weight: 400;
    color: #6E6E73;
  }}
  .card {{
    background: #FFFFFF;
    border-radius: 18px;
    border: 1px solid rgba(0, 0, 0, 0.06);
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03), 0 10px 28px rgba(0, 0, 0, 0.04);
    overflow: hidden;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
  }}
  thead tr {{
    background: #FAFAFC;
    border-bottom: 1px solid #E8E8ED;
  }}
  .th-cell {{
    padding: 13px 14px;
    text-align: left;
    vertical-align: bottom;
  }}
  .th-cell.num {{
    text-align: right;
  }}
  .th-cell.hero-col {{
    background: #EEF3FF;
  }}
  .th-main {{
    display: block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #6E6E73;
    white-space: nowrap;
  }}
  .th-cell.hero-col .th-main {{
    color: #2952D4;
  }}
  .th-sub {{
    display: block;
    font-size: 11px;
    font-weight: 500;
    color: #86868B;
    margin-top: 2px;
    white-space: nowrap;
  }}
  .th-cell.hero-col .th-sub {{
    color: #5370D4;
  }}
  tbody tr {{
    border-bottom: 1px solid #F0F0F5;
  }}
  tbody tr:last-child {{
    border-bottom: none;
  }}
  .td-cell {{
    padding: 13px 14px;
    vertical-align: middle;
  }}
  .td-cell.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .td-cell.hero-col {{
    background: #F5F8FF;
  }}
  .cell-title {{
    font-size: 14.5px;
    font-weight: 600;
    color: #1D1D1F;
    line-height: 1.25;
  }}
  .cell-sub {{
    font-size: 12px;
    font-weight: 400;
    color: #6E6E73;
    margin-top: 2px;
    line-height: 1.25;
  }}
  .plain {{
    font-size: 14px;
    font-weight: 400;
    color: #424245;
    font-variant-numeric: tabular-nums;
  }}
  .plain.muted {{
    color: #86868B;
  }}
  .plain.strong {{
    font-weight: 600;
    color: #1D1D1F;
  }}
  .hero-num {{
    font-size: 15px;
    font-weight: 700;
    color: #1D1D1F;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .hero-num.hero-accent {{
    color: #2653D4;
  }}
  .hero-sub {{
    font-size: 11.5px;
    font-weight: 500;
    color: #5370D4;
    margin-top: 2px;
    white-space: nowrap;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: -0.01em;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}
  .pill-blue {{
    background: #E8F0FF;
    color: #2350D4;
  }}
  .pill-grad {{
    background: linear-gradient(90deg, #4AC7F0 0%, #2962FF 55%, #6128D7 100%);
    color: #FFFFFF;
  }}
  .pill-green {{
    background: #E7F7ED;
    color: #157A3F;
  }}
  .pill-slate {{
    background: #F1F1F5;
    color: #515154;
  }}
  .pill-note {{
    display: inline-block;
    margin-left: 6px;
    font-size: 12px;
    color: #6E6E73;
    white-space: nowrap;
  }}
  .hl-wrap {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    line-height: 1.3;
  }}
  .hl-text {{
    font-size: 12.5px;
    color: #515154;
    white-space: nowrap;
  }}
  .card-footer {{
    background: #FAFAFC;
    border-top: 1px solid #ECECF2;
    padding: 12px 18px;
    font-size: 12.5px;
    color: #515154;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }}
  .card-footer strong {{
    color: #1D1D1F;
    font-weight: 600;
  }}
  .footer-accent {{
    color: #2653D4;
    font-weight: 600;
  }}
</style>
</head>
<body>
<div class="frame">
  <div class="top-bar">
    <div class="eyebrow">{html.escape(eyebrow)}</div>
    <div class="caption">{html.escape(caption)}</div>
  </div>
  <div class="card">
    <table>
      <thead><tr>{''.join(th_cells)}</tr></thead>
      <tbody>{''.join(body_rows)}</tbody>
    </table>
    {footer_html}
  </div>
</div>
</body>
</html>
"""


def render_verification_bento() -> str:
    """Build an Apple Bento 4-tile verification showcase (1200 x 370)."""
    tiles = [
        (
            "100%",
            "7,029 / 7,029 passed",
            "Rust Standard Library",
            "core · alloc · std",
        ),
        (
            "497 / 497",
            "0 LLVM fallbacks",
            "Top 500 Crates",
            "crates.io compiled natively",
        ),
        (
            "99.53%",
            "21,867 / 21,970 passed",
            "rustc tests/ui",
            "0 ICEs · 0 crashes · 0 timeouts",
        ),
        (
            "1.60×",
            "0 MB libLLVM linked",
            "Self-Hosted rustc",
            "Faster startup · smoke PASS",
        ),
    ]
    tile_html = []
    for stat, sub_stat, title, desc in tiles:
        tile_html.append(
            f"""
      <div class="tile">
        <div class="stat">{html.escape(stat)}</div>
        <div class="sub-stat">{html.escape(sub_stat)}</div>
        <div class="tile-title">{html.escape(title)}</div>
        <div class="tile-desc">{html.escape(desc)}</div>
      </div>"""
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px;
    height: 382px;
    overflow: hidden;
    background: #F5F5F7;
    font-family: {FONT_STACK};
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .frame {{
    width: 1200px;
    height: 382px;
    padding: 24px 36px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 14px;
  }}
  .top-bar {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 0 4px;
  }}
  .eyebrow {{
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #3559D4;
  }}
  .caption {{
    font-size: 12.5px;
    color: #6E6E73;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
  }}
  .tile {{
    background: #FFFFFF;
    border-radius: 18px;
    border: 1px solid rgba(0, 0, 0, 0.06);
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03), 0 8px 24px rgba(0, 0, 0, 0.04);
    padding: 22px 22px 20px 22px;
    display: flex;
    flex-direction: column;
  }}
  .stat {{
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.08;
    background: linear-gradient(90deg, #2794E8 0%, #2962FF 55%, #6128D7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-variant-numeric: tabular-nums;
  }}
  .sub-stat {{
    margin-top: 6px;
    font-size: 13px;
    font-weight: 600;
    color: #1D1D1F;
    font-variant-numeric: tabular-nums;
  }}
  .tile-title {{
    margin-top: 14px;
    font-size: 15px;
    font-weight: 600;
    color: #1D1D1F;
  }}
  .tile-desc {{
    margin-top: 3px;
    font-size: 12.5px;
    color: #6E6E73;
  }}
  .gates {{
    background: #FFFFFF;
    border-radius: 14px;
    border: 1px solid rgba(0, 0, 0, 0.06);
    padding: 13px 20px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 12.5px;
    color: #515154;
  }}
  .gate-group {{
    display: flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #1DA750;
    display: inline-block;
  }}
  .gates strong {{
    color: #1D1D1F;
    font-weight: 600;
  }}
</style>
</head>
<body>
<div class="frame">
  <div class="top-bar">
    <div class="eyebrow">Upstream Rust Verification · Whizzler v2.0.0</div>
    <div class="caption">aarch64-apple-darwin · nightly-2026-11-13 · WHIZZLER_STRICT=1 · 0 LLVM fallbacks</div>
  </div>
  <div class="grid">
    {''.join(tile_html)}
  </div>
  <div class="gates">
    <div class="gate-group"><span class="dot"></span><strong>macOS ARM64:</strong> 1,118/1,118 workspace · 118/118 wz-mir · 55/55 surface gate · 30,312/30,312 kernels</div>
    <div class="gate-group"><span class="dot"></span><strong>Windows x86-64:</strong> 979/979 workspace · 0 clippy warnings · 103/103 wz-mir · 516 flagship crates</div>
  </div>
</div>
</body>
</html>
"""


def build_assets() -> list[tuple[str, str, int, int]]:
    """Return list of (filename, html_doc, width, height) for all README charts & cards."""
    assets: list[tuple[str, str, int, int]] = []

    # 1. Chart: Track B Runtime Races
    assets.append(
        (
            "bench-runtime-races.png",
            wrap_svg_html(
                render_horizontal_bars(
                    title="Generated code runtime vs. LLVM",
                    subtitle="Release binaries · Apple M4 Pro (ARM64) & pinned Linux x86-64 · 4/4 #1 · 100% SHA-256 parity",
                    hero_label="Whizzler v2",
                    base_label="Cargo (LLVM)",
                    x_axis_label="Relative runtime (lower is better · Cargo LLVM = 100%)",
                    x_max=118.0,
                    x_ticks=[(0, "0%"), (25, "25%"), (50, "50%"), (75, "75%"), (100, "100%")],
                    rows=[
                        {
                            "label": "Levenshtein · ARM64",
                            "sub": "M4 Pro · 2.97× vs clang -O3",
                            "hero": 31.86,
                            "base": 100.0,
                            "hero_text": "167.5 ms",
                            "base_text": "525.8 ms",
                            "callout": "3.14x",
                            "callout_sub": "-68% · 1.99× vs Forge",
                        },
                        {
                            "label": "Levenshtein · Linux x86-64",
                            "sub": "7,656 pairs · pinned core",
                            "hero": 35.71,
                            "base": 100.0,
                            "hero_text": "381.2 ms",
                            "base_text": "1,067.5 ms",
                            "callout": "2.80x",
                            "callout_sub": "-64% · 1.97× vs Forge",
                        },
                        {
                            "label": "BFS Maze · Linux x86-64",
                            "sub": "250k solves · beats Rattle (90.8 ms)",
                            "hero": 43.54,
                            "base": 100.0,
                            "hero_text": "86.5 ms",
                            "base_text": "198.7 ms",
                            "callout": "2.30x",
                            "callout_sub": "-56% · beats Rattle",
                        },
                        {
                            "label": "BFS Maze · ARM64",
                            "sub": "M4 Pro · 250k solves",
                            "hero": 56.90,
                            "base": 100.0,
                            "hero_text": "69.6 ms",
                            "base_text": "122.4 ms",
                            "callout": "1.76x",
                            "callout_sub": "-43% · 2.22× vs Forge",
                        },
                    ],
                    footnote="14 measured + 2 warmup interleaved medians · 100% SHA-256 bit-identical parity · WHIZZLER_STRICT=1 (0 LLVM fallbacks)",
                )
            ),
            1200,
            640,
        )
    )

    # 2. Chart: 9-Kernel SIMD Auto-Vectorization
    assets.append(
        (
            "bench-simd-kernels.png",
            wrap_svg_html(
                render_horizontal_bars(
                    title="Native SIMD kernel latency vs. LLVM",
                    subtitle="Five fastest kernels from bench/assembly on Apple Silicon ARM64 · 30,312/30,312 bit-identical",
                    hero_label="Whizzler v2 NEON",
                    base_label="LLVM 23.1.5",
                    x_axis_label="Relative kernel latency (lower is better · LLVM = 100%)",
                    x_max=118.0,
                    x_ticks=[(0, "0%"), (25, "25%"), (50, "50%"), (75, "75%"), (100, "100%")],
                    rows=[
                        {
                            "label": "wz_find",
                            "sub": "Byte scan · 12/12 wins",
                            "hero": 3.92,
                            "base": 100.0,
                            "hero_text": "670.0 ns",
                            "base_text": "17,111.7 ns",
                            "callout": "25.5x",
                            "callout_sub": "-96% latency",
                        },
                        {
                            "label": "wz_delimiters",
                            "sub": "CSV/JSON scan · 12/12 wins",
                            "hero": 6.55,
                            "base": 100.0,
                            "hero_text": "2,302 ns",
                            "base_text": "35,156 ns",
                            "callout": "15.3x",
                            "callout_sub": "-93% latency",
                        },
                        {
                            "label": "wz_count",
                            "sub": "Byte count · 12/12 wins",
                            "hero": 9.34,
                            "base": 100.0,
                            "hero_text": "865.9 ns",
                            "base_text": "9,267.5 ns",
                            "callout": "10.7x",
                            "callout_sub": "-91% latency",
                        },
                        {
                            "label": "wz_digits",
                            "sub": "ASCII digits · 12/12 wins",
                            "hero": 12.88,
                            "base": 100.0,
                            "hero_text": "1,126.3 ns",
                            "base_text": "8,745.7 ns",
                            "callout": "7.8x",
                            "callout_sub": "-87% latency",
                        },
                        {
                            "label": "wz_sum",
                            "sub": "Byte reduction · 12/12 wins",
                            "hero": 23.31,
                            "base": 100.0,
                            "hero_text": "798.0 ns",
                            "base_text": "3,422.7 ns",
                            "callout": "4.3x",
                            "callout_sub": "-77% latency",
                        },
                    ],
                    footnote="12 paired runs × 512 calls over 64 KB inputs · Beats LLVM on 8/9 kernels on both ARM64 & Windows x86-64 (up to 71.4× on Windows x86-64 AVX2)",
                )
            ),
            1200,
            640,
        )
    )

    # 3. Chart: Cold Debug Peak RAM (Apple M4 Pro, 4/4 #1 clean sweep)
    assets.append(
        (
            "bench-cold-debug.png",
            wrap_svg_html(
                render_horizontal_bars(
                    title="Cold debug peak RAM vs. Cargo",
                    subtitle="Apple M4 Pro (14 cores · 24 GB) · Tool defaults · #1 lowest RSS on 4/4 tiers · 0 fallbacks",
                    hero_label="Whizzler v2",
                    base_label="Cargo (LLVM)",
                    x_axis_label="Relative peak RSS incl. daemons (lower is better · Cargo = 100%)",
                    x_max=118.0,
                    x_ticks=[(0, "0%"), (25, "25%"), (50, "50%"), (75, "75%"), (100, "100%")],
                    rows=[
                        {
                            "label": "helix",
                            "sub": "358 crates · 17.40 s (-16% vs Cargo) · -31% disk",
                            "hero": 38.19,
                            "base": 100.0,
                            "hero_text": "475 MB",
                            "base_text": "1,244 MB",
                            "callout": "-62%",
                            "callout_sub": "-67% vs Forge (1.45 GB)",
                        },
                        {
                            "label": "just",
                            "sub": "109 crates · 6.74 s · -27% disk",
                            "hero": 53.28,
                            "base": 100.0,
                            "hero_text": "415 MB",
                            "base_text": "779 MB",
                            "callout": "-47%",
                            "callout_sub": "-38% vs Forge (674 MB)",
                        },
                        {
                            "label": "omp-diff",
                            "sub": "Small tier · 1.26 s · #1 lowest RSS",
                            "hero": 87.62,
                            "base": 100.0,
                            "hero_text": "265 MB",
                            "base_text": "302 MB",
                            "callout": "-12%",
                            "callout_sub": "-11% vs Forge (297 MB)",
                        },
                        {
                            "label": "ripgrep",
                            "sub": "46 crates · -47% CPU vs Cargo · -10% disk",
                            "hero": 99.20,
                            "base": 100.0,
                            "hero_text": "384 MB",
                            "base_text": "387 MB",
                            "callout": "#1 RSS",
                            "callout_sub": "-4% vs Forge (402 MB)",
                        },
                    ],
                    footnote="Isolated empty caches, offline after cargo fetch · Cold release peak RSS: 454 MB vs 1.75 GB Cargo & 1.78 GB Forge (-74%) · 0 LLVM fallbacks",
                )
            ),
            1200,
            640,
        )
    )

    # 4. Chart: Worktrees & APFS Disk Deduplication (2-panel pillars)
    assets.append(
        (
            "bench-worktree-edits.png",
            wrap_svg_html(
                render_two_panel_pillars(
                    title="Worktrees, fast edits & shared depot",
                    subtitle="omp-diff & ripgrep Debug on Apple M4 Pro (24 GB) · 4 parallel agent worktrees · lower is better",
                    left_panel={
                        "title": "Fresh worktree build time",
                        "subtitle": "omp-diff shared depot reuse vs. Cargo cold rebuild",
                        "y_label": "Build time (seconds · lower is better)",
                        "y_max": 1.6,
                        "y_ticks": [(0, "0s"), (0.4, "0.4s"), (0.8, "0.8s"), (1.2, "1.2s"), (1.6, "1.6s")],
                        "bar1_val": 0.191,
                        "bar1_value_text": "0.19 s",
                        "bar1_label": "Whizzler Depot",
                        "bar1_sub": "1.71× vs Forge · 4.49× vs Kache",
                        "bar1_hero": True,
                        "bar2_val": 1.346,
                        "bar2_value_text": "1.35 s",
                        "bar2_label": "Plain Cargo",
                        "bar2_sub": "Rebuilds every crate",
                        "callout": "-86%",
                        "callout_sub": "7.05× faster",
                    },
                    right_panel={
                        "title": "4-Worktree physical disk",
                        "subtitle": "ripgrep APFS deduplicated extents (parallel_4_edit)",
                        "y_label": "Physical APFS disk (MB · lower is better)",
                        "y_max": 700.0,
                        "y_ticks": [(0, "0"), (200, "200"), (400, "400"), (600, "600")],
                        "bar1_val": 285.1,
                        "bar1_value_text": "285 MB",
                        "bar1_label": "Whizzler Depot",
                        "bar1_sub": "0.78 s · 513 MB RAM (#1 of 4)",
                        "bar1_hero": True,
                        "bar2_val": 623.5,
                        "bar2_value_text": "624 MB",
                        "bar2_label": "Plain Cargo",
                        "bar2_sub": "4 separate target/ dirs (1.22 GB RAM)",
                        "callout": "-54%",
                        "callout_sub": "2.2× less disk",
                    },
                    footnote="ripgrep parallel_4_edit #1 on both speed (0.784 s vs 0.996 s Cargo / 1.006 s Forge) & RAM (513 vs 1,213 MB) · 52/52 PASS",
                )
            ),
            1200,
            640,
        )
    )

    # 5. Chart: Instant Edits, Agent Loops & Fast-Patching
    assets.append(
        (
            "bench-edits-replays.png",
            wrap_svg_html(
                render_horizontal_bars(
                    title="Instant edits & multi-worktree time",
                    subtitle="Incremental edits, zero-Cargo binary patching & agent loops · macOS ARM64 & Windows x86-64",
                    hero_label="Whizzler v2",
                    base_label="Baseline",
                    x_axis_label="Relative workflow time (lower is better · Baseline = 100%)",
                    x_max=118.0,
                    x_ticks=[(0, "0%"), (25, "25%"), (50, "50%"), (75, "75%"), (100, "100%")],
                    rows=[
                        {
                            "label": "parallel_4_edit · vs. Forge",
                            "sub": "ripgrep · #1 of 4 · 513 vs 1,213 MB RAM",
                            "hero": 77.93,
                            "base": 100.0,
                            "hero_text": "0.78 s",
                            "base_text": "1.01 s",
                            "callout": "1.28x",
                            "callout_sub": "-22% · -58% RAM vs Forge",
                        },
                        {
                            "label": "fresh_worktree · vs. Cargo",
                            "sub": "omp-diff · #1 of 4 · 1.71× vs Forge",
                            "hero": 14.19,
                            "base": 100.0,
                            "hero_text": "0.19 s",
                            "base_text": "1.35 s",
                            "callout": "7.05x",
                            "callout_sub": "-86% · 4.49× vs Kache",
                        },
                        {
                            "label": "Zero-Cargo PE64 fast-patch",
                            "sub": "Windows x86-64 · in-place edit",
                            "hero": 33.17,
                            "base": 100.0,
                            "hero_text": "118.4 ms",
                            "base_text": "357.0 ms",
                            "callout": "3.01x",
                            "callout_sub": "-67% faster",
                        },
                        {
                            "label": "Zero-Cargo Mach-O fast-patch",
                            "sub": "macOS ARM64 · 2.6 ms patch",
                            "hero": 54.98,
                            "base": 100.0,
                            "hero_text": "116 ms",
                            "base_text": "211 ms",
                            "callout": "1.82x",
                            "callout_sub": "-45% faster",
                        },
                        {
                            "label": "unchanged_test · vs. Cargo",
                            "sub": "ripgrep · #1 of 4 · beats Forge (54 ms)",
                            "hero": 54.64,
                            "base": 100.0,
                            "hero_text": "53 ms",
                            "base_text": "97 ms",
                            "callout": "1.83x",
                            "callout_sub": "-45% · 2.55× vs Kache",
                        },
                    ],
                    footnote="Plus omp-diff single_edit #1 of 4 (0.310 s vs 0.333 s Forge, 0.375 s Cargo) · ripgrep single_edit 0.658 s (1.25× vs Cargo, 1.98× vs Kache)",
                )
            ),
            1200,
            640,
        )
    )

    # 6. Table Card: Runtime Races
    assets.append(
        (
            "table-runtime-races.png",
            render_apple_table_card(
                eyebrow="Track B · Generated Code Runtime Races",
                caption="14 measured + 2 warmup interleaved medians · 100% SHA-256 bit-identical · WHIZZLER_STRICT=1",
                columns=[
                    {"label": "Workload", "width": "24%"},
                    {"label": "Cargo", "sub": "LLVM", "align": "right", "width": "12%"},
                    {"label": "Forge", "sub": "v0.2.3", "align": "right", "width": "12%"},
                    {"label": "Whizzler", "sub": "v2.0.0", "align": "right", "hero": True, "width": "14%"},
                    {"label": "vs. LLVM", "align": "right", "width": "11%"},
                    {"label": "Highlights", "width": "27%"},
                ],
                rows=[
                    [
                        {"kind": "title", "text": "Levenshtein (7,656 pairs)", "sub": "Apple M4 Pro · ARM64"},
                        {"text": "525.82 ms"},
                        {"text": "333.02 ms"},
                        {"kind": "hero_val", "text": "167.54 ms", "accent": True},
                        {"kind": "pill", "text": "3.14×", "tone": "grad"},
                        {"kind": "highlights", "items": [{"pill": "2.97× vs C", "tone": "blue"}, {"text": "1.99× vs Forge"}]},
                    ],
                    [
                        {"kind": "title", "text": "Levenshtein (7,656 pairs)", "sub": "Docker Linux x86-64 · core 0"},
                        {"text": "1,067.45 ms"},
                        {"text": "750.13 ms"},
                        {"kind": "hero_val", "text": "381.21 ms", "accent": True},
                        {"kind": "pill", "text": "2.80×", "tone": "grad"},
                        {"kind": "highlights", "items": [{"pill": "1.97× vs Forge", "tone": "blue"}, {"text": "Native musl · #1"}]},
                    ],
                    [
                        {"kind": "title", "text": "BFS Maze (250k solves)", "sub": "Docker Linux x86-64 · core 0"},
                        {"text": "198.71 ms"},
                        {"text": "230.76 ms"},
                        {"kind": "hero_val", "text": "86.51 ms", "accent": True},
                        {"kind": "pill", "text": "2.30×", "tone": "grad"},
                        {"kind": "highlights", "items": [{"pill": "Beats Rattle", "tone": "green"}, {"text": "Rattle 90.84 ms"}]},
                    ],
                    [
                        {"kind": "title", "text": "BFS Maze (250k solves)", "sub": "Apple M4 Pro · ARM64"},
                        {"text": "122.36 ms"},
                        {"text": "154.52 ms"},
                        {"kind": "hero_val", "text": "69.64 ms", "accent": True},
                        {"kind": "pill", "text": "1.76×", "tone": "blue"},
                        {"kind": "highlights", "items": [{"pill": "2.22× vs Forge", "tone": "blue"}, {"text": "Bit-identical trace"}]},
                    ],
                ],
                footer='<span><strong>clang -O3 (C)</strong> ARM64 Levenshtein: 497.09 ms · <strong>Rattle</strong> Linux x86-64 BFS: 90.84 ms</span><span class="footer-accent">4/4 #1 sweep · 100% SHA-256 parity</span>',
                height=442,
            ),
            1200,
            442,
        )
    )

    # 7. Table Card: 9-Kernel SIMD Auto-Vectorization
    assets.append(
        (
            "table-simd-kernels.png",
            render_apple_table_card(
                eyebrow="bench/assembly · Native SIMD Auto-Vectorization",
                caption="12 paired runs × 512 calls over 64 KB · 30,312/30,312 bit-identical (SHA-256: 868983bc)",
                columns=[
                    {"label": "Kernel", "width": "24%"},
                    {"label": "ARM64 LLVM", "sub": "23.1.5", "align": "right", "width": "14%"},
                    {"label": "ARM64 Whizzler", "sub": "v2.0.0 NEON", "align": "right", "hero": True, "width": "16%"},
                    {"label": "ARM64 Gain", "align": "right", "width": "16%"},
                    {"label": "Win x86-64 Gain", "align": "right", "width": "18%"},
                    {"label": "Paired Wins", "align": "right", "width": "12%"},
                ],
                rows=[
                    [
                        {"kind": "title", "text": "wz_find", "sub": "Byte scan"},
                        {"text": "17,111.7 ns"},
                        {"kind": "hero_val", "text": "670.0 ns", "accent": True},
                        {"kind": "pill", "text": "25.5×", "tone": "grad", "note": "-96.1%"},
                        {"kind": "pill", "text": "18.0×", "tone": "blue", "note": "-94.4%"},
                        {"kind": "pill", "text": "12 / 12", "tone": "green"},
                    ],
                    [
                        {"kind": "title", "text": "wz_delimiters", "sub": "CSV / JSON scan"},
                        {"text": "35,156 ns"},
                        {"kind": "hero_val", "text": "2,302 ns", "accent": True},
                        {"kind": "pill", "text": "15.3×", "tone": "blue", "note": "-93.5%"},
                        {"kind": "pill", "text": "71.4×", "tone": "grad", "note": "-98.6%"},
                        {"kind": "pill", "text": "12 / 12", "tone": "green"},
                    ],
                    [
                        {"kind": "title", "text": "wz_count", "sub": "Byte count"},
                        {"text": "9,267.5 ns"},
                        {"kind": "hero_val", "text": "865.9 ns", "accent": True},
                        {"kind": "pill", "text": "10.7×", "tone": "blue", "note": "-90.7%"},
                        {"kind": "pill", "text": "21.0×", "tone": "blue", "note": "-95.2%"},
                        {"kind": "pill", "text": "12 / 12", "tone": "green"},
                    ],
                    [
                        {"kind": "title", "text": "wz_digits", "sub": "ASCII digits"},
                        {"text": "8,745.7 ns"},
                        {"kind": "hero_val", "text": "1,126.3 ns", "accent": True},
                        {"kind": "pill", "text": "7.8×", "tone": "blue", "note": "-87.1%"},
                        {"kind": "pill", "text": "36.0×", "tone": "blue", "note": "-97.2%"},
                        {"kind": "pill", "text": "12 / 12", "tone": "green"},
                    ],
                    [
                        {"kind": "title", "text": "wz_sum", "sub": "Byte reduction"},
                        {"text": "3,422.7 ns"},
                        {"kind": "hero_val", "text": "798.0 ns", "accent": True},
                        {"kind": "pill", "text": "4.3×", "tone": "blue", "note": "-76.7%"},
                        {"kind": "pill", "text": "10.3×", "tone": "blue", "note": "-90.3%"},
                        {"kind": "pill", "text": "12 / 12", "tone": "green"},
                    ],
                    [
                        {"kind": "title", "text": "wz_min_plus", "sub": "Prefix min-plus"},
                        {"text": "55,058 ns"},
                        {"kind": "hero_val", "text": "53,681.6 ns", "accent": True},
                        {"kind": "pill", "text": "1.03×", "tone": "blue", "note": "-2.5%"},
                        {"kind": "pill", "text": "7.7×", "tone": "blue", "note": "-86.9%"},
                        {"kind": "pill", "text": "12 / 12", "tone": "green"},
                    ],
                ],
                footer='<span><strong>Library compile speed:</strong> 1.23× faster on ARM64 (53.69 vs 66.04 ms, -28% code size) · 1.44× faster on Windows x86-64 (90.69 vs 130.53 ms)</span><span class="footer-accent">Beats LLVM on 8 / 9 kernels on both OSes</span>',
                height=562,
            ),
            1200,
            562,
        )
    )

    # 8. Table Card: Cold Debug Builds
    assets.append(
        (
            "table-cold-debug.png",
            render_apple_table_card(
                eyebrow="Track A · 4-Way Cold Debug Builds & Peak RAM",
                caption="Apple M4 Pro (14 cores · 24 GB) · Isolated caches · Tool defaults · 0 LLVM fallbacks",
                columns=[
                    {"label": "Repository", "width": "20%"},
                    {"label": "Cargo", "sub": "LLVM", "align": "right", "width": "11%"},
                    {"label": "Kache", "sub": "2.5.1", "align": "right", "width": "11%"},
                    {"label": "Forge", "sub": "v0.2.3", "align": "right", "width": "11%"},
                    {"label": "Whizzler", "sub": "v2.0.0", "align": "right", "hero": True, "width": "13%"},
                    {"label": "Peak RAM", "align": "right", "width": "12%"},
                    {"label": "Highlights", "width": "22%"},
                ],
                rows=[
                    [
                        {"kind": "title", "text": "helix", "sub": "Heavy · 358 crates"},
                        {"text": "20.82 s"},
                        {"text": "27.79 s"},
                        {"text": "13.43 s"},
                        {"kind": "hero_val", "text": "17.40 s", "accent": True},
                        {"kind": "pill", "text": "475 MB", "tone": "grad"},
                        {"kind": "highlights", "items": [{"pill": "-67% vs Forge", "tone": "green"}, {"text": "61.6s CPU"}]},
                    ],
                    [
                        {"kind": "title", "text": "just", "sub": "Large · 109 crates"},
                        {"text": "6.74 s"},
                        {"text": "9.55 s"},
                        {"text": "4.55 s"},
                        {"kind": "hero_val", "text": "6.74 s", "accent": True},
                        {"kind": "pill", "text": "415 MB", "tone": "blue"},
                        {"kind": "highlights", "items": [{"pill": "-38% vs Forge", "tone": "green"}, {"text": "-27% disk"}]},
                    ],
                    [
                        {"kind": "title", "text": "omp-diff", "sub": "Small tier · debug"},
                        {"text": "1.14 s"},
                        {"text": "1.82 s"},
                        {"text": "0.84 s"},
                        {"kind": "hero_val", "text": "1.26 s", "accent": True},
                        {"kind": "pill", "text": "265 MB", "tone": "blue"},
                        {"kind": "highlights", "items": [{"pill": "#1 RSS", "tone": "green"}, {"text": "1.45× vs Kache"}]},
                    ],
                    [
                        {"kind": "title", "text": "ripgrep", "sub": "Medium · 46 crates"},
                        {"text": "3.46 s"},
                        {"text": "5.58 s"},
                        {"text": "2.83 s"},
                        {"kind": "hero_val", "text": "4.48 s", "accent": True},
                        {"kind": "pill", "text": "384 MB", "tone": "blue"},
                        {"kind": "highlights", "items": [{"pill": "#1 RSS", "tone": "green"}, {"text": "8.1s CPU"}]},
                    ],
                ],
                footer='<span><strong>Peak RAM clean sweep (#1 on 4/4 debug &amp; release):</strong> 475 MB debug (vs 1,244 MB Cargo, 1,452 MB Forge) · 454 MB release (vs 1.75–1.78 GB)</span><span class="footer-accent">-62% to -74% RAM</span>',
                height=442,
            ),
            1200,
            442,
        )
    )

    # 9. Table Card: Worktrees, Instant Edits & Millisecond Replays
    assets.append(
        (
            "table-worktree-edits.png",
            render_apple_table_card(
                eyebrow="Worktrees, Instant Edits & Millisecond Replays",
                caption="Apple M4 Pro (omp-diff & ripgrep Debug defaults) + macOS ARM64 & Windows x86-64 fast-patch",
                columns=[
                    {"label": "Workflow", "width": "23%"},
                    {"label": "Cargo", "sub": "LLVM", "align": "right", "width": "11%"},
                    {"label": "Kache", "sub": "2.5.1", "align": "right", "width": "10%"},
                    {"label": "Forge", "sub": "v0.2.3", "align": "right", "width": "10%"},
                    {"label": "Whizzler", "sub": "v2.0.0", "align": "right", "hero": True, "width": "14%"},
                    {"label": "Highlights", "width": "32%"},
                ],
                rows=[
                    [
                        {"kind": "title", "text": "omp-diff fresh_worktree", "sub": "Small · new checkout"},
                        {"text": "1.346 s"},
                        {"text": "0.858 s"},
                        {"text": "0.326 s"},
                        {"kind": "hero_val", "text": "0.191 s", "accent": True},
                        {"kind": "highlights", "items": [{"pill": "7.05× vs Cargo", "tone": "grad"}, {"pill": "1.71× vs Forge", "tone": "blue"}, {"pill": "#1 of 4", "tone": "green"}]},
                    ],
                    [
                        {"kind": "title", "text": "omp-diff single_edit", "sub": "Small · warm edit"},
                        {"text": "0.375 s"},
                        {"text": "0.816 s"},
                        {"text": "0.333 s"},
                        {"kind": "hero_val", "text": "0.310 s", "accent": True},
                        {"kind": "highlights", "items": [{"pill": "#1 of 4", "tone": "grad"}, {"pill": "1.21× vs Cargo", "tone": "blue"}, {"pill": "2.63× vs Kache", "tone": "blue"}]},
                    ],
                    [
                        {"kind": "title", "text": "ripgrep unchanged_test", "sub": "Medium · no-op check"},
                        {"text": "0.097 s"},
                        {"text": "0.135 s"},
                        {"text": "0.054 s"},
                        {"kind": "hero_val", "text": "0.053 s", "accent": True},
                        {"kind": "highlights", "items": [{"pill": "#1 of 4", "tone": "grad"}, {"pill": "1.83× vs Cargo", "tone": "blue"}, {"pill": "2.55× vs Kache", "tone": "blue"}]},
                    ],
                    [
                        {"kind": "title", "text": "ripgrep parallel_4_edit", "sub": "4 concurrent worktrees"},
                        {"text": "0.996 s"},
                        {"text": "3.690 s"},
                        {"text": "1.006 s"},
                        {"kind": "hero_val", "text": "0.784 s", "accent": True},
                        {"kind": "highlights", "items": [{"pill": "#1 speed & RAM", "tone": "grad"}, {"pill": "-58% RAM", "tone": "green"}, {"pill": "-54% disk", "tone": "green"}]},
                    ],
                    [
                        {"kind": "title", "text": "ripgrep single_edit", "sub": "Medium · warm edit"},
                        {"text": "0.824 s"},
                        {"text": "1.301 s"},
                        {"text": "0.461 s"},
                        {"kind": "hero_val", "text": "0.658 s", "accent": True},
                        {"kind": "highlights", "items": [{"pill": "1.25× vs Cargo", "tone": "blue"}, {"pill": "1.98× vs Kache", "tone": "blue"}, {"text": "362 MB RAM"}]},
                    ],
                    [
                        {"kind": "title", "text": "ripgrep same_size_mtime", "sub": "Content-hashed correctness"},
                        {"text": "FAIL", "muted": True},
                        {"text": "FAIL", "muted": True},
                        {"text": "FAIL", "muted": True},
                        {"kind": "hero_val", "text": "1.007 s PASS", "accent": True},
                        {"kind": "highlights", "items": [{"pill": "Only tool PASS", "tone": "grad"}, {"pill": "52/52 PASS", "tone": "green"}]},
                    ],
                    [
                        {"kind": "title", "text": "Zero-Cargo fast-patch", "sub": "ARM64 Mach-O · Win PE64"},
                        {"text": "211 / 357.0 ms"},
                        {"text": "—", "muted": True},
                        {"text": "—", "muted": True},
                        {"kind": "hero_val", "text": "116 / 118.4 ms", "accent": True},
                        {"kind": "highlights", "items": [{"pill": "1.82× ARM64", "tone": "blue"}, {"pill": "3.01× PE64", "tone": "blue"}, {"text": "2.6 ms patch"}]},
                    ],
                ],
                footer='<span><strong>Worktree Peak RAM (#1 of 4):</strong> 789 MB max vs 1,213 MB Forge, 1,232 MB Cargo, 1,253 MB Kache (-35%)</span><span class="footer-accent">0 LLVM fallbacks</span>',
                height=610,
            ),
            1200,
            610,
        )
    )

    # 9b. Table Card: Wave 2B Real-World Apps (ripgrep 16.0.0 & serde_json)
    assets.append(
        (
            "table-real-world-apps.png",
            render_apple_table_card(
                eyebrow="Wave 2B · Real-World Release Apps (bench/crates.py)",
                caption="Apple M4 Pro · 0 LLVM fallbacks · ripgrep 16.0.0 (8 workloads) & serde_json (12 workloads)",
                columns=[
                    {"label": "Application / Workload", "width": "32%"},
                    {"label": "Cargo", "sub": "LLVM", "align": "right", "width": "14%"},
                    {"label": "Whizzler", "sub": "v2.0.0", "align": "right", "hero": True, "width": "15%"},
                    {"label": "Delta", "align": "right", "width": "13%"},
                    {"label": "Notes", "width": "26%"},
                ],
                rows=[
                    [
                        {"kind": "title", "text": "ripgrep 16.0.0 · 8-workload total", "sub": "Lower is faster (ms)"},
                        {"text": "585.7 ms"},
                        {"kind": "hero_val", "text": "580.1 ms", "accent": True},
                        {"kind": "pill", "text": "Beats LLVM", "tone": "grad"},
                        {"kind": "highlights", "items": [{"pill": "+1.0% overall", "tone": "green"}, {"text": "4/8 wins"}]},
                    ],
                    [
                        {"kind": "title", "text": "ripgrep · No match / Literal / Unicode", "sub": "PhantomData · \\w · Literal -i"},
                        {"text": "82.0 / 84.3 ms"},
                        {"kind": "hero_val", "text": "77.8 / 80.9 ms", "accent": True},
                        {"kind": "pill", "text": "+5.1% peak", "tone": "blue"},
                        {"kind": "highlights", "items": [{"text": "\\w +2.2% · -i +1.4%"}]},
                    ],
                    [
                        {"kind": "title", "text": "ripgrep · Alt / Class / -n / --files", "sub": "Remaining 4 workloads"},
                        {"text": "21.3–81.0 ms"},
                        {"kind": "hero_val", "text": "22.2–82.1 ms"},
                        {"kind": "pill", "text": "-0.9% to -4.5%", "tone": "slate"},
                        {"kind": "highlights", "items": [{"text": "Within 2.1 ms of LLVM"}]},
                    ],
                    [
                        {"kind": "title", "text": "serde_json · canada.json Struct stringify", "sub": "Higher is faster (MB/s)"},
                        {"text": "880 MB/s"},
                        {"kind": "hero_val", "text": "940 MB/s", "accent": True},
                        {"kind": "pill", "text": "+6.8%", "tone": "grad"},
                        {"kind": "highlights", "items": [{"pill": "Beats LLVM", "tone": "green"}, {"text": "json-benchmark"}]},
                    ],
                    [
                        {"kind": "title", "text": "serde_json · Struct & DOM parse (6)", "sub": "canada · twitter · citm_catalog"},
                        {"text": "700–1,690 MB/s"},
                        {"kind": "hero_val", "text": "540–940 MB/s"},
                        {"kind": "pill", "text": "0.43–0.81×", "tone": "slate"},
                        {"kind": "highlights", "items": [{"text": "canada 790/540 · twitter 940/590"}]},
                    ],
                    [
                        {"kind": "title", "text": "serde_json · Other stringify (5)", "sub": "twitter & citm Struct/DOM · canada DOM"},
                        {"text": "1,320–1,880 MB/s"},
                        {"kind": "hero_val", "text": "810–1,340 MB/s"},
                        {"kind": "pill", "text": "0.59–0.72×", "tone": "slate"},
                        {"kind": "highlights", "items": [{"text": "twitter 1.2–1.34 · citm 0.99–1.12 GB/s"}]},
                    ],
                ],
                footer='<span><strong>Wave 2B Parity:</strong> ripgrep 16.0.0 beats LLVM in aggregate (580.1 vs 585.7 ms) · serde_json canada.json Struct stringify +6.8%</span><span class="footer-accent">0 LLVM fallbacks</span>',
                height=562,
            ),
            1200,
            562,
        )
    )

    # 10. Bento Card: Proven Correct Verification
    assets.append(
        (
            "table-verification.png",
            render_verification_bento(),
            1200,
            382,
        )
    )

    # 11. Hero Banner: Apple Keynote light-style 4-tile banner for README.md
    assets.append(
        (
            "hero-whizzler.png",
            render_hero_banner(),
            1200,
            600,
        )
    )

    return assets


def render_hero_banner() -> str:
    """Build a 1200x600 Apple Keynote light-style hero banner with 4 minimal two-line tiles."""
    icon_svg = (OUT_DIR / "whizzler-icon.svg").read_text(encoding="utf-8")
    icon_inline = icon_svg.replace('width="1024" height="1024"', 'width="44" height="44"')

    tiles = [
        ("3.14×", "Faster than LLVM", "tile-indigo"),
        ("2.30×", "BFS · beats Rattle", "tile-blue"),
        ("67%", "Faster incremental builds", "tile-green"),
        ("0.20 s", "Fresh worktrees", "tile-teal"),
    ]
    tile_html = []
    for num, label, cls in tiles:
        tile_html.append(
            f"""
            <div class="tile">
              <div class="tile-num {cls}">{html.escape(num)}</div>
              <div class="tile-label">{html.escape(label)}</div>
            </div>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px;
    height: 600px;
    overflow: hidden;
    background: #F5F5F7;
    font-family: {FONT_STACK};
    color: #1D1D1F;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .stage {{
    position: relative;
    width: 1200px;
    height: 600px;
    padding: 40px 56px 34px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    background:
      radial-gradient(720px 300px at 50% 18%, rgba(77, 87, 245, 0.08) 0%, rgba(54, 189, 248, 0.045) 45%, rgba(245, 245, 247, 0) 75%),
      linear-gradient(180deg, #FBFBFD 0%, #F5F5F7 100%);
  }}
  .brand-row {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .brand-icon {{
    width: 44px;
    height: 44px;
    display: flex;
    align-items: center;
    justify-content: center;
    filter: drop-shadow(0 6px 14px rgba(0, 0, 0, 0.14));
  }}
  .brand-name {{
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.028em;
    color: #1D1D1F;
  }}
  .brand-pill {{
    margin-left: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #3652E1;
    background: #EAEEFF;
    border: 1px solid #D6DEFF;
  }}
  .headline-wrap {{
    text-align: center;
  }}
  h1 {{
    font-size: 62px;
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -0.042em;
    color: #1D1D1F;
  }}
  .grad-line {{
    display: block;
    background: linear-gradient(90deg, #1DA8E8 0%, #3E63F4 48%, #6E2CF4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .sub {{
    margin-top: 14px;
    font-size: 19px;
    font-weight: 450;
    line-height: 1.35;
    letter-spacing: -0.012em;
    color: #6E6E73;
  }}
  .sub strong {{
    color: #1D1D1F;
    font-weight: 600;
  }}
  .tiles {{
    width: 100%;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 18px;
  }}
  .tile {{
    background: #FFFFFF;
    border: 1px solid #E5E5EA;
    border-radius: 18px;
    padding: 24px 24px 22px;
    text-align: left;
    box-shadow: 0 2px 14px rgba(0, 0, 0, 0.04);
  }}
  .tile-num {{
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.04;
    font-variant-numeric: tabular-nums;
  }}
  .tile-blue {{
    background: linear-gradient(90deg, #1DA8E8 0%, #3E63F4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .tile-teal {{
    background: linear-gradient(90deg, #0D946B 0%, #0EA5E9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .tile-indigo {{
    background: linear-gradient(90deg, #2563EB 0%, #6E2CF4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .tile-green {{
    background: linear-gradient(90deg, #059669 0%, #10B981 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .tile-label {{
    margin-top: 10px;
    font-size: 16.5px;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #1D1D1F;
  }}
  .bottom-row {{
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
  }}
  .cmd-pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 11px 20px;
    border-radius: 12px;
    background: #FFFFFF;
    border: 1px solid #E5E5EA;
    box-shadow: 0 1px 6px rgba(0, 0, 0, 0.03);
    font-family: ui-monospace, "SF Mono", SFMono-Regular, Menlo, monospace;
    font-size: 13.5px;
    white-space: nowrap;
  }}
  .cmd-prompt {{ color: #4D57F5; font-weight: 700; }}
  .cmd-main {{ color: #1D1D1F; font-weight: 650; }}
  .cmd-comment {{ color: #86868B; }}
  .platforms {{
    font-size: 13px;
    font-weight: 500;
    color: #86868B;
    letter-spacing: 0.005em;
    white-space: nowrap;
  }}
</style>
</head>
<body>
  <div class="stage">
    <div class="brand-row">
      <div class="brand-icon">{icon_inline}</div>
      <span class="brand-name">Whizzler</span>
      <span class="brand-pill">v1.0 · Zero LLVM</span>
    </div>

    <div class="headline-wrap">
      <h1>
        Hot-reload Rust in debug.
        <span class="grad-line">3× faster runtimes in release.</span>
      </h1>
      <p class="sub">
        Drop-in replacement for <strong>cargo</strong>.
      </p>
    </div>

    <div class="tiles">
      {"".join(tile_html)}
    </div>

    <div class="bottom-row">
      <div class="cmd-pill">
        <span class="cmd-prompt">$</span>
        <span class="cmd-main">whizzler build --release</span>
        <span class="cmd-comment"># drop-in cargo</span>
      </div>
      <div class="platforms">macOS · Linux · Windows · Apache 2.0</div>
    </div>
  </div>
</body>
</html>
"""


def render_png(chrome: str, html_doc: str, out_path: Path, width: int, height: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wz-chart-") as tmp:
        html_path = Path(tmp) / "chart.html"
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--screenshot={out_path}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"Chrome failed rendering {out_path.name} (rc={res.returncode}):\n{res.stderr}"
            )


def main() -> int:
    chrome = find_chrome()
    assets = build_assets()
    for name, html_doc, width, height in assets:
        out_path = OUT_DIR / name
        render_png(chrome, html_doc, out_path, width, height)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"wrote {out_path.relative_to(ROOT)} ({width*2}x{height*2}, {size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
