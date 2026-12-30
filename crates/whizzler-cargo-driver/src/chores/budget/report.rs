//! Text, JSON, and self-contained HTML rendering for `whizzler budget`.

use super::BudgetReport;

pub fn render_text(rep: &BudgetReport) -> String {
    let mut out = format!(
        "crates (top {} of {}, {} finding(s){})\n",
        rep.crates.len(),
        rep.crates_total,
        rep.findings.len(),
        if rep.timeline_loaded { ", timeline joined" } else { "" }
    );
    for c in &rep.crates {
        let timed = match &c.timing {
            Some(t) => format!(
                "  {} ms (fe {} / be {} / link {}){}",
                t.ms,
                t.frontend_ms,
                t.backend_ms,
                t.link_ms,
                if c.on_critical_path { " [critical]" } else { "" }
            ),
            None => String::new(),
        };
        out += &format!(
            "  {:>7}  `{}`  files={}  loc={}  rdeps={}  fanout={}  leaks={}{timed}\n",
            c.score,
            c.name,
            c.rs_files,
            c.loc,
            c.transitive_rdeps,
            c.pub_fanout,
            c.rmeta_leaks
        );
    }
    if !rep.findings.is_empty() {
        out += "findings\n";
        for f in &rep.findings {
            out += &format!("  {}  ({})\n", f.lock_key(), f.detail);
        }
    }
    out
}

pub fn render_json(rep: &BudgetReport) -> serde_json::Value {
    serde_json::json!({
        "root": rep.root.display().to_string(),
        "timeline_loaded": rep.timeline_loaded,
        "crates_total": rep.crates_total,
        "crates": rep.crates.iter().map(|c| serde_json::json!({
            "crate": c.name,
            "dir": c.rel_dir,
            "score": c.score,
            "rs_files": c.rs_files,
            "loc": c.loc,
            "pub_items": c.pub_items,
            "direct_rdeps": c.direct_rdeps,
            "transitive_rdeps": c.transitive_rdeps,
            "pub_fanout": c.pub_fanout,
            "rmeta_leaks": c.rmeta_leaks,
            "alloc_in_loop": c.alloc_in_loop,
            "unfinished": c.unfinished,
            "proc_macro": c.proc_macro,
            "on_critical_path": c.on_critical_path,
            "timing": c.timing.as_ref().map(|t| serde_json::json!({
                "ms": t.ms,
                "frontend_ms": t.frontend_ms,
                "backend_ms": t.backend_ms,
                "lto_ms": t.lto_ms,
                "link_ms": t.link_ms,
                "units": t.units,
                "hits": t.hits,
            })),
        })).collect::<Vec<_>>(),
        "findings": rep.findings.iter().map(|f| serde_json::json!({
            "key": f.lock_key(),
            "kind": f.kind,
            "crate": f.krate,
            "path": f.rel_path,
            "item": f.item,
            "detail": f.detail,
        })).collect::<Vec<_>>(),
    })
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

const STYLE: &str = "body{font:14px/1.4 system-ui,sans-serif;margin:2rem;color:#1d1d1f;background:#fff}\
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:1.6rem}table{border-collapse:collapse}\
td,th{padding:2px 10px;text-align:left}td.n{text-align:right;font-variant-numeric:tabular-nums}\
.bar{height:10px;background:#4a6fa5;border-radius:2px}\
@media (prefers-color-scheme:dark){body{background:#161618;color:#e8e8ea}.bar{background:#7d9fd3}}";

pub fn render_html(rep: &BudgetReport) -> String {
    let max_score = rep.crates.iter().map(|c| c.score).max().unwrap_or(0).max(1);
    let mut out = format!(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>whizzler budget</title>\
         <style>{STYLE}</style></head><body>\n<h1>whizzler budget</h1>\n\
         <h2>crates (top {} of {})</h2>\n\
         <table><tr><th>crate</th><th>score</th><th>files</th><th>loc</th><th>rdeps</th><th>fanout</th><th>leaks</th><th>ms</th><th></th></tr>\n",
        rep.crates.len(),
        rep.crates_total
    );
    for c in &rep.crates {
        let width = c.score * 240 / max_score;
        let ms_cell = c.timing.as_ref().map_or_else(|| "-".to_string(), |t| t.ms.to_string());
        out += &format!(
            "<tr><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td>\
             <td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td>\
             <td><div class=\"bar\" style=\"width:{width}px\"></div></td></tr>\n",
            escape(&c.name),
            c.score,
            c.rs_files,
            c.loc,
            c.transitive_rdeps,
            c.pub_fanout,
            c.rmeta_leaks,
            ms_cell
        );
    }
    out += "</table>\n";
    if !rep.findings.is_empty() {
        out += &format!("<h2>findings ({})</h2>\n<table><tr><th>key</th><th>detail</th></tr>\n", rep.findings.len());
        for f in &rep.findings {
            out += &format!("<tr><td>{}</td><td>{}</td></tr>\n", escape(&f.lock_key()), escape(&f.detail));
        }
        out += "</table>\n";
    }
    out += "</body></html>\n";
    out
}
