//! The self-contained HTML report (D4.4: inline CSS, no script).

use super::report::{ClockReport, hit_percent};

/// The entity standing for `ch` in HTML text and attribute values, if it needs one.
fn entity_for(ch: char) -> Option<&'static str> {
    Some(match ch {
        '&' => "&amp;",
        '<' => "&lt;",
        '>' => "&gt;",
        '"' => "&quot;",
        '\'' => "&#39;",
        _ => return None,
    })
}

fn escape(text: &str) -> String {
    text.chars().fold(String::with_capacity(text.len()), |mut out, ch| {
        match entity_for(ch) {
            Some(entity) => out.push_str(entity),
            None => out.push(ch),
        }
        out
    })
}

const STYLE: &str = "body{font:14px/1.4 system-ui,sans-serif;margin:2rem;color:#1d1d1f;background:#fff}\
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:1.6rem}table{border-collapse:collapse}\
td,th{padding:2px 10px;text-align:left}td.n{text-align:right;font-variant-numeric:tabular-nums}\
.bar{height:10px;background:#4a6fa5;border-radius:2px}\
@media (prefers-color-scheme:dark){body{background:#161618;color:#e8e8ea}.bar{background:#7d9fd3}}";

pub fn timeline_html_page(report: &ClockReport) -> String {
    let widest = report.crates.iter().map(|c| c.ms).max().unwrap_or(0).max(1);
    let mut out = format!(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>whizzler timeline</title>\
         <style>{STYLE}</style></head><body>\n<h1>whizzler timeline</h1>\n"
    );
    out += &format!(
        "<h2>crates (top {})</h2>\n<table><tr><th>crate</th><th>ms</th><th>fe</th><th>be</th><th>lto</th><th>link</th><th>backend</th><th>hits</th><th></th></tr>\n",
        report.crates.len()
    );
    for c in &report.crates {
        let width = c.ms * 300 / widest;
        out += &format!(
            "<tr><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td>{}</td><td class=\"n\">{}/{}</td>\
             <td><div class=\"bar\" style=\"width:{width}px\"></div></td></tr>\n",
            escape(&c.krate),
            c.ms,
            c.frontend_ms,
            c.backend_ms,
            c.lto_ms,
            c.link_ms,
            escape(&c.backend),
            c.hits,
            c.units
        );
    }
    out += "</table>\n<h2>phases</h2>\n<table>\n";
    for (phase, ms) in &report.phases {
        out += &format!("<tr><td>{}</td><td class=\"n\">{ms} ms</td></tr>\n", escape(phase));
    }
    out += &format!("</table>\n<h2>critical path ({} ms)</h2>\n<p>", report.critical_ms);
    out += &report.critical_path.iter().map(|k| escape(k)).collect::<Vec<_>>().join(" &rarr; ");
    out += &format!(
        "</p>\n<h2>depot hits {}/{} ({}%)</h2>\n",
        report.hits,
        report.units,
        hit_percent(report)
    );
    if let Some((ms, exit)) = report.build {
        out += &format!("<p>build {ms} ms, exit {exit}</p>\n");
    }
    out += "</body></html>\n";
    out
}

#[cfg(test)]
mod tests {
    use super::super::report::build_report;
    use super::super::tsv::{FIXTURE_LOG, read_tape};
    use super::*;

    #[test]
    fn html_escape_covers_the_five_specials() {
        assert_eq!(escape(r#"a&b<c>d"e'f é"#), "a&amp;b&lt;c&gt;d&quot;e&#39;f é");
        assert_eq!(escape(""), "");
    }

    #[test]
    fn html_is_self_contained_and_escaped() {
        let mut report = build_report(&read_tape(FIXTURE_LOG), 0);
        report.crates[0].krate = "<evil>".into();
        let html = timeline_html_page(&report);
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(!html.contains("<script"));
        for expected in ["<style>", "&lt;evil&gt;", "critical path (900 ms)", "depot hits 1/3 (33%)"] {
            assert!(html.contains(expected), "expected timeline HTML to contain {expected}");
        }
    }
}
