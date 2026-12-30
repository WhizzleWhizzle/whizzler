//! Builds the timeline report from parsed rows, and renders text and JSON.

use std::collections::{BTreeMap, HashMap};

use super::tsv::{ClockMark, ClockTape};

/// Time spent on one crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrateTime {
    pub krate: String,
    pub ms: u64,
    pub frontend_ms: u64,
    pub backend_ms: u64,
    pub lto_ms: u64,
    pub link_ms: u64,
    pub units: u32,
    pub hits: u32,
    pub backend: String,
}

/// The whole report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClockReport {
    pub crates: Vec<CrateTime>,
    pub crates_total: usize,
    pub phases: Vec<(String, u64)>,
    pub critical_ms: u64,
    pub critical_path: Vec<String>,
    pub hits: u32,
    pub units: u32,
    pub cc_files: u32,
    pub cc_hits: u32,
    pub build: Option<(u64, i32)>,
    pub patches: Vec<(u64, u64, u32)>,
    pub skipped: usize,
}

fn ms(us: u64) -> u64 {
    us / 1000
}

/// One unit's span, for the critical path.
#[derive(Clone)]
struct Span {
    krate: String,
    start: u64,
    end: u64,
}

#[derive(Clone, Default)]
struct PhaseAccum {
    backend_us: u64,
    lto_us: u64,
    link_us: u64,
}

impl PhaseAccum {
    fn record(&mut self, phase: &str, us: u64) {
        match phase {
            "backend" => self.backend_us += us,
            "lto" => self.lto_us += us,
            "link" => self.link_us += us,
            _ => {}
        }
    }
}

struct UnitRecord {
    krate: String,
    us: u64,
    hit: bool,
    backend: String,
    phases: PhaseAccum,
}

/// Builds the report; `limit` 0 keeps every crate.
pub fn build_report(tape: &ClockTape, limit: usize) -> ClockReport {
    let mut phases: BTreeMap<String, u64> = BTreeMap::new();
    let mut spans = Vec::new();
    let (mut hits, mut units, mut cc_files, mut cc_hits) = (0, 0, 0, 0);
    let mut build = None;
    let mut patches = Vec::new();
    let mut plugin_only: BTreeMap<String, u64> = BTreeMap::new();
    let mut plugin_only_phases: BTreeMap<String, PhaseAccum> = BTreeMap::new();
    let mut unit_records: Vec<UnitRecord> = Vec::new();
    let mut tag_to_unit: HashMap<String, usize> = HashMap::new();

    // Pass 1: collect units (and their tags) plus non-phase marks.
    // Plugin `phase` rows can precede their `unit` row, so correlation runs in pass 2.
    for mark in &tape.marks {
        match mark {
            ClockMark::Unit { krate, start_us, end_us, hit, backend, tag, .. } => {
                let us = end_us.saturating_sub(*start_us);
                let idx = unit_records.len();
                if let Some(t) = tag {
                    tag_to_unit.insert(t.clone(), idx);
                }
                unit_records.push(UnitRecord {
                    krate: krate.clone(),
                    us,
                    hit: *hit,
                    backend: backend.clone(),
                    phases: PhaseAccum::default(),
                });
                units += 1;
                if *hit {
                    hits += 1;
                }
                spans.push(Span { krate: krate.clone(), start: *start_us, end: *end_us });
            }
            ClockMark::Phase { .. } => {}
            ClockMark::Work { kind, us, .. } => *phases.entry(kind.clone()).or_default() += us,
            ClockMark::Delta { diff_us, lower_us, codegen_us, .. } => {
                *phases.entry("delta".to_string()).or_default() += diff_us + lower_us + codegen_us;
            }
            ClockMark::Snapshot { .. } | ClockMark::CcIdentity { .. } => {}
            ClockMark::Cc { end_us, start_us, hit, .. } => {
                cc_files += 1;
                cc_hits += u32::from(*hit);
                *phases.entry("c/c++".to_string()).or_default() += end_us.saturating_sub(*start_us);
            }
            ClockMark::Build { start_us, end_us, exit } => build = Some((ms(end_us.saturating_sub(*start_us)), *exit)),
            ClockMark::Patch { compile_us, patch_us, roots } => patches.push((ms(*compile_us), ms(*patch_us), *roots)),
        }
    }

    // Pass 2: correlate `phase` rows to their tagged unit, falling back to crate name.
    let mut fallback_phases: BTreeMap<String, PhaseAccum> = BTreeMap::new();
    for mark in &tape.marks {
        if let ClockMark::Phase { krate, phase, start_us, end_us, tag } = mark {
            let us = end_us.saturating_sub(*start_us);
            *phases.entry(phase.clone()).or_default() += us;
            *plugin_only.entry(krate.clone()).or_default() += us;
            plugin_only_phases.entry(krate.clone()).or_default().record(phase, us);
            if let Some(t) = tag {
                if let Some(&idx) = tag_to_unit.get(t) {
                    unit_records[idx].phases.record(phase, us);
                }
            } else {
                fallback_phases.entry(krate.clone()).or_default().record(phase, us);
            }
        }
    }

    let mut crates: BTreeMap<String, CrateTime> = BTreeMap::new();
    for u in &unit_records {
        let unit_ms = ms(u.us);
        let be_ms = ms(u.phases.backend_us);
        let lto_ms = ms(u.phases.lto_us);
        let link_ms = ms(u.phases.link_us);
        let fe_ms = if u.hit { 0 } else { unit_ms.saturating_sub(be_ms + lto_ms + link_ms) };
        let entry = crates.entry(u.krate.clone()).or_insert_with(|| CrateTime {
            krate: u.krate.clone(),
            ms: 0,
            frontend_ms: 0,
            backend_ms: 0,
            lto_ms: 0,
            link_ms: 0,
            units: 0,
            hits: 0,
            backend: u.backend.clone(),
        });
        entry.ms += unit_ms;
        entry.frontend_ms += fe_ms;
        entry.backend_ms += be_ms;
        entry.lto_ms += lto_ms;
        entry.link_ms += link_ms;
        entry.units += 1;
        if u.hit {
            entry.hits += 1;
        }
    }
    for (krate, acc) in fallback_phases {
        if let Some(entry) = crates.get_mut(&krate) {
            let be_ms = ms(acc.backend_us);
            let lto_ms = ms(acc.lto_us);
            let link_ms = ms(acc.link_us);
            entry.backend_ms += be_ms;
            entry.lto_ms += lto_ms;
            entry.link_ms += link_ms;
            entry.frontend_ms = entry.frontend_ms.saturating_sub(be_ms + lto_ms + link_ms);
        }
    }

    // Logs without binary rows (plugin only) still get per-crate times.
    if crates.is_empty() {
        for (krate, us) in plugin_only {
            let acc = plugin_only_phases.get(&krate).cloned().unwrap_or_default();
            let total_ms = ms(us);
            let be_ms = ms(acc.backend_us);
            let lto_ms = ms(acc.lto_us);
            let link_ms = ms(acc.link_us);
            crates.insert(
                krate.clone(),
                CrateTime {
                    krate,
                    ms: total_ms,
                    frontend_ms: total_ms.saturating_sub(be_ms + lto_ms + link_ms),
                    backend_ms: be_ms,
                    lto_ms,
                    link_ms,
                    units: 0,
                    hits: 0,
                    backend: "whizzler".into(),
                },
            );
        }
    }
    let mut crates: Vec<CrateTime> = crates.into_values().collect();
    crates.sort_by(|a, b| b.ms.cmp(&a.ms).then_with(|| a.krate.cmp(&b.krate)));
    let crates_total = crates.len();
    if limit > 0 {
        crates.truncate(limit);
    }
    let (critical_ms, critical_path) = critical_chain(&spans);
    ClockReport {
        crates,
        crates_total,
        phases: phases.into_iter().map(|(k, us)| (k, ms(us))).collect(),
        critical_ms,
        critical_path,
        hits,
        units,
        cc_files,
        cc_hits,
        build,
        patches,
        skipped: tape.skipped,
    }
}

/// Approximates the critical path: from the unit that ends last, repeatedly step to
/// the latest-ending unit that finished before the current one started.
fn critical_chain(spans: &[Span]) -> (u64, Vec<String>) {
    let Some(mut current) = spans.iter().max_by_key(|s| s.end).cloned() else { return (0, Vec::new()) };
    let mut chain = vec![current.clone()];
    while let Some(prev) = spans.iter().filter(|s| s.end <= current.start).max_by_key(|s| s.end) {
        current = prev.clone();
        chain.push(current.clone());
    }
    chain.reverse();
    let total = chain.iter().map(|s| ms(s.end.saturating_sub(s.start))).sum();
    (total, chain.into_iter().map(|s| s.krate).collect())
}

pub fn hit_percent(report: &ClockReport) -> u64 {
    if report.units == 0 { 0 } else { u64::from(report.hits) * 100 / u64::from(report.units) }
}

pub fn render_text(report: &ClockReport) -> String {
    let mut out = format!("crates (top {})\n", report.crates.len());
    for c in &report.crates {
        let hits = if c.units > 0 { format!("  {}/{} hit", c.hits, c.units) } else { String::new() };
        out += &format!("  {:>8} ms  `{}`  {}{hits}\n", c.ms, c.krate, c.backend);
    }
    out += "phases\n";
    for (phase, ms) in &report.phases {
        out += &format!("  {:>8} ms  {phase}\n", ms);
    }
    let has_breakdown = report.crates.iter().any(|c| c.backend_ms > 0 || c.lto_ms > 0 || c.link_ms > 0);
    if has_breakdown {
        out += "crate phases\n";
        for c in &report.crates {
            if c.ms == 0 {
                continue;
            }
            out += &format!(
                "  `{}`  fe {} ms  be {} ms  lto {} ms  link {} ms\n",
                c.krate, c.frontend_ms, c.backend_ms, c.lto_ms, c.link_ms
            );
        }
    }
    out += &format!("critical path ({} ms)\n", report.critical_ms);
    if !report.critical_path.is_empty() {
        out += &format!("  {}\n", report.critical_path.iter().map(|k| format!("`{k}`")).collect::<Vec<_>>().join(" -> "));
    }
    out += &format!("depot hits {}/{} ({}%)\n", report.hits, report.units, hit_percent(report));
    if report.cc_files > 0 {
        out += &format!("c/c++ {} file(s), {} hit(s)\n", report.cc_files, report.cc_hits);
    }
    for (compile, patch, roots) in &report.patches {
        out += &format!("fast patch: compile {compile} ms, patch {patch} ms, {roots} root(s)\n");
    }
    if let Some((ms, exit)) = report.build {
        out += &format!("build {ms} ms, exit {exit}\n");
    }
    out
}

pub fn render_json(report: &ClockReport) -> serde_json::Value {
    serde_json::json!({
        "crates": report.crates.iter().map(|c| serde_json::json!({
            "crate": c.krate,
            "ms": c.ms,
            "frontend_ms": c.frontend_ms,
            "backend_ms": c.backend_ms,
            "lto_ms": c.lto_ms,
            "link_ms": c.link_ms,
            "units": c.units,
            "hits": c.hits,
            "backend": c.backend,
        })).collect::<Vec<_>>(),
        "crates_total": report.crates_total,
        "phases": report.phases.iter().map(|(k, v)| (k.clone(), serde_json::Value::from(*v))).collect::<serde_json::Map<_, _>>(),
        "critical_path": { "ms": report.critical_ms, "crates": report.critical_path },
        "depot": { "hits": report.hits, "units": report.units, "percent": hit_percent(report) },
        "cc": { "files": report.cc_files, "hits": report.cc_hits },
        "build": report.build.map(|(ms, exit)| serde_json::json!({ "ms": ms, "exit": exit })),
        "patches": report.patches.iter().map(|(c, p, r)| serde_json::json!({
            "compile_ms": c, "patch_ms": p, "roots": r,
        })).collect::<Vec<_>>(),
        "skipped_lines": report.skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tsv::{FIXTURE_LOG, read_tape};
    use super::*;

    #[test]
    fn report_text_and_json_from_the_fixture() {
        let report = build_report(&read_tape(FIXTURE_LOG), 2);
        assert_eq!(report.crates_total, 3);
        assert_eq!(report.crates.iter().map(|c| c.krate.as_str()).collect::<Vec<_>>(), ["app", "serde"]);
        assert_eq!(report.critical_path, ["serde", "app"]);
        assert_eq!(report.critical_ms, 900);
        // Verify tag-correlated per-crate phases:
        // app (t3, 500ms) has 102ms link -> 398ms frontend; serde (t1, 400ms) has 299ms backend -> 101ms frontend.
        assert_eq!(report.crates[0].backend_ms, 0);
        assert_eq!(report.crates[0].link_ms, 102);
        assert_eq!(report.crates[0].frontend_ms, 398);
        assert_eq!(report.crates[1].backend_ms, 299);
        assert_eq!(report.crates[1].frontend_ms, 101);
        let text = render_text(&report);
        assert!(text.starts_with("crates (top 2)\n       500 ms  `app`  whizzler  0/1 hit\n"), "{text}");
        assert!(text.contains("phases\n       299 ms  backend\n"), "{text}");
        assert!(text.contains("crate phases\n  `app`  fe 398 ms  be 0 ms  lto 0 ms  link 102 ms\n"), "{text}");
        assert!(text.contains("critical path (900 ms)\n  `serde` -> `app`\n"));
        assert!(text.contains("depot hits 1/3 (33%)\n"));
        assert!(text.contains("fast patch: compile 12 ms, patch 3 ms, 4 root(s)\n"));
        let json = render_json(&report);
        assert_eq!(json["depot"]["percent"], 33);
        assert_eq!(json["crates"][0]["crate"], "app");
        assert_eq!(json["crates"][0]["frontend_ms"], 398);
        assert_eq!(json["crates"][0]["backend_ms"], 0);
        assert_eq!(json["crates"][0]["link_ms"], 102);
        assert_eq!(json["phases"]["opt"], 50);
        assert_eq!(json["build"]["ms"], 905);
        assert_eq!(json["skipped_lines"], 1);
        assert_eq!(build_report(&read_tape(FIXTURE_LOG), 0).crates.len(), 3);
    }
}
