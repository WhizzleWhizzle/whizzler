use crate::fixture::{Event, digest, events};
use memchr::{memchr_iter, memmem};
use regex::{Regex, RegexSet};
use std::collections::BTreeMap;
use std::fmt::Write;

pub struct Input {
    rows: Vec<Event>,
    text: String,
    traces: Vec<String>,
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let mut text = String::new();
    let mut traces = Vec::new();
    for r in &rows {
        writeln!(
            text,
            "{} GET {} {} {}ms user{}@shop.test",
            r.id, r.path, r.status, r.latency, r.tenant
        )
        .unwrap();
        traces.push(format!("00-{:032x}-{:016x}-01", r.id + 1, r.bytes));
    }
    Input { rows, text, traces }
}

pub fn capture(data: &Input) -> u64 {
    let access = Regex::new(r"(?m)^([0-9]+) GET (\S+) ([0-9]{3}) ([0-9]+)ms").unwrap();
    let mut requests = Vec::new();
    for m in access.captures_iter(&data.text) {
        let (_, [id, path, status, latency]) = m.extract();
        requests.push((
            id.parse::<u64>().unwrap(),
            path,
            status,
            latency.parse::<u32>().unwrap(),
        ));
    }
    assert_eq!(requests.len(), data.rows.len());
    digest(requests)
}

pub fn redact(data: &Input) -> u64 {
    let email = Regex::new(r"[\w.+-]+@[\w.-]+").unwrap();
    let output = email.replace_all(&data.text, "[redacted]");
    assert!(!output.contains('@'));
    assert_eq!(output.matches("[redacted]").count(), data.rows.len());
    digest(output)
}

pub fn classify(data: &Input) -> u64 {
    let rules = RegexSet::new([
        r" 4[0-9]{2} ",
        r" 5[0-9]{2} ",
        r" 9[0-9]{2}ms",
        r"/v1/orders/",
    ])
    .unwrap();
    let mut tags = Vec::new();
    for line in data.text.lines() {
        let mask = rules
            .matches(line)
            .iter()
            .fold(0u8, |mask, i| mask | (1 << i));
        tags.push(mask);
    }
    assert!(
        tags.iter()
            .zip(&data.rows)
            .all(|(mask, row)| (*mask & 3 != 0) == (row.status >= 400))
    );
    digest(tags)
}

pub fn line_scan(data: &Input) -> u64 {
    let mut start = 0;
    let mut offsets = Vec::new();
    for end in memchr_iter(b'\n', data.text.as_bytes()) {
        offsets.push((start, end - start));
        start = end + 1;
    }
    assert_eq!(start, data.text.len());
    assert_eq!(offsets.len(), data.rows.len());
    digest(offsets)
}

pub fn trace_context(data: &Input) -> u64 {
    let mut parents = Vec::new();
    for (trace, row) in data.traces.iter().zip(&data.rows) {
        let mut fields = trace.split('-');
        assert_eq!(fields.next(), Some("00"));
        let id = u128::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let span = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let flags = u8::from_str_radix(fields.next().unwrap(), 16).unwrap();
        assert_eq!(id, u128::from(row.id) + 1);
        assert_eq!(span, u64::from(row.bytes));
        parents.push((id, span, flags));
    }
    digest(parents)
}

pub fn group_errors(data: &Input) -> u64 {
    let mut counts = BTreeMap::new();
    for row in &data.rows {
        if row.status < 400 {
            continue;
        }
        let resource = row.path.rsplit_once('/').unwrap().0;
        *counts.entry((resource, row.status)).or_insert(0usize) += 1;
    }
    assert_eq!(
        counts.values().sum::<usize>(),
        data.rows.iter().filter(|r| r.status >= 400).count()
    );
    digest(counts)
}

pub fn percentiles(data: &Input) -> u64 {
    let mut routes: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for row in &data.rows {
        routes
            .entry(row.path.rsplit_once('/').unwrap().0)
            .or_default()
            .push(row.latency);
    }
    let mut stats = Vec::new();
    for (name, mut samples) in routes {
        samples.sort_unstable();
        let [p50, p95, p99] = [50, 95, 99].map(|p| samples[(samples.len() * p).div_ceil(100) - 1]);
        assert!(p50 <= p95 && p95 <= p99);
        stats.push((name, p50, p95, p99));
    }
    digest(stats)
}

pub fn slow_requests(data: &Input) -> u64 {
    let mut slow = Vec::new();
    for line in data.text.lines() {
        let mut fields = line.split_ascii_whitespace();
        let id = fields.next().unwrap();
        let ms: u32 = fields
            .nth(3)
            .unwrap()
            .strip_suffix("ms")
            .unwrap()
            .parse()
            .unwrap();
        if ms > 800 {
            slow.push((id, ms));
        }
    }
    assert_eq!(
        slow.len(),
        data.rows.iter().filter(|r| r.latency > 800).count()
    );
    digest(slow)
}

pub fn sessionize(data: &Input) -> u64 {
    let mut now = 0u64;
    let mut active = [None; 24];
    let mut sessions = Vec::new();
    for row in &data.rows {
        now += u64::from(row.latency);
        let last = &mut active[row.tenant as usize];
        if last.is_none_or(|prev| now - prev > 15_000) {
            sessions.push((row.tenant, now));
        }
        *last = Some(now);
    }
    assert_eq!(sessions[0].0, data.rows[0].tenant);
    digest(sessions)
}

pub fn byte_search(data: &Input) -> u64 {
    let finder = memmem::Finder::new(b"/v1/orders/");
    let offsets: Vec<_> = finder.find_iter(data.text.as_bytes()).collect();
    assert_eq!(
        offsets.len(),
        data.rows
            .iter()
            .filter(|r| r.path.starts_with("/v1/orders/"))
            .count()
    );
    digest(offsets)
}
