//! Pure-Rust offline x86-64 peephole-window canonicalizer, ranker, and
//! NoCompiler-ready typed-assembly / JSONL exporter.
//!
//! Reads per-PID TSV runs produced when compiling with
//! `WHIZZLER_MINE_PEEPHOLES=<dir>`, decodes the x86-64 instructions via
//! `wz_x86_64::enc::x64_decode`, extracts dataflow-connected sliding windows
//! (plus optional trailing conditional branches), canonicalizes GPR/XMM names
//! and non-semantic immediates/offsets, propagates provably dead intermediate
//! registers and EFLAGS, and ranks the top recurring patterns across release
//! code and hot loops.
//!
//! Optional `--export-nocompiler <file.jsonl>` and `--export-asm <dir>` flags
//! emit the top-N hottest recurring candidate windows with concrete bytes,
//! Intel assembly, and `#:` NoCompiler-style live-in/live-out/dead-temp
//! contracts for formal verification (Lean 4 / SMT) or peephole synthesis.

use std::env;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;
use wz_x86_64::enc::x64_decode::{DecodedX64, TailKind, Tok, decode_one, gpr_bit, gpr_name, xmm_bit};

#[derive(Clone, Default)]
struct Counts {
    total: usize,
    in_loop: usize,
    sample: Option<WindowSample>,
}

#[derive(Clone)]
struct WindowSample {
    func_name: String,
    loop_depth: u32,
    raw_hex: Vec<String>,
    intel_lines: Vec<String>,
    live_in_gpr: u16,
    live_out_gpr: u16,
    dead_gpr: u16,
    live_in_xmm: u16,
    live_out_xmm: u16,
    dead_xmm: u16,
    reads_flags: bool,
    writes_flags: bool,
    flags_dead_out: bool,
}

#[derive(Default)]
struct MineStats {
    files: usize,
    runs: usize,
    hot_runs: usize,
    loop_runs: usize,
    insts: usize,
    decoded_insts: usize,
    windows_total: usize,
}

struct Config {
    path: PathBuf,
    top: usize,
    min_len: usize,
    max_len: usize,
    include_cold: bool,
    exact_imms: bool,
    loop_sort: bool,
    export_nocompiler: Option<PathBuf>,
    export_asm: Option<PathBuf>,
}

fn parse_hex_bytes(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) || s.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let hi = (b[i] as char).to_digit(16)?;
        let lo = (b[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
        i += 2;
    }
    Some(out)
}

fn is_connected(win: &[DecodedX64]) -> bool {
    if win.len() < 2 {
        return false;
    }
    // Every consecutive pair or overall window must form one connected dataflow component
    // over GPRs, XMMs, or EFLAGS (no unrelated instructions glued together).
    let n = win.len();
    let mut visited = vec![false; n];
    visited[0] = true;
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        let a = &win[u];
        for v in 0..n {
            if visited[v] {
                continue;
            }
            let b = &win[v];
            let shares_gpr = ((a.writes_gpr | a.reads_gpr) & (b.writes_gpr | b.reads_gpr)) != 0;
            let shares_xmm = ((a.writes_xmm | a.reads_xmm) & (b.writes_xmm | b.reads_xmm)) != 0;
            let shares_flags = (a.writes_flags && b.reads_flags) || (b.writes_flags && a.reads_flags);
            if shares_gpr || shares_xmm || shares_flags {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    visited.into_iter().all(|v| v)
}

/// Computes `(dead_gpr_after, dead_xmm_after, flags_dead_after)` immediately after
/// sub-window `decoded[start..end]` using the remainder of the run plus run-end masks.
fn compute_dead_after_window(
    decoded: &[DecodedX64],
    end: usize,
    run_dead_gpr: u16,
    run_dead_xmm: u16,
    run_flags_dead: bool,
) -> (u16, u16, bool) {
    let mut dg = run_dead_gpr;
    let mut dx = run_dead_xmm;
    let mut fd = run_flags_dead;
    for ins in decoded[end..].iter().rev() {
        dg |= ins.writes_gpr;
        dg &= !ins.reads_gpr;
        dx |= ins.writes_xmm;
        dx &= !ins.reads_xmm;
        if ins.writes_flags {
            fd = true;
        }
        if ins.reads_flags {
            fd = false;
        }
    }
    (dg, dx, fd)
}

fn width_suffix(w: u8) -> &'static str {
    match w {
        8 => "b",
        16 => "w",
        32 => "d",
        _ => "q",
    }
}

fn vec_prefix(w: u16) -> &'static str {
    match w {
        512 => "z",
        256 => "y",
        _ => "x",
    }
}

/// Canonicalizes a window by alpha-renaming GPRs (`R0..`), XMM/YMM (`X0..`),
/// and non-semantic immediates/offsets, returning `(pattern, has_dead_temp, has_def_use, has_simd)`.
fn canonicalize_window(
    win: &[DecodedX64],
    dead_gpr_out: u16,
    dead_xmm_out: u16,
    flags_dead_out: bool,
    exact_imms: bool,
) -> (String, bool, bool, bool) {
    let mut gpr_map: [Option<usize>; 16] = [None; 16];
    let mut xmm_map: [Option<usize>; 32] = [None; 32];
    let mut next_g = 0usize;
    let mut next_x = 0usize;
    let mut imm_map: Vec<i64> = Vec::new();
    let mut off_map: Vec<i32> = Vec::new();

    let mut map_g = |r: u8| -> usize {
        let idx = (r & 15) as usize;
        if let Some(id) = gpr_map[idx] {
            id
        } else {
            let id = next_g;
            next_g += 1;
            gpr_map[idx] = Some(id);
            id
        }
    };
    let mut map_x = |r: u8| -> usize {
        let idx = (r & 31) as usize;
        if let Some(id) = xmm_map[idx] {
            id
        } else {
            let id = next_x;
            next_x += 1;
            xmm_map[idx] = Some(id);
            id
        }
    };
    let mut map_imm = |v: i64| -> String {
        if exact_imms || (-1..=1).contains(&v) || v == 8 || v == 16 || v == 31 || v == 32 || v == 63 || v == 64 || v == 0xFF {
            if (-16..16).contains(&v) {
                return format!("{v}");
            }
            return format!("0x{:x}", v as u64);
        }
        if let Some(pos) = imm_map.iter().position(|&x| x == v) {
            format!("IMM{pos}")
        } else {
            let pos = imm_map.len();
            imm_map.push(v);
            format!("IMM{pos}")
        }
    };
    let mut map_off = |d: i32| -> String {
        if d == 0 {
            return "0".to_string();
        }
        if exact_imms {
            return if d > 0 {
                format!("+0x{:x}", d as u32)
            } else {
                format!("-0x{:x}", d.unsigned_abs())
            };
        }
        if let Some(pos) = off_map.iter().position(|&x| x == d) {
            format!("+OFF{pos}")
        } else {
            let pos = off_map.len();
            off_map.push(d);
            format!("+OFF{pos}")
        }
    };

    let mut has_def_use = false;
    let mut has_simd = false;
    let mut written_g_before = 0u16;
    let mut written_x_before = 0u16;
    let mut written_f_before = false;
    let mut any_written_g = 0u16;
    let mut any_written_x = 0u16;
    let mut any_written_f = false;

    let mut pat = String::new();
    for (i, ins) in win.iter().enumerate() {
        if i > 0 {
            pat.push_str(" ; ");
        }
        if (ins.reads_gpr & written_g_before) != 0
            || (ins.reads_xmm & written_x_before) != 0
            || (ins.reads_flags && written_f_before)
        {
            has_def_use = true;
        }
        if (ins.reads_xmm | ins.writes_xmm) != 0 {
            has_simd = true;
        }
        written_g_before |= ins.writes_gpr;
        written_x_before |= ins.writes_xmm;
        written_f_before |= ins.writes_flags;
        any_written_g |= ins.writes_gpr;
        any_written_x |= ins.writes_xmm;
        any_written_f |= ins.writes_flags;

        pat.push_str(&ins.mnemonic);
        for (ti, tok) in ins.tokens.iter().enumerate() {
            pat.push_str(if ti == 0 { " " } else { ", " });
            match *tok {
                Tok::Gpr(r, w) => {
                    if r == 4 {
                        // Preserve `rsp` identity (stack frame access vs general pointer).
                        pat.push_str(gpr_name(4, w));
                    } else {
                        let id = map_g(r);
                        let _ = write!(pat, "R{id}{}", width_suffix(w));
                    }
                }
                Tok::Xmm(r, w) => {
                    let id = map_x(r);
                    let _ = write!(pat, "{}X{id}", vec_prefix(w));
                }
                Tok::Imm(v) => pat.push_str(&map_imm(v)),
                Tok::Mem {
                    base,
                    index,
                    scale,
                    disp,
                    rip,
                    seg,
                } => {
                    if let Some(s) = seg {
                        pat.push_str(s);
                        pat.push(':');
                    }
                    pat.push('[');
                    let mut first = true;
                    if rip {
                        pat.push_str("rip+SYM");
                        first = false;
                    } else if let Some(b) = base {
                        if b == 4 {
                            pat.push_str("rsp");
                        } else {
                            let id = map_g(b);
                            let _ = write!(pat, "R{id}q");
                        }
                        first = false;
                    }
                    if let Some(ix) = index {
                        if !first {
                            pat.push('+');
                        }
                        let id = map_g(ix);
                        let _ = write!(pat, "R{id}q");
                        if scale > 1 {
                            let _ = write!(pat, "*{scale}");
                        }
                        first = false;
                    }
                    if !rip && (disp != 0 || first) {
                        if first {
                            pat.push_str("ABS");
                        } else {
                            pat.push_str(&map_off(disp));
                        }
                    }
                    pat.push(']');
                }
                Tok::Lit(s) => pat.push_str(s),
            }
        }
    }

    // Track provably dead temps (regs written inside window that are dead after window).
    let dead_g = any_written_g & dead_gpr_out;
    let dead_x = any_written_x & dead_xmm_out;
    let mut dead_labels: Vec<String> = Vec::new();
    for r in 0..16u8 {
        if (dead_g & gpr_bit(r)) != 0
            && let Some(id) = gpr_map[r as usize]
        {
            dead_labels.push(format!("R{id}"));
        }
    }
    for r in 0..16u8 {
        if (dead_x & xmm_bit(r)) != 0
            && let Some(id) = xmm_map[r as usize]
        {
            dead_labels.push(format!("X{id}"));
        }
    }
    let has_dead_temp = !dead_labels.is_empty();
    if has_dead_temp || (any_written_f && flags_dead_out) {
        pat.push_str(" [dead:");
        for lbl in &dead_labels {
            pat.push(' ');
            pat.push_str(lbl);
        }
        if any_written_f && flags_dead_out {
            pat.push_str(" flags");
        }
        pat.push(']');
    }
    (pat, has_dead_temp, has_def_use, has_simd)
}

fn build_sample(
    win: &[DecodedX64],
    raw_hex: &[String],
    func_name: &str,
    loop_depth: u32,
    dead_gpr_out: u16,
    dead_xmm_out: u16,
    flags_dead_out: bool,
) -> WindowSample {
    let mut live_in_gpr = 0u16;
    let mut written_gpr = 0u16;
    let mut live_in_xmm = 0u16;
    let mut written_xmm = 0u16;
    let mut reads_flags = false;
    let mut writes_flags = false;
    for ins in win {
        live_in_gpr |= ins.reads_gpr & !written_gpr;
        written_gpr |= ins.writes_gpr;
        live_in_xmm |= ins.reads_xmm & !written_xmm;
        written_xmm |= ins.writes_xmm;
        if ins.reads_flags && !writes_flags {
            reads_flags = true;
        }
        writes_flags |= ins.writes_flags;
    }
    let live_out_gpr = written_gpr & !dead_gpr_out;
    let dead_gpr = written_gpr & dead_gpr_out;
    let live_out_xmm = written_xmm & !dead_xmm_out;
    let dead_xmm = written_xmm & dead_xmm_out;
    WindowSample {
        func_name: func_name.to_string(),
        loop_depth,
        raw_hex: raw_hex.to_vec(),
        intel_lines: win.iter().map(DecodedX64::format_intel).collect(),
        live_in_gpr,
        live_out_gpr,
        dead_gpr,
        live_in_xmm,
        live_out_xmm,
        dead_xmm,
        reads_flags,
        writes_flags,
        flags_dead_out,
    }
}

fn reg_list_gpr(mask: u16) -> Vec<&'static str> {
    (0..16u8)
        .filter(|&r| (mask & gpr_bit(r)) != 0)
        .map(|r| gpr_name(r, 64))
        .collect()
}

fn reg_list_xmm(mask: u16) -> Vec<String> {
    (0..16u8)
        .filter(|&r| (mask & xmm_bit(r)) != 0)
        .map(|r| format!("xmm{r}"))
        .collect()
}

fn format_typed_asm(bucket: &str, rank: usize, pat: &str, counts: &Counts) -> String {
    let mut out = String::new();
    let Some(s) = &counts.sample else {
        return out;
    };
    let in_g = reg_list_gpr(s.live_in_gpr);
    let out_g = reg_list_gpr(s.live_out_gpr);
    let dead_g = reg_list_gpr(s.dead_gpr);
    let in_x = reg_list_xmm(s.live_in_xmm);
    let out_x = reg_list_xmm(s.live_out_xmm);
    let dead_x = reg_list_xmm(s.dead_xmm);

    let _ = writeln!(out, "#: candidate {bucket}_{rank} total={} in_loop={} func={}", counts.total, counts.in_loop, s.func_name);
    let _ = writeln!(out, "#: pattern {pat}");
    let _ = writeln!(out, "#: arch x86_64");
    let _ = writeln!(
        out,
        "#: in gpr=[{}] xmm=[{}] flags={}",
        in_g.join(", "),
        in_x.join(", "),
        s.reads_flags
    );
    let _ = writeln!(
        out,
        "#: out gpr=[{}] xmm=[{}] flags={}",
        out_g.join(", "),
        out_x.join(", "),
        s.writes_flags && !s.flags_dead_out
    );
    let _ = writeln!(
        out,
        "#: dead gpr=[{}] xmm=[{}] flags={}",
        dead_g.join(", "),
        dead_x.join(", "),
        s.writes_flags && s.flags_dead_out
    );
    let _ = writeln!(out, "#: raw_hex {}", s.raw_hex.join(" "));
    let _ = writeln!(out, ".intel_syntax noprefix");
    let _ = writeln!(out, "cand_{bucket}_{rank}:");
    for line in &s.intel_lines {
        let _ = writeln!(out, "    {line}");
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(item));
    }
    out.push(']');
    out
}

fn collect_input_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("path does not exist: {}", path.display()));
    }
    let mut files = Vec::new();
    let entries = fs::read_dir(path).map_err(|e| format!("read_dir {}: {e}", path.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.starts_with("x86_64-mine-")
            && name.ends_with(".tsv")
        {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

type PatternBuckets = FxHashMap<String, FxHashMap<String, Counts>>;

fn mine_path(cfg: &Config) -> Result<(MineStats, PatternBuckets), String> {
    let files = collect_input_files(&cfg.path)?;
    let mut stats = MineStats {
        files: files.len(),
        ..MineStats::default()
    };
    let mut buckets: PatternBuckets = FxHashMap::default();
    let mut decode_cache: FxHashMap<String, DecodedX64> = FxHashMap::default();

    let mut line = String::new();
    let mut decoded: Vec<DecodedX64> = Vec::new();
    let mut raw_tokens: Vec<String> = Vec::new();

    for path in &files {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut reader = BufReader::new(file);
        loop {
            line.clear();
            let nread = reader
                .read_line(&mut line)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            if nread == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(&['\n', '\r'][..]);
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let (
                Some(_opt),
                Some(cold_s),
                Some(depth_s),
                Some(dead_g_hex),
                Some(dead_x_hex),
                Some(fdead_s),
                Some(tail_s),
                Some(func_name),
                Some(insts_s),
            ) = (
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
            )
            else {
                continue;
            };

            let is_cold = cold_s == "1";
            let depth: u32 = depth_s.parse().unwrap_or(0);
            let dead_gpr_out = u16::from_str_radix(dead_g_hex, 16).unwrap_or(0);
            let dead_xmm_out = u16::from_str_radix(dead_x_hex, 16).unwrap_or(0);
            let flags_dead_out = fdead_s == "1";

            decoded.clear();
            raw_tokens.clear();
            for tok in insts_s.split_whitespace() {
                let ins = if let Some(cached) = decode_cache.get(tok) {
                    cached.clone()
                } else {
                    let parsed = parse_hex_bytes(tok)
                        .map(|b| decode_one(&b))
                        .unwrap_or_else(|| decode_one(&[]));
                    decode_cache.insert(tok.to_string(), parsed.clone());
                    parsed
                };
                decoded.push(ins);
                raw_tokens.push(tok.to_string());
            }
            if decoded.is_empty() {
                continue;
            }

            stats.runs += 1;
            stats.insts += decoded.len();
            if !is_cold {
                stats.hot_runs += 1;
            }
            if depth > 0 && !is_cold {
                stats.loop_runs += 1;
            }
            if is_cold && !cfg.include_cold {
                continue;
            }
            stats.decoded_insts += decoded.iter().filter(|d| d.decoded).count();
            let in_loop = depth > 0;
            let n = decoded.len();

            let mut record = |cat: &str,
                              pat: String,
                              win: &[DecodedX64],
                              raw: &[String],
                              dg: u16,
                              dx: u16,
                              fd: bool| {
                let entry = buckets
                    .entry(cat.to_string())
                    .or_default()
                    .entry(pat)
                    .or_default();
                entry.total += 1;
                if in_loop {
                    entry.in_loop += 1;
                }
                let replace_sample = match &entry.sample {
                    None => true,
                    Some(prev) => depth > prev.loop_depth,
                };
                if replace_sample {
                    entry.sample = Some(build_sample(win, raw, func_name, depth, dg, dx, fd));
                }
            };

            for k in cfg.min_len..=cfg.max_len {
                if n < k {
                    continue;
                }
                let cat = format!("len{k}");
                for i in 0..=(n - k) {
                    let win = &decoded[i..i + k];
                    if !is_connected(win) {
                        continue;
                    }
                    let (dg, dx, fd) =
                        compute_dead_after_window(&decoded, i + k, dead_gpr_out, dead_xmm_out, flags_dead_out);
                    let (pat, has_dead_temp, has_def_use, has_simd) =
                        canonicalize_window(win, dg, dx, fd, cfg.exact_imms);
                    stats.windows_total += 1;
                    let raw = &raw_tokens[i..i + k];
                    if has_dead_temp && has_def_use {
                        record("dead_temp", pat.clone(), win, raw, dg, dx, fd);
                    }
                    if has_simd && has_def_use {
                        record("simd", pat.clone(), win, raw, dg, dx, fd);
                    }
                    record(&cat, pat, win, raw, dg, dx, fd);
                }
            }

            if let Some(tail_kind) = TailKind::parse(tail_s)
                && let Some(tail_ins) = DecodedX64::from_tail(tail_kind)
            {
                for pre in [1usize, 2usize] {
                    if n < pre {
                        continue;
                    }
                    let mut win = Vec::with_capacity(pre + 1);
                    win.extend_from_slice(&decoded[n - pre..]);
                    win.push(tail_ins.clone());
                    if !is_connected(&win) {
                        continue;
                    }
                    let (pat, _, has_def_use, _) =
                        canonicalize_window(&win, dead_gpr_out, dead_xmm_out, flags_dead_out, cfg.exact_imms);
                    if !has_def_use {
                        continue;
                    }
                    let mut raw = raw_tokens[n - pre..].to_vec();
                    raw.push(tail_s.to_string());
                    stats.windows_total += 1;
                    record("branch_tail", pat, &win, &raw, dead_gpr_out, dead_xmm_out, flags_dead_out);
                }
            }
        }
    }
    Ok((stats, buckets))
}

fn ranked_entries(
    map: &FxHashMap<String, Counts>,
    loop_sort: bool,
    top: usize,
) -> Vec<(&String, &Counts)> {
    let mut rows: Vec<(&String, &Counts)> = map.iter().collect();
    rows.sort_by(|a, b| {
        if loop_sort {
            b.1.in_loop
                .cmp(&a.1.in_loop)
                .then_with(|| b.1.total.cmp(&a.1.total))
                .then_with(|| a.0.cmp(b.0))
        } else {
            b.1.total
                .cmp(&a.1.total)
                .then_with(|| b.1.in_loop.cmp(&a.1.in_loop))
                .then_with(|| a.0.cmp(b.0))
        }
    });
    rows.truncate(top);
    rows
}

fn print_and_export(
    cfg: &Config,
    stats: &MineStats,
    buckets: &PatternBuckets,
) -> Result<(), String> {
    let dec_pct = if stats.insts > 0 {
        100.0 * (stats.decoded_insts as f64) / (stats.insts as f64)
    } else {
        0.0
    };
    println!("Harvested files:       {}", stats.files);
    println!(
        "Straight-line runs:    {} (non-cold: {}, loop: {})",
        stats.runs, stats.hot_runs, stats.loop_runs
    );
    println!(
        "Instructions:          {} (decoded: {} / {:.1}%)",
        stats.insts, stats.decoded_insts, dec_pct
    );
    println!("Connected windows:     {}\n", stats.windows_total);

    let mut sections: Vec<(String, String)> = vec![
        ("dead_temp".to_string(), "Def-use windows with dead temp reg (highest peephole ROI)".to_string()),
        ("branch_tail".to_string(), "Branch-tail windows feeding conditional Jcc".to_string()),
        ("simd".to_string(), "SIMD / XMM / YMM def-use windows".to_string()),
    ];
    for k in cfg.min_len..=cfg.max_len {
        sections.push((format!("len{k}"), format!("All connected length-{k} windows")));
    }

    let mut jsonl_file = match &cfg.export_nocompiler {
        Some(p) => {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            Some(File::create(p).map_err(|e| format!("create {}: {e}", p.display()))?)
        }
        None => None,
    };
    if let Some(dir) = &cfg.export_asm {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    }

    for (key, title) in &sections {
        let Some(map) = buckets.get(key) else {
            continue;
        };
        if map.is_empty() {
            continue;
        }
        println!("=== {title} ({key}) ===");
        let rows = ranked_entries(map, cfg.loop_sort, cfg.top);
        for (idx, (pat, counts)) in rows.iter().enumerate() {
            let rank = idx + 1;
            let sample_fn = counts
                .sample
                .as_ref()
                .map_or("-", |s| s.func_name.as_str());
            println!(
                "  {:>2}. {:>8} total ({:>7} loop)  {}   [ex: {}]",
                rank, counts.total, counts.in_loop, pat, sample_fn
            );
            if let Some(s) = &counts.sample {
                let typed = format_typed_asm(key, rank, pat, counts);
                if let Some(jf) = &mut jsonl_file {
                    let in_g: Vec<String> = reg_list_gpr(s.live_in_gpr).into_iter().map(str::to_string).collect();
                    let out_g: Vec<String> = reg_list_gpr(s.live_out_gpr).into_iter().map(str::to_string).collect();
                    let dead_g: Vec<String> = reg_list_gpr(s.dead_gpr).into_iter().map(str::to_string).collect();
                    let in_x = reg_list_xmm(s.live_in_xmm);
                    let out_x = reg_list_xmm(s.live_out_xmm);
                    let dead_x = reg_list_xmm(s.dead_xmm);
                    let line = format!(
                        "{{\"bucket\":{},\"rank\":{},\"total\":{},\"in_loop\":{},\"pattern\":{},\"example_func\":{},\"raw_hex\":{},\"intel_asm\":{},\"live_in_gprs\":{},\"live_out_gprs\":{},\"dead_gprs\":{},\"live_in_xmms\":{},\"live_out_xmms\":{},\"dead_xmms\":{},\"reads_flags\":{},\"writes_flags\":{},\"flags_dead_out\":{},\"typed_asm\":{}}}\n",
                        json_escape(key),
                        rank,
                        counts.total,
                        counts.in_loop,
                        json_escape(pat),
                        json_escape(&s.func_name),
                        json_str_array(&s.raw_hex),
                        json_str_array(&s.intel_lines),
                        json_str_array(&in_g),
                        json_str_array(&out_g),
                        json_str_array(&dead_g),
                        json_str_array(&in_x),
                        json_str_array(&out_x),
                        json_str_array(&dead_x),
                        s.reads_flags,
                        s.writes_flags,
                        s.flags_dead_out,
                        json_escape(&typed),
                    );
                    jf.write_all(line.as_bytes())
                        .map_err(|e| format!("write jsonl: {e}"))?;
                }
                if let Some(dir) = &cfg.export_asm {
                    let out_path = dir.join(format!("{key}_{rank:02}.s"));
                    fs::write(&out_path, typed.as_bytes())
                        .map_err(|e| format!("write {}: {e}", out_path.display()))?;
                }
            }
        }
        println!();
    }
    Ok(())
}

fn parse_args() -> Result<Config, String> {
    let mut args = env::args().skip(1);
    let mut path: Option<PathBuf> = None;
    let mut top = 25usize;
    let mut min_len = 2usize;
    let mut max_len = 3usize;
    let mut include_cold = false;
    let mut exact_imms = false;
    let mut loop_sort = false;
    let mut export_nocompiler: Option<PathBuf> = None;
    let mut export_asm: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--top" => {
                top = args
                    .next()
                    .ok_or("--top requires a number")?
                    .parse()
                    .map_err(|_| "invalid --top")?;
            }
            "--min-len" => {
                min_len = args
                    .next()
                    .ok_or("--min-len requires a number")?
                    .parse()
                    .map_err(|_| "invalid --min-len")?;
            }
            "--max-len" => {
                max_len = args
                    .next()
                    .ok_or("--max-len requires a number")?
                    .parse()
                    .map_err(|_| "invalid --max-len")?;
            }
            "--include-cold" => include_cold = true,
            "--exact-imms" => exact_imms = true,
            "--sort-loop" => loop_sort = true,
            "--export-nocompiler" => {
                export_nocompiler = Some(PathBuf::from(
                    args.next().ok_or("--export-nocompiler requires a file path")?,
                ));
            }
            "--export-asm" => {
                export_asm = Some(PathBuf::from(
                    args.next().ok_or("--export-asm requires a directory path")?,
                ));
            }
            "-h" | "--help" => {
                return Err(
                    "usage: mine_x86_64_peepholes <dir_or_tsv> [--top N] [--min-len 2] [--max-len 3] [--include-cold] [--exact-imms] [--sort-loop] [--export-nocompiler out.jsonl] [--export-asm dir]"
                        .to_string(),
                );
            }
            other if !other.starts_with('-') && path.is_none() => {
                path = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument: {other}")),
        }
    }
    let path = path.ok_or("missing input directory or TSV path")?;
    if min_len < 2 || max_len < min_len || max_len > 6 {
        return Err("window length must satisfy 2 <= min-len <= max-len <= 6".to_string());
    }
    Ok(Config {
        path,
        top,
        min_len,
        max_len,
        include_cold,
        exact_imms,
        loop_sort,
        export_nocompiler,
        export_asm,
    })
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    let result = mine_path(&cfg).and_then(|(stats, buckets)| print_and_export(&cfg, &stats, &buckets));
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_add_load_with_dead_temp_and_exports_nocompiler_jsonl() {
        let dir = env::temp_dir().join(format!("wz-x64-mine-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("x86_64-mine-1.tsv");
        let mut f = File::create(&file_path).unwrap();
        // `add r10, 0x18` (49 83 c2 18) ; `mov rax, [r10]` (49 8b 02) with r10 dead (1<<10 = 0x0400)
        writeln!(f, "3\t0\t1\t0400\t0000\t1\t-\tfn_a\t4983c218 498b02").unwrap();
        // `add r11, 0x28` (49 83 c3 28) ; `mov rcx, [r11]` (49 8b 0b) with r11 dead (1<<11 = 0x0800)
        writeln!(f, "3\t0\t0\t0800\t0000\t1\t-\tfn_b\t4983c328 498b0b").unwrap();
        drop(f);

        let jsonl_out = dir.join("export.jsonl");
        let asm_dir = dir.join("asm");
        let cfg = Config {
            path: dir.clone(),
            top: 10,
            min_len: 2,
            max_len: 2,
            include_cold: false,
            exact_imms: false,
            loop_sort: false,
            export_nocompiler: Some(jsonl_out.clone()),
            export_asm: Some(asm_dir.clone()),
        };
        let (stats, buckets) = mine_path(&cfg).unwrap();
        print_and_export(&cfg, &stats, &buckets).unwrap();

        assert_eq!(stats.runs, 2);
        assert_eq!(stats.loop_runs, 1);
        let dead = buckets.get("dead_temp").expect("dead_temp bucket");
        let (pat, c) = dead.iter().next().unwrap();
        assert_eq!(c.total, 2);
        assert_eq!(c.in_loop, 1);
        assert!(pat.contains("add R0q, IMM0 ; mov R1q, [R0q]"), "got: {pat}");
        assert!(pat.contains("[dead: R0 flags]"), "got: {pat}");

        let jsonl = fs::read_to_string(&jsonl_out).unwrap();
        assert!(jsonl.contains("\"bucket\":\"dead_temp\""));
        assert!(jsonl.contains("\"example_func\":\"fn_a\""));
        let asm_txt = fs::read_to_string(asm_dir.join("dead_temp_01.s")).unwrap();
        assert!(asm_txt.contains("#: dead gpr=[r10]"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn filters_disconnected_instructions_and_tracks_branch_tail() {
        // `add rax, 1` (48 83 c0 01) + `add rdx, 1` (48 83 c2 01): disconnected!
        let d0 = decode_one(&[0x48, 0x83, 0xC0, 0x01]);
        let d1 = decode_one(&[0x48, 0x83, 0xC2, 0x01]);
        assert!(!is_connected(&[d0, d1]));

        // `test eax, eax` (85 c0) + `je L`: connected via EFLAGS!
        let t = decode_one(&[0x85, 0xC0]);
        let j = DecodedX64::from_tail(TailKind::parse("je").unwrap()).unwrap();
        assert!(is_connected(&[t.clone(), j.clone()]));
        let (pat, _, has_def_use, _) = canonicalize_window(&[t, j], 0, 0, false, false);
        assert!(has_def_use);
        assert_eq!(pat, "test R0d, R0d ; je L");
    }
}
