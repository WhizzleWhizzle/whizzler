//! Differential fuzzing: `RandomIrGenerator` modules compiled by wz-arm64, linked
//! natively and executed, compared against `wz_ir::Interpreter`.
//!
//! Seeds: `0..WZ_ARM64_FUZZ_SEEDS` (default 200); the first seed can be moved with
//! `WZ_ARM64_FUZZ_START`. Mismatches are minimized with `reduce_module` and printed.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::fmt::Write as _;
use std::path::PathBuf;

use wz_ir::{
    FuncId, FuzzGenConfig, InterpConfig, InterpStatus, InterpValue, Interpreter, Module, RandomIrGenerator,
    print_module, reduce_module,
};

/// A compiled seed awaiting its native run: (seed, entry symbol, object, expected, module, entry).
type Pending = (u64, String, PathBuf, Vec<u64>, Module, FuncId);

const ARGS: [(i64, i64); 2] = [(0x1234_5678_9abc_def0, -77), (-3, 1_000_003)];

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn rename(m: &mut Module, suffix: &str) {
    for f in &mut m.functions {
        f.name = format!("{}{suffix}", f.name);
    }
    for d in &mut m.data_objects {
        d.name = format!("{}{suffix}", d.name);
    }
}

/// Interpreter results for the `ARGS` call sequence (`None` = not comparable).
fn interp(m: &Module, entry: FuncId) -> Option<Vec<u64>> {
    let mut it = Interpreter::new(m, InterpConfig::default());
    let mut out = Vec::new();
    for (a, b) in ARGS {
        let r = it
            .run(entry, &[InterpValue::int(a as u128, 64), InterpValue::int(b as u128, 64)])
            .ok()?;
        match r.status {
            InterpStatus::Returned(v) => match v.as_slice() {
                [InterpValue::Int { bits, .. }] => out.push(*bits as u64),
                _ => return None,
            },
            _ => return None,
        }
    }
    Some(out)
}

fn entry_name(m: &Module, entry: FuncId) -> String {
    m.defined_func(entry).expect("entry").name.clone()
}

fn harness(entries: &[(u64, String)]) -> String {
    let mut s = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    for (_, name) in entries {
        let _ = writeln!(s, "int64_t {name}(int64_t, int64_t);");
    }
    s.push_str("int main(void) {\n");
    for (seed, name) in entries {
        for (a, b) in ARGS {
            let _ = writeln!(
                s,
                "  printf(\"{seed} %llu\\n\", (unsigned long long){name}((int64_t){a}LL, (int64_t){b}LL));"
            );
        }
    }
    s.push_str("  return 0;\n}\n");
    s
}

/// Native results of one module (for reduction).
fn native_one(m: &Module, entry: FuncId) -> Option<Vec<u64>> {
    let bytes = common::object_bytes(m).ok()?;
    let dir = common::scratch_dir("reduce");
    let o = dir.join("m.o");
    std::fs::write(&o, bytes).ok()?;
    let name = entry_name(m, entry);
    let (code, out, _) = common::link_and_run(&dir, &[o], &harness(&[(0, name)]));
    if code != 0 {
        return Some(vec![u64::MAX; 1]);
    }
    Some(out.lines().filter_map(|l| l.split(' ').nth(1)?.parse().ok()).collect())
}

#[test]
fn differential_fuzz_against_interpreter() {
    let n = env_u64("WZ_ARM64_FUZZ_SEEDS", 200);
    let start = env_u64("WZ_ARM64_FUZZ_START", 0);
    let config = |ops_per_block| FuzzGenConfig {
        ops_per_block,
        enable_simd: false,
        enable_float: true,
        enable_memory: true,
        enable_irreducible_cfg: true,
        ..FuzzGenConfig::default()
    };
    // Even seeds: default block size; odd seeds: larger blocks (more register pressure).
    let generators = [RandomIrGenerator::new(config(10)), RandomIrGenerator::new(config(40))];
    let mut distinct = std::collections::HashSet::new();

    let mut compiled = 0u64;
    let mut fail_closed: Vec<(u64, String)> = Vec::new();
    let mut skipped = 0u64;
    let mut batch: Vec<Pending> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();
    let dir = common::scratch_dir("fuzz");

    let flush = |batch: &mut Vec<Pending>, mismatches: &mut Vec<String>| {
        if batch.is_empty() {
            return;
        }
        let objs: Vec<PathBuf> = batch.iter().map(|b| b.2.clone()).collect();
        let entries: Vec<(u64, String)> = batch.iter().map(|b| (b.0, b.1.clone())).collect();
        let bdir = common::scratch_dir("fuzz-batch");
        let (code, out, err) = common::link_and_run(&bdir, &objs, &harness(&entries));
        let mut got: std::collections::HashMap<u64, Vec<u64>> = std::collections::HashMap::new();
        for line in out.lines() {
            let mut it = line.split(' ');
            if let (Some(s), Some(v)) = (it.next(), it.next())
                && let (Ok(s), Ok(v)) = (s.parse::<u64>(), v.parse::<u64>())
            {
                got.entry(s).or_default().push(v);
            }
        }
        for (seed, _, _, want, m, entry) in batch.drain(..) {
            let have = got.get(&seed).cloned().unwrap_or_default();
            if have != want {
                let reduced = reduce_module(&m, |c| match (interp(c, entry), native_one(c, entry)) {
                    (Some(i), Some(n)) => i != n,
                    _ => false,
                });
                mismatches.push(format!(
                    "seed {seed}: native {have:?} (exit {code}, stderr {err:?}) != interpreter {want:?}\nreduced module:\n{}",
                    print_module(&reduced)
                ));
                if mismatches.len() >= 3 {
                    break;
                }
            }
        }
    };

    for seed in start..start + n {
        let (mut m, entry) = generators[(seed & 1) as usize].generate(seed);
        rename(&mut m, &format!("_s{seed}"));
        let Some(want) = interp(&m, entry) else {
            skipped += 1;
            continue;
        };
        distinct.extend(want.iter().copied());
        match common::object_bytes(&m) {
            Ok(bytes) => {
                compiled += 1;
                let o = dir.join(format!("s{seed}.o"));
                std::fs::write(&o, bytes).expect("write obj");
                batch.push((seed, entry_name(&m, entry), o, want, m, entry));
            }
            Err(e) if e.contains("unsupported") && e.contains("(planned)") => fail_closed.push((seed, e)),
            Err(e) => panic!("seed {seed}: compile error (not fail-closed): {e}"),
        }
        if batch.len() >= 40 {
            flush(&mut batch, &mut mismatches);
        }
        if mismatches.len() >= 3 {
            break;
        }
    }
    flush(&mut batch, &mut mismatches);

    eprintln!(
        "wz-arm64 fuzz: seeds {start}..{}: compiled+ran {compiled}, fail-closed {}, interpreter-skipped {skipped}",
        start + n,
        fail_closed.len()
    );
    for (s, e) in fail_closed.iter().take(5) {
        eprintln!("  fail-closed seed {s}: {e}");
    }
    assert!(mismatches.is_empty(), "{} mismatches:\n{}", mismatches.len(), mismatches.join("\n\n"));
    assert!(compiled * 2 >= n, "too few seeds compiled natively ({compiled}/{n})");
    assert!(distinct.len() as u64 >= n, "suspiciously uniform results ({} distinct)", distinct.len());
}
