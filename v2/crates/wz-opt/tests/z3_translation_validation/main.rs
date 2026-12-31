//! Alive2-style Z3 SMT-LIB2 translation validation for `wz-opt`.
//!
//! Symbolically translates acyclic `wz-ir` functions before and after optimization
//! into exact `QF_BV` bit-vector SMT-LIB2 formulas matching `wz-ir`'s reference
//! interpreter and asks `z3` whether ANY input in the entire $2^{W}$ bit-vector space
//! breaks refinement:
//! - `unsat`: **mathematically proved** across 100% of all possible inputs.
//! - `sat`: exact bit-level counterexample printed, cross-checked against `wz_ir::Interpreter`,
//!   and bisected across individual `wz-opt` passes.

mod cases;
mod smt;

use std::env;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use wz_ir::{
    FuncId, Function, ICmpPred, InstFlags, InterpConfig, InterpError, InterpValue, Interpreter,
    Module, ModuleBuilder, Opcode, TypeId, print_module, verify_module,
};
use wz_opt::{
    AnalysisCache, FunctionPass, ModulePass, OptLevel, OptPipeline, OptPipelineConfig, passes,
};
use wz_target::{CallingConv, TargetSpec};

use cases::{build_targeted_cases, gen_acyclic_scalar_module};
use smt::build_refinement_smt;

fn find_z3() -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("WZ_Z3_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        assert!(p.is_file(), "WZ_Z3_BIN={} does not exist", p.display());
        return Some(p);
    }
    if let Some(path_var) = env::var_os("PATH") {
        let exe = format!("z3{}", env::consts::EXE_SUFFIX);
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(&exe);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for fallback in ["/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"] {
        let p = Path::new(fallback);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    if env::var("WZ_Z3_REQUIRED").as_deref() == Ok("1") {
        panic!("WZ_Z3_REQUIRED=1 but `z3` was not found on PATH or standard Homebrew paths");
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Z3Verdict {
    Proved,
    Counterexample {
        model_raw: String,
        params: Vec<(String, u128, u8)>,
    },
    Unknown(String),
}

fn run_z3(z3: &Path, smt: &str, param_widths: &[(String, u8)]) -> Result<Z3Verdict, String> {
    let mut child = Command::new(z3)
        .args(["-smt2", "-in"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", z3.display()))?;
    {
        let mut stdin = child.stdin.take().ok_or("failed to open z3 stdin")?;
        stdin
            .write_all(smt.as_bytes())
            .map_err(|e| format!("failed to write SMT query to z3: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on z3: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let first = stdout.lines().next().map(str::trim).unwrap_or("");
    match first {
        "unsat" => Ok(Z3Verdict::Proved),
        "sat" => {
            let params = parse_z3_values(&stdout, param_widths);
            Ok(Z3Verdict::Counterexample {
                model_raw: stdout,
                params,
            })
        }
        "unknown" => Ok(Z3Verdict::Unknown(stdout)),
        _ => Err(format!(
            "z3 error (status={}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        )),
    }
}

fn parse_z3_values(stdout: &str, param_widths: &[(String, u8)]) -> Vec<(String, u128, u8)> {
    let mut found = Vec::new();
    for (name, w) in param_widths {
        let needle = format!("({name} ");
        if let Some(pos) = stdout.find(&needle) {
            let rest = &stdout[pos + needle.len()..];
            let token = rest
                .split(|c: char| c == ')' || c.is_whitespace())
                .next()
                .unwrap_or("");
            if let Some(bits) = parse_smt_bv_literal(token) {
                found.push((name.clone(), bits, *w));
            }
        }
    }
    found
}

fn parse_smt_bv_literal(tok: &str) -> Option<u128> {
    if let Some(hex) = tok.strip_prefix("#x") {
        u128::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = tok.strip_prefix("#b") {
        u128::from_str_radix(bin, 2).ok()
    } else {
        None
    }
}

fn verify_functions_z3(
    z3: &Path,
    before_mod: &Module,
    before: &Function,
    after_mod: &Module,
    after: &Function,
    timeout_ms: u64,
) -> Result<Z3Verdict, String> {
    let (smt, param_widths) =
        build_refinement_smt(before_mod, before, after_mod, after, timeout_ms)?;
    run_z3(z3, &smt, &param_widths)
}

fn cross_check_counterexample_interp(
    before_mod: &Module,
    after_mod: &Module,
    entry: FuncId,
    params: &[(String, u128, u8)],
) -> String {
    let args: Vec<InterpValue> = params
        .iter()
        .map(|&(_, bits, w)| InterpValue::int(bits, w))
        .collect();
    let cfg = InterpConfig::default();
    let r_b = Interpreter::new(before_mod, cfg).run(entry, &args);
    let r_a = Interpreter::new(after_mod, cfg).run(entry, &args);
    let fmt_r = |r: Result<wz_ir::InterpOutcome, InterpError>| match r {
        Ok(o) => format!("{:?}", o.status),
        Err(e) => format!("UB({e:?})"),
    };
    format!(
        "interp(before)={} vs interp(after)={}",
        fmt_r(r_b),
        fmt_r(r_a)
    )
}

fn bisect_failing_pass(
    z3: &Path,
    before_mod: &Module,
    entry: FuncId,
    level: OptLevel,
    target: TargetSpec,
    timeout_ms: u64,
) -> String {
    let pass_list: Vec<Box<dyn FunctionPass>> = vec![
        Box::new(passes::CfgSimplifyPass),
        Box::new(passes::SccpPass),
        Box::new(passes::InstCombinePass),
        Box::new(passes::ReassocPass),
        Box::new(passes::GvnPass),
        Box::new(passes::SwitchBitTestPass),
        Box::new(passes::CarriedValuesPass),
        Box::new(passes::DseAdcePass),
    ];
    let mut cur = before_mod.clone();
    let cfg = OptPipelineConfig::for_level(level, target);
    let mut cache = AnalysisCache::new();
    for pass in &pass_list {
        let prev = cur.clone();
        let analyses = cache.func_cache(entry);
        if OptPipeline::run_single_function_pass(pass.as_ref(), &mut cur, entry, &cfg, analyses)
            .is_ok()
        {
            let fb = prev.defined_func(entry).unwrap();
            let fa = cur.defined_func(entry).unwrap();
            if let Ok(Z3Verdict::Counterexample { .. }) =
                verify_functions_z3(z3, &prev, fb, &cur, fa, timeout_ms)
            {
                return format!("bisected to pass `{}`", pass.name());
            }
        }
    }
    let prev = cur.clone();
    if passes::SwitchLutPass
        .run(&mut cur, &cfg, &mut cache, None)
        .is_ok()
    {
        let fb = prev.defined_func(entry).unwrap();
        let fa = cur.defined_func(entry).unwrap();
        if let Ok(Z3Verdict::Counterexample { .. }) =
            verify_functions_z3(z3, &prev, fb, &cur, fa, timeout_ms)
        {
            return "bisected to pass `switch-lut`".to_owned();
        }
    }
    "pipeline-interaction (multi-pass)".to_owned()
}

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn x86_64_target() -> TargetSpec {
    TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
}

fn env_u64(name: &str, default: u64) -> u64 {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[test]
fn z3_smt_encoder_unit_and_bug_detection_self_check() {
    let tgt = arm64_target();
    // Deliberate unsound rewrite #1: `(x + 1) >s x` (WITHOUT nsw) rewritten to `true`
    // -> MUST fail at `x == i64::MAX` (`0x7fff_ffff_ffff_ffff`).
    let mut mb_src = ModuleBuilder::new(tgt);
    let fs = mb_src.declare_function("f", vec![TypeId::I64], vec![TypeId::I1], CallingConv::C);
    let mut fbs = mb_src.build_function(fs);
    let entry_s = fbs.create_block();
    fbs.switch_to_block(entry_s);
    let x = fbs.param(0);
    let c1 = fbs.const_int(TypeId::I64, 1);
    let inc = fbs.binop(Opcode::Add, InstFlags::NONE, x, c1);
    let cmp = fbs.icmp(ICmpPred::Sgt, inc, x);
    fbs.ret(&[cmp]);
    fbs.finish();
    let m_src = mb_src.finish();

    let mut mb_tgt = ModuleBuilder::new(tgt);
    let ft = mb_tgt.declare_function("f", vec![TypeId::I64], vec![TypeId::I1], CallingConv::C);
    let mut fbt = mb_tgt.build_function(ft);
    let entry_t = fbt.create_block();
    fbt.switch_to_block(entry_t);
    let t = fbt.const_int(TypeId::I1, 1);
    fbt.ret(&[t]);
    fbt.finish();
    let m_tgt = mb_tgt.finish();

    let (smt, params) = build_refinement_smt(
        &m_src,
        m_src.defined_func(fs).unwrap(),
        &m_tgt,
        m_tgt.defined_func(ft).unwrap(),
        5000,
    )
    .expect("SMT encoding must succeed");
    assert!(smt.contains("(set-logic QF_BV)"));
    assert_eq!(params, vec![("p0".to_owned(), 64)]);

    let Some(z3) = find_z3() else {
        eprintln!("skipping Z3 solver self-check (`z3` not installed)");
        return;
    };

    match run_z3(&z3, &smt, &params).expect("z3 runs") {
        Z3Verdict::Counterexample { params: vals, .. } => {
            assert_eq!(vals.len(), 1);
            assert_eq!(
                vals[0].1,
                i64::MAX as u128,
                "expected exact i64::MAX counterexample, got {vals:?}"
            );
        }
        other => panic!("Z3 failed to catch deliberate unsound rewrite #1: {other:?}"),
    }

    // Deliberate unsound rewrite #2: `sdiv x, 2` rewritten to `ashr x, 1` -> fails at odd negative x.
    let mut mb_d1 = ModuleBuilder::new(tgt);
    let fd1 = mb_d1.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let mut f1 = mb_d1.build_function(fd1);
    let entry_1 = f1.create_block();
    f1.switch_to_block(entry_1);
    let p = f1.param(0);
    let c2 = f1.const_int(TypeId::I64, 2);
    let q = f1.binop(Opcode::SDiv, InstFlags::NONE, p, c2);
    f1.ret(&[q]);
    f1.finish();
    let m_d1 = mb_d1.finish();

    let mut mb_d2 = ModuleBuilder::new(tgt);
    let fd2 = mb_d2.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let mut f2 = mb_d2.build_function(fd2);
    let entry_2 = f2.create_block();
    f2.switch_to_block(entry_2);
    let p = f2.param(0);
    let c1 = f2.const_int(TypeId::I64, 1);
    let sh = f2.binop(Opcode::AShr, InstFlags::NONE, p, c1);
    f2.ret(&[sh]);
    f2.finish();
    let m_d2 = mb_d2.finish();

    match verify_functions_z3(
        &z3,
        &m_d1,
        m_d1.defined_func(fd1).unwrap(),
        &m_d2,
        m_d2.defined_func(fd2).unwrap(),
        5000,
    )
    .expect("z3 runs")
    {
        Z3Verdict::Counterexample { params: vals, .. } => {
            let x = vals[0].1 as i64;
            assert!(
                x < 0 && (x & 1) != 0,
                "counterexample must be odd negative, got {x}"
            );
        }
        other => panic!("Z3 failed to catch deliberate sdiv->ashr bug: {other:?}"),
    }
}

#[test]
fn z3_proves_targeted_wz_opt_rewrites() {
    let Some(z3) = find_z3() else {
        eprintln!("skipping targeted Z3 proofs (`z3` not installed)");
        return;
    };
    let timeout_ms = env_u64("WZ_Z3_TIMEOUT_MS", 5000);
    let targets = [
        ("aarch64", arm64_target()),
        ("x86_64", x86_64_target()),
    ];
    let levels = [
        OptLevel::Less,
        OptLevel::Default,
        OptLevel::Aggressive,
        OptLevel::Size,
        OptLevel::MinSize,
    ];
    let mut proved = 0usize;
    let mut rodata_luts_proved = 0usize;
    let mut failures = Vec::new();
    for (arch_name, target) in targets {
        for (name, before_mod, entry) in build_targeted_cases(target) {
            verify_module(&before_mod).unwrap_or_else(|e| panic!("{name}: invalid IR: {e:?}"));
            for level in levels {
                let mut after_mod = before_mod.clone();
                let mut pipe = OptPipeline::for_level(level, target);
                pipe.config_mut().verify_each = true;
                pipe.run_module(&mut after_mod, None)
                    .unwrap_or_else(|e| panic!("{arch_name}/{name} ({level:?}): opt failed: {e:?}"));

                let fb = before_mod.defined_func(entry).unwrap();
                let fa = after_mod.defined_func(entry).unwrap();
                match verify_functions_z3(&z3, &before_mod, fb, &after_mod, fa, timeout_ms) {
                    Ok(Z3Verdict::Proved) => {
                        proved += 1;
                        if after_mod.data_objects.len() > before_mod.data_objects.len() {
                            rodata_luts_proved += 1;
                        }
                    }
                    Ok(Z3Verdict::Counterexample { model_raw, params }) => {
                        let interp = cross_check_counterexample_interp(
                            &before_mod,
                            &after_mod,
                            entry,
                            &params,
                        );
                        let culprit = bisect_failing_pass(
                            &z3,
                            &before_mod,
                            entry,
                            level,
                            target,
                            timeout_ms,
                        );
                        failures.push(format!(
                            "{arch_name}/{name} ({level:?}) COUNTEREXAMPLE [{culprit}] {interp}\nmodel:\n{model_raw}\nbefore:\n{}\nafter:\n{}",
                            print_module(&before_mod),
                            print_module(&after_mod),
                        ));
                    }
                    Ok(Z3Verdict::Unknown(u)) => {
                        failures.push(format!("{arch_name}/{name} ({level:?}) Z3 unknown: {u}"));
                    }
                    Err(e) => failures.push(format!("{arch_name}/{name} ({level:?}) SMT error: {e}")),
                }
            }
        }
    }
    eprintln!(
        "Z3 targeted proofs: {proved} proved ({rodata_luts_proved} .rodata LUT lowerings proved), {} failures",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "Z3 targeted proof failures:\n{}",
        failures.join("\n---\n")
    );
}

#[test]
fn z3_translation_validation_random_ir_sweep() {
    let Some(z3) = find_z3() else {
        eprintln!("skipping random Z3 sweep (`z3` not installed)");
        return;
    };
    let start = env_u64("WZ_Z3_START", 0);
    let seeds = env_u64("WZ_Z3_SEEDS", 40);
    let timeout_ms = env_u64("WZ_Z3_TIMEOUT_MS", 5000);
    let collect = env::var("WZ_Z3_COLLECT").as_deref() == Ok("1");
    let targets = [arm64_target(), x86_64_target()];

    let mut proved = 0usize;
    let mut skipped_unsupported = 0usize;
    let mut timeouts = 0usize;
    let mut failures = Vec::new();

    for offset in 0..seeds {
        let seed = start.wrapping_add(offset);
        let target = targets[(seed as usize) % targets.len()];
        let (before_mod, entry) = gen_acyclic_scalar_module(seed, target);
        let mut after_mod = before_mod.clone();
        let mut pipe = OptPipeline::for_level(OptLevel::Aggressive, target);
        pipe.config_mut().verify_each = true;
        pipe.run_module(&mut after_mod, None)
            .unwrap_or_else(|e| panic!("seed {seed}: opt failed: {e:?}"));

        let fb = before_mod.defined_func(entry).unwrap();
        let fa = after_mod.defined_func(entry).unwrap();
        match verify_functions_z3(&z3, &before_mod, fb, &after_mod, fa, timeout_ms) {
            Ok(Z3Verdict::Proved) => proved += 1,
            Ok(Z3Verdict::Unknown(_)) => timeouts += 1,
            Err(why) if why.starts_with("unsupported") => skipped_unsupported += 1,
            Ok(Z3Verdict::Counterexample { model_raw, params }) => {
                let interp =
                    cross_check_counterexample_interp(&before_mod, &after_mod, entry, &params);
                let culprit = bisect_failing_pass(
                    &z3,
                    &before_mod,
                    entry,
                    OptLevel::Aggressive,
                    target,
                    timeout_ms,
                );
                failures.push(format!(
                    "seed={seed} ({:?}) COUNTEREXAMPLE [{culprit}] {interp}\nmodel:\n{model_raw}\nbefore:\n{}\nafter:\n{}",
                    target.arch,
                    print_module(&before_mod),
                    print_module(&after_mod),
                ));
                if !collect {
                    break;
                }
            }
            Err(e) => {
                failures.push(format!("seed={seed} SMT error: {e}"));
                if !collect {
                    break;
                }
            }
        }
    }
    eprintln!(
        "Z3 random IR sweep (seeds {start}..{}): {proved} PROVED across all 2^W inputs, {timeouts} timeouts, {skipped_unsupported} unsupported, {} counterexamples",
        start.wrapping_add(seeds),
        failures.len()
    );
    assert!(
        proved > 0 && failures.is_empty(),
        "Z3 found {} miscompilation counterexample(s):\n{}",
        failures.len(),
        failures.join("\n================\n")
    );
}
