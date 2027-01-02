//! Native Apple Silicon end-to-end tests for the `wz-arm64` machine backend.
//!
//! Every program in `tests/native_arm64/` is compiled twice with the pinned
//! `nightly-2026-11-13` rustc: once through `-Zcodegen-backend=<wz-mir dylib>`
//! (the default emitter on `aarch64-apple-darwin` is `wz-arm64`) and once with
//! rustc's own LLVM backend. Both artifacts are linked and executed natively and
//! their observable output must be identical. M1 additionally checks selected
//! functions against `wz_ir::Interpreter` on the dumped IR.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use wz_ir::{InterpConfig, InterpStatus, InterpValue, Interpreter, Module, decode_module};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("wz_arm64_e2e_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn backend_dylib_path() -> PathBuf {
    let bin_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let p = bin_exe.parent().expect("target dir").join("librustc_codegen_whizzler_v2.dylib");
    assert!(p.is_file(), "missing backend dylib at {}", p.display());
    p
}

fn nightly_rustc_path() -> PathBuf {
    if let Ok(rustc) = std::env::var("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    if let Some(rustc) = option_env!("WZ_MIR_BUILD_RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    if let Ok(out) = Command::new("rustup")
        .args(["which", "--toolchain", "1.101.0", "rustc"])
        .output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("rustc")
}

fn sdkroot() -> String {
    if let Ok(s) = std::env::var("SDKROOT")
        && !s.is_empty()
    {
        return s;
    }
    let out = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-path"])
        .output()
        .expect("xcrun");
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

fn program(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/native_arm64").join(name)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    Wz,
    Llvm,
}

/// Compiles `src` with rustc; `ir_dir` receives the wz-ir dump for the wz backend.
fn rustc(backend: Backend, src: &Path, out: &Path, args: &[&str], ir_dir: Option<&Path>) -> Output {
    let mut cmd = Command::new(nightly_rustc_path());
    if backend == Backend::Wz {
        cmd.arg(format!("-Zcodegen-backend={}", backend_dylib_path().display()));
    }
    cmd.env("RUSTC_BOOTSTRAP", "1").args(["--edition=2024", "-C", "codegen-units=1"])
        .args(args)
        .arg(src)
        .arg("-o")
        .arg(out)
        .env("SDKROOT", sdkroot())
        .env_remove("WHIZZLER_V2_EMITTER")
        .env_remove("RUSTC_WRAPPER");
    if let Some(d) = ir_dir {
        cmd.env("WZ_MIR_DUMP_IR_DIR", d);
    }
    cmd.output().expect("spawn rustc")
}

fn assert_ok(what: &str, out: &Output) {
    assert!(
        out.status.success(),
        "{what} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn run(exe: &Path, env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(exe);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("run program")
}

/// Builds `src` as a binary with both backends, runs both, and returns the wz output
/// after asserting identical exit status and stdout.
fn diff_binary(tag: &str, src: &str, args: &[&str]) -> Output {
    diff_binary_with_ir(tag, src, args, |_| {})
}

fn diff_binary_with_ir(
    tag: &str,
    src: &str,
    args: &[&str],
    inspect: impl FnOnce(&Path),
) -> Output {
    let tmp = TempDir::new(tag);
    let src = program(src);
    let mut outs = Vec::new();
    for (backend, name) in [(Backend::Wz, "wz"), (Backend::Llvm, "llvm")] {
        let exe = tmp.0.join(format!("{tag}_{name}"));
        let ir = tmp.0.join(format!("ir_{name}"));
        fs::create_dir_all(&ir).unwrap();
        let built = rustc(backend, &src, &exe, args, (backend == Backend::Wz).then_some(ir.as_path()));
        assert_ok(&format!("{tag} ({name}) build"), &built);
        outs.push(run(&exe, &[]));
    }
    let (wz, llvm) = (&outs[0], &outs[1]);
    assert_eq!(wz.status.code(), llvm.status.code(), "{tag}: exit status differs");
    assert_eq!(
        String::from_utf8_lossy(&wz.stdout),
        String::from_utf8_lossy(&llvm.stdout),
        "{tag}: stdout differs from rustc/LLVM"
    );
    inspect(&tmp.0.join("ir_wz"));
    outs.swap_remove(0)
}

/// The dumped wz-ir module that defines `func`.
fn dumped_module_with(ir_dir: &Path, func: &str) -> Module {
    for e in fs::read_dir(ir_dir).expect("ir dir") {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "bin") {
            let m = decode_module(&fs::read(&p).unwrap()).expect("decode wz-ir");
            if m.find_func_by_name(func).is_some() {
                return m;
            }
        }
    }
    panic!("no dumped module defines `{func}`");
}

fn interp_u64(m: &Module, func: &str, args: &[u64]) -> u64 {
    let fid = m.find_func_by_name(func).expect("function");
    let mut it = Interpreter::new(
        m,
        InterpConfig {
            step_fuel: 50_000_000,
            ..InterpConfig::default()
        },
    )
    .with_zero_init_stack_slots(true);
    let width = |i: usize| -> u8 {
        let ty = m.defined_func(fid).unwrap().sig.params[i];
        ty.int_bits().unwrap_or(64)
    };
    let args: Vec<InterpValue> = args
        .iter()
        .enumerate()
        .map(|(i, &a)| InterpValue::int(u128::from(a), width(i)))
        .collect();
    match it.run(fid, &args).expect("interpret").status {
        InterpStatus::Returned(v) => match v.as_slice() {
            [InterpValue::Int { bits, .. }] => *bits as u64,
            other => panic!("unexpected return {other:?}"),
        },
        other => panic!("unexpected status {other:?}"),
    }
}

fn line_value(stdout: &str, prefix: &str, idx: usize) -> u64 {
    let line = stdout
        .lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("no line starting with `{prefix}` in:\n{stdout}"));
    let tok = line[prefix.len()..].split_whitespace().nth(idx).expect("token");
    match tok.strip_prefix('=') {
        Some(hex) => u64::from_str_radix(hex, 16).unwrap(),
        None => tok.parse().unwrap(),
    }
}

/// M1: leaf integer code (all widths incl. `i128`, wrapping/overflowing/checked,
/// bit ops, rotates, shifts, casts, loops) in a staticlib called from C.
#[test]
fn m1_leaf_staticlib_matches_llvm_and_interpreter() {
    let tmp = TempDir::new("m1");
    let src = program("m1_leaf.rs");
    let main_c = program("m1_main.c");
    let ir = tmp.0.join("ir");
    fs::create_dir_all(&ir).unwrap();
    let mut stdouts = Vec::new();
    for (backend, name) in [(Backend::Wz, "wz"), (Backend::Llvm, "llvm")] {
        let lib = tmp.0.join(format!("libm1_{name}.a"));
        let built = rustc(
            backend,
            &src,
            &lib,
            &["--crate-type=staticlib", "-C", "panic=abort"],
            (backend == Backend::Wz).then_some(ir.as_path()),
        );
        assert_ok(&format!("m1 ({name}) build"), &built);
        let exe = tmp.0.join(format!("m1_{name}"));
        let link = Command::new("cc")
            .env("SDKROOT", sdkroot())
            .arg(&main_c)
            .arg(&lib)
            .arg("-o")
            .arg(&exe)
            .output()
            .expect("cc");
        assert_ok(&format!("m1 ({name}) link"), &link);
        let out = run(&exe, &[]);
        assert_ok(&format!("m1 ({name}) run"), &out);
        stdouts.push(String::from_utf8(out.stdout).unwrap());
    }
    assert_eq!(stdouts[0], stdouts[1], "M1 output differs from rustc/LLVM");
    let wz = &stdouts[0];
    assert!(wz.lines().count() > 300, "{wz}");
    assert_eq!(line_value(wz, "collatz", 0), 111);

    // Cross-check against the wz-ir interpreter on the IR this very build lowered.
    let m = dumped_module_with(&ir, "m1_collatz");
    assert_eq!(interp_u64(&m, "m1_collatz", &[27]), line_value(wz, "collatz", 0));
    assert_eq!(interp_u64(&m, "m1_collatz", &[837_799]), line_value(wz, "collatz", 1));
    assert_eq!(interp_u64(&m, "m1_sum", &[100_000]), line_value(wz, "sum", 1));
    assert_eq!(interp_u64(&m, "m1_gcd", &[0xdead_beef, 0xdead_beef]), 0xdead_beef);
    for (func, tag) in [("m1_u64", "u64"), ("m1_i32", "i32"), ("m1_i128", "i128"), ("m1_i8", "i8")] {
        let x = 0x1234_5678_9abc_def0u64;
        let native = line_value(wz, &format!("{tag}(123456789abcdef0,123456789abcdef0)"), 0);
        assert_eq!(interp_u64(&m, func, &[x, x]), native, "{func}");
    }
}

/// M2: recursion, dense (jump table) / sparse / `i128` switches, 15-argument and
/// 12-argument (`extern "C"`) calls with stack arguments, function pointers, closures.
#[test]
fn m2_calls_switches_stack_args_match_llvm() {
    let out = diff_binary("m2", "m2_calls.rs", &["-C", "panic=abort"]);
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("fact 3628800 2432902008176640000"), "{s}");
    assert!(s.contains("fib 75025"), "{s}");
}

/// M3: structs & pointers, enums with data, `Result`/`Option`, slices, statics
/// (mutable, `&str` table, fn-pointer table), 32-byte sret, `dyn Trait`, `Vec`/`String`,
/// C `printf` (variadic), a 9000-byte frame (`___chkstk_darwin`), deep recursion.
#[test]
fn m3_aggregates_dyn_statics_variadic_match_llvm() {
    let out = diff_binary("m3", "m3_aggregates.rs", &["-C", "panic=abort"]);
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("depth 100000"), "{s}");
    assert!(s.contains("printf 42 str 2.500 -1234567890123 Z"), "{s}");
}

/// M5-lite: `no_std` + `no_main` binary linked against libSystem, printing via `write`.
#[test]
fn m5_no_std_binary_runs() {
    let out = diff_binary("m5ns", "m5_no_std.rs", &["-C", "panic=abort", "-C", "link-arg=-lSystem"]);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "no_std hello 2432902008176640000\n");
}

/// M5: `fn main() { println!("{}", 2 + 2) }` against the sysroot std rlibs.
#[test]
fn m5_hello_println_std_binary() {
    for args in [&["-C", "panic=abort"][..], &[][..]] {
        let out = diff_binary("m5h", "m5_hello.rs", args);
        assert_eq!(String::from_utf8_lossy(&out.stdout), "4\n");
    }
}

/// A panic raised below wz-arm64 frames unwinds through them (compact unwind) to
/// std's `lang_start`, which reports it and exits with 101.
#[test]
fn panic_unwinds_through_wz_arm64_frames() {
    let tmp = TempDir::new("unwind");
    let exe = tmp.0.join("unwind");
    let built = rustc(Backend::Wz, &program("unwind_through.rs"), &exe, &[], None);
    assert_ok("unwind build", &built);
    let out = run(&exe, &[("RUST_BACKTRACE", "1")]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(101), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "start\n");
    assert!(stderr.contains("boom 9"), "{stderr}");
    assert!(stderr.contains("unwind_through::middle"), "backtrace must walk wz frames:\n{stderr}");
}

/// Landing pads (`invoke`) run `Drop` cleanly on both normal return and panic unwind
/// (and also match LLVM under `-C panic=abort`).
#[test]
fn invoke_landing_pad_runs_drop_and_matches_llvm() {
    // Default panic=unwind: normal return matches LLVM bit-for-bit.
    let out = diff_binary("invoke_unwind_ok", "invoke_fails_closed.rs", &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "2\ndrop 1\n");

    // Default panic=unwind: panic triggers the landing pad so `G::drop` runs before exit 101.
    let tmp = TempDir::new("invoke_unwind_panic");
    let exe = tmp.0.join("drop_panic");
    let built = rustc(Backend::Wz, &program("invoke_fails_closed.rs"), &exe, &[], None);
    assert_ok("invoke unwind build", &built);
    let mut cmd = Command::new(&exe);
    for i in 0..101 {
        cmd.arg(i.to_string());
    }
    let panic_out = cmd.output().expect("run panic case");
    let stderr = String::from_utf8_lossy(&panic_out.stderr);
    assert_eq!(panic_out.status.code(), Some(101), "{stderr}");
    assert_eq!(
        String::from_utf8_lossy(&panic_out.stdout),
        "drop 102\n",
        "landing pad must run Drop on unwind:\n{stderr}"
    );
    assert!(stderr.contains("big"), "{stderr}");

    // The same program builds and runs with `-C panic=abort` (no landing pads).
    let out = diff_binary("invoke_abort", "invoke_fails_closed.rs", &["-C", "panic=abort"]);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "2\ndrop 1\n");
}

#[test]
fn packed_neon_integer_comparisons() {
    let output = diff_binary("packed_compare", "packed_compare.rs", &["-Copt-level=3"]);
    assert_ok("packed_compare", &output);
    assert!(!output.stdout.is_empty());
}

#[test]
fn checksum_intrinsics_match_llvm() {
    for (features, pmull, crc) in [
        ("+aes,+crc", true, true),
        ("-aes,+crc", false, true),
        ("+aes,-crc", true, false),
        ("-aes,-crc", false, false),
    ] {
        let output = diff_binary_with_ir(
            "checksum_intrinsics",
            "checksum_intrinsics.rs",
            &["-Copt-level=3", &format!("-Ctarget-feature={features}")],
            |ir| {
                let module = dumped_module_with(ir, "exercise");
                let mut ops = std::collections::HashSet::new();
                for f in &module.functions {
                    for bb in 0..f.blocks.len() {
                        for id in f.block_insts(wz_ir::BlockId::from_usize(bb)) {
                            let inst = &f.insts[id.index()];
                            if inst.op == wz_ir::Opcode::InlineAsm {
                                let asm = &f.aux_asm[inst.aux as usize];
                                ops.extend(asm.template.split_whitespace().next());
                            }
                        }
                    }
                }
                assert_eq!(ops.contains("pmull"), pmull, "{features}");
                for op in [
                    "crc32b", "crc32h", "crc32w", "crc32x", "crc32cb", "crc32ch", "crc32cw",
                    "crc32cx",
                ] {
                    assert_eq!(ops.contains(op), crc, "{op} with {features}");
                }
            },
        );
        assert_ok("checksum_intrinsics", &output);
        assert_eq!(output.stdout.iter().filter(|&&b| b == b'\n').count(), 25);
    }
}

#[test]
fn unrolled_byte_folds_eliminate_stack_traffic_and_zero_bytes() {
    let output = diff_binary_with_ir(
        "unrolled_bytes",
        "unrolled_bytes.rs",
        &["-Copt-level=3"],
        |ir| {
            use wz_ir::{BlockId, Opcode};
            let module = dumped_module_with(ir, "byte_tag");
            for (name, products) in [("byte_tag", 1), ("short_tag", 2)] {
                let f = module.defined_func(module.find_func_by_name(name).unwrap()).unwrap();
                let mut count = 0;
                for bb in 0..f.blocks.len() {
                    for i in f.block_insts(BlockId::from_usize(bb)) {
                        let op = f.insts[i.index()].op;
                        assert!(!matches!(op, Opcode::Load | Opcode::Store), "{name}: {op:?}");
                        count += usize::from(op == Opcode::Mul);
                    }
                }
                assert_eq!(count, products, "{name}");
            }
        },
    );
    assert_ok("unrolled_bytes", &output);
    assert_eq!(output.stdout.iter().filter(|&&b| b == b'\n').count(), 256);
}

#[test]
fn byte_validation_vectorizes_and_matches_llvm() {
    let output = diff_binary_with_ir(
        "validate_bytes",
        "validate_bytes.rs",
        &["-Copt-level=3"],
        |ir| {
            let module = dumped_module_with(ir, "invalid");
            for name in ["invalid", "valid"] {
                let id = module.find_func_by_name(name).unwrap();
                let f = module.defined_func(id).unwrap();
                assert!(
                    (0..f.blocks.len()).any(|bb| {
                        f.block_insts(wz_ir::BlockId::from_usize(bb))
                            .any(|i| f.insts[i.index()].op == wz_ir::Opcode::VecReduceUMax)
                    }),
                    "{name} should reduce NEON comparison masks"
                );
            }
        },
    );
    assert_ok("validate_bytes", &output);
}

/// Regression tests for GitHub issues #21, #24, and #25 on native Apple Silicon ARM64.
#[test]
fn issues_21_24_25_native_arm64_regressions() {
    for opt in ["-Copt-level=2", "-Copt-level=3"] {
        let out21 = diff_binary("issue21", "issue_21_option_is_some.rs", &[opt]);
        assert_eq!(String::from_utf8_lossy(&out21.stdout), "issue21 ok\n");

        for cgu in ["-Ccodegen-units=1", "-Ccodegen-units=16"] {
            let out24 = diff_binary(
                "issue24",
                "issue_24_empty_loop_phi.rs",
                &[
                    opt,
                    cgu,
                    "-Cdebuginfo=2",
                    "-Cdebug-assertions=on",
                    "-Coverflow-checks=on",
                ],
            );
            assert_eq!(String::from_utf8_lossy(&out24.stdout), "issue24 ok 40\n");
        }
    }

    for opt in ["-Copt-level=0", "-Copt-level=3"] {
        for cgu in ["-Ccodegen-units=1", "-Ccodegen-units=16"] {
            let out25 = diff_binary("issue25", "issue_25_ucvtf_fp16.rs", &[opt, cgu]);
            assert_eq!(String::from_utf8_lossy(&out25.stdout), "issue25 ok\n");

            let out27 = diff_binary("issue27_sdot", "issue_27_sdot_inline_asm.rs", &[opt, cgu]);
            assert_eq!(
                String::from_utf8_lossy(&out27.stdout),
                "issue27 sdot ok 96 -280 -82 6404 6006\n"
            );

            let out_ts = diff_binary("ts1840_asm", "inline_asm_fuzz_parity.rs", &[opt, cgu]);
            assert!(
                String::from_utf8_lossy(&out_ts.stdout).starts_with("ts1840 ok "),
                "unexpected stdout: {}",
                String::from_utf8_lossy(&out_ts.stdout)
            );
        }
    }
}

/// A static with `extern_weak` linkage holds the address of the symbol it names.
#[test]
fn extern_weak_statics_hold_addresses() {
    for opt in ["-Copt-level=0", "-Copt-level=3"] {
        let out = diff_binary("extern_weak", "extern_weak.rs", &[opt]);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "weak Some(5) direct 5 atoi 12345 environ true\n"
        );
    }
}
