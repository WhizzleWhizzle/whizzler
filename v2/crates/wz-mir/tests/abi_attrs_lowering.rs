//! Live `rustc` tests: `wz-mir` populates `wz_ir::Signature` ABI attributes (`sret`,
//! `byval`, `zext`, `sext`) on function definitions, extern declarations, and every
//! indirect call site (`indirect_call`, `invoke indirect`), inspected via the IR dump.

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_driver;

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use wz_ir::{
    AbiExt, CallTarget, InterpConfig, InterpOutcome, InterpStatus, InterpValue, Interpreter,
    Module, Opcode, ParamKind, Signature, TypeId, decode_module, print_module, verify_module,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// IR-level tests opt in to the IR-only skeleton emitter (no machine-code backend yet).
const IR_ONLY_ENV: (&str, &str) = ("WHIZZLER_V2_EMITTER", "ir-only");

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_mir_abi_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn backend_dylib_path() -> PathBuf {
    let bin_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let target_dir = bin_exe
        .parent()
        .expect("whizzlerd-v2 must live in target dir");
    let filename = if cfg!(target_os = "macos") {
        "librustc_codegen_whizzler_v2.dylib"
    } else if cfg!(target_os = "windows") {
        "rustc_codegen_whizzler_v2.dll"
    } else {
        "librustc_codegen_whizzler_v2.so"
    };
    let direct = target_dir.join(filename);
    assert!(direct.is_file(), "could not locate {}", direct.display());
    direct
}

fn nightly_rustc_path() -> PathBuf {
    if let Ok(rustc) = std::env::var("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    if let Ok(out) = Command::new("rustup")
        .args(["which", "--toolchain", "nightly-2026-11-13", "rustc"])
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

/// Compiles `src` as a lib crate through the wz-mir backend and returns the verified module
/// plus its printed IR text.
fn compile(crate_name: &str, src: &str) -> (Module, String) {
    let tmp = TempDirGuard(unique_temp_dir(crate_name));
    let src_path = tmp.0.join(format!("{crate_name}.rs"));
    let rlib_path = tmp.0.join(format!("lib{crate_name}.rlib"));
    let ir_dir = tmp.0.join("ir");
    fs::create_dir_all(&ir_dir).expect("create ir dump dir");
    fs::write(&src_path, src).expect("write test rust source");

    let output = Command::new(nightly_rustc_path())
        .arg(format!(
            "-Zcodegen-backend={}",
            backend_dylib_path().display()
        ))
        .arg("--crate-type=lib")
        .arg(format!("--crate-name={crate_name}"))
        .arg("--edition=2024")
        .args(["-C", "codegen-units=1"])
        .arg(&src_path)
        .arg("-o")
        .arg(&rlib_path)
        .env(IR_ONLY_ENV.0, IR_ONLY_ENV.1)
        .env("WZ_MIR_DUMP_IR_DIR", &ir_dir)
        .output()
        .expect("spawn rustc with wz-mir backend");
    assert!(
        output.status.success(),
        "rustc failed for `{crate_name}`:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let mut bins: Vec<PathBuf> = fs::read_dir(&ir_dir)
        .expect("read ir dump dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".wzir.bin"))
        .collect();
    bins.sort();
    assert!(!bins.is_empty(), "expected dumped .wzir.bin file");
    let module = decode_module(&fs::read(&bins[0]).unwrap()).expect("decode wzir.bin");
    let text = print_module(&module);
    if let Err(errs) = verify_module(&module) {
        panic!("verify_module failed for `{crate_name}`: {errs:#?}\n--- IR ---\n{text}");
    }
    (module, text)
}

fn fn_sig<'m>(module: &'m Module, name: &str) -> &'m Signature {
    &module
        .functions
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("function `{name}` not found"))
        .sig
}

/// All indirect call-site signatures (`IndirectCall`, indirect `Invoke` / `TailCall`)
/// inside function `name`, with the opcode that carries each.
fn indirect_sites(module: &Module, name: &str) -> Vec<(Opcode, Signature)> {
    let func = module.functions.iter().find(|f| f.name == name).unwrap();
    let mut out = Vec::new();
    for bb in 0..func.blocks.len() {
        for inst_id in func.block_insts(wz_ir::BlockId::from_usize(bb)) {
            let inst = &func.insts[inst_id.index()];
            if matches!(
                inst.op,
                Opcode::IndirectCall | Opcode::Invoke | Opcode::TailCall
            ) && let CallTarget::Indirect(sig) = &func.aux_calls[inst.aux as usize].target
            {
                out.push((inst.op, sig.clone()));
            }
        }
    }
    out
}

fn run_u64(module: &Module, name: &str, args: &[InterpValue]) -> u64 {
    let fid = module.functions.iter().find(|f| f.name == name).unwrap().id;
    match Interpreter::new(module, InterpConfig::default()).run(fid, args) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => vals[0].as_u64().expect("integer return"),
        other => panic!("`{name}` failed: {other:?}\n{}", print_module(module)),
    }
}

const BIG: &str = r#"
#[derive(Clone, Copy)]
pub struct Big(pub [u64; 4]);
"#;

#[test]
fn rust_fn_returning_32_byte_struct_marks_sret() {
    let src = format!(
        "{BIG}{}",
        r#"
#[inline(never)]
#[unsafe(no_mangle)]
pub fn make_big(a: u64) -> Big {
    Big([a, a + 1, a + 2, a + 3])
}

#[unsafe(no_mangle)]
pub fn use_big(a: u64) -> u64 {
    let b = make_big(a);
    b.0[0] + b.0[3]
}
"#
    );
    let (module, text) = compile("abi_sret_rust", &src);
    let sig = fn_sig(&module, "make_big");
    assert_eq!(sig.params, vec![TypeId::PTR, TypeId::I64], "{text}");
    assert_eq!(
        sig.sret_index(),
        Some(0),
        "Rust-ABI sret must be marked: {sig:?}"
    );
    assert!(sig.returns.is_empty());
    assert!(
        text.contains("func @make_big(%v0: ptr sret [nonnull noalias], %v1: i64)"),
        "printed definition should carry `sret [nonnull noalias]`:\n{text}"
    );
    // The direct call site uses the callee's signature; semantics are unchanged.
    assert_eq!(
        run_u64(&module, "use_big", &[InterpValue::i64(10)]),
        10 + 13
    );
}

#[test]
fn extern_c_narrow_ints_carry_zext_sext() {
    let src = r#"
#[unsafe(no_mangle)]
pub extern "C" fn narrow(a: u8, b: i16, c: bool) -> i16 {
    a as i16 + b + c as i16
}

unsafe extern "C" {
    fn ext_narrow(a: u8, b: i8) -> u16;
}

#[unsafe(no_mangle)]
pub fn call_ext(a: u8) -> u16 {
    unsafe { ext_narrow(a, -1) }
}
"#;
    let (module, text) = compile("abi_ext_c", src);
    let sig = fn_sig(&module, "narrow");
    assert_eq!(sig.params.len(), 3, "{text}");
    // Match rustc_target::callconv's per-target C ABI integer extension contract:
    // - Apple (DarwinPCS / Darwin SysV64) and Windows MSVC extend narrow integer params & returns.
    // - Linux SysV64 extends narrow integer params, not non-bool integer returns.
    // - Linux AAPCS64 leaves narrow integer params and returns unextended.
    let expect_param_ext = !cfg!(all(target_os = "linux", target_arch = "aarch64"));
    let expect_ret_ext = cfg!(any(target_vendor = "apple", target_os = "windows"));
    let p_zext = if expect_param_ext { AbiExt::Zext } else { AbiExt::None };
    let p_sext = if expect_param_ext { AbiExt::Sext } else { AbiExt::None };
    let r_zext = if expect_ret_ext { AbiExt::Zext } else { AbiExt::None };
    let r_sext = if expect_ret_ext { AbiExt::Sext } else { AbiExt::None };

    assert_eq!(sig.param_attr(0).ext, p_zext, "u8 param: {sig:?}");
    assert_eq!(sig.param_attr(1).ext, p_sext, "i16 param: {sig:?}");
    assert_eq!(sig.param_attr(2).ext, p_zext, "bool param: {sig:?}");
    assert_eq!(sig.ret_attr(0).ext, r_sext, "i16 return: {sig:?}");
    if expect_param_ext {
        assert!(text.contains("i8 zext"), "{text}");
    }
    if expect_ret_ext {
        assert!(text.contains("-> i16 sext"), "{text}");
    }

    let ext = module
        .extern_funcs
        .iter()
        .find(|e| e.name == "ext_narrow")
        .expect("ext_narrow extern declared");
    assert_eq!(ext.sig.param_attr(0).ext, p_zext, "{:?}", ext.sig);
    assert_eq!(ext.sig.param_attr(1).ext, p_sext, "{:?}", ext.sig);
    assert_eq!(ext.sig.ret_attr(0).ext, r_zext, "{:?}", ext.sig);
    let expected_extern = match (expect_param_ext, expect_ret_ext) {
        (true, true) => "extern func @ext_narrow(i8 zext, i8 sext) -> i16 zext",
        (true, false) => "extern func @ext_narrow(i8 zext, i8 sext) -> i16",
        (false, _) => "extern func @ext_narrow(i8, i8) -> i16",
    };
    assert!(text.contains(expected_extern), "{text}");
}

#[test]
fn indirect_call_through_fn_pointer_marks_sret_at_call_site() {
    let src = format!(
        "{BIG}{}",
        r#"
#[unsafe(no_mangle)]
pub fn call_ptr(f: fn(u64) -> Big, x: u64) -> u64 {
    let b = f(x);
    b.0[1]
}

#[unsafe(no_mangle)]
pub extern "C" fn call_c_ptr(f: extern "C" fn(u8) -> Big, x: u8) -> u64 {
    f(x).0[2]
}
"#
    );
    let (module, text) = compile("abi_sret_fnptr", &src);
    let sites = indirect_sites(&module, "call_ptr");
    assert!(
        !sites.is_empty(),
        "expected an indirect call in call_ptr:\n{text}"
    );
    for (op, sig) in &sites {
        assert_eq!(sig.sret_index(), Some(0), "{op} site lacks sret: {sig:?}");
        assert_eq!(sig.params, vec![TypeId::PTR, TypeId::I64]);
    }
    assert!(
        text.contains("sig((ptr sret, i64) cc=rust)"),
        "printed indirect call site should carry sret:\n{text}"
    );

    // extern "C" pointer: sret plus target-appropriate u8 extension.
    let expected_u8_ext = if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        AbiExt::None
    } else {
        AbiExt::Zext
    };
    let c_sites = indirect_sites(&module, "call_c_ptr");
    assert!(!c_sites.is_empty(), "{text}");
    for (op, sig) in &c_sites {
        assert_eq!(sig.sret_index(), Some(0), "{op}: {sig:?}");
        assert_eq!(sig.param_attr(1).ext, expected_u8_ext, "{op}: {sig:?}");
    }
}

#[test]
fn dyn_trait_method_returning_large_struct_marks_sret() {
    let src = format!(
        "{BIG}{}",
        r#"
pub trait Maker {
    fn make(&self, x: u64) -> Big;
}

pub struct Guard(pub u64);
impl Drop for Guard {
    #[inline(never)]
    fn drop(&mut self) {
        std::hint::black_box(self.0);
    }
}

#[unsafe(no_mangle)]
pub fn call_dyn(m: &dyn Maker, x: u64) -> u64 {
    m.make(x).0[2]
}

/// A live `Drop` local across the call turns it into an `invoke` with an unwind edge.
#[unsafe(no_mangle)]
pub fn call_dyn_guarded(m: &dyn Maker, x: u64) -> u64 {
    let g = Guard(x);
    let r = m.make(x).0[3];
    drop(g);
    r
}
"#
    );
    let (module, text) = compile("abi_sret_dyn", &src);
    let sites = indirect_sites(&module, "call_dyn");
    assert!(
        !sites.is_empty(),
        "expected a vtable call in call_dyn:\n{text}"
    );
    for (op, sig) in &sites {
        assert_eq!(sig.sret_index(), Some(0), "{op}: {sig:?}");
        assert_eq!(sig.params, vec![TypeId::PTR, TypeId::PTR, TypeId::I64]);
        assert_eq!(sig.param_attr(1).kind, ParamKind::Plain);
    }
    let guarded = indirect_sites(&module, "call_dyn_guarded");
    assert!(
        guarded
            .iter()
            .any(|(op, sig)| *op == Opcode::Invoke && sig.sret_index() == Some(0)),
        "expected `invoke indirect` with sret in call_dyn_guarded: {guarded:?}\n{text}"
    );
    assert!(text.contains("invoke indirect"), "{text}");
}
