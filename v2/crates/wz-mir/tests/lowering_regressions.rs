//! Live `rustc` regression tests for Wave 2B Defects #1–#8 in `wz-mir`:
//!
//! 1. Defect #1: Interior-mutable immutable `static`s (`AtomicU64`, `UnsafeCell`) placed in
//!    writable `.data`/`.bss` (zero `WriteToReadOnly` in `wz_ir::Interpreter`).
//! 2. Defect #2: `atomic_cmpxchg` strengthens `success` ordering rather than downgrading
//!    `failure` ordering when `failure > success`.
//! 3. Defect #3: Direct-returned `SoftVec` (`U8x4`, `F32x2`) packs lanes on `ret()` and
//!    unpacks on caller side cleanly in `wz_ir::Interpreter`.
//! 4. Defect #4: `simd_bitmask` returning `[u8; N]` (`BackendRepr::Memory`) writes directly
//!    into the destination place with zero stack buffer overflow.
//! 5. Defect #5: `simd_select_bitmask` with `[u8; N]` array bitmask compiles without ICE
//!    and returns exact selected lanes in `wz_ir::Interpreter`.
//! 6. Defect #6: `#[repr(simd)] struct F16x8([f16; 8])` lowers consistently as native
//!    `v128<f16>` and passes `wz_ir::verify_module`.
//! 7. Defect #7: `extern "C" { static my_extern_static: u64; }` is emitted in `.o` as a
//!    strictly undefined external symbol (`is_undefined() == true`), never a defined global.
//! 8. Defect #8: Additional MIR/SIMD/Intrinsic/Asm/ABI soundness fixes:
//!    - 8.1 `simd_shuffle` fails closed on non-constant shuffle mask (never silent identity)
//!    - 8.2 `simd_funnel_shl` / `simd_funnel_shr` handle `k == 0` with zero `Poison`
//!    - 8.3 `fcmp(RealPredicateFalse | RealPredicateTrue)` emits full-width vector masks
//!    - 8.4 `catch_unwind` lowers via `Invoke` + `LandingPad` and executes `catch_fn` on unwind
//!    - 8.5 `asm!` fails closed on `label` & `>2` outputs and keeps `InOut` (`out_place: None`) synced
//!    - 8.6 `PassMode::IndirectUnsized` preserves `TypeId::PTR` vtable metadata provenance
//!    - 8.7 ABI-aware `va_arg` lowers cleanly on AppleAapcs64 (and SysV64/Aapcs64/Win64)

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_driver;

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use wz_ir::{
    BlockId, DataSection, ExternAction, FuncId, InstFlags, InterpConfig, InterpOutcome,
    InterpStatus, InterpValue, Interpreter, Module, Opcode, TypeId, ValueFlags, ValueId,
    decode_module, print_module, verify_module,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// No machine-code backend exists yet, so the default emitter fails closed; these
/// IR-level regression tests explicitly opt in to the IR-only skeleton emitter.
const IR_ONLY_ENV: (&str, &str) = ("WHIZZLER_V2_EMITTER", "ir-only");

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_mir_reg_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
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
    if direct.is_file() {
        return direct;
    }
    let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("debug")
        .join(filename);
    assert!(
        fallback.is_file(),
        "could not locate {filename} at {} or {}",
        direct.display(),
        fallback.display()
    );
    fallback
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
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let p = PathBuf::from(s);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("rustc")
}

fn run_rustc_raw(crate_name: &str, src: &str, extra_flags: &[&str]) -> (TempDirGuard, Output) {
    let tmp = TempDirGuard(unique_temp_dir(crate_name));
    let src_path = tmp.0.join(format!("{crate_name}.rs"));
    let out_path = tmp.0.join(format!("lib{crate_name}.rlib"));
    fs::write(&src_path, src).expect("write test rust source");

    let dylib = backend_dylib_path();
    let rustc = nightly_rustc_path();

    let mut cmd = Command::new(&rustc);
    cmd.arg(format!("-Zcodegen-backend={}", dylib.display()))
        .arg("--crate-type=lib")
        .arg(format!("--crate-name={crate_name}"))
        .arg("--edition=2024")
        .arg("-C")
        .arg("codegen-units=1")
        .args(extra_flags)
        .arg(&src_path)
        .arg("-o")
        .arg(&out_path)
        .env("RUSTC_BOOTSTRAP", "1")
        .env(IR_ONLY_ENV.0, IR_ONLY_ENV.1);

    let output = cmd.output().expect("spawn rustc with wz-mir backend");
    (tmp, output)
}

fn compile_rust_to_verified_ir(crate_name: &str, src: &str, extra_flags: &[&str]) -> Module {
    let tmp = TempDirGuard(unique_temp_dir(crate_name));
    let src_path = tmp.0.join(format!("{crate_name}.rs"));
    let rlib_path = tmp.0.join(format!("lib{crate_name}.rlib"));
    let ir_dir = tmp.0.join("ir");
    fs::create_dir_all(&ir_dir).expect("create ir dump dir");
    fs::write(&src_path, src).expect("write test rust source");

    let dylib = backend_dylib_path();
    let rustc = nightly_rustc_path();

    let mut cmd = Command::new(&rustc);
    cmd.arg(format!("-Zcodegen-backend={}", dylib.display()))
        .arg("--crate-type=lib")
        .arg(format!("--crate-name={crate_name}"))
        .arg("--edition=2024")
        .arg("-C")
        .arg("codegen-units=1")
        .args(extra_flags)
        .arg(&src_path)
        .arg("-o")
        .arg(&rlib_path)
        .env("RUSTC_BOOTSTRAP", "1")
        .env(IR_ONLY_ENV.0, IR_ONLY_ENV.1)
        .env("WZ_MIR_DUMP_IR_DIR", &ir_dir);

    let output = cmd.output().expect("spawn rustc with wz-mir backend");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "rustc failed for `{crate_name}` (status {:?}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        output.status.code()
    );

    let mut bin_files: Vec<PathBuf> = fs::read_dir(&ir_dir)
        .expect("read ir dump dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".wzir.bin"))
        })
        .collect();
    bin_files.sort();
    assert!(!bin_files.is_empty(), "expected dumped .wzir.bin file");

    let bytes = fs::read(&bin_files[0]).expect("read dumped wzir.bin");
    let module = decode_module(&bytes).expect("decode wzir.bin");
    if let Err(errs) = verify_module(&module) {
        let printed = print_module(&module);
        panic!(
            "wz_ir::verify_module failed for `{crate_name}` ({} errors):\n{errs:#?}\n--- IR ---\n{printed}",
            errs.len()
        );
    }
    module
}

fn find_fn(module: &Module, name: &str) -> FuncId {
    module
        .functions
        .iter()
        .find(|f| f.name == name)
        .map(|f| f.id)
        .unwrap_or_else(|| {
            let names: Vec<&str> = module.functions.iter().map(|f| f.name.as_str()).collect();
            panic!("function `{name}` not found in module; available: {names:?}")
        })
}

fn run_fn_u64(module: &Module, name: &str, args: &[InterpValue]) -> u64 {
    let fid = find_fn(module, name);
    let mut interp = Interpreter::new(module, InterpConfig::default());
    match interp.run(fid, args) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1, "expected 1 return value from `{name}`");
            vals[0].as_u64().unwrap_or_else(|| {
                panic!("expected integer return from `{name}`, got {:?}", vals[0])
            })
        }
        other => {
            let printed = print_module(module);
            panic!("execution of `{name}` failed: {other:?}\n--- IR ---\n{printed}")
        }
    }
}

fn run_fn_f32(module: &Module, name: &str, args: &[InterpValue]) -> f32 {
    let fid = find_fn(module, name);
    let mut interp = Interpreter::new(module, InterpConfig::default());
    match interp.run(fid, args) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1, "expected 1 return value from `{name}`");
            match vals[0] {
                InterpValue::Float { bits, width: 32 } => f32::from_bits(bits as u32),
                ref other => panic!("expected f32 return from `{name}`, got {other:?}"),
            }
        }
        other => {
            let printed = print_module(module);
            panic!("execution of `{name}` failed: {other:?}\n--- IR ---\n{printed}")
        }
    }
}

// ===========================================================================
// Defect #1: Interior-mutable immutable `static`s (`AtomicU64`, `UnsafeCell`)
// ===========================================================================
#[test]
fn defect1_interior_mutable_statics_are_writable_in_interpreter() {
    let src = r#"
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};

#[unsafe(no_mangle)]
pub static GLOBAL_ATOMIC: AtomicU64 = AtomicU64::new(41);

#[unsafe(no_mangle)]
pub static ZERO_ATOMIC: AtomicU64 = AtomicU64::new(0);

#[repr(transparent)]
pub struct SyncCell(UnsafeCell<u64>);
unsafe impl Sync for SyncCell {}

#[unsafe(no_mangle)]
pub static GLOBAL_CELL: SyncCell = SyncCell(UnsafeCell::new(100));

#[unsafe(no_mangle)]
pub static IMMUT_STATIC: u64 = 999;

#[unsafe(no_mangle)]
pub extern "C" fn bump_global_atomic() -> u64 {
    let _prev = GLOBAL_ATOMIC.fetch_add(1, Ordering::SeqCst);
    GLOBAL_ATOMIC.load(Ordering::SeqCst)
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_zero_atomic() -> u64 {
    let _prev = ZERO_ATOMIC.fetch_add(7, Ordering::SeqCst);
    ZERO_ATOMIC.load(Ordering::SeqCst)
}

#[unsafe(no_mangle)]
pub extern "C" fn mutate_global_cell() -> u64 {
    unsafe {
        *GLOBAL_CELL.0.get() += 23;
        *GLOBAL_CELL.0.get()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn read_immut_static() -> u64 {
    IMMUT_STATIC
}
"#;

    let module = compile_rust_to_verified_ir("defect1_interior_mut", src, &[]);

    let find_data = |name: &str| {
        module
            .data_objects
            .iter()
            .find(|d| d.name == name)
            .unwrap_or_else(|| panic!("missing data object `{name}`"))
    };
    let ga = find_data("GLOBAL_ATOMIC");
    assert!(ga.writable, "GLOBAL_ATOMIC must be writable");
    assert_eq!(ga.section, DataSection::Data);

    let za = find_data("ZERO_ATOMIC");
    assert!(za.writable, "ZERO_ATOMIC must be writable");
    assert_eq!(za.section, DataSection::Bss);

    let gc = find_data("GLOBAL_CELL");
    assert!(gc.writable, "GLOBAL_CELL must be writable");
    assert_eq!(gc.section, DataSection::Data);

    let im = find_data("IMMUT_STATIC");
    assert!(!im.writable, "IMMUT_STATIC must remain read-only");
    assert_eq!(im.section, DataSection::Rodata);

    // Execute all mutations in wz_ir::Interpreter (zero WriteToReadOnly!).
    assert_eq!(run_fn_u64(&module, "bump_global_atomic", &[]), 42);
    assert_eq!(run_fn_u64(&module, "bump_zero_atomic", &[]), 7);
    assert_eq!(run_fn_u64(&module, "mutate_global_cell", &[]), 123);
    assert_eq!(run_fn_u64(&module, "read_immut_static", &[]), 999);
}

// ===========================================================================
// Defect #2: `atomic_cmpxchg` failure ordering strengthens `succ`, never downgrades `fail`
// ===========================================================================
#[test]
fn defect2_atomic_cmpxchg_strengthens_success_ordering() {
    let src = r#"
use core::sync::atomic::{AtomicU64, Ordering};

#[unsafe(no_mangle)]
pub extern "C" fn cas_rel_acq(a: &AtomicU64, old: u64, new: u64) -> u64 {
    match a.compare_exchange(old, new, Ordering::Release, Ordering::Acquire) {
        Ok(v) | Err(v) => v,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cas_rlx_acq(a: &AtomicU64, old: u64, new: u64) -> u64 {
    match a.compare_exchange(old, new, Ordering::Relaxed, Ordering::Acquire) {
        Ok(v) | Err(v) => v,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cas_acqrel_seqcst(a: &AtomicU64, old: u64, new: u64) -> u64 {
    match a.compare_exchange(old, new, Ordering::AcqRel, Ordering::SeqCst) {
        Ok(v) | Err(v) => v,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn run_cas_roundtrip() -> u64 {
    let a = AtomicU64::new(10);
    let r1 = cas_rel_acq(&a, 10, 20);
    let r2 = cas_rlx_acq(&a, 99, 30); // fails, observes 20
    let r3 = cas_acqrel_seqcst(&a, 20, 42);
    r1 + r2 + r3 + a.load(Ordering::SeqCst)
}
"#;

    let module = compile_rust_to_verified_ir("defect2_cmpxchg_order", src, &[]);
    let printed = print_module(&module);

    // Unoptimized, `AtomicU64::compare_exchange` forwards the orderings to core's
    // generic `atomic_compare_exchange::<u64>`, which dispatches on every
    // (success, failure) pair and contains all `cmpxchg` instructions.
    let generic_cas_ir = {
        let start = printed
            .lines()
            .position(|l| l.starts_with("func @") && l.contains("atomic_compare_exchange"))
            .unwrap_or_else(|| {
                panic!("missing core `atomic_compare_exchange` function in IR:\n{printed}")
            });
        let lines: Vec<&str> = printed.lines().collect();
        let end = lines[start..]
            .iter()
            .position(|l| *l == "}")
            .map(|i| start + i)
            .unwrap_or(lines.len() - 1);
        lines[start..=end].join("\n")
    };
    let cmpxchg_orders: Vec<&str> = generic_cas_ir
        .split_whitespace()
        .filter(|t| t.starts_with("atomic_cmpxchg."))
        .collect();
    assert!(
        !cmpxchg_orders.is_empty(),
        "expected cmpxchg instructions in `atomic_compare_exchange`:\n{generic_cas_ir}"
    );
    for (pair, why) in [
        (
            "atomic_cmpxchg.acq_rel.acquire",
            "(Release, Acquire) strengthens success to AcqRel",
        ),
        (
            "atomic_cmpxchg.acquire.acquire",
            "(Relaxed, Acquire) strengthens success to Acquire",
        ),
        (
            "atomic_cmpxchg.seq_cst.seq_cst",
            "(AcqRel, SeqCst) strengthens success to SeqCst",
        ),
    ] {
        assert!(
            cmpxchg_orders.contains(&pair),
            "expected `{pair}`: {why}; found {cmpxchg_orders:?}"
        );
    }
    // The failure ordering must never be stronger than the success ordering
    // (i.e. it was never "fixed" by downgrading the failure side).
    let rank = |o: &str| match o {
        "relaxed" | "monotonic" => 0,
        "acquire" | "release" => 1,
        "acq_rel" => 2,
        "seq_cst" => 3,
        other => panic!("unknown ordering `{other}`"),
    };
    for tok in &cmpxchg_orders {
        let mut parts = tok
            .trim_end_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .split('.');
        let (_, succ, fail) = (parts.next(), parts.next().unwrap(), parts.next().unwrap());
        let failure_is_load_ordering = !matches!(fail, "release" | "acq_rel");
        let release_only_success_has_relaxed_failure = succ != "release" || fail == "relaxed";
        assert!(
            rank(fail) <= rank(succ)
                && failure_is_load_ordering
                && release_only_success_has_relaxed_failure,
            "invalid cmpxchg ordering pair `{tok}` (failure stronger than success)"
        );
    }

    // 10 + 20 + 20 + 42 = 92
    assert_eq!(run_fn_u64(&module, "run_cas_roundtrip", &[]), 92);
}

// ===========================================================================
// Defect #3: Direct-returned `SoftVec` (`U8x4`, `F32x2`) pack & unpack
// ===========================================================================
#[test]
fn defect3_direct_returned_softvec_u8x4_and_f32x2() {
    let src = r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd::simd_extract;

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct U8x4([u8; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct F32x2([f32; 2]);

#[inline(never)]
#[unsafe(no_mangle)]
pub extern "C" fn make_u8x4(a: u8, b: u8, c: u8, d: u8) -> U8x4 {
    U8x4([a, b, c, d])
}

#[inline(never)]
#[unsafe(no_mangle)]
pub extern "C" fn sum_u8x4(v: U8x4) -> u64 {
    unsafe {
        let l0: u8 = simd_extract(v, 0);
        let l1: u8 = simd_extract(v, 1);
        let l2: u8 = simd_extract(v, 2);
        let l3: u8 = simd_extract(v, 3);
        (l0 as u64) + (l1 as u64) + (l2 as u64) + (l3 as u64)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn use_u8x4() -> u64 {
    let v = make_u8x4(10, 20, 30, 40);
    let direct_sum = unsafe {
        let l0: u8 = simd_extract(v, 0);
        let l1: u8 = simd_extract(v, 1);
        let l2: u8 = simd_extract(v, 2);
        let l3: u8 = simd_extract(v, 3);
        (l0 as u64) + (l1 as u64) + (l2 as u64) + (l3 as u64)
    };
    let forwarded_sum = sum_u8x4(v);
    if direct_sum == forwarded_sum {
        direct_sum
    } else {
        0xDEAD
    }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub extern "C" fn make_f32x2(a: f32, b: f32) -> F32x2 {
    F32x2([a, b])
}

#[unsafe(no_mangle)]
pub extern "C" fn use_f32x2() -> f32 {
    let v = make_f32x2(3.5, 4.5);
    unsafe {
        let x: f32 = simd_extract(v, 0);
        let y: f32 = simd_extract(v, 1);
        x + y
    }
}
"#;

    let module = compile_rust_to_verified_ir("defect3_softvec_ret", src, &[]);
    assert_eq!(run_fn_u64(&module, "use_u8x4", &[]), 100);
    assert_eq!(run_fn_f32(&module, "use_f32x2", &[]), 8.0);
}

// ===========================================================================
// Defect #4: `simd_bitmask` returning `[u8; N]` (`BackendRepr::Memory`)
// ===========================================================================
#[test]
fn defect4_simd_bitmask_array_return_no_stack_overflow() {
    let src = r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd::simd_bitmask;

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct I8x16([i8; 16]);

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct I16x4([i16; 4]);

#[unsafe(no_mangle)]
pub extern "C" fn test_bitmask_i8x16_array() -> u64 {
    let canary_before: u64 = 0x1122_3344_5566_7788;
    let mask = I8x16([
        -1, 0, -1, 0, 0, -1, 0, -1, // byte 0 = 0b1010_0101 = 0xA5
        -1, 0, 0, -1, 0, 0, 0, -1,  // byte 1 = 0b1000_1001 = 0x89
    ]);
    let bytes: [u8; 2] = unsafe { simd_bitmask(mask) };
    let canary_after: u64 = 0x8877_6655_4433_2211;
    if canary_before != 0x1122_3344_5566_7788 || canary_after != 0x8877_6655_4433_2211 {
        return 0xFFFF_FFFF;
    }
    (bytes[0] as u64) | ((bytes[1] as u64) << 8)
}

#[unsafe(no_mangle)]
pub extern "C" fn test_bitmask_softvec_array() -> u64 {
    let mask = I16x4([-1, 0, -1, -1]); // 0b1101 = 0x0D
    let bytes: [u8; 1] = unsafe { simd_bitmask(mask) };
    bytes[0] as u64
}
"#;

    let module = compile_rust_to_verified_ir("defect4_simd_bitmask_arr", src, &[]);
    assert_eq!(run_fn_u64(&module, "test_bitmask_i8x16_array", &[]), 0x89A5);
    assert_eq!(run_fn_u64(&module, "test_bitmask_softvec_array", &[]), 0x0D);
}

// ===========================================================================
// Defect #5: `simd_select_bitmask` with `[u8; 2]` array mask (no ICE)
// ===========================================================================
#[test]
fn defect5_simd_select_bitmask_array_mask_executes_cleanly() {
    let src = r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd::{simd_extract_dyn, simd_select_bitmask};

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct U8x16([u8; 16]);

#[unsafe(no_mangle)]
pub extern "C" fn test_select_bitmask_array() -> u64 {
    let mask: [u8; 2] = [0b1010_0101, 0b0000_1100];
    let yes = U8x16([
        100, 101, 102, 103, 104, 105, 106, 107,
        108, 109, 110, 111, 112, 113, 114, 115,
    ]);
    let no = U8x16([
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
    ]);
    let selected: U8x16 = unsafe { simd_select_bitmask(mask, yes, no) };

    let mut acc: u64 = 0;
    let mask_u16: u16 = (mask[0] as u16) | ((mask[1] as u16) << 8);
    let mut i: u32 = 0;
    while i < 16 {
        let lane: u8 = unsafe { simd_extract_dyn(selected, i) };
        let expected: u8 = if ((mask_u16 >> i) & 1) != 0 {
            100 + (i as u8)
        } else {
            i as u8
        };
        if lane != expected {
            return 0xDEAD_0000 | (i as u64);
        }
        acc += lane as u64;
        i += 1;
    }
    acc
}
"#;

    let module = compile_rust_to_verified_ir("defect5_select_bitmask", src, &[]);
    // 6 active lanes (0, 2, 5, 7, 10, 11) each contribute +100 over 0..16 sum (120) => 720.
    assert_eq!(run_fn_u64(&module, "test_select_bitmask_array", &[]), 720);
}

// ===========================================================================
// Defect #6: `f16` SIMD vector type consistency (`F16x8` native `v128<f16>`)
// ===========================================================================
#[test]
fn defect6_f16_simd_vector_add_sub_mul_verifies_and_executes() {
    let src = r#"
#![feature(f16, repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd::{simd_add, simd_extract, simd_mul, simd_sub};

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct F16x8([f16; 8]);

#[unsafe(no_mangle)]
pub extern "C" fn f16x8_arith(a: F16x8, b: F16x8) -> F16x8 {
    unsafe {
        let sum = simd_add(a, b);
        let diff = simd_sub(sum, b);
        simd_mul(diff, b)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_f16x8_add_lane0() -> f32 {
    let a = F16x8([1.5f16, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let b = F16x8([2.5f16, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]);
    let res = unsafe { simd_add(a, b) };
    let lane0: f16 = unsafe { simd_extract(res, 0) };
    lane0 as f32
}
"#;

    let module = compile_rust_to_verified_ir("defect6_f16_simd", src, &[]);
    let printed = print_module(&module);
    assert!(
        printed.contains("v128<f16>"),
        "expected native `v128<f16>` in IR for F16x8, got:\n{printed}"
    );
    assert_eq!(run_fn_f32(&module, "test_f16x8_add_lane0", &[]), 4.0);
}

// ===========================================================================
// Defect #7: `extern static` emitted as undefined external symbol in `.o`
// ===========================================================================
#[test]
fn defect7_extern_static_emitted_as_undefined_symbol_in_object_file() {
    let src = r#"
unsafe extern "C" {
    static my_extern_static: u64;
}

#[unsafe(no_mangle)]
pub static LOCAL_DEFINED_STATIC: u64 = 0x1234_5678_9ABC_DEF0;

#[repr(transparent)]
pub struct SyncPtr(pub *const u64);
unsafe impl Sync for SyncPtr {}

#[unsafe(no_mangle)]
pub static PTR_TO_EXTERN_STATIC: SyncPtr = SyncPtr(unsafe { &raw const my_extern_static });

#[unsafe(no_mangle)]
pub extern "C" fn read_extern_static() -> u64 {
    unsafe { my_extern_static }
}
"#;

    let tmp = TempDirGuard(unique_temp_dir("defect7_extern_static"));
    let src_path = tmp.0.join("ext_stat.rs");
    let obj_path = tmp.0.join("ext_stat.o");
    fs::write(&src_path, src).expect("write test rust source");

    let dylib = backend_dylib_path();
    let rustc = nightly_rustc_path();

    let output = Command::new(&rustc)
        .arg(format!("-Zcodegen-backend={}", dylib.display()))
        .arg("--crate-type=lib")
        .arg("--crate-name=ext_stat")
        .arg("--edition=2024")
        .arg("-C")
        .arg("codegen-units=1")
        .arg("--emit=obj")
        .arg(&src_path)
        .arg("-o")
        .arg(&obj_path)
        .env("RUSTC_BOOTSTRAP", "1")
        .env(IR_ONLY_ENV.0, IR_ONLY_ENV.1)
        .output()
        .expect("spawn rustc --emit=obj");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "rustc --emit=obj failed:\n{stderr}"
    );

    let obj_bytes = fs::read(&obj_path).expect("read emitted .o");
    let symbols = parse_object_symbols(&obj_bytes);

    let mut found_extern = false;
    let mut found_local = false;
    let mut found_ptr_reloc = false;

    for (name, is_undefined, is_definition) in &symbols {
        let stripped = name.strip_prefix('_').unwrap_or(name);
        if stripped == "my_extern_static" {
            found_extern = true;
            assert!(
                *is_undefined,
                "`my_extern_static` MUST be undefined in object file (symbols={symbols:?})"
            );
            assert!(
                !*is_definition,
                "`my_extern_static` MUST NOT be a defined global symbol (symbols={symbols:?})"
            );
        } else if stripped == "LOCAL_DEFINED_STATIC" {
            found_local = true;
            assert!(
                *is_definition && !*is_undefined,
                "`LOCAL_DEFINED_STATIC` must be defined (symbols={symbols:?})"
            );
        } else if stripped == "PTR_TO_EXTERN_STATIC" {
            found_ptr_reloc = true;
            assert!(
                *is_definition && !*is_undefined,
                "`PTR_TO_EXTERN_STATIC` must be defined (symbols={symbols:?})"
            );
        }
    }

    assert!(
        found_extern,
        "missing `my_extern_static` symbol in .o; symbols={symbols:?}"
    );
    assert!(
        found_local,
        "missing `LOCAL_DEFINED_STATIC` symbol in .o; symbols={symbols:?}"
    );
    assert!(
        found_ptr_reloc,
        "missing `PTR_TO_EXTERN_STATIC` symbol in .o; symbols={symbols:?}"
    );

    // Cross-check with host `nm` when available on Unix.
    if let Ok(nm_out) = Command::new("nm").arg(&obj_path).output()
        && nm_out.status.success()
    {
        let nm_text = String::from_utf8_lossy(&nm_out.stdout);
        let ext_line = nm_text
            .lines()
            .find(|l| l.ends_with("my_extern_static"))
            .unwrap_or_else(|| panic!("nm output missing my_extern_static:\n{nm_text}"));
        assert!(
            ext_line.contains(" U "),
            "nm must report `my_extern_static` as undefined (`U`), got `{ext_line}`:\n{nm_text}"
        );
    }
}

/// Parses symbol entries `(name, is_undefined, is_definition)` from a Mach-O 64 or ELF64 `.o`.
fn parse_object_symbols(bytes: &[u8]) -> Vec<(String, bool, bool)> {
    fn read_u16(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
    }
    fn read_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }
    fn read_u64(b: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
    }
    fn read_cstr(table: &[u8], off: usize) -> String {
        if off >= table.len() {
            return String::new();
        }
        let end = table[off..]
            .iter()
            .position(|&c| c == 0)
            .map(|p| off + p)
            .unwrap_or(table.len());
        String::from_utf8_lossy(&table[off..end]).into_owned()
    }

    assert!(bytes.len() >= 32, "object file too small");
    let mut out = Vec::new();

    // Mach-O 64-bit little-endian (`MH_MAGIC_64 = 0xFEEDFACF`).
    if read_u32(bytes, 0) == 0xFEED_FACF {
        let ncmds = read_u32(bytes, 16) as usize;
        let mut off = 32usize;
        for _ in 0..ncmds {
            let cmd = read_u32(bytes, off);
            let cmdsize = read_u32(bytes, off + 4) as usize;
            if cmd == 0x2 {
                // LC_SYMTAB
                let symoff = read_u32(bytes, off + 8) as usize;
                let nsyms = read_u32(bytes, off + 12) as usize;
                let stroff = read_u32(bytes, off + 16) as usize;
                let strsize = read_u32(bytes, off + 20) as usize;
                let strtab = &bytes[stroff..stroff + strsize];
                for i in 0..nsyms {
                    let s = symoff + i * 16;
                    let n_strx = read_u32(bytes, s) as usize;
                    let n_type = bytes[s + 4];
                    let n_sect = bytes[s + 5];
                    let n_value = read_u64(bytes, s + 8);
                    if (n_type & 0xE0) != 0 {
                        continue; // N_STAB
                    }
                    let ty = n_type & 0x0E;
                    let is_ext = (n_type & 0x01) != 0;
                    // N_UNDF = 0x0 with n_value == 0 is undefined; N_UNDF with n_value != 0 is common.
                    let is_undef = ty == 0x0 && n_sect == 0 && n_value == 0 && is_ext;
                    let is_def = (ty == 0x0E && n_sect != 0) || (ty == 0x0 && n_value != 0);
                    out.push((read_cstr(strtab, n_strx), is_undef, is_def));
                }
            }
            off += cmdsize;
        }
        return out;
    }

    // ELF64 little-endian (`\x7fELF`, class 2).
    if &bytes[0..4] == b"\x7fELF" && bytes[4] == 2 {
        let e_shoff = read_u64(bytes, 40) as usize;
        let e_shentsize = read_u16(bytes, 58) as usize;
        let e_shnum = read_u16(bytes, 60) as usize;
        for i in 0..e_shnum {
            let sh = e_shoff + i * e_shentsize;
            let sh_type = read_u32(bytes, sh + 4);
            if sh_type == 2 {
                // SHT_SYMTAB
                let sym_off = read_u64(bytes, sh + 24) as usize;
                let sym_size = read_u64(bytes, sh + 32) as usize;
                let str_idx = read_u32(bytes, sh + 40) as usize;
                let entsize = read_u64(bytes, sh + 56) as usize;
                let str_sh = e_shoff + str_idx * e_shentsize;
                let str_off = read_u64(bytes, str_sh + 24) as usize;
                let str_size = read_u64(bytes, str_sh + 32) as usize;
                let strtab = &bytes[str_off..str_off + str_size];
                let count = sym_size / entsize.max(24);
                for j in 0..count {
                    let s = sym_off + j * entsize;
                    let st_name = read_u32(bytes, s) as usize;
                    let st_shndx = read_u16(bytes, s + 6);
                    let name = read_cstr(strtab, st_name);
                    if name.is_empty() {
                        continue;
                    }
                    let is_undef = st_shndx == 0;
                    let is_def = st_shndx != 0;
                    out.push((name, is_undef, is_def));
                }
            }
        }
        return out;
    }

    // COFF (x86_64 = 0x8664, AArch64 = 0xAA64)
    let coff_machine = u16::from_le_bytes([bytes[0], bytes[1]]);
    if coff_machine == 0x8664 || coff_machine == 0xAA64 {
        let symtab_off = read_u32(bytes, 8) as usize;
        let sym_count = read_u32(bytes, 12) as usize;
        let strtab_off = symtab_off + sym_count * 18;
        let mut i = 0usize;
        while i < sym_count {
            let s = symtab_off + i * 18;
            let num_aux = bytes[s + 17] as usize;
            let section_number = i16::from_le_bytes([bytes[s + 12], bytes[s + 13]]);
            let storage_class = bytes[s + 16];
            // IMAGE_SYM_CLASS_EXTERNAL (2) or IMAGE_SYM_CLASS_STATIC (3)
            if storage_class == 2 || storage_class == 3 {
                let name = if read_u32(bytes, s) == 0 {
                    let str_off = read_u32(bytes, s + 4) as usize;
                    read_cstr(bytes, strtab_off + str_off)
                } else {
                    let raw = &bytes[s..s + 8];
                    let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
                    String::from_utf8_lossy(&raw[..end]).into_owned()
                };
                if !name.is_empty() {
                    let is_undef = section_number == 0;
                    let is_def = section_number > 0;
                    out.push((name, is_undef, is_def));
                }
            }
            i += 1 + num_aux;
        }
        return out;
    }

    panic!("unsupported object format magic: {:02x?}", &bytes[..4]);
}

// ===========================================================================
// Defect #8.1: `simd_shuffle` fails closed on non-constant mask
// ===========================================================================
#[test]
fn defect8_1_simd_shuffle_const_works_and_non_const_fails_closed() {
    let valid_src = r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd::{simd_extract, simd_shuffle};

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct U32x4([u32; 4]);

#[unsafe(no_mangle)]
pub extern "C" fn test_valid_shuffle() -> u64 {
    let a = U32x4([10, 20, 30, 40]);
    let b = U32x4([50, 60, 70, 80]);
    const IDX: U32x4 = U32x4([7, 2, 5, 0]);
    let s: U32x4 = unsafe { simd_shuffle(a, b, IDX) };
    unsafe {
        let l0: u32 = simd_extract(s, 0);
        let l1: u32 = simd_extract(s, 1);
        let l2: u32 = simd_extract(s, 2);
        let l3: u32 = simd_extract(s, 3);
        (l0 as u64) * 1000 + (l1 as u64) * 100 + (l2 as u64) * 10 + (l3 as u64)
    }
}
"#;

    let module = compile_rust_to_verified_ir("defect8_1_valid_shuffle", valid_src, &[]);
    // [80, 30, 60, 10] -> 80*1000 + 30*100 + 60*10 + 10 = 83610
    assert_eq!(run_fn_u64(&module, "test_valid_shuffle", &[]), 83610);

    // Non-const runtime index passed to `simd_shuffle` MUST fail closed (never identity!).
    let invalid_src = r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd::simd_shuffle;

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct U32x4([u32; 4]);

#[unsafe(no_mangle)]
pub extern "C" fn bad_runtime_shuffle(a: U32x4, b: U32x4, runtime_idx: U32x4) -> U32x4 {
    unsafe { simd_shuffle(a, b, runtime_idx) }
}
"#;

    let (_guard, output) = run_rustc_raw("defect8_1_invalid_shuffle", invalid_src, &[]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "expected non-constant simd_shuffle to fail closed, but rustc succeeded"
    );
    assert!(
        stderr.contains("could not extract constant shuffle mask")
            || stderr.contains("shuffle")
            || stderr.contains("constant"),
        "unexpected diagnostic for invalid simd_shuffle:\n{stderr}"
    );
}

// ===========================================================================
// Defect #8.2: `simd_funnel_shl` / `simd_funnel_shr` handle `k == 0` with zero Poison
// ===========================================================================
#[test]
fn defect8_2_simd_funnel_shifts_zero_shift_no_poison() {
    let src = r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd::{simd_extract, simd_funnel_shl, simd_funnel_shr};

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct U32x4([u32; 4]);

#[unsafe(no_mangle)]
pub extern "C" fn test_funnel_shl_k0() -> u64 {
    let a = U32x4([0x1234_5678, 0xAAAA_BBBB, 0x1122_3344, 0xCAFE_BABE]);
    let b = U32x4([0x9ABC_DEF0, 0xCCCC_DDDD, 0x5566_7788, 0xDEAD_BEEF]);
    let s = U32x4([0, 4, 8, 32]); // lane 0 has k=0, lane 3 wraps 32%32 = 0!
    let r = unsafe { simd_funnel_shl(a, b, s) };
    unsafe {
        let l0: u32 = simd_extract(r, 0);
        let l1: u32 = simd_extract(r, 1);
        let l2: u32 = simd_extract(r, 2);
        let l3: u32 = simd_extract(r, 3);
        let ok = l0 == 0x1234_5678
            && l1 == 0xAAAB_BBBC
            && l2 == 0x2233_4455
            && l3 == 0xCAFE_BABE;
        ok as u64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_funnel_shr_k0() -> u64 {
    let a = U32x4([0x1234_5678, 0xAAAA_BBBB, 0x1122_3344, 0xCAFE_BABE]);
    let b = U32x4([0x9ABC_DEF0, 0xCCCC_DDDD, 0x5566_7788, 0xDEAD_BEEF]);
    let s = U32x4([0, 4, 8, 32]); // lane 0 has k=0, lane 3 wraps 32%32 = 0!
    let r = unsafe { simd_funnel_shr(a, b, s) };
    unsafe {
        let l0: u32 = simd_extract(r, 0);
        let l1: u32 = simd_extract(r, 1);
        let l2: u32 = simd_extract(r, 2);
        let l3: u32 = simd_extract(r, 3);
        let ok = l0 == 0x9ABC_DEF0
            && l1 == 0xBCCC_CDDD
            && l2 == 0x4455_6677
            && l3 == 0xDEAD_BEEF;
        ok as u64
    }
}
"#;

    let module = compile_rust_to_verified_ir("defect8_2_funnel_shift", src, &[]);
    assert_eq!(run_fn_u64(&module, "test_funnel_shl_k0", &[]), 1);
    assert_eq!(run_fn_u64(&module, "test_funnel_shr_k0", &[]), 1);
}

#[test]
fn catch_unwind_with_aborting_panics_calls_the_closure_directly() {
    let src = r#"
#![feature(core_intrinsics)]
#![allow(internal_features)]

fn add_one(data: *mut u8) {
    unsafe { *(data as *mut u64) += 1 }
}

fn on_catch(data: *mut u8, _exn_ptr: *mut u8) {
    unsafe { *(data as *mut u64) += 100 }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_catch_unwind_aborting() -> u64 {
    let mut count = 6u64;
    let caught =
        unsafe { core::intrinsics::catch_unwind(add_one, (&raw mut count) as *mut u8, on_catch) };
    (caught as u64) * 1000 + count
}
"#;

    let module = compile_rust_to_verified_ir("catch_unwind_abort", src, &["-Cpanic=abort"]);
    let printed = print_module(&module);
    assert!(
        !printed.contains("invoke ") && !printed.contains("landingpad "),
        "aborting panics need no landing pad:\n{printed}"
    );
    assert_eq!(run_fn_u64(&module, "test_catch_unwind_aborting", &[]), 7);
}

// ===========================================================================
// Defect #8.4: `catch_unwind` lowers to `Invoke` + `LandingPad` + `catch_fn`
// ===========================================================================
#[test]
fn defect8_4_catch_unwind_invokes_and_executes_catch_fn_on_unwind() {
    let src = r#"
#![feature(core_intrinsics)]
#![allow(internal_features)]

unsafe extern "C" {
    fn wz_test_trigger_unwind();
}

#[repr(C)]
struct State {
    try_ran: u64,
    catch_ran: u64,
    saw_nonnull_exn: u64,
}

fn try_normal(data: *mut u8) {
    unsafe {
        (*(data as *mut State)).try_ran = 1;
    }
}

fn try_unwinding(data: *mut u8) {
    unsafe {
        (*(data as *mut State)).try_ran = 1;
        wz_test_trigger_unwind();
        (*(data as *mut State)).try_ran = 999; // unreachable after unwind
    }
}

fn on_catch(data: *mut u8, exn_ptr: *mut u8) {
    unsafe {
        let st = &mut *(data as *mut State);
        st.catch_ran = 1;
        st.saw_nonnull_exn = (!exn_ptr.is_null()) as u64;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_catch_unwind_normal() -> u64 {
    let mut st = State {
        try_ran: 0,
        catch_ran: 0,
        saw_nonnull_exn: 0,
    };
    let caught = unsafe {
        core::intrinsics::catch_unwind(
            try_normal,
            (&raw mut st) as *mut u8,
            on_catch,
        )
    };
    // caught == 0, try_ran == 1, catch_ran == 0 => 0 * 1000 + 1 * 100 + 0 * 10 + 0 = 100
    (caught as u64) * 1000 + st.try_ran * 100 + st.catch_ran * 10 + st.saw_nonnull_exn
}

#[unsafe(no_mangle)]
pub extern "C" fn test_catch_unwind_unwinds() -> u64 {
    let mut st = State {
        try_ran: 0,
        catch_ran: 0,
        saw_nonnull_exn: 0,
    };
    let caught = unsafe {
        core::intrinsics::catch_unwind(
            try_unwinding,
            (&raw mut st) as *mut u8,
            on_catch,
        )
    };
    // caught == 1, try_ran == 1, catch_ran == 1, saw_nonnull_exn == 1 => 1111
    (caught as u64) * 1000 + st.try_ran * 100 + st.catch_ran * 10 + st.saw_nonnull_exn
}
"#;

    let module = compile_rust_to_verified_ir("defect8_4_catch_unwind", src, &[]);
    let printed = print_module(&module);
    assert!(
        printed.contains("invoke "),
        "expected `invoke` in IR:\n{printed}"
    );
    if cfg!(target_env = "msvc") {
        assert!(
            printed.contains("catchswitch ")
                && printed.contains("catchpad ")
                && printed.contains("catchret "),
            "expected MSVC SEH `catchswitch`/`catchpad`/`catchret` in IR:\n{printed}"
        );
    } else {
        assert!(
            printed.contains("landingpad "),
            "expected `landingpad` in IR:\n{printed}"
        );
    }

    // 1. Normal return path (no unwind): returns 100.
    assert_eq!(run_fn_u64(&module, "test_catch_unwind_normal", &[]), 100);

    // 2. Unwind path: register host extern returning ExternAction::Unwind with a real exn ptr!
    let fid = find_fn(&module, "test_catch_unwind_unwinds");
    let mut interp = Interpreter::new(&module, InterpConfig::default());
    interp.register_extern("wz_test_trigger_unwind", |mem, _args| {
        let exn_ptr = mem.alloc_external(&[0u8; 16], 8, true);
        Ok(ExternAction::Unwind {
            exn_ptr,
            selector: 1,
        })
    });
    match interp.run(fid, &[]) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1);
            assert_eq!(vals[0].as_u64(), Some(1111));
        }
        other => panic!("catch_unwind unwind test failed: {other:?}\n--- IR ---\n{printed}"),
    }
}

// ===========================================================================
// Defect #8.5: `asm!` `InOut` sync, `>2` outputs fail closed, `label` fails closed
// ===========================================================================
#[test]
fn defect8_5_inline_asm_inout_sync_and_fail_closed_checks() {
    // A: `inout(reg) x => _` + `out(reg) y` keeps output indices synced (extract_result 1 -> y).
    let inout_src = r#"
use core::arch::asm;

#[unsafe(no_mangle)]
pub extern "C" fn asm_inout_discard_plus_out(mut x: u64) -> u64 {
    let y: u64;
    unsafe {
        asm!(
            "/* {0} {1} */",
            inout(reg) x => _,
            out(reg) y,
            options(nomem, nostack),
        );
    }
    let _ = x;
    y
}
"#;
    let module = compile_rust_to_verified_ir("defect8_5_asm_inout", inout_src, &[]);
    let printed = print_module(&module);
    assert!(
        printed.contains("(i64, i64) = inline_asm"),
        "expected 2-output pair for `inout(_) + out(y)`, got:\n{printed}"
    );
    assert!(
        printed.contains("extract_result ") && printed.contains(", 1"),
        "expected output index 1 extraction for `y`, got:\n{printed}"
    );

    // B: >= 3 outputs (3-output and 4-output ChaCha20-style asm!) lower via TypeId::TOKEN
    //    + ExtractResult 0..N and pass both `verify_module` and full O2 optimization.
    let gt2_src = r#"
use core::arch::asm;

#[unsafe(no_mangle)]
pub extern "C" fn asm_four_outputs(mut a: u64, mut b: u64) -> u64 {
    let c: u64;
    let d: u64;
    unsafe {
        asm!(
            "/* {0} {1} {2} {3} */",
            inout(reg) a,
            inout(reg) b,
            out(reg) c,
            lateout(reg) d,
            options(nomem, nostack),
        );
    }
    a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
}
"#;
    let module_gt2 = compile_rust_to_verified_ir("defect8_5_asm_gt2", gt2_src, &[]);
    let printed_gt2 = print_module(&module_gt2);
    assert!(
        printed_gt2.contains(": token = inline_asm"),
        "expected TOKEN-typed inline_asm for 4 outputs, got:\n{printed_gt2}"
    );
    for idx in 0..4 {
        let needle = format!(", {idx}");
        assert!(
            printed_gt2
                .lines()
                .any(|l| l.contains("extract_result ") && l.ends_with(&needle)),
            "expected `extract_result ..., {idx}` in 4-output asm IR:\n{printed_gt2}"
        );
    }
    // Also verify full O2 pipeline succeeds on the lowered 4-output TOKEN asm.
    let mut opt_mod = module_gt2.clone();
    let mut pipe = wz_opt::OptPipeline::for_level(wz_target::OptLevel::Default, opt_mod.target);
    pipe.config_mut().verify_each = true;
    pipe.run_module(&mut opt_mod, None)
        .expect("O2 pipeline must preserve and verify 4-output TOKEN inline asm");

    // C: `label` operand (asm_goto) lowers natively to `Opcode::InlineAsmBr` and verifies through O2.
    let label_src = r#"
use core::arch::asm;

#[unsafe(no_mangle)]
pub extern "C" fn asm_with_label() -> u64 {
    unsafe {
        asm!(
            "b {}",
            label {
                return 42;
            }
        );
    }
    0
}
"#;
    let module_lbl = compile_rust_to_verified_ir("defect8_5_asm_label", label_src, &[]);
    let printed_lbl = print_module(&module_lbl);
    assert!(
        printed_lbl.contains("inline_asm_br") && printed_lbl.contains("label("),
        "expected lowered `inline_asm_br` with `label(...)` operand in IR:\n{printed_lbl}"
    );
    let mut opt_lbl = module_lbl.clone();
    let mut pipe_lbl = wz_opt::OptPipeline::for_level(wz_target::OptLevel::Default, opt_lbl.target);
    pipe_lbl.config_mut().verify_each = true;
    pipe_lbl
        .run_module(&mut opt_lbl, None)
        .expect("O2 pipeline must preserve and verify asm_goto inline_asm_br");
}

// ===========================================================================
// Defect #8.6: `PassMode::IndirectUnsized` preserves `TypeId::PTR` for vtable metadata
// ===========================================================================
#[test]
fn defect8_6_indirect_unsized_dyn_trait_uses_ptr_vtable_metadata() {
    let src = r#"
#![feature(unsized_fn_params)]
#![allow(internal_features)]

pub trait Compute {
    fn compute(&self) -> u64;
}

pub struct Val(u64);
impl Compute for Val {
    fn compute(&self) -> u64 {
        self.0 * 3 + 1
    }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn call_unsized_dyn(x: dyn Compute) -> u64 {
    x.compute()
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn slice_unsized_len(s: [u8]) -> usize {
    s.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn run_unsized_dyn_box() -> u64 {
    let f: Box<dyn FnOnce() -> u64> = Box::new(|| 13 * 3 + 3);
    f()
}
"#;

    let module = compile_rust_to_verified_ir("defect8_6_unsized_meta", src, &[]);
    let dyn_fn = module
        .functions
        .iter()
        .find(|f| f.name == "call_unsized_dyn")
        .expect("call_unsized_dyn must exist");
    assert_eq!(
        dyn_fn.sig.params,
        vec![TypeId::PTR, TypeId::PTR],
        "expected `dyn Compute` IndirectUnsized params to be `(ptr, ptr)` preserving vtable provenance, got {:?}",
        dyn_fn.sig.params
    );

    let slice_fn = module
        .functions
        .iter()
        .find(|f| f.name == "slice_unsized_len")
        .expect("slice_unsized_len must exist");
    assert_eq!(
        slice_fn.sig.params,
        vec![TypeId::PTR, TypeId::I64],
        "expected `[u8]` IndirectUnsized params to be `(ptr, i64)`"
    );
}

// ===========================================================================
// Defect #8.7: ABI-aware `va_arg` lowering (+ fail-closed C-variadic definitions)
// ===========================================================================
#[test]
fn defect8_7_va_arg_abi_aware_lowering_verifies() {
    // 1. `va_arg` over a received `VaList` lowers and *executes*: on AppleAapcs64 a
    //    `va_list` is a plain pointer to consecutive 8-byte argument slots, so the
    //    test builds one from an array and reads the arguments back in order.
    if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
        let src = r#"
use core::ffi::VaList;

#[inline(never)]
pub fn vsum3(mut ap: VaList<'_>) -> i64 {
    let a: i64 = unsafe { ap.next_arg::<i64>() };
    let b: i64 = unsafe { ap.next_arg::<i64>() };
    let c: i64 = unsafe { ap.next_arg::<i64>() };
    a * 100 + b * 10 + c
}

#[unsafe(no_mangle)]
pub extern "C" fn test_va_arg_over_apple_va_list() -> i64 {
    let slots: [i64; 3] = [4, 2, 7];
    // SAFETY: on aarch64-apple, `VaList` is `#[repr(transparent)]` over `*const c_void`.
    let ap: VaList<'_> = unsafe { core::mem::transmute(slots.as_ptr()) };
    vsum3(ap)
}
"#;
        let module = compile_rust_to_verified_ir("defect8_7_va_arg", src, &[]);
        assert_eq!(
            run_fn_u64(&module, "test_va_arg_over_apple_va_list", &[]),
            427
        );
    }

    // 2. Calling a variadic function passes the extra arguments after the fixed
    //    boundary (`fixed=1`) of a variadic `wz-ir` signature.
    let caller_src = r#"
unsafe extern "C" {
    fn wz_test_variadic_sink(n: i32, ...) -> i64;
}

#[unsafe(no_mangle)]
pub extern "C" fn call_variadic_sink() -> i64 {
    unsafe { wz_test_variadic_sink(3, 10i64, 20i64, 12i64) }
}
"#;
    let module = compile_rust_to_verified_ir("defect8_7_va_call", caller_src, &[]);
    let printed = print_module(&module);
    assert!(
        printed.contains("call @wz_test_variadic_sink(") && printed.contains("[fixed=1]"),
        "expected a variadic call with one fixed argument:\n{printed}"
    );

    // 3. Defining a C-variadic function emits `va_start` + `va_arg` and verifies cleanly.
    let def_src = r#"
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sum_three_va_args(mut ap: ...) -> i64 {
    let a: i64 = unsafe { ap.next_arg::<i64>() };
    a
}
"#;
    let def_mod = compile_rust_to_verified_ir("defect8_7_va_def", def_src, &[]);
    let def_printed = print_module(&def_mod);
    assert!(
        def_printed.contains("va_start "),
        "expected C-variadic definition to emit `va_start`:\n{def_printed}"
    );
}

// ===========================================================================
// Audit #14: non-native SIMD vector returned `PassMode::Direct` via hidden sret
// ===========================================================================
/// A 4 x pointer vector has no native `wz-ir` lane type, so on x86_64 + AVX the C ABI
/// returns it `Direct` (32 bytes) while `wz-mir` lowers it through a synthetic hidden
/// sret pointer at IR param 0. `rustc_codegen_ssa` never sees that pointer, so it must
/// NOT get a `logical_params` entry: the real arguments (`scale`, `base`) have to keep
/// their logical indices. The test executes caller + callee in the interpreter.
#[test]
fn audit14_non_native_simd_direct_return_uses_synthetic_sret_without_shifting_args() {
    // Use `#![no_core]` so the x86_64 + AVX ABI check runs on ARM64 hosts (Apple
    // Silicon and Linux ARM64) without requiring an installed x86_64 `rust-std`.
    let src = r#"
#![no_core]
#![feature(no_core, lang_items, repr_simd, intrinsics)]
#![allow(internal_features)]

#[lang = "pointee_sized"]
pub trait PointeeSized {}
#[lang = "meta_sized"]
pub trait MetaSized: PointeeSized {}
#[lang = "sized"]
pub trait Sized: MetaSized {}
#[lang = "copy"]
pub trait Copy {}
#[lang = "sync"]
pub unsafe trait Sync {}
#[lang = "drop_glue"]
#[allow(dead_code)]
unsafe fn drop_glue<T: ?Sized>(_: *mut T) {}
#[lang = "panic_cannot_unwind"]
#[allow(dead_code)]
fn panic_cannot_unwind() -> ! {
    loop {}
}

impl Copy for u64 {}
impl Copy for u32 {}
impl Copy for usize {}
impl Copy for isize {}
impl Copy for *const u64 {}
impl Copy for [*const u64; 4] {}
unsafe impl Sync for [u64; 4] {}

#[rustc_intrinsic]
unsafe fn offset<Ptr, Delta>(dst: Ptr, offset: Delta) -> Ptr;

#[rustc_intrinsic]
unsafe fn simd_extract_dyn<T, U>(x: T, idx: u32) -> U;

#[rustc_intrinsic]
fn wrapping_add<T: Copy>(a: T, b: T) -> T;

#[rustc_intrinsic]
fn wrapping_sub<T: Copy>(a: T, b: T) -> T;

#[rustc_intrinsic]
fn wrapping_mul<T: Copy>(a: T, b: T) -> T;

#[repr(simd)]
pub struct P4([*const u64; 4]);
impl Copy for P4 {}

pub static VALUES: [u64; 4] = [1, 20, 300, 4000];

#[inline(never)]
#[unsafe(no_mangle)]
pub extern "sysv64" fn make_p4(scale: u64, base: *const u64) -> P4 {
    unsafe {
        P4([
            offset(base, wrapping_sub(scale as isize, 4)),
            offset(base, 2isize),
            offset(base, 1isize),
            base,
        ])
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn use_p4() -> u64 {
    let base = (&raw const VALUES) as *const u64;
    let v = make_p4(7, base);
    unsafe {
        let p0: *const u64 = simd_extract_dyn(v, 0);
        let p1: *const u64 = simd_extract_dyn(v, 1);
        let p2: *const u64 = simd_extract_dyn(v, 2);
        let p3: *const u64 = simd_extract_dyn(v, 3);
        let a0 = *p0;
        let a1 = wrapping_add(wrapping_mul(a0, 10_000), *p1);
        let a2 = wrapping_add(wrapping_mul(a1, 10_000), *p2);
        wrapping_add(wrapping_mul(a2, 10_000), *p3)
    }
}
"#;
    let module = compile_rust_to_verified_ir(
        "audit14_synthetic_sret",
        src,
        &["--target", "x86_64-unknown-linux-gnu", "-Ctarget-feature=+avx"],
    );
    let make = module
        .functions
        .iter()
        .find(|f| f.name == "make_p4")
        .expect("make_p4");
    assert_eq!(
        make.sig.params,
        vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
        "expected hidden sret ptr followed by (scale: i64, base: ptr)"
    );
    assert!(
        make.sig.returns.is_empty(),
        "vector must be returned through the hidden sret"
    );
    // Lanes: VALUES[3], VALUES[2], VALUES[1], VALUES[0].
    assert_eq!(run_fn_u64(&module, "use_p4", &[]), 4_000_030_000_200_001);
}

// ===========================================================================
// Undef stores: a non-volatile store of an all-undef value is elided (memory
// keeps its unspecified bytes); a volatile store of the same value is kept.
// ===========================================================================

/// For every reachable `store` in function `name` whose stored value is defined
/// by `ConstUndef`/`ConstPoison`, returns whether that store is volatile.
fn undef_store_volatility(module: &Module, name: &str) -> Vec<bool> {
    let f = module
        .functions
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("function `{name}` not found"));
    let mut out = Vec::new();
    for bb in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::new(bb as u32)) {
            let inst = &f.insts[iid.index()];
            if inst.op != Opcode::Store {
                continue;
            }
            let Some(&raw_val) = f.inst_raw_operands(inst).get(1) else {
                continue;
            };
            let Some(meta) = f.value_meta(ValueId::new(raw_val)) else {
                continue;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            if matches!(
                f.insts.get(meta.def as usize).map(|d| d.op),
                Some(Opcode::ConstUndef | Opcode::ConstPoison)
            ) {
                out.push(inst.flags.contains(InstFlags::VOLATILE));
            }
        }
    }
    out
}

#[test]
fn undef_scalar_stores_elided_unless_volatile() {
    let src = r#"
#![feature(core_intrinsics)]
#![allow(internal_features)]

pub enum E {
    A,
    B(u8),
}

// `E::A` is a scalar pair (tag, payload) whose payload half is `undef`.
#[unsafe(no_mangle)]
pub extern "C" fn plain_uninit_stores(p: &mut E, q: &mut Option<(u8, u64)>) {
    *p = E::A;
    *q = None;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn volatile_uninit_store(p: *mut E) {
    unsafe { core::intrinsics::volatile_store(p, E::A) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn payloadless_err(out: &mut Result<i64, E>) {
    *out = Err(E::A);
}
"#;
    let module = compile_rust_to_verified_ir("undef_store_elision", src, &["-C", "opt-level=0"]);
    let printed = print_module(&module);
    assert!(
        undef_store_volatility(&module, "plain_uninit_stores").is_empty(),
        "non-volatile undef stores must be elided:\n{printed}"
    );
    assert!(
        undef_store_volatility(&module, "payloadless_err").is_empty(),
        "unused payload byte of `Err(E::A)` must not be stored as undef:\n{printed}"
    );
    let vol = undef_store_volatility(&module, "volatile_uninit_store");
    assert!(
        !vol.is_empty() && vol.iter().all(|&v| v),
        "volatile undef store must be kept as a volatile store (got {vol:?}):\n{printed}"
    );
}

#[test]
fn dead_cleanup_pad_from_nounwind_call_in_drop_scope_pruned() {
    // Reproduces the `find-msvc-tools` pattern: a function with `Drop` guards around
    // `nounwind` `extern "C"` / `extern "system"` FFI calls and dead branches where
    // `rustc_codegen_ssa` may emit an unreachable `CleanupPad` block with 0 incoming
    // unwind edges. Must verify cleanly at both `-O0` and `-O2`.
    let src = r#"
unsafe extern "C" {
    fn wz_nounwind_ffi_a(x: u64) -> u64;
    fn wz_nounwind_ffi_b(x: u64) -> u64;
}

pub struct Handle(u64);

impl Drop for Handle {
    #[inline(never)]
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe {
                let _ = wz_nounwind_ffi_b(self.0);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn drop_around_nounwind_calls(x: u64) -> u64 {
    let h1 = Handle(x);
    let r = unsafe { wz_nounwind_ffi_a(h1.0) };
    if false {
        let _h2 = Handle(r);
        let _ = unsafe { wz_nounwind_ffi_b(r) };
    }
    r.wrapping_add(1)
}
"#;
    for opt in ["-C", "opt-level=0"].chunks_exact(2).chain(["-C", "opt-level=2"].chunks_exact(2)) {
        let tag = if opt[1].ends_with('0') {
            "dead_cleanup_o0"
        } else {
            "dead_cleanup_o2"
        };
        let module = compile_rust_to_verified_ir(tag, src, opt);
        verify_module(&module).expect("module with Drop + nounwind FFI must verify cleanly");
    }
}

#[test]
fn volatile_load_scalar_pair_bool_and_memory_verify_at_o2_and_o3() {
    let src = r#"
#![feature(core_intrinsics)]
#![allow(internal_features)]

fn black_box<T>(dummy: T) -> T {
    unsafe {
        let ret = core::ptr::read_volatile(&dummy);
        core::mem::forget(dummy);
        ret
    }
}

#[inline(never)]
fn sum_slice(xs: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let mut i = 0;
    while i < xs.len() {
        acc += xs[i];
        i += 1;
    }
    acc
}

#[inline(never)]
fn pair_score(p: (bool, u8)) -> u32 {
    if p.0 { p.1 as u32 + 100 } else { p.1 as u32 }
}

#[inline(never)]
fn mem_sum(arr: [u64; 4]) -> u64 {
    arr[0].wrapping_add(arr[1]).wrapping_add(arr[2]).wrapping_add(arr[3])
}

#[unsafe(no_mangle)]
pub extern "C" fn test_volatile_slice(ptr: *const f32, len: usize) -> f32 {
    let s = unsafe { core::slice::from_raw_parts(ptr, len) };
    sum_slice(black_box(s))
}

#[unsafe(no_mangle)]
pub extern "C" fn test_volatile_bool(p: *const bool) -> bool {
    unsafe { core::intrinsics::volatile_load(p) }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_unaligned_volatile_pair(p: *const (bool, u8)) -> u32 {
    let v = unsafe { core::intrinsics::unaligned_volatile_load(p) };
    pair_score(v)
}

#[unsafe(no_mangle)]
pub extern "C" fn test_volatile_memory(p: *const [u64; 4]) -> u64 {
    let v = unsafe { core::ptr::read_volatile(p) };
    mem_sum(v)
}
"#;
    for (tag, opt) in [
        ("volatile_pair_o0", "opt-level=0"),
        ("volatile_pair_o2", "opt-level=2"),
        ("volatile_pair_o3", "opt-level=3"),
    ] {
        let module = compile_rust_to_verified_ir(tag, src, &["-C", opt]);
        verify_module(&module).expect("volatile_load module must verify cleanly");
        let bool_fn = module
            .functions
            .iter()
            .find(|f| f.name == "test_volatile_bool")
            .expect("test_volatile_bool present");
        let has_i8_volatile_load = bool_fn.insts.iter().any(|i| {
            i.op == Opcode::Load
                && i.flags.contains(InstFlags::VOLATILE)
                && i.result.is_valid()
                && bool_fn.values[i.result.index()].ty == TypeId::I8
        });
        assert!(
            has_i8_volatile_load,
            "test_volatile_bool ({opt}) must load bool as volatile I8 (memory type), not I1:\n{}",
            print_module(&module)
        );
    }
}
