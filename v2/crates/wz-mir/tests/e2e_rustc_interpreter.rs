//! End-to-end tests that invoke the REAL `nightly-2026-11-13` `rustc` with
//! `-Zcodegen-backend=librustc_codegen_whizzler_v2.dylib`, verify every emitted
//! `.rlib` and `WZIR` v1 binary with `wz_ir::verify_module`, and execute the
//! lowered `#[unsafe(no_mangle)] pub extern "C"` Rust functions directly inside
//! `wz_ir::Interpreter`, asserting exact semantic equality with Rust!

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use wz_ir::{
    FuncId, InterpConfig, InterpOutcome, InterpStatus, InterpValue, Interpreter, Module,
    decode_module, print_module, verify_module,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_mir_e2e_{tag}_{}_{n}", std::process::id()));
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

/// Locates `librustc_codegen_whizzler_v2.dylib` (or `.so`/`.dll`) adjacent to the
/// compiled test artifacts.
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

/// Locates the `rustc` binary matching the toolchain that built this test.
fn nightly_rustc_path() -> PathBuf {
    if let Ok(rustc) = std::env::var("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    // Resolve from nightly-2026-11-13 toolchain sysroot via `rustup which`.
    if let Ok(out) = Command::new("rustup")
        .args(["which", "--toolchain", "nightly-2026-11-13", "rustc"])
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

/// Compiles `src` through REAL `rustc -Zcodegen-backend=librustc_codegen_whizzler_v2`,
/// asserts clean compilation & `.rlib` creation, decodes the dumped `WZIR` v1 binary,
/// asserts `wz_ir::verify_module(&module) == Ok(())`, and returns the verified module.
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
        // No machine-code backend exists yet: opt in to the IR-only skeleton emitter.
        .env("WHIZZLER_V2_EMITTER", "ir-only")
        .env("WZ_MIR_DUMP_IR_DIR", &ir_dir);

    let output = cmd.output().expect("spawn rustc with wz-mir backend");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "rustc failed for `{crate_name}` (status {:?}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        output.status.code()
    );
    assert!(
        !stderr.contains("mixing target features will cause an ABI mismatch"),
        "unexpected target-feature ABI mismatch warning for `{crate_name}`:\n{stderr}"
    );
    assert!(
        rlib_path.is_file() && fs::metadata(&rlib_path).unwrap().len() > 0,
        "expected non-empty rlib output at {}",
        rlib_path.display()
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
    assert!(
        !bin_files.is_empty(),
        "expected at least one .wzir.bin file in {}",
        ir_dir.display()
    );

    let mut modules = Vec::new();
    for bin_path in &bin_files {
        let bytes = fs::read(bin_path).expect("read dumped wzir.bin");
        let module = decode_module(&bytes)
            .unwrap_or_else(|e| panic!("failed to decode {}: {e}", bin_path.display()));
        if let Err(errs) = verify_module(&module) {
            let printed = print_module(&module);
            panic!(
                "wz_ir::verify_module failed for {} ({} errors):\n{errs:#?}\n--- IR ---\n{printed}",
                bin_path.display(),
                errs.len()
            );
        }
        modules.push(module);
    }

    assert_eq!(modules.len(), 1, "expected 1 CGU with -C codegen-units=1");
    modules.pop().unwrap()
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

fn run_fn_i64(module: &Module, name: &str, args: &[InterpValue]) -> i64 {
    let fid = find_fn(module, name);
    let mut interp = Interpreter::new(module, InterpConfig::default()).with_zero_init_stack_slots(true);
    match interp.run(fid, args) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1, "expected 1 return value from `{name}`");
            vals[0].as_i64().unwrap_or_else(|| {
                panic!("expected integer return from `{name}`, got {:?}", vals[0])
            })
        }
        other => {
            let printed = print_module(module);
            panic!("execution of `{name}` failed: {other:?}\n--- IR ---\n{printed}")
        }
    }
}

fn run_fn_u64(module: &Module, name: &str, args: &[InterpValue]) -> u64 {
    let fid = find_fn(module, name);
    let mut interp = Interpreter::new(module, InterpConfig::default()).with_zero_init_stack_slots(true);
    match interp.run(fid, args) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1, "expected 1 return value from `{name}`");
            vals[0]
                .as_u64()
                .unwrap_or_else(|| panic!("expected u64 return from `{name}`, got {:?}", vals[0]))
        }
        other => {
            let printed = print_module(module);
            panic!("execution of `{name}` failed: {other:?}\n--- IR ---\n{printed}")
        }
    }
}

fn run_fn_f64(module: &Module, name: &str, args: &[InterpValue]) -> f64 {
    let fid = find_fn(module, name);
    let mut interp = Interpreter::new(module, InterpConfig::default()).with_zero_init_stack_slots(true);
    match interp.run(fid, args) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1, "expected 1 return value from `{name}`");
            match vals[0] {
                InterpValue::Float { bits, width: 64 } => f64::from_bits(bits as u64),
                InterpValue::Float { bits, width: 32 } => f32::from_bits(bits as u32) as f64,
                ref other => panic!("expected float return from `{name}`, got {other:?}"),
            }
        }
        other => {
            let printed = print_module(module);
            panic!("execution of `{name}` failed: {other:?}\n--- IR ---\n{printed}")
        }
    }
}

// ===========================================================================
// Suite 1: Scalar arithmetic, overflow checks, bitwise/shifts, loops,
//          if/else, match/switches, and recursion.
// ===========================================================================
#[test]
fn e2e_scalar_control_flow_and_recursion() {
    let src = r#"
#[unsafe(no_mangle)]
pub extern "C" fn arith_mix(a: i64, b: i64, c: i64) -> i64 {
    let s = a + b;
    let p = s * c;
    let q = p / 3;
    let r = p % 7;
    q - r + (a.wrapping_sub(b))
}

#[unsafe(no_mangle)]
pub extern "C" fn bitwise_and_intrinsics(x: u64, shift: u32) -> u64 {
    let a = (x << (shift & 15)) ^ (x >> ((shift & 7) + 1));
    let b = a.rotate_left(13).rotate_right(5);
    let pop = b.count_ones() as u64;
    let lz = (x | 1).leading_zeros() as u64;
    let tz = (x | 8).trailing_zeros() as u64;
    let sw = (x as u32).swap_bytes() as u64;
    let rev = (x as u16).reverse_bits() as u64;
    b.wrapping_add(pop * 1000 + lz * 100 + tz * 10 + sw + rev)
}

#[unsafe(no_mangle)]
pub extern "C" fn switch_dispatch(tag: i32, x: i64) -> i64 {
    match tag {
        0 => x + 10,
        1 => x * 3,
        2 | 3 => x * x - 1,
        4 => if x > 0 { x - 5 } else { -x + 5 },
        10 => (x << 2) ^ 0x55,
        _ => x.wrapping_neg(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sum_loop(n: u64) -> u64 {
    let mut acc = 0u64;
    let mut i = 1u64;
    while i <= n {
        if i % 3 == 0 {
            i += 1;
            continue;
        }
        acc += i * i;
        if acc > 100_000 {
            break;
        }
        i += 1;
    }
    acc
}

#[unsafe(no_mangle)]
pub extern "C" fn factorial(n: u64) -> u64 {
    if n <= 1 { 1 } else { n * factorial(n - 1) }
}

#[unsafe(no_mangle)]
pub extern "C" fn fib(n: u64) -> u64 {
    if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

#[unsafe(no_mangle)]
pub extern "C" fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[unsafe(no_mangle)]
pub extern "C" fn collatz_steps(mut n: u64) -> u64 {
    let mut steps = 0u64;
    while n > 1 {
        if n % 2 == 0 {
            n /= 2;
        } else {
            n = 3 * n + 1;
        }
        steps += 1;
    }
    steps
}
"#;

    let module = compile_rust_to_verified_ir("e2e_scalar", src, &[]);

    // Exact arithmetic verification
    let expected_arith = |a: i64, b: i64, c: i64| -> i64 {
        let s = a + b;
        let p = s * c;
        let q = p / 3;
        let r = p % 7;
        q - r + (a.wrapping_sub(b))
    };
    for &(a, b, c) in &[(10, 20, 5), (-7, 42, -3), (100, -25, 9)] {
        assert_eq!(
            run_fn_i64(
                &module,
                "arith_mix",
                &[
                    InterpValue::i64(a),
                    InterpValue::i64(b),
                    InterpValue::i64(c)
                ]
            ),
            expected_arith(a, b, c)
        );
    }

    // Bitwise & bit-manipulation intrinsics
    let expected_bit = |x: u64, shift: u32| -> u64 {
        let a = (x << (shift & 15)) ^ (x >> ((shift & 7) + 1));
        let b = a.rotate_left(13).rotate_right(5);
        let pop = b.count_ones() as u64;
        let lz = (x | 1).leading_zeros() as u64;
        let tz = (x | 8).trailing_zeros() as u64;
        let sw = (x as u32).swap_bytes() as u64;
        let rev = (x as u16).reverse_bits() as u64;
        b.wrapping_add(pop * 1000 + lz * 100 + tz * 10 + sw + rev)
    };
    for &(x, sh) in &[
        (0x1234_5678_9ABC_DEF0u64, 5u32),
        (0x00FF_00AA_5500_0001, 11),
    ] {
        assert_eq!(
            run_fn_u64(
                &module,
                "bitwise_and_intrinsics",
                &[
                    InterpValue::int(u128::from(x), 64),
                    InterpValue::int(u128::from(sh), 32)
                ]
            ),
            expected_bit(x, sh)
        );
    }

    // Match / Switch
    assert_eq!(
        run_fn_i64(
            &module,
            "switch_dispatch",
            &[InterpValue::i32(0), InterpValue::i64(7)]
        ),
        17
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "switch_dispatch",
            &[InterpValue::i32(1), InterpValue::i64(7)]
        ),
        21
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "switch_dispatch",
            &[InterpValue::i32(2), InterpValue::i64(7)]
        ),
        48
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "switch_dispatch",
            &[InterpValue::i32(3), InterpValue::i64(7)]
        ),
        48
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "switch_dispatch",
            &[InterpValue::i32(4), InterpValue::i64(-9)]
        ),
        14
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "switch_dispatch",
            &[InterpValue::i32(10), InterpValue::i64(6)]
        ),
        (6 << 2) ^ 0x55
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "switch_dispatch",
            &[InterpValue::i32(99), InterpValue::i64(42)]
        ),
        -42
    );

    // Loops with continue & break
    let expected_sum_loop = |n: u64| -> u64 {
        let mut acc = 0u64;
        let mut i = 1u64;
        while i <= n {
            if i % 3 == 0 {
                i += 1;
                continue;
            }
            acc += i * i;
            if acc > 100_000 {
                break;
            }
            i += 1;
        }
        acc
    };
    assert_eq!(
        run_fn_u64(&module, "sum_loop", &[InterpValue::int(25, 64)]),
        expected_sum_loop(25)
    );
    assert_eq!(
        run_fn_u64(&module, "sum_loop", &[InterpValue::int(200, 64)]),
        expected_sum_loop(200)
    );

    // Recursion & classical algorithms
    assert_eq!(
        run_fn_u64(&module, "factorial", &[InterpValue::int(10, 64)]),
        3_628_800
    );
    assert_eq!(run_fn_u64(&module, "fib", &[InterpValue::int(15, 64)]), 610);
    assert_eq!(
        run_fn_u64(
            &module,
            "gcd",
            &[InterpValue::int(270, 64), InterpValue::int(192, 64)]
        ),
        6
    );
    assert_eq!(
        run_fn_u64(&module, "collatz_steps", &[InterpValue::int(27, 64)]),
        111
    );
}

// ===========================================================================
// Suite 2: Structs, tuples, enums (Option/Result), arrays/slices, refs/ptrs,
//          #[repr(C)], closures, generics, trait objects (dyn Trait), statics.
// ===========================================================================
#[test]
fn e2e_aggregates_enums_slices_closures_generics_traits_statics() {
    let src = r#"
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Point {
    pub x: i64,
    pub y: i64,
}

#[repr(C)]
pub struct Rect {
    pub origin: Point,
    pub w: i64,
    pub h: i64,
}

static WEIGHTS: [i64; 6] = [3, 1, 4, 1, 5, 9];
static BASE_BIAS: i64 = 100;

enum Action {
    Add(i64),
    Mul(i64, i64),
    Reset,
}

trait Transform {
    fn apply(&self, v: i64) -> i64;
}

struct ScaleAdd {
    scale: i64,
    offset: i64,
}

impl Transform for ScaleAdd {
    fn apply(&self, v: i64) -> i64 {
        v * self.scale + self.offset
    }
}

struct Square;

impl Transform for Square {
    fn apply(&self, v: i64) -> i64 {
        v * v
    }
}

#[inline(never)]
fn apply_dyn(t: &dyn Transform, x: i64) -> i64 {
    t.apply(x)
}

#[inline(never)]
fn fold_slice<T: Copy, F: FnMut(i64, T) -> i64>(items: &[T], mut init: i64, mut f: F) -> i64 {
    let mut i = 0;
    while i < items.len() {
        init = f(init, items[i]);
        i += 1;
    }
    init
}

#[unsafe(no_mangle)]
pub extern "C" fn test_structs_and_ptrs(x: i64, y: i64, w: i64, h: i64) -> i64 {
    let mut r = Rect {
        origin: Point { x, y },
        w,
        h,
    };
    let ptr: *mut i64 = &mut r.w;
    unsafe {
        *ptr += 2;
    }
    let area = r.w * r.h;
    let diag = r.origin.x + r.origin.y;
    area + diag
}

#[unsafe(no_mangle)]
pub extern "C" fn test_option_result_and_enum(code: i64, val: i64) -> i64 {
    let opt: Option<i64> = if code >= 0 { Some(val + code) } else { None };
    let res: Result<i64, i32> = match opt {
        Some(v) if v % 2 == 0 => Ok(v * 3),
        Some(v) => Err(v as i32),
        None => Err(-7),
    };
    let act = match res {
        Ok(v) => Action::Mul(v, 2),
        Err(e) if e > 0 => Action::Add(e as i64),
        Err(_) => Action::Reset,
    };
    match act {
        Action::Add(k) => k + 50,
        Action::Mul(a, b) => a * b + 1,
        Action::Reset => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn test_arrays_slices_closures_statics(seed: i64) -> i64 {
    let mut data = [seed, seed + 1, seed + 2, seed + 3, seed + 4, seed + 5];
    let mut bonus = 0i64;
    let slice: &[i64] = &data;
    let sum = fold_slice(slice, BASE_BIAS, |acc, item| {
        bonus += 1;
        acc + item * 2
    });
    let mut weighted = 0i64;
    let mut i = 0;
    while i < WEIGHTS.len() {
        weighted += data[i] * WEIGHTS[i];
        data[i] += WEIGHTS[i];
        i += 1;
    }
    sum + bonus + weighted + data[5]
}

#[unsafe(no_mangle)]
pub extern "C" fn test_dyn_dispatch(x: i64, use_square: i64) -> i64 {
    let s = ScaleAdd { scale: 4, offset: 7 };
    let sq = Square;
    let first = apply_dyn(&s, x);
    let second = if use_square != 0 {
        apply_dyn(&sq, first)
    } else {
        apply_dyn(&s, first)
    };
    second
}
"#;

    let module = compile_rust_to_verified_ir("e2e_aggregates", src, &[]);

    assert_eq!(
        run_fn_i64(
            &module,
            "test_structs_and_ptrs",
            &[
                InterpValue::i64(3),
                InterpValue::i64(4),
                InterpValue::i64(5),
                InterpValue::i64(6),
            ]
        ),
        (5 + 2) * 6 + 3 + 4
    );

    // Option/Result/Enum
    assert_eq!(
        run_fn_i64(
            &module,
            "test_option_result_and_enum",
            &[InterpValue::i64(2), InterpValue::i64(8)]
        ),
        (10 * 3) * 2 + 1
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "test_option_result_and_enum",
            &[InterpValue::i64(1), InterpValue::i64(8)]
        ),
        9 + 50
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "test_option_result_and_enum",
            &[InterpValue::i64(-5), InterpValue::i64(8)]
        ),
        -1
    );

    // Arrays, slices, closures, generics, statics
    let expected_slices = |seed: i64| -> i64 {
        let weights = [3i64, 1, 4, 1, 5, 9];
        let mut data = [seed, seed + 1, seed + 2, seed + 3, seed + 4, seed + 5];
        let mut bonus = 0i64;
        let mut sum = 100i64;
        for &item in &data {
            bonus += 1;
            sum += item * 2;
        }
        let mut weighted = 0i64;
        for i in 0..weights.len() {
            weighted += data[i] * weights[i];
            data[i] += weights[i];
        }
        sum + bonus + weighted + data[5]
    };
    assert_eq!(
        run_fn_i64(
            &module,
            "test_arrays_slices_closures_statics",
            &[InterpValue::i64(10)]
        ),
        expected_slices(10)
    );

    // Dynamic dispatch (`&dyn Transform` via vtables & DataReloc!)
    // first = 5 * 4 + 7 = 27
    assert_eq!(
        run_fn_i64(
            &module,
            "test_dyn_dispatch",
            &[InterpValue::i64(5), InterpValue::i64(1)]
        ),
        27 * 27
    );
    assert_eq!(
        run_fn_i64(
            &module,
            "test_dyn_dispatch",
            &[InterpValue::i64(5), InterpValue::i64(0)]
        ),
        27 * 4 + 7
    );
}

// ===========================================================================
// Suite 3: Floating-point math, Atomics (`AtomicU64`), and Native SIMD (`V128`)
// ===========================================================================
#[test]
fn e2e_floats_atomics_and_simd() {
    let src = r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(internal_features)]

use core::intrinsics::simd as simd_intr;
use core::sync::atomic::{AtomicU64, Ordering, fence};

#[repr(simd)]
#[derive(Copy, Clone)]
struct I32x4([i32; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct F32x4([f32; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct U32x4([u32; 4]);

#[unsafe(no_mangle)]
pub extern "C" fn float_math(a: f64, b: f32) -> f64 {
    let bf = b as f64;
    let sum = a + bf;
    let prod = sum * 2.5 - (bf / 2.0);
    let root = prod.abs().sqrt();
    let floored = root.floor();
    let ceiled = root.ceil();
    if prod > 10.0 {
        floored + ceiled + (a as i64 as f64)
    } else {
        -root
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn atomic_ops(init: u64) -> u64 {
    let cell = AtomicU64::new(init);
    let prev1 = cell.fetch_add(10, Ordering::SeqCst);
    let prev2 = cell.fetch_or(0xFF, Ordering::AcqRel);
    fence(Ordering::SeqCst);
    let cur = cell.load(Ordering::Acquire);
    let cas_ok = match cell.compare_exchange(cur, cur + 1000, Ordering::SeqCst, Ordering::Acquire) {
        Ok(old) => old,
        Err(_) => 0,
    };
    let cas_fail = match cell.compare_exchange(0, 999, Ordering::SeqCst, Ordering::Acquire) {
        Ok(_) => 1,
        Err(actual) => actual,
    };
    cell.store(cas_fail + 5, Ordering::Release);
    prev1 + prev2 + cas_ok + cell.load(Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn simd_int_pipeline(x: i32, y: i32) -> i32 {
    unsafe {
        let a = I32x4([x, x + 1, x + 2, x + 3]);
        let b = I32x4([y, y * 2, y * 3, y * 4]);
        let sum = simd_intr::simd_add(a, b);
        let prod = simd_intr::simd_mul(sum, I32x4([2, 2, 2, 2]));
        let mask: I32x4 = simd_intr::simd_gt(prod, I32x4([20, 20, 20, 20]));
        let selected = simd_intr::simd_select(mask, prod, sum);
        let shuf: I32x4 = simd_intr::simd_shuffle(selected, b, const { U32x4([0u32, 5, 2, 7]) });
        let lane1: i32 = simd_intr::simd_extract(shuf, 1);
        let total: i32 = simd_intr::simd_reduce_add_unordered(shuf);
        total + lane1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn simd_float_dot(k: f32) -> f64 {
    unsafe {
        let a = F32x4([1.0, 2.0, 3.0, 4.0]);
        let b = F32x4([k, k + 1.0, k + 2.0, k + 3.0]);
        let prod = simd_intr::simd_mul(a, b);
        let sum: f32 = simd_intr::simd_reduce_add_unordered(prod);
        sum as f64
    }
}
"#;

    let module = compile_rust_to_verified_ir("e2e_fp_atom_simd", src, &[]);

    // Floating-point check
    let a = 12.25f64;
    let b = 4.5f32;
    let bf = b as f64;
    let prod = (a + bf) * 2.5 - (bf / 2.0);
    let root = prod.abs().sqrt();
    let expected_fp = root.floor() + root.ceil() + (a as i64 as f64);
    let got_fp = run_fn_f64(
        &module,
        "float_math",
        &[InterpValue::f64(a), InterpValue::f32(b)],
    );
    assert!(
        (got_fp - expected_fp).abs() < 1e-9,
        "float_math mismatch: got {got_fp}, expected {expected_fp}"
    );

    // AtomicU64 check
    let init = 0x100u64;
    let prev1 = init; // cell = 0x10a
    let prev2 = 0x10au64; // cell = 0x1ff
    let cur = 0x1ffu64;
    let cas_ok = cur; // cell = cur + 1000
    let cas_fail = cur + 1000;
    let final_val = cas_fail + 5;
    let expected_atomic = prev1 + prev2 + cas_ok + final_val;
    assert_eq!(
        run_fn_u64(
            &module,
            "atomic_ops",
            &[InterpValue::int(u128::from(init), 64)]
        ),
        expected_atomic
    );

    // SIMD integer pipeline check (verify actual native V128 ops were emitted!)
    let ir_text = print_module(&module);
    assert!(
        ir_text.contains("v128"),
        "expected native v128 vector operations in SIMD IR:\n{ir_text}"
    );
    let x = 5i32;
    let y = 3i32;
    let a_arr = [x, x + 1, x + 2, x + 3];
    let b_arr = [y, y * 2, y * 3, y * 4];
    let sum_arr = [
        a_arr[0] + b_arr[0],
        a_arr[1] + b_arr[1],
        a_arr[2] + b_arr[2],
        a_arr[3] + b_arr[3],
    ];
    let prod_arr = [
        sum_arr[0] * 2,
        sum_arr[1] * 2,
        sum_arr[2] * 2,
        sum_arr[3] * 2,
    ];
    let sel_arr = [
        if prod_arr[0] > 20 {
            prod_arr[0]
        } else {
            sum_arr[0]
        },
        if prod_arr[1] > 20 {
            prod_arr[1]
        } else {
            sum_arr[1]
        },
        if prod_arr[2] > 20 {
            prod_arr[2]
        } else {
            sum_arr[2]
        },
        if prod_arr[3] > 20 {
            prod_arr[3]
        } else {
            sum_arr[3]
        },
    ];
    let shuf_arr = [sel_arr[0], b_arr[1], sel_arr[2], b_arr[3]];
    let expected_simd_i = shuf_arr.iter().sum::<i32>() + shuf_arr[1];
    assert_eq!(
        run_fn_i64(
            &module,
            "simd_int_pipeline",
            &[InterpValue::i32(x), InterpValue::i32(y)]
        ),
        i64::from(expected_simd_i)
    );

    // SIMD float dot product check
    let k = 2.0f32;
    let expected_dot = f64::from(1.0 * k + 2.0 * (k + 1.0) + 3.0 * (k + 2.0) + 4.0 * (k + 3.0));
    let got_dot = run_fn_f64(&module, "simd_float_dot", &[InterpValue::f32(k)]);
    assert!(
        (got_dot - expected_dot).abs() < 1e-5,
        "simd_float_dot mismatch: got {got_dot}, expected {expected_dot}"
    );
}

/// Audit #15: `[MaybeUninit::uninit(); N]` lowers to `memset(dst, undef, len)`; the
/// undef fill must be elided (not materialized as an undefined value), otherwise
/// `core::array::from_fn` / `[T; N]::map` trip `UndefUse` in the interpreter.
#[test]
fn e2e_array_from_fn_map_and_uninit_arrays() {
    let src = r#"
use core::mem::MaybeUninit;

#[unsafe(no_mangle)]
pub extern "C" fn from_fn_map_sum(k: u64) -> u64 {
    let arr: [u64; 6] = core::array::from_fn(|i| (i as u64 + 1) * k);
    let mapped = arr.map(|x| x + 1);
    mapped.iter().sum()
}

#[unsafe(no_mangle)]
pub extern "C" fn uninit_array_then_init() -> u64 {
    // Const repeat of an all-uninit value: lowered as `memset(buf, undef, 32)`.
    let mut buf = [const { MaybeUninit::<u32>::uninit() }; 8];
    for (i, slot) in buf.iter_mut().enumerate() {
        slot.write(i as u32 * 3);
    }
    buf.iter().map(|s| unsafe { s.assume_init() } as u64).sum()
}
"#;
    let module = compile_rust_to_verified_ir("e2e_from_fn", src, &[]);
    let printed = print_module(&module);
    let undef_vals: Vec<String> = printed
        .lines()
        .filter(|l| l.contains("= undef"))
        .filter_map(|l| l.split(':').next().map(|v| v.trim().to_owned()))
        .collect();
    for line in printed
        .lines()
        .filter(|l| l.trim_start().starts_with("memset "))
    {
        let fill = line.split(',').nth(1).map(str::trim).unwrap_or_default();
        assert!(
            !undef_vals.iter().any(|u| u == fill),
            "memset with undef fill must be elided: `{line}`"
        );
    }
    // from_fn: 2, 4, ..., 12 (sum 42) then +1 per element => 48.
    assert_eq!(
        run_fn_u64(&module, "from_fn_map_sum", &[InterpValue::int(2, 64)]),
        48
    );
    // 3 * (0 + 1 + ... + 7) = 84.
    assert_eq!(run_fn_u64(&module, "uninit_array_then_init", &[]), 84);
}

// ===========================================================================
// Suite 5: Enum-in-Result payloads at -O0. Constructing `Err(E::A)` writes the
// tag but leaves the (unused) payload byte as an `undef` scalar store; such
// non-volatile undef stores must be elided rather than handed to the
// interpreter as an `UndefUse`. Each program is compiled both natively (in this
// test binary) and through the backend, and the results are compared.
// ===========================================================================

/// Expands `$item`s natively inside `mod $m` and also exposes them as Rust source
/// text (`$m::SRC`) so the backend-compiled program cannot drift from the native one.
macro_rules! native_and_source {
    ($m:ident { $($item:tt)* }) => {
        #[allow(dead_code, clippy::all)]
        mod $m {
            $($item)*
            pub const SRC: &str = stringify!($($item)*);
        }
    };
}

/// `__rust_alloc(size, align)` for the interpreter: a fresh zeroed host buffer.
fn interp_rust_alloc(
    mem: &mut wz_ir::ShadowMemory,
    args: &[InterpValue],
) -> Result<wz_ir::ExternAction, wz_ir::InterpError> {
    let size = args.first().and_then(InterpValue::as_u64).unwrap_or(0) as usize;
    let align = args.get(1).and_then(InterpValue::as_u64).unwrap_or(8) as u32;
    let p = mem.alloc_external(&vec![0u8; size.max(1)], align.max(1), true);
    Ok(wz_ir::ExternAction::Return(vec![InterpValue::Ptr(p)]))
}

/// `__rust_dealloc` / allocator shim markers: no-ops in the interpreter.
fn interp_noop(
    _mem: &mut wz_ir::ShadowMemory,
    _args: &[InterpValue],
) -> Result<wz_ir::ExternAction, wz_ir::InterpError> {
    Ok(wz_ir::ExternAction::Return(Vec::new()))
}

/// Runs `name` with the Rust global-allocator entry points stubbed by the host.
fn run_fn_i64_with_heap(module: &Module, name: &str, args: &[InterpValue]) -> i64 {
    let fid = find_fn(module, name);
    let mut interp = Interpreter::new(module, InterpConfig::default()).with_zero_init_stack_slots(true);
    // The allocator entry points are v0-mangled items of the `__rustc` shim crate
    // (e.g. `_RNv..7___rustc12___rust_alloc`), so match them by unmangled suffix.
    for n in module.extern_funcs.iter().map(|f| f.name.as_str()) {
        if n.ends_with("__rust_alloc") {
            interp.register_extern(n, interp_rust_alloc);
        } else if n.ends_with("__rust_dealloc")
            || n.ends_with("__rust_no_alloc_shim_is_unstable_v2")
        {
            interp.register_extern(n, interp_noop);
        }
    }
    match interp.run(fid, args) {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1, "expected 1 return value from `{name}`");
            vals[0].as_i64().unwrap_or_else(|| {
                panic!("expected integer return from `{name}`, got {:?}", vals[0])
            })
        }
        other => {
            let printed = print_module(module);
            panic!("execution of `{name}` failed: {other:?}\n--- IR ---\n{printed}")
        }
    }
}

native_and_source!(o0_result_enum {
    pub enum E {
        A,
        B(u8),
    }

    #[inline(never)]
    fn mk(a: i64) -> Result<i64, E> {
        if a > 100 {
            Ok(a)
        } else if a > 0 {
            Err(E::A)
        } else {
            Err(E::B(9))
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn o0_run_mk(a: i64) -> i64 {
        match mk(a) {
            Ok(v) => v,
            Err(E::A) => -1,
            Err(E::B(x)) => -1000 - x as i64,
        }
    }

    #[inline(never)]
    fn pick(k: u64) -> Option<(u8, u64)> {
        if k % 3 == 0 { None } else { Some(((k % 7) as u8, k * 11)) }
    }

    pub enum Inner {
        Small(u8),
        Wide(u64),
        Empty,
    }

    pub enum Fault {
        Soft,
        Hard(u16),
    }

    #[inline(never)]
    fn classify(k: u64) -> Result<Inner, Fault> {
        match k % 5 {
            0 => Ok(Inner::Small((k & 0xff) as u8)),
            1 => Ok(Inner::Wide(k * 1000)),
            2 => Ok(Inner::Empty),
            3 => Err(Fault::Soft),
            _ => Err(Fault::Hard((k * 3) as u16)),
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn o0_option_pair_and_nested(k: u64) -> u64 {
        let a = match pick(k) {
            None => 7,
            Some((b, w)) => b as u64 * 100_000 + w,
        };
        let c = match classify(k) {
            Ok(Inner::Small(s)) => s as u64,
            Ok(Inner::Wide(w)) => w,
            Ok(Inner::Empty) => 3,
            Err(Fault::Soft) => 5,
            Err(Fault::Hard(h)) => 1_000_000 + h as u64,
        };
        a.wrapping_mul(31).wrapping_add(c)
    }

    #[inline(never)]
    fn by_ref(e: &E) -> i64 {
        match e {
            E::A => 1,
            E::B(x) => 10 + *x as i64,
        }
    }

    // `e` arrives as a (tag, payload) pair whose payload is undef for `E::A`; taking
    // its address spills both halves to a stack slot.
    #[inline(never)]
    fn spill(e: E) -> i64 {
        by_ref(&e)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn o0_param_spill(k: i64) -> i64 {
        let e = if k > 0 { E::A } else { E::B(k as u8) };
        spill(e)
    }

    // Small enums passed/returned by value (pair and cast ABIs) whose unused
    // payload is undef for the payload-less variant, plus arrays of them.
    pub enum F {
        A,
        B(u8, u16),
    }

    pub enum G {
        A,
        B(u32),
    }

    #[inline(never)]
    fn mkf(k: i64) -> F {
        if k > 0 { F::A } else { F::B(k as u8, 7) }
    }

    #[inline(never)]
    fn takef(f: F) -> i64 {
        match f {
            F::A => 1,
            F::B(a, b) => a as i64 + b as i64,
        }
    }

    #[inline(never)]
    fn mkg(k: i64) -> G {
        if k > 0 { G::A } else { G::B(k as u32) }
    }

    #[inline(never)]
    fn takeg(g: G) -> i64 {
        match g {
            G::A => 2,
            G::B(a) => a as i64,
        }
    }

    #[inline(never)]
    fn mko(k: i64) -> Option<u64> {
        if k > 0 { None } else { Some(5) }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn o0_small_enum_abi(k: i64) -> i64 {
        let a = takef(mkf(k)) + takef(F::A);
        let b = takeg(mkg(k)) + takeg(G::A);
        let c = mko(k).unwrap_or(9) as i64;
        let arr = [mkg(k), G::A, mkg(-k)];
        let mut d = 0;
        for g in arr {
            d += takeg(g);
        }
        a * 1000 + b * 100 + c * 10 + d
    }

    pub enum Expr {
        Num(i64),
        Add(Box<Expr>, Box<Expr>),
        Mul(Box<Expr>, Box<Expr>),
        Neg(Box<Expr>),
        Div(Box<Expr>, Box<Expr>),
    }

    pub enum EvalErr {
        DivZero,
        Overflow,
    }

    fn eval(e: &Expr) -> Result<i64, EvalErr> {
        Ok(match e {
            Expr::Num(n) => *n,
            Expr::Add(a, b) => eval(a)?.checked_add(eval(b)?).ok_or(EvalErr::Overflow)?,
            Expr::Mul(a, b) => eval(a)?.checked_mul(eval(b)?).ok_or(EvalErr::Overflow)?,
            Expr::Neg(a) => eval(a)?.checked_neg().ok_or(EvalErr::Overflow)?,
            Expr::Div(a, b) => {
                let d = eval(b)?;
                if d == 0 {
                    return Err(EvalErr::DivZero);
                }
                eval(a)?.checked_div(d).ok_or(EvalErr::Overflow)?
            }
        })
    }

    fn num(n: i64) -> Box<Expr> {
        Box::new(Expr::Num(n))
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn o0_run_expr(which: u64) -> i64 {
        let e = match which {
            // (3 + 4) * -(5) = -35
            0 => Expr::Mul(Box::new(Expr::Add(num(3), num(4))), Box::new(Expr::Neg(num(5)))),
            // 100 / (2 + -2) -> DivZero
            1 => Expr::Div(num(100), Box::new(Expr::Add(num(2), Box::new(Expr::Neg(num(2)))))),
            // i64::MAX * 2 -> Overflow
            2 => Expr::Mul(num(i64::MAX), num(2)),
            // -((40 / 3) + (6 * 7)) = -(13 + 42) = -55
            _ => Expr::Neg(Box::new(Expr::Add(
                Box::new(Expr::Div(num(40), num(3))),
                Box::new(Expr::Mul(num(6), num(7))),
            ))),
        };
        match eval(&e) {
            Ok(v) => v,
            Err(EvalErr::DivZero) => -1_000_001,
            Err(EvalErr::Overflow) => -1_000_002,
        }
    }
});

#[test]
fn e2e_o0_undef_payload_stores_in_result_enums() {
    let module =
        compile_rust_to_verified_ir("e2e_o0_undef", o0_result_enum::SRC, &["-C", "opt-level=0"]);

    // `mk`: all three branches (Ok, payload-less Err(E::A), Err(E::B(9))).
    for a in [500_i64, 5, -3] {
        assert_eq!(
            run_fn_i64(&module, "o0_run_mk", &[InterpValue::i64(a)]),
            o0_result_enum::o0_run_mk(a),
            "o0_run_mk({a})"
        );
    }
    // Option<(u8, u64)> plus Result<Inner, Fault> across every variant.
    for k in 0_u64..15 {
        assert_eq!(
            run_fn_u64(
                &module,
                "o0_option_pair_and_nested",
                &[InterpValue::int(u128::from(k), 64)]
            ),
            o0_result_enum::o0_option_pair_and_nested(k),
            "o0_option_pair_and_nested({k})"
        );
    }
    for k in [3_i64, -4] {
        assert_eq!(
            run_fn_i64(&module, "o0_param_spill", &[InterpValue::i64(k)]),
            o0_result_enum::o0_param_spill(k),
            "o0_param_spill({k})"
        );
    }
    for k in [6_i64, -2, 0] {
        assert_eq!(
            run_fn_i64(&module, "o0_small_enum_abi", &[InterpValue::i64(k)]),
            o0_result_enum::o0_small_enum_abi(k),
            "o0_small_enum_abi({k})"
        );
    }
    // Boxed expression-tree evaluator returning Result<i64, EvalErr>.
    for which in 0_u64..4 {
        assert_eq!(
            run_fn_i64_with_heap(
                &module,
                "o0_run_expr",
                &[InterpValue::int(u128::from(which), 64)]
            ),
            o0_result_enum::o0_run_expr(which),
            "o0_run_expr({which})"
        );
    }
}
