//! End-to-end native Windows x86-64 execution tests through `rustc` -> `wz-mir` ->
//! `wz-opt` -> `wz-x86_64` -> `wz-obj` -> MSVC `link.exe` -> live `.exe` execution!

#![cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_e2e_win64_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn backend_dll_path() -> PathBuf {
    let bin_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let target_dir = bin_exe.parent().expect("whizzlerd-v2 in target dir");
    let direct = target_dir.join("rustc_codegen_whizzler_v2.dll");
    if direct.is_file() {
        return direct;
    }
    let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("debug")
        .join("rustc_codegen_whizzler_v2.dll");
    assert!(
        fallback.is_file(),
        "could not locate rustc_codegen_whizzler_v2.dll"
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

fn compile_and_run_rust_with_panic(
    tag: &str,
    src: &str,
    panic_abort: bool,
    extra_flags: &[&str],
) -> (i32, String, String) {
    let tmp = TempDirGuard(unique_temp_dir(tag));
    let src_path = tmp.0.join("main.rs");
    let exe_path = tmp.0.join(format!("{tag}.exe"));
    fs::write(&src_path, src).expect("write rust source");

    let rustc = nightly_rustc_path();
    let backend = backend_dll_path();
    let mut cmd = Command::new(&rustc);
    cmd.arg(&src_path)
        .arg("--edition=2024")
        .arg("--crate-type=bin");
    if panic_abort {
        cmd.arg("-C").arg("panic=abort");
    }
    cmd.arg(format!("-Zcodegen-backend={}", backend.display()))
        .arg("-o")
        .arg(&exe_path)
        .env_remove("WHIZZLER_V2_EMITTER")
        .env_remove("WZ_MIR_DUMP_IR_DIR");
    for f in extra_flags {
        cmd.arg(f);
    }
    let out = cmd.output().expect("spawn rustc");
    assert!(
        out.status.success(),
        "rustc + wz-x86_64 failed for {tag}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(exe_path.is_file(), "expected executable {}", exe_path.display());

    let run = Command::new(&exe_path).output().expect("execute native exe");
    let code = run.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
    (code, stdout, stderr)
}

fn compile_and_run_rust(tag: &str, src: &str, extra_flags: &[&str]) -> (i32, String, String) {
    compile_and_run_rust_with_panic(tag, src, true, extra_flags)
}

#[test]
fn rustc_to_wz_x86_64_native_win64_std_hello_fib_vec_and_opt() {
    let src = r#"
#[inline(never)]
fn fib(n: u64) -> u64 {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}

#[inline(never)]
fn sum_slice(xs: &[i64]) -> i64 {
    let mut acc = 0i64;
    for &x in xs {
        acc = acc.wrapping_add(x);
    }
    acc
}

#[inline(never)]
fn dispatch(x: u32) -> u32 {
    match x {
        0 => 10,
        1 => 20,
        2 => 30,
        3 => 40,
        4 => 50,
        5 => 60,
        6 => 70,
        7 => 80,
        99999 => 777,
        _ => 1,
    }
}

fn main() {
    let f = fib(16);
    let mut v = Vec::new();
    for i in 1..=10i64 {
        v.push(i * i);
    }
    let s = sum_slice(&v);
    let d = dispatch(4) + dispatch(99999) + dispatch(42);
    let fp = (3.5f64 * 2.0f64) + 1.5f64;
    println!("whizzler-v2-win64: fib16={} sum_sq={} disp={} fp={}", f, s, d, fp);
    assert_eq!(f, 987);
    assert_eq!(s, 385);
    assert_eq!(d, 828);
    assert!(fp > 8.4 && fp < 8.6);
}
"#;

    // Test both unoptimized (-C opt-level=0) and optimized (-C opt-level=2) real `std` binaries!
    for (tag, flags) in [
        ("std_o0", &["-C", "opt-level=0"][..]),
        ("std_o2", &["-C", "opt-level=2"][..]),
    ] {
        let (code, stdout, stderr) = compile_and_run_rust(tag, src, flags);
        assert_eq!(
            code, 0,
            "{tag} exited with {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            stdout.trim(),
            "whizzler-v2-win64: fib16=987 sum_sq=385 disp=828 fp=8.5",
            "{tag} unexpected stdout"
        );
    }
}

#[test]
fn rustc_to_wz_x86_64_native_win64_std_panic_unwind_seh_catch_and_lifo_drops() {
    let src = r#"
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Guard(i32, *mut Vec<i32>);

impl Drop for Guard {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: log Vec outlives every frame inside `catch_unwind`.
        unsafe {
            (*self.1).push(self.0);
        }
    }
}

#[inline(never)]
fn inner(log: *mut Vec<i32>) {
    let _g3 = Guard(3, log);
    panic!("whizzler_seh_ok");
}

#[inline(never)]
fn middle(log: *mut Vec<i32>) {
    let _g2 = Guard(2, log);
    inner(log);
}

#[inline(never)]
fn outer(log: *mut Vec<i32>) {
    let _g1 = Guard(1, log);
    middle(log);
}

fn main() {
    // 1. Non-panicking catch_unwind returns Ok(42).
    let ok = catch_unwind(|| 42i32).expect("non-panicking catch_unwind should succeed");
    assert_eq!(ok, 42);

    // 2. Direct panic caught and downcast to exact &str payload.
    let err1 = catch_unwind(|| {
        panic!("whizzler_seh_ok");
    })
    .expect_err("direct panic should be caught");
    let msg1 = err1
        .downcast_ref::<&'static str>()
        .copied()
        .expect("payload should downcast to &str");
    assert_eq!(msg1, "whizzler_seh_ok");

    // 3. Multi-frame nested Drop guards execute in exact LIFO order [3, 2, 1].
    let mut log: Vec<i32> = Vec::new();
    let log_ptr: *mut Vec<i32> = &mut log;
    let err2 = catch_unwind(AssertUnwindSafe(|| {
        outer(log_ptr);
    }))
    .expect_err("multi-frame panic should be caught");
    let msg2 = err2
        .downcast_ref::<&'static str>()
        .copied()
        .expect("nested payload should downcast to &str");
    assert_eq!(msg2, "whizzler_seh_ok");
    assert_eq!(log, vec![3, 2, 1]);

    println!("seh-ok: ok={} msg={} drops={:?}", ok, msg2, log);
}
"#;

    // Compile with default `panic=unwind` (NO `-C panic=abort`) at BOTH `-O0` and `-O2`!
    for (tag, flags) in [
        ("seh_unwind_o0", &["-C", "opt-level=0"][..]),
        ("seh_unwind_o2", &["-C", "opt-level=2"][..]),
    ] {
        let (code, stdout, stderr) = compile_and_run_rust_with_panic(tag, src, false, flags);
        assert_eq!(
            code, 0,
            "{tag} exited with {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            stdout.trim(),
            "seh-ok: ok=42 msg=whizzler_seh_ok drops=[3, 2, 1]",
            "{tag} unexpected stdout"
        );
    }
}

/// Parses a PE32+ (Windows x64) image's Exception Directory (`.pdata`) and asserts that every
/// `RUNTIME_FUNCTION` entry is non-empty (`begin < end`) and strictly RVA-monotonic across the
/// entire linked binary (required by `RtlLookupFunctionEntry` binary search).
fn assert_pe64_pdata_strictly_monotonic(pe: &[u8], tag: &str) {
    assert!(pe.len() >= 0x40 && &pe[0..2] == b"MZ", "{tag}: invalid DOS header");
    let pe_off = u32::from_le_bytes(pe[0x3c..0x40].try_into().unwrap()) as usize;
    assert!(
        pe.len() >= pe_off + 24 && &pe[pe_off..pe_off + 4] == b"PE\0\0",
        "{tag}: invalid PE signature"
    );
    let coff_off = pe_off + 4;
    let num_sections = u16::from_le_bytes(pe[coff_off + 2..coff_off + 4].try_into().unwrap()) as usize;
    let opt_size = u16::from_le_bytes(pe[coff_off + 16..coff_off + 18].try_into().unwrap()) as usize;
    let opt_off = coff_off + 20;
    let magic = u16::from_le_bytes(pe[opt_off..opt_off + 2].try_into().unwrap());
    assert_eq!(magic, 0x20b, "{tag}: expected PE32+ optional header");
    // DataDirectory[3] (IMAGE_DIRECTORY_ENTRY_EXCEPTION) sits at opt_off + 112 + 3*8 = opt_off + 136.
    let pdata_rva = u32::from_le_bytes(pe[opt_off + 136..opt_off + 140].try_into().unwrap());
    let pdata_size = u32::from_le_bytes(pe[opt_off + 140..opt_off + 144].try_into().unwrap()) as usize;
    assert!(pdata_rva > 0 && pdata_size >= 12, "{tag}: missing PE .pdata directory");
    assert_eq!(pdata_size % 12, 0, "{tag}: PE .pdata size must be a multiple of 12");

    let sec_tbl_off = opt_off + opt_size;
    let mut pdata_file_off = None;
    for s in 0..num_sections {
        let sh = sec_tbl_off + s * 40;
        let virt_size = u32::from_le_bytes(pe[sh + 8..sh + 12].try_into().unwrap());
        let virt_addr = u32::from_le_bytes(pe[sh + 12..sh + 16].try_into().unwrap());
        let raw_size = u32::from_le_bytes(pe[sh + 16..sh + 20].try_into().unwrap());
        let raw_ptr = u32::from_le_bytes(pe[sh + 20..sh + 24].try_into().unwrap());
        let span = virt_size.max(raw_size);
        if pdata_rva >= virt_addr && pdata_rva < virt_addr + span {
            pdata_file_off = Some((raw_ptr + (pdata_rva - virt_addr)) as usize);
            break;
        }
    }
    let off = pdata_file_off.unwrap_or_else(|| panic!("{tag}: .pdata RVA {pdata_rva:#x} not in any section"));
    let table = &pe[off..off + pdata_size];
    let mut prev_end = 0u32;
    let mut count = 0usize;
    for chunk in table.chunks_exact(12) {
        let begin = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let end = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        if begin == 0 && end == 0 {
            continue;
        }
        assert!(
            begin < end,
            "{tag}: malformed RUNTIME_FUNCTION #{count}: begin={begin:#x} >= end={end:#x}"
        );
        assert!(
            prev_end <= begin,
            "{tag}: non-monotonic PE .pdata at entry #{count}: prev_end={prev_end:#x} > begin={begin:#x}"
        );
        prev_end = end;
        count += 1;
    }
    assert!(count > 0, "{tag}: expected non-empty PE .pdata table");
}

#[test]
fn rustc_to_wz_x86_64_native_win64_seh_adversarial_regressions() {
    let src = r#"
use std::panic::catch_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};

static ZST_DROPS: AtomicUsize = AtomicUsize::new(0);

struct ZstGuard;
impl Drop for ZstGuard {
    #[inline(never)]
    fn drop(&mut self) {
        ZST_DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

#[inline(never)]
fn panic_before_guard() {
    panic!("before_zst_guard");
}

#[inline(never)]
fn after_guard() {
    std::hint::black_box(12345u64);
}

#[inline(never)]
fn test_ip_to_state_start_boundary() {
    // Non-invoke call immediately followed by a zero-size guard whose drop introduces an Invoke!
    // Unwinding from `panic_before_guard` MUST NOT drop `_g`!
    panic_before_guard();
    let _g = ZstGuard;
    after_guard();
}

#[cold]
#[inline(never)]
fn cold_panicking_helper(flag: bool) -> i64 {
    if flag {
        panic!("cold_helper_boom");
    }
    77
}

#[cold]
#[inline(never)]
fn cold_with_guard(flag: bool) -> i64 {
    let _g = ZstGuard;
    if flag {
        panic!("cold_guard_boom");
    }
    99
}

#[inline(never)]
fn make_value(x: i64) -> i64 {
    std::hint::black_box(x).wrapping_mul(11).wrapping_add(3)
}

#[inline(never)]
fn test_invoke_result_live_across_catch_unwind() -> i64 {
    // Active drop guard forces `make_value(4)` to be lowered as an `Opcode::Invoke` even at -O0;
    // at -O2 `catch_unwind` inlines a `CatchSwitch`/`CatchPad`/`CatchRet` into this frame so `r`
    // (`make_value(4) == 47`) is used immediately in `normal_bb` (`y = 147`) AND live-in at the
    // `CatchRet` target (`y.wrapping_add(r) == 194`).
    let _g = ZstGuard;
    let r = make_value(4);
    let y = r.wrapping_add(100);
    let _ = catch_unwind(|| {
        panic!("inner");
    });
    y.wrapping_add(r)
}

fn main() {
    // 1. IPtoStateMap start-boundary regression: `ZstGuard::drop` MUST NOT fire when
    //    `panic_before_guard()` panics before `_g` is constructed!
    ZST_DROPS.store(0, Ordering::SeqCst);
    let res1 = catch_unwind(|| {
        test_ip_to_state_start_boundary();
    });
    assert!(res1.is_err(), "panic_before_guard must panic");
    let drops_before = ZST_DROPS.load(Ordering::SeqCst);
    assert_eq!(drops_before, 0, "ZstGuard must NOT drop when panic precedes construction");

    // 2. `#[cold] #[inline(never)]` functions + SEH funclets across multi-CGU `-O2` link!
    assert_eq!(cold_panicking_helper(false), 77);
    let res2 = catch_unwind(|| cold_panicking_helper(true));
    assert!(res2.is_err(), "cold_panicking_helper(true) must unwind cleanly");
    let res3 = catch_unwind(|| cold_with_guard(true));
    assert!(res3.is_err(), "cold_with_guard(true) must unwind cleanly");
    assert_eq!(ZST_DROPS.load(Ordering::SeqCst), 1, "cold_with_guard must drop once");

    // 3. `demote_cross_scope_values` Invoke result used in normal_bb AND across CatchRet!
    let drops_after_cold = ZST_DROPS.load(Ordering::SeqCst);
    let sum = test_invoke_result_live_across_catch_unwind();
    assert_eq!(sum, 194, "expected y.wrapping_add(r) == 194, got {sum}");
    assert_eq!(ZST_DROPS.load(Ordering::SeqCst), 2, "test_invoke_result guard must drop once");

    println!("seh-adv-ok: drops0={} drops1={} sum={}", drops_before, drops_after_cold, sum);
}
"#;

    let rustc = nightly_rustc_path();
    let backend = backend_dll_path();

    for (tag, flags) in [
        ("seh_adv_o0", &["-C", "opt-level=0"][..]),
        ("seh_adv_o2", &["-C", "opt-level=2"][..]),
        (
            "seh_adv_o2_cgu4",
            &["-C", "opt-level=2", "-C", "codegen-units=4"][..],
        ),
    ] {
        let tmp = TempDirGuard(unique_temp_dir(tag));
        let src_path = tmp.0.join("main.rs");
        let exe_path = tmp.0.join(format!("{tag}.exe"));
        fs::write(&src_path, src).expect("write rust source");

        let mut cmd = Command::new(&rustc);
        cmd.arg(&src_path)
            .arg("--edition=2024")
            .arg("--crate-type=bin")
            .arg(format!("-Zcodegen-backend={}", backend.display()))
            .arg("-o")
            .arg(&exe_path)
            .env_remove("WHIZZLER_V2_EMITTER")
            .env_remove("WZ_MIR_DUMP_IR_DIR");
        for f in flags {
            cmd.arg(f);
        }
        let out = cmd.output().expect("spawn rustc");
        assert!(
            out.status.success(),
            "rustc + wz-x86_64 failed for {tag}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(exe_path.is_file(), "expected executable {}", exe_path.display());

        // Verify the linked PE64 `.pdata` table is strictly RVA-monotonic!
        let pe_bytes = fs::read(&exe_path).expect("read linked exe");
        assert_pe64_pdata_strictly_monotonic(&pe_bytes, tag);

        let run = Command::new(&exe_path).output().expect("execute native exe");
        let code = run.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
        assert_eq!(
            code, 0,
            "{tag} exited with {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            stdout.trim(),
            "seh-adv-ok: drops0=0 drops1=1 sum=194",
            "{tag} unexpected stdout"
        );
    }
}

#[test]
fn rustc_to_wz_x86_64_panic_unwind_seh_throw_info_rdata_and_coff_imgrel() {
    // Mirrors `library/panic_unwind/src/seh.rs` (`TYPE_INFO_VTABLE`, `TYPE_DESCRIPTOR`,
    // `exception_cleanup`, `exception_copy`, and the `.pushsection .rdata,"dr"` inline `asm!`
    // table with `@IMGREL` relocations).
    let lib_src = r#"
#![no_std]
#![allow(dead_code, internal_features)]

use core::mem::size_of;

#[repr(C)]
pub struct Exception {
    pub data: *mut u8,
    pub vtable: *mut u8,
    pub tag: u64,
}

#[repr(C)]
pub struct TypeDescriptor {
    pub p_vf_table: *const u8,
    pub spare: *mut u8,
    pub name: [u8; 11],
}

unsafe impl Sync for TypeDescriptor {}

unsafe extern "C" {
    #[link_name = "\x01??_7type_info@@6B@"]
    static TYPE_INFO_VTABLE: *const u8;
}

#[unsafe(no_mangle)]
pub static TYPE_DESCRIPTOR: TypeDescriptor = TypeDescriptor {
    p_vf_table: (&raw const TYPE_INFO_VTABLE).cast(),
    spare: core::ptr::null_mut(),
    name: *b"rust_panic\0",
};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn exception_cleanup(_e: *mut Exception) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn exception_copy(_dest: *mut Exception, _src: *mut Exception) {}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe fn get_throw_info() -> *const u8 {
    let throw_info: *const u8;
    unsafe {
        core::arch::asm!(
            "lea {}, [rip + 2f]",
            ".pushsection .rdata,\"dr\"",
            ".p2align 2",
            "2:",
            ".long 0",
            ".long {cleanup}@IMGREL",
            ".long 0",
            ".long 3f@IMGREL",
            "3:",
            ".long 1",
            ".long 4f@IMGREL",
            "4:",
            ".long 0",
            ".long {type_desc}@IMGREL",
            ".long 0",
            ".long -1",
            ".long 0",
            ".long {exception_size}",
            ".long {copy}@IMGREL",
            ".popsection",
            out(reg) throw_info,
            cleanup = sym exception_cleanup,
            type_desc = sym TYPE_DESCRIPTOR,
            exception_size = const size_of::<Exception>(),
            copy = sym exception_copy,
            options(readonly, nostack),
        );
    }
    throw_info
}
"#;

    let tmp = TempDirGuard(unique_temp_dir("seh_throw_info_coff"));
    let src_path = tmp.0.join("seh_like.rs");
    let obj_path = tmp.0.join("seh_like.obj");
    fs::write(&src_path, lib_src).expect("write seh_like.rs");

    let rustc = nightly_rustc_path();
    let backend = backend_dll_path();
    let out = Command::new(&rustc)
        .arg(&src_path)
        .arg("--edition=2024")
        .arg("--crate-type=lib")
        .arg("--emit=obj")
        .arg("-C")
        .arg("opt-level=2")
        .arg(format!("-Zcodegen-backend={}", backend.display()))
        .arg("-o")
        .arg(&obj_path)
        .env_remove("WHIZZLER_V2_EMITTER")
        .env_remove("WZ_MIR_DUMP_IR_DIR")
        .output()
        .expect("spawn rustc");
    assert!(
        out.status.success(),
        "rustc + wz-x86_64 failed for seh_like.rs:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let coff = fs::read(&obj_path).expect("read COFF object");

    // Parse PE/COFF header (20 bytes).
    assert!(coff.len() >= 20, "COFF object too short");
    let machine = u16::from_le_bytes([coff[0], coff[1]]);
    assert_eq!(machine, 0x8664, "expected IMAGE_FILE_MACHINE_AMD64");
    let num_sections = u16::from_le_bytes([coff[2], coff[3]]) as usize;
    let sym_table_off = u32::from_le_bytes([coff[8], coff[9], coff[10], coff[11]]) as usize;
    let num_symbols = u32::from_le_bytes([coff[12], coff[13], coff[14], coff[15]]) as usize;
    let opt_hdr_size = u16::from_le_bytes([coff[16], coff[17]]) as usize;

    let str_table_off = sym_table_off + num_symbols * 18;
    let read_coff_name = |raw8: &[u8]| -> String {
        let zeros = u32::from_le_bytes([raw8[0], raw8[1], raw8[2], raw8[3]]);
        if zeros == 0 {
            let off = u32::from_le_bytes([raw8[4], raw8[5], raw8[6], raw8[7]]) as usize;
            let start = str_table_off + off;
            let end = coff[start..]
                .iter()
                .position(|&b| b == 0)
                .map(|n| start + n)
                .unwrap_or(coff.len());
            String::from_utf8_lossy(&coff[start..end]).into_owned()
        } else {
            let end = raw8.iter().position(|&b| b == 0).unwrap_or(8);
            String::from_utf8_lossy(&raw8[..end]).into_owned()
        }
    };

    // Parse COFF symbol table (18 bytes per entry, respecting aux symbol counts).
    let mut sym_names: Vec<Option<String>> = vec![None; num_symbols];
    let mut sym_info: Vec<(usize, String, u32, i16)> = Vec::new();
    let mut s_idx = 0usize;
    while s_idx < num_symbols {
        let base = sym_table_off + s_idx * 18;
        let name = read_coff_name(&coff[base..base + 8]);
        let value = u32::from_le_bytes([coff[base + 8], coff[base + 9], coff[base + 10], coff[base + 11]]);
        let sec_num = i16::from_le_bytes([coff[base + 12], coff[base + 13]]);
        let aux_count = coff[base + 17] as usize;
        assert!(
            !name.starts_with('\x01'),
            "COFF symbol must not retain literal \\x01 prefix: {name:?}"
        );
        sym_names[s_idx] = Some(name.clone());
        sym_info.push((s_idx, name, value, sec_num));
        s_idx += 1 + aux_count;
    }

    // 1. Verify `#[link_name = "\x01??_7type_info@@6B@"]` emitted cleanly as `??_7type_info@@6B@`.
    assert!(
        sym_info
            .iter()
            .any(|(_, name, _, sec)| name == "??_7type_info@@6B@" && *sec == 0),
        "expected undefined external COFF symbol `??_7type_info@@6B@`, got: {sym_info:?}"
    );

    // 2. Locate the lowered `__wz_asm_rdata_*` symbol and its `.rdata` / `.rdata$r` section.
    let (_, asm_rdata_name, asm_rdata_off, rdata_sec_num) = sym_info
        .iter()
        .find(|(_, name, _, sec)| name.contains("asm_rdata") && *sec > 0)
        .cloned()
        .expect("expected lowered `__wz_asm_rdata_*` symbol in `.rdata`/`.rdata$r`");

    let sec_idx = (rdata_sec_num - 1) as usize;
    assert!(sec_idx < num_sections, "section index {sec_idx} out of range ({num_sections})");
    let sec_hdr_off = 20 + opt_hdr_size;
    let base = sec_hdr_off + sec_idx * 40;
    let rdata_sec_name = read_coff_name(&coff[base..base + 8]);
    assert!(
        rdata_sec_name == ".rdata" || rdata_sec_name == ".rdata$r",
        "expected `.rdata` or `.rdata$r` section for `{asm_rdata_name}`, got `{rdata_sec_name}`"
    );
    let rdata_size =
        u32::from_le_bytes([coff[base + 16], coff[base + 17], coff[base + 18], coff[base + 19]])
            as usize;
    let rdata_ptr =
        u32::from_le_bytes([coff[base + 20], coff[base + 21], coff[base + 22], coff[base + 23]])
            as usize;
    let rdata_reloc_ptr =
        u32::from_le_bytes([coff[base + 24], coff[base + 25], coff[base + 26], coff[base + 27]])
            as usize;
    let rdata_num_relocs = u16::from_le_bytes([coff[base + 32], coff[base + 33]]) as usize;

    let tbl_off = asm_rdata_off as usize;
    assert!(
        tbl_off + 52 <= rdata_size,
        "expected 52-byte ThrowInfo table at .rdata+{tbl_off} (rdata_size={rdata_size})"
    );
    let tbl = &coff[rdata_ptr + tbl_off..rdata_ptr + tbl_off + 52];

    let u32_at = |off: usize| -> u32 { u32::from_le_bytes([tbl[off], tbl[off + 1], tbl[off + 2], tbl[off + 3]]) };
    assert_eq!(u32_at(0), 0, "ThrowInfo.attributes");
    assert_eq!(u32_at(4), 0, "ThrowInfo.pmfnUnwind implicit addend");
    assert_eq!(u32_at(8), 0, "ThrowInfo.pForwardCompat");
    assert_eq!(u32_at(12), 16, "ThrowInfo.pCatchableTypeArray -> 3f (+16)");
    assert_eq!(u32_at(16), 1, "CatchableTypeArray.nCatchableTypes");
    assert_eq!(u32_at(20), 24, "CatchableTypeArray.arrayOfCatchableTypes[0] -> 4f (+24)");
    assert_eq!(u32_at(24), 0, "CatchableType.properties");
    assert_eq!(u32_at(28), 0, "CatchableType.pType implicit addend");
    assert_eq!(u32_at(32), 0, "CatchableType.thisDisplacement.mdisp");
    assert_eq!(u32_at(36), (-1i32) as u32, "CatchableType.thisDisplacement.pdisp");
    assert_eq!(u32_at(40), 0, "CatchableType.thisDisplacement.vdisp");
    assert_eq!(u32_at(44), 24, "CatchableType.sizeOrOffset == size_of::<Exception>()");
    assert_eq!(u32_at(48), 0, "CatchableType.copyFunction implicit addend");

    // 3. Verify all 5 `IMAGE_REL_AMD64_ADDR32NB` (type = 3) relocations on the `.rdata` table.
    const IMAGE_REL_AMD64_ADDR32NB: u16 = 3;
    let mut table_relocs: Vec<(u32, u16, String)> = Vec::new();
    for r_idx in 0..rdata_num_relocs {
        let base = rdata_reloc_ptr + r_idx * 10;
        let vaddr = u32::from_le_bytes([coff[base], coff[base + 1], coff[base + 2], coff[base + 3]]);
        let sym_idx = u32::from_le_bytes([coff[base + 4], coff[base + 5], coff[base + 6], coff[base + 7]]) as usize;
        let rtype = u16::from_le_bytes([coff[base + 8], coff[base + 9]]);
        if vaddr >= asm_rdata_off && vaddr < asm_rdata_off + 52 {
            let target = sym_names[sym_idx]
                .clone()
                .unwrap_or_else(|| format!("<sym#{sym_idx}>"));
            table_relocs.push((vaddr - asm_rdata_off, rtype, target));
        }
    }
    table_relocs.sort_by_key(|r| r.0);
    assert_eq!(
        table_relocs,
        vec![
            (4, IMAGE_REL_AMD64_ADDR32NB, "exception_cleanup".to_owned()),
            (12, IMAGE_REL_AMD64_ADDR32NB, asm_rdata_name.clone()),
            (20, IMAGE_REL_AMD64_ADDR32NB, asm_rdata_name),
            (28, IMAGE_REL_AMD64_ADDR32NB, "TYPE_DESCRIPTOR".to_owned()),
            (48, IMAGE_REL_AMD64_ADDR32NB, "exception_copy".to_owned()),
        ],
        "unexpected `.rdata` IMAGE_REL_AMD64_ADDR32NB relocations"
    );

    // 4. Also verify a full native executable using the exact `throw_info` table links
    //    cleanly against MSVC CRT (`??_7type_info@@6B@`) and runs to return a valid pointer!
    let exe_src = r#"
use core::mem::size_of;

#[repr(C)]
struct Exception {
    data: *mut u8,
    vtable: *mut u8,
    tag: u64,
}

#[repr(C)]
struct TypeDescriptor {
    p_vf_table: *const u8,
    spare: *mut u8,
    name: [u8; 11],
}

unsafe impl Sync for TypeDescriptor {}

unsafe extern "C" {
    #[link_name = "\x01??_7type_info@@6B@"]
    static TYPE_INFO_VTABLE: *const u8;
}

static TYPE_DESCRIPTOR: TypeDescriptor = TypeDescriptor {
    p_vf_table: (&raw const TYPE_INFO_VTABLE).cast(),
    spare: core::ptr::null_mut(),
    name: *b"rust_panic\0",
};

unsafe extern "C" fn exception_cleanup(_e: *mut Exception) {}
unsafe extern "C" fn exception_copy(_dest: *mut Exception, _src: *mut Exception) {}

#[inline(never)]
fn get_throw_info() -> *const u32 {
    let throw_info: *const u32;
    unsafe {
        core::arch::asm!(
            "lea {}, [rip + 2f]",
            ".pushsection .rdata,\"dr\"",
            ".p2align 2",
            "2:",
            ".long 0",
            ".long {cleanup}@IMGREL",
            ".long 0",
            ".long 3f@IMGREL",
            "3:",
            ".long 1",
            ".long 4f@IMGREL",
            "4:",
            ".long 0",
            ".long {type_desc}@IMGREL",
            ".long 0",
            ".long -1",
            ".long 0",
            ".long {exception_size}",
            ".long {copy}@IMGREL",
            ".popsection",
            out(reg) throw_info,
            cleanup = sym exception_cleanup,
            type_desc = sym TYPE_DESCRIPTOR,
            exception_size = const size_of::<Exception>(),
            copy = sym exception_copy,
            options(readonly, nostack),
        );
    }
    throw_info
}

fn main() {
    let ptr = get_throw_info();
    assert!(!ptr.is_null());
    unsafe {
        let attrs = *ptr.add(0);
        let cleanup_rva = *ptr.add(1);
        let cta_rva = *ptr.add(3);
        let count = *ptr.add(4);
        let ct_rva = *ptr.add(5);
        let td_rva = *ptr.add(7);
        let pdisp = *ptr.add(9) as i32;
        let ex_sz = *ptr.add(11);
        let copy_rva = *ptr.add(12);
        assert_eq!(attrs, 0);
        assert_ne!(cleanup_rva, 0);
        assert_ne!(cta_rva, 0);
        assert_eq!(count, 1);
        assert_eq!(ct_rva - cta_rva, 8);
        assert_ne!(td_rva, 0);
        assert_eq!(pdisp, -1);
        assert_eq!(ex_sz, size_of::<Exception>() as u32);
        assert_ne!(copy_rva, 0);
        println!("seh-throw-info-ok: ex_sz={ex_sz} delta={}", ct_rva - cta_rva);
    }
}
"#;
    let (code, stdout, stderr) = compile_and_run_rust("seh_throw_info_exe", exe_src, &["-C", "opt-level=2"]);
    assert_eq!(
        code, 0,
        "seh_throw_info_exe exited with {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(stdout.trim(), "seh-throw-info-ok: ex_sz=24 delta=8");
}

#[test]
fn rustc_to_wz_x86_64_simd_pmulhuw_sha_pclmul_avx2_reduce_and_avx512_parity() {
    let src = r#"
#![feature(portable_simd)]
#![allow(unsafe_op_in_unsafe_fn)]
use core::arch::x86_64::*;
use core::simd::prelude::*;

#[inline(never)]
#[target_feature(enable = "sse2")]
unsafe fn test_sse2_ops() -> u64 {
    let a = _mm_setr_epi16(-30000, 20000, -12345, 32767, 1000, -1, 0, 12345);
    let b = _mm_setr_epi16(12345, -20000, 30000, 32767, -500, -1, 42, -9999);
    let hu = _mm_mulhi_epu16(a, b);
    let hs = _mm_mulhi_epi16(a, b);
    let mw = _mm_madd_epi16(a, b);
    let pk = _mm_packus_epi16(a, b);
    let sad = _mm_sad_epu8(a, b);
    let mut out = [0u64; 2];
    let acc = _mm_xor_si128(_mm_xor_si128(hu, hs), _mm_xor_si128(_mm_xor_si128(mw, pk), sad));
    _mm_storeu_si128(out.as_mut_ptr().cast(), acc);
    out[0] ^ out[1].rotate_left(13)
}

#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn test_avx2_ops_and_reduce() -> u64 {
    let a = _mm256_setr_epi32(10, -20, 30, -40, 50, -60, 70, -80);
    let idx = _mm256_setr_epi32(7, 0, 6, 1, 5, 2, 4, 3);
    let perm = _mm256_permutevar8x32_epi32(a, idx);
    let b = _mm256_setr_epi32(3, 5, 7, 11, 13, 17, 19, 23);
    let hu = _mm256_mulhi_epu16(a, b);
    let mw = _mm256_madd_epi16(a, b);
    let mub = _mm256_maddubs_epi16(a, b);
    let sad = _mm256_sad_epu8(a, b);
    let pk = _mm256_packus_epi16(a, b);
    let comb = _mm256_xor_si256(
        _mm256_xor_si256(perm, hu),
        _mm256_xor_si256(_mm256_xor_si256(mw, mub), _mm256_xor_si256(sad, pk)),
    );
    let mut lane = [0u64; 4];
    _mm256_storeu_si256(lane.as_mut_ptr().cast(), comb);

    // Wide V256 VecReduce (mirrors `simdutf8` / `encoding_rs` AVX2 path).
    let v32 = u8x32::from_array([
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0x80,
    ]);
    let r_or = v32.reduce_or() as u64;
    let r_max = v32.reduce_max() as u64;
    let r_sum = v32.reduce_sum() as u64;
    lane[0] ^ lane[1].rotate_left(7) ^ lane[2].rotate_left(17) ^ lane[3].rotate_left(29)
        ^ (r_or << 40) ^ (r_max << 48) ^ (r_sum << 56)
}

#[inline(never)]
#[target_feature(enable = "sha")]
unsafe fn test_sha_ops() -> u64 {
    let s0 = _mm_setr_epi32(0x6a09e667u32 as i32, 0xbb67ae85u32 as i32, 0x3c6ef372, 0xa54ff53au32 as i32);
    let s1 = _mm_setr_epi32(0x510e527f, 0x9b05688cu32 as i32, 0x1f83d9ab, 0x5be0cd19);
    let k = _mm_setr_epi32(0x428a2f98, 0x71374491, 0xb5c0fbcfu32 as i32, 0xe9b5dba5u32 as i32);
    let m1 = _mm_sha256msg1_epu32(s0, s1);
    let m2 = _mm_sha256msg2_epu32(m1, k);
    let r2 = _mm_sha256rnds2_epu32(s0, s1, k);

    let sm1 = _mm_sha1msg1_epu32(s0, s1);
    let sm2 = _mm_sha1msg2_epu32(sm1, k);
    let sn = _mm_sha1nexte_epu32(s0, s1);
    let sr0 = _mm_sha1rnds4_epu32::<0>(s0, s1);
    let sr3 = _mm_sha1rnds4_epu32::<3>(sr0, k);
    let acc = _mm_xor_si128(
        _mm_xor_si128(m2, r2),
        _mm_xor_si128(_mm_xor_si128(sm2, sn), sr3),
    );
    let mut out = [0u64; 2];
    _mm_storeu_si128(out.as_mut_ptr().cast(), acc);
    out[0] ^ out[1].rotate_left(19)
}

#[inline(never)]
#[target_feature(enable = "pclmulqdq")]
unsafe fn test_pclmul128() -> u64 {
    let a = _mm_set_epi64x(0xfedc_ba98_7654_3210u64 as i64, 0x0123_4567_89ab_cdefu64 as i64);
    let b = _mm_set_epi64x(0x5555_6666_7777_8888u64 as i64, 0x1111_2222_3333_4444u64 as i64);
    let p00 = _mm_clmulepi64_si128::<0x00>(a, b);
    let p11 = _mm_clmulepi64_si128::<0x11>(a, b);
    let acc = _mm_xor_si128(p00, p11);
    let mut out = [0u64; 2];
    _mm_storeu_si128(out.as_mut_ptr().cast(), acc);
    out[0] ^ out[1].rotate_left(11)
}

#[inline(never)]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn test_vpclmul256() -> u64 {
    let a = _mm256_setr_epi64x(1, 2, 3, 4);
    let b = _mm256_setr_epi64x(0x123456789abcdef0u64 as i64, 0x1020304050607080, -1, 0x77);
    let r = _mm256_clmulepi64_epi128::<0x10>(a, b);
    let mut out = [0u64; 4];
    _mm256_storeu_si256(out.as_mut_ptr().cast(), r);
    out[0] ^ out[1] ^ out[2] ^ out[3]
}

#[inline(never)]
#[target_feature(enable = "avx512f,vpclmulqdq")]
unsafe fn compile_check_avx512(a: __m512i, b: __m512i) -> __m512i {
    let x = _mm512_xor_si512(a, b);
    _mm512_clmulepi64_epi128::<0x01>(x, b)
}

fn main() {
    let r_sse2 = unsafe { test_sse2_ops() };
    let r_avx2 = if is_x86_feature_detected!("avx2") {
        unsafe { test_avx2_ops_and_reduce() }
    } else {
        0
    };
    let r_sha = if is_x86_feature_detected!("sha") {
        unsafe { test_sha_ops() }
    } else {
        0
    };
    let r_pcl128 = if is_x86_feature_detected!("pclmulqdq") {
        unsafe { test_pclmul128() }
    } else {
        0
    };
    let r_pcl256 = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("vpclmulqdq") {
        unsafe { test_vpclmul256() }
    } else {
        0
    };
    let r_512 = if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("vpclmulqdq") {
        unsafe {
            let z = _mm512_set1_epi64(7);
            let out = compile_check_avx512(z, z);
            let mut buf = [0u64; 8];
            _mm512_storeu_si512(buf.as_mut_ptr().cast(), out);
            buf[0]
        }
    } else {
        // Keep `compile_check_avx512` live for codegen/linking even on non-AVX-512 CPUs.
        let _fn_ptr: unsafe fn(__m512i, __m512i) -> __m512i = compile_check_avx512;
        std::hint::black_box(_fn_ptr as usize) as u64 & 0
    };
    println!("{r_sse2:016x}:{r_avx2:016x}:{r_sha:016x}:{r_pcl128:016x}:{r_pcl256:016x}:{r_512:016x}");
}
"#;

    // Compile and run with stock LLVM as ground-truth oracle, then compare bit-for-bit against Whizzler v2!
    let tmp = TempDirGuard(unique_temp_dir("simd_llvm_oracle"));
    let src_path = tmp.0.join("main.rs");
    let llvm_exe = tmp.0.join("llvm_oracle.exe");
    fs::write(&src_path, src).expect("write rust source");
    let rustc = nightly_rustc_path();
    let llvm_build = Command::new(&rustc)
        .args([
            src_path.to_str().unwrap(),
            "--edition=2024",
            "--crate-type=bin",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "-o",
            llvm_exe.to_str().unwrap(),
        ])
        .output()
        .expect("spawn stock llvm rustc");
    assert!(
        llvm_build.status.success(),
        "stock LLVM rustc failed:\n{}",
        String::from_utf8_lossy(&llvm_build.stderr)
    );
    let llvm_run = Command::new(&llvm_exe).output().expect("run llvm oracle");
    assert!(llvm_run.status.success(), "llvm oracle failed");
    let expected = String::from_utf8_lossy(&llvm_run.stdout).trim().to_owned();

    for (tag, flags) in [
        ("simd_o0", &["-C", "opt-level=0"][..]),
        ("simd_o2", &["-C", "opt-level=2"][..]),
    ] {
        let (code, stdout, stderr) = compile_and_run_rust(tag, src, flags);
        assert_eq!(
            code, 0,
            "{tag} exited with {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            stdout.trim(),
            expected,
            "{tag} SIMD/SHA/PCLMUL/VecReduce output differed from stock LLVM!"
        );
    }
}
