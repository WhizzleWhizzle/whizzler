//! End-to-end cross-crate LTO, lazy `.rlib`, metadata preservation, and opt-out tests
//! through `rustc` -> `wz-mir` -> `wz-opt` -> `wz-x86_64` -> `wz-obj` -> MSVC `link.exe`.

#![cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

struct ScratchDir {
    root: PathBuf,
}

impl ScratchDir {
    fn create(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let mut root = std::env::temp_dir();
        root.push(format!("wz2-xlto-{label}-{}-{id}", std::process::id()));
        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    fn path(&self, leaf: &str) -> PathBuf {
        self.root.join(leaf)
    }

    fn write(&self, leaf: &str, src: &str) -> PathBuf {
        let p = self.path(leaf);
        fs::write(&p, src).unwrap();
        p
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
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

fn run_rustc(args: &[&str], envs: &[(&str, Option<&str>)]) -> std::process::Output {
    let rustc = nightly_rustc_path();
    let backend = backend_dll_path();
    let mut cmd = Command::new(&rustc);
    cmd.args(args)
        .arg("--edition=2024")
        .arg(format!("-Zcodegen-backend={}", backend.display()))
        .env_remove("WHIZZLER_V2_EMITTER")
        .env_remove("WZ_MIR_DUMP_IR_DIR")
        .env_remove("WHIZZLER_LTO")
        .env_remove("WHIZZLER_LAZY_LIBS")
        .env_remove("WHIZZLER_DEV_LAZY");
    for (k, v) in envs {
        match v {
            Some(val) => {
                cmd.env(k, val);
            }
            None => {
                cmd.env_remove(k);
            }
        }
    }
    cmd.output().expect("spawn rustc")
}

fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

fn pe_section_names(pe: &[u8]) -> Vec<String> {
    if pe.len() < 0x40 || &pe[0..2] != b"MZ" {
        return Vec::new();
    }
    let pe_off = u32::from_le_bytes(pe[0x3c..0x40].try_into().unwrap()) as usize;
    if pe_off + 24 > pe.len() || &pe[pe_off..pe_off + 4] != b"PE\0\0" {
        return Vec::new();
    }
    let num_sections =
        u16::from_le_bytes(pe[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
    let opt_hdr_size =
        u16::from_le_bytes(pe[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
    let sec_start = pe_off + 24 + opt_hdr_size;
    let mut names = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let off = sec_start + i * 40;
        if off + 8 > pe.len() {
            break;
        }
        let raw = &pe[off..off + 8];
        let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
        names.push(String::from_utf8_lossy(&raw[..end]).into_owned());
    }
    names
}

const DEP_SRC: &str = r#"
use std::sync::atomic::{AtomicI64, Ordering};

static INIT_FLAG: AtomicI64 = AtomicI64::new(0);

#[inline(never)]
fn colliding_helper(x: i64) -> i64 {
    static PRIV_TABLE: [i64; 4] = [11, 22, 33, 44];
    x + PRIV_TABLE[(x as usize) & 3]
}

pub fn dep_live(x: i64) -> i64 {
    colliding_helper(x) * 2
}

pub fn dep_init_flag() -> i64 {
    INIT_FLAG.load(Ordering::SeqCst)
}

#[inline(never)]
pub fn dep_dead() -> &'static str {
    "WZ_DEAD_UPSTREAM_MARKER_987654"
}

extern "C" fn run_ctor() {
    INIT_FLAG.store(42, Ordering::SeqCst);
}

#[used]
#[unsafe(link_section = ".CRT$XCU")]
static DEP_CTOR: extern "C" fn() = run_ctor;
"#;

const APP_SRC: &str = r#"
#[inline(never)]
fn colliding_helper(x: i64) -> i64 {
    static PRIV_TABLE: [i64; 4] = [100, 200, 300, 400];
    x + PRIV_TABLE[(x as usize) & 3]
}

fn main() {
    let a = dep::dep_live(5);
    let b = colliding_helper(1);
    let c = dep::dep_init_flag();
    println!("res={a},{b},{c}");
}
"#;

#[test]
fn cross_crate_lto_lazy_rlib_runs_strips_dead_code_and_preserves_ctor() {
    let tmp = ScratchDir::create("lazy_auto");
    let dep_rs = tmp.path("dep.rs");
    let dep_rlib = tmp.path("libdep.rlib");
    let app_rs = tmp.path("app.rs");
    let app_exe = tmp.path("app.exe");
    fs::write(&dep_rs, DEP_SRC).expect("write dep.rs");
    fs::write(&app_rs, APP_SRC).expect("write app.rs");

    let dep_out = run_rustc(
        &[
            dep_rs.to_str().unwrap(),
            "--crate-name=dep",
            "--crate-type=rlib",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "-o",
            dep_rlib.to_str().unwrap(),
        ],
        &[("WHIZZLER_LTO", Some("auto"))],
    );
    assert!(
        dep_out.status.success(),
        "dep rlib build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&dep_out.stdout),
        String::from_utf8_lossy(&dep_out.stderr)
    );
    let rlib_bytes = fs::read(&dep_rlib).expect("read libdep.rlib");
    assert!(
        bytes_contain(&rlib_bytes, b".wzir"),
        "expected .wzir section in lazy release rlib"
    );
    assert!(
        bytes_contain(&rlib_bytes, b"__wz_deferred_"),
        "expected __wz_deferred_ sentinel in lazy release rlib"
    );

    let extern_arg = format!("dep={}", dep_rlib.display());
    let app_out = run_rustc(
        &[
            app_rs.to_str().unwrap(),
            "--crate-name=app",
            "--crate-type=bin",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "--extern",
            &extern_arg,
            "-o",
            app_exe.to_str().unwrap(),
        ],
        &[("WHIZZLER_LTO", Some("auto"))],
    );
    assert!(
        app_out.status.success(),
        "app cross-crate LTO build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&app_out.stdout),
        String::from_utf8_lossy(&app_out.stderr)
    );

    let exe_bytes = fs::read(&app_exe).expect("read app.exe");
    let sections = pe_section_names(&exe_bytes);
    assert!(
        !sections.iter().any(|s| s == ".wzir"),
        "final PE64 must not retain discarded .wzir section, got {sections:?}"
    );
    assert!(
        !bytes_contain(&exe_bytes, b"WZ_DEAD_UPSTREAM_MARKER_987654"),
        "dead upstream string marker should be eliminated by cross-crate DCE"
    );

    let run = Command::new(&app_exe).output().expect("run app.exe");
    assert!(
        run.status.success(),
        "app.exe failed with {:?}\nstderr:\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    // dep_live(5) = (5 + 22) * 2 = 54; colliding_helper(1) = 1 + 200 = 201; ctor = 42.
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "res=54,201,42");
}

#[test]
fn opt_out_lazy_libs_zero_and_lto_zero_and_auto_with_eager_rlib() {
    let tmp = ScratchDir::create("opt_out");
    let dep_rs = tmp.write("dep.rs", DEP_SRC);
    let app_rs = tmp.write("app.rs", APP_SRC);
    let dep_rlib = tmp.path("libdep.rlib");
    let exe_off = tmp.path("app_off.exe");
    let exe_auto = tmp.path("app_auto_eager.exe");

    let dep_out = run_rustc(
        &[
            dep_rs.to_str().unwrap(),
            "--crate-name=dep",
            "--crate-type=rlib",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "-o",
            dep_rlib.to_str().unwrap(),
        ],
        &[
            ("WHIZZLER_LTO", Some("auto")),
            ("WHIZZLER_LAZY_LIBS", Some("0")),
        ],
    );
    assert!(
        dep_out.status.success(),
        "eager dep rlib build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&dep_out.stdout),
        String::from_utf8_lossy(&dep_out.stderr)
    );
    let rlib_bytes = fs::read(&dep_rlib).expect("read eager libdep.rlib");
    assert!(
        !bytes_contain(&rlib_bytes, b"__wz_deferred_"),
        "WHIZZLER_LAZY_LIBS=0 rlib must emit native code, not lazy stubs"
    );

    let extern_arg = format!("dep={}", dep_rlib.display());
    let off_out = run_rustc(
        &[
            app_rs.to_str().unwrap(),
            "--crate-name=app_off",
            "--crate-type=bin",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "--extern",
            &extern_arg,
            "-o",
            exe_off.to_str().unwrap(),
        ],
        &[
            ("WHIZZLER_LTO", Some("0")),
            ("WHIZZLER_LAZY_LIBS", Some("0")),
        ],
    );
    assert!(
        off_out.status.success(),
        "WHIZZLER_LTO=0 build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&off_out.stdout),
        String::from_utf8_lossy(&off_out.stderr)
    );
    let run_off = Command::new(&exe_off).output().expect("run app_off.exe");
    assert!(run_off.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run_off.stdout).trim(),
        "res=54,201,42"
    );

    let auto_out = run_rustc(
        &[
            app_rs.to_str().unwrap(),
            "--crate-name=app_auto_eager",
            "--crate-type=bin",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "--extern",
            &extern_arg,
            "-o",
            exe_auto.to_str().unwrap(),
        ],
        &[
            ("WHIZZLER_LTO", Some("auto")),
            ("WHIZZLER_LAZY_LIBS", Some("0")),
        ],
    );
    assert!(
        auto_out.status.success(),
        "WHIZZLER_LTO=auto with eager rlib failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&auto_out.stdout),
        String::from_utf8_lossy(&auto_out.stderr)
    );
    let run_auto = Command::new(&exe_auto)
        .output()
        .expect("run app_auto_eager.exe");
    assert!(run_auto.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run_auto.stdout).trim(),
        "res=54,201,42"
    );
}

#[test]
fn debug_dev_lazy_materializes_reachable_upstream_code() {
    let tmp = ScratchDir::create("dev_lazy");
    let dep_rs = tmp.path("dep.rs");
    let dep_rlib = tmp.path("libdep.rlib");
    let app_rs = tmp.path("app.rs");
    let app_exe = tmp.path("app_dbg.exe");
    fs::write(&dep_rs, DEP_SRC).expect("write dep.rs");
    fs::write(&app_rs, APP_SRC).expect("write app.rs");

    let dep_out = run_rustc(
        &[
            dep_rs.to_str().unwrap(),
            "--crate-name=dep",
            "--crate-type=rlib",
            "-C",
            "opt-level=0",
            "-C",
            "panic=abort",
            "-o",
            dep_rlib.to_str().unwrap(),
        ],
        &[("WHIZZLER_DEV_LAZY", Some("1"))],
    );
    assert!(
        dep_out.status.success(),
        "debug lazy dep build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&dep_out.stdout),
        String::from_utf8_lossy(&dep_out.stderr)
    );
    let rlib_bytes = fs::read(&dep_rlib).expect("read debug lazy libdep.rlib");
    assert!(
        bytes_contain(&rlib_bytes, b"__wz_deferred_"),
        "expected __wz_deferred_ sentinel in WHIZZLER_DEV_LAZY=1 rlib"
    );

    let extern_arg = format!("dep={}", dep_rlib.display());
    let app_out = run_rustc(
        &[
            app_rs.to_str().unwrap(),
            "--crate-name=app_dbg",
            "--crate-type=bin",
            "-C",
            "opt-level=0",
            "-C",
            "panic=abort",
            "--extern",
            &extern_arg,
            "-o",
            app_exe.to_str().unwrap(),
        ],
        &[("WHIZZLER_DEV_LAZY", Some("1"))],
    );
    assert!(
        app_out.status.success(),
        "debug lazy app build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&app_out.stdout),
        String::from_utf8_lossy(&app_out.stderr)
    );
    let run = Command::new(&app_exe).output().expect("run app_dbg.exe");
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "res=54,201,42");
}

fn pe_rva_to_offset(pe: &[u8], rva: u32) -> Option<usize> {
    let pe_off = u32::from_le_bytes(pe.get(0x3c..0x40)?.try_into().ok()?) as usize;
    let num_sections = u16::from_le_bytes(pe.get(pe_off + 6..pe_off + 8)?.try_into().ok()?) as usize;
    let opt_hdr_size =
        u16::from_le_bytes(pe.get(pe_off + 20..pe_off + 22)?.try_into().ok()?) as usize;
    let sec_start = pe_off + 24 + opt_hdr_size;
    for i in 0..num_sections {
        let off = sec_start + i * 40;
        let virt_size = u32::from_le_bytes(pe.get(off + 8..off + 12)?.try_into().ok()?);
        let virt_addr = u32::from_le_bytes(pe.get(off + 12..off + 16)?.try_into().ok()?);
        let raw_size = u32::from_le_bytes(pe.get(off + 16..off + 20)?.try_into().ok()?);
        let raw_ptr = u32::from_le_bytes(pe.get(off + 20..off + 24)?.try_into().ok()?);
        let span = virt_size.max(raw_size);
        if rva >= virt_addr && rva < virt_addr.saturating_add(span) {
            return Some(raw_ptr as usize + (rva - virt_addr) as usize);
        }
    }
    None
}

fn pe_exported_names(pe: &[u8]) -> Vec<String> {
    if pe.len() < 0x40 || &pe[0..2] != b"MZ" {
        return Vec::new();
    }
    let pe_off = u32::from_le_bytes(pe[0x3c..0x40].try_into().unwrap()) as usize;
    if pe_off + 24 + 120 > pe.len() || &pe[pe_off..pe_off + 4] != b"PE\0\0" {
        return Vec::new();
    }
    // PE32+ (magic 0x20b): data directory 0 (export table) sits at opt_hdr + 112.
    let opt = pe_off + 24;
    let magic = u16::from_le_bytes(pe[opt..opt + 2].try_into().unwrap());
    if magic != 0x20b {
        return Vec::new();
    }
    let exp_rva = u32::from_le_bytes(pe[opt + 112..opt + 116].try_into().unwrap());
    if exp_rva == 0 {
        return Vec::new();
    }
    let Some(exp_off) = pe_rva_to_offset(pe, exp_rva) else {
        return Vec::new();
    };
    if exp_off + 40 > pe.len() {
        return Vec::new();
    }
    let num_names = u32::from_le_bytes(pe[exp_off + 24..exp_off + 28].try_into().unwrap()) as usize;
    let names_rva = u32::from_le_bytes(pe[exp_off + 32..exp_off + 36].try_into().unwrap());
    let Some(names_off) = pe_rva_to_offset(pe, names_rva) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(num_names);
    for i in 0..num_names {
        let entry = names_off + i * 4;
        if entry + 4 > pe.len() {
            break;
        }
        let name_rva = u32::from_le_bytes(pe[entry..entry + 4].try_into().unwrap());
        if let Some(name_off) = pe_rva_to_offset(pe, name_rva)
            && let Some(nul) = pe[name_off..].iter().position(|&b| b == 0)
        {
            out.push(String::from_utf8_lossy(&pe[name_off..name_off + nul]).into_owned());
        }
    }
    out
}

#[test]
fn cdylib_reexports_no_mangle_fn_from_lazy_rlib() {
    let tmp = ScratchDir::create("cdylib_reexport");
    let dep_rs = tmp.write(
        "dep.rs",
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn wz_reexported_add(a: i64, b: i64) -> i64 {
    a + b + 100
}
"#,
    );
    let lib_rs = tmp.write(
        "reexport.rs",
        r#"
pub use dep::wz_reexported_add;
"#,
    );
    let caller_rs = tmp.write(
        "caller.rs",
        r#"
unsafe extern "C" {
    fn wz_reexported_add(a: i64, b: i64) -> i64;
}
fn main() {
    let v = unsafe { wz_reexported_add(10, 32) };
    println!("cdylib={v}");
}
"#,
    );
    let dep_rlib = tmp.path("libdep.rlib");
    let dll_path = tmp.path("reexport.dll");
    let caller_exe = tmp.path("caller.exe");

    let dep_out = run_rustc(
        &[
            dep_rs.to_str().unwrap(),
            "--crate-name=dep",
            "--crate-type=rlib",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "-o",
            dep_rlib.to_str().unwrap(),
        ],
        &[("WHIZZLER_LTO", Some("auto"))],
    );
    assert!(
        dep_out.status.success(),
        "lazy dep rlib failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&dep_out.stdout),
        String::from_utf8_lossy(&dep_out.stderr)
    );
    assert!(
        bytes_contain(&fs::read(&dep_rlib).unwrap(), b"__wz_deferred_"),
        "expected lazy stub in libdep.rlib"
    );

    let extern_arg = format!("dep={}", dep_rlib.display());
    let dll_out = run_rustc(
        &[
            lib_rs.to_str().unwrap(),
            "--crate-name=reexport",
            "--crate-type=cdylib",
            "-C",
            "opt-level=2",
            "-C",
            "panic=abort",
            "--extern",
            &extern_arg,
            "-o",
            dll_path.to_str().unwrap(),
        ],
        &[("WHIZZLER_LTO", Some("auto"))],
    );
    assert!(
        dll_out.status.success(),
        "cdylib build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&dll_out.stdout),
        String::from_utf8_lossy(&dll_out.stderr)
    );

    let dll_bytes = fs::read(&dll_path).expect("read reexport.dll");
    let exports = pe_exported_names(&dll_bytes);
    assert!(
        exports.iter().any(|name| name == "wz_reexported_add"),
        "cdylib must export upstream no_mangle fn from lazy rlib, got {exports:?}"
    );

    let link_dir = format!("-Lnative={}", tmp.root.display());
    let caller_out = run_rustc(
        &[
            caller_rs.to_str().unwrap(),
            "--crate-name=caller",
            "--crate-type=bin",
            "-C",
            "opt-level=0",
            "-C",
            "panic=abort",
            &link_dir,
            "-l",
            "reexport.dll",
            "-o",
            caller_exe.to_str().unwrap(),
        ],
        &[("WHIZZLER_LTO", Some("0"))],
    );
    assert!(
        caller_out.status.success(),
        "caller link failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&caller_out.stdout),
        String::from_utf8_lossy(&caller_out.stderr)
    );
    let run = Command::new(&caller_exe).output().expect("run caller.exe");
    assert!(
        run.status.success(),
        "caller.exe failed:\nstderr:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "cdylib=142");
}
