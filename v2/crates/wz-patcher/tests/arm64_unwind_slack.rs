#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use wz_patcher::PatchOutcome;
use wz_patcher::arm64_macho::{
    MachoArm64PatchOptions, has_driver_unwind_records, patch_macho_arm64_with_options,
    prepare_patchable_base,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wz-arm64-unwind-slack-{tag}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn rustc_bin() -> String {
    std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into())
}

fn run_ok(cmd: &mut Command) -> String {
    let out = cmd.output().expect("spawn command");
    assert!(
        out.status.success(),
        "command failed ({:?}): {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        cmd,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn compile_helper_obj(src: &Path, obj: &Path) {
    run_ok(
        Command::new(rustc_bin())
            .args([
                "--edition=2021",
                "--crate-type=lib",
                "--crate-name=wz_uw_helper",
                "--emit=obj",
                "-C",
                "codegen-units=1",
                "-C",
                "opt-level=0",
                "-C",
                "panic=unwind",
            ])
            .arg("-o")
            .arg(obj)
            .arg(src),
    );
}

const MAIN_RS: &str = r#"
use std::io::Write;

extern "Rust" {
    fn run_work(x: i32) -> i32;
}

#[no_mangle]
#[inline(never)]
pub fn wz_test_log(ptr: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(bytes);
    let _ = out.flush();
}

#[no_mangle]
#[inline(never)]
pub fn wz_test_panic() -> ! {
    panic!("arm64-unwind-slack-boom");
}

fn main() {
    let caught = std::panic::catch_unwind(|| unsafe { run_work(-7) });
    println!("CAUGHT:{}", caught.is_err());
    let ok = unsafe { run_work(20) };
    println!("OK:{ok}");
}
"#;

const HELPER_V1_RS: &str = r#"
extern "Rust" {
    fn wz_test_log(ptr: *const u8, len: usize);
    fn wz_test_panic() -> !;
}
struct Guard(*const u8, usize);
impl Drop for Guard {
    #[inline(never)]
    fn drop(&mut self) {
        unsafe { wz_test_log(self.0, self.1); }
    }
}
#[no_mangle]
#[inline(never)]
pub fn run_work(x: i32) -> i32 {
    let _g1 = Guard(b"DROP:G1\n" as *const u8, 8);
    unsafe { wz_test_log(b"BODY:V1\n" as *const u8, 8); }
    if x < 0 {
        unsafe { wz_test_panic(); }
    }
    x.wrapping_add(1)
}
"#;

// V2 grows significantly in code size AND adds a second `Drop` guard (changing both function
// slot size and LSDA landing pads), forcing relocation into `__WHIZZLER_P` unwind slack.
const HELPER_V2_RS: &str = r#"
extern "Rust" {
    fn wz_test_log(ptr: *const u8, len: usize);
    fn wz_test_panic() -> !;
}
struct Guard(*const u8, usize);
impl Drop for Guard {
    #[inline(never)]
    fn drop(&mut self) {
        unsafe { wz_test_log(self.0, self.1); }
    }
}
#[no_mangle]
#[inline(never)]
pub fn run_work(x: i32) -> i32 {
    let _g1 = Guard(b"DROP:G1\n" as *const u8, 8);
    let mut acc = x.wrapping_mul(3).wrapping_add(5);
    acc = acc.wrapping_mul(7).wrapping_add(11);
    acc = acc.wrapping_sub(acc >> 1);
    let _g2 = Guard(b"DROP:G2\n" as *const u8, 8);
    let _g3 = Guard(b"DROP:G3\n" as *const u8, 8);
    unsafe { wz_test_log(b"BODY:V2\n" as *const u8, 8); }
    if x < 0 {
        unsafe { wz_test_panic(); }
    }
    acc.wrapping_add(x)
}
#[export_name = "_ZN6my_pkg8mangled17h0123456789abcdefE"]
#[inline(never)]
pub fn mangled_rust_root(x: i32) -> i32 {
    let _g = Guard(b"DROP:G1\n" as *const u8, 8);
    x.wrapping_add(42)
}
"#;

#[test]
fn arm64_macho_growing_unwind_body_with_drop_and_catch_unwind_patches_and_executes() {
    let dir = temp_dir("grow-drop");
    let main_rs = dir.join("main.rs");
    let helper_v1_rs = dir.join("helper_v1.rs");
    let helper_v2_rs = dir.join("helper_v2.rs");
    let helper_v1_o = dir.join("helper_v1.o");
    let helper_v2_o = dir.join("helper_v2.o");
    let exe_bin = dir.join("app_bin");

    fs::write(&main_rs, MAIN_RS).unwrap();
    fs::write(&helper_v1_rs, HELPER_V1_RS).unwrap();
    fs::write(&helper_v2_rs, HELPER_V2_RS).unwrap();

    compile_helper_obj(&helper_v1_rs, &helper_v1_o);
    run_ok(
        Command::new(rustc_bin())
            .args([
                "--edition=2021",
                "--crate-type=bin",
                "--crate-name=wz_uw_app",
                "-C",
                "opt-level=0",
                "-C",
                "panic=unwind",
                "-C",
                "link-arg=-Wl,-headerpad,0x400",
            ])
            .arg("-C")
            .arg(format!("link-arg={}", helper_v1_o.display()))
            .arg("-o")
            .arg(&exe_bin)
            .arg(&main_rs),
    );

    // Prepare patchable base with `__WHIZZLER_P` / `__WHIZZLER_D` slack + ad-hoc code signature.
    let prepared_bin = dir.join("app_prepared");
    prepare_patchable_base(&exe_bin, &prepared_bin).expect("prepare_patchable_base");

    let out_v1 = run_ok(&mut Command::new(&prepared_bin));
    assert!(out_v1.contains("BODY:V1\n"), "v1 stdout:\n{out_v1}");
    assert!(out_v1.contains("DROP:G1\n"), "v1 stdout:\n{out_v1}");
    assert!(out_v1.contains("CAUGHT:true\n"), "v1 stdout:\n{out_v1}");
    assert!(out_v1.contains("OK:21\n"), "v1 stdout:\n{out_v1}");

    // Compile growing V2 with extra Drop guards & new LSDA, then patch with `require_unwind: true`.
    compile_helper_obj(&helper_v2_rs, &helper_v2_o);
    // Verify multi-root early check matches BOTH unprefixed mangled Rust symbols (`_ZN...` -> Mach-O `__ZN...`)
    // and plain/prefixed C symbols, while rejecting empty/whitespace-only root lists.
    assert!(has_driver_unwind_records(
        &helper_v2_o,
        &["run_work", "_ZN6my_pkg8mangled17h0123456789abcdefE"],
    ));
    assert!(has_driver_unwind_records(&helper_v2_o, &["_run_work"]));
    assert!(!has_driver_unwind_records(&helper_v2_o, &[""]));
    assert!(!has_driver_unwind_records(&helper_v2_o, &[]));
    let outcome = patch_macho_arm64_with_options(
        &prepared_bin,
        &[helper_v2_o.as_path()],
        &["_run_work"],
        MachoArm64PatchOptions { require_unwind: true },
    )
    .expect("patch_macho_arm64_with_options");

    match outcome {
        PatchOutcome::Patched(report) => {
            assert!(
                report.functions_trampolined >= 1,
                "expected size-growing `run_work` to relocate into slack: {report:?}"
            );
        }
        PatchOutcome::Fallback(reason) => {
            panic!("expected PatchOutcome::Patched for growing ARM64 unwind body, got Fallback({reason})");
        }
    }

    // Execute patched binary on Apple Silicon: must neither SIGKILL nor SIGABRT, must run V2,
    // must catch the panic via `std::panic::catch_unwind`, and must invoke all 3 Drop guards!
    let out_v2 = run_ok(&mut Command::new(&prepared_bin));
    assert!(out_v2.contains("BODY:V2\n"), "v2 stdout:\n{out_v2}");
    assert!(out_v2.contains("DROP:G3\nDROP:G2\nDROP:G1\n"), "expected reverse Drop order during unwind:\n{out_v2}");
    assert!(out_v2.contains("CAUGHT:true\n"), "catch_unwind must catch panic after slack relocation:\n{out_v2}");

    let _ = fs::remove_dir_all(&dir);
}
