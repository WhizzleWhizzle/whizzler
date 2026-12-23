//! Regression tests for the `wz-mir` backend seam (audit defects 1, 2, 7, 8, 13):
//!
//! - Defect 1: bin crates get the C `main` entry wrapper calling the Rust entry
//!   through `lang_start` (checked in IR and *executed* in `wz_ir::Interpreter`).
//! - Defect 2: the default emitter fails closed (no machine backend => rustc fails
//!   with a clear diagnostic); the IR-only emitter is opt-in and never links
//!   runnable artifacts.
//! - Defect 7: `WzCodegenBackend::with_pipeline` is honoured by `codegen`, and the
//!   emitter receives the real session options (`-C relocation-model`, `-g`).
//! - Defect 8: `-C instrument-coverage` is a hard error; `-g` lowering records a
//!   per-instruction source-location / debug-variable side table for the emitter.
//! - Defect 13: malformed `WHIZZLER_*` configuration is rejected by `init()`.

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_driver;
extern crate rustc_interface;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rustc_driver::Callbacks;
use rustc_interface::interface;
use wz_ir::{
    InterpConfig, InterpOutcome, InterpStatus, InterpValue, Interpreter, Module, Pointer,
    decode_module, print_module, verify_module,
};
use wz_target::TargetSpec;

use rustc_codegen_whizzler_v2::cx::WzModule;
use rustc_codegen_whizzler_v2::debuginfo::{DebugUnitInfo, DebugVarLocation};
use rustc_codegen_whizzler_v2::driver::{
    CodegenEmitter, EmitOptions, NoopOptimizer, WzCodegenBackend, WzIrObjectEmitter,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);
const IR_ONLY_ENV: (&str, &str) = ("WHIZZLER_V2_EMITTER", "ir-only");

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_mir_seam_{tag}_{}_{n}", std::process::id()));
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
    assert!(fallback.is_file(), "could not locate {filename}");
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

fn nightly_sysroot() -> String {
    let out = Command::new(nightly_rustc_path())
        .args(["--print", "sysroot"])
        .output()
        .expect("run rustc --print sysroot");
    assert!(out.status.success(), "rustc --print sysroot failed");
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// Runs the real `rustc` with the backend dylib on `src` in a fresh directory.
fn run_rustc(
    tmp: &Path,
    crate_name: &str,
    src: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> Output {
    let src_path = tmp.join(format!("{crate_name}.rs"));
    fs::write(&src_path, src).expect("write test source");
    let mut cmd = Command::new(nightly_rustc_path());
    cmd.arg(format!(
        "-Zcodegen-backend={}",
        backend_dylib_path().display()
    ))
    .arg(format!("--crate-name={crate_name}"))
    .arg("--edition=2024")
    .args(args)
    .arg(&src_path)
    .current_dir(tmp)
    .env_remove(IR_ONLY_ENV.0);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn rustc")
}

fn read_single_dumped_module(ir_dir: &Path) -> Module {
    let mut bins: Vec<PathBuf> = fs::read_dir(ir_dir)
        .expect("read ir dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        // Regular CGUs only (bin crates also dump the allocator shim module).
        .filter(|p| {
            let name = p.to_string_lossy();
            name.ends_with(".wzir.bin") && name.contains("-cgu.")
        })
        .collect();
    bins.sort();
    assert_eq!(
        bins.len(),
        1,
        "expected exactly one regular CGU dump: {bins:?}"
    );
    let module = decode_module(&fs::read(&bins[0]).unwrap()).expect("decode dumped WZIR");
    if let Err(errs) = verify_module(&module) {
        panic!("verify_module failed: {errs:#?}\n{}", print_module(&module));
    }
    module
}

// ---------------------------------------------------------------------------
// Defect 2: fail-closed default emitter & opt-in IR-only mode
// ---------------------------------------------------------------------------

/// The default emitter selects the native machine backend (`wz-arm64` or `wz-x86_64`)
/// on every supported target (macOS, Linux, and Windows MSVC for AArch64 and x86-64)
/// and fails closed on every other target. Per-target selection and the fail-closed
/// diagnostic are also unit-tested in `driver.rs`.
#[test]
fn default_emitter_fails_closed_without_machine_backend() {
    let tmp = TempDirGuard(unique_temp_dir("default_fails"));
    let out = run_rustc(
        &tmp.0,
        "no_backend",
        "pub fn add(a: u32, b: u32) -> u32 { a + b }\n",
        &["--crate-type=lib"],
        &[],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    if cfg!(any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"),
        all(target_arch = "x86_64", any(target_os = "linux", target_os = "macos")),
        all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    )) {
        assert!(
            out.status.success(),
            "host target defaults to a native v2 machine backend:\n{stderr}"
        );
        assert!(tmp.0.join("libno_backend.rlib").exists());
        return;
    }
    assert!(
        !out.status.success(),
        "rustc must fail without a machine backend"
    );
    assert!(
        stderr.contains("no machine-code backend registered for"),
        "missing clear no-backend diagnostic:\n{stderr}"
    );
    assert!(stderr.contains("WHIZZLER_V2_EMITTER=ir-only"), "{stderr}");
    assert!(
        !tmp.0.join("libno_backend.rlib").exists(),
        "no artifact may be produced on failure"
    );
}

/// Names of the object files (`*.o`) directly inside `dir`.
fn object_files_in(dir: &Path) -> Vec<String> {
    fs::read_dir(dir)
        .expect("read output dir")
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".o"))
        .collect()
}

#[test]
fn ir_only_emitter_refuses_to_link_runnable_artifacts() {
    let tmp = TempDirGuard(unique_temp_dir("ir_only_link"));
    let out = run_rustc(
        &tmp.0,
        "ir_only_bin",
        "fn main() { println!(\"hi\"); }\n",
        &["--crate-type=bin"],
        &[IR_ONLY_ENV],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "IR-only mode must not link executables"
    );
    assert!(
        stderr.contains("refusing to link") && stderr.contains("Executable"),
        "{stderr}"
    );
    // The refused link must not leave its skeleton `*.rcgu.o` objects behind.
    let leftover = object_files_in(&tmp.0);
    assert!(
        leftover.is_empty(),
        "refused link left intermediate objects: {leftover:?}"
    );

    // With `-C save-temps` the intermediates are kept (as `link_binary` would), which
    // also proves the refused compile really did produce objects to clean up above.
    let keep = tmp.0.join("save_temps");
    fs::create_dir_all(&keep).expect("create save-temps dir");
    let out = run_rustc(
        &keep,
        "ir_only_bin",
        "fn main() { println!(\"hi\"); }\n",
        &["--crate-type=bin", "-C", "save-temps"],
        &[IR_ONLY_ENV],
    );
    assert!(
        !out.status.success(),
        "IR-only mode must not link executables"
    );
    assert!(
        object_files_in(&keep)
            .iter()
            .any(|n| n.ends_with(".rcgu.o")),
        "-C save-temps must keep the intermediate objects"
    );

    // `rlib` output stays permitted (used by the IR-level test suites).
    let out = run_rustc(
        &tmp.0,
        "ir_only_lib",
        "pub fn add(a: u32, b: u32) -> u32 { a + b }\n",
        &["--crate-type=lib"],
        &[IR_ONLY_ENV],
    );
    assert!(
        out.status.success(),
        "rlib in IR-only mode failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(tmp.0.join("libir_only_lib.rlib").is_file());
}

#[test]
fn malformed_whizzler_env_is_rejected_by_init() {
    let tmp = TempDirGuard(unique_temp_dir("bad_env"));
    for (k, v, needle) in [
        (
            "WHIZZLER_V2_EMITTER",
            "riscv64",
            "invalid WHIZZLER_V2_EMITTER value",
        ),
        (
            "WHIZZLER_FAST_DEPS",
            "sometimes",
            "invalid WHIZZLER_FAST_DEPS value",
        ),
        (
            "WHIZZLER_RMETA_CACHE_MB",
            "lots",
            "invalid WHIZZLER_RMETA_CACHE_MB value",
        ),
    ] {
        let out = run_rustc(
            &tmp.0,
            "bad_env",
            "pub fn f() {}\n",
            &["--crate-type=lib"],
            &[IR_ONLY_ENV, (k, v)],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{k}={v} must be rejected");
        assert!(stderr.contains(needle), "{k}={v}: {stderr}");
    }
}

// ---------------------------------------------------------------------------
// Defect 8: coverage is a hard error
// ---------------------------------------------------------------------------

#[test]
fn instrument_coverage_is_a_hard_error() {
    let tmp = TempDirGuard(unique_temp_dir("coverage"));
    let out = run_rustc(
        &tmp.0,
        "cov",
        "pub fn f(x: u32) -> u32 { if x > 3 { x } else { 0 } }\n",
        &["--crate-type=lib", "-Cinstrument-coverage"],
        &[IR_ONLY_ENV],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "-C instrument-coverage must fail closed"
    );
    assert!(
        stderr.contains("`-C instrument-coverage` is not implemented"),
        "{stderr}"
    );
    assert!(!tmp.0.join("libcov.rlib").exists());
}

// ---------------------------------------------------------------------------
// Defect 1: C `main` entry wrapper
// ---------------------------------------------------------------------------

#[test]
fn std_bin_ir_contains_c_main_calling_lang_start() {
    let tmp = TempDirGuard(unique_temp_dir("std_main"));
    let ir_dir = tmp.0.join("ir");
    let ir_dir_s = ir_dir.to_string_lossy().into_owned();
    let out = run_rustc(
        &tmp.0,
        "hello_main",
        "fn main() {\n    println!(\"hello, world\");\n}\n",
        &["--crate-type=bin", "-Ccodegen-units=1", "--emit=obj"],
        &[IR_ONLY_ENV, ("WZ_MIR_DUMP_IR_DIR", &ir_dir_s)],
    );
    assert!(
        out.status.success(),
        "rustc --emit=obj failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let module = read_single_dumped_module(&ir_dir);
    let printed = print_module(&module);
    let main = module
        .functions
        .iter()
        .find(|f| f.name == "main")
        .unwrap_or_else(|| panic!("C `main` entry wrapper missing:\n{printed}"));
    assert_eq!(
        main.sig.params.len(),
        2,
        "`main(argc, argv)` expected on this target"
    );
    let main_text: String = printed
        .lines()
        .skip_while(|l| !l.starts_with("func @main("))
        .take_while(|l| *l != "}")
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        main_text.contains("lang_start") && main_text.contains("call @"),
        "`main` must call `std::rt::lang_start`:\n{main_text}"
    );
    assert!(
        main_text.contains("hello_main4main"),
        "`main` must pass the Rust entry function to `lang_start`:\n{main_text}"
    );
}

#[test]
fn no_std_bin_entry_wrapper_executes_rust_main_in_interpreter() {
    let src = r#"
#![no_std]
#![feature(lang_items)]
#![allow(internal_features)]

use core::sync::atomic::{AtomicU32, Ordering};

static RUST_MAIN_RAN: AtomicU32 = AtomicU32::new(0);

#[lang = "start"]
fn lang_start<T: 'static>(
    main: fn() -> T,
    argc: isize,
    _argv: *const *const u8,
    _sigpipe: u8,
) -> isize {
    let _ = main();
    (RUST_MAIN_RAN.load(Ordering::SeqCst) as isize) * 100 + argc
}

fn main() {
    RUST_MAIN_RAN.store(7, Ordering::SeqCst);
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
"#;
    let tmp = TempDirGuard(unique_temp_dir("nostd_main"));
    let ir_dir = tmp.0.join("ir");
    let ir_dir_s = ir_dir.to_string_lossy().into_owned();
    let out = run_rustc(
        &tmp.0,
        "nostd_main",
        src,
        &[
            "--crate-type=bin",
            "-Ccodegen-units=1",
            "-Cpanic=abort",
            "--emit=obj",
        ],
        &[IR_ONLY_ENV, ("WZ_MIR_DUMP_IR_DIR", &ir_dir_s)],
    );
    assert!(
        out.status.success(),
        "rustc failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let module = read_single_dumped_module(&ir_dir);
    let main = module
        .functions
        .iter()
        .find(|f| f.name == "main")
        .unwrap_or_else(|| panic!("C `main` missing:\n{}", print_module(&module)));

    // C `main(3, NULL)` -> `lang_start(rust_main, 3, NULL, sigpipe)` -> Rust `main()`.
    let mut interp = Interpreter::new(&module, InterpConfig::default());
    let outcome = interp.run(
        main.id,
        &[InterpValue::int(3, 32), InterpValue::Ptr(Pointer::NULL)],
    );
    match outcome {
        Ok(InterpOutcome {
            status: InterpStatus::Returned(vals),
            ..
        }) => {
            assert_eq!(vals.len(), 1);
            assert_eq!(vals[0].as_i64(), Some(703), "Rust main must run: {vals:?}");
        }
        other => panic!("C main failed: {other:?}\n{}", print_module(&module)),
    }
}

// ---------------------------------------------------------------------------
// Defects 7 & 8: per-backend pipeline, real session options, debuginfo side table
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Captured {
    opts: EmitOptions,
    reloc_model: Option<String>,
    debuginfo_setting: Option<String>,
    ir: Module,
    debug: DebugUnitInfo,
}

#[derive(Default)]
struct CaptureEmitter {
    seen: Mutex<Vec<Captured>>,
    line_tables_only: bool,
}

impl CodegenEmitter for CaptureEmitter {
    fn name(&self) -> &'static str {
        if self.line_tables_only {
            "capture-line-tables-only-emitter"
        } else {
            "capture-test-emitter"
        }
    }

    fn produces_executable_code(&self) -> bool {
        false
    }

    fn consumes_debug_vars(&self) -> bool {
        !self.line_tables_only
    }

    fn emit_object(
        &self,
        module: &Module,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        WzIrObjectEmitter.emit_object(module, target, opts)
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.seen.lock().unwrap().push(Captured {
            opts: *opts,
            reloc_model: module
                .target_machine
                .as_ref()
                .map(|tm| tm.settings.reloc_model.clone()),
            debuginfo_setting: module
                .target_machine
                .as_ref()
                .map(|tm| tm.settings.debuginfo.clone()),
            ir: module.ir.clone(),
            debug: module.debug.clone(),
        });
        WzIrObjectEmitter.emit_wz_object(module, target, opts)
    }
}

struct PipelineCallbacks {
    emitter: Arc<CaptureEmitter>,
}

impl Callbacks for PipelineCallbacks {
    fn config(&mut self, config: &mut interface::Config) {
        let emitter = Arc::clone(&self.emitter);
        config.make_codegen_backend = Some(Box::new(move |_sess| {
            Box::new(WzCodegenBackend::with_pipeline(
                Arc::new(NoopOptimizer),
                emitter,
            ))
        }));
    }
}

const DBG_SRC: &str = "#[unsafe(no_mangle)]
pub extern \"C\" fn dbg_target(a: i64, b: i64) -> i64 {
    let sum = a.wrapping_add(b);
    let doubled = sum.wrapping_mul(2);
    doubled.wrapping_sub(a)
}
";

fn compile_in_process_with_emitter(
    tmp: &Path,
    extra: &[&str],
    line_tables_only: bool,
) -> Vec<Captured> {
    let src_path = tmp.join("dbg_probe.rs");
    fs::write(&src_path, DBG_SRC).unwrap();
    let mut args: Vec<String> = vec![
        "rustc".into(),
        "--crate-type=lib".into(),
        "--crate-name=dbg_probe".into(),
        "--edition=2024".into(),
        "-Ccodegen-units=1".into(),
        "--sysroot".into(),
        nightly_sysroot(),
        "--out-dir".into(),
        tmp.to_string_lossy().into_owned(),
    ];
    args.extend(extra.iter().map(|s| (*s).to_owned()));
    args.push(src_path.to_string_lossy().into_owned());

    let emitter = Arc::new(CaptureEmitter {
        seen: Mutex::new(Vec::new()),
        line_tables_only,
    });
    let mut cb = PipelineCallbacks {
        emitter: Arc::clone(&emitter),
    };
    let status = rustc_driver::catch_with_exit_code(|| {
        rustc_driver::compiler_entrypoint(&args, &mut cb);
    });
    assert_eq!(
        status,
        std::process::ExitCode::SUCCESS,
        "in-process rustc failed"
    );
    let seen = emitter.seen.lock().unwrap().clone();
    assert!(
        !seen.is_empty(),
        "the backend's own `with_pipeline` emitter was never invoked"
    );
    seen
}

fn compile_in_process(tmp: &Path, extra: &[&str]) -> Vec<Captured> {
    compile_in_process_with_emitter(tmp, extra, false)
}

#[test]
fn with_pipeline_receives_session_options_and_debug_side_table() {
    // Both compilations run in one test so in-process rustc sessions never overlap.
    let tmp = TempDirGuard(unique_temp_dir("pipeline_dbg"));

    // (a) `-g -C relocation-model=static`.
    let seen = compile_in_process(&tmp.0, &["-g", "-Crelocation-model=static"]);
    let cap = seen
        .iter()
        .find(|c| c.ir.functions.iter().any(|f| f.name == "dbg_target"))
        .expect("CGU containing dbg_target");
    assert!(cap.opts.emit_debug, "-g must set EmitOptions::emit_debug");
    assert!(
        !cap.opts.pic,
        "-C relocation-model=static must clear EmitOptions::pic"
    );
    assert_eq!(cap.reloc_model.as_deref(), Some("static"));
    assert_eq!(cap.debuginfo_setting.as_deref(), Some("Full"));

    let func = cap
        .ir
        .functions
        .iter()
        .find(|f| f.name == "dbg_target")
        .unwrap();
    let dbg = &cap.debug;
    assert!(!dbg.ir_anchors_invalidated);

    // Per-instruction line table: every location lies inside the function body
    // (source lines 2..=6) and both `let` statements are covered.
    let table = dbg.line_table_for(func.id);
    assert!(!table.is_empty(), "no per-instruction locations recorded");
    let lines: Vec<u32> = table.iter().map(|(_, l)| l.line).collect();
    assert!(lines.iter().all(|l| (2..=6).contains(l)), "lines {lines:?}");
    for want in [3, 4, 5] {
        assert!(lines.contains(&want), "line {want} missing from {lines:?}");
    }
    for (inst, loc) in &table {
        assert!(inst.index() < func.insts.len(), "dangling InstId {inst:?}");
        let file = &dbg.files[loc.file_id as usize].path;
        assert!(file.ends_with("dbg_probe.rs"), "unexpected file {file}");
        assert!(loc.col >= 1);
    }

    // Debug variables: name, type, size, argument numbering.
    for (name, is_arg, arg_index) in [
        ("a", true, 1),
        ("b", true, 2),
        ("sum", false, 0),
        ("doubled", false, 0),
    ] {
        let var = dbg
            .vars
            .iter()
            .find(|v| v.name == name)
            .unwrap_or_else(|| panic!("debug var `{name}` missing: {:?}", dbg.vars));
        assert_eq!(var.type_name, "i64", "type of `{name}`");
        assert_eq!((var.type_size, var.type_align), (8, 8));
        assert_eq!((var.is_arg, var.arg_index), (is_arg, arg_index), "`{name}`");
        let bindings: Vec<_> = dbg
            .bindings_for(func.id)
            .filter(|b| b.var == var.id)
            .collect();
        assert!(!bindings.is_empty(), "no binding recorded for `{name}`");
        assert!(
            bindings
                .iter()
                .any(|b| !matches!(b.location, DebugVarLocation::Unavailable)),
            "`{name}` has no IR location: {bindings:?}"
        );
        for b in bindings {
            if let DebugVarLocation::Slot(slot) = b.location {
                assert!(slot.index() < func.slots.len());
            }
            assert!(dbg.loc(b.loc).is_some());
        }
    }

    // (b) Defaults: no `-g`, default (PIC) relocation model on this target.
    let seen = compile_in_process(&tmp.0, &[]);
    let cap = seen
        .iter()
        .find(|c| c.ir.functions.iter().any(|f| f.name == "dbg_target"))
        .unwrap();
    assert!(!cap.opts.emit_debug);
    assert!(cap.opts.pic);
    assert_eq!(cap.debuginfo_setting.as_deref(), Some("None"));
    assert!(cap.debug.inst_locs.is_empty() && cap.debug.vars.is_empty());

    // (c) Line-tables-only emitter with `-g`: skips var/scope/binding/vtable metadata
    //     while preserving full per-instruction line tables.
    let seen = compile_in_process_with_emitter(&tmp.0, &["-g"], true);
    let cap = seen
        .iter()
        .find(|c| c.ir.functions.iter().any(|f| f.name == "dbg_target"))
        .unwrap();
    let func = cap
        .ir
        .functions
        .iter()
        .find(|f| f.name == "dbg_target")
        .unwrap();
    assert!(cap.opts.emit_debug);
    assert!(cap.debug.line_tables_only);
    assert!(
        cap.debug.vars.is_empty(),
        "line-tables-only mode must skip DebugVarRecord creation: {:?}",
        cap.debug.vars
    );
    assert!(cap.debug.var_bindings.is_empty());
    assert!(cap.debug.scopes.is_empty());
    assert!(cap.debug.vtable_debug_names.is_empty());
    let table = cap.debug.line_table_for(func.id);
    assert!(!table.is_empty(), "line tables must still be populated");
    let lines: Vec<u32> = table.iter().map(|(_, l)| l.line).collect();
    for want in [3, 4, 5] {
        assert!(lines.contains(&want), "line {want} missing from {lines:?}");
    }
    assert!(
        !func
            .insts
            .iter()
            .any(|i| i.op == wz_ir::Opcode::Memset),
        "O0 lowering must not emit unconditional stack-slot zero-init Memset"
    );
}
