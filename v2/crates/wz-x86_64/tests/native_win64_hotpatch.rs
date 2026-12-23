//! Live Windows x86-64 hardware execution tests for PE32+ binary hot-patching:
//! `wz-x86_64` -> `wz-obj` PE/COFF `.obj` -> MSVC `link.exe` (`/MAP`, `/DYNAMICBASE`)
//! -> `wz-patcher::x86_64_pe` (both 5-byte `E9 rel32` and 14-byte wide ASLR-relocated
//! `FF 25 00 00 00 00 <u64>` trampolines) -> live execution on Windows!

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use wz_ir::{Linkage, Module, ModuleBuilder, Signature, TypeId, verify_module};
use wz_obj::{
    DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl,
    SymbolKind, Visibility as ObjVisibility, write_object,
};
use wz_patcher::PatchOutcome;
use wz_patcher::x86_64_pe::{
    PePatchOptions, patch_pe_amd64_with_options, prepare_patchable_pe_base,
};
use wz_target::{CallingConv, TargetSpec};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let n = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wz_x86_64_hotpatch_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

fn compile_coff(ir: &Module, patchable_min_prefix: usize) -> Vec<u8> {
    verify_module(ir).expect("IR must verify");
    let num_funcs = ir.func_index.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: num_funcs as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix,
    };
    let compiled = compile_module(ir, &ctx).expect("compile_module");

    let mut obj = ObjectModule::new(ir.target);
    for (idx, entry) in ir.func_index.iter().enumerate() {
        let id = ObjSymbolId(func_syms[idx].0);
        match *entry {
            wz_ir::FuncEntry::Extern(ei) => {
                let ext = &ir.extern_funcs[ei as usize];
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: ext.name.clone(),
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                });
            }
            wz_ir::FuncEntry::Defined(fi) => {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("compiled func");
                let linkage = match f.meta.linkage {
                    Linkage::Internal | Linkage::Private => ObjLinkage::Local,
                    _ => ObjLinkage::Global,
                };
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage,
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    bytes: cf.bytes.clone(),
                    align: cf.align,
                    relocs: cf.relocs.clone(),
                    unwind: Some(cf.unwind.clone()),
                    cold: false,
                    address_significant: true,
                    comdat: None,
                    section_override: None,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                });
            }
        }
    }
    for h in &compiled.helper_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(h.sym.0),
            name: h.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
    }
    write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object COFF")
}

/// Builds the base module:
/// - `helper(x: i32) -> i32 { x + 7 }`
/// - `compute(x: i32) -> i32 { helper(x) }` (non-leaf!)
/// - `main() -> i32 { compute(10) }` (returns 17)
fn build_base_module() -> Module {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let helper_id = mb.declare_function(
        "wz_hp_helper",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(helper_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let c7 = fb.const_int(TypeId::I32, 7);
        let out = fb.add(x, c7);
        fb.ret(&[out]);
        fb.finish();
    }

    let compute_id = mb.declare_function(
        "wz_hp_compute",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(compute_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let r = fb.call(helper_id, &[x], TypeId::I32, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(main_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c10 = fb.const_int(TypeId::I32, 10);
        let r = fb.call(compute_id, &[c10], TypeId::I32, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    mb.finish()
}

/// Builds the delta module redefining non-leaf `wz_hp_compute(x)`:
/// calls external `wz_hp_helper(x)` (resolved from base binary!) and adds `100` -> `117`.
fn build_delta_module() -> Module {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let helper_ext = mb.declare_extern(
        "wz_hp_helper",
        Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Win64),
    );
    let compute_id = mb.declare_function(
        "wz_hp_compute",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(compute_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let r = fb.call(helper_ext, &[x], TypeId::I32, None, None).unwrap();
        let c100 = fb.const_int(TypeId::I32, 100);
        let out = fb.add(r, c100);
        fb.ret(&[out]);
        fb.finish();
    }

    mb.finish()
}

fn run_hotpatch_scenario(tag: &str, patchable_min_prefix: usize, wide_trampolines: bool) {
    let dir = make_temp_dir(tag);
    let base_obj = dir.0.join("base.obj");
    let delta_obj = dir.0.join("delta.obj");
    let base_exe = dir.0.join("base.exe");
    let map_path = dir.0.join("base.map");
    let prep_exe = dir.0.join("base.prev.prepared");
    let patched_exe = dir.0.join("patched.exe");

    let base_ir = build_base_module();
    let base_bytes = compile_coff(&base_ir, patchable_min_prefix);
    std::fs::write(&base_obj, &base_bytes).expect("write base.obj");

    let link = Command::new("link.exe")
        .arg("/NOLOGO")
        .arg("/SUBSYSTEM:CONSOLE")
        .arg("/INCREMENTAL:NO")
        .arg("/DYNAMICBASE")
        .arg("/OPT:NOREF")
        .arg(format!("/MAP:{}", map_path.display()))
        .arg(format!("/OUT:{}", base_exe.display()))
        .arg(&base_obj)
        .arg("libcmt.lib")
        .arg("libvcruntime.lib")
        .arg("libucrt.lib")
        .arg("kernel32.lib")
        .output()
        .expect("invoke MSVC link.exe");
    assert!(
        link.status.success(),
        "MSVC link.exe failed ({tag}):\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&link.stdout),
        String::from_utf8_lossy(&link.stderr)
    );

    // 1. Run base executable natively on Windows and verify initial exit code == 17.
    let base_run = Command::new(&base_exe)
        .output()
        .expect("execute base.exe");
    assert_eq!(
        base_run.status.code(),
        Some(17),
        "{tag}: base.exe must exit with 17"
    );

    // 2. Prepare patchable PE base + symbol index.
    let prepared = prepare_patchable_pe_base(&base_exe, &map_path, &prep_exe)
        .expect("prepare_patchable_pe_base");
    assert!(prepared, "{tag}: prepare_patchable_pe_base must succeed");
    let symidx_path = prep_exe.with_extension("prepared.symidx");

    // 3. Compile delta `.obj` with updated `wz_hp_compute`.
    let delta_ir = build_delta_module();
    let delta_bytes = compile_coff(&delta_ir, patchable_min_prefix);
    std::fs::write(&delta_obj, &delta_bytes).expect("write delta.obj");

    // 4. Patch in-place with requested trampoline mode (5B rel32 or 14B wide ASLR DIR64).
    std::fs::copy(&prep_exe, &patched_exe).expect("copy prepared exe");
    let outcome = patch_pe_amd64_with_options(
        &patched_exe,
        &[delta_obj.as_path()],
        &["wz_hp_compute"],
        &symidx_path,
        PePatchOptions { wide_trampolines },
    )
    .expect("patch_pe_amd64_with_options");
    match outcome {
        PatchOutcome::Patched(rep) => {
            assert_eq!(
                rep.functions_trampolined, 1,
                "{tag}: expected 1 tampolined function"
            );
        }
        PatchOutcome::Fallback(reason) => {
            panic!("{tag}: unexpected hotpatch fallback: {reason}");
        }
    }

    // 5. Execute the hot-patched PE32+ binary natively on Windows and assert exit code == 117!
    let patched_run = Command::new(&patched_exe)
        .output()
        .expect("execute patched.exe");
    assert_eq!(
        patched_run.status.code(),
        Some(117),
        "{tag}: patched.exe must exit with 117"
    );
}

#[test]
fn native_win64_pe_hotpatch_5byte_rel32_non_leaf() {
    run_hotpatch_scenario("rel32_5b", 5, false);
}

#[test]
fn native_win64_pe_hotpatch_14byte_wide_aslr_non_leaf() {
    run_hotpatch_scenario("wide_14b_aslr", 14, true);
}
