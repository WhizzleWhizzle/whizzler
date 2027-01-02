//! Seam tests for Step 1C `wz-mir` Windows & SEH hooks:
//! - `MachineModuleCode::extra_functions` (Win64 MSVC SEH `?dtor$N`/`?catch$N` funclets
//!   emitted cleanly through `wz_obj::write_object`)
//! - `MachineFunctionCode` debug/section/COMDAT forwarding (`line_entries`, `local_vars`,
//!   `section_override`, `comdat`)
//! - `FunctionMeta::address_significant` forwarding + `EmitOptions::object_options`
//! - `ModuleOptimizer::optimize_with_cache` `WFC6` `ContentCache` seam
//! - `compiler_build_id()` availability on Windows and Unix

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_driver;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rustc_hash::FxHashSet;
use wz_ir::builder::ModuleBuilder;
use wz_ir::{CallingConv, Module as IrModule, verify_module};
use wz_obj::{
    DebugBaseEncoding, DebugFile, DebugFormat, DebugInfo, DebugLocation, DebugType, DebugTypeId,
    DebugVariable, DefinedFunction, DwarfVersion, LineEntry, Linkage as ObjLinkage,
    MSVC_EH_MAGIC_NUMBER, MsvcIpToStateEntry, MsvcSehFuncInfo, MsvcUnwindMapEntry, ObjSymbolId,
    ObjectOptions, SymbolDecl, SymbolKind, UnwindRecord, Visibility as ObjVisibility,
    Win64UnwindCode, write_object,
};
use wz_runtime::ContentCache;
use wz_target::{Abi, Arch, OptLevel, Os, TargetSpec};

use rustc_codegen_whizzler_v2::driver::{ModuleOptimizer, compiler_build_id};
use whizzler_core::emit::{
    EmitOptions, MachineFunctionCode, MachineModuleCode, ObjectSymbolMap,
    build_object_module_with_options,
};

fn win64_target() -> TargetSpec {
    TargetSpec::from_parts(Arch::X86_64, Os::Windows, Abi::Msvc).expect("win64 target")
}

#[test]
fn extra_functions_emit_win64_msvc_seh_parent_and_funclets_to_valid_coff() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("try_with_drop", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
    }
    let ir = mb.finish();
    verify_module(&ir).expect("ir valid");

    let opts = EmitOptions {
        opt_level: OptLevel::Default,
        pic: true,
        emit_debug: true,
        object_options: ObjectOptions {
            unwind_info: true,
            debug_format: DebugFormat::CodeView,
            ..ObjectOptions::default()
        },
    };
    let extern_data = FxHashSet::default();
    let codegen = |syms: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
        let handler_id = ObjSymbolId(syms.first_free_sym);
        let dtor_id = ObjSymbolId(syms.first_free_sym + 1);
        let parent_id = syms.func_syms[fid.index()];

        let mut functions = vec![None; syms.func_syms.len()];
        functions[fid.index()] = Some(MachineFunctionCode {
            bytes: vec![0x90; 16],
            align: 16,
            relocs: Vec::new(),
            unwind: Some(UnwindRecord::Win64Unwind {
                begin_offset: 0,
                prolog_size: 4,
                frame_reg: 5,
                frame_offset: 0,
                codes: vec![Win64UnwindCode::AllocSmall {
                    prolog_offset: 4,
                    size: 32,
                }],
                handler: Some(handler_id),
                eh_handler: true,
                unwind_handler: true,
                seh_func_info: Some(MsvcSehFuncInfo {
                    magic_number: MSVC_EH_MAGIC_NUMBER,
                    max_state: 1,
                    unwind_map: vec![MsvcUnwindMapEntry {
                        to_state: -1,
                        action: Some(dtor_id),
                    }],
                    try_blocks: Vec::new(),
                    ip_to_state: vec![MsvcIpToStateEntry {
                        ip_offset: 0,
                        state: 0,
                    }],
                    disp_unwind_help: -2,
                    eh_flags: 1,
                }),
                chained_parent: None,
            }),
            line_entries: vec![LineEntry {
                code_offset: 0,
                file_id: 0,
                line: 10,
                column: 1,
                is_stmt: true,
            }],
            local_vars: vec![DebugVariable {
                name: "x".to_owned(),
                is_param: false,
                type_id: DebugTypeId(1),
                location: DebugLocation::FrameOffset(-16),
                scope_start: 0,
                scope_end: 16,
            }],
            section_override: None,
            comdat: None,
        });

        let extra_func = DefinedFunction {
            symbol: SymbolDecl {
                id: dtor_id,
                name: "?dtor$0@try_with_drop".to_owned(),
                kind: SymbolKind::Function,
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                verbatim_name: false,
                weak_import: false,
            },
            bytes: vec![0xc3; 8],
            align: 16,
            relocs: Vec::new(),
            unwind: Some(UnwindRecord::Win64Unwind {
                begin_offset: 0,
                prolog_size: 4,
                frame_reg: 0,
                frame_offset: 0,
                codes: vec![Win64UnwindCode::AllocSmall {
                    prolog_offset: 4,
                    size: 32,
                }],
                handler: None,
                eh_handler: false,
                unwind_handler: false,
                seh_func_info: None,
                chained_parent: Some(ObjSymbolId(parent_id)),
            }),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: Some(".text$x".to_owned()),
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        };

        Ok(MachineModuleCode {
            functions,
            extra_externs: vec![SymbolDecl {
                id: handler_id,
                name: "__CxxFrameHandler3".to_owned(),
                kind: SymbolKind::Function,
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                verbatim_name: false,
                weak_import: false,
            }],
            extra_functions: vec![extra_func],
            ..MachineModuleCode::default()
        })
    };

    let mut obj_mod =
        build_object_module_with_options(&ir, &extern_data, &target, &opts, Some(&codegen))
            .expect("build_object_module_with_options");
    obj_mod.debug_info = Some(DebugInfo {
        producer: "wz-mir-test".to_owned(),
        comp_dir: ".".to_owned(),
        main_file: "test.rs".to_owned(),
        files: vec![DebugFile {
            path: "test.rs".to_owned(),
            directory: Some(".".to_owned()),
            md5: None,
        }],
        dwarf_version: DwarfVersion::V4,
        emit_codeview: true,
        types: vec![DebugType::Primitive {
            id: DebugTypeId(1),
            name: "i32".to_owned(),
            byte_size: 4,
            encoding: DebugBaseEncoding::Signed,
        }],
    });
    assert_eq!(obj_mod.functions.len(), 2);
    assert_eq!(obj_mod.functions[1].symbol.name, "?dtor$0@try_with_drop");
    assert_eq!(
        obj_mod.functions[1].section_override.as_deref(),
        Some(".text$x")
    );
    assert_eq!(obj_mod.functions[0].line_entries.len(), 1);
    assert_eq!(obj_mod.functions[0].local_vars.len(), 1);

    let coff_bytes = write_object(&target, &obj_mod, &opts.object_options)
        .expect("COFF emission with SEH funclet & CodeView must succeed");
    assert!(!coff_bytes.is_empty());
}

#[test]
fn address_significant_and_object_options_are_forwarded() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("non_addr_sig", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
    }
    let mut ir = mb.finish();
    ir.functions[0].meta.address_significant = false;
    verify_module(&ir).expect("ir valid");

    let opts = EmitOptions {
        object_options: ObjectOptions {
            fold_identical: true,
            fold_rodata: true,
            cold_section_split: true,
            macho_min_os: Some((11, 0, 0)),
            ..ObjectOptions::default()
        },
        ..EmitOptions::default()
    };
    let obj_mod = build_object_module_with_options(&ir, &FxHashSet::default(), &target, &opts, None)
        .expect("build_object_module_with_options");
    assert!(!obj_mod.functions[0].address_significant);
    assert!(obj_mod.options.fold_identical);
    assert!(obj_mod.options.fold_rodata);
    assert!(obj_mod.options.cold_section_split);
    assert_eq!(obj_mod.options.macho_min_os, Some((11, 0, 0)));
}

struct RecordingOptimizer {
    called_with_cache: Arc<AtomicBool>,
}

impl ModuleOptimizer for RecordingOptimizer {
    fn name(&self) -> &'static str {
        "recording-opt"
    }

    fn optimize(&self, _module: &mut IrModule, _opt_level: OptLevel) -> Result<(), String> {
        Ok(())
    }

    fn optimize_with_cache(
        &self,
        _module: &mut IrModule,
        _opt_level: OptLevel,
        _cache: Option<&ContentCache>,
    ) -> Result<(), String> {
        self.called_with_cache.store(true, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn module_optimizer_optimize_with_cache_hook_is_callable() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("noop", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
    }
    let mut ir = mb.finish();

    let flag = Arc::new(AtomicBool::new(false));
    let opt: Arc<dyn ModuleOptimizer> = Arc::new(RecordingOptimizer {
        called_with_cache: Arc::clone(&flag),
    });
    opt.optimize_with_cache(&mut ir, OptLevel::Default, None)
        .expect("optimize_with_cache");
    assert!(
        flag.load(Ordering::SeqCst),
        "ModuleOptimizer::optimize_with_cache must dispatch to override"
    );
}

#[test]
fn compiler_build_id_is_available_on_host_platform() {
    let id = compiler_build_id("rustc-1.102.0-nightly-test");
    assert!(
        id.is_some(),
        "compiler_build_id() must succeed on Windows and Unix hosts so WFC6 caching works"
    );
}

#[test]
fn extra_symbols_reject_reserved_ids_duplicates_and_ir_name_collisions() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("foo", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
    }
    let ir = mb.finish();
    let extern_data = FxHashSet::default();
    let opts = EmitOptions::default();

    // 1. Colliding linker name with defined IR function `foo` must fail closed (never rename `foo`).
    let collide_name = |syms: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
        let mut functions = vec![None; syms.func_syms.len()];
        functions[fid.index()] = Some(MachineFunctionCode {
            bytes: vec![0xc3],
            align: 16,
            ..MachineFunctionCode::default()
        });
        Ok(MachineModuleCode {
            functions,
            extra_externs: Vec::new(),
            extra_functions: vec![DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(syms.first_free_sym),
                    name: "foo".to_owned(),
                    kind: SymbolKind::Function,
                    linkage: ObjLinkage::Local,
                    visibility: ObjVisibility::Default,
                    verbatim_name: false,
                    weak_import: false,
                },
                bytes: vec![0xc3],
                align: 16,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: false,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            }],
            ..MachineModuleCode::default()
        })
    };
    let err = build_object_module_with_options(&ir, &extern_data, &target, &opts, Some(&collide_name))
        .unwrap_err();
    assert!(err.contains("collides"), "unexpected err: {err}");

    // 2. Reserved symbol ID (< first_free_sym) must fail closed.
    let reserved_id = |syms: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
        let mut functions = vec![None; syms.func_syms.len()];
        functions[fid.index()] = Some(MachineFunctionCode {
            bytes: vec![0xc3],
            align: 16,
            ..MachineFunctionCode::default()
        });
        Ok(MachineModuleCode {
            functions,
            extra_externs: vec![SymbolDecl {
                id: ObjSymbolId(0),
                name: "__helper".to_owned(),
                kind: SymbolKind::Function,
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                verbatim_name: false,
                weak_import: false,
            }],
            extra_functions: Vec::new(),
            ..MachineModuleCode::default()
        })
    };
    let err = build_object_module_with_options(&ir, &extern_data, &target, &opts, Some(&reserved_id))
        .unwrap_err();
    assert!(err.contains("reserved symbol id"), "unexpected err: {err}");

    // 3. Duplicate extra symbol ID across extra_externs and extra_functions must fail closed.
    let dup_id = |syms: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
        let mut functions = vec![None; syms.func_syms.len()];
        functions[fid.index()] = Some(MachineFunctionCode {
            bytes: vec![0xc3],
            align: 16,
            ..MachineFunctionCode::default()
        });
        Ok(MachineModuleCode {
            functions,
            extra_externs: vec![SymbolDecl {
                id: ObjSymbolId(syms.first_free_sym),
                name: "__helper_a".to_owned(),
                kind: SymbolKind::Function,
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                verbatim_name: false,
                weak_import: false,
            }],
            extra_functions: vec![DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(syms.first_free_sym),
                    name: "?dtor$0@foo".to_owned(),
                    kind: SymbolKind::Function,
                    linkage: ObjLinkage::Local,
                    visibility: ObjVisibility::Default,
                    verbatim_name: false,
                    weak_import: false,
                },
                bytes: vec![0xc3],
                align: 16,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: false,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            }],
            ..MachineModuleCode::default()
        })
    };
    let err = build_object_module_with_options(&ir, &extern_data, &target, &opts, Some(&dup_id))
        .unwrap_err();
    assert!(err.contains("duplicate extra symbol id"), "unexpected err: {err}");
}

#[test]
fn seh_funclet_without_chained_parent_attaches_to_weak_parent_comdat() {
    use wz_ir::Linkage as IrLinkage;

    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("weak_seh_parent", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
    }
    let mut ir = mb.finish();
    ir.functions[0].meta.linkage = IrLinkage::LinkOnceOdr;
    verify_module(&ir).expect("ir valid");

    let opts = EmitOptions::default();
    let codegen = |syms: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
        let handler_id = ObjSymbolId(syms.first_free_sym);
        let dtor_id = ObjSymbolId(syms.first_free_sym + 1);
        let mut functions = vec![None; syms.func_syms.len()];
        functions[fid.index()] = Some(MachineFunctionCode {
            bytes: vec![0x90; 16],
            align: 16,
            relocs: Vec::new(),
            unwind: Some(UnwindRecord::Win64Unwind {
                begin_offset: 0,
                prolog_size: 4,
                frame_reg: 5,
                frame_offset: 0,
                codes: vec![Win64UnwindCode::AllocSmall {
                    prolog_offset: 4,
                    size: 32,
                }],
                handler: Some(handler_id),
                eh_handler: true,
                unwind_handler: true,
                seh_func_info: Some(MsvcSehFuncInfo {
                    magic_number: MSVC_EH_MAGIC_NUMBER,
                    max_state: 1,
                    unwind_map: vec![MsvcUnwindMapEntry {
                        to_state: -1,
                        action: Some(dtor_id),
                    }],
                    try_blocks: Vec::new(),
                    ip_to_state: Vec::new(),
                    disp_unwind_help: 0,
                    eh_flags: 1,
                }),
                chained_parent: None,
            }),
            ..MachineFunctionCode::default()
        });
        let funclet = DefinedFunction {
            symbol: SymbolDecl {
                id: dtor_id,
                name: "?dtor$0@0@weak_seh_parent".to_owned(),
                kind: SymbolKind::Function,
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                verbatim_name: false,
                weak_import: false,
            },
            bytes: vec![0xc3; 8],
            align: 16,
            relocs: Vec::new(),
            unwind: Some(UnwindRecord::Win64Unwind {
                begin_offset: 0,
                prolog_size: 4,
                frame_reg: 0,
                frame_offset: 0,
                codes: vec![Win64UnwindCode::AllocSmall {
                    prolog_offset: 4,
                    size: 32,
                }],
                handler: None,
                eh_handler: false,
                unwind_handler: false,
                seh_func_info: None,
                chained_parent: None,
            }),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        };
        Ok(MachineModuleCode {
            functions,
            extra_externs: vec![SymbolDecl {
                id: handler_id,
                name: "__CxxFrameHandler3".to_owned(),
                kind: SymbolKind::Function,
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                verbatim_name: false,
                weak_import: false,
            }],
            extra_functions: vec![funclet],
            ..MachineModuleCode::default()
        })
    };

    let obj_mod =
        build_object_module_with_options(&ir, &FxHashSet::default(), &target, &opts, Some(&codegen))
            .expect("build_object_module_with_options");
    assert_eq!(obj_mod.functions[0].comdat.as_deref(), Some("weak_seh_parent"));
    assert_eq!(
        obj_mod.functions[1].comdat.as_deref(),
        Some("weak_seh_parent"),
        "SEH funclet referenced via MsvcSehFuncInfo must inherit weak parent's COMDAT"
    );
}

#[test]
fn anon_immutable_rodata_clears_address_significant_while_user_static_stays_true() {
    use wz_ir::{DataSection as IrDataSection, Linkage as IrLinkage, Visibility as IrVisibility};

    let target = win64_target();
    let mut ir = IrModule::new(target);
    let anon_str = ir.add_data_object("__wz_str_cgu_0", 1, IrDataSection::Rodata, b"hi".to_vec());
    ir.data_objects[anon_str.index()].linkage = IrLinkage::Internal;
    ir.data_objects[anon_str.index()].visibility = IrVisibility::Hidden;
    ir.data_objects[anon_str.index()].writable = false;

    let user_static =
        ir.add_data_object("USER_STATIC", 1, IrDataSection::Rodata, b"hi".to_vec());
    ir.data_objects[user_static.index()].linkage = IrLinkage::Internal;
    ir.data_objects[user_static.index()].visibility = IrVisibility::Default;
    ir.data_objects[user_static.index()].writable = false;

    let obj_mod = build_object_module_with_options(
        &ir,
        &FxHashSet::default(),
        &target,
        &EmitOptions::default(),
        None,
    )
    .expect("build_object_module_with_options");
    assert!(
        !obj_mod.data[0].address_significant,
        "anonymous __wz_str_ rodata should allow fold_rodata"
    );
    assert!(
        obj_mod.data[1].address_significant,
        "user-named static must stay address_significant"
    );
}
