//! Structural & PE/COFF object verification tests for Windows x64 MSVC
//! `__CxxFrameHandler3` SEH funclet outlining (`v2/crates/wz-x86_64/src/seh.rs`).

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, DataSection, GlobalRef, Linkage, ModuleBuilder, Signature,
    TypeId, verify_module,
};
use wz_obj::{
    DataObject, DefinedFunction, Linkage as ObjLinkage, MSVC_EH_MAGIC_NUMBER, ObjSymbolId,
    ObjectModule, ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind,
    UnwindRecord, Visibility as ObjVisibility, write_object,
};
use wz_target::{CallingConv, TargetSpec};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

fn build_coff_object(ir: &wz_ir::Module, extern_data: &[bool]) -> (CompiledModule, Vec<u8>) {
    verify_module(ir).expect("IR module must verify");
    let num_funcs = ir.func_index.len();
    let num_data = ir.data_objects.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..num_data as u32)
        .map(|i| SymRef(num_funcs as u32 + i))
        .collect();
    let first_free_sym = (num_funcs + num_data) as u32;

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data,
        first_free_sym,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(ir, &ctx).expect("compile_module must succeed");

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
                    .expect("compiled function");
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage: ObjLinkage::Global,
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

    for (idx, d) in ir.data_objects.iter().enumerate() {
        let id = ObjSymbolId(data_syms[idx].0);
        if extern_data.get(idx).copied().unwrap_or(false) {
            obj.extern_symbols.push(SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            });
            continue;
        }
        let relocs: Vec<Relocation> = d
            .relocs
            .iter()
            .map(|r| {
                let sym = match r.target {
                    GlobalRef::Func(fid) => ObjSymbolId(func_syms[fid.index()].0),
                    GlobalRef::Data(did) => ObjSymbolId(data_syms[did.index()].0),
                };
                Relocation {
                    offset: r.offset,
                    symbol: sym,
                    kind: RelocKind::CoffAddr64,
                    addend: r.addend,
                }
            })
            .collect();
        obj.data.push(DataObject {
            symbol: SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Data,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align,
            relocs,
            address_significant: true,
            comdat: None,
            section_override: None,
        });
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

    for fl in &compiled.funclets {
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(fl.sym.0),
                name: fl.name.clone(),
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: fl.bytes.clone(),
            align: fl.align,
            relocs: fl.relocs.clone(),
            unwind: Some(fl.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: fl.section_override.clone(),
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }

    let coff_bytes =
        write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object COFF");
    (compiled, coff_bytes)
}

#[test]
fn win64_seh_nested_cleanup_pads_cross_scope_demotion_and_xdata() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let drop_fn = mb.declare_extern(
        "drop_guard",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "nested_cleanups",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_after_first = fb.create_block();
        let bb_done = fb.create_block();
        let bb_cleanup1 = fb.create_block();
        let bb_cleanup2 = fb.create_block();

        let log_ptr = fb.param(0);
        let tag = fb.param(1);

        fb.switch_to_block(bb_entry);
        let (_, r1_opt) = fb.invoke(
            may_throw,
            &[tag],
            TypeId::I64,
            bb_after_first,
            bb_cleanup1,
            None,
            None,
        );
        let r1 = r1_opt.unwrap();

        fb.switch_to_block(bb_after_first);
        let (_, r2_opt) = fb.invoke(
            may_throw,
            &[r1],
            TypeId::I64,
            bb_done,
            bb_cleanup2,
            None,
            None,
        );
        let r2 = r2_opt.unwrap();

        fb.switch_to_block(bb_done);
        fb.ret(&[r2]);

        // Outer cleanup guard: uses parent params `log_ptr` and `tag` across funclet boundary!
        fb.switch_to_block(bb_cleanup1);
        let (_, tok1) = fb.cleanup_pad(None, &[]);
        fb.call(drop_fn, &[log_ptr, tag], TypeId::VOID, None, Some(tok1));
        fb.cleanup_ret(tok1, None);

        // Inner cleanup guard: chains `CleanupRet` to `bb_cleanup1` and reads `r1` from parent!
        fb.switch_to_block(bb_cleanup2);
        let (_, tok2) = fb.cleanup_pad(None, &[]);
        fb.call(drop_fn, &[log_ptr, r1], TypeId::VOID, None, Some(tok2));
        fb.cleanup_ret(tok2, Some(bb_cleanup1));

        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module(), &[]);

    // Expect 2 outlined `?dtor$N` funclets in `.text` and `__CxxFrameHandler3` helper extern.
    assert_eq!(compiled.funclets.len(), 2);
    assert!(compiled.funclets[0].name.starts_with("?dtor$0@0@nested_cleanups"));
    assert!(compiled.funclets[1].name.starts_with("?dtor$1@0@nested_cleanups"));
    for fl in &compiled.funclets {
        assert_eq!(fl.section_override, None);
        // Funclet prologue must begin with `mov [rsp + 16], rdx` (`48 89 54 24 10`).
        assert_eq!(&fl.bytes[..5], &[0x48, 0x89, 0x54, 0x24, 0x10]);
        match &fl.unwind {
            UnwindRecord::Win64Unwind {
                frame_reg,
                chained_parent,
                seh_func_info,
                ..
            } => {
                assert_eq!(*frame_reg, 0);
                assert_eq!(*chained_parent, None);
                assert!(seh_func_info.is_none());
            }
            other => panic!("unexpected funclet unwind: {other:?}"),
        }
    }

    assert!(
        compiled
            .helper_externs
            .iter()
            .any(|h| h.name == "__CxxFrameHandler3"),
        "expected __CxxFrameHandler3 helper extern"
    );

    let parent = &compiled.functions[0];
    match &parent.unwind {
        UnwindRecord::Win64Unwind {
            frame_reg,
            frame_offset,
            handler,
            eh_handler,
            unwind_handler,
            seh_func_info: Some(seh),
            ..
        } => {
            assert_eq!(*frame_reg, 5, "SEH parent must establish RBP frame pointer");
            assert_eq!(*frame_offset, 0);
            assert!(handler.is_some());
            assert!(*eh_handler);
            assert!(*unwind_handler);
            assert_eq!(seh.magic_number, MSVC_EH_MAGIC_NUMBER);
            assert_eq!(seh.max_state, 2);
            assert_eq!(seh.eh_flags, 1);
            assert!(seh.disp_unwind_help >= 0);
            assert_eq!(seh.disp_unwind_help % 8, 0);
            assert_eq!(seh.unwind_map.len(), 2);
            // Outer cleanup state 0 -> -1; inner cleanup state 1 -> 0!
            assert_eq!(seh.unwind_map[0].to_state, -1);
            assert!(seh.unwind_map[0].action.is_some());
            assert_eq!(seh.unwind_map[1].to_state, 0);
            assert!(seh.unwind_map[1].action.is_some());
            // IPtoStateMap starts at (0, -1) and includes both state 0 and state 1 call sites.
            assert_eq!(seh.ip_to_state[0].ip_offset, 0);
            assert_eq!(seh.ip_to_state[0].state, -1);
            assert!(seh.ip_to_state.iter().any(|e| e.state == 0));
            assert!(seh.ip_to_state.iter().any(|e| e.state == 1));
            for w in seh.ip_to_state.windows(2) {
                assert!(w[0].ip_offset < w[1].ip_offset);
            }
        }
        other => panic!("unexpected parent unwind: {other:?}"),
    }

    // Verify `UnwindHelp = -2` (`FE FF FF FF`) initialization exists in parent machine code.
    assert!(
        parent
            .bytes
            .windows(4)
            .any(|w| w == [0xFE, 0xFF, 0xFF, 0xFF]),
        "expected UnwindHelp = -2i64 store in parent prologue"
    );

    // Verify valid COFF object with `.text`, `.pdata`, and `.xdata` sections.
    assert!(coff.len() > 200);
    assert!(coff.windows(5).any(|w| w == b".text"));
    assert!(coff.windows(6).any(|w| w == b".pdata"));
    assert!(coff.windows(6).any(|w| w == b".xdata"));
}

#[test]
fn win64_seh_catch_switch_typed_and_catchall_with_catchret_and_inner_cleanup() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let vtable_did = mb.add_data("??_7type_info@@6B@", 8, DataSection::Rodata, Vec::new());
    mb.module_mut().data_objects[vtable_did.index()].linkage = Linkage::External;

    let mut td_bytes = vec![0u8; 27];
    td_bytes[16..27].copy_from_slice(b"rust_panic\0");
    let td_did = mb.add_data("__test_rust_panic_ti", 8, DataSection::Data, td_bytes);
    mb.add_data_reloc(td_did, 0, GlobalRef::Data(vtable_did), 0);

    let try_fn = mb.declare_extern(
        "try_body",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::Win64),
    );
    let drop_fn = mb.declare_extern(
        "inner_drop",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::Win64),
    );
    let catch_fn = mb.declare_extern(
        "catch_body",
        Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Win64),
    );

    let fid = mb.declare_function(
        "rust_try_with_cleanup",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cleanup = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch_rust = fb.create_block();
        let bb_catch_all = fb.create_block();
        let bb_caught = fb.create_block();
        let bb_merge = fb.create_block();

        let data = fb.param(0);
        let sentinel = fb.param(1);

        let exn_slot = fb.create_slot(8, 8);
        let res_slot = fb.create_slot(8, 8);

        fb.switch_to_block(bb_entry);
        let exn_ptr = fb.addr_of_slot(exn_slot);
        let res_ptr = fb.addr_of_slot(res_slot);
        let td_ptr = fb.addr_of_data(td_did);
        let adj8 = fb.const_int(TypeId::I32, 8);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let null_ptr = fb.const_zero(TypeId::PTR);
        fb.invoke(try_fn, &[data], TypeId::VOID, bb_ok, bb_cleanup, None, None);

        fb.switch_to_block(bb_ok);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.store(res_ptr, zero, 8);
        fb.jump(bb_merge);

        // Inner cleanup inside try block -> chains CleanupRet into CatchSwitch!
        fb.switch_to_block(bb_cleanup);
        let (_, dtor_tok) = fb.cleanup_pad(None, &[]);
        fb.call(drop_fn, &[data], TypeId::VOID, None, Some(dtor_tok));
        fb.cleanup_ret(dtor_tok, Some(bb_cs));

        // CatchSwitch with 2 handlers
        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch_rust, bb_catch_all], None);

        // Handler 1: typed rust_panic catch
        fb.switch_to_block(bb_catch_rust);
        let (_, cp1) = fb.catch_pad(cs_tok, &[td_ptr, adj8, exn_ptr]);
        let exn_val = fb.load(exn_ptr, TypeId::PTR, 8);
        fb.call(catch_fn, &[data, exn_val], TypeId::VOID, None, Some(cp1));
        fb.catch_ret(cp1, bb_caught);

        // Handler 2: catch-all
        fb.switch_to_block(bb_catch_all);
        let (_, cp2) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.call(catch_fn, &[data, null_ptr], TypeId::VOID, None, Some(cp2));
        fb.catch_ret(cp2, bb_caught);

        // Post-catch block reads parent param `sentinel` (testing CatchRet live-in demotion!)
        fb.switch_to_block(bb_caught);
        fb.store(res_ptr, sentinel, 8);
        fb.jump(bb_merge);

        fb.switch_to_block(bb_merge);
        let out = fb.load(res_ptr, TypeId::I64, 8);
        fb.ret(&[out]);

        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module(), &[true, false]);

    // Expect 1 `?dtor` + 2 `?catch` funclets.
    assert_eq!(compiled.funclets.len(), 3);
    let catch_funclets: Vec<_> = compiled
        .funclets
        .iter()
        .filter(|f| f.name.starts_with("?catch$"))
        .collect();
    assert_eq!(catch_funclets.len(), 2);

    // Every catch funclet with `CatchRet` must emit a `CoffRel32` reloc to the parent function
    // with a non-zero addend pointing to `bb_caught`.
    let parent_sym_id = fid.index() as u32;
    for cf in &catch_funclets {
        let has_catchret_reloc = cf.relocs.iter().any(|r| {
            r.symbol.0 == parent_sym_id && r.kind == RelocKind::CoffRel32 && r.addend > 0
        });
        assert!(
            has_catchret_reloc,
            "catch funclet `{}` missing CoffRel32 CatchRet relocation to parent: {:?}",
            cf.name, cf.relocs
        );
    }

    let parent = &compiled.functions[0];
    let UnwindRecord::Win64Unwind {
        seh_func_info: Some(seh),
        ..
    } = &parent.unwind
    else {
        panic!("expected MsvcSehFuncInfo on parent");
    };

    // State 0: try (to=-1, action=None)
    // State 1: inner cleanup (to=0, action=Some(?dtor))
    // State 2: catch (to=-1, action=None)
    assert_eq!(seh.max_state, 3);
    assert_eq!(seh.unwind_map.len(), 3);
    assert_eq!(seh.unwind_map[0].to_state, -1);
    assert_eq!(seh.unwind_map[0].action, None);
    assert_eq!(seh.unwind_map[1].to_state, 0);
    assert!(seh.unwind_map[1].action.is_some());
    assert_eq!(seh.unwind_map[2].to_state, -1);
    assert_eq!(seh.unwind_map[2].action, None);

    assert_eq!(seh.try_blocks.len(), 1);
    let tb = &seh.try_blocks[0];
    assert_eq!(tb.try_low, 0);
    assert_eq!(tb.try_high, 1);
    assert_eq!(tb.catch_high, 2);
    assert_eq!(tb.handlers.len(), 2);
    assert_eq!(tb.handlers[0].adjectives, 8);
    assert!(tb.handlers[0].type_desc.is_some());
    assert!(tb.handlers[0].catch_obj_disp >= 0);
    assert!(tb.handlers[0].disp_frame >= 24);
    assert_eq!(tb.handlers[1].adjectives, 64);
    assert_eq!(tb.handlers[1].type_desc, None);
    assert_eq!(tb.handlers[1].catch_obj_disp, 0);
    assert!(tb.handlers[1].disp_frame >= 24);

    assert!(coff.len() > 256);
}

#[test]
fn win64_seh_terminate_catch_pad_without_catchret() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let callee = mb.declare_extern(
        "may_unwind",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let abort_fn = mb.declare_extern(
        "panic_cannot_unwind",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function("nounwind_guard", vec![], vec![], CallingConv::Win64);

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_term = fb.create_block();

        fb.switch_to_block(bb_entry);
        fb.invoke(callee, &[], TypeId::VOID, bb_ok, bb_cs, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_cs);
        let (_, cs) = fb.catch_switch(None, vec![bb_term], None);

        fb.switch_to_block(bb_term);
        let (_, cp) = fb.catch_pad(cs, &[]);
        fb.call(abort_fn, &[], TypeId::VOID, None, Some(cp));
        fb.unreachable();

        fb.finish();
    }

    let (compiled, _coff) = build_coff_object(mb.module(), &[]);
    assert_eq!(compiled.funclets.len(), 1);
    assert!(compiled.funclets[0].name.starts_with("?catch$0@0@nounwind_guard"));

    let UnwindRecord::Win64Unwind {
        seh_func_info: Some(seh),
        ..
    } = &compiled.functions[0].unwind
    else {
        panic!("expected MsvcSehFuncInfo");
    };
    assert_eq!(seh.try_blocks.len(), 1);
    assert_eq!(seh.try_blocks[0].handlers.len(), 1);
    assert_eq!(seh.try_blocks[0].handlers[0].adjectives, 0x40);
    assert_eq!(seh.try_blocks[0].handlers[0].type_desc, None);
}

#[test]
fn win64_seh_demote_catchret_phi_with_invoke_result_direct_normal_edge() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw_val",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "invoke_phi_at_catchret_target",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_merge = fb.create_block();

        let x = fb.param(0);

        fb.switch_to_block(bb_entry);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        // Normal edge targets `bb_merge` directly, which is ALSO the `CatchRet` target!
        let (_, inv_res_opt) = fb.invoke(
            may_throw,
            &[x],
            TypeId::I64,
            bb_merge,
            bb_cs,
            None,
            None,
        );
        let inv_res = inv_res_opt.unwrap();

        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        let fallback = fb.const_int(TypeId::I64, 777);
        fb.catch_ret(cp_tok, bb_merge);

        // `bb_merge` has a Phi consuming `inv_res` directly from `bb_entry` and `fallback` from `bb_catch`!
        fb.switch_to_block(bb_merge);
        let (_, merged) = fb.phi(TypeId::I64, &[(bb_entry, inv_res), (bb_catch, fallback)]);
        fb.ret(&[merged]);

        fb.finish();
    }

    // Must pass `verify_regalloc: true` and emit a valid COFF object (the normal edge must be
    // split so `inv_res` is stored AFTER the invoke returns, never before!).
    let (compiled, coff) = build_coff_object(mb.module(), &[]);
    assert_eq!(compiled.funclets.len(), 1);
    assert!(coff.len() > 200);
}

#[test]
fn win64_seh_inline_asm_uses_parent_value_in_funclet_and_across_catchret() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw_void",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "seh_with_inline_asm",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_caught = fb.create_block();

        let x = fb.param(0);

        fb.switch_to_block(bb_entry);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let one = fb.const_int(TypeId::I64, 1);
        let derived = fb.add(x, one);
        fb.invoke(may_throw, &[], TypeId::VOID, bb_ok, bb_cs, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[derived]);

        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch], None);

        // CatchPad uses parent value `derived` inside `InlineAsm`!
        fb.switch_to_block(bb_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        let _touched = fb.inline_asm(
            AsmData {
                template: "nop".to_owned(),
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: derived,
                }],
                clobbers: Vec::new(),
                options: AsmOptions {
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        fb.catch_ret(cp_tok, bb_caught);

        // Post-CatchRet block uses parent value `derived` inside `InlineAsm`!
        fb.switch_to_block(bb_caught);
        let out = fb
            .inline_asm(
                AsmData {
                    template: "add ${0}, 10".to_owned(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: derived,
                        out_ty: TypeId::I64,
                    }],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        fb.ret(&[out]);

        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module(), &[]);
    assert_eq!(compiled.funclets.len(), 1);
    assert!(coff.len() > 200);
}

#[test]
fn win64_seh_nested_cleanup_pad_inside_catch_pad_fails_closed() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let drop_fn = mb.declare_extern(
        "drop_inner",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function("nested_cleanup_in_catch", vec![], vec![], CallingConv::Win64);

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_catch_ok = fb.create_block();
        let bb_nested_cleanup = fb.create_block();
        let bb_caught = fb.create_block();

        fb.switch_to_block(bb_entry);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        fb.invoke(may_throw, &[], TypeId::VOID, bb_ok, bb_cs, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.invoke(
            may_throw,
            &[],
            TypeId::VOID,
            bb_catch_ok,
            bb_nested_cleanup,
            None,
            Some(cp_tok),
        );

        fb.switch_to_block(bb_catch_ok);
        fb.catch_ret(cp_tok, bb_caught);

        // Nested CleanupPad inside CatchPad must fail closed!
        fb.switch_to_block(bb_nested_cleanup);
        let (_, nested_dtor) = fb.cleanup_pad(Some(cp_tok), &[]);
        fb.call(drop_fn, &[], TypeId::VOID, None, Some(nested_dtor));
        fb.cleanup_ret(nested_dtor, None);

        fb.switch_to_block(bb_caught);
        fb.ret(&[]);

        fb.finish();
    }

    let ir = mb.module();
    verify_module(ir).expect("IR must verify");
    let func_syms: Vec<SymRef> = (0..ir.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let err = compile_module(ir, &ctx)
        .expect_err("nested CleanupPad inside CatchPad must fail closed");
    assert!(
        err.message.contains("unsupported"),
        "expected unsupported diagnostic, got: {err}"
    );
}

#[test]
fn win64_seh_cleanup_pad_entry_phi_demotes_cleanly() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw_step",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let drop_flag_fn = mb.declare_extern(
        "drop_with_flag",
        Signature::new(vec![TypeId::I8], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "seh_cleanup_pad_phi",
        vec![],
        vec![],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_second = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cleanup = fb.create_block();

        fb.switch_to_block(bb_entry);
        let c0 = fb.const_int(TypeId::I8, 0);
        let c1 = fb.const_int(TypeId::I8, 1);
        fb.invoke(may_throw, &[], TypeId::VOID, bb_second, bb_cleanup, None, None);

        fb.switch_to_block(bb_second);
        fb.invoke(may_throw, &[], TypeId::VOID, bb_ok, bb_cleanup, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        // `CleanupPad` block with a `Phi` (e.g. a `mem2reg`-promoted Rust drop flag).
        fb.switch_to_block(bb_cleanup);
        let (_, drop_flag) = fb.phi(TypeId::I8, &[(bb_entry, c0), (bb_second, c1)]);
        let (_, cp_tok) = fb.cleanup_pad(None, &[]);
        fb.call(drop_flag_fn, &[drop_flag], TypeId::VOID, None, Some(cp_tok));
        fb.cleanup_ret(cp_tok, None);

        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module(), &[]);
    assert_eq!(compiled.funclets.len(), 1);
    assert!(coff.len() > 200);
}

#[test]
fn win64_seh_catch_switch_phi_feeding_catch_pad_phi_and_merge_phi() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let may_throw = mb.declare_extern(
        "may_throw_cs",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let record = mb.declare_extern(
        "record_val",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "seh_cs_phi_chains",
        vec![TypeId::I1],
        vec![],
        CallingConv::Win64,
    );

    {
        let mut fb = mb.build_function(fid);
        let bb_entry = fb.create_block();
        let bb_second = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_alt = fb.create_block();
        let bb_merge = fb.create_block();
        let bb_caught = fb.create_block();

        let flag = fb.param(0);

        fb.switch_to_block(bb_entry);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let c10 = fb.const_int(TypeId::I64, 10);
        let c20 = fb.const_int(TypeId::I64, 20);
        let c30 = fb.const_int(TypeId::I64, 30);
        fb.invoke(may_throw, &[], TypeId::VOID, bb_second, bb_cs, None, None);

        fb.switch_to_block(bb_second);
        fb.invoke(may_throw, &[], TypeId::VOID, bb_ok, bb_cs, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        // `CatchSwitch` carries a `Phi` that feeds BOTH a `CatchPad` `Phi` AND an in-funclet merge `Phi`.
        fb.switch_to_block(bb_cs);
        let (_, cs_phi) = fb.phi(TypeId::I64, &[(bb_entry, c10), (bb_second, c20)]);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, cp_phi) = fb.phi(TypeId::I64, &[(bb_cs, cs_phi)]);
        let (_, cp_tok) = fb.catch_pad(cs_tok, &[null_ptr, adj64, null_ptr]);
        fb.call(record, &[cp_phi], TypeId::VOID, None, Some(cp_tok));
        fb.branch(flag, bb_merge, bb_alt);

        fb.switch_to_block(bb_alt);
        fb.jump(bb_merge);

        fb.switch_to_block(bb_merge);
        let (_, merged) = fb.phi(TypeId::I64, &[(bb_catch, cs_phi), (bb_alt, c30)]);
        fb.call(record, &[merged], TypeId::VOID, None, Some(cp_tok));
        fb.catch_ret(cp_tok, bb_caught);

        fb.switch_to_block(bb_caught);
        fb.ret(&[]);

        fb.finish();
    }

    let (compiled, coff) = build_coff_object(mb.module(), &[]);
    assert_eq!(compiled.funclets.len(), 1);
    assert!(coff.len() > 200);
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn win64_native_inlined_seh_drop_order_catch_unwind_and_loop_layout() {
    use std::process::Command;
    use wz_opt::OptLevel;
    use wz_opt::passes::InlinePass;
    use wz_opt::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let pers = mb.declare_extern(
        "__CxxFrameHandler3",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let may_throw = mb.declare_extern(
        "seh_may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
    );
    let record_drop = mb.declare_extern(
        "seh_record_drop",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
    );

    // Callee with CleanupPad (drops 11) -> CleanupRet(None).
    let inner_cleanup = mb.declare_function(
        "seh_inner_cleanup",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(inner_cleanup);
        let code = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_cl = fb.create_block();
        fb.switch_to_block(b0);
        let r = fb
            .invoke(may_throw, &[code], TypeId::I64, b_ok, b_cl, None, None)
            .1
            .unwrap();
        fb.switch_to_block(b_cl);
        let (_, cp) = fb.cleanup_pad(None, &[]);
        let d11 = fb.const_int(TypeId::I64, 11);
        fb.call(record_drop, &[d11], TypeId::VOID, None, Some(cp));
        fb.cleanup_ret(cp, None);
        fb.switch_to_block(b_ok);
        fb.ret(&[r]);
        fb.finish();
    }

    // Callee with CatchSwitch -> CatchPad -> CatchRet (catches exception, records 22, returns 99).
    let inner_catch = mb.declare_function(
        "seh_inner_catch",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(inner_catch);
        let code = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_sw = fb.create_block();
        let b_cp = fb.create_block();
        let b_rec = fb.create_block();
        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let r = fb
            .invoke(may_throw, &[code], TypeId::I64, b_ok, b_sw, None, None)
            .1
            .unwrap();
        fb.switch_to_block(b_sw);
        let (_, sw) = fb.catch_switch(None, vec![b_cp], None);
        fb.switch_to_block(b_cp);
        let (_, cp) = fb.catch_pad(sw, &[null_ptr, adj64, null_ptr]);
        let d22 = fb.const_int(TypeId::I64, 22);
        fb.call(record_drop, &[d22], TypeId::VOID, None, Some(cp));
        fb.catch_ret(cp, b_rec);
        fb.switch_to_block(b_rec);
        let c99 = fb.const_int(TypeId::I64, 99);
        fb.ret(&[c99]);
        fb.switch_to_block(b_ok);
        fb.ret(&[r]);
        fb.finish();
    }

    // Test 1: Inlined cleanup callee invoked inside outer CleanupPad (drops 33) inside CatchSwitch.
    // When `code == 1`, drop log must be [11, 33] and return value must be 777.
    let test_drop_order = mb.declare_function(
        "test_inlined_drop_order",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(test_drop_order);
        let code = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_cl = fb.create_block();
        let b_sw = fb.create_block();
        let b_cp = fb.create_block();
        let b_rec = fb.create_block();
        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let r = fb
            .invoke(inner_cleanup, &[code], TypeId::I64, b_ok, b_cl, None, None)
            .1
            .unwrap();
        fb.switch_to_block(b_cl);
        let (_, cp_cl) = fb.cleanup_pad(None, &[]);
        let d33 = fb.const_int(TypeId::I64, 33);
        fb.call(record_drop, &[d33], TypeId::VOID, None, Some(cp_cl));
        fb.cleanup_ret(cp_cl, Some(b_sw));
        fb.switch_to_block(b_sw);
        let (_, sw) = fb.catch_switch(None, vec![b_cp], None);
        fb.switch_to_block(b_cp);
        let (_, cp) = fb.catch_pad(sw, &[null_ptr, adj64, null_ptr]);
        fb.catch_ret(cp, b_rec);
        fb.switch_to_block(b_rec);
        let c777 = fb.const_int(TypeId::I64, 777);
        fb.ret(&[c777]);
        fb.switch_to_block(b_ok);
        fb.ret(&[r]);
        fb.finish();
    }

    // Test 2: Inlined catch callee invoked inside outer CleanupPad (drops 44).
    // Because inner_catch catches its own exception, drop log must be [22] (NOT 44!) and return 99.
    let test_inner_catch = mb.declare_function(
        "test_inlined_inner_catch",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(test_inner_catch);
        let code = fb.param(0);
        let b0 = fb.create_block();
        let b_ok = fb.create_block();
        let b_cl = fb.create_block();
        fb.switch_to_block(b0);
        let r = fb
            .invoke(inner_catch, &[code], TypeId::I64, b_ok, b_cl, None, None)
            .1
            .unwrap();
        fb.switch_to_block(b_cl);
        let (_, cp_cl) = fb.cleanup_pad(None, &[]);
        let d44 = fb.const_int(TypeId::I64, 44);
        fb.call(record_drop, &[d44], TypeId::VOID, None, Some(cp_cl));
        fb.cleanup_ret(cp_cl, None);
        fb.switch_to_block(b_ok);
        fb.ret(&[r]);
        fb.finish();
    }

    // Test 3: SEH function with a rotatable loop (`Cmp/Jcc` header + hot latch) containing an Invoke.
    // Exercises SEH-safe loop rotation & hot-latch promotion in `emit/mod.rs`.
    let test_seh_loop = mb.declare_function(
        "test_seh_loop",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(test_seh_loop);
        let n = fb.param(0);
        let throw_at = fb.param(1);
        let b0 = fb.create_block();
        let b_hdr = fb.create_block();
        let b_body = fb.create_block();
        let b_throw = fb.create_block();
        let b_latch = fb.create_block();
        let b_done = fb.create_block();
        let b_cl = fb.create_block();
        let b_sw = fb.create_block();
        let b_cp = fb.create_block();
        let b_rec = fb.create_block();

        fb.switch_to_block(b0);
        let null_ptr = fb.const_zero(TypeId::PTR);
        let adj64 = fb.const_int(TypeId::I32, 64);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(b_hdr);

        fb.switch_to_block(b_hdr);
        let (i_id, i_val) = fb.phi(TypeId::I64, &[(b0, zero)]);
        let (acc_id, acc_val) = fb.phi(TypeId::I64, &[(b0, zero)]);
        let cont = fb.icmp(wz_ir::ICmpPred::Ult, i_val, n);
        fb.branch(cont, b_body, b_done);

        fb.switch_to_block(b_body);
        let hit = fb.icmp(wz_ir::ICmpPred::Eq, i_val, throw_at);
        fb.branch(hit, b_throw, b_latch);

        fb.switch_to_block(b_throw);
        fb.invoke(may_throw, &[one], TypeId::I64, b_latch, b_cl, None, None);

        fb.switch_to_block(b_latch);
        let ni = fb.add(i_val, one);
        let nacc = fb.add(acc_val, i_val);
        fb.add_phi_incoming(i_id, b_latch, ni);
        fb.add_phi_incoming(acc_id, b_latch, nacc);
        fb.jump(b_hdr);

        fb.switch_to_block(b_cl);
        let (_, cp_cl) = fb.cleanup_pad(None, &[]);
        let d55 = fb.const_int(TypeId::I64, 55);
        fb.call(record_drop, &[d55], TypeId::VOID, None, Some(cp_cl));
        fb.cleanup_ret(cp_cl, Some(b_sw));

        fb.switch_to_block(b_sw);
        let (_, sw) = fb.catch_switch(None, vec![b_cp], None);
        fb.switch_to_block(b_cp);
        let (_, cp) = fb.catch_pad(sw, &[null_ptr, adj64, null_ptr]);
        fb.catch_ret(cp, b_rec);

        fb.switch_to_block(b_rec);
        let c500 = fb.const_int(TypeId::I64, 500);
        let out = fb.add(acc_val, c500);
        fb.ret(&[out]);

        fb.switch_to_block(b_done);
        fb.ret(&[acc_val]);
        fb.finish();
    }

    let mut module = mb.finish();
    for fid in [
        inner_cleanup,
        inner_catch,
        test_drop_order,
        test_inner_catch,
        test_seh_loop,
    ] {
        module.defined_func_mut(fid).unwrap().meta.personality = Some(pers);
    }
    module.defined_func_mut(inner_cleanup).unwrap().meta.linkage = Linkage::Internal;
    module.defined_func_mut(inner_catch).unwrap().meta.linkage = Linkage::Internal;
    verify_module(&module).expect("pre-inline SEH exec module");

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut cache = AnalysisCache::new();
    InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
    verify_module(&module).expect("post-inline SEH exec module");

    // Confirm both SEH callees were inlined into callers.
    for (caller_id, callee_id) in [
        (test_drop_order, inner_cleanup),
        (test_inner_catch, inner_catch),
    ] {
        let cf = module.defined_func(caller_id).unwrap();
        let still_calls = (0..cf.blocks.len()).any(|bi| {
            cf.block_insts(wz_ir::BlockId::from_usize(bi)).any(|iid| {
                let inst = cf.insts[iid.index()];
                matches!(inst.op, wz_ir::Opcode::Call | wz_ir::Opcode::Invoke)
                    && matches!(
                        cf.aux_calls[inst.aux as usize].target,
                        wz_ir::CallTarget::Direct(cid) if cid == callee_id
                    )
            })
        });
        assert!(!still_calls, "SEH callee must be inlined in {caller_id}");
    }

    let (_compiled, coff) = build_coff_object(&module, &[]);

    let dir = {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("wz_seh_inline_{n}_{}", std::process::id()))
    };
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir temp seh dir");
    let obj_path = dir.join("m.obj");
    let cpp_path = dir.join("h.cpp");
    let cpp_obj = dir.join("h.obj");
    let exe_path = dir.join("t.exe");
    std::fs::write(&obj_path, &coff).expect("write m.obj");

    let cpp_src = r#"
#include <stdint.h>
static int64_t g_drops[16];
static int g_ndrops = 0;

extern "C" {
    int64_t test_inlined_drop_order(int64_t code);
    int64_t test_inlined_inner_catch(int64_t code);
    int64_t test_seh_loop(int64_t n, int64_t throw_at);

    int64_t seh_may_throw(int64_t code) {
        if (code != 0) throw (int)code;
        return 42;
    }
    void seh_record_drop(int64_t id) {
        if (g_ndrops < 16) g_drops[g_ndrops++] = id;
    }
}

int main() {
    g_ndrops = 0;
    if (test_inlined_drop_order(0) != 42 || g_ndrops != 0) return 1;

    g_ndrops = 0;
    if (test_inlined_drop_order(1) != 777) return 2;
    if (g_ndrops != 2 || g_drops[0] != 11 || g_drops[1] != 33) return 3;

    g_ndrops = 0;
    if (test_inlined_inner_catch(0) != 42 || g_ndrops != 0) return 4;

    g_ndrops = 0;
    if (test_inlined_inner_catch(1) != 99) return 5;
    if (g_ndrops != 1 || g_drops[0] != 22) return 6;

    // Normal loop: sum 0..10 = 45, no drops.
    g_ndrops = 0;
    if (test_seh_loop(10, 99) != 45 || g_ndrops != 0) return 7;

    // Throw at i = 5: acc = 0+1+2+3+4 = 10, drop 55 runs, returns 510.
    g_ndrops = 0;
    if (test_seh_loop(10, 5) != 510) return 8;
    if (g_ndrops != 1 || g_drops[0] != 55) return 9;

    return 0;
}
"#;
    std::fs::write(&cpp_path, cpp_src).expect("write harness.cpp");

    let cl_out = Command::new("cl.exe")
        .args(["/nologo", "/c", "/EHsc", "/O2", "/MT"])
        .arg(format!("/Fo:{}", cpp_obj.display()))
        .arg(&cpp_path)
        .output()
        .expect("run cl.exe");
    assert!(
        cl_out.status.success(),
        "cl.exe failed:\n{}\n{}",
        String::from_utf8_lossy(&cl_out.stdout),
        String::from_utf8_lossy(&cl_out.stderr)
    );

    let link_out = Command::new("link.exe")
        .args(["/NOLOGO", "/SUBSYSTEM:CONSOLE", "/INCREMENTAL:NO"])
        .arg(format!("/OUT:{}", exe_path.display()))
        .arg(&cpp_obj)
        .arg(&obj_path)
        .args(["libcmt.lib", "libvcruntime.lib", "libucrt.lib", "kernel32.lib"])
        .output()
        .expect("run link.exe");
    assert!(
        link_out.status.success(),
        "link.exe failed:\n{}\n{}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&exe_path).output().expect("run seh_test.exe");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        run_out.status.code(),
        Some(0),
        "native Win64 SEH inlined/loop-layout test failed with exit code {:?}",
        run_out.status.code()
    );
}
