//! Milestone 7C parity tests for `wz-arm64`:
//! 1. H6: Linux AArch64 PIC GOT indirection (`R_AARCH64_ADR_GOT_PAGE` / `R_AARCH64_LD64_GOT_LO12_NC`)
//!    for interposable defined functions & data objects (`External`/`Weak*`/`LinkOnce*` + `Default`),
//!    vs direct PC-relative (`Arm64Page21` + `Arm64PageOff12`) for `Internal`/`Private`/`Hidden`/`Protected`
//!    and non-PIC, while direct `bl` calls keep `Arm64Call26`.
//! 2. H7: AArch64 `PreserveMost`, `Cold`, and `PreserveAll` callee-saved register sets, prologue/epilogue
//!    preservation (`x9..=x15`, 128-bit `q` saves, return-register preservation), DWARF CFI & Mach-O
//!    DWARF fallback, and caller-clobber preservation across call sites.
//! 3. M3: ARM64 inline `asm!` `clobber_abi("efiapi" | "c-unwind" | "system-unwind" | "aapcs64-unwind")`
//!    and symbolic `bl {sym}` calls.

use object::{Object, ObjectSection, RelocationFlags, elf};
use wz_arm64::enc::{A64Inst, AddSubOp, Gpr, PairMode, PairOp, Size, SymRef, encode};
use wz_arm64::regs::{
    callee_saved_gprs_for_cc, callee_saved_vregs_are_128bit, callee_saved_vregs_for_cc,
    caller_clobbers_for_cc, caller_clobbers_for_os_and_cc, pv, px,
};
use wz_arm64::{CompiledModule, ModuleCtx, compile_module};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, DataSection, FuncEntry, FunctionMeta, GlobalRef,
    InstFlags, LaneType, Linkage, Module, ModuleBuilder, Opcode, Signature, TypeId, VecWidth,
    Visibility, verify_module,
};
use wz_obj::{
    CfiOp, DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
    ObjectOptions, RelocKind, SectionKind, SymbolDecl, SymbolKind, UNWIND_ARM64_MODE_DWARF,
    UNWIND_ARM64_MODE_MASK, UnwindRecord, Visibility as ObjVisibility, write_object,
};
use wz_target::{CallingConv, Os, TargetSpec};

fn compile(module: &Module, pic: bool) -> CompiledModule {
    verify_module(module).expect("IR must verify");
    let nf = module.func_index.len();
    let nd = module.data_objects.len();
    let func_syms: Vec<SymRef> = (0..nf as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..nd as u32).map(|i| SymRef(nf as u32 + i)).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &[],
        first_free_sym: (nf + nd) as u32,
        pic,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    compile_module(module, &ctx).expect("wz-arm64 compile_module must succeed")
}

fn words(bytes: &[u8]) -> Vec<u32> {
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. H6 — Linux AArch64 PIC GOT indirection for interposable defined globals
// ---------------------------------------------------------------------------

#[test]
fn linux_arm64_pic_uses_got_for_interposable_defined_globals_and_direct_for_local_or_hidden() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let d_ext_def = mb.add_data("g_ext_default", 8, DataSection::Data, vec![1; 8]);
    let d_weak_def = mb.add_data("g_weak_default", 8, DataSection::Data, vec![2; 8]);
    let d_int_def = mb.add_data("g_internal", 8, DataSection::Data, vec![3; 8]);
    let d_ext_hid = mb.add_data("g_ext_hidden", 8, DataSection::Data, vec![4; 8]);
    let d_ext_prot = mb.add_data("g_ext_protected", 8, DataSection::Data, vec![5; 8]);

    mb.module_mut().data_objects[d_ext_def.index()].linkage = Linkage::External;
    mb.module_mut().data_objects[d_ext_def.index()].visibility = Visibility::Default;
    mb.module_mut().data_objects[d_weak_def.index()].linkage = Linkage::WeakOdr;
    mb.module_mut().data_objects[d_weak_def.index()].visibility = Visibility::Default;
    mb.module_mut().data_objects[d_int_def.index()].linkage = Linkage::Internal;
    mb.module_mut().data_objects[d_int_def.index()].visibility = Visibility::Default;
    mb.module_mut().data_objects[d_ext_hid.index()].linkage = Linkage::External;
    mb.module_mut().data_objects[d_ext_hid.index()].visibility = Visibility::Hidden;
    mb.module_mut().data_objects[d_ext_prot.index()].linkage = Linkage::External;
    mb.module_mut().data_objects[d_ext_prot.index()].visibility = Visibility::Protected;

    let make_fn = |mb: &mut ModuleBuilder, name: &str, linkage: Linkage, visibility: Visibility| {
        let mut meta = FunctionMeta::new(target.features);
        meta.linkage = linkage;
        meta.visibility = visibility;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c = fb.const_int(TypeId::I64, 42);
        fb.ret(&[c]);
        fb.finish();
        fid
    };
    let f_ext_def = make_fn(&mut mb, "fn_ext_default", Linkage::External, Visibility::Default);
    let f_weak_def = make_fn(&mut mb, "fn_weak_default", Linkage::WeakAny, Visibility::Default);
    let f_int_def = make_fn(&mut mb, "fn_internal", Linkage::Internal, Visibility::Default);
    let f_ext_hid = make_fn(&mut mb, "fn_ext_hidden", Linkage::External, Visibility::Hidden);

    let add_data_addr_fn = |mb: &mut ModuleBuilder, name: &str, did| {
        let fid = mb.declare_function(name, vec![], vec![TypeId::PTR], CallingConv::C);
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_data(did);
        fb.ret(&[p]);
        fb.finish();
        fid
    };
    let add_func_addr_fn = |mb: &mut ModuleBuilder, name: &str, target_fid| {
        let fid = mb.declare_function(name, vec![], vec![TypeId::PTR], CallingConv::C);
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_func(target_fid);
        fb.ret(&[p]);
        fb.finish();
        fid
    };

    let get_d_ext = add_data_addr_fn(&mut mb, "get_d_ext", d_ext_def);
    let get_d_weak = add_data_addr_fn(&mut mb, "get_d_weak", d_weak_def);
    let get_d_int = add_data_addr_fn(&mut mb, "get_d_int", d_int_def);
    let get_d_hid = add_data_addr_fn(&mut mb, "get_d_hid", d_ext_hid);
    let get_d_prot = add_data_addr_fn(&mut mb, "get_d_prot", d_ext_prot);

    let get_f_ext = add_func_addr_fn(&mut mb, "get_f_ext", f_ext_def);
    let get_f_weak = add_func_addr_fn(&mut mb, "get_f_weak", f_weak_def);
    let get_f_int = add_func_addr_fn(&mut mb, "get_f_int", f_int_def);
    let get_f_hid = add_func_addr_fn(&mut mb, "get_f_hid", f_ext_hid);

    // Direct `bl` call to an interposable external defined function must still use `Arm64Call26`.
    let call_ext = mb.declare_function("call_ext", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(call_ext);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v = fb.call(f_ext_def, &[], TypeId::I64, None, None).unwrap();
        fb.ret(&[v]);
        fb.finish();
    }

    let module = mb.finish();

    // 1. PIC mode (`pic = true`): interposable globals use GOT; local/hidden/protected use direct.
    let compiled_pic = compile(&module, true);
    let relocs_of = |cm: &CompiledModule, fid| -> Vec<RelocKind> {
        cm.functions
            .iter()
            .find(|cf| cf.func == fid)
            .unwrap()
            .relocs
            .iter()
            .map(|r| r.kind)
            .collect()
    };

    for (name, fid) in [
        ("d_ext_def", get_d_ext),
        ("d_weak_def", get_d_weak),
        ("f_ext_def", get_f_ext),
        ("f_weak_def", get_f_weak),
    ] {
        let kinds = relocs_of(&compiled_pic, fid);
        assert_eq!(
            kinds,
            vec![RelocKind::Arm64GotLoadPage21, RelocKind::Arm64GotLoadPageOff12],
            "{name} under ELF PIC must use GOT relocations"
        );
    }

    for (name, fid) in [
        ("d_int_def", get_d_int),
        ("d_ext_hid", get_d_hid),
        ("d_ext_prot", get_d_prot),
        ("f_int_def", get_f_int),
        ("f_ext_hid", get_f_hid),
    ] {
        let kinds = relocs_of(&compiled_pic, fid);
        assert_eq!(
            kinds,
            vec![RelocKind::Arm64Page21, RelocKind::Arm64PageOff12],
            "{name} under ELF PIC must use direct PC-relative relocations"
        );
    }

    assert_eq!(
        relocs_of(&compiled_pic, call_ext),
        vec![RelocKind::Arm64Call26],
        "direct call to interposable ELF function must use Arm64Call26 (PLT)"
    );

    // 2. Serialize to ELF64 via `wz-obj` and verify ELF relocation codes match `R_AARCH64_ADR_GOT_PAGE`
    //    and `R_AARCH64_LD64_GOT_LO12_NC`.
    let mut obj = ObjectModule::new(target);
    let nf = module.func_index.len() as u32;
    for (idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Defined(fi) = *entry else { continue };
        let f = &module.functions[fi as usize];
        let cf = compiled_pic.functions.iter().find(|c| c.func == f.id).unwrap();
        let linkage = match f.meta.linkage {
            Linkage::Internal | Linkage::Private => ObjLinkage::Local,
            Linkage::WeakAny | Linkage::WeakOdr => ObjLinkage::Weak,
            _ => ObjLinkage::Global,
        };
        let visibility = match f.meta.visibility {
            Visibility::Default => ObjVisibility::Default,
            Visibility::Hidden => ObjVisibility::Hidden,
            Visibility::Protected => ObjVisibility::Protected,
        };
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(idx as u32),
                name: f.name.clone(),
                linkage,
                visibility,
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
    for (i, d) in module.data_objects.iter().enumerate() {
        let linkage = match d.linkage {
            Linkage::Internal | Linkage::Private => ObjLinkage::Local,
            Linkage::WeakAny | Linkage::WeakOdr => ObjLinkage::Weak,
            _ => ObjLinkage::Global,
        };
        let visibility = match d.visibility {
            Visibility::Default => ObjVisibility::Default,
            Visibility::Hidden => ObjVisibility::Hidden,
            Visibility::Protected => ObjVisibility::Protected,
        };
        obj.data.push(DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(nf + i as u32),
                name: d.name.clone(),
                linkage,
                visibility,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Data,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align,
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }
    let elf_bytes = write_object(&target, &obj, &ObjectOptions::default()).unwrap();
    let parsed = object::File::parse(&*elf_bytes).unwrap();
    let text = parsed.section_by_name(".text").unwrap();
    let elf_rtypes: Vec<u32> = text
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => r_type,
            other => panic!("expected ELF relocation, got {other:?}"),
        })
        .collect();
    assert!(elf_rtypes.contains(&elf::R_AARCH64_ADR_GOT_PAGE));
    assert!(elf_rtypes.contains(&elf::R_AARCH64_LD64_GOT_LO12_NC));
    assert!(elf_rtypes.contains(&elf::R_AARCH64_ADR_PREL_PG_HI21));
    assert!(elf_rtypes.contains(&elf::R_AARCH64_CALL26));

    // 3. Non-PIC mode (`pic = false`): defined external globals still use direct PC-rel.
    let compiled_nopic = compile(&module, false);
    assert_eq!(
        relocs_of(&compiled_nopic, get_d_ext),
        vec![RelocKind::Arm64Page21, RelocKind::Arm64PageOff12],
        "non-PIC ELF should stay direct PC-relative"
    );
}

// ---------------------------------------------------------------------------
// 2. H7 — PreserveMost / Cold / PreserveAll CSRs & caller-clobber preservation
// ---------------------------------------------------------------------------

#[test]
fn aarch64_cc_csr_and_caller_clobber_tables_match_contract() {
    // Standard C/AAPCS64: x19..=x28, d8..=d15 (64-bit).
    assert_eq!(callee_saved_gprs_for_cc(CallingConv::C), &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28]);
    assert_eq!(callee_saved_vregs_for_cc(CallingConv::C), &[8, 9, 10, 11, 12, 13, 14, 15]);
    assert!(!callee_saved_vregs_are_128bit(CallingConv::C));

    // PreserveMost / Cold / PreserveAll: x9..=x15 added to CSR GPRs and removed from caller clobbers.
    for cc in [CallingConv::PreserveMost, CallingConv::Cold, CallingConv::PreserveAll] {
        let cs_gprs = callee_saved_gprs_for_cc(cc);
        for r in 9..=15u8 {
            assert!(cs_gprs.contains(&r), "{cc:?} must preserve x{r}");
        }
        for r in 19..=28u8 {
            assert!(cs_gprs.contains(&r), "{cc:?} must preserve x{r}");
        }
        let clobbers = caller_clobbers_for_cc(cc);
        for r in 9..=15u8 {
            assert!(!clobbers.contains(px(r)), "{cc:?} call must not clobber x{r}");
        }
        assert!(clobbers.contains(px(0)));
        assert!(clobbers.contains(px(8)));
        assert!(caller_clobbers_for_os_and_cc(Os::Linux, cc).contains(px(18)));
        assert!(!caller_clobbers_for_os_and_cc(Os::MacOs, cc).contains(px(18)));
    }

    assert!(!callee_saved_vregs_are_128bit(CallingConv::PreserveMost));
    assert!(callee_saved_vregs_are_128bit(CallingConv::Cold));
    assert!(callee_saved_vregs_are_128bit(CallingConv::PreserveAll));

    let pa_vregs = callee_saved_vregs_for_cc(CallingConv::PreserveAll);
    for v in 0..=31u8 {
        assert!(pa_vregs.contains(&v), "PreserveAll must list v{v} as callee-saved");
    }
    let pa_clobbers = caller_clobbers_for_cc(CallingConv::PreserveAll);
    for v in 0..=30u8 {
        assert!(!pa_clobbers.contains(pv(v)), "PreserveAll base clobbers must not clobber v{v}");
    }
}

fn saved_registers(unwind: &UnwindRecord) -> Vec<u16> {
    let ops = match unwind {
        UnwindRecord::DwarfCfi { cfi_ops, .. } => cfi_ops,
        UnwindRecord::MachoCompact { encoding, fallback_cfi, .. } => {
            const SAVED_PAIRS: u32 = 0xFFF;
            assert_eq!(encoding & SAVED_PAIRS, 0, "compact unwind lists saved pairs: {encoding:#x}");
            match fallback_cfi {
                Some(ops) => ops,
                None => return Vec::new(),
            }
        }
        other => panic!("unexpected unwind record: {other:?}"),
    };
    ops.iter()
        .filter_map(|op| match op {
            CfiOp::Offset { reg, .. } if !matches!(reg, 29 | 30) => Some(*reg),
            _ => None,
        })
        .collect()
}

#[test]
fn aarch64_preserve_none_saves_nothing_and_its_callers_save_everything() {
    let cc = CallingConv::PreserveNone;
    assert!(callee_saved_gprs_for_cc(cc).is_empty());
    assert!(callee_saved_vregs_for_cc(cc).is_empty());
    let clobbers = caller_clobbers_for_cc(cc);
    for r in (0..=15u8).chain(19..=28) {
        assert!(clobbers.contains(px(r)), "a call must clobber x{r}");
    }
    for v in 0..=30u8 {
        assert!(clobbers.contains(pv(v)), "a call must clobber v{v}");
    }

    for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse(triple).unwrap());
        let helper = mb.declare_extern(
            "helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let params = vec![TypeId::I64; 9];
        let handler = mb.declare_function("handler", params.clone(), vec![TypeId::I64], cc);
        {
            let mut fb = mb.build_function(handler);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let args: Vec<_> = (0..9).map(|i| fb.param(i)).collect();
            let mut sum = fb.call(helper, &[args[0]], TypeId::I64, None, None).unwrap();
            for &arg in &args {
                sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, arg);
            }
            fb.ret(&[sum]);
            fb.finish();
        }
        let caller =
            mb.declare_function("caller", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(caller);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let r = fb.call(handler, &[a; 9], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let compiled = compile(&mb.finish(), true);
        let find = |id| compiled.functions.iter().find(|c| c.func == id).unwrap();

        let saved = saved_registers(&find(handler).unwind);
        assert!(saved.is_empty(), "{triple}: a preserve-none function saved {saved:?}");
        let code = words(&find(handler).bytes);
        let spills = code.iter().filter(|&&w| w & 0xFFC0_03E0 == 0xF900_03E0).count();
        assert_eq!(spills, 0, "{triple}: arguments must survive a C call in their registers");

        let UnwindRecord::DwarfCfi { cfi_ops, .. } = &find(caller).unwind else {
            continue;
        };
        for r in 19..=28u16 {
            assert!(
                cfi_ops.iter().any(|op| matches!(op, CfiOp::Offset { reg, .. } if *reg == r)),
                "{triple}: a C caller must save x{r}"
            );
        }
    }
}

#[test]
fn aarch64_preserve_most_cold_and_preserve_all_save_csrs_and_preserve_return_regs() {
    for triple in [
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "aarch64-pc-windows-msvc",
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_c = mb.declare_extern(
            "ext_c_helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        // PreserveMost function calling a C helper: C helper clobbers x9..=x15,
        // so PreserveMost callee MUST save & restore x9..=x15!
        let f_pm = mb.declare_function(
            "pm_callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::PreserveMost,
        );
        {
            let mut fb = mb.build_function(f_pm);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let r = fb.call(ext_c, &[a], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // Cold function calling a C helper (preserves x9..=x15 and 128-bit q8..=q15).
        let f_cold = mb.declare_function(
            "cold_callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Cold,
        );
        {
            let mut fb = mb.build_function(f_cold);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let r = fb.call(ext_c, &[a], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // PreserveAll function returning `f64` in `v0` while calling a C helper:
        // must save/restore x9..=x15 and v1..=v31 (128-bit `q`), and MUST NOT overwrite return reg `v0`!
        let f_pa = mb.declare_function(
            "pa_callee_f64",
            vec![TypeId::I64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::PreserveAll,
        );
        {
            let mut fb = mb.build_function(f_pa);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let x = fb.param(1);
            let _ = fb.call(ext_c, &[a], TypeId::I64, None, None).unwrap();
            let one = fb.const_f64(1.0);
            let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, x, one);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Caller exercising PreserveMost and PreserveAll call sites with live values across calls.
        let v4f32 = TypeId::vec(VecWidth::V128, LaneType::F32);
        let f_caller = mb.declare_function(
            "caller_fn",
            vec![TypeId::I64, TypeId::F64, v4f32],
            vec![TypeId::F64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(f_caller);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let x = fb.param(1);
            let v = fb.param(2);
            let r1 = fb.call(f_pm, &[a], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(f_cold, &[r1], TypeId::I64, None, None).unwrap();
            let r3 = fb.call(f_pa, &[r2, x], TypeId::F64, None, None).unwrap();
            let lane0 = fb.vec_extract_lane(v, 0);
            let lane0_f64 = fb.cast(Opcode::FPExt, lane0, TypeId::F64);
            let out = fb.binop(Opcode::FAdd, InstFlags::NONE, r3, lane0_f64);
            fb.ret(&[out]);
            fb.finish();
        }

        let module = mb.finish();
        let compiled = compile(&module, true);

        let cf_pm = compiled.functions.iter().find(|c| c.func == f_pm).unwrap();
        let cf_pa = compiled.functions.iter().find(|c| c.func == f_pa).unwrap();

        // Check `x9..=x15` saves in PreserveMost:
        // On ELF/Mach-O, check DWARF CFI records Offset for x9..=x15; on Mach-O also verify DWARF mode!
        match &cf_pm.unwind {
            UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                for r in 9..=15u16 {
                    assert!(
                        cfi_ops.iter().any(|op| matches!(op, CfiOp::Offset { reg, .. } if *reg == r)),
                        "{triple}: PreserveMost DWARF CFI must save x{r}, ops={cfi_ops:?}"
                    );
                }
            }
            UnwindRecord::MachoCompact { encoding, fallback_cfi, .. } => {
                assert_eq!(
                    encoding & UNWIND_ARM64_MODE_MASK,
                    UNWIND_ARM64_MODE_DWARF,
                    "Mach-O PreserveMost saving x9..=x15 must fall back to DWARF CFI"
                );
                let ops = fallback_cfi.as_ref().expect("Mach-O DWARF CFI");
                for r in 9..=15u16 {
                    assert!(
                        ops.iter().any(|op| matches!(op, CfiOp::Offset { reg, .. } if *reg == r)),
                        "{triple}: PreserveMost Mach-O DWARF CFI must save x{r}"
                    );
                }
            }
            UnwindRecord::WinArm64Unwind { .. } => {
                // Verify prologue emits `stp x9, x10, [sp, #-16]!` on Windows ARM64.
                let stp_x9_x10 = encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::new(9),
                    rt2: Gpr::new(10),
                    rn: Gpr::SP,
                    mode: PairMode::PreIndex,
                    offset: -16,
                });
                assert!(
                    words(&cf_pm.bytes).contains(&stp_x9_x10),
                    "Windows PreserveMost must save x9/x10"
                );
            }
            other => panic!("unexpected unwind record: {other:?}"),
        }

        // Check PreserveAll returning `f64` in `v0` saves `v1` (DWARF reg 65) and `v16` (80)
        // and does NOT save/restore return reg `v0` (DWARF reg 64)!
        match &cf_pa.unwind {
            UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                assert!(
                    !cfi_ops.iter().any(|op| matches!(op, CfiOp::Offset { reg: 64, .. })),
                    "{triple}: PreserveAll returning f64 must NOT save/restore v0 (DWARF 64)"
                );
                assert!(
                    cfi_ops.iter().any(|op| matches!(op, CfiOp::Offset { reg: 65, .. })),
                    "{triple}: PreserveAll calling C must save v1 (DWARF 65)"
                );
                assert!(
                    cfi_ops.iter().any(|op| matches!(op, CfiOp::Offset { reg: 80, .. })),
                    "{triple}: PreserveAll calling C must save v16 (DWARF 80)"
                );
            }
            UnwindRecord::MachoCompact { encoding, fallback_cfi, .. } => {
                assert_eq!(encoding & UNWIND_ARM64_MODE_MASK, UNWIND_ARM64_MODE_DWARF);
                let ops = fallback_cfi.as_ref().expect("Mach-O DWARF CFI");
                assert!(!ops.iter().any(|op| matches!(op, CfiOp::Offset { reg: 64, .. })));
                assert!(ops.iter().any(|op| matches!(op, CfiOp::Offset { reg: 65, .. })));
            }
            UnwindRecord::WinArm64Unwind { .. } => {
                // Verify prologue allocates CSR area for x9..x15 + q saves (`sub sp, x29, #csr`).
                let ws = words(&cf_pa.bytes);
                let has_sub_sp_fp = ws.iter().any(|&w| {
                    // `sub sp, x29, #imm` has op = 0xD10003BF mask 0xFF8003FF
                    (w & 0xFF80_03FF)
                        == (encode(&A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::FP, 16))
                            & 0xFF80_03FF)
                });
                assert!(has_sub_sp_fp, "Windows PreserveAll epilogue must restore sp from x29");
            }
            other => panic!("unexpected unwind record: {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. M3 — ARM64 inline asm `clobber_abi` parity & `bl {sym}`
// ---------------------------------------------------------------------------

#[test]
fn arm64_inline_asm_supports_unwind_efiapi_clobber_abis_and_bl_sym() {
    for (triple, expected_bl_reloc) in [
        ("aarch64-unknown-linux-gnu", RelocKind::Arm64Call26),
        ("aarch64-apple-darwin", RelocKind::Arm64Call26),
        ("aarch64-pc-windows-msvc", RelocKind::CoffArm64Branch26),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let callee = mb.declare_extern(
            "asm_target_fn",
            Signature::new(vec![], vec![], CallingConv::C),
        );

        for clob_abi in ["c-unwind", "system-unwind", "aapcs64-unwind", "efiapi"] {
            let fid = mb.declare_function(
                format!("call_via_{}", clob_abi.replace('-', "_")),
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::C,
            );
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            fb.inline_asm(
                AsmData {
                    template: "bl ${0}".into(),
                    operands: vec![AsmOperandKind::Sym(GlobalRef::Func(callee))],
                    clobbers: vec![clob_abi.into()],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[x]);
            fb.finish();
        }

        let module = mb.finish();
        let compiled = compile(&module, true);
        assert_eq!(compiled.functions.len(), 4);
        for cf in &compiled.functions {
            assert!(
                cf.relocs
                    .iter()
                    .any(|r| r.kind == expected_bl_reloc && r.symbol == ObjSymbolId(callee.index() as u32)),
                "{triple}: expected {expected_bl_reloc:?} relocation for `bl ${{0}}`, got {:?}",
                cf.relocs
            );
            assert!(
                words(&cf.bytes).contains(&encode(&A64Inst::Bl { offset: 0 })),
                "{triple}: expected encoded `bl #0` instruction word"
            );
        }
    }
}
