//! Verification tests for Milestone 2C in `wz-arm64`:
//! - Linux AArch64 General-Dynamic TLS (`TLSDESC`): exact 6-instruction sequence,
//!   all 4 `R_AARCH64_TLSDESC_*` relocations, `mrs x1, tpidr_el0`, `x30`/`lr` save &
//!   restore in leaf functions, and accurate `{x0, x1}` register-clobber modeling.
//! - Linux AArch64 inline 4 KiB page-touch stack probing (`>= 4096` B): unrolled path
//!   (`4096`, `8192`, `4096 + rem`) and looped path (`32768`, `32768 + rem`), exact
//!   extended-register `sub`/`subs` and backward `b.ne`, exact DWARF CFI, and zero
//!   undefined `__chkstk` / `__chkstk_darwin` helper symbols.
//! - Unchanged Darwin (`__chkstk_darwin`) and Windows (`__chkstk`) stack probing,
//!   and unchanged Linux ELF64 `Auto` (`LE`/`IE`) TLS behavior.

use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags};
use wz_arm64::enc::{
    A64Inst, AddSubOp, AddrMode, Cond, Extend, Gpr, LdStOp, MovWideOp, Size, SymRef, SysReg,
    encode,
};
use wz_arm64::regs::{pv, px, tlsdesc_clobbers};
use wz_arm64::{
    CompiledModule, ElfTlsModel, ModuleCtx, compile_module, compile_module_with_tls_model,
};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, DataSection, FuncEntry, FunctionBuilder, Module,
    Signature, StackSlot, TypeId, verify_module,
};
use wz_obj::{
    CfiOp, DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
    ObjectOptions, RelocKind, SectionKind, SymbolDecl, SymbolKind, UnwindRecord,
    Visibility as ObjVisibility, write_object,
};
use wz_target::{OptLevel, TargetSpec};

fn words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "AArch64 code size must be 4-byte aligned");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn compile_and_emit_obj(
    module: &Module,
    extern_data: &[bool],
    pic: bool,
    opt_level: OptLevel,
    tls_model: ElfTlsModel,
) -> (CompiledModule, Vec<u8>) {
    verify_module(module).expect("test IR must verify");
    let n_funcs = module.func_index.len();
    let n_data = module.data_objects.len();
    let func_syms: Vec<SymRef> = (0..n_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = ((n_funcs as u32)..((n_funcs + n_data) as u32))
        .map(SymRef)
        .collect();
    let first_free_sym = (n_funcs + n_data) as u32;

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data,
        first_free_sym,
        pic,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = if tls_model == ElfTlsModel::Auto && opt_level == OptLevel::Default {
        compile_module(module, &ctx)
    } else {
        compile_module_with_tls_model(module, &ctx, opt_level, tls_model)
    }
    .expect("wz-arm64 compilation must succeed");

    let mut obj = ObjectModule::new(module.target);
    let opts = ObjectOptions::default();

    for (idx, entry) in module.func_index.iter().enumerate() {
        if let FuncEntry::Extern(ei) = *entry {
            let ext = &module.extern_funcs[ei as usize];
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(func_syms[idx].0),
                name: ext.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
        }
    }

    let mut cf_by_func: Vec<Option<&wz_arm64::CompiledFunction>> = vec![None; n_funcs];
    for cf in &compiled.functions {
        cf_by_func[cf.func.index()] = Some(cf);
    }
    for (idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Defined(fi) = *entry else {
            continue;
        };
        let f = &module.functions[fi as usize];
        let cf = cf_by_func[idx].expect("compiled function");
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(func_syms[idx].0),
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

    for (idx, d) in module.data_objects.iter().enumerate() {
        let is_ext = extern_data.get(idx).copied().unwrap_or(false);
        let sym_kind = if d.section == DataSection::Tls {
            SymbolKind::Tls
        } else {
            SymbolKind::Data
        };
        if is_ext {
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(data_syms[idx].0),
                name: d.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: sym_kind,
                weak_import: false,
                verbatim_name: false,
            });
        } else {
            let sec = match d.section {
                DataSection::Tls => SectionKind::TlsData,
                DataSection::Rodata => SectionKind::Rodata,
                DataSection::Bss => SectionKind::Bss,
                _ => SectionKind::Data,
            };
            let (bytes, zero_fill) = if sec == SectionKind::Bss {
                (Vec::new(), d.bytes.len() as u64)
            } else {
                (d.bytes.clone(), 0)
            };
            obj.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(data_syms[idx].0),
                    name: d.name.clone(),
                    linkage: ObjLinkage::Global,
                    visibility: ObjVisibility::Default,
                    kind: sym_kind,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: sec,
                bytes,
                zero_fill_len: zero_fill,
                align: d.align.max(1),
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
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

    let obj_bytes = write_object(&module.target, &obj, &opts).expect("write_object must succeed");
    (compiled, obj_bytes)
}

fn build_large_frame_leaf_module(triple: &str, slot_bytes: u32) -> Module {
    let target = TargetSpec::parse(triple).unwrap();
    let cc = target.default_c_call_conv();
    let mut m = Module::new(target);
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let fid = m.define_function("leaf_large_frame", sig, None);
    let f = m.defined_func_mut(fid).unwrap();
    let slot = f.create_slot(StackSlot::new(slot_bytes, 16));
    let entry = f.create_block();
    let x = f.params[0];
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);
    let ptr = b.addr_of_slot(slot);
    b.store(ptr, x, 8);
    let loaded = b.load(ptr, TypeId::I64, 8);
    b.ret(&[loaded]);
    m
}

// ---------------------------------------------------------------------------
// 1. Linux AArch64 Dynamic TLS (TLSDESC)
// ---------------------------------------------------------------------------

#[test]
fn linux_elf64_tlsdesc_emits_all_four_relocs_mrs_tpidr_and_saves_lr_in_leaf() {
    let expected_adrp = encode(&A64Inst::Adrp {
        rd: Gpr::new(0),
        pages: 0,
    });
    let expected_ldr = encode(&A64Inst::LoadStore {
        op: LdStOp::LdrX,
        rt: Gpr::new(1),
        rn: Gpr::new(0),
        mode: AddrMode::Scaled(0),
    });
    let expected_add = encode(&A64Inst::add_imm(
        AddSubOp::Add,
        Size::X,
        Gpr::new(0),
        Gpr::new(0),
        0,
    ));
    let expected_blr = encode(&A64Inst::Blr { rn: Gpr::new(1) });
    let expected_mrs = encode(&A64Inst::Mrs {
        rt: Gpr::new(1),
        reg: SysReg::TpidrEl0,
    });
    assert_eq!(expected_adrp, 0x9000_0000);
    assert_eq!(expected_ldr, 0xF940_0001);
    assert_eq!(expected_add, 0x9100_0000);
    assert_eq!(expected_blr, 0xD63F_0020);
    assert_eq!(expected_mrs, 0xD53B_D041);

    for triple in ["aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
        for is_extern in [false, true] {
            for opt_level in [OptLevel::None, OptLevel::Default] {
                let target = TargetSpec::parse(triple).unwrap();
                let cc = target.default_c_call_conv();
                let mut m = Module::new(target);
                let tls_var = m.add_data_object("dyn_tls_var", 8, DataSection::Tls, vec![0; 8]);
                let sig = Signature::new(vec![], vec![TypeId::I64], cc);
                let fid = m.define_function("read_tls_gd", sig, None);
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let mut b = FunctionBuilder::new(f);
                b.switch_to_block(entry);
                let ptr = b.addr_of_data(tls_var);
                let val = b.load(ptr, TypeId::I64, 8);
                b.ret(&[val]);

                let (compiled, obj_bytes) = compile_and_emit_obj(
                    &m,
                    &[is_extern],
                    true,
                    opt_level,
                    ElfTlsModel::GeneralDynamic,
                );
                let cf = &compiled.functions[0];
                let insns = words(&cf.bytes);

                // Verify all 4 wz_obj TLSDESC relocations appear consecutively at 4-byte steps.
                assert_eq!(
                    cf.relocs.len(),
                    4,
                    "{triple} extern={is_extern} opt={opt_level:?}: expected 4 TLSDESC relocs, got {:?}",
                    cf.relocs
                );
                let base_off = cf.relocs[0].offset;
                assert_eq!(cf.relocs[0].kind, RelocKind::Arm64TlsGdPage21);
                assert_eq!(cf.relocs[1].kind, RelocKind::Arm64TlsGdPageOff12);
                assert_eq!(cf.relocs[2].kind, RelocKind::Arm64TlsGdAddLo12);
                assert_eq!(cf.relocs[3].kind, RelocKind::Arm64TlsGdCall);
                for (k, r) in cf.relocs.iter().enumerate() {
                    assert_eq!(r.offset, base_off + (k as u32) * 4);
                    assert_eq!(r.addend, 0);
                }

                // Verify the exact 6-instruction TLSDESC sequence at base_off.
                let widx = (base_off / 4) as usize;
                assert_eq!(insns[widx], expected_adrp, "inst 0 must be adrp x0, :tlsdesc:sym");
                assert_eq!(insns[widx + 1], expected_ldr, "inst 1 must be ldr x1, [x0, #:tlsdesc_lo12:sym]");
                assert_eq!(insns[widx + 2], expected_add, "inst 2 must be add x0, x0, #:tlsdesc_lo12:sym");
                assert_eq!(insns[widx + 3], expected_blr, "inst 3 must be blr x1");
                assert_eq!(insns[widx + 4], expected_mrs, "inst 4 must be mrs x1, tpidr_el0");
                assert_eq!(
                    insns[widx + 5] & 0xFFFF_FFE0,
                    0x8B00_0020,
                    "inst 5 must be `add xD, x1, x0`, got {:#010x}",
                    insns[widx + 5]
                );

                // Verify leaf function still saves & restores x29/x30 (lr) because blr clobbers lr.
                let has_stp_fplr = insns.iter().any(|&w| {
                    let m = w & 0xFFC0_7FFF;
                    m == 0xA900_7BFD || m == 0xA980_7BFD
                });
                let has_ldp_fplr = insns.iter().any(|&w| {
                    let m = w & 0xFFC0_7FFF;
                    m == 0xA8C0_7BFD || m == 0xA940_7BFD
                });
                assert!(
                    has_stp_fplr,
                    "{triple} opt={opt_level:?}: leaf TLSDESC function must save x29/x30: {insns:#x?}"
                );
                assert!(
                    has_ldp_fplr,
                    "{triple} opt={opt_level:?}: leaf TLSDESC function must restore x29/x30: {insns:#x?}"
                );
                match &cf.unwind {
                    UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                        assert!(
                            cfi_ops.contains(&CfiOp::Offset {
                                reg: 30,
                                offset: -8,
                            }),
                            "expected DWARF CFI LR save offset for leaf TLSDESC fn: {cfi_ops:?}"
                        );
                    }
                    other => panic!("expected DwarfCfi on Linux, got {other:?}"),
                }

                // Parse emitted ELF64 and verify all 4 R_AARCH64_TLSDESC_* relocation codes.
                let file = object::File::parse(obj_bytes.as_slice()).expect("valid ELF64");
                let text = file.section_by_name(".text").expect(".text section");
                let rtypes: Vec<u32> = text
                    .relocations()
                    .filter_map(|(_, r)| match r.flags() {
                        RelocationFlags::Elf { r_type } => Some(r_type),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    rtypes.as_slice(),
                    &[
                        object::elf::R_AARCH64_TLSDESC_ADR_PAGE21,
                        object::elf::R_AARCH64_TLSDESC_LD64_LO12,
                        object::elf::R_AARCH64_TLSDESC_ADD_LO12,
                        object::elf::R_AARCH64_TLSDESC_CALL,
                    ],
                    "expected exact ELF TLSDESC relocations for {triple}"
                );
            }
        }
    }
}

#[test]
fn linux_elf64_tlsdesc_clobbers_only_x0_and_x1_and_preserves_other_regs() {
    // Check register-clobber set directly.
    let clob = tlsdesc_clobbers();
    assert!(clob.contains(px(0)));
    assert!(clob.contains(px(1)));
    for r in 2..=28 {
        assert!(!clob.contains(px(r)), "TLSDESC must preserve x{r}");
    }
    for r in 0..=30 {
        assert!(!clob.contains(pv(r)), "TLSDESC must preserve v{r}");
    }

    // Pin live values in x9 (caller-saved GPR) and keep x0/x1 arguments live across TLSDESC.
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = target.default_c_call_conv();
    let mut m = Module::new(target);
    let tls_var = m.add_data_object("shared_tls_counter", 8, DataSection::Tls, vec![0; 8]);
    let sig = Signature::new(vec![TypeId::I64, TypeId::I64, TypeId::I64], vec![TypeId::I64], cc);
    let fid = m.define_function("tlsdesc_preserves_x9", sig, None);
    let f = m.defined_func_mut(fid).unwrap();
    let entry = f.create_block();
    let (p0, p1, p2) = (f.params[0], f.params[1], f.params[2]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);

    let v_in_x9 = b
        .inline_asm(
            AsmData {
                template: "mov {0}, {1}".to_owned(),
                operands: vec![
                    AsmOperandKind::Out {
                        constraint: "x9".to_owned(),
                        ty: TypeId::I64,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: p2,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::I64,
        )
        .unwrap();

    let tls_ptr = b.addr_of_data(tls_var);
    let tls_val = b.load(tls_ptr, TypeId::I64, 8);

    let sum_x9 = b
        .inline_asm(
            AsmData {
                template: "add {0}, {1}, {2}".to_owned(),
                operands: vec![
                    AsmOperandKind::Out {
                        constraint: "reg".to_owned(),
                        ty: TypeId::I64,
                    },
                    AsmOperandKind::In {
                        constraint: "x9".to_owned(),
                        value: v_in_x9,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: tls_val,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::I64,
        )
        .unwrap();
    let s1 = b.add(sum_x9, p0);
    let s2 = b.add(s1, p1);
    b.ret(&[s2]);

    // `verify_regalloc: true` inside compile_and_emit_obj proves x0/x1 are saved while x9 survives.
    let (compiled, _obj_bytes) = compile_and_emit_obj(
        &m,
        &[true],
        true,
        OptLevel::Default,
        ElfTlsModel::GeneralDynamic,
    );
    let insns = words(&compiled.functions[0].bytes);
    // Verify x9 is NOT spilled across TLSDESC (no `str x9, [sp, #imm]`).
    let str_x9_sp = insns.iter().any(|&w| (w & 0xFFC0_03FF) == 0xF900_03E9);
    assert!(
        !str_x9_sp,
        "x9 should be preserved directly across TLSDESC without spilling: {insns:#x?}"
    );
}

#[test]
fn linux_elf64_tls_auto_le_and_ie_remain_unchanged() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = target.default_c_call_conv();

    // Auto + !pic + !extern -> Local-Exec
    let mut m_le = Module::new(target);
    let tls_le = m_le.add_data_object("auto_le_var", 8, DataSection::Tls, vec![0; 8]);
    let fid = m_le.define_function("read_le", Signature::new(vec![], vec![TypeId::I64], cc), None);
    let f = m_le.defined_func_mut(fid).unwrap();
    let entry = f.create_block();
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);
    let ptr = b.addr_of_data(tls_le);
    let val = b.load(ptr, TypeId::I64, 8);
    b.ret(&[val]);

    let (c_le, _) = compile_and_emit_obj(&m_le, &[false], false, OptLevel::Default, ElfTlsModel::Auto);
    assert!(c_le.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsLeHi12));
    assert!(c_le.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsLeLo12));

    // Auto + !pic + extern -> Initial-Exec
    let (c_ie, _) = compile_and_emit_obj(&m_le, &[true], false, OptLevel::Default, ElfTlsModel::Auto);
    assert!(c_ie.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsIePage21));
    assert!(c_ie.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsIePageOff12));

    // Auto + pic -> General-Dynamic (TLSDESC)
    let (c_gd, _) = compile_and_emit_obj(&m_le, &[true], true, OptLevel::Default, ElfTlsModel::Auto);
    assert!(c_gd.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsGdPage21));
    assert!(c_gd.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsGdPageOff12));
    assert!(c_gd.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsGdAddLo12));
    assert!(c_gd.functions[0].relocs.iter().any(|r| r.kind == RelocKind::Arm64TlsGdCall));
}

// ---------------------------------------------------------------------------
// 2. Linux AArch64 Inline Stack Probing (`>= 4096` B)
// ---------------------------------------------------------------------------

#[test]
fn linux_arm64_stack_probe_unrolled_4096_8192_and_remainder() {
    const SUB_SP_4096: u32 = 0xD140_07FF;
    const STR_XZR_SP: u32 = 0xF900_03FF;
    const CMP_SP_X16: u32 = 0xEB30_63FF;

    // Cross-check encoder constants directly.
    assert_eq!(
        encode(&A64Inst::AddSubImm {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: Gpr::SP,
            rn: Gpr::SP,
            imm12: 1,
            lsl12: true,
        }),
        SUB_SP_4096
    );
    assert_eq!(
        encode(&A64Inst::LoadStore {
            op: LdStOp::StrX,
            rt: Gpr::ZR,
            rn: Gpr::SP,
            mode: AddrMode::Scaled(0),
        }),
        STR_XZR_SP
    );

    let expected_cfi = [
        CfiOp::AdvanceLoc(4),
        CfiOp::DefCfaOffset(16),
        CfiOp::Offset {
            reg: 29,
            offset: -16,
        },
        CfiOp::Offset {
            reg: 30,
            offset: -8,
        },
        CfiOp::AdvanceLoc(4),
        CfiOp::DefCfaRegister(29),
    ];

    for triple in ["aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
        for (slot_bytes, full_pages, rem) in [(4096u32, 1usize, 0u16), (8192, 2, 0), (4160, 1, 64)] {
            let m = build_large_frame_leaf_module(triple, slot_bytes);
            let (compiled, obj_bytes) =
                compile_and_emit_obj(&m, &[], true, OptLevel::Default, ElfTlsModel::Auto);

            // Must NEVER request `__chkstk` or `__chkstk_darwin`.
            assert!(
                compiled
                    .helper_externs
                    .iter()
                    .all(|h| h.name != "__chkstk" && h.name != "__chkstk_darwin"),
                "{triple} ({slot_bytes}B): unexpected chkstk helper: {:?}",
                compiled.helper_externs
            );

            let cf = &compiled.functions[0];
            assert!(
                cf.relocs.is_empty(),
                "{triple} ({slot_bytes}B): inline stack probe must emit zero relocs, got {:?}",
                cf.relocs
            );

            let insns = words(&cf.bytes);
            let mut expected_probe = Vec::new();
            for _ in 0..full_pages {
                expected_probe.push(SUB_SP_4096);
                expected_probe.push(STR_XZR_SP);
            }
            if rem > 0 {
                expected_probe.push(encode(&A64Inst::add_imm(
                    AddSubOp::Sub,
                    Size::X,
                    Gpr::SP,
                    Gpr::SP,
                    rem,
                )));
                expected_probe.push(STR_XZR_SP);
            }
            // Prologue: `stp x29, x30, [sp, #-16]!; mov x29, sp; <inline probe>`
            assert_eq!(
                &insns[2..2 + expected_probe.len()],
                expected_probe.as_slice(),
                "{triple} ({slot_bytes}B): unexpected unrolled probe sequence: {insns:#x?}"
            );
            assert!(
                !insns.contains(&CMP_SP_X16),
                "{triple} ({slot_bytes}B): <= 4 pages must use unrolled path, not loop"
            );

            // Exact DWARF CFI.
            match &cf.unwind {
                UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                    assert_eq!(cfi_ops.as_slice(), &expected_cfi);
                }
                other => panic!("expected DwarfCfi on Linux, got {other:?}"),
            }

            // Parse ELF64 object and verify ZERO `__chkstk*` symbols exist.
            let file = object::File::parse(obj_bytes.as_slice()).expect("valid ELF64");
            for sym in file.symbols() {
                if let Ok(name) = sym.name() {
                    assert!(
                        !name.contains("chkstk"),
                        "{triple} ({slot_bytes}B): ELF must not contain chkstk symbol `{name}`"
                    );
                }
            }
            assert!(
                file.section_by_name(".eh_frame").is_some(),
                "{triple} ({slot_bytes}B): expected .eh_frame section"
            );
        }
    }
}

#[test]
fn linux_arm64_stack_probe_loop_32768_and_remainder() {
    const SUB_SP_4096: u32 = 0xD140_07FF;
    const STR_XZR_SP: u32 = 0xF900_03FF;
    const SUB_X16_SP_X16: u32 = 0xCB30_63F0;
    const CMP_SP_X16: u32 = 0xEB30_63FF;
    const BNE_MINUS_12: u32 = 0x54FF_FFA1;

    // Cross-check extended-register encodings directly.
    assert_eq!(
        encode(&A64Inst::AddSubExtended {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: Gpr::IP0,
            rn: Gpr::SP,
            rm: Gpr::IP0,
            extend: Extend::Uxtx,
            amount: 0,
        }),
        SUB_X16_SP_X16
    );
    assert_eq!(
        encode(&A64Inst::AddSubExtended {
            op: AddSubOp::Subs,
            size: Size::X,
            rd: Gpr::ZR,
            rn: Gpr::SP,
            rm: Gpr::IP0,
            extend: Extend::Uxtx,
            amount: 0,
        }),
        CMP_SP_X16
    );
    assert_eq!(
        encode(&A64Inst::BCond {
            cond: Cond::Ne,
            offset: -12,
        }),
        BNE_MINUS_12
    );

    let movz_x16_32768 = encode(&A64Inst::MovWide {
        op: MovWideOp::Movz,
        size: Size::X,
        rd: Gpr::IP0,
        imm16: 0x8000,
        shift: 0,
    });

    for triple in ["aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
        for (slot_bytes, rem) in [(32768u32, 0u16), (32896, 128)] {
            let m = build_large_frame_leaf_module(triple, slot_bytes);
            let (compiled, obj_bytes) =
                compile_and_emit_obj(&m, &[], true, OptLevel::Default, ElfTlsModel::Auto);

            assert!(
                compiled
                    .helper_externs
                    .iter()
                    .all(|h| h.name != "__chkstk" && h.name != "__chkstk_darwin"),
                "{triple} ({slot_bytes}B): unexpected chkstk helper: {:?}",
                compiled.helper_externs
            );

            let cf = &compiled.functions[0];
            assert!(
                cf.relocs.is_empty(),
                "{triple} ({slot_bytes}B): inline probe loop must emit zero relocs, got {:?}",
                cf.relocs
            );

            let insns = words(&cf.bytes);
            let mut expected_probe = vec![
                movz_x16_32768,
                SUB_X16_SP_X16,
                SUB_SP_4096,
                STR_XZR_SP,
                CMP_SP_X16,
                BNE_MINUS_12,
            ];
            if rem > 0 {
                expected_probe.push(encode(&A64Inst::add_imm(
                    AddSubOp::Sub,
                    Size::X,
                    Gpr::SP,
                    Gpr::SP,
                    rem,
                )));
                expected_probe.push(STR_XZR_SP);
            }
            assert_eq!(
                &insns[2..2 + expected_probe.len()],
                expected_probe.as_slice(),
                "{triple} ({slot_bytes}B): unexpected looped probe sequence: {insns:#x?}"
            );

            // DWARF CFI sets CFA = x29 + 16 before the dynamic SP loop.
            match &cf.unwind {
                UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                    assert_eq!(
                        cfi_ops.as_slice(),
                        &[
                            CfiOp::AdvanceLoc(4),
                            CfiOp::DefCfaOffset(16),
                            CfiOp::Offset {
                                reg: 29,
                                offset: -16,
                            },
                            CfiOp::Offset {
                                reg: 30,
                                offset: -8,
                            },
                            CfiOp::AdvanceLoc(4),
                            CfiOp::DefCfaRegister(29),
                        ]
                    );
                }
                other => panic!("expected DwarfCfi on Linux, got {other:?}"),
            }

            let file = object::File::parse(obj_bytes.as_slice()).expect("valid ELF64");
            for sym in file.symbols() {
                if let Ok(name) = sym.name() {
                    assert!(
                        !name.contains("chkstk"),
                        "{triple} ({slot_bytes}B): ELF must not contain chkstk symbol `{name}`"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Darwin (`__chkstk_darwin`) and Windows (`__chkstk`) stack probing unchanged
// ---------------------------------------------------------------------------

#[test]
fn macos_and_windows_stack_probing_remain_unchanged() {
    // macOS ARM64: frames > 12 KiB call `__chkstk_darwin` (with size in x9) + `sub sp, sp, #4, lsl #12`.
    {
        let m = build_large_frame_leaf_module("aarch64-apple-darwin", 16384);
        let (compiled, obj_bytes) =
            compile_and_emit_obj(&m, &[], true, OptLevel::Default, ElfTlsModel::Auto);
        assert!(
            compiled
                .helper_externs
                .iter()
                .any(|h| h.name == "__chkstk_darwin"),
            "expected __chkstk_darwin on macOS (>12 KiB frame), got {:?}",
            compiled.helper_externs
        );
        let cf = &compiled.functions[0];
        assert!(
            cf.relocs
                .iter()
                .any(|r| r.kind == RelocKind::Arm64Call26),
            "expected Call26 relocation for __chkstk_darwin: {:?}",
            cf.relocs
        );
        let expected_sub = encode(&A64Inst::AddSubImm {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: Gpr::SP,
            rn: Gpr::SP,
            imm12: 4,
            lsl12: true,
        });
        let insns = words(&cf.bytes);
        assert!(
            insns.contains(&expected_sub),
            "expected Darwin `sub sp, sp, #16384` ({expected_sub:#010x}) in {insns:#x?}"
        );
        assert!(
            !insns.contains(&0xF900_03FF),
            "Darwin must use ___chkstk_darwin, not inline Linux str xzr, [sp]"
        );
        let file = object::File::parse(obj_bytes.as_slice()).expect("valid Mach-O");
        assert_eq!(file.architecture(), object::Architecture::Aarch64);
    }

    // Windows ARM64: calls `__chkstk` (with units in x15) + `sub sp, sp, x15, lsl #4`.
    {
        let m = build_large_frame_leaf_module("aarch64-pc-windows-msvc", 8192);
        let (compiled, obj_bytes) =
            compile_and_emit_obj(&m, &[], true, OptLevel::Default, ElfTlsModel::Auto);
        assert!(
            compiled.helper_externs.iter().any(|h| h.name == "__chkstk"),
            "expected __chkstk on Windows ARM64, got {:?}",
            compiled.helper_externs
        );
        let cf = &compiled.functions[0];
        assert!(
            cf.relocs
                .iter()
                .any(|r| r.kind == RelocKind::CoffArm64Branch26),
            "expected CoffArm64Branch26 relocation for __chkstk: {:?}",
            cf.relocs
        );
        let expected_sub = encode(&A64Inst::AddSubExtended {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: Gpr::SP,
            rn: Gpr::SP,
            rm: Gpr::new(15),
            extend: Extend::Uxtx,
            amount: 4,
        });
        let insns = words(&cf.bytes);
        assert!(
            insns.contains(&expected_sub),
            "expected Windows `sub sp, sp, x15, lsl #4` ({expected_sub:#010x}) in {insns:#x?}"
        );
        let file = object::File::parse(obj_bytes.as_slice()).expect("valid COFF");
        assert_eq!(file.architecture(), object::Architecture::Aarch64);
    }
}
