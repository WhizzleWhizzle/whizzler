//! Object-emission LLVM intrinsic extern pruning/rejection and `global_asm`
//! object verification tests split out of `driver.rs`.

use rustc_hash::FxHashSet;
use wz_obj::{ObjSymbolId, ObjectModule};

fn is_llvm_intrinsic_extern_name(name: &str) -> bool {
    name.trim_start_matches('\x01').starts_with("llvm.")
}

/// Ensures no undefined `llvm.*` intrinsic symbol can ever leak into an emitted object:
/// - Unreferenced `llvm.*` extern declarations (e.g. left over from `get_fn` on an
///   inlined/lowered intrinsic) are pruned cleanly.
/// - Any `llvm.*` extern symbol actually referenced by a relocation, alias, unwind
///   record, or `#[used]` entry fails closed immediately.
pub(super) fn prune_or_reject_llvm_extern_symbols(obj: &mut ObjectModule) -> Result<(), String> {
    if !obj
        .extern_symbols
        .iter()
        .any(|s| is_llvm_intrinsic_extern_name(&s.name))
    {
        return Ok(());
    }

    let mut referenced: FxHashSet<ObjSymbolId> = FxHashSet::default();
    if let Some(p) = obj.personality {
        referenced.insert(p);
    }
    for &id in &obj.retained_symbols {
        referenced.insert(id);
    }
    for alias in &obj.function_aliases {
        referenced.insert(alias.target);
    }
    for alias in &obj.data_aliases {
        referenced.insert(alias.target);
    }
    for data in &obj.data {
        for r in &data.relocs {
            referenced.insert(r.symbol);
        }
    }
    for func in &obj.functions {
        for r in &func.relocs {
            referenced.insert(r.symbol);
        }
        if let Some(ref unwind) = func.unwind {
            let record_lsda = |lsda: &wz_obj::ItaniumLsda, refs: &mut FxHashSet<ObjSymbolId>| {
                for sym in lsda.type_table.iter().flatten() {
                    refs.insert(*sym);
                }
            };
            let record_seh =
                |seh: &wz_obj::MsvcSehFuncInfo, refs: &mut FxHashSet<ObjSymbolId>| {
                    for u in &seh.unwind_map {
                        if let Some(a) = u.action {
                            refs.insert(a);
                        }
                    }
                    for tb in &seh.try_blocks {
                        for h in &tb.handlers {
                            if let Some(td) = h.type_desc {
                                refs.insert(td);
                            }
                            refs.insert(h.catch_handler);
                        }
                    }
                };
            match unwind {
                wz_obj::UnwindRecord::DwarfCfi {
                    lsda, personality, ..
                }
                | wz_obj::UnwindRecord::MachoCompact {
                    lsda, personality, ..
                } => {
                    if let Some(p) = personality {
                        referenced.insert(*p);
                    }
                    if let Some(l) = lsda {
                        record_lsda(l, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::Win64Unwind {
                    handler,
                    seh_func_info,
                    chained_parent,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(p) = chained_parent {
                        referenced.insert(*p);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::WinArm64Unwind {
                    handler,
                    seh_func_info,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
            }
        }
    }

    for ext in &obj.extern_symbols {
        if is_llvm_intrinsic_extern_name(&ext.name) && referenced.contains(&ext.id) {
            return Err(format!(
                "wz-mir: unresolved LLVM intrinsic `{}` escaped lowering",
                ext.name
            ));
        }
    }
    obj.extern_symbols
        .retain(|ext| !is_llvm_intrinsic_extern_name(&ext.name));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::prune_or_reject_llvm_extern_symbols;
    use super::super::{Arm64Emitter, CodegenEmitter, EmitOptions, WzModule};
    use wz_ir::Module as IrModule;
    use wz_obj::{
        DefinedFunction as ObjDefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
        RelocKind, Relocation as ObjRelocation, SymbolDecl, SymbolKind,
        Visibility as ObjVisibility,
    };
    use wz_target::TargetSpec;

    #[test]
    fn prune_or_reject_llvm_extern_symbols_prunes_dead_and_rejects_live() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut obj = ObjectModule::new(target);
        let dead_llvm = ObjSymbolId(0);
        let normal_ext = ObjSymbolId(1);
        obj.extern_symbols.push(SymbolDecl {
            id: dead_llvm,
            name: "llvm.aarch64.neon.st1x2.v16i8.p0".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
        obj.extern_symbols.push(SymbolDecl {
            id: normal_ext,
            name: "my_c_helper".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
        prune_or_reject_llvm_extern_symbols(&mut obj).expect("dead llvm extern must be pruned");
        assert_eq!(obj.extern_symbols.len(), 1);
        assert_eq!(obj.extern_symbols[0].name, "my_c_helper");

        let live_llvm = ObjSymbolId(2);
        obj.extern_symbols.push(SymbolDecl {
            id: live_llvm,
            name: "llvm.aarch64.neon.urhadd.v16i8".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(3),
                name: "caller".to_owned(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            align: 4,
            bytes: vec![0, 0, 0, 0],
            relocs: vec![ObjRelocation {
                offset: 0,
                symbol: live_llvm,
                kind: RelocKind::Arm64Branch26,
                addend: 0,
            }],
            unwind: None,
            cold: false,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
            comdat: None,
            address_significant: true,
        });
        let err = prune_or_reject_llvm_extern_symbols(&mut obj)
            .expect_err("referenced llvm extern must fail closed");
        assert!(
            err.contains("llvm.aarch64.neon.urhadd.v16i8"),
            "unexpected err: {err}"
        );
    }

    #[test]
    fn arm64_global_asm_pushsection_ctor_and_link_section_emit_objects() {
        // 1. Mach-O `ctor@1.0.15` pattern (two registrations in the same CGU).
        let darwin = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut ir_mac = IrModule::new(darwin);
        let anchor_id = ir_mac.add_data_object(
            "ctor_ap_1_0_15",
            8,
            wz_ir::DataSection::Data,
            Vec::new(),
        );
        let ctor_asm = concat!(
            ".pushsection __DATA,__ctor_force,regular,no_dead_strip\n",
            ".p2align 3\n",
            ".quad _ctor_ap_1_0_15\n",
            ".popsection\n",
        );
        ir_mac.global_asm.push(ctor_asm.to_owned());
        ir_mac.global_asm.push(ctor_asm.to_owned());
        let mut wz_mac = WzModule::from_ir("ctor_cgu".to_owned(), ir_mac);
        wz_mac.extern_data.insert(anchor_id);

        let mac_bytes = Arm64Emitter
            .emit_wz_object(&wz_mac, &darwin, &EmitOptions::default())
            .expect("Mach-O ctor .pushsection module must emit cleanly");
        assert!(mac_bytes.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]));
        assert!(
            mac_bytes
                .windows(b"__ctor_force".len())
                .any(|w| w == b"__ctor_force"),
            "Mach-O output must contain __ctor_force section"
        );
        let mac_undefs = wz_obj::read_undefined_symbols(&mac_bytes).expect("Mach-O must parse");
        assert!(
            mac_undefs.iter().any(|s| s == "_ctor_ap_1_0_15"),
            "Mach-O output must reference _ctor_ap_1_0_15, got {mac_undefs:?}"
        );

        // 2. ELF `link-section@0.19.5` pattern (`.weak` bounds + retained 0-byte anchor).
        let linux = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut ir_elf = IrModule::new(linux);
        let start_id = ir_elf.add_data_object(
            "__start__data_link_section_ctor",
            1,
            wz_ir::DataSection::Rodata,
            Vec::new(),
        );
        ir_elf.global_asm.push(
            concat!(
                ".weak __start__data_link_section_ctor\n",
                ".weak __stop__data_link_section_ctor\n",
                ".pushsection _data_link_section_ctor,\"aR\",%progbits,unique,4026531840\n",
                ".popsection\n",
            )
            .to_owned(),
        );
        let mut wz_elf = WzModule::from_ir("link_sec_cgu".to_owned(), ir_elf);
        wz_elf.extern_data.insert(start_id);

        let elf_bytes = Arm64Emitter
            .emit_wz_object(&wz_elf, &linux, &EmitOptions::default())
            .expect("ELF link-section .pushsection module must emit cleanly");
        assert!(elf_bytes.starts_with(b"\x7fELF"));
        assert!(
            elf_bytes
                .windows(b"_data_link_section_ctor".len())
                .any(|w| w == b"_data_link_section_ctor"),
            "ELF output must contain _data_link_section_ctor anchor section"
        );
        let elf_undefs = wz_obj::read_undefined_symbols(&elf_bytes).expect("ELF must parse");
        for bound in [
            "__start__data_link_section_ctor",
            "__stop__data_link_section_ctor",
        ] {
            assert!(
                elf_undefs.iter().any(|s| s == bound),
                "ELF output must reference `{bound}`, got {elf_undefs:?}"
            );
        }
    }
}
