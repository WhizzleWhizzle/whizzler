//! Alignment-agnostic safe Identical Code Folding (ICF) with `max_align`
//! promotion and AArch64 `b <canon>` thunks for `address_significant` duplicates.

use std::borrow::Cow;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Arch, ObjectFormat, TargetSpec};

use crate::fold::{apply_symbol_remap, cmp_function, hash_opt_unwind, resolve_remap};
use crate::model::{
    DataObject, DefinedFunction, Linkage, ObjSymbolId, ObjectOptions, RelocKind, Relocation,
    SymbolAlias, UNWIND_ARM64_MODE_FRAMELESS, UnwindRecord, Visibility,
};

/// Encoded AArch64 `b #0` instruction (`0x1400_0000` little-endian).
const ARM64_B_ZERO: [u8; 4] = 0x1400_0000u32.to_le_bytes();

#[inline]
fn is_icf_candidate(func: &DefinedFunction) -> bool {
    func.section_override.is_none()
        && func.comdat.is_none()
        && !func.bytes.is_empty()
        && func.symbol.linkage != Linkage::Weak
}

#[inline]
fn is_elf_interposable(format: ObjectFormat, func: &DefinedFunction) -> bool {
    format == ObjectFormat::Elf
        && func.symbol.linkage == Linkage::Global
        && func.symbol.visibility == Visibility::Default
}

/// Rejects thunking functions whose body observes their own symbol address via a
/// non-branch/call relocation (e.g. `adrp`/`add` returning `self as usize`).
fn takes_own_address(func: &DefinedFunction) -> bool {
    func.relocs.iter().any(|r| {
        r.symbol == func.symbol.id
            && !matches!(
                r.kind,
                RelocKind::Arm64Call26
                    | RelocKind::Arm64Branch26
                    | RelocKind::CoffArm64Branch26
            )
    })
}

fn can_thunk_addr_sig(
    target: &TargetSpec,
    format: ObjectFormat,
    func: &DefinedFunction,
    chained_parents: &FxHashSet<ObjSymbolId>,
) -> bool {
    target.arch == Arch::AArch64
        && matches!(format, ObjectFormat::MachO | ObjectFormat::Elf)
        && func.bytes.len() > 4
        && is_icf_candidate(func)
        && !chained_parents.contains(&func.symbol.id)
        && !matches!(
            func.unwind,
            Some(UnwindRecord::WinArm64Unwind {
                seh_func_info: Some(_),
                ..
            })
        )
        && !is_elf_interposable(format, func)
        && !takes_own_address(func)
}

fn frameless_thunk_unwind(format: ObjectFormat) -> UnwindRecord {
    match format {
        ObjectFormat::MachO => UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAMELESS,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        },
        ObjectFormat::Elf => UnwindRecord::DwarfCfi {
            cfi_ops: Vec::new(),
            lsda: None,
            personality: None,
        },
        ObjectFormat::Coff | ObjectFormat::Wasm => {
            unreachable!("AArch64 ICF thunks are only emitted on Mach-O/ELF")
        }
    }
}

fn fingerprint_function(
    func: &DefinedFunction,
    options: &ObjectOptions,
    local_leaf: bool,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(if local_leaf { b"WZ_ICF_L2" } else { b"WZ_ICF_V2" });
    h.update(&(func.bytes.len() as u64).to_le_bytes());
    h.update(&func.bytes);
    h.update(&(func.relocs.len() as u64).to_le_bytes());
    for r in &func.relocs {
        h.update(&r.offset.to_le_bytes());
        h.update(&(r.kind as u32).to_le_bytes());
        let sym_key = if r.symbol == func.symbol.id {
            u64::MAX
        } else {
            u64::from(r.symbol.0)
        };
        h.update(&sym_key.to_le_bytes());
        h.update(&r.addend.to_le_bytes());
    }
    if options.unwind_info {
        hash_opt_unwind(&mut h, func.unwind.as_ref(), func.symbol.id);
    }
    *h.finalize().as_bytes()
}

/// Runs alignment-agnostic safe Identical Code Folding on `functions`.
///
/// - Functions with identical bytes, relocations, and unwind metadata fold across
///   distinct alignments, promoting the canonical survivor to `max(align)` and
///   `cold = canon.cold && dup.cold`.
/// - On AArch64 Mach-O/ELF, eligible `address_significant` duplicates (`bytes.len() > 4`)
///   fold into a 4-byte `b <canon>` (`Arm64Branch26`) thunk with frameless unwind,
///   preserving distinct function addresses while discarding the duplicate body.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_identical_functions(
    target: &TargetSpec,
    format: ObjectFormat,
    options: &ObjectOptions,
    functions: &mut Cow<'_, [DefinedFunction]>,
    function_aliases: &mut Cow<'_, [SymbolAlias]>,
    data: &mut Cow<'_, [DataObject]>,
    personality: &mut Option<ObjSymbolId>,
) {
    let thunk_target_ok =
        target.arch == Arch::AArch64 && matches!(format, ObjectFormat::MachO | ObjectFormat::Elf);

    // Pre-filter eligible functions by `(bytes.len(), relocs.len())`:
    // unique shapes can never fold, avoiding BLAKE3 hashing and map work when
    // nothing matches.
    let mut shape_buckets: FxHashMap<(usize, usize), (u32, bool)> = FxHashMap::default();
    let mut has_candidate_pair = false;
    for func in functions.iter() {
        if is_icf_candidate(func) {
            let entry = shape_buckets
                .entry((func.bytes.len(), func.relocs.len()))
                .or_insert((0, false));
            entry.0 += 1;
            let foldable = !func.address_significant
                || (thunk_target_ok
                    && func.bytes.len() > 4
                    && !is_elf_interposable(format, func));
            if foldable {
                entry.1 = true;
            }
            if entry.0 >= 2 && entry.1 {
                has_candidate_pair = true;
            }
        }
    }

    if !has_candidate_pair {
        return;
    }

    // Functions referenced as a Win64 `UNW_FLAG_CHAININFO` parent must never be
    // removed or folded into a `SymbolAlias`, so `.xdata` emission always has
    // their exact parent length and parent `.xdata` offset.
    let mut chained_parents: FxHashSet<ObjSymbolId> = FxHashSet::default();
    let darwin_arm64 = target.arch == Arch::AArch64 && format == ObjectFormat::MachO;
    let mut direct_calls = FxHashSet::default();
    for func in functions.iter() {
        if darwin_arm64 {
            for r in &func.relocs {
                if r.kind == RelocKind::Arm64Call26 {
                    direct_calls.insert(r.symbol);
                }
            }
        }
        if let Some(UnwindRecord::Win64Unwind {
            chained_parent: Some(parent_id),
            ..
        }) = func.unwind
        {
            chained_parents.insert(parent_id);
        }
    }
    // wz-arm64::local_calls excludes alias owners from specialization.
    let mut interior_alias_targets: FxHashSet<ObjSymbolId> = FxHashSet::default();
    for alias in function_aliases.iter() {
        direct_calls.remove(&alias.target);
        if alias.offset != 0 || alias.alt_entry {
            interior_alias_targets.insert(alias.target);
        }
    }

    let mut remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
    let mut groups: FxHashMap<[u8; 32], Vec<usize>> = FxHashMap::default();

    for (idx, func) in functions.iter().enumerate() {
        if !interior_alias_targets.contains(&func.symbol.id)
            && is_icf_candidate(func)
            && shape_buckets
                .get(&(func.bytes.len(), func.relocs.len()))
                .is_some_and(|&(count, has_foldable)| count >= 2 && has_foldable)
        {
            // A BL may rely on registers preserved by this exact leaf. Keep
            // both ICF remaps and thunks local. Even a same-address export
            // can cause ld64 to rebind a local branch by name.
            let local_leaf = darwin_arm64
                && func.symbol.linkage == Linkage::Local
                && func.relocs.is_empty()
                && direct_calls.contains(&func.symbol.id);
            let fp = fingerprint_function(func, options, local_leaf);
            groups.entry(fp).or_default().push(idx);
        }
    }

    let mut removed = vec![false; functions.len()];
    let mut alias_target_remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
    let mut merged_cold_updates: Vec<(usize, bool)> = Vec::new();
    let mut merged_align_updates: Vec<(usize, u32)> = Vec::new();
    let mut thunk_updates: Vec<(usize, ObjSymbolId)> = Vec::new();
    let mut new_aliases: Vec<SymbolAlias> = Vec::new();

    for indices in groups.values() {
        if indices.len() <= 1 {
            continue;
        }
        let canonical_idx = indices
            .iter()
            .copied()
            .find(|&i| {
                functions[i].address_significant
                    && !functions[i].cold
                    && !is_elf_interposable(format, &functions[i])
            })
            .or_else(|| {
                indices.iter().copied().find(|&i| {
                    functions[i].address_significant && !is_elf_interposable(format, &functions[i])
                })
            })
            .or_else(|| {
                indices
                    .iter()
                    .copied()
                    .find(|&i| functions[i].address_significant)
            })
            .or_else(|| {
                indices
                    .iter()
                    .copied()
                    .find(|&i| chained_parents.contains(&functions[i].symbol.id))
            })
            .or_else(|| {
                indices
                    .iter()
                    .copied()
                    .find(|&i| {
                        functions[i].symbol.linkage == Linkage::Global
                            && !is_elf_interposable(format, &functions[i])
                    })
            })
            .or_else(|| {
                indices
                    .iter()
                    .copied()
                    .find(|&i| functions[i].symbol.linkage == Linkage::Global)
            })
            .unwrap_or(indices[0]);
        let canon = &functions[canonical_idx];
        let canonical_id = canon.symbol.id;
        let canon_allows_thunk = !is_elf_interposable(format, canon) && !takes_own_address(canon);
        let mut merged_cold = canon.cold;
        let mut merged_align = canon.align;

        for &idx in indices {
            if idx == canonical_idx || chained_parents.contains(&functions[idx].symbol.id) {
                continue;
            }
            if functions[idx].address_significant {
                if canon_allows_thunk
                    && can_thunk_addr_sig(target, format, &functions[idx], &chained_parents)
                {
                    merged_cold = merged_cold && functions[idx].cold;
                    merged_align = merged_align.max(functions[idx].align);
                    thunk_updates.push((idx, canonical_id));
                }
                continue;
            }
            merged_cold = merged_cold && functions[idx].cold;
            merged_align = merged_align.max(functions[idx].align);
            removed[idx] = true;
            alias_target_remap.insert(functions[idx].symbol.id, canonical_id);
            if functions[idx].symbol.linkage == Linkage::Local {
                remap.insert(functions[idx].symbol.id, canonical_id);
            } else {
                new_aliases.push(SymbolAlias {
                    symbol: functions[idx].symbol.clone(),
                    target: canonical_id,
                    offset: 0,
                    alt_entry: false,
                });
            }
        }
        if merged_cold != canon.cold {
            merged_cold_updates.push((canonical_idx, merged_cold));
        }
        if merged_align != canon.align {
            merged_align_updates.push((canonical_idx, merged_align));
        }
    }

    let any_removed = removed.iter().any(|&r| r);
    if any_removed || !thunk_updates.is_empty() {
        let mut any_cold_changed = false;
        {
            let fns = functions.to_mut();
            for (canon_idx, merged_cold) in merged_cold_updates {
                if fns[canon_idx].cold != merged_cold {
                    fns[canon_idx].cold = merged_cold;
                    any_cold_changed = true;
                }
            }
            for (canon_idx, merged_align) in merged_align_updates {
                fns[canon_idx].align = merged_align;
            }
            for (thunk_idx, target_id) in thunk_updates {
                let f = &mut fns[thunk_idx];
                f.bytes = ARM64_B_ZERO.to_vec();
                f.relocs = vec![Relocation {
                    offset: 0,
                    symbol: target_id,
                    kind: RelocKind::Arm64Branch26,
                    addend: 0,
                }];
                f.unwind = f.unwind.as_ref().map(|_| frameless_thunk_unwind(format));
                f.line_entries.clear();
                f.local_vars.clear();
            }
            if any_removed {
                let mut keep_iter = removed.into_iter();
                fns.retain(|_| !keep_iter.next().unwrap_or(false));
            }
            if any_cold_changed && options.cold_section_split {
                fns.sort_by(|a, b| cmp_function(a, b, options, format));
            }
        }
        if !new_aliases.is_empty() {
            function_aliases.to_mut().extend(new_aliases);
        }
        if !alias_target_remap.is_empty()
            && function_aliases
                .iter()
                .any(|a| alias_target_remap.contains_key(&a.target))
        {
            for alias in function_aliases.to_mut() {
                alias.target = resolve_remap(&alias_target_remap, alias.target);
            }
        }
        if !remap.is_empty() {
            apply_symbol_remap(&remap, functions, data, personality);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::Object as _;
    use crate::fold::prepare_module;
    use crate::model::{
        CfiOp, LineEntry, ObjectModule, SymbolDecl, SymbolKind, UNWIND_ARM64_MODE_FRAME,
    };

    #[allow(clippy::too_many_arguments)]
    fn mk_fn(
        id: u32,
        name: &str,
        linkage: Linkage,
        visibility: Visibility,
        align: u32,
        cold: bool,
        address_significant: bool,
        bytes: Vec<u8>,
        unwind: Option<UnwindRecord>,
    ) -> DefinedFunction {
        DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage,
                visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes,
            align,
            relocs: Vec::new(),
            unwind,
            cold,
            address_significant,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        }
    }

    #[test]
    fn icf_merges_across_alignments_and_upgrades_canonical_to_max_align() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);
        let body = vec![0x00, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6];
        module.functions.push(mk_fn(
            1,
            "aaa_align4",
            Linkage::Global,
            Visibility::Hidden,
            4,
            false,
            false,
            body.clone(),
            None,
        ));
        module.functions.push(mk_fn(
            2,
            "zzz_align16",
            Linkage::Local,
            Visibility::Default,
            16,
            false,
            false,
            body,
            None,
        ));

        let opts = ObjectOptions {
            fold_rodata: false,
            fold_identical: true,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        assert_eq!(prepared.functions.len(), 1);
        assert_eq!(prepared.functions[0].symbol.id, ObjSymbolId(1));
        assert_eq!(
            prepared.functions[0].align, 16,
            "canonical survivor must inherit max alignment across folded copies"
        );
    }

    #[test]
    fn icf_folds_addr_sig_arm64_duplicates_into_branch26_thunks_on_macho_and_elf() {
        let body = vec![
            0xfd, 0x7b, 0xbf, 0xa9, // stp x29, x30, [sp, #-16]!
            0xfd, 0x03, 0x00, 0x91, // mov x29, sp
            0x20, 0x00, 0x80, 0xd2, // mov x0, #1
            0xfd, 0x7b, 0xc1, 0xa8, // ldp x29, x30, [sp], #16
            0xc0, 0x03, 0x5f, 0xd6, // ret
        ];

        for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
            let target = TargetSpec::parse(triple).unwrap();
            let format = target.object_format();
            let unwind = match format {
                ObjectFormat::MachO => UnwindRecord::MachoCompact {
                    encoding: UNWIND_ARM64_MODE_FRAME,
                    fallback_cfi: None,
                    lsda: None,
                    personality: None,
                },
                ObjectFormat::Elf => UnwindRecord::DwarfCfi {
                    cfi_ops: vec![CfiOp::AdvanceLoc(4), CfiOp::DefCfaOffset(16)],
                    lsda: None,
                    personality: None,
                },
                _ => unreachable!(),
            };

            let mut module = ObjectModule::new(target);
            module.functions.push(mk_fn(
                1,
                "aaa_cold_addr_sig",
                Linkage::Global,
                Visibility::Hidden,
                4,
                true, // cold duplicate -> becomes 4B `b` thunk targeting warm canonical
                true, // address_significant
                body.clone(),
                Some(unwind.clone()),
            ));
            let mut warm_canon = mk_fn(
                2,
                "bbb_warm_canon",
                Linkage::Global,
                Visibility::Hidden,
                4,
                false, // warm canonical survivor keeps full body
                true,  // address_significant
                body.clone(),
                Some(unwind.clone()),
            );
            let mut warm_dup = mk_fn(
                3,
                "ccc_warm_align16_dup",
                Linkage::Global,
                Visibility::Hidden,
                16,
                false, // warm align=16 duplicate -> upgrades canonical to align=16 & becomes 4B thunk
                true,  // address_significant
                body.clone(),
                Some(unwind),
            );
            warm_dup.line_entries.push(LineEntry {
                code_offset: 8,
                file_id: 0,
                line: 42,
                column: 1,
                is_stmt: true,
            });
            warm_canon.line_entries.push(LineEntry {
                code_offset: 4,
                file_id: 0,
                line: 10,
                column: 1,
                is_stmt: true,
            });
            module.functions.push(warm_canon);
            module.functions.push(warm_dup);

            let opts = ObjectOptions {
                fold_rodata: false,
                fold_identical: true,
                cold_section_split: true,
                unwind_info: true,
                ..ObjectOptions::default()
            };
            let prepared = prepare_module(&target, &module, &opts);
            assert_eq!(
                prepared.functions.len(),
                3,
                "{triple}: all address_significant symbols must remain distinct"
            );
            let canon = prepared
                .functions
                .iter()
                .find(|f| f.symbol.id == ObjSymbolId(2))
                .unwrap();
            assert_eq!(canon.bytes, body);
            assert!(!canon.cold, "{triple}: warm canonical must stay warm");
            assert_eq!(canon.align, 16, "{triple}: canonical must take max_align");
            for thunk_id in [ObjSymbolId(1), ObjSymbolId(3)] {
                let thunk = prepared
                    .functions
                    .iter()
                    .find(|f| f.symbol.id == thunk_id)
                    .unwrap();
                assert_eq!(
                    thunk.bytes, ARM64_B_ZERO,
                    "{triple}: duplicate {thunk_id:?} must become 4B `b` thunk"
                );
                assert_eq!(thunk.relocs.len(), 1);
                assert_eq!(thunk.relocs[0].offset, 0);
                assert_eq!(thunk.relocs[0].symbol, ObjSymbolId(2));
                assert_eq!(thunk.relocs[0].kind, RelocKind::Arm64Branch26);
                assert!(thunk.line_entries.is_empty());
                match format {
                    ObjectFormat::MachO => assert!(matches!(
                        thunk.unwind,
                        Some(UnwindRecord::MachoCompact {
                            encoding: UNWIND_ARM64_MODE_FRAMELESS,
                            fallback_cfi: None,
                            lsda: None,
                            personality: None,
                        })
                    )),
                    ObjectFormat::Elf => assert!(matches!(
                        thunk.unwind,
                        Some(UnwindRecord::DwarfCfi {
                            ref cfi_ops,
                            lsda: None,
                            personality: None,
                        }) if cfi_ops.is_empty()
                    )),
                    _ => unreachable!(),
                }
            }

            // Full object serialization must succeed and parse cleanly.
            let obj_bytes = crate::write_object(&target, &module, &opts).unwrap();
            let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
            assert!(parsed.sections().count() > 0);
        }
    }

    #[test]
    fn icf_skips_thunk_for_elf_interposable_and_4byte_and_self_addr_funcs() {
        let body8 = vec![0x20, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6];
        let body4 = vec![0xc0, 0x03, 0x5f, 0xd6];
        let opts = ObjectOptions {
            fold_rodata: false,
            fold_identical: true,
            ..ObjectOptions::default()
        };

        // 1. ELF Global + Default visibility is interposable -> never thunked.
        let elf = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut elf_mod = ObjectModule::new(elf);
        elf_mod.functions.push(mk_fn(
            1,
            "pub_a",
            Linkage::Global,
            Visibility::Default,
            4,
            false,
            true,
            body8.clone(),
            None,
        ));
        elf_mod.functions.push(mk_fn(
            2,
            "pub_b",
            Linkage::Global,
            Visibility::Default,
            4,
            false,
            true,
            body8.clone(),
            None,
        ));
        let elf_prep = prepare_module(&elf, &elf_mod, &opts);
        assert_eq!(elf_prep.functions[0].bytes.len(), 8);
        assert_eq!(elf_prep.functions[1].bytes.len(), 8);

        // 2. 4-byte functions (`bytes.len() <= 4`) -> never thunked.
        let darwin = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut small_mod = ObjectModule::new(darwin);
        small_mod.functions.push(mk_fn(
            1,
            "ret_a",
            Linkage::Global,
            Visibility::Hidden,
            4,
            false,
            true,
            body4.clone(),
            None,
        ));
        small_mod.functions.push(mk_fn(
            2,
            "ret_b",
            Linkage::Global,
            Visibility::Hidden,
            4,
            false,
            true,
            body4,
            None,
        ));
        let small_prep = prepare_module(&darwin, &small_mod, &opts);
        assert!(small_prep.functions.iter().all(|f| f.relocs.is_empty()));

        // 3. Functions taking their own address (`Arm64Page21` on self) -> never thunked.
        let mut self_addr_mod = ObjectModule::new(darwin);
        let mut sa1 = mk_fn(
            1,
            "self_a",
            Linkage::Global,
            Visibility::Hidden,
            4,
            false,
            true,
            body8.clone(),
            None,
        );
        sa1.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(1),
            kind: RelocKind::Arm64Page21,
            addend: 0,
        });
        let mut sa2 = mk_fn(
            2,
            "self_b",
            Linkage::Global,
            Visibility::Hidden,
            4,
            false,
            true,
            body8,
            None,
        );
        sa2.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(2),
            kind: RelocKind::Arm64Page21,
            addend: 0,
        });
        self_addr_mod.functions.push(sa1);
        self_addr_mod.functions.push(sa2);
        let sa_prep = prepare_module(&darwin, &self_addr_mod, &opts);
        assert_eq!(sa_prep.functions[0].bytes.len(), 8);
        assert_eq!(sa_prep.functions[1].bytes.len(), 8);
    }
}
