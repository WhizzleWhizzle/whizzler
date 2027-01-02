//! Adjacent scalar load coalescing pass (`LoadJoinPass`).
//!
//! Coalesces adjacent constant-offset non-volatile, non-atomic byte/halfword/word
//! loads (`I8`/`I16`/`I32`) from the same base pointer and endianness into a single
//! native `I16`/`I32`/`I64` load (plus `Bswap` for big-endian byte reassembly).
//!
//! Strict soundness invariants:
//! - All constituent loads reside in the **same basic block** (zero speculative loads,
//!   zero out-of-bounds page faults).
//! - All constituent loads are non-volatile regular `Opcode::Load` (never `AtomicLoad`).
//! - The widened load reads the **exact** contiguous byte span `[min_off, min_off + W)`
//!   covered by the original loads (`W ∈ {2, 4, 8}`), never a single extra byte.
//! - Zero intervening `MayAlias` / `MustAlias` stores, partial overwrites, `UnsafeCell`
//!   mutations, memory barriers, trapping instructions, or non-readonly calls occur
//!   between the earliest and latest constituent load.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::alias::{
    AliasResult, EffectKind, EscapeKind, PtrDecomp, alias_decomposed, classify_inst_effect,
    compute_escape_map, decompose_ptr,
};
use crate::passes::util::{const_int_of, replace_all_uses_with};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Coalesces adjacent scalar loads from the same base into native `u16`/`u32`/`u64` loads.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadJoinPass;

impl FunctionPass for LoadJoinPass {
    fn name(&self) -> &'static str {
        "load-join"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) {
            return Ok(PreservedAnalyses::ALL);
        }
        // Both supported targets are little-endian.
        if !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64) {
            return Ok(PreservedAnalyses::ALL);
        }
        if func.blocks.is_empty() || func.insts.len() < 4 {
            return Ok(PreservedAnalyses::ALL);
        }

        let chain_changed =
            super::byte_chain_merge::run_byte_chain_merge(func, module, cfg, analyses);

        // Fast O(I) pre-scan: require at least 2 non-volatile narrow loads and at least 1 Or/Add.
        let mut narrow_loads = 0usize;
        let mut has_combine = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                match inst.op {
                    Opcode::Load
                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && inst.result.is_valid()
                            && matches!(
                                func.value_type(inst.result),
                                Some(TypeId::I8 | TypeId::I16 | TypeId::I32)
                            ) =>
                    {
                        narrow_loads += 1;
                    }
                    Opcode::Or | Opcode::Add => has_combine = true,
                    _ => {}
                }
            }
        }
        if narrow_loads < 2 || !has_combine {
            return Ok(if chain_changed {
                PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS)
            } else {
                PreservedAnalyses::ALL
            });
        }

        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let effects = analyses.module_effects_arc();
        let escapes = compute_escape_map(func, effects.as_deref());

        let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
        let mut changed = false;

        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if coalesce_block_loads(
                func,
                module,
                bb,
                ptr_bytes,
                &escapes,
                effects.as_deref(),
                &mut decomp_cache,
            ) {
                changed = true;
            }
        }

        if chain_changed {
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
        } else if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LeafLoad {
    load_pos: usize,
    ptr: ValueId,
    align: u32,
    elem_bytes: u32,
    bit_shift: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endianness {
    Little,
    Big,
}

struct JoinPlan {
    root_val: ValueId,
    insert_after_iid: InstId,
    min_ptr: ValueId,
    wide_ty: TypeId,
    root_ty: TypeId,
    min_align: u32,
    endian: Endianness,
}

fn coalesce_block_loads(
    func: &mut Function,
    module: Option<&Module>,
    bb: BlockId,
    ptr_bytes: u32,
    escapes: &[EscapeKind],
    effects: Option<&FxHashMap<wz_ir::FuncId, crate::analysis::FnEffectSummary>>,
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
) -> bool {
    let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
    if bb_insts.len() < 4 {
        return false;
    }

    // Map every instruction in `bb` to its local ordinal position.
    let mut pos_map: FxHashMap<InstId, usize> =
        FxHashMap::with_capacity_and_hasher(bb_insts.len(), Default::default());
    for (idx, &iid) in bb_insts.iter().enumerate() {
        pos_map.insert(iid, idx);
    }

    // Track `Or`/`Add` instructions already absorbed into a larger root tree (scanned bottom-up
    // so an 8-byte tree is preferred over its 4-byte or 2-byte subtrees).
    let mut consumed_nodes: FxHashSet<InstId> = FxHashSet::default();
    let mut plans: Vec<JoinPlan> = Vec::new();

    for &root_iid in bb_insts.iter().rev() {
        if consumed_nodes.contains(&root_iid) {
            continue;
        }
        let root_inst = func.insts[root_iid.index()];
        if !matches!(root_inst.op, Opcode::Or | Opcode::Add) || !root_inst.result.is_valid() {
            continue;
        }
        let Some(root_ty) = func.value_type(root_inst.result) else {
            continue;
        };
        let Some(root_bits) = root_ty.int_bits() else {
            continue;
        };
        if !matches!(root_bits, 16 | 32 | 64) {
            continue;
        }

        let mut leaves: Vec<LeafLoad> = Vec::new();
        let mut tree_nodes: Vec<InstId> = Vec::new();
        let root_mask = if root_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << root_bits) - 1
        };
        if !collect_load_tree(
            func,
            bb,
            root_inst.result,
            root_bits,
            root_mask,
            &pos_map,
            &mut leaves,
            &mut tree_nodes,
            0,
        ) {
            continue;
        }
        if leaves.len() < 2 || leaves.len() > 8 {
            continue;
        }

        // Verify all leaves decompose to the exact same base + terms and form a contiguous
        // power-of-2 byte span of 2, 4, or 8 bytes.
        let total_bytes: u32 = leaves.iter().map(|l| l.elem_bytes).sum();
        if !matches!(total_bytes, 2 | 4 | 8) || total_bytes * 8 > u32::from(root_bits) {
            continue;
        }

        let mut decomps: Vec<PtrDecomp> = Vec::with_capacity(leaves.len());
        let mut all_same_base = true;
        for leaf in &leaves {
            let d = decomp_cache
                .entry(leaf.ptr)
                .or_insert_with(|| decompose_ptr(func, module, leaf.ptr))
                .clone();
            if !d.exact_terms {
                all_same_base = false;
                break;
            }
            if let Some(first) = decomps.first()
                && (d.base != first.base || d.terms != first.terms)
            {
                all_same_base = false;
                break;
            }
            decomps.push(d);
        }
        if !all_same_base {
            continue;
        }

        let min_off = decomps.iter().map(|d| d.const_off).min().unwrap();
        let mut min_ptr = ValueId::INVALID;
        let mut min_align = u32::MAX;
        let mut first_pos = usize::MAX;
        let mut last_pos = 0usize;

        let mut covered_le = [false; 8];
        let mut covered_be = [false; 8];
        let mut all_le = true;
        let mut all_be = true;

        for (leaf, d) in leaves.iter().zip(&decomps) {
            let Some(rel_i128) = d.const_off.checked_sub(min_off) else {
                all_le = false;
                all_be = false;
                break;
            };
            let Ok(rel) = u32::try_from(rel_i128) else {
                all_le = false;
                all_be = false;
                break;
            };
            if rel + leaf.elem_bytes > total_bytes {
                all_le = false;
                all_be = false;
                break;
            }
            if rel == 0 {
                min_ptr = leaf.ptr;
            }
            min_align = min_align.min(leaf.align.max(1));
            first_pos = first_pos.min(leaf.load_pos);
            last_pos = last_pos.max(leaf.load_pos);

            // Little-endian check: load at byte offset `rel` sits at bit `rel * 8`.
            if leaf.bit_shift == rel * 8 {
                for b in rel..(rel + leaf.elem_bytes) {
                    if covered_le[b as usize] {
                        all_le = false;
                    }
                    covered_le[b as usize] = true;
                }
            } else {
                all_le = false;
            }

            // Big-endian check: single-byte loads at `rel` sit at `(total_bytes - 1 - rel) * 8`.
            if leaf.elem_bytes == 1 && leaf.bit_shift == (total_bytes - 1 - rel) * 8 {
                if covered_be[rel as usize] {
                    all_be = false;
                }
                covered_be[rel as usize] = true;
            } else {
                all_be = false;
            }
        }

        let endian = if all_le && covered_le[..total_bytes as usize].iter().all(|&b| b) {
            Endianness::Little
        } else if all_be && covered_be[..total_bytes as usize].iter().all(|&b| b) {
            Endianness::Big
        } else {
            continue;
        };

        if !min_ptr.is_valid() || first_pos > last_pos {
            continue;
        }

        // Strict soundness check: verify zero intervening aliasing writes, barriers,
        // trapping/unwinding instructions, or non-readonly calls between `first_pos` and `last_pos`.
        let d_min = decomp_cache
            .entry(min_ptr)
            .or_insert_with(|| decompose_ptr(func, module, min_ptr))
            .clone();
        if !intervening_safe_for_join(
            func,
            module,
            ptr_bytes,
            escapes,
            effects,
            decomp_cache,
            &bb_insts,
            &leaves,
            &bb_insts[first_pos..=last_pos],
            &d_min,
            u64::from(total_bytes),
        ) {
            continue;
        }

        let wide_ty = match total_bytes {
            2 => TypeId::I16,
            4 => TypeId::I32,
            8 => TypeId::I64,
            _ => continue,
        };

        for n in tree_nodes {
            consumed_nodes.insert(n);
        }
        plans.push(JoinPlan {
            root_val: root_inst.result,
            insert_after_iid: bb_insts[last_pos],
            min_ptr,
            wide_ty,
            root_ty,
            min_align,
            endian,
        });
    }

    if plans.is_empty() {
        return false;
    }

    for plan in plans {
        // Insert right after `insert_after_iid` (which is guaranteed non-terminator because it is
        // an `Opcode::Load`, so its `next` instruction is valid in `bb`).
        let before_iid = func.inst_links[plan.insert_after_iid.index()].next;
        if !before_iid.is_valid() {
            continue;
        }

        // 1. Emit the single coalesced native load.
        let load_id_est = func.insts.len() as u32;
        let load_val = func.alloc_value(load_id_est, plan.wide_ty, ValueFlags::NONE);
        let (ops_start, ops_len) = func.push_operands(&[plan.min_ptr.raw(), plan.min_align]);
        let load_iid = func.insert_inst_before(
            before_iid,
            Inst {
                op: Opcode::Load,
                flags: InstFlags::NONE,
                result: load_val,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        func.values[load_val.index()].def = load_iid.raw();

        // 2. Optional Bswap for big-endian byte reassembly.
        let ordered_val = if plan.endian == Endianness::Big {
            let bswap_id_est = func.insts.len() as u32;
            let bv = func.alloc_value(bswap_id_est, plan.wide_ty, ValueFlags::NONE);
            let (bs_start, bs_len) = func.push_operands(&[load_val.raw()]);
            let bswap_iid = func.insert_inst_before(
                before_iid,
                Inst {
                    op: Opcode::Bswap,
                    flags: InstFlags::NONE,
                    result: bv,
                    ops_start: bs_start,
                    ops_len: bs_len,
                    aux: 0,
                },
            );
            func.values[bv.index()].def = bswap_iid.raw();
            bv
        } else {
            load_val
        };

        // 3. Optional ZExt if the combining OR/Add tree was wider than the coalesced load.
        let final_val = if plan.wide_ty != plan.root_ty {
            let zext_id_est = func.insts.len() as u32;
            let zv = func.alloc_value(zext_id_est, plan.root_ty, ValueFlags::NONE);
            let (ze_start, ze_len) = func.push_operands(&[ordered_val.raw()]);
            let zext_iid = func.insert_inst_before(
                before_iid,
                Inst {
                    op: Opcode::ZExt,
                    flags: InstFlags::NONE,
                    result: zv,
                    ops_start: ze_start,
                    ops_len: ze_len,
                    aux: 0,
                },
            );
            func.values[zv.index()].def = zext_iid.raw();
            zv
        } else {
            ordered_val
        };

        replace_all_uses_with(func, plan.root_val, final_val);
    }

    true
}

/// Computes the bit mask covered by `leaf` inside a `<= 64`-bit root integer.
#[inline]
fn leaf_bit_mask(leaf: LeafLoad) -> u64 {
    let width_bits = leaf.elem_bytes * 8;
    let base = if width_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << width_bits) - 1
    };
    base.wrapping_shl(leaf.bit_shift)
}

/// Matches a same-block `And(acc, const_mask)` (either operand order), returning `(and_iid, acc, mask)`.
fn match_same_block_and_mask(
    func: &Function,
    bb: BlockId,
    val: ValueId,
    root_bits: u8,
) -> Option<(InstId, ValueId, u64)> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    if func.inst_links.get(iid.index()).map(|l| l.block) != Some(bb) {
        return None;
    }
    let inst = func.insts[iid.index()];
    if inst.op != Opcode::And {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let full = if root_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << root_bits) - 1
    };
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if let Some((c, _)) = const_int_of(func, b) {
        Some((iid, a, (c as u64) & full))
    } else if let Some((c, _)) = const_int_of(func, a) {
        Some((iid, b, (c as u64) & full))
    } else {
        None
    }
}

/// Probes whether `val` is a single shifted or unshifted narrow load leaf in `bb`.
fn probe_load_leaf(
    func: &Function,
    bb: BlockId,
    val: ValueId,
    root_bits: u8,
    pos_map: &FxHashMap<InstId, usize>,
) -> Option<LeafLoad> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    if func.inst_links.get(iid.index()).map(|l| l.block) != Some(bb) {
        return None;
    }
    let inst = func.insts[iid.index()];
    let ops = func.inst_raw_operands(&inst);
    let mut tmp = Vec::with_capacity(1);
    let ok = match inst.op {
        Opcode::Shl if ops.len() >= 2 => {
            let (sh_c, _) = const_int_of(func, ValueId::new(ops[1]))?;
            let sh = u32::try_from(sh_c).ok()?;
            if !sh.is_multiple_of(8) || sh >= u32::from(root_bits) {
                return None;
            }
            extract_shifted_load_leaf(func, bb, ValueId::new(ops[0]), sh, root_bits, pos_map, &mut tmp)
        }
        Opcode::ZExt if !ops.is_empty() => {
            extract_shifted_load_leaf(func, bb, val, 0, root_bits, pos_map, &mut tmp)
        }
        _ => false,
    };
    if ok { tmp.pop() } else { None }
}

#[allow(clippy::too_many_arguments)]
fn collect_load_tree(
    func: &Function,
    bb: BlockId,
    val: ValueId,
    root_bits: u8,
    needed_bits: u64,
    pos_map: &FxHashMap<InstId, usize>,
    leaves: &mut Vec<LeafLoad>,
    tree_nodes: &mut Vec<InstId>,
    depth: usize,
) -> bool {
    if needed_bits == 0 {
        return true;
    }
    if depth > 24 || leaves.len() > 8 {
        return false;
    }
    if const_int_of(func, val).is_some_and(|(c, _)| ((c as u64) & needed_bits) == 0) {
        return true;
    }
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let iid = InstId::new(meta.def);
    if func.inst_links.get(iid.index()).map(|l| l.block) != Some(bb) {
        return false;
    }
    let inst = func.insts[iid.index()];
    let ops = func.inst_raw_operands(&inst);

    match inst.op {
        Opcode::Or if ops.len() >= 2 => {
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            // Masked byte/field insertion: `Or(And(acc, clear_mask), Shl(ZExt(Load), sh))`
            // (symmetric in operand order), common when SROA scalarizes `[u8; 8]` into `i64`.
            for (masked_side, leaf_side) in [(lhs, rhs), (rhs, lhs)] {
                if let Some((and_iid, acc, clear_mask)) =
                    match_same_block_and_mask(func, bb, masked_side, root_bits)
                    && let Some(leaf) = probe_load_leaf(func, bb, leaf_side, root_bits, pos_map)
                {
                    let lmask = leaf_bit_mask(leaf);
                    if (clear_mask & lmask) == 0 && (lmask & needed_bits) == lmask {
                        tree_nodes.push(iid);
                        tree_nodes.push(and_iid);
                        leaves.push(leaf);
                        return collect_load_tree(
                            func,
                            bb,
                            acc,
                            root_bits,
                            needed_bits & clear_mask,
                            pos_map,
                            leaves,
                            tree_nodes,
                            depth + 1,
                        );
                    }
                }
            }
            tree_nodes.push(iid);
            collect_load_tree(
                func,
                bb,
                lhs,
                root_bits,
                needed_bits,
                pos_map,
                leaves,
                tree_nodes,
                depth + 1,
            ) && collect_load_tree(
                func,
                bb,
                rhs,
                root_bits,
                needed_bits,
                pos_map,
                leaves,
                tree_nodes,
                depth + 1,
            )
        }
        Opcode::Add if ops.len() >= 2 => {
            tree_nodes.push(iid);
            collect_load_tree(
                func,
                bb,
                ValueId::new(ops[0]),
                root_bits,
                needed_bits,
                pos_map,
                leaves,
                tree_nodes,
                depth + 1,
            ) && collect_load_tree(
                func,
                bb,
                ValueId::new(ops[1]),
                root_bits,
                needed_bits,
                pos_map,
                leaves,
                tree_nodes,
                depth + 1,
            )
        }
        Opcode::Shl if ops.len() >= 2 => {
            let Some((sh_c, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                return false;
            };
            let Ok(sh) = u32::try_from(sh_c) else {
                return false;
            };
            if !sh.is_multiple_of(8) || sh >= u32::from(root_bits) {
                return false;
            }
            let prev_len = leaves.len();
            if !extract_shifted_load_leaf(func, bb, ValueId::new(ops[0]), sh, root_bits, pos_map, leaves) {
                return false;
            }
            let lmask = leaf_bit_mask(leaves[prev_len]);
            (lmask & needed_bits) == lmask
        }
        Opcode::ZExt if !ops.is_empty() => {
            let prev_len = leaves.len();
            if !extract_shifted_load_leaf(func, bb, val, 0, root_bits, pos_map, leaves) {
                return false;
            }
            let lmask = leaf_bit_mask(leaves[prev_len]);
            (lmask & needed_bits) == lmask
        }
        _ => false,
    }
}

fn extract_shifted_load_leaf(
    func: &Function,
    bb: BlockId,
    val: ValueId,
    bit_shift: u32,
    root_bits: u8,
    pos_map: &FxHashMap<InstId, usize>,
    leaves: &mut Vec<LeafLoad>,
) -> bool {
    // Peel one or more `ZExt` layers down to the narrow `Opcode::Load`.
    let mut cur = val;
    for _ in 0..4 {
        let Some(meta) = func.value_meta(cur) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let iid = InstId::new(meta.def);
        if func.inst_links.get(iid.index()).map(|l| l.block) != Some(bb) {
            return false;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ZExt if !ops.is_empty() => {
                cur = ValueId::new(ops[0]);
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                let elem_bytes = match func.value_type(cur) {
                    Some(TypeId::I8) => 1u32,
                    Some(TypeId::I16) => 2u32,
                    Some(TypeId::I32) => 4u32,
                    _ => return false,
                };
                if bit_shift + elem_bytes * 8 > u32::from(root_bits) {
                    return false;
                }
                let Some(&load_pos) = pos_map.get(&iid) else {
                    return false;
                };
                leaves.push(LeafLoad {
                    load_pos,
                    ptr: ValueId::new(ops[0]),
                    align: ops[1].max(1),
                    elem_bytes,
                    bit_shift,
                });
                return true;
            }
            _ => return false,
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn intervening_safe_for_join(
    func: &Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    escapes: &[EscapeKind],
    effects: Option<&FxHashMap<wz_ir::FuncId, crate::analysis::FnEffectSummary>>,
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    bb_insts: &[InstId],
    leaves: &[LeafLoad],
    slice: &[InstId],
    d_min: &PtrDecomp,
    total_bytes: u64,
) -> bool {
    let all_leaves_scoped_disjoint = |store_iid: InstId| -> bool {
        func.has_alias_scopes()
            && !leaves.is_empty()
            && leaves
                .iter()
                .all(|l| crate::analysis::scoped_noalias(func, bb_insts[l.load_pos], store_iid))
    };
    for &iid in slice {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
            }
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 2 {
                    return false;
                }
                if all_leaves_scoped_disjoint(iid) {
                    continue;
                }
                let dst = ValueId::new(ops[0]);
                let Some(sz) = func
                    .value_type(ValueId::new(ops[1]))
                    .and_then(|t| t.byte_size(ptr_bytes))
                    .map(u64::from)
                else {
                    return false;
                };
                let d_dst = decomp_cache
                    .entry(dst)
                    .or_insert_with(|| decompose_ptr(func, module, dst));
                if alias_decomposed(func, escapes, d_dst, sz, d_min, total_bytes)
                    != AliasResult::NoAlias
                {
                    return false;
                }
            }
            Opcode::Memset | Opcode::Memcpy | Opcode::Memmove => {
                if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                    return false;
                }
                if all_leaves_scoped_disjoint(iid) {
                    continue;
                }
                let dst = ValueId::new(ops[0]);
                let Some(len) = const_int_of(func, ValueId::new(ops[2]))
                    .and_then(|(c, _)| u64::try_from(c).ok())
                else {
                    return false;
                };
                if len == 0 {
                    continue;
                }
                let d_dst = decomp_cache
                    .entry(dst)
                    .or_insert_with(|| decompose_ptr(func, module, dst));
                if alias_decomposed(func, escapes, d_dst, len, d_min, total_bytes)
                    != AliasResult::NoAlias
                {
                    return false;
                }
            }
            Opcode::Call => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(callee) = cd.target else {
                    return false;
                };
                let Some(sum) = effects.and_then(|m| m.get(&callee)) else {
                    return false;
                };
                if !(sum.readonly && sum.nounwind && sum.willreturn) {
                    return false;
                }
            }
            Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::VecMaskedStore
            | Opcode::InlineAsm
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Invoke
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Trap
            | Opcode::Unreachable
            | Opcode::Resume => return false,
            _ => {
                if !matches!(
                    classify_inst_effect(func, &inst, effects),
                    EffectKind::Pure | EffectKind::ReadOnly
                ) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    use super::*;
    use crate::fuzz::diff_check_pass;

    fn test_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").unwrap()
    }

    #[test]
    fn coalesces_4_byte_little_endian_load_to_single_i32_load() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function("read_le32", vec![TypeId::PTR], vec![TypeId::I32], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let mut acc = fb.const_int(TypeId::I32, 0);
            for k in 0..4u128 {
                let pk = if k == 0 {
                    p
                } else {
                    let c = fb.const_int(TypeId::I64, k);
                    fb.ptr_offset(p, c)
                };
                let b = fb.load(pk, TypeId::I8, 1);
                let z = fb.cast(Opcode::ZExt, b, TypeId::I32);
                let sh = fb.const_int(TypeId::I32, k * 8);
                let s = fb.binop(Opcode::Shl, InstFlags::NONE, z, sh);
                acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, s);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let driver = mb.declare_function("drv", vec![TypeId::I64], vec![TypeId::I32], CallingConv::Rust);
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let v = fb.const_int(TypeId::I64, 0x0807_0605_0403_0201);
            fb.store(p, v, 8);
            let r = fb.call(f, &[p], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &module,
            &LoadJoinPass,
            driver,
            &[InterpValue::i64(0)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let rf = after.defined_func(f).unwrap();
        let has_i32_load = rf.block_insts(BlockId::new(0)).any(|iid| {
            let inst = &rf.insts[iid.index()];
            inst.op == Opcode::Load && rf.value_type(inst.result) == Some(TypeId::I32)
        });
        assert!(has_i32_load, "expected 4 byte loads to coalesce into I32 Load");
    }

    #[test]
    fn coalesces_4_byte_big_endian_load_to_i32_load_plus_bswap() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function("read_be32", vec![TypeId::PTR], vec![TypeId::I32], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let mut acc = fb.const_int(TypeId::I32, 0);
            for k in 0..4u128 {
                let pk = if k == 0 {
                    p
                } else {
                    let c = fb.const_int(TypeId::I64, k);
                    fb.ptr_offset(p, c)
                };
                let b = fb.load(pk, TypeId::I8, 1);
                let z = fb.cast(Opcode::ZExt, b, TypeId::I32);
                let sh = fb.const_int(TypeId::I32, (3 - k) * 8);
                let s = fb.binop(Opcode::Shl, InstFlags::NONE, z, sh);
                acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, s);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let driver = mb.declare_function("drv", vec![TypeId::I64], vec![TypeId::I32], CallingConv::Rust);
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let s = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(s);
            let v = fb.const_int(TypeId::I64, 0x0807_0605_0403_0201);
            fb.store(p, v, 8);
            let r = fb.call(f, &[p], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &module,
            &LoadJoinPass,
            driver,
            &[InterpValue::i64(0)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let rf = after.defined_func(f).unwrap();
        let has_bswap = rf
            .block_insts(BlockId::new(0))
            .any(|iid| rf.insts[iid.index()].op == Opcode::Bswap);
        assert!(has_bswap, "expected big-endian 4-byte load to emit I32 Load + Bswap");
    }

    #[test]
    fn refuses_coalesce_across_may_alias_cell_store() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "read_aliased",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let p = fb.param(0);
            let q = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let b0v = fb.load(p, TypeId::I8, 1);
            let patch = fb.const_int(TypeId::I8, 0xFF);
            fb.store(q, patch, 1);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p1 = fb.ptr_offset(p, c1);
            let b1v = fb.load(p1, TypeId::I8, 1);
            let z0 = fb.cast(Opcode::ZExt, b0v, TypeId::I32);
            let z1 = fb.cast(Opcode::ZExt, b1v, TypeId::I32);
            let c8 = fb.const_int(TypeId::I32, 8);
            let s1 = fb.binop(Opcode::Shl, InstFlags::NONE, z1, c8);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, z0, s1);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let pres = LoadJoinPass
            .run(module.defined_func_mut(f).unwrap(), None, &cfg, &mut cache)
            .unwrap();
        assert_eq!(pres, PreservedAnalyses::ALL, "must NOT coalesce across MayAlias store");
    }

    #[test]
    fn coalesces_8byte_masked_byte_insert_chain_into_single_i64_load() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "masked_read_u64",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let p = fb.param(0);
            let mut acc = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            for i in 0u64..8 {
                let ptr = if i == 0 {
                    p
                } else {
                    let off = fb.const_int(TypeId::I64, u128::from(i));
                    fb.ptr_offset(p, off)
                };
                let byte = fb.load(ptr, TypeId::I8, 1);
                let z = fb.cast(Opcode::ZExt, byte, TypeId::I64);
                let masked = {
                    let clear = !(0xffu64 << (i * 8));
                    let cm = fb.const_int(TypeId::I64, u128::from(clear));
                    fb.binop(Opcode::And, InstFlags::NONE, acc, cm)
                };
                let shifted = if i == 0 {
                    z
                } else {
                    let sh = fb.const_int(TypeId::I64, u128::from(i * 8));
                    fb.binop(Opcode::Shl, InstFlags::NONE, z, sh)
                };
                acc = fb.binop(Opcode::Or, InstFlags::NONE, masked, shifted);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let driver = mb.declare_function("driver", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(driver);
            let init = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let slot = fb.create_slot(8, 8);
            let sp = fb.addr_of_slot(slot);
            let magic = fb.const_int(TypeId::I64, 0x0123_4567_89ab_cdef);
            fb.store(sp, magic, 8);
            let res = fb.call(f, &[sp, init], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        cfg.level = OptLevel::Aggressive;
        let after = diff_check_pass(
            &module,
            &LoadJoinPass,
            driver,
            &[InterpValue::i64(0xdead_beef_cafe_babeu64 as i64)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let rf = after.defined_func(f).unwrap();
        let has_i64_load = rf.block_insts(BlockId::new(0)).any(|iid| {
            let inst = rf.insts[iid.index()];
            inst.op == Opcode::Load && rf.value_type(inst.result) == Some(TypeId::I64)
        });
        assert!(has_i64_load, "expected 8-byte masked insert chain to coalesce into I64 Load");
    }

    #[test]
    fn refuses_partial_masked_insert_preserving_live_upper_bits() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "partial_masked",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let p = fb.param(0);
            let init = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let b0v = fb.load(p, TypeId::I8, 1);
            let z0 = fb.cast(Opcode::ZExt, b0v, TypeId::I64);
            let m0 = fb.const_int(TypeId::I64, !0xffu64 as u128);
            let a0 = fb.binop(Opcode::And, InstFlags::NONE, init, m0);
            let o0 = fb.binop(Opcode::Or, InstFlags::NONE, a0, z0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p1 = fb.ptr_offset(p, c1);
            let b1v = fb.load(p1, TypeId::I8, 1);
            let z1 = fb.cast(Opcode::ZExt, b1v, TypeId::I64);
            let c8 = fb.const_int(TypeId::I64, 8);
            let s1 = fb.binop(Opcode::Shl, InstFlags::NONE, z1, c8);
            let m1 = fb.const_int(TypeId::I64, !0xff00u64 as u128);
            let a1 = fb.binop(Opcode::And, InstFlags::NONE, o0, m1);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, a1, s1);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let pres = LoadJoinPass
            .run(module.defined_func_mut(f).unwrap(), None, &cfg, &mut cache)
            .unwrap();
        assert_eq!(
            pres,
            PreservedAnalyses::ALL,
            "must NOT coalesce when live upper bits of initial accumulator survive"
        );
    }
}
