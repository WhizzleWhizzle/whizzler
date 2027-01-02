//! Loop-invariant `UDiv`/`URem` strength reduction (`umulh` Barrett reduction + power-of-2
//! fast path) and call-loop hoist policy for [`LicmPass`](super::licm::LicmPass).
//!
//! - **Case A (loop-invariant `I64` divisor `d`):** Precomputes `m = u64::MAX / safe_d` once in
//!   the loop preheader and replaces every in-loop `URem(x, d)` / `UDiv(x, d)` with a branchless
//!   4-instruction Barrett sequence (`umulh(x, m)`, `r = x - q * d`, `r >= d ? r - d : r`),
//!   exact for all `x: u64` and `d >= 1`.
//! - **Case B (loop-varying `I64` `URem(x, d)`):** Splits a 2-cycle `(d & (d - 1)) == 0 -> x & (d - 1)`
//!   fast path for power-of-2 table/ring-buffer divisors (e.g. `regex_automata::Utf8SuffixMap`),
//!   guarded by idempotency so repeated `LicmPass` runs never re-split the slow arm.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, DataId, DataSection, Function, ICmpPred, Inst, InstFlags, InstId, Module,
    Opcode, StackSlot, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{
    const_int_of, insert_const_int_before, replace_all_uses_with, split_block_before,
    unlink_inst_clean,
};
use crate::pipeline::OptPipelineConfig;

/// Returns `true` when `inst` computes the address of a `DataSection::Tls` global.
#[inline]
pub(super) fn is_tls_global(module: Option<&Module>, func: &Function, inst: &Inst) -> bool {
    inst.op == Opcode::AddrOfGlobal
        && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
        && module.is_some_and(|m| {
            func.inst_raw_operands(inst)
                .first()
                .and_then(|&raw| m.data_object(DataId::new(raw)))
                .is_some_and(|d| d.section == DataSection::Tls)
        })
}

/// Returns `true` if `inst` should NOT be hoisted out of a call-bearing loop.
pub(super) fn skip_call_loop_hoist(
    func: &Function,
    module: Option<&Module>,
    lp_blocks: &[BlockId],
    inst: &Inst,
    loop_has_call: bool,
    loop_has_hot_call: bool,
) -> bool {
    match inst.op {
        Opcode::AddrOfGlobal => {
            if is_tls_global(module, func, inst) {
                return false;
            }
            loop_has_call
                && crate::passes::licm_store_sink::has_non_load_use_in_loop(
                    func,
                    lp_blocks,
                    inst.result,
                )
        }
        Opcode::ConstVec => {
            loop_has_hot_call
                || lp_blocks.iter().any(|&b| {
                    !func.blocks[b.index()].cold
                        && func.block_insts(b).any(|id| {
                            let i = func.insts[id.index()];
                            matches!(i.op, Opcode::Memcpy | Opcode::Memmove | Opcode::Memset)
                                && !crate::passes::licm_store_sink::is_small_const_memop(func, &i)
                        })
                })
        }
        _ => false,
    }
}

fn value_def_inst(func: &Function, v: ValueId) -> Option<(InstId, Inst)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    let bb = func.inst_links.get(iid.index())?.block;
    bb.is_valid().then(|| (iid, func.insts[iid.index()]))
}

fn is_loop_inv(func: &Function, v: ValueId, loop_blocks: &FxHashSet<BlockId>) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    func.inst_links
        .get(meta.def as usize)
        .is_some_and(|l| l.block.is_valid() && !loop_blocks.contains(&l.block))
}

/// Returns `true` if `d` is provably non-zero at `use_bb` (by definition or dominating branch).
fn is_provably_nonzero_at(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    use_bb: BlockId,
    d: ValueId,
) -> bool {
    if let Some((c, _)) = const_int_of(func, d) {
        return c != 0;
    }
    if let Some((_, di)) = value_def_inst(func, d) {
        let ops = func.inst_raw_operands(&di);
        match di.op {
            Opcode::Or if ops.len() >= 2 => {
                if const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c != 0)
                    || const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c != 0)
                {
                    return true;
                }
            }
            Opcode::Add
                if ops.len() >= 2
                    && di.flags.contains(InstFlags::NUW)
                    && (const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c != 0)
                        || const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c != 0)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    let mut cur = use_bb;
    for _ in 0..16 {
        let idom = dom.idom(cur);
        if idom.is_none() || idom == Some(cur) {
            break;
        }
        let p = idom.unwrap();
        let last = func.blocks[p.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let tops = func.inst_raw_operands(&term);
            if term.op == Opcode::Branch && tops.len() >= 3 {
                let (cond_v, t_bb, f_bb) = (
                    ValueId::new(tops[0]),
                    BlockId::new(tops[1]),
                    BlockId::new(tops[2]),
                );
                let takes_true = t_bb != f_bb
                    && cfg.preds(t_bb).len() == 1
                    && dom.dominates(t_bb, use_bb);
                let takes_false = t_bb != f_bb
                    && cfg.preds(f_bb).len() == 1
                    && dom.dominates(f_bb, use_bb);
                if (takes_true || takes_false)
                    && let Some((_, ci)) = value_def_inst(func, cond_v)
                    && ci.op == Opcode::ICmp
                    && let Some(pred) = ICmpPred::from_u16(ci.aux)
                {
                    let cops = func.inst_raw_operands(&ci);
                    if cops.len() >= 2 {
                        let (l, r) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                        let is_d_zero = (l == d
                            && const_int_of(func, r).is_some_and(|(c, _)| c == 0))
                            || (r == d && const_int_of(func, l).is_some_and(|(c, _)| c == 0));
                        if is_d_zero
                            && ((takes_false && pred == ICmpPred::Eq)
                                || (takes_true && matches!(pred, ICmpPred::Ne | ICmpPred::Ugt)))
                        {
                            return true;
                        }
                        if l == d
                            && const_int_of(func, r).is_some_and(|(c, _)| c >= 1)
                            && takes_true
                            && matches!(pred, ICmpPred::Uge | ICmpPred::Ugt | ICmpPred::Eq)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        cur = p;
    }
    false
}

/// Checks if `use_bb` is already guarded as the non-pow2 slow arm of a `(d & (d - 1)) == 0` check.
fn is_already_non_pow2_arm(func: &Function, cfg: &CfgInfo, use_bb: BlockId, d: ValueId) -> bool {
    let preds = cfg.preds(use_bb);
    if preds.len() != 1 {
        return false;
    }
    let p = preds[0];
    let last = func.blocks[p.index()].last_inst;
    if !last.is_valid() {
        return false;
    }
    let term = func.insts[last.index()];
    let tops = func.inst_raw_operands(&term);
    if term.op != Opcode::Branch || tops.len() < 3 || BlockId::new(tops[2]) != use_bb {
        return false;
    }
    let Some((_, ci)) = value_def_inst(func, ValueId::new(tops[0])) else {
        return false;
    };
    if ci.op != Opcode::ICmp || ICmpPred::from_u16(ci.aux) != Some(ICmpPred::Eq) {
        return false;
    }
    let cops = func.inst_raw_operands(&ci);
    if cops.len() < 2 {
        return false;
    }
    let (l, r) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let bits_v = if const_int_of(func, r).is_some_and(|(c, _)| c == 0) {
        l
    } else if const_int_of(func, l).is_some_and(|(c, _)| c == 0) {
        r
    } else {
        return false;
    };
    let Some((_, ai)) = value_def_inst(func, bits_v) else {
        return false;
    };
    if ai.op != Opcode::And {
        return false;
    }
    let aops = func.inst_raw_operands(&ai);
    aops.len() >= 2 && (ValueId::new(aops[0]) == d || ValueId::new(aops[1]) == d)
}

fn insert_val_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> ValueId {
    let iid = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(ops);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn insert_void_before(func: &mut Function, before: InstId, op: Opcode, ops: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(ops);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn append_val_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> ValueId {
    let iid = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn append_void_inst(func: &mut Function, bb: BlockId, op: Opcode, ops: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let iid = InstId::from_usize(func.insts.len());
    let v = func.alloc_value(iid.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: v,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    v
}

/// Strength-reduces in-loop non-constant `I64` `URem`/`UDiv` instructions.
/// Returns `(changed, cfg_changed)`.
pub(super) fn run_loop_div_opt(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    cfg: &OptPipelineConfig,
) -> (bool, bool) {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || func.meta.cold
        || loops.loops.is_empty()
    {
        return (false, false);
    }
    if !func
        .insts
        .iter()
        .any(|i| matches!(i.op, Opcode::URem | Opcode::UDiv) && i.result.is_valid())
    {
        return (false, false);
    }

    let mut changed = false;
    // Cached Barrett preheader values per `(preheader, divisor)`: `(m128, sh64, one)`.
    let mut barrett_cache: FxHashMap<(BlockId, ValueId), (ValueId, ValueId, ValueId)> =
        FxHashMap::default();
    type Pow2Split = (BlockId, InstId, Option<(BlockId, InstId)>);
    let mut pow2_splits: Vec<Pow2Split> = Vec::new();

    for lp in loops.loops.iter().rev() {
        if func.blocks[lp.header.index()].cold {
            continue;
        }
        let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        let preheader = lp.preheader.and_then(|ph| {
            let last = func.blocks[ph.index()].last_inst;
            (last.is_valid()
                && func.insts[last.index()].op == Opcode::Jump
                && func.inst_raw_operands(&func.insts[last.index()]).first().copied()
                    == Some(lp.header.raw()))
            .then_some((ph, last))
        });

        for &bb in &lp.blocks {
            if func.blocks[bb.index()].cold || func.blocks[bb.index()].region.is_valid() {
                continue;
            }
            let iids: Vec<InstId> = func.block_insts(bb).collect();
            for iid in iids {
                let inst = func.insts[iid.index()];
                if !matches!(inst.op, Opcode::URem | Opcode::UDiv)
                    || func.value_type(inst.result) != Some(TypeId::I64)
                {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    continue;
                }
                let (x, d) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, d).is_some()
                    || !is_provably_nonzero_at(func, cfg_info, dom, bb, d)
                {
                    continue;
                }

                // Case A: loop-invariant divisor with dedicated jump preheader -> Barrett `umulh`.
                if let Some((ph, ph_term)) = preheader
                    && is_loop_inv(func, d, &loop_blocks)
                {
                    let (m128, sh64, one) = *barrett_cache.entry((ph, d)).or_insert_with(|| {
                        let zero = insert_const_int_before(func, ph_term, TypeId::I64, 0);
                        let one = insert_const_int_before(func, ph_term, TypeId::I64, 1);
                        let umax =
                            insert_const_int_before(func, ph_term, TypeId::I64, u64::MAX as u128);
                        let is_z = insert_val_before(
                            func,
                            ph_term,
                            Opcode::ICmp,
                            InstFlags::NONE,
                            TypeId::I1,
                            &[d.raw(), zero.raw()],
                            ICmpPred::Eq as u16,
                        );
                        let safe_d = insert_val_before(
                            func,
                            ph_term,
                            Opcode::Select,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[is_z.raw(), one.raw(), d.raw()],
                            0,
                        );
                        let m = insert_val_before(
                            func,
                            ph_term,
                            Opcode::UDiv,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[umax.raw(), safe_d.raw()],
                            0,
                        );
                        let m128 = insert_val_before(
                            func,
                            ph_term,
                            Opcode::ZExt,
                            InstFlags::NONE,
                            TypeId::I128,
                            &[m.raw()],
                            0,
                        );
                        let sh64 = insert_const_int_before(func, ph_term, TypeId::I128, 64);
                        (m128, sh64, one)
                    });

                    let x128 = insert_val_before(
                        func,
                        iid,
                        Opcode::ZExt,
                        InstFlags::NONE,
                        TypeId::I128,
                        &[x.raw()],
                        0,
                    );
                    let prod = insert_val_before(
                        func,
                        iid,
                        Opcode::Mul,
                        InstFlags::NONE,
                        TypeId::I128,
                        &[x128.raw(), m128.raw()],
                        0,
                    );
                    let hi128 = insert_val_before(
                        func,
                        iid,
                        Opcode::LShr,
                        InstFlags::NONE,
                        TypeId::I128,
                        &[prod.raw(), sh64.raw()],
                        0,
                    );
                    let q = insert_val_before(
                        func,
                        iid,
                        Opcode::Trunc,
                        InstFlags::NONE,
                        TypeId::I64,
                        &[hi128.raw()],
                        0,
                    );
                    let qd = insert_val_before(
                        func,
                        iid,
                        Opcode::Mul,
                        InstFlags::NONE,
                        TypeId::I64,
                        &[q.raw(), d.raw()],
                        0,
                    );
                    let r = insert_val_before(
                        func,
                        iid,
                        Opcode::Sub,
                        InstFlags::NONE,
                        TypeId::I64,
                        &[x.raw(), qd.raw()],
                        0,
                    );
                    let ge = insert_val_before(
                        func,
                        iid,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[r.raw(), d.raw()],
                        ICmpPred::Uge as u16,
                    );
                    let repl = if inst.op == Opcode::URem {
                        let r_sub = insert_val_before(
                            func,
                            iid,
                            Opcode::Sub,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[r.raw(), d.raw()],
                            0,
                        );
                        insert_val_before(
                            func,
                            iid,
                            Opcode::Select,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[ge.raw(), r_sub.raw(), r.raw()],
                            0,
                        )
                    } else {
                        let q_inc = insert_val_before(
                            func,
                            iid,
                            Opcode::Add,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[q.raw(), one.raw()],
                            0,
                        );
                        insert_val_before(
                            func,
                            iid,
                            Opcode::Select,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[ge.raw(), q_inc.raw(), q.raw()],
                            0,
                        )
                    };
                    replace_all_uses_with(func, inst.result, repl);
                    unlink_inst_clean(func, iid);
                    // An inner loop without its own preheader may have picked it for a split.
                    pow2_splits.retain(|&(_, split_iid, _)| split_iid != iid);
                    changed = true;
                    continue;
                }

                // Case B: non-invariant in-loop `URem(x, d)` -> 2-cycle `(d & (d - 1)) == 0` fast
                // path, with an outer-loop cached-divisor Barrett `umulh` slow arm (turns repeated
                // non-pow2 table-length modulos like `regex_automata::Utf8SuffixMap` `len == 640`
                // from 50-cycle 64-bit `div` into 4-cycle `mul` after the first iteration).
                if inst.op == Opcode::URem
                    && pow2_splits.len() < 2
                    && !pow2_splits.iter().any(|&(b, _, _)| b == bb)
                    && !is_already_non_pow2_arm(func, cfg_info, bb, d)
                {
                    let outer_ph = loops
                        .loops
                        .iter()
                        .filter(|cand| {
                            !func.blocks[cand.header.index()].cold && cand.blocks.contains(&bb)
                        })
                        .find_map(|cand| {
                            let ph = cand.preheader?;
                            if func.blocks[ph.index()].cold
                                || func.blocks[ph.index()].region.is_valid()
                                || !dom.dominates(ph, bb)
                            {
                                return None;
                            }
                            let last = func.blocks[ph.index()].last_inst;
                            (last.is_valid()
                                && func.insts[last.index()].op == Opcode::Jump
                                && func.inst_raw_operands(&func.insts[last.index()]).first().copied()
                                    == Some(cand.header.raw()))
                            .then_some((ph, last))
                        });
                    pow2_splits.push((bb, iid, outer_ph));
                }
            }
        }
    }

    let mut cfg_changed = false;
    for (orig_bb, split_iid, outer_ph) in pow2_splits {
        let inst = func.insts[split_iid.index()];
        let ops = func.inst_raw_operands(&inst);
        let (x, d, old_res) = (ValueId::new(ops[0]), ValueId::new(ops[1]), inst.result);
        let cont_bb = split_block_before(func, orig_bb, split_iid);
        let fast_bb = func.create_block();
        let slow_bb = func.create_block();
        let reg = func.blocks[orig_bb.index()].region;
        func.blocks[fast_bb.index()].region = reg;
        func.blocks[slow_bb.index()].region = reg;

        let one = append_const_int(func, orig_bb, TypeId::I64, 1);
        let zero = append_const_int(func, orig_bb, TypeId::I64, 0);
        let d_m1 = append_val_inst(
            func,
            orig_bb,
            Opcode::Sub,
            InstFlags::NONE,
            TypeId::I64,
            &[d.raw(), one.raw()],
            0,
        );
        let bits = append_val_inst(
            func,
            orig_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I64,
            &[d.raw(), d_m1.raw()],
            0,
        );
        let is_p2 = append_val_inst(
            func,
            orig_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[bits.raw(), zero.raw()],
            ICmpPred::Eq as u16,
        );
        append_void_inst(
            func,
            orig_bb,
            Opcode::Branch,
            &[is_p2.raw(), fast_bb.raw(), slow_bb.raw()],
        );

        let fast_r = append_val_inst(
            func,
            fast_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I64,
            &[x.raw(), d_m1.raw()],
            0,
        );
        append_void_inst(func, fast_bb, Opcode::Jump, &[cont_bb.raw()]);

        let (slow_exit_bb, slow_r) = if let Some((_ph, ph_term)) = outer_ph
            && !reg.is_valid()
        {
            // Two private 8-byte slots initialized to `0` in the outermost loop preheader
            // (promoted directly to loop-carried SSA registers by post-LICM `SroaMem2RegPass`).
            let slot_d = func.create_slot(StackSlot {
                size: 8,
                align: 8,
                addr_taken: false,
                name: None,
                scalable: false,
            });
            let slot_m = func.create_slot(StackSlot {
                size: 8,
                align: 8,
                addr_taken: false,
                name: None,
                scalable: false,
            });
            let addr_d = insert_val_before(
                func,
                ph_term,
                Opcode::AddrOfSlot,
                InstFlags::NONE,
                TypeId::PTR,
                &[slot_d.raw()],
                0,
            );
            let addr_m = insert_val_before(
                func,
                ph_term,
                Opcode::AddrOfSlot,
                InstFlags::NONE,
                TypeId::PTR,
                &[slot_m.raw()],
                0,
            );
            let init_z = insert_const_int_before(func, ph_term, TypeId::I64, 0);
            insert_void_before(func, ph_term, Opcode::Store, &[addr_d.raw(), init_z.raw(), 8]);
            insert_void_before(func, ph_term, Opcode::Store, &[addr_m.raw(), init_z.raw(), 8]);

            let hit_bb = func.create_block();
            let miss_bb = func.create_block();
            let barrett_bb = func.create_block();
            func.blocks[miss_bb.index()].cold = true;

            let cached_d = append_val_inst(
                func,
                slow_bb,
                Opcode::Load,
                InstFlags::NONE,
                TypeId::I64,
                &[addr_d.raw(), 8],
                0,
            );
            let is_hit = append_val_inst(
                func,
                slow_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[d.raw(), cached_d.raw()],
                ICmpPred::Eq as u16,
            );
            append_void_inst(
                func,
                slow_bb,
                Opcode::Branch,
                &[is_hit.raw(), hit_bb.raw(), miss_bb.raw()],
            );

            let m_hit = append_val_inst(
                func,
                hit_bb,
                Opcode::Load,
                InstFlags::NONE,
                TypeId::I64,
                &[addr_m.raw(), 8],
                0,
            );
            append_void_inst(func, hit_bb, Opcode::Jump, &[barrett_bb.raw()]);

            let umax = append_const_int(func, miss_bb, TypeId::I64, u64::MAX as u128);
            let m_miss = append_val_inst(
                func,
                miss_bb,
                Opcode::UDiv,
                InstFlags::NONE,
                TypeId::I64,
                &[umax.raw(), d.raw()],
                0,
            );
            append_void_inst(func, miss_bb, Opcode::Store, &[addr_d.raw(), d.raw(), 8]);
            append_void_inst(func, miss_bb, Opcode::Store, &[addr_m.raw(), m_miss.raw(), 8]);
            append_void_inst(func, miss_bb, Opcode::Jump, &[barrett_bb.raw()]);

            let m = append_val_inst(
                func,
                barrett_bb,
                Opcode::Phi,
                InstFlags::NONE,
                TypeId::I64,
                &[hit_bb.raw(), m_hit.raw(), miss_bb.raw(), m_miss.raw()],
                0,
            );
            let x128 = append_val_inst(
                func,
                barrett_bb,
                Opcode::ZExt,
                InstFlags::NONE,
                TypeId::I128,
                &[x.raw()],
                0,
            );
            let m128 = append_val_inst(
                func,
                barrett_bb,
                Opcode::ZExt,
                InstFlags::NONE,
                TypeId::I128,
                &[m.raw()],
                0,
            );
            let prod = append_val_inst(
                func,
                barrett_bb,
                Opcode::Mul,
                InstFlags::NONE,
                TypeId::I128,
                &[x128.raw(), m128.raw()],
                0,
            );
            let sh64 = append_const_int(func, barrett_bb, TypeId::I128, 64);
            let hi128 = append_val_inst(
                func,
                barrett_bb,
                Opcode::LShr,
                InstFlags::NONE,
                TypeId::I128,
                &[prod.raw(), sh64.raw()],
                0,
            );
            let q = append_val_inst(
                func,
                barrett_bb,
                Opcode::Trunc,
                InstFlags::NONE,
                TypeId::I64,
                &[hi128.raw()],
                0,
            );
            let qd = append_val_inst(
                func,
                barrett_bb,
                Opcode::Mul,
                InstFlags::NONE,
                TypeId::I64,
                &[q.raw(), d.raw()],
                0,
            );
            let r = append_val_inst(
                func,
                barrett_bb,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[x.raw(), qd.raw()],
                0,
            );
            let ge = append_val_inst(
                func,
                barrett_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[r.raw(), d.raw()],
                ICmpPred::Uge as u16,
            );
            let r_sub = append_val_inst(
                func,
                barrett_bb,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[r.raw(), d.raw()],
                0,
            );
            let rem = append_val_inst(
                func,
                barrett_bb,
                Opcode::Select,
                InstFlags::NONE,
                TypeId::I64,
                &[ge.raw(), r_sub.raw(), r.raw()],
                0,
            );
            append_void_inst(func, barrett_bb, Opcode::Jump, &[cont_bb.raw()]);
            (barrett_bb, rem)
        } else {
            let rem = append_val_inst(
                func,
                slow_bb,
                Opcode::URem,
                InstFlags::NONE,
                TypeId::I64,
                &[x.raw(), d.raw()],
                0,
            );
            append_void_inst(func, slow_bb, Opcode::Jump, &[cont_bb.raw()]);
            (slow_bb, rem)
        };

        let phi_val = insert_val_before(
            func,
            split_iid,
            Opcode::Phi,
            InstFlags::NONE,
            TypeId::I64,
            &[fast_bb.raw(), fast_r.raw(), slow_exit_bb.raw(), slow_r.raw()],
            0,
        );
        replace_all_uses_with(func, old_res, phi_val);
        unlink_inst_clean(func, split_iid);
        changed = true;
        cfg_changed = true;
    }

    (changed, cfg_changed)
}

#[cfg(test)]
mod tests {
    use super::super::LicmPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn barrett_loop_invariant_urem_and_udiv_match_exact_u64_edge_cases() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "inv_div_mod",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, ph, lp, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (x0, d, n) = (b.param(0), b.param(1), b.param(2));
            let z = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let bad = b.icmp(ICmpPred::Eq, d, z);
            b.branch(bad, exit, ph);

            b.switch_to_block(ph);
            b.jump(lp);

            b.switch_to_block(lp);
            let (i_phi, i) = b.phi(TypeId::I64, &[(ph, z)]);
            let (x_phi, x) = b.phi(TypeId::I64, &[(ph, x0)]);
            let (a_phi, acc) = b.phi(TypeId::I64, &[(ph, z)]);
            let rem = b.binop(Opcode::URem, InstFlags::NONE, x, d);
            let quo = b.binop(Opcode::UDiv, InstFlags::NONE, x, d);
            let acc1 = b.add(acc, rem);
            let acc2 = b.binop(Opcode::Xor, InstFlags::NONE, acc1, quo);
            let x_next = b.add(x, c1);
            let i_next = b.add(i, c1);
            b.add_phi_incoming(i_phi, lp, i_next);
            b.add_phi_incoming(x_phi, lp, x_next);
            b.add_phi_incoming(a_phi, lp, acc2);
            let more = b.icmp(ICmpPred::Ult, i_next, n);
            b.branch(more, lp, exit);

            b.switch_to_block(exit);
            let (_, out) = b.phi(TypeId::I64, &[(entry, z), (lp, acc2)]);
            b.ret(&[out]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LicmPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let live_insts: Vec<_> = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .map(|iid| f.insts[iid.index()])
            .collect();
        assert!(
            live_insts
                .iter()
                .any(|i| i.op == Opcode::LShr && f.value_type(i.result) == Some(TypeId::I128)),
            "expected Barrett I128 umulh shift"
        );
        assert_eq!(
            live_insts.iter().filter(|i| i.op == Opcode::URem).count(),
            0,
            "expected URem eliminated from loop"
        );

        let divisors: &[u64] = &[
            1,
            2,
            3,
            5,
            7,
            16,
            1009,
            1024,
            (1u64 << 63) - 1,
            1u64 << 63,
            (1u64 << 63) + 1,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &d in divisors {
            for &x0 in &[0u64, 1, d.saturating_sub(1), d, u64::MAX - 3] {
                let args = [
                    InterpValue::i64(x0 as i64),
                    InterpValue::i64(d as i64),
                    InterpValue::i64(5),
                ];
                let InterpStatus::Returned(rr) =
                    Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status
                else {
                    panic!("orig");
                };
                let InterpStatus::Returned(ro) =
                    Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status
                else {
                    panic!("opt");
                };
                assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "x0={x0} d={d}");
            }
        }
    }

    #[test]
    fn non_invariant_in_loop_urem_pow2_fast_path_is_exact_and_idempotent() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let touch = mb.declare_extern(
            "touch",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "reloaded_urem",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, lp, do_rem, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (dp, x0, n) = (b.param(0), b.param(1), b.param(2));
            let z = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            b.jump(lp);

            b.switch_to_block(lp);
            let (i_phi, i) = b.phi(TypeId::I64, &[(entry, z)]);
            let (a_phi, acc) = b.phi(TypeId::I64, &[(entry, z)]);
            let d = b.load(dp, TypeId::I64, 8);
            let is_z = b.icmp(ICmpPred::Eq, d, z);
            b.branch(is_z, exit, do_rem);

            b.switch_to_block(do_rem);
            let x = b.add(x0, i);
            let rem = b.binop(Opcode::URem, InstFlags::NONE, x, d);
            let acc_n = b.add(acc, rem);
            let i_n = b.add(i, c1);
            b.call(touch, &[dp], TypeId::VOID, None, None);
            b.add_phi_incoming(i_phi, do_rem, i_n);
            b.add_phi_incoming(a_phi, do_rem, acc_n);
            let more = b.icmp(ICmpPred::Ult, i_n, n);
            b.branch(more, lp, exit);

            b.switch_to_block(exit);
            let (_, out) = b.phi(TypeId::I64, &[(lp, acc), (do_rem, acc_n)]);
            b.ret(&[out]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LicmPass);
        pipe.run_module(&mut opt, None).unwrap();
        let blocks_after_first = opt.defined_func(fid).unwrap().blocks.len();
        pipe.run_module(&mut opt, None).unwrap(); // verify idempotency!
        verify_module(&opt).unwrap();
        let f = opt.defined_func(fid).unwrap();
        assert_eq!(
            f.blocks.len(),
            blocks_after_first,
            "expected idempotent pow2 + cached-Barrett split"
        );
        assert!(f.insts.iter().any(|i| i.op == Opcode::And), "expected pow2 And fast path");
        assert!(
            f.insts
                .iter()
                .any(|i| i.op == Opcode::LShr && f.value_type(i.result) == Some(TypeId::I128)),
            "expected cached-divisor Barrett I128 umulh slow arm"
        );

        for d in [1u64, 2, 3, 16, 320, 640, 1009, 1024, u64::MAX] {
            let mut vr = Interpreter::new(&orig, InterpConfig::default());
            let mut vo = Interpreter::new(&opt, InterpConfig::default());
            vr.register_extern("touch", |_, _| Ok(wz_ir::ExternAction::Return(vec![])));
            vo.register_extern("touch", |_, _| Ok(wz_ir::ExternAction::Return(vec![])));
            let pr = vr.memory_mut().alloc_external(&d.to_le_bytes(), 8, true);
            let po = vo.memory_mut().alloc_external(&d.to_le_bytes(), 8, true);
            let ar = [InterpValue::Ptr(pr), InterpValue::i64(1234567), InterpValue::i64(8)];
            let ao = [InterpValue::Ptr(po), InterpValue::i64(1234567), InterpValue::i64(8)];
            let InterpStatus::Returned(rr) = vr.run(fid, &ar).unwrap().status else { panic!("orig") };
            let InterpStatus::Returned(ro) = vo.run(fid, &ao).unwrap().status else { panic!("opt") };
            assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "d={d}");
        }
    }

    #[test]
    fn cached_divisor_barrett_matches_when_divisor_mutates_in_loop() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "mutating_urem",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, lp, do_rem, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (dp, x0, n) = (b.param(0), b.param(1), b.param(2));
            let z = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c17 = b.const_int(TypeId::I64, 17);
            b.jump(lp);

            b.switch_to_block(lp);
            let (i_phi, i) = b.phi(TypeId::I64, &[(entry, z)]);
            let (a_phi, acc) = b.phi(TypeId::I64, &[(entry, z)]);
            let d = b.load(dp, TypeId::I64, 8);
            let is_z = b.icmp(ICmpPred::Eq, d, z);
            b.branch(is_z, exit, do_rem);

            b.switch_to_block(do_rem);
            let x = b.add(x0, i);
            let rem = b.binop(Opcode::URem, InstFlags::NONE, x, d);
            let acc_n = b.add(acc, rem);
            let d_next = b.add(d, c17);
            b.store(dp, d_next, 8);
            let i_n = b.add(i, c1);
            b.add_phi_incoming(i_phi, do_rem, i_n);
            b.add_phi_incoming(a_phi, do_rem, acc_n);
            let more = b.icmp(ICmpPred::Ult, i_n, n);
            b.branch(more, lp, exit);

            b.switch_to_block(exit);
            let (_, out) = b.phi(TypeId::I64, &[(lp, acc), (do_rem, acc_n)]);
            b.ret(&[out]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LicmPass);
        pipe.add_function_pass(crate::passes::SroaMem2RegPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        for d0 in [320u64, 640, 1, 16, 1009] {
            let mut vr = Interpreter::new(&orig, InterpConfig::default());
            let mut vo = Interpreter::new(&opt, InterpConfig::default());
            let pr = vr.memory_mut().alloc_external(&d0.to_le_bytes(), 8, true);
            let po = vo.memory_mut().alloc_external(&d0.to_le_bytes(), 8, true);
            let InterpStatus::Returned(rr) =
                vr.run(fid, &[InterpValue::Ptr(pr), InterpValue::i64(987654321), InterpValue::i64(12)])
                    .unwrap()
                    .status
            else {
                panic!("orig");
            };
            let InterpStatus::Returned(ro) =
                vo.run(fid, &[InterpValue::Ptr(po), InterpValue::i64(987654321), InterpValue::i64(12)])
                    .unwrap()
                    .status
            else {
                panic!("opt");
            };
            assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "d0={d0}");
        }
    }

    /// The inner loop is entered by a branch, so it has no preheader and asks for a split. The
    /// outer loop has one and replaces the same division.
    #[test]
    fn a_division_replaced_by_the_outer_loop_is_not_split_for_the_inner_one() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let word = TypeId::I64;
        let fid =
            mb.declare_function("nested", vec![word, word, word], vec![word], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let [entry, ph, outer, inner, latch, exit] = std::array::from_fn(|_| b.create_block());
            let (x, d, n) = (b.param(0), b.param(1), b.param(2));
            b.switch_to_block(entry);
            let zero = b.const_int(word, 0);
            let one = b.const_int(word, 1);
            let is_zero = b.icmp(ICmpPred::Eq, d, zero);
            b.branch(is_zero, exit, ph);

            b.switch_to_block(ph);
            b.jump(outer);

            b.switch_to_block(outer);
            let (i_phi, i) = b.phi(word, &[(ph, zero)]);
            let (sum_phi, sum) = b.phi(word, &[(ph, zero)]);
            let odd = b.binop(Opcode::And, InstFlags::NONE, i, one);
            let is_odd = b.icmp(ICmpPred::Eq, odd, one);
            b.branch(is_odd, inner, latch);

            b.switch_to_block(inner);
            let (j_phi, j) = b.phi(word, &[(outer, zero)]);
            let (part_phi, part) = b.phi(word, &[(outer, sum)]);
            let value = b.add(x, j);
            let rem = b.binop(Opcode::URem, InstFlags::NONE, value, d);
            let part_next = b.add(part, rem);
            let j_next = b.add(j, one);
            b.add_phi_incoming(j_phi, inner, j_next);
            b.add_phi_incoming(part_phi, inner, part_next);
            let more_inner = b.icmp(ICmpPred::Ult, j_next, n);
            b.branch(more_inner, inner, latch);

            b.switch_to_block(latch);
            let (_, total) = b.phi(word, &[(outer, sum), (inner, part_next)]);
            let i_next = b.add(i, one);
            b.add_phi_incoming(i_phi, latch, i_next);
            b.add_phi_incoming(sum_phi, latch, total);
            let more = b.icmp(ICmpPred::Ult, i_next, n);
            b.branch(more, outer, exit);

            b.switch_to_block(exit);
            let (_, out) = b.phi(word, &[(entry, zero), (latch, total)]);
            b.ret(&[out]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LicmPass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        for d in [0i64, 1, 3, 16, 1009] {
            let args = [InterpValue::i64(1234567), InterpValue::i64(d), InterpValue::i64(6)];
            let [want, got] = [&before, &after].map(|module| {
                Interpreter::new(module, InterpConfig::default()).run(fid, &args).unwrap().status
            });
            assert!(matches!(want, InterpStatus::Returned(_)));
            assert_eq!(got, want, "d={d}");
        }
    }
}
