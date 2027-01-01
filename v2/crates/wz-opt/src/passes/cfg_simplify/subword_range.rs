//! Subword unsigned range-check promotion (`(x: u8/u16) - C <=u K` with `C + K < 2^w` → 32-bit).
//!
//! Rust byte/ASCII range checks such as `b.wrapping_sub(b'0') <= 9` lower to `i8` `Sub` +
//! `ICmp(Ule, diff, 9)`. On 32/64-bit targets (ARM64/x86-64), comparing an `i8` `Sub` result
//! forces an explicit subword zero-extension (`and w, w, #0xff`) before `cmp` so wraparound
//! stays in `0..255`.
//!
//! Whenever `1 <= C < 2^w` and `C + max_ok < 2^w` (for example `0x30 + 9 = 57 < 256`),
//! `(zext_u32(x) - C) <=u max_ok` is bit-identical to `(x.wrapping_sub(C)) <=u max_ok` for
//! every `x ∈ 0..2^w` (if `x < C`, both wrap above `max_ok`; if `x >= C`, both equal `x - C`).
//! Moreover, along the in-range branch edge, `d32 = zext_u32(x) - C` already lies in `0..=max_ok`,
//! so dominated `ZExt(diff -> i32/i64)` and low-bits arithmetic (`d0 * 10 + d1`) consume `d32`
//! without any `and #0xff` mask.

use rustc_hash::FxHashSet;
use wz_ir::{BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueId};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    batch_replace_uses, const_int_of, for_each_inst_value_use, insert_const_int_before,
    unlink_inst_clean,
};

#[inline]
fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

fn replace_value_op_in_inst(func: &mut Function, iid: InstId, old: ValueId, new: ValueId) {
    let inst = func.insts[iid.index()];
    let start = inst.ops_start as usize;
    let len = inst.ops_len as usize;
    let range = match inst.op {
        Opcode::Store => 1..len.min(2),
        Opcode::Trunc => 0..len.min(1),
        _ => 0..len.min(2),
    };
    for idx in range {
        if func.operand_pool[start + idx] == old.raw() {
            func.operand_pool[start + idx] = new.raw();
        }
    }
}

#[inline]
fn is_low_bits_user(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Store | Opcode::Trunc | Opcode::Shl
    )
}

fn match_unsigned_range_cmp(
    func: &Function,
    cmp: &Inst,
    diff: ValueId,
    w: u8,
) -> Option<(ICmpPred, u128, u128, bool)> {
    if cmp.op != Opcode::ICmp || !cmp.result.is_valid() {
        return None;
    }
    let ops = func.inst_raw_operands(cmp);
    if ops.len() < 2 {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cmp.aux)?;
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let mask = (1u128 << w) - 1;
    let (pred, k) = if lhs == diff {
        let (k, kw) = const_int_of(func, rhs)?;
        if kw != w {
            return None;
        }
        (raw_pred, k & mask)
    } else if rhs == diff {
        let (k, kw) = const_int_of(func, lhs)?;
        if kw != w {
            return None;
        }
        (swap_pred(raw_pred), k & mask)
    } else {
        return None;
    };
    match pred {
        ICmpPred::Ule => Some((pred, k, k, true)),
        ICmpPred::Ult if k >= 1 => Some((pred, k, k - 1, true)),
        ICmpPred::Ugt => Some((pred, k, k, false)),
        ICmpPred::Uge if k >= 1 => Some((pred, k, k - 1, false)),
        _ => None,
    }
}

fn first_non_phi_inst(func: &Function, bb: BlockId) -> Option<InstId> {
    func.block_insts(bb)
        .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)
}

/// Finds a single-predecessor in-range branch successor `ok_bb` for `cmp_iid`.
fn find_in_range_ok_block(
    func: &Function,
    cmp_bb: BlockId,
    cmp_iid: InstId,
    in_range_on_true: bool,
    shared_cfg: &mut Option<CfgInfo>,
) -> Option<BlockId> {
    let cmp_val = func.insts[cmp_iid.index()].result;
    let last_iid = func.blocks[cmp_bb.index()].last_inst;
    if !last_iid.is_valid() {
        return None;
    }
    let term = func.insts[last_iid.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 || ValueId::new(tops[0]) != cmp_val {
        return None;
    }
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    if t_bb == f_bb {
        return None;
    }
    let ok_bb = if in_range_on_true { t_bb } else { f_bb };
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    (cfg.preds(ok_bb) == [cmp_bb]).then_some(ok_bb)
}

/// Rewrites duplicate `Sub(x, C)` instructions dominated by `ok_bb` to reuse `d32`.
#[allow(clippy::too_many_arguments)]
fn reuse_d32_for_dominated_dup_subs(
    func: &mut Function,
    ok_bb: BlockId,
    dom: &DomTree,
    users: &[Vec<(BlockId, InstId)>],
    orig_diff_iid: InstId,
    x: ValueId,
    ty: TypeId,
    w: u8,
    c: u128,
    d32: ValueId,
    dirty_vr: &mut FxHashSet<ValueId>,
) {
    let mask = (1u128 << w) - 1;
    let x_users = users[x.index()].clone();
    let mut repl32: rustc_hash::FxHashMap<ValueId, ValueId> = rustc_hash::FxHashMap::default();
    let mut dead_zext32: Vec<InstId> = Vec::new();

    for (dup_bb, dup_iid) in x_users {
        if dup_iid == orig_diff_iid || !func.inst_links[dup_iid.index()].block.is_valid() {
            continue;
        }
        if !dom.dominates(ok_bb, dup_bb) {
            continue;
        }
        let dup_inst = func.insts[dup_iid.index()];
        if dup_inst.op != Opcode::Sub
            || !dup_inst.result.is_valid()
            || func.value_type(dup_inst.result) != Some(ty)
        {
            continue;
        }
        let ops = func.inst_raw_operands(&dup_inst);
        if ops.len() < 2 || ValueId::new(ops[0]) != x {
            continue;
        }
        let Some((dc_raw, dw)) = const_int_of(func, ValueId::new(ops[1])) else {
            continue;
        };
        if dw != w || (dc_raw & mask) != c {
            continue;
        }

        let dup_val = dup_inst.result;
        let dup_ulist = &users[dup_val.index()];
        let mut z32 = Vec::new();
        let mut z64 = Vec::new();
        let mut z16 = Vec::new();
        let mut trunc_u = Vec::new();
        let mut ok = true;

        for &(_, uiid) in dup_ulist {
            if !func.inst_links[uiid.index()].block.is_valid() {
                continue;
            }
            let uinst = func.insts[uiid.index()];
            if uinst.op == Opcode::Phi {
                ok = false;
                break;
            }
            if uinst.op == Opcode::ZExt && uinst.result.is_valid() {
                match func.value_type(uinst.result) {
                    Some(TypeId::I32) => z32.push((uiid, uinst.result)),
                    Some(TypeId::I64) => z64.push(uiid),
                    Some(TypeId::I16) if w == 8 => z16.push(uiid),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            } else if uinst.op == Opcode::Store {
                if func.inst_raw_operands(&uinst).get(1) == Some(&dup_val.raw()) {
                    trunc_u.push(uiid);
                } else {
                    ok = false;
                    break;
                }
            } else if uinst.op == Opcode::Shl {
                if func.inst_raw_operands(&uinst).first() == Some(&dup_val.raw()) {
                    trunc_u.push(uiid);
                } else {
                    ok = false;
                    break;
                }
            } else if is_low_bits_user(uinst.op) {
                trunc_u.push(uiid);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }

        for (ziid, zval) in z32 {
            repl32.insert(zval, d32);
            dirty_vr.insert(zval);
            dead_zext32.push(ziid);
        }
        for ziid in z64 {
            let (os, ol) = func.push_operands(&[d32.raw()]);
            let slot = &mut func.insts[ziid.index()];
            slot.ops_start = os;
            slot.ops_len = ol;
        }
        for ziid in z16 {
            let (os, ol) = func.push_operands(&[d32.raw()]);
            let slot = &mut func.insts[ziid.index()];
            slot.op = Opcode::Trunc;
            slot.ops_start = os;
            slot.ops_len = ol;
        }
        if !trunc_u.is_empty() {
            let tval = func.alloc_value(0, ty, wz_ir::ValueFlags::NONE);
            let (t_os, t_ol) = func.push_operands(&[d32.raw()]);
            let t_iid = func.insert_inst_before(
                dup_iid,
                Inst {
                    op: Opcode::Trunc,
                    flags: InstFlags::NONE,
                    result: tval,
                    ops_start: t_os,
                    ops_len: t_ol,
                    aux: 0,
                },
            );
            func.values[tval.index()].def = t_iid.raw();
            for uiid in trunc_u {
                replace_value_op_in_inst(func, uiid, dup_val, tval);
            }
        }
        dirty_vr.insert(dup_val);
        unlink_inst_clean(func, dup_iid);
    }

    if !repl32.is_empty() {
        for ziid in dead_zext32 {
            unlink_inst_clean(func, ziid);
        }
        batch_replace_uses(func, &repl32);
    }
}

/// Late-pipeline entrypoint run from `MergeColdPanicsPass` after all SIMD vectorizers and GVN.
pub(crate) fn run_late(func: &mut Function) -> bool {
    let mut cfg = None;
    let mut dirty_vr = FxHashSet::default();
    let changed = run(func, &mut cfg, &mut dirty_vr);
    if changed && !dirty_vr.is_empty() && !func.value_ranges.is_empty() {
        func.value_ranges.retain(|&(v, _)| !dirty_vr.contains(&v));
    }
    changed
}

/// Promotes safe subword `Sub(x, C)` + unsigned range `ICmp` patterns to `i32`.
pub(super) fn run(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    dirty_vr: &mut FxHashSet<ValueId>,
) -> bool {
    // Fast scan: locate candidate `i8`/`i16` `Sub(x, non_zero_const)` instructions.
    let mut sub_cands: Vec<(BlockId, InstId, ValueId, ValueId, TypeId, u8, u128)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Sub || !inst.result.is_valid() {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            let w = match ty {
                TypeId::I8 => 8u8,
                TypeId::I16 => 16u8,
                _ => continue,
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let x = ValueId::new(ops[0]);
            if func.value_type(x) != Some(ty) {
                continue;
            }
            let Some((c_raw, cw)) = const_int_of(func, ValueId::new(ops[1])) else {
                continue;
            };
            if cw != w {
                continue;
            }
            let c = c_raw & ((1u128 << w) - 1);
            if c == 0 {
                continue;
            }
            sub_cands.push((bb, iid, inst.result, x, ty, w, c));
        }
    }
    if sub_cands.is_empty() {
        return false;
    }

    // Build sparse user lists once across the function.
    let mut users: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); func.values.len()];
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            for_each_inst_value_use(func, inst, |v| {
                if let Some(list) = users.get_mut(v.index())
                    && list.last().copied() != Some((bb, iid))
                {
                    list.push((bb, iid));
                }
            });
        }
    }

    let mut dom_cache: Option<DomTree> = None;
    let mut changed = false;

    for (_def_bb, diff_iid, diff, x, ty, w, c) in sub_cands {
        if !func.inst_links[diff_iid.index()].block.is_valid() {
            continue;
        }
        let ulist = users[diff.index()].clone();
        if ulist.is_empty() {
            continue;
        }

        // Find a qualifying unsigned range `ICmp` on `diff`.
        let mut chosen_cmp: Option<(BlockId, InstId, ICmpPred, u128, u128, bool)> = None;
        for &(ubb, uiid) in &ulist {
            if !func.inst_links[uiid.index()].block.is_valid() {
                continue;
            }
            let uinst = func.insts[uiid.index()];
            if let Some((pred, k, max_ok, in_range_on_true)) =
                match_unsigned_range_cmp(func, &uinst, diff, w)
                && c + max_ok < (1u128 << w)
            {
                chosen_cmp = Some((ubb, uiid, pred, k, max_ok, in_range_on_true));
                break;
            }
        }
        let Some((cmp_bb, cmp_iid, pred, k, _max_ok, in_range_on_true)) = chosen_cmp else {
            continue;
        };

        // Case 1: `diff` has only this single `ICmp` use.
        if ulist.len() == 1 {
            let x32 = func.alloc_value(0, TypeId::I32, wz_ir::ValueFlags::NONE);
            let (z_os, z_ol) = func.push_operands(&[x.raw()]);
            let z_iid = func.insert_inst_before(
                diff_iid,
                Inst {
                    op: Opcode::ZExt,
                    flags: InstFlags::NONE,
                    result: x32,
                    ops_start: z_os,
                    ops_len: z_ol,
                    aux: 0,
                },
            );
            func.values[x32.index()].def = z_iid.raw();

            let c32 = insert_const_int_before(func, diff_iid, TypeId::I32, c);
            let d32 = func.alloc_value(0, TypeId::I32, wz_ir::ValueFlags::NONE);
            let (s_os, s_ol) = func.push_operands(&[x32.raw(), c32.raw()]);
            let s_iid = func.insert_inst_before(
                diff_iid,
                Inst {
                    op: Opcode::Sub,
                    flags: InstFlags::NONE,
                    result: d32,
                    ops_start: s_os,
                    ops_len: s_ol,
                    aux: 0,
                },
            );
            func.values[d32.index()].def = s_iid.raw();

            let k32 = insert_const_int_before(func, cmp_iid, TypeId::I32, k);
            let (c_os, c_ol) = func.push_operands(&[d32.raw(), k32.raw()]);
            let cslot = &mut func.insts[cmp_iid.index()];
            cslot.ops_start = c_os;
            cslot.ops_len = c_ol;
            cslot.aux = pred as u16;

            if let Some(ok_bb) =
                find_in_range_ok_block(func, cmp_bb, cmp_iid, in_range_on_true, shared_cfg)
            {
                let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
                let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
                reuse_d32_for_dominated_dup_subs(
                    func, ok_bb, dom, &users, diff_iid, x, ty, w, c, d32, dirty_vr,
                );
            }

            dirty_vr.insert(diff);
            unlink_inst_clean(func, diff_iid);
            changed = true;
            continue;
        }

        // Classify all other uses of `diff`:
        // - Low-bits `ty` users (`Add`/`Sub`/`Mul`/`Store`/`Shl`/`Trunc`) are bit-exact
        //   unconditionally via `Trunc(d32 -> ty)` because `(zext_u32(x) - C) as u_w == x - C`.
        // - `ZExt(diff -> i16/i32/i64)` requires a dedicated in-range `Branch` edge dominating
        //   every `ZExt` use so `d32` cannot have wrapped past `2^w`.
        let mut zext32_iids: Vec<(InstId, ValueId)> = Vec::new();
        let mut zext64_iids: Vec<InstId> = Vec::new();
        let mut zext16_iids: Vec<InstId> = Vec::new();
        let mut trunc_users: Vec<InstId> = Vec::new();
        let mut zext_blocks: Vec<BlockId> = Vec::new();
        let mut all_ok = true;

        for &(ubb, uiid) in &ulist {
            if uiid == cmp_iid {
                continue;
            }
            if !func.inst_links[uiid.index()].block.is_valid() {
                continue;
            }
            let uinst = func.insts[uiid.index()];
            if uinst.op == Opcode::Phi {
                all_ok = false;
                break;
            }
            if uinst.op == Opcode::ZExt && uinst.result.is_valid() {
                zext_blocks.push(ubb);
                match func.value_type(uinst.result) {
                    Some(TypeId::I32) => zext32_iids.push((uiid, uinst.result)),
                    Some(TypeId::I64) => zext64_iids.push(uiid),
                    Some(TypeId::I16) if w == 8 => zext16_iids.push(uiid),
                    _ => {
                        all_ok = false;
                        break;
                    }
                }
            } else if uinst.op == Opcode::Store {
                if func.inst_raw_operands(&uinst).get(1) == Some(&diff.raw()) {
                    trunc_users.push(uiid);
                } else {
                    all_ok = false;
                    break;
                }
            } else if uinst.op == Opcode::Shl {
                if func.inst_raw_operands(&uinst).first() == Some(&diff.raw()) {
                    trunc_users.push(uiid);
                } else {
                    all_ok = false;
                    break;
                }
            } else if is_low_bits_user(uinst.op) {
                trunc_users.push(uiid);
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            continue;
        }

        let ok_bb_opt = if !zext_blocks.is_empty() {
            let Some(ok_bb) =
                find_in_range_ok_block(func, cmp_bb, cmp_iid, in_range_on_true, shared_cfg)
            else {
                continue;
            };
            let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
            if !zext_blocks.iter().all(|&ubb| dom.dominates(ok_bb, ubb)) {
                continue;
            }
            Some(ok_bb)
        } else {
            find_in_range_ok_block(func, cmp_bb, cmp_iid, in_range_on_true, shared_cfg)
        };
        let trunc_anchor = if !trunc_users.is_empty() {
            if let Some(ok_bb) = ok_bb_opt
                && let Some(a) = first_non_phi_inst(func, ok_bb)
                && trunc_users.iter().all(|&uiid| {
                    let ubb = func.inst_links[uiid.index()].block;
                    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
                    let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
                    dom.dominates(ok_bb, ubb)
                })
            {
                Some(a)
            } else {
                Some(diff_iid)
            }
        } else {
            None
        };

        // Emit `x32 = zext x -> i32; d32 = sub x32, c32` at `diff_iid`.
        let x32 = func.alloc_value(0, TypeId::I32, wz_ir::ValueFlags::NONE);
        let (z_os, z_ol) = func.push_operands(&[x.raw()]);
        let z_iid = func.insert_inst_before(
            diff_iid,
            Inst {
                op: Opcode::ZExt,
                flags: InstFlags::NONE,
                result: x32,
                ops_start: z_os,
                ops_len: z_ol,
                aux: 0,
            },
        );
        func.values[x32.index()].def = z_iid.raw();

        let c32 = insert_const_int_before(func, diff_iid, TypeId::I32, c);
        let d32 = func.alloc_value(0, TypeId::I32, wz_ir::ValueFlags::NONE);
        let (s_os, s_ol) = func.push_operands(&[x32.raw(), c32.raw()]);
        let s_iid = func.insert_inst_before(
            diff_iid,
            Inst {
                op: Opcode::Sub,
                flags: InstFlags::NONE,
                result: d32,
                ops_start: s_os,
                ops_len: s_ol,
                aux: 0,
            },
        );
        func.values[d32.index()].def = s_iid.raw();

        // Rewrite `ICmp` to `i32`.
        let k32 = insert_const_int_before(func, cmp_iid, TypeId::I32, k);
        let (c_os, c_ol) = func.push_operands(&[d32.raw(), k32.raw()]);
        let cslot = &mut func.insts[cmp_iid.index()];
        cslot.ops_start = c_os;
        cslot.ops_len = c_ol;
        cslot.aux = pred as u16;

        // Replace `ZExt(diff -> i32)` directly with `d32`.
        if !zext32_iids.is_empty() {
            let mut repl = rustc_hash::FxHashMap::default();
            for &(ziid, zval) in &zext32_iids {
                repl.insert(zval, d32);
                dirty_vr.insert(zval);
                unlink_inst_clean(func, ziid);
            }
            batch_replace_uses(func, &repl);
        }

        // Rewrite `ZExt(diff -> i64)` in place to `ZExt(d32 -> i64)`.
        for ziid in zext64_iids {
            let (os, ol) = func.push_operands(&[d32.raw()]);
            let slot = &mut func.insts[ziid.index()];
            slot.ops_start = os;
            slot.ops_len = ol;
        }

        // Rewrite `ZExt(diff -> i16)` in place to `Trunc(d32 -> i16)`.
        for ziid in zext16_iids {
            let (os, ol) = func.push_operands(&[d32.raw()]);
            let slot = &mut func.insts[ziid.index()];
            slot.op = Opcode::Trunc;
            slot.ops_start = os;
            slot.ops_len = ol;
        }

        // Materialize one `Trunc(d32 -> ty)` for low-bits `ty` users (`Mul`/`Add`/etc.).
        if let Some(anchor) = trunc_anchor {
            let tval = func.alloc_value(0, ty, wz_ir::ValueFlags::NONE);
            let (t_os, t_ol) = func.push_operands(&[d32.raw()]);
            let t_iid = func.insert_inst_before(
                anchor,
                Inst {
                    op: Opcode::Trunc,
                    flags: InstFlags::NONE,
                    result: tval,
                    ops_start: t_os,
                    ops_len: t_ol,
                    aux: 0,
                },
            );
            func.values[tval.index()].def = t_iid.raw();
            for uiid in trunc_users {
                replace_value_op_in_inst(func, uiid, diff, tval);
            }
        }

        if let Some(ok_bb) = ok_bb_opt {
            let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
            reuse_d32_for_dominated_dup_subs(
                func, ok_bb, dom, &users, diff_iid, x, ty, w, c, d32, dirty_vr,
            );
        }

        dirty_vr.insert(diff);
        unlink_inst_clean(func, diff_iid);
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use crate::passes::MergeColdPanicsPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn promotes_ascii_two_digit_subword_range_checks_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_two",
            vec![TypeId::I8, TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let out_slot = fb.create_slot(4, 4);
            let entry = fb.create_block();
            let ok1 = fb.create_block();
            let ok2 = fb.create_block();
            let err = fb.create_block();

            fb.switch_to_block(entry);
            let sp = fb.addr_of_slot(out_slot);
            let c30 = fb.const_int(TypeId::I8, 0x30);
            let c9 = fb.const_int(TypeId::I8, 9);
            let d0 = fb.binop(Opcode::Sub, InstFlags::NONE, a, c30);
            let cmp0 = fb.icmp(ICmpPred::Ule, d0, c9);
            fb.branch(cmp0, ok1, err);

            fb.switch_to_block(ok1);
            let d1 = fb.binop(Opcode::Sub, InstFlags::NONE, b, c30);
            let cmp1 = fb.icmp(ICmpPred::Ule, d1, c9);
            fb.branch(cmp1, ok2, err);

            fb.switch_to_block(ok2);
            let c10 = fb.const_int(TypeId::I8, 10);
            let tens = fb.binop(Opcode::Mul, InstFlags::NONE, d0, c10);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, tens, d1);
            let out = fb.cast(Opcode::ZExt, sum, TypeId::I32);
            fb.store(sp, out, 4);
            let loaded = fb.load(sp, TypeId::I32, 4);
            fb.ret(&[loaded]);

            fb.switch_to_block(err);
            let neg = fb.const_int(TypeId::I32, u128::from(u32::MAX));
            fb.store(sp, neg, 4);
            let eload = fb.load(sp, TypeId::I32, 4);
            fb.ret(&[eload]);
            fb.finish();
        }
        let orig = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(MergeColdPanicsPass);

        // Exhaustively check boundary inputs including underflow (< '0') and overflow (> '9').
        let mut checked_ir = false;
        for a in [0u8, 1, 0x2f, 0x30, 0x35, 0x39, 0x3a, 0x7f, 0x80, 0xff] {
            for b in [0u8, 0x2f, 0x30, 0x34, 0x39, 0x3a, 0xff] {
                let args = [InterpValue::int(a as u128, 8), InterpValue::int(b as u128, 8)];
                let opt = crate::fuzz::diff_check_pipeline(
                    &orig,
                    &pipe,
                    fid,
                    &args,
                    InterpConfig::default(),
                )
                .unwrap();
                if !checked_ir {
                    let f = opt.defined_func(fid).unwrap();
                    let has_i8_sub = f.blocks.iter().enumerate().any(|(bi, _)| {
                        f.block_insts(wz_ir::BlockId::from_usize(bi)).any(|iid| {
                            let inst = &f.insts[iid.index()];
                            inst.op == Opcode::Sub && f.value_type(inst.result) == Some(TypeId::I8)
                        })
                    });
                    assert!(!has_i8_sub, "i8 digit subtractions must promote to i32");
                    checked_ir = true;
                }
            }
        }
    }

    #[test]
    fn rejects_wrapping_subword_range_when_c_plus_k_reaches_256() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("wrap_rng", vec![TypeId::I8], vec![TypeId::I1], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let entry = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();
            fb.switch_to_block(entry);
            let c250 = fb.const_int(TypeId::I8, 250);
            let c10 = fb.const_int(TypeId::I8, 10);
            // `x - 250 <=u 10` matches `250..=255` AND `0..=4` (wraps past 256!) — MUST NOT promote!
            let d = fb.binop(Opcode::Sub, InstFlags::NONE, x, c250);
            let cmp = fb.icmp(ICmpPred::Ule, d, c10);
            fb.branch(cmp, t_bb, f_bb);
            fb.switch_to_block(t_bb);
            let c1 = fb.const_int(TypeId::I1, 1);
            fb.ret(&[c1]);
            fb.switch_to_block(f_bb);
            let c0 = fb.const_int(TypeId::I1, 0);
            fb.ret(&[c0]);
            fb.finish();
        }
        let orig = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(MergeColdPanicsPass);
        for x in [0u8, 4, 5, 249, 250, 255] {
            let args = [InterpValue::int(x as u128, 8)];
            crate::fuzz::diff_check_pipeline(&orig, &pipe, fid, &args, InterpConfig::default())
                .unwrap();
        }
    }

    #[test]
    fn reuses_promoted_d32_for_duplicate_sub_in_in_range_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_dup_digit",
            vec![TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let entry = fb.create_block();
            let ok = fb.create_block();
            let err = fb.create_block();

            fb.switch_to_block(entry);
            let c30 = fb.const_int(TypeId::I8, 0x30);
            let c9 = fb.const_int(TypeId::I8, 9);
            let d_chk = fb.binop(Opcode::Sub, InstFlags::NONE, a, c30);
            let cmp = fb.icmp(ICmpPred::Ule, d_chk, c9);
            fb.branch(cmp, ok, err);

            fb.switch_to_block(ok);
            // Separate duplicate `Sub(a, 0x30)` + `ZExt -> i32` (as in chrono::parse_rfc3339).
            let c30_b = fb.const_int(TypeId::I8, 0x30);
            let d_val = fb.binop(Opcode::Sub, InstFlags::NONE, a, c30_b);
            let z = fb.cast(Opcode::ZExt, d_val, TypeId::I32);
            let k1000 = fb.const_int(TypeId::I32, 1000);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, z, k1000);
            fb.ret(&[prod]);

            fb.switch_to_block(err);
            let neg = fb.const_int(TypeId::I32, u128::from(u32::MAX));
            fb.ret(&[neg]);
            fb.finish();
        }
        let orig = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(MergeColdPanicsPass);
        let mut checked = false;
        for a in [0u8, 0x2f, 0x30, 0x37, 0x39, 0x3a, 0xff] {
            let opt = crate::fuzz::diff_check_pipeline(
                &orig,
                &pipe,
                fid,
                &[InterpValue::int(a as u128, 8)],
                InterpConfig::default(),
            )
            .unwrap();
            if !checked {
                let f = opt.defined_func(fid).unwrap();
                let sub_count = (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Sub)
                    .count();
                assert_eq!(sub_count, 1, "duplicate i8 Sub(a, 0x30) in ok block must reuse d32");
                checked = true;
            }
        }
    }
}
