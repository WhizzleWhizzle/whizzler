//! General counted-loop stride-pointer induction variable strength reduction.
//!
//! Converts `ptr_offset(base, mul(iv, S))` inside a single-preheader, single-latch counted
//! loop (`iv = phi [preheader: 0], [latch: add(iv, 1)]`) with loop-invariant `base` and
//! constant stride `S` (`S > 8` or non-power-of-two, e.g. struct stride `72`) into a direct
//! pointer induction variable `p = phi [preheader: base], [latch: ptr_offset(p, S)]`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId};

use super::{is_val_live, resolve_replaced, val_dominates_block};
use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, replace_all_uses_with,
    unlink_inst_clean,
};

const MAX_STRIDE: u64 = 4096;

/// Strength-reduces `ptr_offset(base, mul(iv, S))` into a stepped pointer Phi.
pub(super) fn run(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut uses: Vec<Vec<InstId>> = vec![Vec::new(); func.values.len()];
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |v| {
                if v.is_valid() && v.index() < uses.len() {
                    uses[v.index()].push(iid);
                }
            });
        }
    }

    struct StrideCand {
        header: BlockId,
        preheader: BlockId,
        latch: BlockId,
        base: ValueId,
        stride: u64,
        ptr_offs: Vec<InstId>,
        scaled_iids: Vec<InstId>,
    }

    let mut cands: Vec<StrideCand> = Vec::new();
    let mut used_headers: FxHashSet<BlockId> = FxHashSet::default();

    for lp in &loops.loops {
        let hdr = lp.header;
        if !used_headers.insert(hdr) {
            continue;
        }
        let mut preheaders = Vec::new();
        let mut latches = Vec::new();
        for &p in cfg.preds(hdr) {
            if !cfg.is_reachable(p) {
                continue;
            }
            if lp.blocks.contains(&p) {
                latches.push(p);
            } else {
                preheaders.push(p);
            }
        }
        if preheaders.len() != 1 || latches.len() != 1 {
            continue;
        }
        let preheader = preheaders[0];
        let latch = latches[0];
        let latch_last = func.blocks[latch.index()].last_inst;
        if !latch_last.is_valid() {
            continue;
        }

        // Group `(base, stride) -> (ptr_offset_iids, scaled_iids)` across eligible 0-based unit-step IVs.
        let mut grouped: FxHashMap<(ValueId, u64), (Vec<InstId>, Vec<InstId>)> =
            FxHashMap::default();
        let mut order: Vec<(ValueId, u64)> = Vec::new();

        for phi_iid in func.block_insts(hdr) {
            let phi_inst = func.insts[phi_iid.index()];
            if phi_inst.op != Opcode::Phi {
                break;
            }
            let iv_val = phi_inst.result;
            if func.value_type(iv_val) != Some(TypeId::I64) {
                continue;
            }
            let mut init_v = None;
            let mut next_v = None;
            func.for_each_phi_incoming(&phi_inst, |p, v| {
                if p == preheader {
                    init_v = Some(v);
                } else if p == latch {
                    next_v = Some(v);
                }
            });
            let (Some(init_v), Some(iv_next_val)) = (init_v, next_v) else {
                continue;
            };
            if const_int_of(func, init_v) != Some((0, 64)) {
                continue;
            }
            let Some(nm) = func.value_meta(iv_next_val) else {
                continue;
            };
            if nm.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let iv_next_inst = func.insts[nm.def as usize];
            if iv_next_inst.op != Opcode::Add {
                continue;
            }
            let add_ops = func.inst_raw_operands(&iv_next_inst);
            if add_ops.len() < 2 {
                continue;
            }
            let is_inc1 = (ValueId::new(add_ops[0]) == iv_val
                && const_int_of(func, ValueId::new(add_ops[1])) == Some((1, 64)))
                || (ValueId::new(add_ops[1]) == iv_val
                    && const_int_of(func, ValueId::new(add_ops[0])) == Some((1, 64)));
            if !is_inc1 {
                continue;
            }

            // Look for `mul(iv, stride)` or `shl(iv, k)` with `stride > 8 || !is_power_of_two()`.
            for &uiid in &uses[iv_val.index()] {
                let uinst = func.insts[uiid.index()];
                if !uinst.result.is_valid()
                    || !lp.blocks.contains(&func.inst_links[uiid.index()].block)
                {
                    continue;
                }
                let uops = func.inst_raw_operands(&uinst);
                if uops.len() < 2 {
                    continue;
                }
                let stride = match uinst.op {
                    Opcode::Mul => {
                        let (a, b) = (ValueId::new(uops[0]), ValueId::new(uops[1]));
                        if a == iv_val {
                            const_int_of(func, b).filter(|&(_, w)| w == 64).map(|(c, _)| c)
                        } else if b == iv_val {
                            const_int_of(func, a).filter(|&(_, w)| w == 64).map(|(c, _)| c)
                        } else {
                            None
                        }
                    }
                    Opcode::Shl => {
                        let (a, b) = (ValueId::new(uops[0]), ValueId::new(uops[1]));
                        if a == iv_val {
                            const_int_of(func, b)
                                .filter(|&(k, _)| (4..=12).contains(&k))
                                .map(|(k, _)| 1u128 << k)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let Some(stride_u128) = stride else {
                    continue;
                };
                let Ok(stride) = u64::try_from(stride_u128) else {
                    continue;
                };
                if stride == 0
                    || stride > MAX_STRIDE
                    || (stride <= 8 && stride.is_power_of_two())
                {
                    continue;
                }
                let scaled_v = uinst.result;
                if uses[scaled_v.index()].is_empty() {
                    continue;
                }
                for &p_iid in &uses[scaled_v.index()] {
                    let p_inst = func.insts[p_iid.index()];
                    let p_ops = func.inst_raw_operands(&p_inst);
                    if p_inst.op != Opcode::PtrOffset
                        || p_ops.len() < 2
                        || ValueId::new(p_ops[1]) != scaled_v
                        || !p_inst.result.is_valid()
                        || !lp.blocks.contains(&func.inst_links[p_iid.index()].block)
                    {
                        continue;
                    }
                    let base = ValueId::new(p_ops[0]);
                    if func.value_type(base) != Some(TypeId::PTR)
                        || !val_dominates_block(func, dom, base, preheader)
                    {
                        continue;
                    }
                    let key = (base, stride);
                    let entry = grouped.entry(key).or_insert_with(|| {
                        order.push(key);
                        (Vec::new(), Vec::new())
                    });
                    if !entry.0.contains(&p_iid) {
                        entry.0.push(p_iid);
                    }
                    if !entry.1.contains(&uiid) {
                        entry.1.push(uiid);
                    }
                }
            }
        }

        // Cap at 2 new pointer IVs per loop to avoid increasing register pressure.
        for key in order.into_iter().take(2) {
            if let Some((ptr_offs, scaled_iids)) = grouped.remove(&key)
                && !ptr_offs.is_empty()
            {
                cands.push(StrideCand {
                    header: hdr,
                    preheader,
                    latch,
                    base: key.0,
                    stride: key.1,
                    ptr_offs,
                    scaled_iids,
                });
            }
        }
    }

    if cands.is_empty() {
        return false;
    }

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut unlinked: FxHashSet<InstId> = FxHashSet::default();
    let mut changed = false;

    for c in cands {
        let base = resolve_replaced(&replacements, c.base);
        if !is_val_live(func, base) {
            continue;
        }
        let live_ptr_offs: Vec<InstId> = c
            .ptr_offs
            .into_iter()
            .filter(|&iid| !unlinked.contains(&iid) && func.inst_links[iid.index()].block.is_valid())
            .collect();
        if live_ptr_offs.is_empty() {
            continue;
        }
        let latch_last = func.blocks[c.latch.index()].last_inst;
        if !latch_last.is_valid() {
            continue;
        }
        let ptr_phi_val = func.alloc_value(0, TypeId::PTR, ValueFlags::NONE);
        let stride_c = insert_const_int_before(func, latch_last, TypeId::I64, u128::from(c.stride));
        let ptr_next_val = func.alloc_value(0, TypeId::PTR, ValueFlags::NONE);
        let (po_start, po_len) = func.push_operands(&[ptr_phi_val.raw(), stride_c.raw()]);
        let ptr_next_iid = func.insert_inst_before(
            latch_last,
            Inst {
                op: Opcode::PtrOffset,
                flags: InstFlags::NONE,
                result: ptr_next_val,
                ops_start: po_start,
                ops_len: po_len,
                aux: 0,
            },
        );
        func.values[ptr_next_val.index()].def = ptr_next_iid.raw();

        let (phi_start, phi_len) = func.push_operands(&[
            c.preheader.raw(),
            base.raw(),
            c.latch.raw(),
            ptr_next_val.raw(),
        ]);
        let hdr_first = func.blocks[c.header.index()].first_inst;
        let ptr_phi_iid = func.insert_inst_before(
            hdr_first,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: ptr_phi_val,
                ops_start: phi_start,
                ops_len: phi_len,
                aux: 0,
            },
        );
        func.values[ptr_phi_val.index()].def = ptr_phi_iid.raw();

        for p_iid in live_ptr_offs {
            let old_res = func.insts[p_iid.index()].result;
            replace_all_uses_with(func, old_res, ptr_phi_val);
            replacements.insert(old_res, ptr_phi_val);
            unlink_inst_clean(func, p_iid);
            unlinked.insert(p_iid);
        }
        // Also unlink now-dead `Mul`/`Shl` scaled-index instructions immediately so follow-up
        // loop transforms (like `unroll_count`) see `iv_val` with no dead uses.
        for s_iid in c.scaled_iids {
            if unlinked.contains(&s_iid) || !func.inst_links[s_iid.index()].block.is_valid() {
                continue;
            }
            let s_res = func.insts[s_iid.index()].result;
            if s_res.is_valid()
                && uses[s_res.index()].iter().all(|u| unlinked.contains(u))
            {
                unlink_inst_clean(func, s_iid);
                unlinked.insert(s_iid);
            }
        }
        changed = true;
    }

    changed
}
