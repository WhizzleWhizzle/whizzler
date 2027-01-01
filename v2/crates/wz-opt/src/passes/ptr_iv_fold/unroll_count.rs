//! 4× split-accumulator unrolling for single-block pure-load branchless counting loops.
//!
//! Matches bottom-tested loops of the form:
//! ```text
//! hdr:
//!   %i   = phi [pre: 0],    [hdr: %i_next]
//!   %p   = phi [pre: base], [hdr: ptr_offset(%p, S)]
//!   %acc = phi [pre: init], [hdr: add(%acc, %delta)]
//!   ... pure loads from %p + const_off, compares, bitops, select/zext ...
//!   %acc_next = add %acc, %delta
//!   %i_next   = add %i, 1
//!   %p_next   = ptr_offset %p, S
//!   %done     = icmp.eq %i_next, %n   (or icmp.ne)
//!   br %done, exit, hdr
//! ```
//! and prepends a 4× unrolled main loop (`n & !3` iterations) with 4 independent accumulators
//! (`a0..a3`) summed before falling through to `hdr` for the remaining `0..3` tail elements.
//! Breaks the single loop-carried `acc` latency chain and lets ARM64 issue four parallel
//! `cmp` + `ccmp` + `cinc` chains per iteration.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, replace_terminator_target,
    replace_use_in_inst,
};

const MAX_BODY_INSTS: usize = 24;
const MAX_BODY_LOADS: usize = 4;

fn is_pure_cloneable(inst: &Inst) -> bool {
    match inst.op {
        Opcode::Load => !inst.flags.contains(InstFlags::VOLATILE),
        Opcode::ConstInt
        | Opcode::ConstZero
        | Opcode::PtrOffset
        | Opcode::Add
        | Opcode::Sub
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::ICmp
        | Opcode::Select
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::Bitcast => true,
        _ => false,
    }
}

fn append_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> (InstId, ValueId) {
    let vid = if ty.is_void() {
        ValueId::INVALID
    } else {
        func.alloc_value(0, ty, ValueFlags::NONE)
    };
    let (ops_start, ops_len) = if words.is_empty() {
        (0, 0)
    } else {
        func.push_operands(words)
    };
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    if vid.is_valid() {
        func.values[vid.index()].def = iid.raw();
    }
    (iid, vid)
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let idx = func.aux_consts.len() as u32;
    func.aux_consts.push(wz_ir::ConstData::Int(val));
    let vid = func.alloc_value(0, ty, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: idx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn clone_body_inst(
    func: &mut Function,
    bb: BlockId,
    orig_iid: InstId,
    vmap: &mut FxHashMap<ValueId, ValueId>,
) -> ValueId {
    let orig = func.insts[orig_iid.index()];
    if orig.op == Opcode::ConstInt {
        let Some(&wz_ir::ConstData::Int(bits)) = func.aux_consts.get(orig.ops_start as usize) else {
            return orig.result;
        };
        let ty = func.values[orig.result.index()].ty;
        let nv = append_const_int(func, bb, ty, bits);
        vmap.insert(orig.result, nv);
        return nv;
    }
    let orig_ops: Vec<u32> = func.inst_raw_operands(&orig).to_vec();
    let mut new_ops = orig_ops;
    let val_count = match orig.op {
        Opcode::Load => 1,
        Opcode::ConstZero => 0,
        _ => new_ops.len(),
    };
    for slot in new_ops.iter_mut().take(val_count) {
        let old = ValueId::new(*slot);
        if let Some(&mapped) = vmap.get(&old) {
            *slot = mapped.raw();
        }
    }
    let ty = if orig.result.is_valid() {
        func.values[orig.result.index()].ty
    } else {
        TypeId::VOID
    };
    let (_, nv) = append_inst(func, bb, orig.op, orig.flags, ty, &new_ops, orig.aux);
    if orig.result.is_valid() {
        vmap.insert(orig.result, nv);
    }
    nv
}

/// Runs 4× split-accumulator unrolling on eligible single-block pure-load counting loops.
pub(super) fn run(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut ext_uses: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); func.values.len()];
    let mut all_uses: Vec<Vec<InstId>> = vec![Vec::new(); func.values.len()];
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |v| {
                if v.is_valid() && v.index() < all_uses.len() {
                    all_uses[v.index()].push(iid);
                    ext_uses[v.index()].push((bb, iid));
                }
            });
        }
    }

    struct Plan {
        hdr: BlockId,
        pres: Vec<BlockId>,
        exit_bb: BlockId,
        iv_phi: InstId,
        iv_init: ValueId,
        iv_next_iid: InstId,
        bound: ValueId,
        ptr_phi: InstId,
        ptr_val: ValueId,
        ptr_base: ValueId,
        ptr_next_iid: InstId,
        stride: u64,
        acc_phi: InstId,
        acc_init: ValueId,
        acc_next_iid: InstId,
        acc_next_val: ValueId,
        acc_ty: TypeId,
        delta_val: ValueId,
        body_iids: Vec<InstId>,
        cmp_iid: InstId,
    }

    let mut plan: Option<Plan> = None;

    for lp in &loops.loops {
        if lp.blocks.len() != 1 {
            continue;
        }
        let hdr = lp.header;
        if func.blocks[hdr.index()].region.is_valid() {
            continue;
        }
        let mut pres = Vec::new();
        let mut back = 0usize;
        for &p in cfg.preds(hdr) {
            if !cfg.is_reachable(p) {
                continue;
            }
            if p == hdr {
                back += 1;
            } else {
                pres.push(p);
            }
        }
        if pres.is_empty() || back != 1 {
            continue;
        }
        let hdr_region = func.blocks[hdr.index()].region;
        let pres_ok = pres.iter().all(|&pre| {
            let pre_last = func.blocks[pre.index()].last_inst;
            if !pre_last.is_valid() || func.blocks[pre.index()].region != hdr_region {
                return false;
            }
            let pre_term = func.insts[pre_last.index()];
            match pre_term.op {
                Opcode::Jump => true,
                Opcode::Branch => {
                    let ops = func.inst_raw_operands(&pre_term);
                    ops.len() >= 3 && ops[1] != ops[2]
                }
                _ => false,
            }
        });
        if !pres_ok {
            continue;
        }

        let term_iid = func.blocks[hdr.index()].last_inst;
        if !term_iid.is_valid() {
            continue;
        }
        let term = func.insts[term_iid.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&term);
        if tops.len() < 3 {
            continue;
        }
        let cond_v = ValueId::new(tops[0]);
        let t_bb = BlockId::new(tops[1]);
        let f_bb = BlockId::new(tops[2]);
        let Some(cm) = func.value_meta(cond_v) else { continue };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let cmp_iid = InstId::new(cm.def);
        if func.inst_links[cmp_iid.index()].block != hdr {
            continue;
        }
        let cmp_inst = func.insts[cmp_iid.index()];
        if cmp_inst.op != Opcode::ICmp {
            continue;
        }
        let Some(pred) = ICmpPred::from_u16(cmp_inst.aux) else { continue };
        let (exit_bb, req_lhs_iv) = if pred == ICmpPred::Eq && f_bb == hdr && t_bb != hdr {
            (t_bb, false)
        } else if pred == ICmpPred::Ne && t_bb == hdr && f_bb != hdr {
            (f_bb, false)
        } else if pred == ICmpPred::Ult && t_bb == hdr && f_bb != hdr {
            (f_bb, true)
        } else if pred == ICmpPred::Uge && f_bb == hdr && t_bb != hdr {
            (t_bb, true)
        } else {
            continue;
        };
        if func.blocks[exit_bb.index()].region != hdr_region {
            continue;
        }
        let cmp_ops = func.inst_raw_operands(&cmp_inst);
        if cmp_ops.len() < 2 {
            continue;
        }
        let (ca, cb) = (ValueId::new(cmp_ops[0]), ValueId::new(cmp_ops[1]));

        let phis: Vec<InstId> = func
            .block_insts(hdr)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        if phis.len() != 3 {
            continue;
        }

        let dominates_before_hdr = |v: ValueId| -> bool {
            let Some(m) = func.value_meta(v) else { return false };
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return true;
            }
            let def_bb = func.inst_links[m.def as usize].block;
            def_bb != hdr && dom.dominates(def_bb, hdr)
        };

        let mut iv_info = None;
        let mut ptr_info = None;
        let mut acc_info = None;
        for &pid in &phis {
            let pinst = func.insts[pid.index()];
            let pval = pinst.result;
            let Some(pty) = func.value_type(pval) else { continue };
            let mut init_v: Option<ValueId> = None;
            let mut init_ok = true;
            let mut back_v = None;
            func.for_each_phi_incoming(&pinst, |bb, v| {
                if bb == hdr {
                    back_v = Some(v);
                } else if pres.contains(&bb) {
                    if let Some(prev) = init_v {
                        let same = prev == v
                            || (const_int_of(func, prev).is_some()
                                && const_int_of(func, prev) == const_int_of(func, v));
                        if !same {
                            init_ok = false;
                        }
                    } else {
                        init_v = Some(v);
                    }
                }
            });
            let (Some(init_v), Some(back_v)) = (init_v, back_v) else {
                continue;
            };
            if !init_ok {
                continue;
            }
            let Some(bm) = func.value_meta(back_v) else { continue };
            if bm.flags.contains(ValueFlags::IS_PARAM)
                || func.inst_links[bm.def as usize].block != hdr
            {
                continue;
            }
            let biid = InstId::new(bm.def);
            let binst = func.insts[biid.index()];
            let bops = func.inst_raw_operands(&binst);
            if pty == TypeId::PTR && binst.op == Opcode::PtrOffset && bops.len() >= 2 {
                if ValueId::new(bops[0]) == pval
                    && let Some((s, 64)) = const_int_of(func, ValueId::new(bops[1]))
                    && (1..=1024).contains(&s)
                {
                    ptr_info = Some((pid, pval, init_v, biid, s as u64));
                }
            } else if pty == TypeId::I64
                && const_int_of(func, init_v) == Some((0, 64))
                && binst.op == Opcode::Add
                && bops.len() >= 2
                && ((ValueId::new(bops[0]) == pval
                    && const_int_of(func, ValueId::new(bops[1])) == Some((1, 64)))
                    || (ValueId::new(bops[1]) == pval
                        && const_int_of(func, ValueId::new(bops[0])) == Some((1, 64))))
                && (ca == back_v || (!req_lhs_iv && cb == back_v))
            {
                let bound = if ca == back_v { cb } else { ca };
                if dominates_before_hdr(bound) {
                    iv_info = Some((pid, pval, init_v, biid, back_v, bound));
                }
            } else if matches!(pty, TypeId::I32 | TypeId::I64)
                && binst.op == Opcode::Add
                && bops.len() >= 2
                && (ValueId::new(bops[0]) == pval || ValueId::new(bops[1]) == pval)
            {
                let delta = if ValueId::new(bops[0]) == pval {
                    ValueId::new(bops[1])
                } else {
                    ValueId::new(bops[0])
                };
                acc_info = Some((pid, pval, init_v, biid, back_v, pty, delta));
            }
        }

        let (
            Some((iv_phi, iv_val, iv_init, iv_next_iid, iv_next_val, bound)),
            Some((ptr_phi, ptr_val, ptr_base, ptr_next_iid, stride)),
            Some((acc_phi, acc_val, acc_init, acc_next_iid, acc_next_val, acc_ty, delta_val)),
        ) = (iv_info, ptr_info, acc_info)
        else {
            continue;
        };

        // Ensure `iv_val` is only used by `iv_next_iid`, and `acc_val` only by `acc_next_iid`.
        if !all_uses[iv_val.index()].iter().all(|&u| u == iv_next_iid)
            || !all_uses[iv_next_val.index()]
                .iter()
                .all(|&u| u == iv_phi || u == cmp_iid)
            || !all_uses[acc_val.index()].iter().all(|&u| u == acc_next_iid)
        {
            continue;
        }
        // `ptr_base`, `iv_init`, and `acc_init` must dominate `hdr` (or be constants when multi-pre).
        if !dominates_before_hdr(ptr_base)
            || !(dominates_before_hdr(acc_init) || const_int_of(func, acc_init).is_some())
            || !(dominates_before_hdr(iv_init) || const_int_of(func, iv_init).is_some())
        {
            continue;
        }

        // Collect pure body instructions (excluding phis, iv_next, ptr_next, acc_next, cmp, br).
        let special: FxHashSet<InstId> = [
            iv_phi, ptr_phi, acc_phi, iv_next_iid, ptr_next_iid, acc_next_iid, cmp_iid, term_iid,
        ]
        .into_iter()
        .collect();
        let mut body_iids = Vec::new();
        let mut loads = 0usize;
        let mut body_ok = true;
        for iid in func.block_insts(hdr) {
            if special.contains(&iid) {
                continue;
            }
            let inst = func.insts[iid.index()];
            // Ignore dead pure instructions (e.g. leftover stride/step constants).
            if inst.result.is_valid()
                && all_uses[inst.result.index()].is_empty()
                && inst.op != Opcode::Load
                && is_pure_cloneable(&inst)
            {
                continue;
            }
            if !is_pure_cloneable(&inst) || body_iids.len() >= MAX_BODY_INSTS {
                body_ok = false;
                break;
            }
            if inst.op == Opcode::Load {
                loads += 1;
                if loads > MAX_BODY_LOADS {
                    body_ok = false;
                    break;
                }
            }
            // No non-acc body value may escape the loop.
            if inst.result.is_valid()
                && ext_uses[inst.result.index()]
                    .iter()
                    .any(|&(ubb, _)| ubb != hdr)
            {
                body_ok = false;
                break;
            }
            body_iids.push(iid);
        }
        if !body_ok || loads == 0 {
            continue;
        }
        // `ptr_val` and `ptr_next_val` must not escape the loop.
        let ptr_next_val = func.insts[ptr_next_iid.index()].result;
        if ext_uses[ptr_val.index()].iter().any(|&(ubb, _)| ubb != hdr)
            || ext_uses[ptr_next_val.index()].iter().any(|&(ubb, _)| ubb != hdr)
            || ext_uses[iv_val.index()].iter().any(|&(ubb, _)| ubb != hdr)
            || ext_uses[acc_val.index()].iter().any(|&(ubb, _)| ubb != hdr)
        {
            continue;
        }
        // Only `acc_next_val` may escape to `exit_bb` (either via a Phi in `exit_bb` or dominated uses).
        let acc_ext: Vec<(BlockId, InstId)> = ext_uses[acc_next_val.index()]
            .iter()
            .copied()
            .filter(|&(ubb, _)| ubb != hdr)
            .collect();
        let all_exit_phis = acc_ext
            .iter()
            .all(|&(ubb, uiid)| ubb == exit_bb && func.insts[uiid.index()].op == Opcode::Phi);
        if !all_exit_phis && cfg.preds(exit_bb) != [hdr] {
            continue;
        }
        // Make sure `exit_bb` has no OTHER Phis depending on `hdr` besides `acc_next_val` (or dominating values).
        let exit_phis_ok = func
            .block_insts(exit_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .all(|pid| {
                let mut ok = true;
                func.for_each_phi_incoming(&func.insts[pid.index()], |p, v| {
                    if p == hdr && v != acc_next_val && !dominates_before_hdr(v) {
                        ok = false;
                    }
                });
                ok
            });
        if !exit_phis_ok {
            continue;
        }

        plan = Some(Plan {
            hdr,
            pres,
            exit_bb,
            iv_phi,
            iv_init,
            iv_next_iid,
            bound,
            ptr_phi,
            ptr_val,
            ptr_base,
            ptr_next_iid,
            stride,
            acc_phi,
            acc_init,
            acc_next_iid,
            acc_next_val,
            acc_ty,
            delta_val,
            body_iids,
            cmp_iid,
        });
        break;
    }

    let Some(mut p) = plan else {
        return false;
    };

    let region = func.blocks[p.hdr.index()].region;

    // Ensure a single dedicated `Jump(hdr)` preheader `pre`: if `p.pres` has multiple
    // predecessors or its sole predecessor ends in a conditional `Branch`, insert `ph`.
    let need_split = p.pres.len() > 1
        || func.insts[func.blocks[p.pres[0].index()].last_inst.index()].op == Opcode::Branch;
    let pre = if need_split {
        let ph = func.create_block();
        func.blocks[ph.index()].region = region;
        // Materialize dominating constants in `ph` if `iv_init` or `acc_init` came from a non-dominating pred.
        let iv_init_ph = if let Some((c, _)) = const_int_of(func, p.iv_init) {
            append_const_int(func, ph, TypeId::I64, c)
        } else {
            p.iv_init
        };
        let acc_init_ph = if let Some((c, _)) = const_int_of(func, p.acc_init) {
            append_const_int(func, ph, p.acc_ty, c)
        } else {
            p.acc_init
        };
        p.acc_init = acc_init_ph;
        for &orig_pre in &p.pres {
            replace_terminator_target(func, orig_pre, p.hdr, ph);
        }
        let wire_hdr_phi = |func: &mut Function, pid: InstId, init_v: ValueId| {
            let mut back_v = ValueId::INVALID;
            func.for_each_phi_incoming(&func.insts[pid.index()], |bb, v| {
                if bb == p.hdr {
                    back_v = v;
                }
            });
            let (ps, pl) = func.push_operands(&[ph.raw(), init_v.raw(), p.hdr.raw(), back_v.raw()]);
            func.insts[pid.index()].ops_start = ps;
            func.insts[pid.index()].ops_len = pl;
        };
        wire_hdr_phi(func, p.iv_phi, iv_init_ph);
        wire_hdr_phi(func, p.ptr_phi, p.ptr_base);
        wire_hdr_phi(func, p.acc_phi, acc_init_ph);
        append_inst(func, ph, Opcode::Jump, InstFlags::NONE, TypeId::VOID, &[p.hdr.raw()], 0);
        ph
    } else {
        p.pres[0]
    };

    // Build 3 new blocks: `vec_pre`, `vec_hdr`, `vec_exit`.
    let vec_pre = func.create_block();
    let vec_hdr = func.create_block();
    let vec_exit = func.create_block();
    func.blocks[vec_pre.index()].region = region;
    func.blocks[vec_hdr.index()].region = region;
    func.blocks[vec_exit.index()].region = region;

    // 1. Update `pre`: `if bound >= 4 { goto vec_pre } else { goto hdr }`.
    let pre_last = func.blocks[pre.index()].last_inst;
    let c4 = insert_const_int_before(func, pre_last, TypeId::I64, 4);
    let cond_ge4 = func.alloc_value(0, TypeId::I1, ValueFlags::NONE);
    let (cops, clen) = func.push_operands(&[p.bound.raw(), c4.raw()]);
    let cmp_ge4_iid = func.insert_inst_before(
        pre_last,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: cond_ge4,
            ops_start: cops,
            ops_len: clen,
            aux: ICmpPred::Uge as u16,
        },
    );
    func.values[cond_ge4.index()].def = cmp_ge4_iid.raw();
    let (bops, blen) = func.push_operands(&[cond_ge4.raw(), vec_pre.raw(), p.hdr.raw()]);
    func.insts[pre_last.index()].op = Opcode::Branch;
    func.insts[pre_last.index()].ops_start = bops;
    func.insts[pre_last.index()].ops_len = blen;

    // 2. Populate `vec_pre`: `main_n = bound & !3`, `zero_acc = 0`, `zero_i = 0`, `jmp vec_hdr`.
    let mask_not3 = append_const_int(func, vec_pre, TypeId::I64, !3u64 as u128);
    let (_, main_n) = append_inst(
        func,
        vec_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[p.bound.raw(), mask_not3.raw()],
        0,
    );
    let zero_i = append_const_int(func, vec_pre, TypeId::I64, 0);
    let zero_acc = append_const_int(func, vec_pre, p.acc_ty, 0);
    append_inst(
        func,
        vec_pre,
        Opcode::Jump,
        InstFlags::NONE,
        TypeId::VOID,
        &[vec_hdr.raw()],
        0,
    );

    // 3. Populate `vec_hdr`: 6 Phis (`v_iv`, `v_ptr`, `a0..a3`) + 4 unrolled lanes.
    let (v_iv_phi, v_iv) = append_inst(func, vec_hdr, Opcode::Phi, InstFlags::NONE, TypeId::I64, &[], 0);
    let (v_ptr_phi, v_ptr) = append_inst(func, vec_hdr, Opcode::Phi, InstFlags::NONE, TypeId::PTR, &[], 0);
    let mut a_phis = [InstId::INVALID; 4];
    let mut a_vals = [ValueId::INVALID; 4];
    for k in 0..4 {
        let (pi, pv) = append_inst(func, vec_hdr, Opcode::Phi, InstFlags::NONE, p.acc_ty, &[], 0);
        a_phis[k] = pi;
        a_vals[k] = pv;
    }

    let mut lane_ptrs = [v_ptr; 4];
    for (k, lane_ptr) in lane_ptrs.iter_mut().enumerate().skip(1) {
        let off = append_const_int(func, vec_hdr, TypeId::I64, u128::from(p.stride * (k as u64)));
        let (_, lp_v) = append_inst(
            func,
            vec_hdr,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[v_ptr.raw(), off.raw()],
            0,
        );
        *lane_ptr = lp_v;
    }

    let mut a_nexts = [ValueId::INVALID; 4];
    for k in 0..4 {
        let mut vmap = FxHashMap::default();
        vmap.insert(p.ptr_val, lane_ptrs[k]);
        for &biid in &p.body_iids {
            clone_body_inst(func, vec_hdr, biid, &mut vmap);
        }
        let d_k = vmap.get(&p.delta_val).copied().unwrap_or(p.delta_val);
        let (_, an) = append_inst(
            func,
            vec_hdr,
            Opcode::Add,
            InstFlags::NONE,
            p.acc_ty,
            &[a_vals[k].raw(), d_k.raw()],
            0,
        );
        a_nexts[k] = an;
    }

    let stride4 = append_const_int(func, vec_hdr, TypeId::I64, u128::from(p.stride * 4));
    let (_, v_ptr_next) = append_inst(
        func,
        vec_hdr,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[v_ptr.raw(), stride4.raw()],
        0,
    );
    let step4 = append_const_int(func, vec_hdr, TypeId::I64, 4);
    let (_, v_iv_next) = append_inst(
        func,
        vec_hdr,
        Opcode::Add,
        InstFlags::NUW,
        TypeId::I64,
        &[v_iv.raw(), step4.raw()],
        0,
    );
    let (_, v_done) = append_inst(
        func,
        vec_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v_iv_next.raw(), main_n.raw()],
        ICmpPred::Eq as u16,
    );
    append_inst(
        func,
        vec_hdr,
        Opcode::Branch,
        InstFlags::NONE,
        TypeId::VOID,
        &[v_done.raw(), vec_exit.raw(), vec_hdr.raw()],
        0,
    );

    // Wire `vec_hdr` Phi incoming operands.
    let wire_phi = |func: &mut Function, pid: InstId, init: ValueId, back: ValueId| {
        let (os, ol) = func.push_operands(&[vec_pre.raw(), init.raw(), vec_hdr.raw(), back.raw()]);
        func.insts[pid.index()].ops_start = os;
        func.insts[pid.index()].ops_len = ol;
    };
    wire_phi(func, v_iv_phi, zero_i, v_iv_next);
    wire_phi(func, v_ptr_phi, p.ptr_base, v_ptr_next);
    wire_phi(func, a_phis[0], p.acc_init, a_nexts[0]);
    for k in 1..4 {
        wire_phi(func, a_phis[k], zero_acc, a_nexts[k]);
    }

    // 4. Populate `vec_exit`: sum 4 accumulators, exit if `main_n == bound`, else run scalar `hdr`.
    let (_, s01) = append_inst(
        func,
        vec_exit,
        Opcode::Add,
        InstFlags::NONE,
        p.acc_ty,
        &[a_nexts[0].raw(), a_nexts[1].raw()],
        0,
    );
    let (_, s23) = append_inst(
        func,
        vec_exit,
        Opcode::Add,
        InstFlags::NONE,
        p.acc_ty,
        &[a_nexts[2].raw(), a_nexts[3].raw()],
        0,
    );
    let (_, total) = append_inst(
        func,
        vec_exit,
        Opcode::Add,
        InstFlags::NONE,
        p.acc_ty,
        &[s01.raw(), s23.raw()],
        0,
    );
    let (_, no_rem) = append_inst(
        func,
        vec_exit,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[main_n.raw(), p.bound.raw()],
        ICmpPred::Eq as u16,
    );
    append_inst(
        func,
        vec_exit,
        Opcode::Branch,
        InstFlags::NONE,
        TypeId::VOID,
        &[no_rem.raw(), p.exit_bb.raw(), p.hdr.raw()],
        0,
    );

    // 5. Add `vec_exit` incoming edge to `hdr` Phis.
    let add_phi_edge = |func: &mut Function, pid: InstId, pred: BlockId, val: ValueId| {
        let mut words: Vec<u32> = func.inst_raw_operands(&func.insts[pid.index()]).to_vec();
        words.push(pred.raw());
        words.push(val.raw());
        let (os, ol) = func.push_operands(&words);
        func.insts[pid.index()].ops_start = os;
        func.insts[pid.index()].ops_len = ol;
    };
    add_phi_edge(func, p.iv_phi, vec_exit, main_n);
    add_phi_edge(func, p.ptr_phi, vec_exit, v_ptr_next);
    add_phi_edge(func, p.acc_phi, vec_exit, total);

    // 6. Update `exit_bb` Phis (and create a merge Phi if `acc_next_val` had non-Phi external uses).
    let exit_phis: Vec<InstId> = func
        .block_insts(p.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in exit_phis {
        let mut hdr_val = None;
        func.for_each_phi_incoming(&func.insts[pid.index()], |pred, v| {
            if pred == p.hdr {
                hdr_val = Some(v);
            }
        });
        if let Some(hv) = hdr_val {
            let v_from_vec = if hv == p.acc_next_val { total } else { hv };
            add_phi_edge(func, pid, vec_exit, v_from_vec);
        }
    }

    let non_phi_ext: Vec<InstId> = ext_uses[p.acc_next_val.index()]
        .iter()
        .filter_map(|&(ubb, uiid)| {
            (ubb != p.hdr && !(ubb == p.exit_bb && func.insts[uiid.index()].op == Opcode::Phi))
                .then_some(uiid)
        })
        .collect();
    if !non_phi_ext.is_empty() {
        let exit_first = func.blocks[p.exit_bb.index()].first_inst;
        let merged = func.alloc_value(0, p.acc_ty, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[
            p.hdr.raw(),
            p.acc_next_val.raw(),
            vec_exit.raw(),
            total.raw(),
        ]);
        let m_iid = func.insert_inst_before(
            exit_first,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: merged,
                ops_start: os,
                ops_len: ol,
                aux: 0,
            },
        );
        func.values[merged.index()].def = m_iid.raw();
        for uiid in non_phi_ext {
            replace_use_in_inst(func, uiid, p.acc_next_val, merged);
        }
    }

    let _ = (p.iv_next_iid, p.ptr_next_iid, p.acc_next_iid, p.cmp_iid, replace_terminator_target);
    true
}

#[cfg(test)]
mod tests {
    use crate::passes::ptr_iv_fold::PtrIvFoldPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn unrolls_stride_counting_loop_4x_with_split_accumulators_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "count_matching_rows",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let arr = fb.create_slot(16 * 12, 8);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(arr);
            for k in 0u64..12 {
                let off0 = fb.const_int(TypeId::I64, u128::from(k * 16));
                let off1 = fb.const_int(TypeId::I64, u128::from(k * 16 + 8));
                let p0 = fb.ptr_offset(base, off0);
                let p1 = fb.ptr_offset(base, off1);
                let lat = fb.const_int(TypeId::I64, if k % 2 == 0 { 600u128 } else { 300u128 });
                let st = fb.const_int(TypeId::I64, if k % 3 == 0 { 500u128 } else { 200u128 });
                fb.store(p0, lat, 8);
                fb.store(p1, st, 8);
            }
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let k500 = fb.const_int(TypeId::I64, 500);
            let k400 = fb.const_int(TypeId::I64, 400);
            let is_zero = fb.icmp(ICmpPred::Eq, n, c0);
            fb.branch(is_zero, exit, hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let scaled = fb.binop(Opcode::Mul, InstFlags::NONE, i, c16);
            let p_lat = fb.ptr_offset(base, scaled);
            let p_st = fb.ptr_offset(p_lat, c8);
            let lat = fb.load(p_lat, TypeId::I64, 8);
            let st = fb.load(p_st, TypeId::I64, 8);
            let b0 = fb.icmp(ICmpPred::Sgt, lat, k500);
            let b1 = fb.icmp(ICmpPred::Sge, st, k400);
            let both = fb.binop(Opcode::And, InstFlags::NONE, b0, b1);
            let inc = fb.cast(Opcode::ZExt, both, TypeId::I64);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, inc);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i, c1);
            let more = fb.icmp(ICmpPred::Ult, i_next, n);
            fb.branch(more, hdr, exit);
            fb.add_phi_incoming(i_phi, hdr, i_next);
            fb.add_phi_incoming(acc_phi, hdr, acc_next);

            fb.switch_to_block(exit);
            let (_, out) = fb.phi(TypeId::I64, &[(entry, c0), (hdr, acc_next)]);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(PtrIvFoldPass);

        for count in 0..=11i64 {
            let after = crate::fuzz::diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[InterpValue::i64(count)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            // 4× unroll prepends main loop + preheader/exit blocks -> > 5 blocks total.
            assert!(
                f.blocks.len() >= 6,
                "expected 4x unrolled main loop blocks, got {}",
                f.blocks.len()
            );
        }
    }
}
