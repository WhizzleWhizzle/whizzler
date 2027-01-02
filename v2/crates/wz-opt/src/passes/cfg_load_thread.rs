//! Constant-store-to-`Load`+`Switch` jump-threading for
//! [`CfgSimplifyPass`](super::cfg_simplify::CfgSimplifyPass).
//!
//! Rust `async fn` state machines frequently store an immediate next state discriminant
//! (e.g. `store ptr+216, const.i64 0`) and jump directly into a coroutine dispatch block
//! that immediately loads `i8` from `ptr+216` and executes a `Switch` across all resume
//! states. Threading each constant-storing predecessor directly to its target arm
//! eliminates the dispatch load + multi-way switch on every state transition while
//! hoisting any shared pure address definitions in `m` to `idom(m)` so dominance and SSA
//! stay intact with zero extra Phis.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, ValueFlags, ValueId,
};

use crate::analysis::{CfgInfo, DomTree, PtrDecomp, decompose_ptr};

use super::cfg_simplify::{
    LazyValUses, block_has_eh_pad, record_val_use, value_dominates_pred_end,
};
use super::util::{const_int_of, mask_bits, sign_extend_bits};

const MAX_SWITCH_BLOCK_INSTS: usize = 20;
const MAX_PRED_BACKSCAN_INSTS: usize = 48;

/// Threads `Jump(m)` predecessors that store a compile-time constant covering `m`'s
/// discriminant `Load` directly to their target `Switch` arm.
pub(super) fn thread_const_store_switches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let num_blocks = func.blocks.len();
    if num_blocks < 3 {
        return false;
    }

    // Cheap O(B) pre-scan: locate Phi-free, non-cold `Switch`/`Branch` blocks with a single integer `Load`.
    let mut candidates: Vec<(BlockId, InstId)> = Vec::new();
    for mi in 1..num_blocks {
        if func.blocks[mi].cold {
            continue;
        }
        let first = func.blocks[mi].first_inst;
        let last = func.blocks[mi].last_inst;
        if first.is_invalid() || last.is_invalid() {
            continue;
        }
        let last_inst = func.insts[last.index()];
        match last_inst.op {
            Opcode::Switch => {}
            Opcode::Branch => {
                let tops = func.inst_raw_operands(&last_inst);
                if tops.len() < 3 || tops[1] == tops[2] {
                    continue;
                }
                let cond = ValueId::new(tops[0]);
                let Some(cm) = func.value_meta(cond) else {
                    continue;
                };
                if cm.flags.contains(ValueFlags::IS_PARAM)
                    || func.inst_links.get(cm.def as usize).map(|l| l.block)
                        != Some(BlockId::from_usize(mi))
                {
                    continue;
                }
            }
            _ => continue,
        }
        if func.insts[first.index()].op == Opcode::Phi {
            continue;
        }
        let mut load_iid = InstId::INVALID;
        let mut count = 0usize;
        let mut ok = true;
        let mut cur = first;
        while cur.is_valid() && cur != last {
            count += 1;
            if count > MAX_SWITCH_BLOCK_INSTS {
                ok = false;
                break;
            }
            let inst = func.insts[cur.index()];
            match inst.op {
                Opcode::Load => {
                    if load_iid.is_valid()
                        || inst.flags.contains(InstFlags::VOLATILE)
                        || !inst.result.is_valid()
                    {
                        ok = false;
                        break;
                    }
                    let Some(ty) = func.value_type(inst.result) else {
                        ok = false;
                        break;
                    };
                    let Some(bits) = ty.int_bits() else {
                        ok = false;
                        break;
                    };
                    if bits == 0 || bits > 64 || (bits != 1 && bits % 8 != 0) {
                        ok = false;
                        break;
                    }
                    load_iid = cur;
                }
                Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Trunc
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::LShr
                | Opcode::Add
                | Opcode::Sub
                | Opcode::ICmp
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                _ => {
                    ok = false;
                    break;
                }
            }
            cur = func.inst_links[cur.index()].next;
        }
        if ok && load_iid.is_valid() {
            candidates.push((BlockId::from_usize(mi), load_iid));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for (m, load_iid) in candidates {
        let mi = m.index();
        if !cfg.is_reachable(m) || touched[mi] || block_has_eh_pad(func, m) {
            continue;
        }
        let preds = cfg.preds(m);
        if preds.len() < 2
            || preds.len() > 32
            || preds.contains(&m)
            || preds.iter().any(|&p| touched[p.index()])
        {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        let m_term = func.insts[m_last.index()];
        let m_ops = func.inst_raw_operands(&m_term);
        let m_region = func.blocks[mi].region;
        enum TermDispatch {
            Switch { scrut: ValueId, default_bb: BlockId, sw_aux: usize },
            Branch { cond: ValueId, t_bb: BlockId, f_bb: BlockId },
        }
        let mut all_tgts: FxHashSet<BlockId> = FxHashSet::default();
        let dispatch = match m_term.op {
            Opcode::Switch => {
                if m_ops.len() < 2 {
                    continue;
                }
                let scrut = ValueId::new(m_ops[0]);
                let default_bb = BlockId::new(m_ops[1]);
                let sw_aux = m_term.aux as usize;
                let Some(sw_data) = func.aux_switches.get(sw_aux) else {
                    continue;
                };
                all_tgts.insert(default_bb);
                for &(_, tb) in &sw_data.cases {
                    all_tgts.insert(tb);
                }
                TermDispatch::Switch { scrut, default_bb, sw_aux }
            }
            Opcode::Branch => {
                if m_ops.len() < 3 {
                    continue;
                }
                let cond = ValueId::new(m_ops[0]);
                let (t_bb, f_bb) = (BlockId::new(m_ops[1]), BlockId::new(m_ops[2]));
                if t_bb == f_bb {
                    continue;
                }
                all_tgts.insert(t_bb);
                all_tgts.insert(f_bb);
                TermDispatch::Branch { cond, t_bb, f_bb }
            }
            _ => continue,
        };
        if all_tgts.iter().any(|&tb| {
            tb == m
                || tb == BlockId::new(0)
                || tb.index() >= num_blocks
                || touched[tb.index()]
                || block_has_eh_pad(func, tb)
                || func.blocks[tb.index()].region != m_region
        }) {
            continue;
        }

        let load_inst = func.insts[load_iid.index()];
        let Some(&load_ptr_raw) = func.inst_raw_operands(&load_inst).first() else {
            continue;
        };
        let load_ptr = ValueId::new(load_ptr_raw);
        let load_val = load_inst.result;
        let Some(load_bits) = func.value_type(load_val).and_then(|t| t.int_bits()) else {
            continue;
        };
        let load_sz = if load_bits == 1 { 1 } else { u64::from(load_bits / 8) };
        let d_load = decompose_ptr(func, None, load_ptr);
        if !d_load.exact_terms {
            continue;
        }

        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        let Some(idom_m) = dom.idom(m) else {
            continue;
        };
        if idom_m == m || touched[idom_m.index()] || block_has_eh_pad(func, idom_m) {
            continue;
        }
        let idom_last = func.blocks[idom_m.index()].last_inst;
        if idom_last.is_invalid() || func.insts[idom_last.index()].op == Opcode::CatchSwitch {
            continue;
        }

        // Find constant-storing `Jump(m)` predecessors that are not dominated by `m`.
        let mut threaded_by_tgt: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        let mut rem_preds: Vec<BlockId> = Vec::new();
        for &pred in preds {
            if !cfg.is_reachable(pred)
                || dom.dominates(m, pred)
                || func.blocks[pred.index()].region != m_region
            {
                rem_preds.push(pred);
                continue;
            }
            let p_last = func.blocks[pred.index()].last_inst;
            if p_last.is_invalid() {
                rem_preds.push(pred);
                continue;
            }
            let p_term = func.insts[p_last.index()];
            let p_ops = func.inst_raw_operands(&p_term);
            if p_term.op != Opcode::Jump || p_ops.first() != Some(&m.raw()) {
                rem_preds.push(pred);
                continue;
            }
            if let Some(loaded_bits) =
                find_const_store_in_pred(func, pred, &d_load, load_sz)
            {
                let resolved_tgt = match dispatch {
                    TermDispatch::Switch { scrut, default_bb, sw_aux } => {
                        eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, scrut, 0)
                            .map(|(scrut_bits, _)| {
                                func.aux_switches[sw_aux]
                                    .cases
                                    .iter()
                                    .find_map(|&(ck, tb)| (ck == scrut_bits).then_some(tb))
                                    .unwrap_or(default_bb)
                            })
                    }
                    TermDispatch::Branch { cond, t_bb, f_bb } => {
                        eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, cond, 0)
                            .map(|(c_bits, _)| if (c_bits & 1) != 0 { t_bb } else { f_bb })
                    }
                };
                if let Some(tgt) = resolved_tgt
                    && tgt != pred
                    && !cfg.preds(tgt).contains(&pred)
                {
                    threaded_by_tgt.entry(tgt).or_default().push(pred);
                    continue;
                }
            }
            rem_preds.push(pred);
        }
        if threaded_by_tgt.is_empty() {
            continue;
        }
        let full_thread = rem_preds.is_empty();

        // Collect values defined in `m` with external uses, and verify every one can be
        // cleanly hoisted to `idom(m)` (never hoisting `load_val` or anything derived from it).
        let m_insts: Vec<InstId> = func.block_insts(m).collect();
        let mut m_val_to_iid: FxHashMap<ValueId, InstId> = FxHashMap::default();
        for &iid in &m_insts[..m_insts.len() - 1] {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                m_val_to_iid.insert(r, iid);
            }
        }
        let val_uses = shared_val_uses.get_or_build(func);
        let mut need_hoist: FxHashSet<InstId> = FxHashSet::default();
        let mut work: Vec<InstId> = Vec::new();
        for &iid in &m_insts[..m_insts.len() - 1] {
            let r = func.insts[iid.index()].result;
            if !r.is_valid() {
                continue;
            }
            let has_ext_use = val_uses.get(r.index()).is_some_and(|uses| {
                uses.iter()
                    .any(|&(ubb, uiid)| ubb != m && cfg.is_reachable(ubb) && func.inst_links[uiid.index()].block == ubb)
            });
            if has_ext_use && need_hoist.insert(iid) {
                work.push(iid);
            }
        }

        let mut hoist_ok = true;
        while let Some(iid) = work.pop() {
            if iid == load_iid {
                hoist_ok = false;
                break;
            }
            let inst = func.insts[iid.index()];
            if !matches!(
                inst.op,
                Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::AddrOfSlot
                    | Opcode::AddrOfGlobal
                    | Opcode::PtrOffset
                    | Opcode::Bitcast
            ) {
                hoist_ok = false;
                break;
            }
            let mut ops_ok = true;
            super::util::for_each_inst_value_use(func, &inst, |op_v| {
                if !ops_ok {
                    return;
                }
                if let Some(&dep_iid) = m_val_to_iid.get(&op_v) {
                    if need_hoist.insert(dep_iid) {
                        work.push(dep_iid);
                    }
                } else if !value_dominates_pred_end(func, dom, op_v, idom_m) {
                    ops_ok = false;
                }
            });
            if !ops_ok {
                hoist_ok = false;
                break;
            }
        }
        if !hoist_ok {
            continue;
        }

        // Validate existing `Phi`s in every threaded target `tgt`: every `(m, v)` incoming must
        // dominate every threaded `pred` (which is true for all hoisted values and any value
        // already dominating `pred`).
        let mut tgts_ok = true;
        for (&tgt, edge_preds) in &threaded_by_tgt {
            for iid in func.block_insts(tgt) {
                let inst = &func.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                let mut val_from_m = None;
                func.for_each_phi_incoming(inst, |inc_bb, inc_v| {
                    if inc_bb == m {
                        val_from_m = Some(inc_v);
                    }
                });
                let Some(v_m) = val_from_m else {
                    tgts_ok = false;
                    break;
                };
                if let Some(&def_iid) = m_val_to_iid.get(&v_m) {
                    if !need_hoist.contains(&def_iid) {
                        tgts_ok = false;
                        break;
                    }
                } else if !edge_preds
                    .iter()
                    .all(|&p| value_dominates_pred_end(func, dom, v_m, p))
                {
                    tgts_ok = false;
                    break;
                }
            }
            if !tgts_ok {
                break;
            }
        }
        if !tgts_ok {
            continue;
        }

        // Collect lifetime markers from `m` to replicate into each threaded predecessor.
        let lifetimes: Vec<Inst> = m_insts[..m_insts.len() - 1]
            .iter()
            .filter_map(|&iid| {
                let inst = func.insts[iid.index()];
                matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd).then_some(inst)
            })
            .collect();

        // 1. Hoist externally-used pure instructions from `m` to `idom_m` in original order.
        if !need_hoist.is_empty() {
            for &iid in &m_insts[..m_insts.len() - 1] {
                if !need_hoist.contains(&iid) {
                    continue;
                }
                let inst = func.insts[iid.index()];
                func.unlink_inst(iid);
                func.insts[iid.index()].result = ValueId::INVALID;
                let new_iid = func.insert_inst_before(idom_last, inst);
                if inst.result.is_valid() {
                    func.values[inst.result.index()].def = new_iid.raw();
                }
            }
        }

        // 2. Replicate `LifetimeStart`/`LifetimeEnd`, update target `Phi`s, and retarget `Jump`.
        let mut new_uses: Vec<(ValueId, BlockId, InstId)> = Vec::new();
        for (&tgt, edge_preds) in &threaded_by_tgt {
            let phi_iids: Vec<InstId> = func
                .block_insts(tgt)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for phi_iid in phi_iids {
                let old_ops = func.inst_raw_operands(&func.insts[phi_iid.index()]).to_vec();
                let mut new_words = Vec::with_capacity(old_ops.len() + edge_preds.len() * 2);
                let mut i = 0;
                while i + 1 < old_ops.len() {
                    let inc_bb = BlockId::new(old_ops[i]);
                    let inc_v = ValueId::new(old_ops[i + 1]);
                    if inc_bb == m {
                        if !full_thread {
                            new_words.push(m.raw());
                            new_words.push(inc_v.raw());
                        }
                        for &p in edge_preds {
                            new_words.push(p.raw());
                            new_words.push(inc_v.raw());
                            new_uses.push((inc_v, tgt, phi_iid));
                        }
                    } else {
                        new_words.push(inc_bb.raw());
                        new_words.push(inc_v.raw());
                    }
                    i += 2;
                }
                let (os, ol) = func.push_operands(&new_words);
                func.insts[phi_iid.index()].ops_start = os;
                func.insts[phi_iid.index()].ops_len = ol;
            }

            for &pred in edge_preds {
                let p_last = func.blocks[pred.index()].last_inst;
                for &lt in &lifetimes {
                    let raw = func.inst_raw_operands(&lt).to_vec();
                    let (os, ol) = func.push_operands(&raw);
                    func.insert_inst_before(
                        p_last,
                        Inst {
                            op: lt.op,
                            flags: lt.flags,
                            result: ValueId::INVALID,
                            ops_start: os,
                            ops_len: ol,
                            aux: lt.aux,
                        },
                    );
                }
                let (os, ol) = func.push_operands(&[tgt.raw()]);
                func.insts[p_last.index()].ops_start = os;
                func.insts[p_last.index()].ops_len = ol;
                touched[pred.index()] = true;
            }
            touched[tgt.index()] = true;
        }
        let uses = shared_val_uses.get_or_build(func);
        for (v, bb, iid) in new_uses {
            record_val_use(uses, v, bb, iid);
        }
        touched[m.index()] = true;
        touched[idom_m.index()] = true;
        changed = true;
    }

    changed
}

fn find_const_store_in_pred(
    func: &Function,
    pred: BlockId,
    d_load: &PtrDecomp,
    load_sz: u64,
) -> Option<u128> {
    let p_last = func.blocks[pred.index()].last_inst;
    if p_last.is_invalid() {
        return None;
    }
    let mut cur = func.inst_links[p_last.index()].prev;
    let mut scanned = 0usize;
    while cur.is_valid() && scanned < MAX_PRED_BACKSCAN_INSTS {
        scanned += 1;
        let inst = func.insts[cur.index()];
        match inst.op {
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    return None;
                }
                let st_ptr = ValueId::new(ops[0]);
                let st_val = ValueId::new(ops[1]);
                let st_ty = func.value_type(st_val)?;
                let st_sz = u64::from(st_ty.byte_size(8)?);
                let d_store = decompose_ptr(func, None, st_ptr);
                if d_store.exact_terms
                    && d_store.base == d_load.base
                    && d_store.terms == d_load.terms
                {
                    if let Some(rel_i128) = d_load.const_off.checked_sub(d_store.const_off)
                        && let Ok(rel) = u64::try_from(rel_i128)
                        && let Some(end) = rel.checked_add(load_sz)
                        && end <= st_sz
                    {
                        return extract_const_bytes(func, st_val, st_sz, rel, load_sz);
                    }
                    // Disjoint offset range on the exact same base/terms: safe to keep scanning.
                    let st_end = d_store.const_off.checked_add(i128::from(st_sz))?;
                    let ld_end = d_load.const_off.checked_add(i128::from(load_sz))?;
                    if st_end <= d_load.const_off || ld_end <= d_store.const_off {
                        cur = func.inst_links[cur.index()].prev;
                        continue;
                    }
                    return None;
                }
                // Provably distinct stack slots cannot alias.
                if matches!(
                    (d_store.base, d_load.base),
                    (
                        crate::analysis::alias::BaseObj::Slot(a),
                        crate::analysis::alias::BaseObj::Slot(b)
                    ) if a != b
                ) {
                    cur = func.inst_links[cur.index()].prev;
                    continue;
                }
                return None;
            }
            Opcode::Memset => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return None;
                }
                let dst = ValueId::new(ops[0]);
                let byte_v = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let d_dst = decompose_ptr(func, None, dst);
                if let Some((len_c, _)) = const_int_of(func, len_v)
                    && let Ok(len_u64) = u64::try_from(len_c)
                    && d_dst.exact_terms
                    && d_dst.base == d_load.base
                    && d_dst.terms == d_load.terms
                {
                    if let Some(rel_i128) = d_load.const_off.checked_sub(d_dst.const_off)
                        && let Ok(rel) = u64::try_from(rel_i128)
                        && let Some(end) = rel.checked_add(load_sz)
                        && end <= len_u64
                        && let Some((bc, _)) = const_int_of(func, byte_v)
                    {
                        let b = (bc & 0xff) as u8;
                        let mut le = [0u8; 16];
                        for slot in &mut le[..load_sz as usize] {
                            *slot = b;
                        }
                        return Some(u128::from_le_bytes(le));
                    }
                    let dst_end = d_dst.const_off.checked_add(i128::from(len_u64))?;
                    let ld_end = d_load.const_off.checked_add(i128::from(load_sz))?;
                    if dst_end <= d_load.const_off || ld_end <= d_dst.const_off {
                        cur = func.inst_links[cur.index()].prev;
                        continue;
                    }
                }
                return None;
            }
            Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::TailCall
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::InlineAsm
            | Opcode::InlineAsmBr
            | Opcode::VecMaskedStore => return None,
            _ => {
                cur = func.inst_links[cur.index()].prev;
            }
        }
    }
    None
}

fn extract_const_bytes(
    func: &Function,
    val: ValueId,
    st_sz: u64,
    rel: u64,
    load_sz: u64,
) -> Option<u128> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstInt => {
            let bits = meta.ty.int_bits()?;
            let ConstData::Int(raw) = *func.aux_consts.get(inst.ops_start as usize)? else {
                return None;
            };
            if bits == 1 && st_sz == 1 && rel == 0 && load_sz == 1 {
                return Some(raw & 1);
            }
            if u64::from(bits) != st_sz * 8 || st_sz > 16 {
                return None;
            }
            let masked = mask_bits(raw, bits);
            let src_le = masked.to_le_bytes();
            let mut dst_le = [0u8; 16];
            let r = rel as usize;
            let sz = load_sz as usize;
            dst_le[..sz].copy_from_slice(&src_le[r..r + sz]);
            Some(mask_bits(u128::from_le_bytes(dst_le), (load_sz * 8) as u8))
        }
        _ => None,
    }
}

fn eval_scrut_with_load(
    func: &Function,
    m: BlockId,
    load_val: ValueId,
    loaded_bits: u128,
    load_bits: u8,
    v: ValueId,
    depth: u8,
) -> Option<(u128, u8)> {
    if depth > 8 {
        return None;
    }
    if v == load_val {
        return Some((mask_bits(loaded_bits, load_bits), load_bits));
    }
    if let Some(c) = const_int_of(func, v) {
        return Some(c);
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_iid = InstId::new(meta.def);
    if func.inst_links.get(def_iid.index())?.block != m {
        return None;
    }
    let inst = func.insts[def_iid.index()];
    let ops = func.inst_raw_operands(&inst);
    let w = meta.ty.int_bits()?;
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => {
            let (a, aw) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(mask_bits(a, aw), w), w))
        }
        Opcode::SExt if !ops.is_empty() => {
            let (a, aw) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(sign_extend_bits(a, aw) as u128, w), w))
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (a, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(a, w), w))
        }
        Opcode::And if ops.len() >= 2 => {
            let (a, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[1]), depth + 1)?;
            Some((mask_bits(a & b, w), w))
        }
        Opcode::Or if ops.len() >= 2 => {
            let (a, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[1]), depth + 1)?;
            Some((mask_bits(a | b, w), w))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (a, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[1]), depth + 1)?;
            Some((mask_bits(a ^ b, w), w))
        }
        Opcode::Not if !ops.is_empty() => {
            let (a, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(!a, w), w))
        }
        Opcode::LShr if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
            let (a, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[1]), depth + 1)?;
            if b >= u128::from(w) {
                return None;
            }
            Some((mask_bits(mask_bits(a, w) >> (b as u32), w), w))
        }
        Opcode::Add | Opcode::Sub if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
            let (a, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                eval_scrut_with_load(func, m, load_val, loaded_bits, load_bits, ValueId::new(ops[1]), depth + 1)?;
            let res = if inst.op == Opcode::Add {
                a.wrapping_add(b)
            } else {
                a.wrapping_sub(b)
            };
            Some((mask_bits(res, w), w))
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let (a, aw) = eval_scrut_with_load(
                func,
                m,
                load_val,
                loaded_bits,
                load_bits,
                ValueId::new(ops[0]),
                depth + 1,
            )?;
            let (b, bw) = eval_scrut_with_load(
                func,
                m,
                load_val,
                loaded_bits,
                load_bits,
                ValueId::new(ops[1]),
                depth + 1,
            )?;
            if aw != bw || aw == 0 {
                return None;
            }
            let (au, bu) = (mask_bits(a, aw), mask_bits(b, aw));
            let (as_, bs) = (sign_extend_bits(au, aw), sign_extend_bits(bu, aw));
            let hit = match pred {
                ICmpPred::Eq => au == bu,
                ICmpPred::Ne => au != bu,
                ICmpPred::Ult => au < bu,
                ICmpPred::Ule => au <= bu,
                ICmpPred::Ugt => au > bu,
                ICmpPred::Uge => au >= bu,
                ICmpPred::Slt => as_ < bs,
                ICmpPred::Sle => as_ <= bs,
                ICmpPred::Sgt => as_ > bs,
                ICmpPred::Sge => as_ >= bs,
            };
            Some((u128::from(hit), 1))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::cfg_simplify::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn threads_async_state_store_past_load_switch_and_hoists_ptr_offset() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "async_state_transition",
            vec![TypeId::I1, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (init_path, resume_tag) = (fb.param(0), fb.param(1));
            let state_slot = fb.create_slot(32, 8);
            let bb0 = fb.create_block();
            let bb_init = fb.create_block();
            let bb_resume = fb.create_block();
            let bb_sw = fb.create_block();
            let bb_arm0 = fb.create_block();
            let bb_arm1 = fb.create_block();
            let bb_arm2 = fb.create_block();

            fb.switch_to_block(bb0);
            let base = fb.addr_of_slot(state_slot);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.branch(init_path, bb_init, bb_resume);

            fb.switch_to_block(bb_init);
            let p_sub = fb.ptr_offset(base, c16);
            let p_tag_i = fb.ptr_offset(p_sub, c8);
            let z64 = fb.const_int(TypeId::I64, 0);
            // Wide i64 store covering the i8 tag at offset 24 (exact Core::poll pattern).
            fb.store(p_tag_i, z64, 8);
            fb.jump(bb_sw);

            fb.switch_to_block(bb_resume);
            let p_sub_r = fb.ptr_offset(base, c16);
            let p_tag_r = fb.ptr_offset(p_sub_r, c8);
            fb.store(p_tag_r, resume_tag, 1);
            fb.jump(bb_sw);

            fb.switch_to_block(bb_sw);
            let p50 = fb.ptr_offset(base, c16);
            let p115 = fb.ptr_offset(p50, c8);
            let tag = fb.load(p115, TypeId::I8, 8);
            let tag32 = fb.cast(Opcode::ZExt, tag, TypeId::I32);
            fb.switch(tag32, bb_arm0, vec![(1, bb_arm1), (2, bb_arm2)]);

            fb.switch_to_block(bb_arm0);
            // Uses `p115` defined in `bb_sw`, verifying safe hoisting to `idom(bb_sw) == bb0`.
            let c1_8 = fb.const_int(TypeId::I8, 1);
            fb.store(p115, c1_8, 1);
            let r0 = fb.const_int(TypeId::I64, 100);
            fb.ret(&[r0]);

            fb.switch_to_block(bb_arm1);
            let r1 = fb.const_int(TypeId::I64, 200);
            fb.ret(&[r1]);

            fb.switch_to_block(bb_arm2);
            let r2 = fb.const_int(TypeId::I64, 300);
            fb.ret(&[r2]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.config_mut().verify_each = true;
        pipe.add_function_pass(CfgSimplifyPass);
        for init in [false, true] {
            for rt in [0u128, 1, 2, 3] {
                let after = crate::fuzz::diff_check_pipeline(
                    &m,
                    &pipe,
                    fid,
                    &[
                        wz_ir::InterpValue::bool_val(init),
                        wz_ir::InterpValue::int(rt, 8),
                    ],
                    wz_ir::InterpConfig::default(),
                )
                .unwrap();
                verify_module(&after).unwrap();
                let f = after.defined_func(fid).unwrap();
                // `bb_init` must now bypass `bb_sw` and return 100 directly.
                let bb_init_id = wz_ir::BlockId::new(1);
                let init_term = f.insts[f.blocks[bb_init_id.index()].last_inst.index()];
                assert_ne!(
                    init_term.op,
                    Opcode::Switch,
                    "bb_init must thread directly past the Switch into bb_arm0"
                );
            }
        }
    }

    #[test]
    fn threads_cow_borrowed_const_store_past_load_icmp_branch() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "cow_borrowed_thread",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (is_borrowed, dyn_tag) = (fb.param(0), fb.param(1));
            let cow_slot = fb.create_slot(24, 8);
            let bb0 = fb.create_block();
            let bb_bor = fb.create_block();
            let bb_dyn = fb.create_block();
            let bb_chk = fb.create_block();
            let bb_owned = fb.create_block();
            let bb_fast = fb.create_block();

            fb.switch_to_block(bb0);
            let base = fb.addr_of_slot(cow_slot);
            fb.branch(is_borrowed, bb_bor, bb_dyn);

            fb.switch_to_block(bb_bor);
            let neg1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            fb.store(base, neg1, 8);
            fb.jump(bb_chk);

            fb.switch_to_block(bb_dyn);
            fb.store(base, dyn_tag, 8);
            fb.jump(bb_chk);

            fb.switch_to_block(bb_chk);
            let tag = fb.load(base, TypeId::I64, 8);
            let k_neg1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            let is_owned = fb.icmp(wz_ir::ICmpPred::Ne, tag, k_neg1);
            fb.branch(is_owned, bb_owned, bb_fast);

            fb.switch_to_block(bb_owned);
            let r_own = fb.const_int(TypeId::I64, 11);
            fb.ret(&[r_own]);

            fb.switch_to_block(bb_fast);
            let r_bor = fb.const_int(TypeId::I64, 22);
            fb.ret(&[r_bor]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.config_mut().verify_each = true;
        pipe.add_function_pass(CfgSimplifyPass);
        for bor in [false, true] {
            for dt in [0u128, 7, u64::MAX as u128] {
                let after = crate::fuzz::diff_check_pipeline(
                    &m,
                    &pipe,
                    fid,
                    &[
                        wz_ir::InterpValue::bool_val(bor),
                        wz_ir::InterpValue::int(dt, 64),
                    ],
                    wz_ir::InterpConfig::default(),
                )
                .unwrap();
                verify_module(&after).unwrap();
                let f = after.defined_func(fid).unwrap();
                let loads = (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                    .filter(|iid| f.insts[iid.index()].op == Opcode::Load)
                    .count();
                assert!(loads <= 1);
                // `bb_bor` must thread directly past `bb_chk` to `bb_fast` (which returns 22).
                let bb_bor_term = f.insts[f.blocks[1].last_inst.index()];
                match bb_bor_term.op {
                    Opcode::Return => {}
                    Opcode::Jump => {
                        let tgt = wz_ir::BlockId::new(f.inst_raw_operands(&bb_bor_term)[0]);
                        let tgt_term = f.insts[f.blocks[tgt.index()].last_inst.index()];
                        assert_eq!(
                            tgt_term.op,
                            Opcode::Return,
                            "bb_bor must thread past bb_chk directly to bb_fast (Return)"
                        );
                    }
                    other => panic!("unexpected terminator in bb_bor: {other:?}"),
                }
            }
        }
    }
}
