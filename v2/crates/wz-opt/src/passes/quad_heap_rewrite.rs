//! IR rewrite routines for [`super::QuadHeapPass`]: replaces matched 1-based binary
//! sift-down/sift-up loops with branchless 4-ary (quad) heap loops and hoisted bounds checks.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, Function, FunctionBuilder, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId,
    ValueId,
};

use crate::passes::util::{remove_phi_incoming, split_block_before, unlink_inst_clean};

use super::{PopSite, PushSite};

/// Replaces `pop`'s binary sift-down with a 1-based branchless 4-ary (quad) sift-down.
pub(super) fn rewrite_pop_to_quad(func: &mut Function, heap_base: ValueId, pop: PopSite) {
    // Detach everything after `done_store_iid` into `post_bb`.
    let next_iid = func.inst_links[pop.done_store_iid.index()].next;
    let post_bb = split_block_before(func, pop.done_store_bb, next_iid);

    // Replace `pop_entry_bb`'s terminator cleanly (removing its old outgoing phi edges).
    let old_term = func.blocks[pop.pop_entry_bb.index()].last_inst;
    let old_succs = func.terminator_succs(&func.insts[old_term.index()]);
    for s in old_succs {
        remove_phi_incoming(func, s, pop.pop_entry_bb);
    }
    unlink_inst_clean(func, old_term);
    func.branch_weights.retain(|&(b, _, _)| b != pop.pop_entry_bb);

    let mut b = FunctionBuilder::new(func);
    let quad_hdr = b.create_block();
    let quad_4 = b.create_block();
    let quad_tail = b.create_block();
    let quad_t2 = b.create_block();
    let quad_t3 = b.create_block();
    let quad_cmp = b.create_block();
    let quad_latch = b.create_block();
    let quad_done = b.create_block();

    // Entry guard in `pop_entry_bb`: if `size_after >= 2` enter `quad_hdr`, else `quad_done (j = 1)`.
    b.switch_to_block(pop.pop_entry_bb);
    let c1 = b.const_int(TypeId::I64, 1);
    let c2 = b.const_int(TypeId::I64, 2);
    let c3 = b.const_int(TypeId::I64, 3);
    let c8 = b.const_int(TypeId::I64, 8);
    let c16 = b.const_int(TypeId::I64, 16);
    let c24 = b.const_int(TypeId::I64, 24);
    let enter_loop = b.icmp(ICmpPred::Ule, c2, pop.size_after);
    b.branch(enter_loop, quad_hdr, quad_done);

    // `quad_hdr`: compute `c = 4 * j - 2`; fast-path when `c + 3 <= size_after`.
    b.switch_to_block(quad_hdr);
    let (j_phi_iid, j_phi) = b.phi(TypeId::I64, &[(pop.pop_entry_bb, c1)]);
    let j_x4 = b.binop(Opcode::Shl, InstFlags::NONE, j_phi, c2);
    let c_idx = b.binop(Opcode::Sub, InstFlags::NONE, j_x4, c2);
    let c_plus_3 = b.binop(Opcode::Add, InstFlags::NONE, c_idx, c3);
    let has_all_4 = b.icmp(ICmpPred::Ule, c_plus_3, pop.size_after);
    b.set_branch_weight(quad_hdr, 2000, 1);
    b.branch(has_all_4, quad_4, quad_tail);

    // `quad_4`: 4-child branchless 2x2 tournament using contiguous +0/+8/+16/+24 offsets (ldp-friendly).
    b.switch_to_block(quad_4);
    let c_off = b.binop(Opcode::Shl, InstFlags::NONE, c_idx, c3);
    let p0 = b.ptr_offset(heap_base, c_off);
    let p1 = b.ptr_offset(p0, c8);
    let p2 = b.ptr_offset(p0, c16);
    let p3 = b.ptr_offset(p0, c24);
    let h0 = b.load(p0, TypeId::I64, 8);
    let h1 = b.load(p1, TypeId::I64, 8);
    let h2 = b.load(p2, TypeId::I64, 8);
    let h3 = b.load(p3, TypeId::I64, 8);
    let c_plus_1 = b.binop(Opcode::Add, InstFlags::NONE, c_idx, c1);
    let c_plus_2 = b.binop(Opcode::Add, InstFlags::NONE, c_idx, c2);
    let better = pop.order.better_pred();
    let cmp01 = b.icmp(better, h1, h0);
    let i01 = b.select(cmp01, c_plus_1, c_idx);
    let v01 = b.select(cmp01, h1, h0);
    let cmp23 = b.icmp(better, h3, h2);
    let i23 = b.select(cmp23, c_plus_3, c_plus_2);
    let v23 = b.select(cmp23, h3, h2);
    let cmp_all = b.icmp(better, v23, v01);
    let best_i4 = b.select(cmp_all, i23, i01);
    let best_v4 = b.select(cmp_all, v23, v01);
    b.jump(quad_cmp);

    // `quad_tail`: 1..3 remaining children (`c_idx <= size_after < c_idx + 3`).
    b.switch_to_block(quad_tail);
    let t_off = b.binop(Opcode::Shl, InstFlags::NONE, c_idx, c3);
    let tp0 = b.ptr_offset(heap_base, t_off);
    let tv0 = b.load(tp0, TypeId::I64, 8);
    let tc1 = b.binop(Opcode::Add, InstFlags::NONE, c_idx, c1);
    let has_2 = b.icmp(ICmpPred::Ule, tc1, pop.size_after);
    b.branch(has_2, quad_t2, quad_cmp);

    b.switch_to_block(quad_t2);
    let tp1 = b.ptr_offset(tp0, c8);
    let tv1 = b.load(tp1, TypeId::I64, 8);
    let tcmp1 = b.icmp(better, tv1, tv0);
    let ti1 = b.select(tcmp1, tc1, c_idx);
    let tv1m = b.select(tcmp1, tv1, tv0);
    let tc2 = b.binop(Opcode::Add, InstFlags::NONE, c_idx, c2);
    let has_3 = b.icmp(ICmpPred::Ule, tc2, pop.size_after);
    b.branch(has_3, quad_t3, quad_cmp);

    b.switch_to_block(quad_t3);
    let tp2 = b.ptr_offset(tp0, c16);
    let tv2 = b.load(tp2, TypeId::I64, 8);
    let tcmp2 = b.icmp(better, tv2, tv1m);
    let ti2 = b.select(tcmp2, tc2, ti1);
    let tv2m = b.select(tcmp2, tv2, tv1m);
    b.jump(quad_cmp);

    // `quad_cmp`: compare `tail` against `best_val` (no redundant child reload!).
    b.switch_to_block(quad_cmp);
    let (_, best_idx) = b.phi(
        TypeId::I64,
        &[
            (quad_4, best_i4),
            (quad_tail, c_idx),
            (quad_t2, ti1),
            (quad_t3, ti2),
        ],
    );
    let (_, best_val) = b.phi(
        TypeId::I64,
        &[
            (quad_4, best_v4),
            (quad_tail, tv0),
            (quad_t2, tv1m),
            (quad_t3, tv2m),
        ],
    );
    let stop = b.icmp(pop.order.done_pred(), pop.tail, best_val);
    b.branch(stop, quad_done, quad_latch);

    // `quad_latch`: `heap[j] = best_val; j = best_idx; continue if 4*best_idx - 2 <= size_after`.
    b.switch_to_block(quad_latch);
    let j_off = b.binop(Opcode::Shl, InstFlags::NONE, j_phi, c3);
    let pj = b.ptr_offset(heap_base, j_off);
    b.store(pj, best_val, 8);
    let next_x4 = b.binop(Opcode::Shl, InstFlags::NONE, best_idx, c2);
    let next_c = b.binop(Opcode::Sub, InstFlags::NONE, next_x4, c2);
    let keep_going = b.icmp(ICmpPred::Ule, next_c, pop.size_after);
    b.add_phi_incoming(j_phi_iid, quad_latch, best_idx);
    b.branch(keep_going, quad_hdr, quad_done);

    // `quad_done`: store `tail` into `heap[j_final]` and jump to `post_bb`.
    b.switch_to_block(quad_done);
    let (_, j_final) = b.phi(
        TypeId::I64,
        &[
            (pop.pop_entry_bb, c1),
            (quad_cmp, j_phi),
            (quad_latch, best_idx),
        ],
    );
    let jf_off = b.binop(Opcode::Shl, InstFlags::NONE, j_final, c3);
    let pjf = b.ptr_offset(heap_base, jf_off);
    b.store(pjf, pop.tail, 8);
    b.jump(post_bb);

    let _ = pop.old_internal_bbs;
}

/// Replaces `push`'s binary sift-up with a 1-based 4-ary sift-up (`p = (k + 2) >> 2`)
/// and a single hoisted bounds check `size_new < cap_val`.
pub(super) fn rewrite_push_to_quad(
    func: &mut Function,
    heap_base: ValueId,
    cap_val: ValueId,
    push: PushSite,
) {
    let next_iid = func.inst_links[push.done_store_iid.index()].next;
    let post_bb = split_block_before(func, push.done_store_bb, next_iid);

    // Clone the cold bounds-check panic block (if present), substituting `k_final` -> `size_new`.
    let hoisted_panic_bb = push.hoist_panic.map(|(old_panic, old_k_final)| {
        clone_panic_block(func, old_panic, old_k_final, push.size_new)
    });

    // Remove old terminator of `entry_pred_bb`.
    let old_term = func.blocks[push.entry_pred_bb.index()].last_inst;
    let old_succs = func.terminator_succs(&func.insts[old_term.index()]);
    for s in old_succs {
        remove_phi_incoming(func, s, push.entry_pred_bb);
    }
    unlink_inst_clean(func, old_term);
    func.branch_weights
        .retain(|&(b, _, _)| b != push.entry_pred_bb);

    let mut b = FunctionBuilder::new(func);
    let up_check = b.create_block();
    let up_hdr = b.create_block();
    let up_latch = b.create_block();
    let up_done = b.create_block();

    b.switch_to_block(push.entry_pred_bb);
    let c1 = b.const_int(TypeId::I64, 1);
    let c2 = b.const_int(TypeId::I64, 2);
    let c3 = b.const_int(TypeId::I64, 3);
    if let Some(panic_bb) = hoisted_panic_bb {
        let in_bounds = b.icmp(ICmpPred::Ult, push.size_new, cap_val);
        b.set_branch_weight(push.entry_pred_bb, 2000, 1);
        b.branch(in_bounds, up_check, panic_bb);
    } else {
        b.jump(up_check);
    }

    b.switch_to_block(up_check);
    let gt1 = b.icmp(ICmpPred::Ugt, push.size_new, c1);
    b.branch(gt1, up_hdr, up_done);

    b.switch_to_block(up_hdr);
    let (k_phi_iid, k_phi) = b.phi(TypeId::I64, &[(up_check, push.size_new)]);
    let k_plus_2 = b.binop(Opcode::Add, InstFlags::NONE, k_phi, c2);
    let p_idx = b.binop(Opcode::LShr, InstFlags::NONE, k_plus_2, c2);
    let p_off = b.binop(Opcode::Shl, InstFlags::NONE, p_idx, c3);
    let pp = b.ptr_offset(heap_base, p_off);
    let hp = b.load(pp, TypeId::I64, 8);
    let worse = b.icmp(push.order.parent_worse_pred(), hp, push.val);
    b.branch(worse, up_latch, up_done);

    b.switch_to_block(up_latch);
    let k_off = b.binop(Opcode::Shl, InstFlags::NONE, k_phi, c3);
    let pk = b.ptr_offset(heap_base, k_off);
    b.store(pk, hp, 8);
    let p_gt1 = b.icmp(ICmpPred::Ugt, p_idx, c1);
    b.add_phi_incoming(k_phi_iid, up_latch, p_idx);
    b.branch(p_gt1, up_hdr, up_done);

    b.switch_to_block(up_done);
    let (_, k_final) = b.phi(
        TypeId::I64,
        &[(up_check, push.size_new), (up_hdr, k_phi), (up_latch, p_idx)],
    );
    let kf_off = b.binop(Opcode::Shl, InstFlags::NONE, k_final, c3);
    let pkf = b.ptr_offset(heap_base, kf_off);
    b.store(pkf, push.val, 8);
    b.jump(post_bb);

    let _ = push.old_internal_bbs;
}

/// Clones a cold bounds-check panic block (`old_bb`), substituting `old_val` -> `new_val`,
/// and copies any phi entries referencing `old_bb` in the unwind target.
fn clone_panic_block(
    func: &mut Function,
    old_bb: BlockId,
    old_val: ValueId,
    new_val: ValueId,
) -> BlockId {
    let new_bb = func.create_block();
    func.blocks[new_bb.index()].cold = true;
    func.blocks[new_bb.index()].region = func.blocks[old_bb.index()].region;

    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    val_map.insert(old_val, new_val);
    let orig_iids: Vec<InstId> = func.block_insts(old_bb).collect();

    for orig_iid in orig_iids {
        let orig = func.insts[orig_iid.index()];
        let orig_ops: Vec<u32> = func.inst_raw_operands(&orig).to_vec();
        let mut new_ops = orig_ops.clone();

        // Remap value operands according to instruction opcode.
        match orig.op {
            Opcode::Invoke => {
                for w in new_ops.iter_mut().skip(2) {
                    if let Some(&mapped) = val_map.get(&ValueId::new(*w)) {
                        *w = mapped.raw();
                    }
                }
            }
            Opcode::Call | Opcode::TailCall => {
                for w in &mut new_ops {
                    if let Some(&mapped) = val_map.get(&ValueId::new(*w)) {
                        *w = mapped.raw();
                    }
                }
            }
            Opcode::AddrOfGlobal
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::Unreachable
            | Opcode::Trap => {}
            _ => {
                for w in &mut new_ops {
                    if let Some(&mapped) = val_map.get(&ValueId::new(*w)) {
                        *w = mapped.raw();
                    }
                }
            }
        }

        let new_aux = if matches!(orig.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
            if let Some(cd) = func.aux_calls.get(orig.aux as usize).cloned() {
                let idx = func.aux_calls.len() as u16;
                func.aux_calls.push(cd);
                idx
            } else {
                orig.aux
            }
        } else {
            orig.aux
        };

        let new_res = if orig.result.is_valid() {
            let meta = *func.value_meta(orig.result).unwrap();
            let iid_idx = func.insts.len() as u32;
            let r = func.alloc_value(iid_idx, meta.ty, meta.flags);
            val_map.insert(orig.result, r);
            r
        } else {
            ValueId::INVALID
        };
        let (ops_start, ops_len) = func.push_operands(&new_ops);
        func.append_inst(
            new_bb,
            Inst {
                op: orig.op,
                flags: orig.flags,
                aux: new_aux,
                ops_start,
                ops_len,
                result: new_res,
            },
        );

        // If this is an `Invoke`, duplicate any phi incoming entries for `old_bb` in the unwind target.
        if orig.op == Opcode::Invoke && new_ops.len() >= 2 {
            let unwind_bb = BlockId::new(new_ops[1]);
            let phi_iids: Vec<InstId> = func
                .block_insts(unwind_bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for piid in phi_iids {
                if let Some((_, inc_v)) = func
                    .phi_incomings(&func.insts[piid.index()])
                    .into_iter()
                    .find(|&(p, _)| p == old_bb)
                {
                    let mut b = FunctionBuilder::new(func);
                    b.add_phi_incoming(piid, new_bb, inc_v);
                }
            }
        }
    }
    new_bb
}
