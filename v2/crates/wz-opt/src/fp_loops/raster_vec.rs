//! 4-wide AVX2 `V256_I64` affine 3-edge sign-test vectorization with bulk 32-byte interior
//! stores and `tzcnt`+`blsr` boundary draining (`x86-64-v3`).
//!
//! Targets triangle-rasterization inner scanline loops of the form:
//! ```text
//! for x in x0..x1 {
//!     if (e0 | e1 | e2) >= 0 || (e0 <= 0 && e1 <= 0 && e2 <= 0) {
//!         buf[row_base + x] = fill_val; // with bounds check `ult(row_base + x, len)`
//!     }
//!     e0 -= de0; e1 -= de1; e2 -= de2;
//! }
//! ```
//! A preheader guard proves `[row_base + x0 .. row_base + x1)` is strictly inside `[0..len)`
//! without wraparound (falling back to the original checked scalar loop otherwise). Inside the
//! 4-wide AVX2 loop, `miss = movemask((e0 | e1 | e2) & (sgt(e0, 0) | sgt(e1, 0) | sgt(e2, 0)))`:
//! - `miss == 0xF` -> skip all 4 pixels in one step.
//! - `miss == 0x0` -> single 32-byte vector store for 4 interior pixels.
//! - `0 < miss < 0xF` -> `ctz`+`blsr` drain storing only matching boundary pixels.
//!
//! Trailing `0..=3` pixels execute in the original scalar loop.

use super::*;
use crate::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use Opcode::*;
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const I32: TypeId = TypeId::I32;
const V256: TypeId = TypeId::V256_I64;

fn wrap_only(fl: InstFlags) -> bool {
    (fl.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw())) == 0
}

fn bin_wrap(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op || !wrap_only(i.flags) {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn is_zero_i64(f: &Function, v: ValueId) -> bool {
    const_int_of(f, v) == Some((0, 64))
}

fn is_outside(f: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM) || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
}

#[derive(Clone, Copy)]
struct EdgePhi {
    phi_id: InstId,
    val: ValueId,
    init: ValueId,
    step: ValueId,
    is_sub: bool,
}

struct RasterPlan {
    pre: BlockId,
    head: BlockId,
    exit: BlockId,
    x_phi_id: InstId,
    x_init: ValueId,
    x_end: ValueId,
    edges: [EdgePhi; 3],
    row_base: ValueId,
    arr_base: ValueId,
    arr_len: ValueId,
    fill_val: ValueId,
}

/// Collects the 3 operands of `or(or(a, b), c)` or `or(a, or(b, c))`.
fn match_or3(f: &Function, v: ValueId) -> Option<[ValueId; 3]> {
    let (a, b) = bin_wrap(f, v, Or)?;
    if let Some((a0, a1)) = bin_wrap(f, a, Or) {
        return Some([a0, a1, b]);
    }
    if let Some((b0, b1)) = bin_wrap(f, b, Or) {
        return Some([a, b0, b1]);
    }
    None
}

fn match_sle_zero(f: &Function, v: ValueId) -> Option<ValueId> {
    let i = def(f, v)?;
    if i.op != ICmp {
        return None;
    }
    let &[l_raw, r_raw] = f.inst_raw_operands(&i) else {
        return None;
    };
    let (l, r) = (ValueId::new(l_raw), ValueId::new(r_raw));
    match ICmpPred::from_u16(i.aux)? {
        ICmpPred::Sle if is_zero_i64(f, r) => Some(l),
        ICmpPred::Sge if is_zero_i64(f, l) => Some(r),
        _ => None,
    }
}

fn match_sge_zero(f: &Function, v: ValueId) -> Option<ValueId> {
    let i = def(f, v)?;
    if i.op != ICmp {
        return None;
    }
    let &[l_raw, r_raw] = f.inst_raw_operands(&i) else {
        return None;
    };
    let (l, r) = (ValueId::new(l_raw), ValueId::new(r_raw));
    match ICmpPred::from_u16(i.aux)? {
        ICmpPred::Sge if is_zero_i64(f, r) => Some(l),
        ICmpPred::Sle if is_zero_i64(f, l) => Some(r),
        _ => None,
    }
}

fn analyze_loop(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<RasterPlan> {
    if !lp.children.is_empty()
        || lp.blocks.len() != 6
        || lp.latches.len() != 1
        || f.blocks[lp.header.index()].cold
        || lp.blocks.iter().any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let head = lp.header;
    let latch = lp.latches[0];
    let outside_preds: Vec<BlockId> = g
        .preds(head)
        .iter()
        .copied()
        .filter(|p| !lp.blocks.contains(p))
        .collect();
    if outside_preds.len() != 1 {
        return None;
    }
    let pre = outside_preds[0];
    if g.preds(head).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || !matches!(f.insts[f.blocks[pre.index()].last_inst.index()].op, Jump | Branch)
    {
        return None;
    }
    let pre_term = f.insts[f.blocks[pre.index()].last_inst.index()];
    if pre_term.op == Branch {
        let pops = f.inst_raw_operands(&pre_term);
        if pops.len() != 3 || (pops[1] == head.raw()) == (pops[2] == head.raw()) {
            return None;
        }
    }

    // Latch: `x_next = x + 1`, `icmp.slt x_next, x_end`, `br head, exit`, and edge updates.
    let l_term = f.insts[f.blocks[latch.index()].last_inst.index()];
    if l_term.op != Branch {
        return None;
    }
    let &[lc_raw, lt_raw, le_raw] = f.inst_raw_operands(&l_term) else {
        return None;
    };
    if BlockId::new(lt_raw) != head {
        return None;
    }
    let exit = BlockId::new(le_raw);
    if lp.blocks.contains(&exit)
        || f.block_insts(exit)
            .next()
            .is_some_and(|id| f.insts[id.index()].op == Phi)
    {
        return None;
    }
    let l_cmp = def(f, ValueId::new(lc_raw))?;
    if l_cmp.op != ICmp || l_cmp.aux != ICmpPred::Slt as u16 {
        return None;
    }
    let &[ll_raw, lr_raw] = f.inst_raw_operands(&l_cmp) else {
        return None;
    };
    let x_next = ValueId::new(ll_raw);
    let x_end = ValueId::new(lr_raw);
    if !is_outside(f, lp, x_end) || f.value_type(x_end) != Some(I) {
        return None;
    }
    let (xa, xb) = bin_wrap(f, x_next, Add)?;
    let x_val = if const_int_of(f, xb) == Some((1, 64)) {
        xa
    } else if const_int_of(f, xa) == Some((1, 64)) {
        xb
    } else {
        return None;
    };

    // Header must have exactly 4 i64 Phis: `x` and 3 affine edges `e0, e1, e2`.
    let phis: Vec<InstId> = f
        .block_insts(head)
        .take_while(|id| f.insts[id.index()].op == Phi)
        .collect();
    if phis.len() != 4 {
        return None;
    }
    let mut x_phi = None;
    let mut edges = Vec::with_capacity(3);
    for pid in phis {
        let p = f.insts[pid.index()];
        if f.value_type(p.result) != Some(I) {
            return None;
        }
        let init = incoming(f, p, pre)?;
        let back = incoming(f, p, latch)?;
        if p.result == x_val {
            if back != x_next {
                return None;
            }
            x_phi = Some((pid, init));
        } else {
            let binst = def(f, back)?;
            if !wrap_only(binst.flags) {
                return None;
            }
            let &[ba_raw, bb_raw] = f.inst_raw_operands(&binst) else {
                return None;
            };
            let (ba, bb) = (ValueId::new(ba_raw), ValueId::new(bb_raw));
            let (step, is_sub) = match binst.op {
                Sub if ba == p.result && is_outside(f, lp, bb) => (bb, true),
                Add if ba == p.result && is_outside(f, lp, bb) => (bb, false),
                Add if bb == p.result && is_outside(f, lp, ba) => (ba, false),
                _ => return None,
            };
            edges.push(EdgePhi {
                phi_id: pid,
                val: p.result,
                init,
                step,
                is_sub,
            });
        }
    }
    let (x_phi_id, x_init) = x_phi?;
    let [e0, e1, e2]: [EdgePhi; 3] = edges.try_into().ok()?;
    let edge_set = [e0.val, e1.val, e2.val];

    // Header terminator: `icmp.sge (e0 | e1 | e2), 0` -> `br hit_chk_bb, neg_chk1_bb`.
    let h_term = f.insts[f.blocks[head.index()].last_inst.index()];
    if h_term.op != Branch {
        return None;
    }
    let &[hc_raw, hit_chk_raw, neg1_raw] = f.inst_raw_operands(&h_term) else {
        return None;
    };
    let or_root = match_sge_zero(f, ValueId::new(hc_raw))?;
    let or3 = match_or3(f, or_root)?;
    if !edge_set.iter().all(|e| or3.contains(e)) {
        return None;
    }
    let hit_chk_bb = BlockId::new(hit_chk_raw);
    let neg1_bb = BlockId::new(neg1_raw);
    if !lp.blocks.contains(&hit_chk_bb) || !lp.blocks.contains(&neg1_bb) {
        return None;
    }

    // `neg1_bb`: `icmp.sle e_a, 0` -> `br neg2_bb, latch`.
    let n1_term = f.insts[f.blocks[neg1_bb.index()].last_inst.index()];
    if n1_term.op != Branch {
        return None;
    }
    let &[n1c, n1t, n1f] = f.inst_raw_operands(&n1_term) else {
        return None;
    };
    if BlockId::new(n1f) != latch {
        return None;
    }
    let neg_e0 = match_sle_zero(f, ValueId::new(n1c))?;
    let neg2_bb = BlockId::new(n1t);
    if !lp.blocks.contains(&neg2_bb) {
        return None;
    }

    // `neg2_bb`: `and(icmp.sle e_b, 0, icmp.sle e_c, 0)` -> `br hit_chk_bb, latch`.
    let n2_term = f.insts[f.blocks[neg2_bb.index()].last_inst.index()];
    if n2_term.op != Branch {
        return None;
    }
    let &[n2c, n2t, n2f] = f.inst_raw_operands(&n2_term) else {
        return None;
    };
    if BlockId::new(n2t) != hit_chk_bb || BlockId::new(n2f) != latch {
        return None;
    }
    let (n2a, n2b) = bin_wrap(f, ValueId::new(n2c), And)?;
    let neg_e1 = match_sle_zero(f, n2a)?;
    let neg_e2 = match_sle_zero(f, n2b)?;
    let neg_edges = [neg_e0, neg_e1, neg_e2];
    if !edge_set.iter().all(|e| neg_edges.contains(e)) {
        return None;
    }

    // `hit_chk_bb`: `idx = add(x, row_base); ok = icmp.ult(idx, arr_len); br ok, store_bb, panic_bb`.
    let hc_term = f.insts[f.blocks[hit_chk_bb.index()].last_inst.index()];
    if hc_term.op != Branch {
        return None;
    }
    let &[hcc, store_raw, panic_raw] = f.inst_raw_operands(&hc_term) else {
        return None;
    };
    let store_bb = BlockId::new(store_raw);
    let panic_bb = BlockId::new(panic_raw);
    if !lp.blocks.contains(&store_bb) || lp.blocks.contains(&panic_bb) {
        return None;
    }
    let hc_cmp = def(f, ValueId::new(hcc))?;
    if hc_cmp.op != ICmp || hc_cmp.aux != ICmpPred::Ult as u16 {
        return None;
    }
    let &[idx_raw, len_raw] = f.inst_raw_operands(&hc_cmp) else {
        return None;
    };
    let idx_v = ValueId::new(idx_raw);
    let arr_len = ValueId::new(len_raw);
    if !is_outside(f, lp, arr_len) || f.value_type(arr_len) != Some(I) {
        return None;
    }
    let (ia, ib) = bin_wrap(f, idx_v, Add)?;
    let row_base = if ia == x_val && is_outside(f, lp, ib) {
        ib
    } else if ib == x_val && is_outside(f, lp, ia) {
        ia
    } else {
        return None;
    };

    // `store_bb`: `shl idx, 3; ptr_offset arr_base, off; store ptr, fill_val; jmp latch`.
    let st_term = f.insts[f.blocks[store_bb.index()].last_inst.index()];
    if st_term.op != Jump || BlockId::new(f.inst_raw_operands(&st_term)[0]) != latch {
        return None;
    }
    let mut store_id = None;
    for &bb in &lp.blocks {
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            match inst.op {
                Store => {
                    if bb != store_bb || inst.flags != InstFlags::NONE || store_id.is_some() {
                        return None;
                    }
                    store_id = Some(iid);
                }
                Load | Call | IndirectCall | TailCall | Invoke | AtomicLoad | AtomicStore
                | AtomicRmw | AtomicCmpXchg | Fence | InlineAsm | InlineAsmBr | Trap => {
                    return None;
                }
                _ => {}
            }
        }
    }
    let st_inst = f.insts[store_id?.index()];
    let st_ops = f.inst_raw_operands(&st_inst);
    if st_ops.len() < 2 {
        return None;
    }
    let fill_val = ValueId::new(st_ops[1]);
    if !is_outside(f, lp, fill_val) || f.value_type(fill_val) != Some(I) {
        return None;
    }
    let (arr_base, byte_off) = binary_args(f, ValueId::new(st_ops[0]), PtrOffset)?;
    if !is_outside(f, lp, arr_base) {
        return None;
    }
    let (sh_v, sh_c) = bin_wrap(f, byte_off, Shl)?;
    if sh_v != idx_v || const_int_of(f, sh_c) != Some((3, 64)) {
        return None;
    }

    // Verify no loop-defined value escapes outside the loop (except cold panic exit).
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || bb == panic_bb || f.blocks[bi].cold {
            continue;
        }
        for iid in f.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(f, &f.insts[iid.index()], |v| {
                if let Some(m) = f.value_meta(v)
                    && !m.flags.contains(ValueFlags::IS_PARAM)
                    && loop_set.contains(&f.inst_links[m.def as usize].block)
                {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    Some(RasterPlan {
        pre,
        head,
        exit,
        x_phi_id,
        x_init,
        x_end,
        edges: [e0, e1, e2],
        row_base,
        arr_base,
        arr_len,
        fill_val,
    })
}

fn build_edge_init(b: &mut FunctionBuilder<'_>, init: ValueId, step: ValueId, is_sub: bool) -> (ValueId, ValueId) {
    let e1 = if is_sub { b.sub(init, step) } else { b.add(init, step) };
    let e2 = if is_sub { b.sub(e1, step) } else { b.add(e1, step) };
    let e3 = if is_sub { b.sub(e2, step) } else { b.add(e2, step) };
    let c2 = b.const_int(I, 2);
    let step4 = b.binop(Shl, InstFlags::NONE, step, c2);
    let vstep4 = b.vec_splat(step4, V256);
    let z = b.const_zero(V256);
    let v0 = b.vec_insert_lane(z, 0, init);
    let v1 = b.vec_insert_lane(v0, 1, e1);
    let v2 = b.vec_insert_lane(v1, 2, e2);
    let v3 = b.vec_insert_lane(v2, 3, e3);
    (v3, vstep4)
}

fn transform(f: &mut Function, plan: RasterPlan) {
    let mut b = FunctionBuilder::new(f);
    let vec_guard = b.create_block();
    let vec_pre = b.create_block();
    let vec_hdr = b.create_block();
    let vec_chk_all_hit = b.create_block();
    let vec_all_hit = b.create_block();
    let vec_partial_pre = b.create_block();
    let vec_partial_drain = b.create_block();
    let vec_latch = b.create_block();
    let vec_tail_chk = b.create_block();
    let vec_tail_bridge = b.create_block();

    // Guard: prove `count >= 4`, `count < len`, `count <= 1<<60`, and
    // `start_idx <= last_idx < len` (unsigned) so every `row_base + x` in `x_init..x_end`
    // is in-bounds without wraparound.
    b.switch_to_block(vec_guard);
    let c1 = b.const_int(I, 1);
    let c3 = b.const_int(I, 3);
    let c4 = b.const_int(I, 4);
    let c_max_cnt = b.const_int(I, 1u128 << 60);
    let count = b.sub(plan.x_end, plan.x_init);
    let ge4 = b.icmp(ICmpPred::Uge, count, c4);
    let cnt_small = b.icmp(ICmpPred::Ule, count, c_max_cnt);
    let cnt_lt_len = b.icmp(ICmpPred::Ule, count, plan.arr_len);
    let start_idx = b.add(plan.x_init, plan.row_base);
    let x_last = b.sub(plan.x_end, c1);
    let last_idx = b.add(x_last, plan.row_base);
    let ok0 = b.icmp(ICmpPred::Ult, start_idx, plan.arr_len);
    let ok1 = b.icmp(ICmpPred::Ult, last_idx, plan.arr_len);
    let ok2 = b.icmp(ICmpPred::Ule, start_idx, last_idx);
    let g0 = b.binop(And, InstFlags::NONE, ge4, cnt_small);
    let g1 = b.binop(And, InstFlags::NONE, g0, cnt_lt_len);
    let g2 = b.binop(And, InstFlags::NONE, g1, ok0);
    let g3 = b.binop(And, InstFlags::NONE, g2, ok1);
    let guard_ok = b.binop(And, InstFlags::NONE, g3, ok2);
    b.branch(guard_ok, vec_pre, plan.head);

    // Vector preheader: build initial 4-lane edge vectors, step4 splats, row pointer, fill vector.
    b.switch_to_block(vec_pre);
    let (ve0_init, vstep0) = build_edge_init(&mut b, plan.edges[0].init, plan.edges[0].step, plan.edges[0].is_sub);
    let (ve1_init, vstep1) = build_edge_init(&mut b, plan.edges[1].init, plan.edges[1].step, plan.edges[1].is_sub);
    let (ve2_init, vstep2) = build_edge_init(&mut b, plan.edges[2].init, plan.edges[2].step, plan.edges[2].is_sub);
    let vzero = b.const_zero(V256);
    let vfill = b.vec_splat(plan.fill_val, V256);
    let row_bytes = b.binop(Shl, InstFlags::NONE, plan.row_base, c3);
    let row_ptr = b.ptr_offset(plan.arr_base, row_bytes);
    let x_limit = b.sub(plan.x_end, c3);
    let c0_32 = b.const_int(I32, 0);
    let c1_32 = b.const_int(I32, 1);
    let c15_32 = b.const_int(I32, 15);
    b.jump(vec_hdr);

    // Vector header: 4-wide edge sign test -> 4-bit `miss_m` (`1` = outside, `0` = inside).
    b.switch_to_block(vec_hdr);
    let (ve0_phi, ve0) = b.phi(V256, &[(vec_pre, ve0_init)]);
    let (ve1_phi, ve1) = b.phi(V256, &[(vec_pre, ve1_init)]);
    let (ve2_phi, ve2) = b.phi(V256, &[(vec_pre, ve2_init)]);
    let (vx_phi, vx) = b.phi(I, &[(vec_pre, plan.x_init)]);

    let or01 = b.binop(Or, InstFlags::NONE, ve0, ve1);
    let any_neg = b.binop(Or, InstFlags::NONE, or01, ve2);
    let gt0 = b.icmp(ICmpPred::Sgt, ve0, vzero);
    let gt1 = b.icmp(ICmpPred::Sgt, ve1, vzero);
    let gt2 = b.icmp(ICmpPred::Sgt, ve2, vzero);
    let gt01 = b.binop(Or, InstFlags::NONE, gt0, gt1);
    let any_pos = b.binop(Or, InstFlags::NONE, gt01, gt2);
    let miss_v = b.binop(And, InstFlags::NONE, any_neg, any_pos);
    let miss_m = b.vec_movemask(miss_v, I32);
    let all_miss = b.icmp(ICmpPred::Eq, miss_m, c15_32);
    b.branch(all_miss, vec_latch, vec_chk_all_hit);

    // Distinguish full interior (`miss_m == 0`) from boundary (`0 < miss_m < 15`).
    b.switch_to_block(vec_chk_all_hit);
    let all_hit = b.icmp(ICmpPred::Eq, miss_m, c0_32);
    b.branch(all_hit, vec_all_hit, vec_partial_pre);

    // Full interior: single 32-byte vector store for all 4 pixels.
    b.switch_to_block(vec_all_hit);
    let x_bytes = b.binop(Shl, InstFlags::NONE, vx, c3);
    let p_vec = b.ptr_offset(row_ptr, x_bytes);
    b.store(p_vec, vfill, 8);
    b.jump(vec_latch);

    // Boundary edge: drain matching lanes via `ctz` + `blsr`.
    b.switch_to_block(vec_partial_pre);
    let hit_m = b.binop(Xor, InstFlags::NONE, miss_m, c15_32);
    b.jump(vec_partial_drain);

    b.switch_to_block(vec_partial_drain);
    let (rem_phi, rem) = b.phi(I32, &[(vec_partial_pre, hit_m)]);
    let lane32 = b.unop(Ctz, InstFlags::NONE, rem);
    let lane64 = b.cast(ZExt, lane32, I);
    let px = b.add(vx, lane64);
    let px_bytes = b.binop(Shl, InstFlags::NONE, px, c3);
    let pp = b.ptr_offset(row_ptr, px_bytes);
    b.store(pp, plan.fill_val, 8);
    let rem_m1 = b.sub(rem, c1_32);
    let rem_next = b.binop(And, InstFlags::NONE, rem, rem_m1);
    b.add_phi_incoming(rem_phi, vec_partial_drain, rem_next);
    let rem_more = b.icmp(ICmpPred::Ne, rem_next, c0_32);
    b.branch(rem_more, vec_partial_drain, vec_latch);

    // Vector latch: step all 3 edge vectors and `vx` by 4.
    b.switch_to_block(vec_latch);
    let ve0_n = if plan.edges[0].is_sub { b.sub(ve0, vstep0) } else { b.add(ve0, vstep0) };
    let ve1_n = if plan.edges[1].is_sub { b.sub(ve1, vstep1) } else { b.add(ve1, vstep1) };
    let ve2_n = if plan.edges[2].is_sub { b.sub(ve2, vstep2) } else { b.add(ve2, vstep2) };
    let vx_n = b.add(vx, c4);
    b.add_phi_incoming(ve0_phi, vec_latch, ve0_n);
    b.add_phi_incoming(ve1_phi, vec_latch, ve1_n);
    b.add_phi_incoming(ve2_phi, vec_latch, ve2_n);
    b.add_phi_incoming(vx_phi, vec_latch, vx_n);
    let more4 = b.icmp(ICmpPred::Slt, vx_n, x_limit);
    b.branch(more4, vec_hdr, vec_tail_chk);

    // Tail check: skip scalar loop if 0 remainder pixels, else bridge lane 0 into scalar header.
    b.switch_to_block(vec_tail_chk);
    let has_tail = b.icmp(ICmpPred::Slt, vx_n, plan.x_end);
    b.branch(has_tail, vec_tail_bridge, plan.exit);

    b.switch_to_block(vec_tail_bridge);
    let rem_e0 = b.vec_extract_lane(ve0_n, 0);
    let rem_e1 = b.vec_extract_lane(ve1_n, 0);
    let rem_e2 = b.vec_extract_lane(ve2_n, 0);
    b.jump(plan.head);

    // Wire `pre -> vec_guard` and update scalar `head` Phis (`pre` -> `vec_guard` + `vec_tail_bridge`).
    replace_terminator_target(f, plan.pre, plan.head, vec_guard);
    let phi_updates = [
        (plan.x_phi_id, vx_n),
        (plan.edges[0].phi_id, rem_e0),
        (plan.edges[1].phi_id, rem_e1),
        (plan.edges[2].phi_id, rem_e2),
    ];
    for (pid, tail_val) in phi_updates {
        let mut ops = f.inst_raw_operands(&f.insts[pid.index()]).to_vec();
        for pair in ops.as_chunks_mut::<2>().0 {
            if pair[0] == plan.pre.raw() {
                pair[0] = vec_guard.raw();
            }
        }
        ops.push(vec_tail_bridge.raw());
        ops.push(tail_val.raw());
        let (ops_start, ops_len) = f.push_operands(&ops);
        f.insts[pid.index()].ops_start = ops_start;
        f.insts[pid.index()].ops_len = ops_len;
    }
}

/// Fast check used by `MultiversionX86PostFpPass` to decide whether `f` contains an affine
/// 3-edge rasterization loop that benefits from `x86-64-v3` AVX2 vectorization.
pub(crate) fn has_candidate(f: &Function) -> bool {
    if f.blocks.len() < 8 || !f.insts.iter().any(|i| i.op == Or) || !f.insts.iter().any(|i| i.op == Store) {
        return false;
    }
    let mut cache = FunctionAnalysisCache::new();
    let cfg = cache.cfg(f).clone();
    let loops = cache.loop_forest(f).clone();
    loops.loops.iter().any(|lp| analyze_loop(f, &cfg, lp).is_some())
}

pub(crate) fn run(f: &mut Function) -> bool {
    if f.blocks.len() < 8 || !f.insts.iter().any(|i| i.op == Or) || !f.insts.iter().any(|i| i.op == Store) {
        return false;
    }
    let mut changed = false;
    loop {
        let mut cache = FunctionAnalysisCache::new();
        let cfg = cache.cfg(f).clone();
        let loops = cache.loop_forest(f).clone();
        let plan = loops.loops.iter().find_map(|lp| analyze_loop(f, &cfg, lp));
        let Some(plan) = plan else {
            break;
        };
        transform(f, plan);
        f.recompute_cfg();
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn raster_vec_4x_bit_exact_both_orientations() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "raster_row",
            vec![I, I, I, I, I, I, I, I],
            vec![I],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (e0_i, e1_i, e2_i, de0, de1, de2, x0, x1) = (
                fb.param(0), fb.param(1), fb.param(2), fb.param(3),
                fb.param(4), fb.param(5), fb.param(6), fb.param(7),
            );
            let slot = fb.create_slot(32 * 8, 8);
            let entry = fb.create_block();
            let zero_lp = fb.create_block();
            let pre = fb.create_block();
            let head = fb.create_block();
            let neg1 = fb.create_block();
            let neg2 = fb.create_block();
            let hit_chk = fb.create_block();
            let store_bb = fb.create_block();
            let latch = fb.create_block();
            let panic_bb = fb.create_block();
            let exit = fb.create_block();
            let sum_lp = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(slot);
            let c0 = fb.const_int(I, 0);
            let c1 = fb.const_int(I, 1);
            let c3 = fb.const_int(I, 3);
            let c32 = fb.const_int(I, 32);
            let c_row = fb.const_int(I, 4);
            let c_fill = fb.const_int(I, 77);
            fb.jump(zero_lp);

            fb.switch_to_block(zero_lp);
            let (zi_id, zi) = fb.phi(I, &[(entry, c0)]);
            let zoff = fb.binop(Shl, InstFlags::NONE, zi, c3);
            let zp = fb.ptr_offset(base, zoff);
            fb.store(zp, c0, 8);
            let zn = fb.add(zi, c1);
            fb.add_phi_incoming(zi_id, zero_lp, zn);
            let zm = fb.icmp(ICmpPred::Slt, zn, c32);
            fb.branch(zm, zero_lp, pre);

            fb.switch_to_block(pre);
            let ok_init = fb.icmp(ICmpPred::Slt, x0, x1);
            fb.branch(ok_init, head, exit);

            fb.switch_to_block(head);
            let (e0_id, e0) = fb.phi(I, &[(pre, e0_i)]);
            let (e1_id, e1) = fb.phi(I, &[(pre, e1_i)]);
            let (e2_id, e2) = fb.phi(I, &[(pre, e2_i)]);
            let (x_id, x) = fb.phi(I, &[(pre, x0)]);
            let o1 = fb.binop(Or, InstFlags::NONE, e0, e1);
            let o2 = fb.binop(Or, InstFlags::NONE, o1, e2);
            let ge0 = fb.icmp(ICmpPred::Sge, o2, c0);
            fb.branch(ge0, hit_chk, neg1);

            fb.switch_to_block(neg1);
            let le0 = fb.icmp(ICmpPred::Sle, e0, c0);
            fb.branch(le0, neg2, latch);

            fb.switch_to_block(neg2);
            let le1 = fb.icmp(ICmpPred::Sle, e1, c0);
            let le2 = fb.icmp(ICmpPred::Sle, e2, c0);
            let both = fb.binop(And, InstFlags::NONE, le1, le2);
            fb.branch(both, hit_chk, latch);

            fb.switch_to_block(hit_chk);
            let idx = fb.add(x, c_row);
            let inb = fb.icmp(ICmpPred::Ult, idx, c32);
            fb.branch(inb, store_bb, panic_bb);

            fb.switch_to_block(store_bb);
            let off = fb.binop(Shl, InstFlags::NONE, idx, c3);
            let p = fb.ptr_offset(base, off);
            fb.store(p, c_fill, 8);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let e0n = fb.sub(e0, de0);
            let e1n = fb.sub(e1, de1);
            let e2n = fb.sub(e2, de2);
            let xn = fb.add(x, c1);
            fb.add_phi_incoming(e0_id, latch, e0n);
            fb.add_phi_incoming(e1_id, latch, e1n);
            fb.add_phi_incoming(e2_id, latch, e2n);
            fb.add_phi_incoming(x_id, latch, xn);
            let more = fb.icmp(ICmpPred::Slt, xn, x1);
            fb.branch(more, head, exit);

            fb.switch_to_block(panic_bb);
            fb.unreachable();

            fb.switch_to_block(exit);
            fb.jump(sum_lp);

            fb.switch_to_block(sum_lp);
            let (si_id, si) = fb.phi(I, &[(exit, c0)]);
            let (h_id, h) = fb.phi(I, &[(exit, c0)]);
            let soff = fb.binop(Shl, InstFlags::NONE, si, c3);
            let sp = fb.ptr_offset(base, soff);
            let sv = fb.load(sp, I, 8);
            let h1 = fb.add(h, sv);
            let h2 = fb.add(h1, h1);
            let sn = fb.add(si, c1);
            fb.add_phi_incoming(si_id, sum_lp, sn);
            fb.add_phi_incoming(h_id, sum_lp, h2);
            let sm = fb.icmp(ICmpPred::Slt, sn, c32);
            fb.branch(sm, sum_lp, done);

            fb.switch_to_block(done);
            fb.ret(&[h2]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        assert!(has_candidate(&after.functions[0]));
        assert!(run(&mut after.functions[0]));
        verify_module(&after).unwrap();
        let cases: &[[i64; 8]] = &[
            [-3, 12, 5, -1, 1, 0, 1, 20],
            [3, -12, -5, 1, -1, 0, 2, 19],
            [-5, 5, 5, 0, 0, 0, 0, 16],
            [2, 2, 2, 0, 0, 0, 0, 12],
        ];
        for a in cases {
            let args: Vec<_> = a.iter().map(|&v| InterpValue::i64(v)).collect();
            diff_check_module(&before, &after, fid, &args, InterpConfig::default()).unwrap();
        }
    }
}
