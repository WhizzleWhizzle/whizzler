//! Branchless 4-wide AVX2 `V256_I64` vectorization for two-sided conditional band-update
//! array loops (`x86-64-v3`).
//!
//! Targets counted `i64` loops of the form:
//! ```text
//! for k in k0..limit {
//!     let gap = k + off;
//!     if val >= anchor[k] + gap && pos[k] > lo_bound {
//!         pos[k] = pos[k] +/- p1;
//!         cash[k] = cash[k] +/- c1; // optional 3rd array
//!         anchor[k] = val;
//!     } else if val <= anchor[k] - gap && pos[k] < hi_bound {
//!         pos[k] = pos[k] +/- p2;
//!         cash[k] = cash[k] +/- c2;
//!         anchor[k] = val;
//!     }
//! }
//! ```
//! Evaluates 4 elements simultaneously with zero inner-loop branches using `vpaddq`/`vpsubq`,
//! `vpcmpgtq`, and `vpblendvb` (`VecSelect`), guarded by a preheader pairwise non-overlap check
//! (`|base_i - base_j| >= 32`) across the updated arrays. Trailing `0..=3` elements execute in
//! the original scalar loop.

use super::*;
use crate::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use Opcode::*;
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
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

fn is_outside(f: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM) || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
}

fn follow_empty_jumps(f: &Function, mut bb: BlockId) -> BlockId {
    for _ in 0..4 {
        let b = &f.blocks[bb.index()];
        if b.first_inst != b.last_inst || !b.last_inst.is_valid() {
            break;
        }
        let term = f.insts[b.last_inst.index()];
        if term.op != Jump {
            break;
        }
        bb = BlockId::new(f.inst_raw_operands(&term)[0]);
    }
    bb
}

#[derive(Clone, Copy)]
struct UpdateOp {
    is_sub: bool,
    delta: ValueId,
}

#[derive(Clone, Copy)]
struct ArmInfo {
    guard_pred: ICmpPred, // normalized with `pos_load` on LHS (`Sgt` or `Slt`)
    guard_bound: ValueId,
    pos_op: UpdateOp,
    cash_update: Option<(ValueId, UpdateOp)>, // (cash_base, op)
}

struct GridVecPlan {
    pre: BlockId,
    head: BlockId,
    exit: BlockId,
    iv_phi_id: InstId,
    iv_init: ValueId,
    limit: ValueId,
    arr_base: ValueId,
    pos_base: ValueId,
    cash_base: Option<ValueId>,
    val: ValueId,
    gap_off: Option<ValueId>,
    arm1: ArmInfo,
    arm2: ArmInfo,
}

/// Parses a `pos` guard block + body block:
/// `guard_bb`: `p = load(pos_base + byte_off); cond = icmp(p, bound); br cond, body_bb, fail_bb`
/// `body_bb`: `store(pos_base + byte_off, p +/- p_delta); [optional cash RMW]; store(arr_ptr, val); jmp latch`
#[allow(clippy::too_many_arguments)]
fn parse_arm(
    f: &Function,
    lp: &LoopInfo,
    guard_bb: BlockId,
    expected_fail: BlockId,
    latch: BlockId,
    byte_off: ValueId,
    arr_base: ValueId,
    val: ValueId,
) -> Option<(ValueId, ArmInfo)> {
    if !lp.blocks.contains(&guard_bb) {
        return None;
    }
    let g_term = f.insts[f.blocks[guard_bb.index()].last_inst.index()];
    if g_term.op != Branch {
        return None;
    }
    let &[gc_raw, gt_raw, gf_raw] = f.inst_raw_operands(&g_term) else {
        return None;
    };
    if follow_empty_jumps(f, BlockId::new(gf_raw)) != expected_fail {
        return None;
    }
    let body_bb = BlockId::new(gt_raw);
    if !lp.blocks.contains(&body_bb) || body_bb == guard_bb || body_bb == latch {
        return None;
    }
    let g_cmp = def(f, ValueId::new(gc_raw))?;
    if g_cmp.op != ICmp {
        return None;
    }
    let &[gl_raw, gr_raw] = f.inst_raw_operands(&g_cmp) else {
        return None;
    };
    let (gl, gr) = (ValueId::new(gl_raw), ValueId::new(gr_raw));
    let pred = ICmpPred::from_u16(g_cmp.aux)?;
    let match_pos_load = |v: ValueId| -> Option<(ValueId, ValueId)> {
        let li = def(f, v)?;
        if li.op != Load || li.flags != InstFlags::NONE || f.value_type(v) != Some(I) {
            return None;
        }
        let ptr = ValueId::new(f.inst_raw_operands(&li)[0]);
        let (base, off) = binary_args(f, ptr, PtrOffset)?;
        (off == byte_off && is_outside(f, lp, base) && base != arr_base).then_some((base, ptr))
    };
    let (pos_base, pos_ptr, pos_val, guard_pred, guard_bound) =
        if let Some((pb, pp)) = match_pos_load(gl)
            && is_outside(f, lp, gr)
        {
            (pb, pp, gl, pred, gr)
        } else if let Some((pb, pp)) = match_pos_load(gr)
            && is_outside(f, lp, gl)
        {
            (pb, pp, gr, swap_pred(pred), gl)
        } else {
            return None;
        };
    if !matches!(guard_pred, ICmpPred::Sgt | ICmpPred::Sge | ICmpPred::Slt | ICmpPred::Sle) {
        return None;
    }
    // Check `guard_bb` has no stores or calls.
    for iid in f.block_insts(guard_bb) {
        if matches!(
            f.insts[iid.index()].op,
            Store | Call | IndirectCall | TailCall | Invoke | AtomicStore | AtomicRmw
        ) {
            return None;
        }
    }

    // Parse `body_bb`: must end in `jmp` reaching `latch`, containing stores to `pos`, `arr`,
    // and optionally one `cash` RMW.
    let b_term = f.insts[f.blocks[body_bb.index()].last_inst.index()];
    if b_term.op != Jump || follow_empty_jumps(f, BlockId::new(f.inst_raw_operands(&b_term)[0])) != latch
    {
        return None;
    }
    let mut pos_op = None;
    let mut cash_update = None;
    let mut saw_arr_store = false;
    for iid in f.block_insts(body_bb) {
        let inst = f.insts[iid.index()];
        match inst.op {
            Store => {
                if inst.flags != InstFlags::NONE {
                    return None;
                }
                let sops = f.inst_raw_operands(&inst);
                if sops.len() < 3 || sops[2] != 8 {
                    return None;
                }
                let sptr = ValueId::new(sops[0]);
                let sval = ValueId::new(sops[1]);
                let (sbase, soff) = binary_args(f, sptr, PtrOffset)?;
                if soff != byte_off {
                    return None;
                }
                if sbase == arr_base {
                    if sval != val || saw_arr_store {
                        return None;
                    }
                    saw_arr_store = true;
                } else if sbase == pos_base && sptr == pos_ptr {
                    if pos_op.is_some() {
                        return None;
                    }
                    let uinst = def(f, sval)?;
                    if !wrap_only(uinst.flags) {
                        return None;
                    }
                    let &[ua, ub] = f.inst_raw_operands(&uinst) else {
                        return None;
                    };
                    let (ua, ub) = (ValueId::new(ua), ValueId::new(ub));
                    pos_op = match uinst.op {
                        Sub if ua == pos_val && is_outside(f, lp, ub) => {
                            Some(UpdateOp { is_sub: true, delta: ub })
                        }
                        Add if ua == pos_val && is_outside(f, lp, ub) => {
                            Some(UpdateOp { is_sub: false, delta: ub })
                        }
                        Add if ub == pos_val && is_outside(f, lp, ua) => {
                            Some(UpdateOp { is_sub: false, delta: ua })
                        }
                        _ => return None,
                    };
                } else {
                    // Optional 3rd array `cash[k] = cash[k] +/- delta`.
                    if cash_update.is_some() || !is_outside(f, lp, sbase) {
                        return None;
                    }
                    let uinst = def(f, sval)?;
                    if !wrap_only(uinst.flags) {
                        return None;
                    }
                    let &[ua, ub] = f.inst_raw_operands(&uinst) else {
                        return None;
                    };
                    let (ua, ub) = (ValueId::new(ua), ValueId::new(ub));
                    let is_cash_load = |v: ValueId| -> bool {
                        def(f, v).is_some_and(|li| {
                            li.op == Load
                                && li.flags == InstFlags::NONE
                                && f.value_type(v) == Some(I)
                                && f.inst_raw_operands(&li).first() == Some(&sptr.raw())
                        })
                    };
                    let op = match uinst.op {
                        Sub if is_cash_load(ua) && is_outside(f, lp, ub) => {
                            UpdateOp { is_sub: true, delta: ub }
                        }
                        Add if is_cash_load(ua) && is_outside(f, lp, ub) => {
                            UpdateOp { is_sub: false, delta: ub }
                        }
                        Add if is_cash_load(ub) && is_outside(f, lp, ua) => {
                            UpdateOp { is_sub: false, delta: ua }
                        }
                        _ => return None,
                    };
                    cash_update = Some((sbase, op));
                }
            }
            Call | IndirectCall | TailCall | Invoke | AtomicLoad | AtomicStore | AtomicRmw
            | AtomicCmpXchg | Fence | InlineAsm | InlineAsmBr | Trap => return None,
            _ => {}
        }
    }
    if !saw_arr_store {
        return None;
    }
    Some((
        pos_base,
        ArmInfo {
            guard_pred,
            guard_bound,
            pos_op: pos_op?,
            cash_update,
        },
    ))
}

fn analyze_loop(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<GridVecPlan> {
    if !lp.children.is_empty()
        || !(6..=16).contains(&lp.blocks.len())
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
    if f.block_insts(latch)
        .next()
        .is_some_and(|id| f.insts[id.index()].op == Phi)
    {
        return None;
    }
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
    let iv_next = ValueId::new(ll_raw);
    let limit = ValueId::new(lr_raw);
    if !is_outside(f, lp, limit) || f.value_type(limit) != Some(I) {
        return None;
    }
    let (ia, ib) = bin_wrap(f, iv_next, Add)?;
    let iv_val = if const_int_of(f, ib) == Some((1, 64)) {
        ia
    } else if const_int_of(f, ia) == Some((1, 64)) {
        ib
    } else {
        return None;
    };

    let head_phis: Vec<InstId> = f
        .block_insts(head)
        .take_while(|id| f.insts[id.index()].op == Phi)
        .collect();
    if head_phis.len() != 1 || f.insts[head_phis[0].index()].result != iv_val {
        return None;
    }
    let iv_phi_id = head_phis[0];
    let iv_init = incoming(f, f.insts[iv_phi_id.index()], pre)?;
    if incoming(f, f.insts[iv_phi_id.index()], latch) != Some(iv_next)
        || f.value_type(iv_val) != Some(I)
    {
        return None;
    }

    // Header test: `val >= arr[k] + gap` -> `br arm1_guard, test2`.
    let h_term = f.insts[f.blocks[head.index()].last_inst.index()];
    if h_term.op != Branch {
        return None;
    }
    let &[hc_raw, arm1_raw, f1_raw] = f.inst_raw_operands(&h_term) else {
        return None;
    };
    let h_cmp = def(f, ValueId::new(hc_raw))?;
    if h_cmp.op != ICmp {
        return None;
    }
    let &[hl_raw, hr_raw] = f.inst_raw_operands(&h_cmp) else {
        return None;
    };
    let (hl, hr) = (ValueId::new(hl_raw), ValueId::new(hr_raw));
    let (val, hi_sum) = match ICmpPred::from_u16(h_cmp.aux)? {
        ICmpPred::Sge => (hl, hr),
        ICmpPred::Sle => (hr, hl),
        _ => return None,
    };
    if !is_outside(f, lp, val) || f.value_type(val) != Some(I) {
        return None;
    }
    let (sa, sb) = bin_wrap(f, hi_sum, Add)?;
    let match_arr_load = |v: ValueId| -> Option<(ValueId, ValueId)> {
        let li = def(f, v)?;
        if li.op != Load || li.flags != InstFlags::NONE || f.value_type(v) != Some(I) {
            return None;
        }
        let ptr = ValueId::new(f.inst_raw_operands(&li)[0]);
        let (base, byte_off) = binary_args(f, ptr, PtrOffset)?;
        if !is_outside(f, lp, base) {
            return None;
        }
        let (idx, sh) = bin_wrap(f, byte_off, Shl)?;
        (idx == iv_val && const_int_of(f, sh) == Some((3, 64))).then_some((base, byte_off))
    };
    let match_gap = |v: ValueId| -> Option<Option<ValueId>> {
        if v == iv_val {
            return Some(None);
        }
        let (ga, gb) = bin_wrap(f, v, Add)?;
        if ga == iv_val && is_outside(f, lp, gb) {
            Some(Some(gb))
        } else if gb == iv_val && is_outside(f, lp, ga) {
            Some(Some(ga))
        } else {
            None
        }
    };
    let (arr_base, byte_off, arr_load_v, gap_v, gap_off) =
        if let Some((base, bo)) = match_arr_load(sa)
            && let Some(goff) = match_gap(sb)
        {
            (base, bo, sa, sb, goff)
        } else if let Some((base, bo)) = match_arr_load(sb)
            && let Some(goff) = match_gap(sa)
        {
            (base, bo, sb, sa, goff)
        } else {
            return None;
        };

    // Second test block: `val <= arr[k] - gap` -> `br arm2_guard, latch`.
    let test2_bb = follow_empty_jumps(f, BlockId::new(f1_raw));
    if !lp.blocks.contains(&test2_bb) || test2_bb == head || test2_bb == latch {
        return None;
    }
    let t2_term = f.insts[f.blocks[test2_bb.index()].last_inst.index()];
    if t2_term.op != Branch {
        return None;
    }
    let &[t2c, arm2_raw, f2_raw] = f.inst_raw_operands(&t2_term) else {
        return None;
    };
    if follow_empty_jumps(f, BlockId::new(f2_raw)) != latch {
        return None;
    }
    let t2_cmp = def(f, ValueId::new(t2c))?;
    if t2_cmp.op != ICmp {
        return None;
    }
    let &[t2l_raw, t2r_raw] = f.inst_raw_operands(&t2_cmp) else {
        return None;
    };
    let (t2l, t2r) = (ValueId::new(t2l_raw), ValueId::new(t2r_raw));
    let lo_diff = match ICmpPred::from_u16(t2_cmp.aux)? {
        ICmpPred::Sle if t2l == val => t2r,
        ICmpPred::Sge if t2r == val => t2l,
        _ => return None,
    };
    let (da, db) = bin_wrap(f, lo_diff, Sub)?;
    if da != arr_load_v || db != gap_v {
        return None;
    }

    let arm1_guard = follow_empty_jumps(f, BlockId::new(arm1_raw));
    let arm2_guard = follow_empty_jumps(f, BlockId::new(arm2_raw));
    let (pos_base1, arm1) = parse_arm(f, lp, arm1_guard, test2_bb, latch, byte_off, arr_base, val)?;
    let (pos_base2, arm2) = parse_arm(f, lp, arm2_guard, latch, latch, byte_off, arr_base, val)?;
    if pos_base1 != pos_base2 {
        return None;
    }
    let cash_base = match (arm1.cash_update, arm2.cash_update) {
        (Some((cb1, _)), Some((cb2, _))) if cb1 == cb2 && cb1 != arr_base && cb1 != pos_base1 => {
            Some(cb1)
        }
        (None, None) => None,
        _ => return None,
    };

    // Ensure no outside exits except `latch -> exit`, no side effects in `head`/`test2_bb`/`latch`,
    // and no escaping loop-defined values.
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    for &bb in &lp.blocks {
        if bb != latch && g.succs(bb).iter().any(|s| !loop_set.contains(s)) {
            return None;
        }
        if bb == head || bb == test2_bb || bb == latch {
            for iid in f.block_insts(bb) {
                if matches!(
                    f.insts[iid.index()].op,
                    Store | Call | IndirectCall | TailCall | Invoke | AtomicStore | AtomicRmw
                ) {
                    return None;
                }
            }
        }
    }
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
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

    Some(GridVecPlan {
        pre,
        head,
        exit,
        iv_phi_id,
        iv_init,
        limit,
        arr_base,
        pos_base: pos_base1,
        cash_base,
        val,
        gap_off,
        arm1,
        arm2,
    })
}

fn transform(f: &mut Function, plan: GridVecPlan) {
    let mut b = FunctionBuilder::new(f);
    let vec_guard = b.create_block();
    let vec_pre = b.create_block();
    let vec_hdr = b.create_block();
    let vec_tail_chk = b.create_block();

    // Guard: `count >= 4`, `count <= 1<<60`, and all distinct updated arrays are non-overlapping
    // within a 32-byte vector window (`|base_i - base_j| >= 32`).
    b.switch_to_block(vec_guard);
    let c1 = b.const_int(I, 1);
    let c2 = b.const_int(I, 2);
    let c3 = b.const_int(I, 3);
    let c4 = b.const_int(I, 4);
    let c32 = b.const_int(I, 32);
    let c_all1 = b.const_int(I, u64::MAX as u128);
    let c_max_cnt = b.const_int(I, 1u128 << 60);
    let count = b.sub(plan.limit, plan.iv_init);
    let ge4 = b.icmp(ICmpPred::Uge, count, c4);
    let cnt_ok = b.icmp(ICmpPred::Ule, count, c_max_cnt);
    let mut ok = b.binop(And, InstFlags::NONE, ge4, cnt_ok);

    let mut bases = vec![plan.arr_base, plan.pos_base];
    if let Some(cb) = plan.cash_base {
        bases.push(cb);
    }
    let base_ints: Vec<ValueId> = bases.iter().map(|&p| b.cast(PtrToInt, p, I)).collect();
    for i in 0..base_ints.len() {
        for j in (i + 1)..base_ints.len() {
            let d1 = b.sub(base_ints[i], base_ints[j]);
            let d2 = b.sub(base_ints[j], base_ints[i]);
            let o1 = b.icmp(ICmpPred::Uge, d1, c32);
            let o2 = b.icmp(ICmpPred::Uge, d2, c32);
            let no_ov = b.binop(And, InstFlags::NONE, o1, o2);
            ok = b.binop(And, InstFlags::NONE, ok, no_ov);
        }
    }
    b.branch(ok, vec_pre, plan.head);

    // Preheader: splat all loop-invariant operands into YMM registers once.
    b.switch_to_block(vec_pre);
    let k1 = b.add(plan.iv_init, c1);
    let k2 = b.add(plan.iv_init, c2);
    let k3 = b.add(plan.iv_init, c3);
    let z = b.const_zero(V256);
    let vk0 = b.vec_insert_lane(z, 0, plan.iv_init);
    let vk1 = b.vec_insert_lane(vk0, 1, k1);
    let vk2 = b.vec_insert_lane(vk1, 2, k2);
    let vk_init = b.vec_insert_lane(vk2, 3, k3);
    let vgap_init = if let Some(off) = plan.gap_off {
        let voff = b.vec_splat(off, V256);
        b.add(vk_init, voff)
    } else {
        vk_init
    };
    let vstep4 = b.vec_splat(c4, V256);
    let vval = b.vec_splat(plan.val, V256);
    let v_all1 = b.vec_splat(c_all1, V256);
    let v_b1 = b.vec_splat(plan.arm1.guard_bound, V256);
    let v_b2 = b.vec_splat(plan.arm2.guard_bound, V256);
    let v_p1 = b.vec_splat(plan.arm1.pos_op.delta, V256);
    let v_p2 = b.vec_splat(plan.arm2.pos_op.delta, V256);
    let v_c_deltas = match (plan.arm1.cash_update, plan.arm2.cash_update) {
        (Some((_, op1)), Some((_, op2))) => {
            Some((b.vec_splat(op1.delta, V256), op1.is_sub, b.vec_splat(op2.delta, V256), op2.is_sub))
        }
        _ => None,
    };
    let k_limit = b.sub(plan.limit, c3);
    b.jump(vec_hdr);

    // Pure branchless 4-wide AVX2 loop body: ZERO data-dependent branches!
    b.switch_to_block(vec_hdr);
    let (k_phi, k) = b.phi(I, &[(vec_pre, plan.iv_init)]);
    let (vgap_phi, vgap) = b.phi(V256, &[(vec_pre, vgap_init)]);
    let off = b.binop(Shl, InstFlags::NONE, k, c3);
    let p_arr = b.ptr_offset(plan.arr_base, off);
    let p_pos = b.ptr_offset(plan.pos_base, off);
    let va = b.load(p_arr, V256, 8);
    let vp = b.load(p_pos, V256, 8);

    // `m_hi = (val >= a + gap) & guard1(pos, b1)`
    let hi_sum = b.add(va, vgap);
    let no_hi_p = b.icmp(ICmpPred::Sgt, hi_sum, vval);
    let m_hi_p = b.binop(Xor, InstFlags::NONE, no_hi_p, v_all1);
    let m_g1 = b.icmp(plan.arm1.guard_pred, vp, v_b1);
    let m_hi = b.binop(And, InstFlags::NONE, m_hi_p, m_g1);

    // `m_lo = (!m_hi) & (val <= a - gap) & guard2(pos, b2)` (bit-exact `else if` semantics)
    let m_not_hi = b.binop(Xor, InstFlags::NONE, m_hi, v_all1);
    let lo_diff = b.sub(va, vgap);
    let no_lo_p = b.icmp(ICmpPred::Sgt, vval, lo_diff);
    let m_lo_p = b.binop(Xor, InstFlags::NONE, no_lo_p, v_all1);
    let m_g2 = b.icmp(plan.arm2.guard_pred, vp, v_b2);
    let m_lo_raw = b.binop(And, InstFlags::NONE, m_lo_p, m_g2);
    let m_lo = b.binop(And, InstFlags::NONE, m_not_hi, m_lo_raw);

    let m_any = b.binop(Or, InstFlags::NONE, m_hi, m_lo);

    // Branchless `pos` update.
    let vp_1 = if plan.arm1.pos_op.is_sub { b.sub(vp, v_p1) } else { b.add(vp, v_p1) };
    let vp_2 = if plan.arm2.pos_op.is_sub { b.sub(vp, v_p2) } else { b.add(vp, v_p2) };
    let vp_lo = b.vec_select(m_lo, vp_2, vp, true);
    let vp_new = b.vec_select(m_hi, vp_1, vp_lo, true);
    b.store(p_pos, vp_new, 8);

    // Optional branchless `cash` update.
    if let (Some(cbase), Some((vc1, c1_sub, vc2, c2_sub))) = (plan.cash_base, v_c_deltas) {
        let p_cash = b.ptr_offset(cbase, off);
        let vc = b.load(p_cash, V256, 8);
        let vc_1 = if c1_sub { b.sub(vc, vc1) } else { b.add(vc, vc1) };
        let vc_2 = if c2_sub { b.sub(vc, vc2) } else { b.add(vc, vc2) };
        let vc_lo = b.vec_select(m_lo, vc_2, vc, true);
        let vc_new = b.vec_select(m_hi, vc_1, vc_lo, true);
        b.store(p_cash, vc_new, 8);
    }

    // Branchless `anchor` update.
    let va_new = b.vec_select(m_any, vval, va, true);
    b.store(p_arr, va_new, 8);

    let k_next = b.add(k, c4);
    let vgap_next = b.add(vgap, vstep4);
    b.add_phi_incoming(k_phi, vec_hdr, k_next);
    b.add_phi_incoming(vgap_phi, vec_hdr, vgap_next);
    let more4 = b.icmp(ICmpPred::Slt, k_next, k_limit);
    b.branch(more4, vec_hdr, vec_tail_chk);

    // Tail check: skip scalar loop if 0 remainder elements.
    b.switch_to_block(vec_tail_chk);
    let has_tail = b.icmp(ICmpPred::Slt, k_next, plan.limit);
    b.branch(has_tail, plan.head, plan.exit);

    // Wire `pre -> vec_guard` and update scalar `head`'s IV Phi.
    replace_terminator_target(f, plan.pre, plan.head, vec_guard);
    let mut iv_ops = f.inst_raw_operands(&f.insts[plan.iv_phi_id.index()]).to_vec();
    for pair in iv_ops.as_chunks_mut::<2>().0 {
        if pair[0] == plan.pre.raw() {
            pair[0] = vec_guard.raw();
        }
    }
    iv_ops.push(vec_tail_chk.raw());
    iv_ops.push(k_next.raw());
    let (ops_start, ops_len) = f.push_operands(&iv_ops);
    f.insts[plan.iv_phi_id.index()].ops_start = ops_start;
    f.insts[plan.iv_phi_id.index()].ops_len = ops_len;
}

pub(crate) fn has_candidate(f: &Function) -> bool {
    if f.blocks.len() < 8 || !f.insts.iter().any(|i| i.op == Load) || !f.insts.iter().any(|i| i.op == Store) {
        return false;
    }
    let mut cache = FunctionAnalysisCache::new();
    let cfg = cache.cfg(f).clone();
    let loops = cache.loop_forest(f).clone();
    loops.loops.iter().any(|lp| analyze_loop(f, &cfg, lp).is_some())
}

pub(crate) fn run(f: &mut Function) -> bool {
    if f.blocks.len() < 8 || !f.insts.iter().any(|i| i.op == Load) || !f.insts.iter().any(|i| i.op == Store) {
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
    fn branchless_grid_vec_4x_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("grid_step", vec![I, I], vec![I], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let (price, limit) = (fb.param(0), fb.param(1));
            let s_anc = fb.create_slot(32 * 8, 8);
            let s_pos = fb.create_slot(32 * 8, 8);
            let s_cash = fb.create_slot(32 * 8, 8);
            let entry = fb.create_block();
            let init_lp = fb.create_block();
            let pre = fb.create_block();
            let head = fb.create_block();
            let arm1_chk = fb.create_block();
            let arm1_body = fb.create_block();
            let test2 = fb.create_block();
            let arm2_chk = fb.create_block();
            let arm2_body = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();
            let sum_lp = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let anc = fb.addr_of_slot(s_anc);
            let pos = fb.addr_of_slot(s_pos);
            let cash = fb.addr_of_slot(s_cash);
            let c0 = fb.const_int(I, 0);
            let c1 = fb.const_int(I, 1);
            let c3 = fb.const_int(I, 3);
            let c10 = fb.const_int(I, 10);
            let c_neg10 = fb.const_int(I, (-10i64) as u64 as u128);
            let c12 = fb.const_int(I, 12);
            let c100 = fb.const_int(I, 100);
            let c32 = fb.const_int(I, 32);
            let pm1 = fb.sub(price, c1);
            let pp1 = fb.add(price, c1);
            fb.jump(init_lp);

            fb.switch_to_block(init_lp);
            let (ii_id, ii) = fb.phi(I, &[(entry, c0)]);
            let off = fb.binop(Shl, InstFlags::NONE, ii, c3);
            let ap = fb.ptr_offset(anc, off);
            let pp = fb.ptr_offset(pos, off);
            let cp = fb.ptr_offset(cash, off);
            let av = fb.add(c100, ii);
            fb.store(ap, av, 8);
            let pv = fb.sub(ii, c10);
            fb.store(pp, pv, 8);
            fb.store(cp, c0, 8);
            let iin = fb.add(ii, c1);
            fb.add_phi_incoming(ii_id, init_lp, iin);
            let im = fb.icmp(ICmpPred::Slt, iin, c32);
            fb.branch(im, init_lp, pre);

            fb.switch_to_block(pre);
            fb.jump(head);

            fb.switch_to_block(head);
            let (k_id, k) = fb.phi(I, &[(pre, c0)]);
            let gap = fb.add(k, c12);
            let koff = fb.binop(Shl, InstFlags::NONE, k, c3);
            let kp = fb.ptr_offset(anc, koff);
            let kv = fb.load(kp, I, 8);
            let hi = fb.add(gap, kv);
            let c_hi = fb.icmp(ICmpPred::Sge, price, hi);
            fb.branch(c_hi, arm1_chk, test2);

            fb.switch_to_block(arm1_chk);
            let p1 = fb.ptr_offset(pos, koff);
            let v1 = fb.load(p1, I, 8);
            let g1 = fb.icmp(ICmpPred::Sgt, v1, c_neg10);
            fb.branch(g1, arm1_body, test2);

            fb.switch_to_block(arm1_body);
            let v1n = fb.sub(v1, c1);
            fb.store(p1, v1n, 8);
            let cp1 = fb.ptr_offset(cash, koff);
            let cv1 = fb.load(cp1, I, 8);
            let cv1n = fb.add(cv1, pm1);
            fb.store(cp1, cv1n, 8);
            fb.store(kp, price, 8);
            fb.jump(latch);

            fb.switch_to_block(test2);
            let lo = fb.sub(kv, gap);
            let c_lo = fb.icmp(ICmpPred::Sle, price, lo);
            fb.branch(c_lo, arm2_chk, latch);

            fb.switch_to_block(arm2_chk);
            let p2 = fb.ptr_offset(pos, koff);
            let v2 = fb.load(p2, I, 8);
            let g2 = fb.icmp(ICmpPred::Slt, v2, c10);
            fb.branch(g2, arm2_body, latch);

            fb.switch_to_block(arm2_body);
            let v2n = fb.add(v2, c1);
            fb.store(p2, v2n, 8);
            let cp2 = fb.ptr_offset(cash, koff);
            let cv2 = fb.load(cp2, I, 8);
            let cv2n = fb.sub(cv2, pp1);
            fb.store(cp2, cv2n, 8);
            fb.store(kp, price, 8);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let kn = fb.add(k, c1);
            fb.add_phi_incoming(k_id, latch, kn);
            let km = fb.icmp(ICmpPred::Slt, kn, limit);
            fb.branch(km, head, exit);

            fb.switch_to_block(exit);
            fb.jump(sum_lp);

            fb.switch_to_block(sum_lp);
            let (si_id, si) = fb.phi(I, &[(exit, c0)]);
            let (h_id, h) = fb.phi(I, &[(exit, c0)]);
            let soff = fb.binop(Shl, InstFlags::NONE, si, c3);
            let sa = fb.ptr_offset(anc, soff);
            let sp = fb.ptr_offset(pos, soff);
            let sc = fb.ptr_offset(cash, soff);
            let a0 = fb.load(sa, I, 8);
            let p0 = fb.load(sp, I, 8);
            let c0v = fb.load(sc, I, 8);
            let s1 = fb.add(a0, p0);
            let s2 = fb.add(s1, c0v);
            let h1 = fb.add(h, s2);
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
        for &(p, l) in &[(110i64, 20i64), (130, 20), (80, 19), (160, 16), (40, 17)] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(p), InterpValue::i64(l)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
