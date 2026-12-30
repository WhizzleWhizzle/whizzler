//! 4-wide AVX2 `V256_F64` vectorization of single-block branchless `f64` array-map loops
//! containing straight-line FP arithmetic, `FCmp`/`Select`, scalarized `FPToSISat`/`SIToFP`,
//! and contiguous or `(i + 1) & (N - 1)` cyclic loads (`x86-64-v3`).
//!
//! Targets kernels such as `for i in 0..N { d[i] = sinus(a[(i + 1) % N] - a[i]); }` where a
//! serial FP chain (e.g. range reduction + 10-term Taylor polynomial) is independent across `i`.
//! Runs 4 independent iterations in parallel inside `V256_F64` registers while scalarizing
//! `FPToSISat`+`SIToFP` lane-by-lane for 100% IEEE-754 bit-exactness, and handles the final
//! `1..=4` iterations (including any cyclic wrap at `i = N - 1`) in the original scalar loop.

use super::*;
use crate::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use Opcode::*;
use wz_ir::{FCmpPred, FunctionBuilder};

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V128: TypeId = TypeId::V128_F64;
const V256: TypeId = TypeId::V256_F64;
const V256I: TypeId = TypeId::V256_I64;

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

fn is_outside(f: &Function, bb: BlockId, v: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != bb
}

/// Extracts `[f64; 2]` from a `V128_F64` `ConstVec` or `VecSplat(ConstFloat)`.
fn const_v128_f64_lanes(f: &Function, v: ValueId) -> Option<[u64; 2]> {
    let i = def(f, v)?;
    match i.op {
        ConstVec => {
            let wz_ir::ConstData::Vec { bytes, len } = *f.aux_consts.get(i.ops_start as usize)?
            else {
                return None;
            };
            if len < 16 {
                return None;
            }
            let a = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
            let b = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
            Some([a, b])
        }
        VecSplat => {
            let s = ValueId::new(*f.inst_raw_operands(&i).first()?);
            let sd = def(f, s)?;
            let bits = match sd.op {
                ConstFloat => match *f.aux_consts.get(sd.ops_start as usize)? {
                    wz_ir::ConstData::Float(b) => b as u64,
                    _ => return None,
                },
                ConstZero => 0u64,
                _ => return None,
            };
            Some([bits, bits])
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum LoadKind {
    Direct(ValueId),    // base[i]
    NextWrap(ValueId),  // base[(i + 1) & (N - 1)] -> base[i + 1] for i <= N - 5
}

enum VecStep {
    Load { dst: ValueId, kind: LoadKind },
    FpBin { dst: ValueId, op: Opcode, a: ValueId, b: ValueId },
    FpUn { dst: ValueId, op: Opcode, x: ValueId },
    FCmp { dst: ValueId, pred: FCmpPred, a: ValueId, b: ValueId },
    Select { dst: ValueId, cond: ValueId, t: ValueId, fv: ValueId },
    /// Scalarized `FPToSISat -> SIToFP` (4 independent scalar casts repacked into `V256_F64`).
    TruncToF64 { dst: ValueId, src: ValueId },
    /// Unpacked from post-SLP `V128_F64` `FDiv(VecSplat(x), const_vec([d0, d1]))` + `VecExtractLane`.
    ConstDivLane { dst: ValueId, num: ValueId, den_bits: u64 },
}

struct F64MapPlan {
    pre: BlockId,
    head: BlockId,
    exit: BlockId,
    iv_phi_id: InstId,
    limit: i64,
    has_next_wrap: bool,
    dst_base: ValueId,
    src_bases: Vec<ValueId>,
    steps: Vec<VecStep>,
    store_val: ValueId,
}

fn analyze_loop(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<F64MapPlan> {
    if !lp.children.is_empty()
        || lp.blocks.len() != 1
        || lp.latches != [lp.header]
        || f.blocks[lp.header.index()].cold
        || f.blocks[lp.header.index()].region.is_valid()
    {
        return None;
    }
    let head = lp.header;
    let outside_preds: Vec<BlockId> = g
        .preds(head)
        .iter()
        .copied()
        .filter(|&p| p != head)
        .collect();
    if outside_preds.len() != 1 || g.preds(head).len() != 2 {
        return None;
    }
    let pre = outside_preds[0];
    if f.blocks[pre.index()].region.is_valid()
        || !matches!(f.insts[f.blocks[pre.index()].last_inst.index()].op, Jump | Branch)
    {
        return None;
    }

    // Terminator: `iv_next = add(iv, 1)`, `icmp.slt(iv_next, N)`, `br head, exit`.
    let term = f.insts[f.blocks[head.index()].last_inst.index()];
    if term.op != Branch {
        return None;
    }
    let &[tc, tt, te] = f.inst_raw_operands(&term) else {
        return None;
    };
    if BlockId::new(tt) != head {
        return None;
    }
    let exit = BlockId::new(te);
    if exit == head
        || f.block_insts(exit)
            .next()
            .is_some_and(|id| f.insts[id.index()].op == Phi)
    {
        return None;
    }
    let cmp = def(f, ValueId::new(tc))?;
    if cmp.op != ICmp || cmp.aux != ICmpPred::Slt as u16 {
        return None;
    }
    let &[cl, cr] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let iv_next = ValueId::new(cl);
    let (limit_u, 64) = const_int_of(f, ValueId::new(cr))? else {
        return None;
    };
    let limit = limit_u as i64;
    if !(8..=1_048_576).contains(&limit) {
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

    // Single Phi `iv` starting at 0.
    let phis: Vec<InstId> = f
        .block_insts(head)
        .take_while(|id| f.insts[id.index()].op == Phi)
        .collect();
    if phis.len() != 1 || f.insts[phis[0].index()].result != iv_val {
        return None;
    }
    let iv_phi_id = phis[0];
    let iv_init = incoming(f, f.insts[iv_phi_id.index()], pre)?;
    if incoming(f, f.insts[iv_phi_id.index()], head) != Some(iv_next)
        || const_int_of(f, iv_init) != Some((0, 64))
    {
        return None;
    }

    // Require enough FP work (>= 8 FP ops) so 4-wide vectorization clearly pays off, and at least
    // one `FPToSISat` or `FDiv` (so we don't fight simpler stream loops already handled by `streams.rs`).
    let mut fp_ops = 0usize;
    let mut has_heavy_op = false;
    let mut has_next_wrap = false;
    let mut dst_base = None;
    let mut store_val = None;
    let mut src_bases: Vec<ValueId> = Vec::new();
    let mut steps: Vec<VecStep> = Vec::new();

    // Track `fptosi_sat` defs (`v_i64 -> src_f64`) and `v128<f64>` `fdiv` defs (`v_v128 -> (num_f64, [d0, d1])`).
    let mut fptosi_src: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut v128_splat_src: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut v128_const_div: FxHashMap<ValueId, (ValueId, [u64; 2])> = FxHashMap::default();
    let mut vec_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut mask_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut addr_vals: FxHashSet<ValueId> = FxHashSet::default();
    addr_vals.insert(iv_val);
    addr_vals.insert(iv_next);

    let match_idx = |v: ValueId| -> Option<bool> {
        if v == iv_val {
            return Some(false);
        }
        if (limit as u64).is_power_of_two()
            && let Some((a, m)) = bin_wrap(f, v, And)
            && ((a == iv_next && const_int_of(f, m) == Some(((limit - 1) as u128, 64)))
                || (m == iv_next && const_int_of(f, a) == Some(((limit - 1) as u128, 64))))
        {
            return Some(true);
        }
        None
    };

    for iid in f.block_insts(head) {
        let inst = f.insts[iid.index()];
        if iid == f.blocks[head.index()].last_inst || inst.op == Phi {
            continue;
        }
        let ops = f.inst_raw_operands(&inst);
        match inst.op {
            Add | And | Shl | PtrOffset if inst.result.is_valid() => {
                addr_vals.insert(inst.result);
            }
            ICmp if inst.result == ValueId::new(tc) => {}
            Load => {
                if inst.flags != InstFlags::NONE
                    || ops.len() < 2
                    || ops[1] != 8
                    || f.value_type(inst.result) != Some(F)
                    || store_val.is_some()
                {
                    return None;
                }
                let ptr = ValueId::new(ops[0]);
                let (base, byte_off) = binary_args(f, ptr, PtrOffset)?;
                if !is_outside(f, head, base) {
                    return None;
                }
                let (idx, sh) = bin_wrap(f, byte_off, Shl)?;
                if const_int_of(f, sh) != Some((3, 64)) {
                    return None;
                }
                let is_next = match_idx(idx)?;
                if is_next {
                    has_next_wrap = true;
                }
                if !src_bases.contains(&base) {
                    src_bases.push(base);
                }
                vec_vals.insert(inst.result);
                steps.push(VecStep::Load {
                    dst: inst.result,
                    kind: if is_next { LoadKind::NextWrap(base) } else { LoadKind::Direct(base) },
                });
            }
            FAdd | FSub | FMul | FDiv if f.value_type(inst.result) == Some(F) => {
                if inst.flags != InstFlags::NONE || ops.len() < 2 {
                    return None;
                }
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if !(vec_vals.contains(&a) || is_outside(f, head, a))
                    || !(vec_vals.contains(&b) || is_outside(f, head, b))
                {
                    return None;
                }
                fp_ops += 1;
                if inst.op == FDiv {
                    has_heavy_op = true;
                }
                vec_vals.insert(inst.result);
                steps.push(VecStep::FpBin { dst: inst.result, op: inst.op, a, b });
            }
            FNeg | FAbs if f.value_type(inst.result) == Some(F) => {
                if inst.flags != InstFlags::NONE || ops.is_empty() {
                    return None;
                }
                let x = ValueId::new(ops[0]);
                if !(vec_vals.contains(&x) || is_outside(f, head, x)) {
                    return None;
                }
                fp_ops += 1;
                vec_vals.insert(inst.result);
                steps.push(VecStep::FpUn { dst: inst.result, op: inst.op, x });
            }
            FCmp if f.value_type(inst.result) == Some(TypeId::I1) => {
                if inst.flags != InstFlags::NONE || ops.len() < 2 {
                    return None;
                }
                let pred = FCmpPred::from_u16(inst.aux)?;
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if !(vec_vals.contains(&a) || is_outside(f, head, a))
                    || !(vec_vals.contains(&b) || is_outside(f, head, b))
                {
                    return None;
                }
                mask_vals.insert(inst.result);
                steps.push(VecStep::FCmp { dst: inst.result, pred, a, b });
            }
            Select if f.value_type(inst.result) == Some(F) => {
                if inst.flags != InstFlags::NONE || ops.len() < 3 {
                    return None;
                }
                let (c, t, fv) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
                if !mask_vals.contains(&c)
                    || !(vec_vals.contains(&t) || is_outside(f, head, t))
                    || !(vec_vals.contains(&fv) || is_outside(f, head, fv))
                {
                    return None;
                }
                fp_ops += 1;
                vec_vals.insert(inst.result);
                steps.push(VecStep::Select { dst: inst.result, cond: c, t, fv });
            }
            FPToSISat if f.value_type(inst.result) == Some(I) => {
                if inst.flags != InstFlags::NONE || ops.is_empty() {
                    return None;
                }
                let src = ValueId::new(ops[0]);
                if !vec_vals.contains(&src) {
                    return None;
                }
                has_heavy_op = true;
                fptosi_src.insert(inst.result, src);
            }
            SIToFP if f.value_type(inst.result) == Some(F) => {
                if inst.flags != InstFlags::NONE || ops.is_empty() {
                    return None;
                }
                let i_val = ValueId::new(ops[0]);
                let &src = fptosi_src.get(&i_val)?;
                fp_ops += 1;
                vec_vals.insert(inst.result);
                steps.push(VecStep::TruncToF64 { dst: inst.result, src });
            }
            VecSplat if f.value_type(inst.result) == Some(V128) => {
                if ops.is_empty() {
                    return None;
                }
                let s = ValueId::new(ops[0]);
                if !(vec_vals.contains(&s) || is_outside(f, head, s)) {
                    return None;
                }
                v128_splat_src.insert(inst.result, s);
            }
            FDiv if f.value_type(inst.result) == Some(V128) => {
                if inst.flags != InstFlags::NONE || ops.len() < 2 {
                    return None;
                }
                let lhs = ValueId::new(ops[0]);
                let rhs = ValueId::new(ops[1]);
                let &num = v128_splat_src.get(&lhs)?;
                let dens = const_v128_f64_lanes(f, rhs)?;
                has_heavy_op = true;
                v128_const_div.insert(inst.result, (num, dens));
            }
            VecExtractLane if f.value_type(inst.result) == Some(F) => {
                if ops.is_empty() || inst.aux > 1 {
                    return None;
                }
                let src = ValueId::new(ops[0]);
                let &(num, dens) = v128_const_div.get(&src)?;
                fp_ops += 1;
                vec_vals.insert(inst.result);
                steps.push(VecStep::ConstDivLane {
                    dst: inst.result,
                    num,
                    den_bits: dens[inst.aux as usize],
                });
            }
            Store => {
                if inst.flags != InstFlags::NONE || ops.len() < 3 || ops[2] != 8 || store_val.is_some()
                {
                    return None;
                }
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if !vec_vals.contains(&val) {
                    return None;
                }
                let (base, byte_off) = binary_args(f, ptr, PtrOffset)?;
                if !is_outside(f, head, base) {
                    return None;
                }
                let (idx, sh) = bin_wrap(f, byte_off, Shl)?;
                if idx != iv_val || const_int_of(f, sh) != Some((3, 64)) {
                    return None;
                }
                dst_base = Some(base);
                store_val = Some(val);
            }
            _ => return None,
        }
    }

    let (Some(dst_base), Some(store_val)) = (dst_base, store_val) else {
        return None;
    };
    if !has_heavy_op || fp_ops < 12 || src_bases.is_empty() || src_bases.len() > 4 {
        return None;
    }
    // Check no loop-defined value escapes outside `head`.
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == head {
            continue;
        }
        for iid in f.block_insts(bb) {
            let mut escapes = false;
            for_each_inst_value_use(f, &f.insts[iid.index()], |v| {
                if !is_outside(f, head, v) {
                    escapes = true;
                }
            });
            if escapes {
                return None;
            }
        }
    }

    Some(F64MapPlan {
        pre,
        head,
        exit,
        iv_phi_id,
        limit,
        has_next_wrap,
        dst_base,
        src_bases,
        steps,
        store_val,
    })
}

fn transform(f: &mut Function, plan: F64MapPlan) {
    // When `NextWrap` (`a[(i+1)&mask]`) is present, stop the 4-wide vector loop at `limit - 4`
    // (or floor to multiple of 4 <= limit - 1) so `i + 1 + 3 <= limit - 1`, letting the scalar
    // tail handle the wraparound iteration `i = limit - 1` cleanly!
    let vec_max_end = if plan.has_next_wrap {
        plan.limit - 1
    } else {
        plan.limit
    };
    let vec_end = (vec_max_end / 4) * 4;
    if vec_end < 4 {
        return;
    }
    let has_tail = vec_end < plan.limit;
    let total_bytes = (plan.limit as u128) * 8;

    let mut b = FunctionBuilder::new(f);
    let vec_guard = b.create_block();
    let vec_pre = b.create_block();
    let vec_hdr = b.create_block();

    // Preheader alias guard: prove `dst_base` does not overlap any `src_base` over `[0..limit*8)`.
    b.switch_to_block(vec_guard);
    let c0 = b.const_int(I, 0);
    let c3 = b.const_int(I, 3);
    let c4 = b.const_int(I, 4);
    let c8 = b.const_int(I, 8);
    let c_vec_end = b.const_int(I, vec_end as u64 as u128);
    let c_span = b.const_int(I, total_bytes);
    let dst_i = b.cast(PtrToInt, plan.dst_base, I);
    let mut ok = b.icmp(ICmpPred::Eq, c0, c0);
    for &sb in &plan.src_bases {
        if sb == plan.dst_base {
            // Same array with NextWrap or read-after-write: guard fails -> scalar fallback.
            ok = b.icmp(ICmpPred::Ne, c0, c0);
            break;
        }
        let si = b.cast(PtrToInt, sb, I);
        let d1 = b.sub(dst_i, si);
        let d2 = b.sub(si, dst_i);
        let o1 = b.icmp(ICmpPred::Uge, d1, c_span);
        let o2 = b.icmp(ICmpPred::Uge, d2, c_span);
        let no_ov = b.binop(And, InstFlags::NONE, o1, o2);
        ok = b.binop(And, InstFlags::NONE, ok, no_ov);
    }
    b.branch(ok, vec_pre, plan.head);

    // Preheader: splat invariant `f64` operands once outside the vector loop.
    b.switch_to_block(vec_pre);
    let mut inv_splats: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut get_inv = |b: &mut FunctionBuilder<'_>, v: ValueId| -> ValueId {
        *inv_splats
            .entry(v)
            .or_insert_with(|| b.vec_splat(v, V256))
    };
    let mut inner_defs: FxHashSet<ValueId> = FxHashSet::default();
    for st in &plan.steps {
        match *st {
            VecStep::Load { dst, .. }
            | VecStep::FpBin { dst, .. }
            | VecStep::FpUn { dst, .. }
            | VecStep::FCmp { dst, .. }
            | VecStep::Select { dst, .. }
            | VecStep::TruncToF64 { dst, .. }
            | VecStep::ConstDivLane { dst, .. } => {
                inner_defs.insert(dst);
            }
        }
    }
    for st in &plan.steps {
        match *st {
            VecStep::FpBin { a, b: bv, .. } | VecStep::FCmp { a, b: bv, .. } => {
                if !inner_defs.contains(&a) {
                    get_inv(&mut b, a);
                }
                if !inner_defs.contains(&bv) {
                    get_inv(&mut b, bv);
                }
            }
            VecStep::FpUn { x, .. } => {
                if !inner_defs.contains(&x) {
                    get_inv(&mut b, x);
                }
            }
            VecStep::Select { t, fv, .. } => {
                if !inner_defs.contains(&t) {
                    get_inv(&mut b, t);
                }
                if !inner_defs.contains(&fv) {
                    get_inv(&mut b, fv);
                }
            }
            VecStep::ConstDivLane { num, .. } if !inner_defs.contains(&num) => {
                get_inv(&mut b, num);
            }
            _ => {}
        }
    }
    b.jump(vec_hdr);

    // 4-wide AVX2 vector loop body (`i = 0, 4, ..., vec_end - 4`).
    b.switch_to_block(vec_hdr);
    let (vi_phi, vi) = b.phi(I, &[(vec_pre, c0)]);
    let byte_off = b.binop(Shl, InstFlags::NONE, vi, c3);
    let mut vmap: FxHashMap<ValueId, ValueId> = inv_splats;

    for st in &plan.steps {
        match *st {
            VecStep::Load { dst, kind } => {
                let ptr = match kind {
                    LoadKind::Direct(base) => b.ptr_offset(base, byte_off),
                    LoadKind::NextWrap(base) => {
                        let p0 = b.ptr_offset(base, byte_off);
                        b.ptr_offset(p0, c8)
                    }
                };
                let lv = b.load(ptr, V256, 8);
                vmap.insert(dst, lv);
            }
            VecStep::FpBin { dst, op, a, b: bv } => {
                let va = vmap[&a];
                let vb = vmap[&bv];
                let r = b.binop(op, InstFlags::NONE, va, vb);
                vmap.insert(dst, r);
            }
            VecStep::FpUn { dst, op, x } => {
                let vx = vmap[&x];
                let r = b.unop(op, InstFlags::NONE, vx);
                vmap.insert(dst, r);
            }
            VecStep::FCmp { dst, pred, a, b: bv } => {
                let va = vmap[&a];
                let vb = vmap[&bv];
                let m = b.fcmp(pred, va, vb);
                let _ = V256I;
                vmap.insert(dst, m);
            }
            VecStep::Select { dst, cond, t, fv } => {
                let mc = vmap[&cond];
                let vt = vmap[&t];
                let vf = vmap[&fv];
                let r = b.vec_select(mc, vt, vf, true);
                vmap.insert(dst, r);
            }
            VecStep::TruncToF64 { dst, src } => {
                let vs = vmap[&src];
                let mut lanes = [ValueId::INVALID; 4];
                for lane in 0..4u8 {
                    let e = b.vec_extract_lane(vs, lane);
                    let ti = b.cast(FPToSISat, e, I);
                    lanes[lane as usize] = b.cast(SIToFP, ti, F);
                }
                let lo_s = b.vec_splat(lanes[0], V128);
                let lo = b.vec_insert_lane(lo_s, 1, lanes[1]);
                let hi_s = b.vec_splat(lanes[2], V128);
                let hi = b.vec_insert_lane(hi_s, 1, lanes[3]);
                let e0 = b.vec_extract_lane(lo, 0);
                let e1 = b.vec_extract_lane(lo, 1);
                let e2 = b.vec_extract_lane(hi, 0);
                let e3 = b.vec_extract_lane(hi, 1);
                let z = b.const_zero(V256);
                let r0 = b.vec_insert_lane(z, 0, e0);
                let r1 = b.vec_insert_lane(r0, 1, e1);
                let r2 = b.vec_insert_lane(r1, 2, e2);
                let r3 = b.vec_insert_lane(r2, 3, e3);
                vmap.insert(dst, r3);
            }
            VecStep::ConstDivLane { dst, num, den_bits } => {
                // Emit `ConstVec` in-block right before `FDiv` so `VecArithConst` folds it
                // directly into `vdivpd ymm, ymm, [rip + cp]` with zero extra YMM register pressure!
                let vn = vmap[&num];
                let lb = den_bits.to_le_bytes();
                let mut bytes = [0u8; 32];
                for k in 0..4 {
                    bytes[k * 8..(k + 1) * 8].copy_from_slice(&lb);
                }
                let vc = b.const_vec(V256, &bytes);
                let q = b.binop(FDiv, InstFlags::NONE, vn, vc);
                vmap.insert(dst, q);
            }
        }
    }

    let p_dst = b.ptr_offset(plan.dst_base, byte_off);
    b.store(p_dst, vmap[&plan.store_val], 8);
    let vi_next = b.add(vi, c4);
    b.add_phi_incoming(vi_phi, vec_hdr, vi_next);
    let more = b.icmp(ICmpPred::Slt, vi_next, c_vec_end);
    let after_vec = if has_tail { plan.head } else { plan.exit };
    b.branch(more, vec_hdr, after_vec);

    // Wire `pre -> vec_guard`, and update scalar `head` Phi (`pre` -> `vec_guard`, + `vec_hdr`).
    replace_terminator_target(f, plan.pre, plan.head, vec_guard);
    let mut iv_ops = f.inst_raw_operands(&f.insts[plan.iv_phi_id.index()]).to_vec();
    for pair in iv_ops.as_chunks_mut::<2>().0 {
        if pair[0] == plan.pre.raw() {
            pair[0] = vec_guard.raw();
        }
    }
    if has_tail {
        iv_ops.push(vec_hdr.raw());
        iv_ops.push(c_vec_end.raw());
    }
    let (ops_start, ops_len) = f.push_operands(&iv_ops);
    f.insts[plan.iv_phi_id.index()].ops_start = ops_start;
    f.insts[plan.iv_phi_id.index()].ops_len = ops_len;
}

pub(crate) fn run(f: &mut Function) -> bool {
    if f.blocks.len() < 3 || !f.insts.iter().any(|i| i.op == FDiv) {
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
    fn f64_map_vec_4x_cyclic_trunc_select_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("map_trig", vec![I], vec![I], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let seed = fb.param(0);
            let sa = fb.create_slot(16 * 8, 8);
            let sd = fb.create_slot(16 * 8, 8);
            let entry = fb.create_block();
            let init_lp = fb.create_block();
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let exit = fb.create_block();
            let sum_lp = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let ba = fb.addr_of_slot(sa);
            let bd = fb.addr_of_slot(sd);
            let c0 = fb.const_int(I, 0);
            let c1 = fb.const_int(I, 1);
            let c3 = fb.const_int(I, 3);
            let c15 = fb.const_int(I, 15);
            let c16 = fb.const_int(I, 16);
            let c_2pi = fb.const_f64(std::f64::consts::TAU);
            let c_pi = fb.const_f64(std::f64::consts::PI);
            let c_2 = fb.const_f64(2.0);
            let c_6 = fb.const_f64(6.0);
            let c_20 = fb.const_f64(20.0);
            let c_42 = fb.const_f64(42.0);
            let c_div = fb.const_f64(3.0);
            fb.jump(init_lp);

            fb.switch_to_block(init_lp);
            let (ii_id, ii) = fb.phi(I, &[(entry, c0)]);
            let x = fb.add(ii, seed);
            let xf = fb.cast(SIToFP, x, F);
            let vf = fb.binop(FDiv, InstFlags::NONE, xf, c_div);
            let ioff = fb.binop(Shl, InstFlags::NONE, ii, c3);
            let ip = fb.ptr_offset(ba, ioff);
            fb.store(ip, vf, 8);
            let iin = fb.add(ii, c1);
            fb.add_phi_incoming(ii_id, init_lp, iin);
            let im = fb.icmp(ICmpPred::Slt, iin, c16);
            fb.branch(im, init_lp, pre);

            fb.switch_to_block(pre);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_id, iv) = fb.phi(I, &[(pre, c0)]);
            let inx = fb.add(iv, c1);
            let wrap = fb.binop(And, InstFlags::NONE, inx, c15);
            let o1 = fb.binop(Shl, InstFlags::NONE, wrap, c3);
            let p1 = fb.ptr_offset(ba, o1);
            let v1 = fb.load(p1, F, 8);
            let o0 = fb.binop(Shl, InstFlags::NONE, iv, c3);
            let p0 = fb.ptr_offset(ba, o0);
            let v0 = fb.load(p0, F, 8);
            let diff = fb.binop(FSub, InstFlags::NONE, v1, v0);
            let q = fb.binop(FDiv, InstFlags::NONE, diff, c_2pi);
            let qi = fb.cast(FPToSISat, q, I);
            let qf = fb.cast(SIToFP, qi, F);
            let q2 = fb.binop(FMul, InstFlags::NONE, qf, c_2);
            let q2p = fb.binop(FMul, InstFlags::NONE, q2, c_pi);
            let a0 = fb.binop(FSub, InstFlags::NONE, diff, q2p);
            let cmp1 = fb.fcmp(FCmpPred::Ogt, a0, c_pi);
            let a0s = fb.binop(FSub, InstFlags::NONE, a0, c_2pi);
            let a = fb.select(cmp1, a0s, a0);
            let na = fb.unop(FNeg, InstFlags::NONE, a);
            let ma2 = fb.binop(FMul, InstFlags::NONE, na, a);
            let r1 = fb.binop(FDiv, InstFlags::NONE, ma2, c_6);
            let r2 = fb.binop(FDiv, InstFlags::NONE, ma2, c_20);
            let r3 = fb.binop(FDiv, InstFlags::NONE, ma2, c_42);
            let t1 = fb.binop(FMul, InstFlags::NONE, a, r1);
            let s1 = fb.binop(FAdd, InstFlags::NONE, a, t1);
            let t2 = fb.binop(FMul, InstFlags::NONE, t1, r2);
            let s2 = fb.binop(FAdd, InstFlags::NONE, s1, t2);
            let t3 = fb.binop(FMul, InstFlags::NONE, t2, r3);
            let s3 = fb.binop(FAdd, InstFlags::NONE, s2, t3);
            let pd = fb.ptr_offset(bd, o0);
            fb.store(pd, s3, 8);
            fb.add_phi_incoming(i_id, hdr, inx);
            let more = fb.icmp(ICmpPred::Slt, inx, c16);
            fb.branch(more, hdr, exit);

            fb.switch_to_block(exit);
            fb.jump(sum_lp);

            fb.switch_to_block(sum_lp);
            let (si_id, si) = fb.phi(I, &[(exit, c0)]);
            let (h_id, h) = fb.phi(I, &[(exit, c0)]);
            let soff = fb.binop(Shl, InstFlags::NONE, si, c3);
            let sp = fb.ptr_offset(bd, soff);
            let sv = fb.load(sp, F, 8);
            let sb = fb.cast(Bitcast, sv, I);
            let h1 = fb.binop(Xor, InstFlags::NONE, h, sb);
            let h2 = fb.add(h1, sb);
            let sn = fb.add(si, c1);
            fb.add_phi_incoming(si_id, sum_lp, sn);
            fb.add_phi_incoming(h_id, sum_lp, h2);
            let sm = fb.icmp(ICmpPred::Slt, sn, c16);
            fb.branch(sm, sum_lp, done);

            fb.switch_to_block(done);
            fb.ret(&[h2]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        assert!(run(&mut after.functions[0]));
        verify_module(&after).unwrap();
        for s in [-17i64, 0, 5, 100] {
            diff_check_module(&before, &after, fid, &[InterpValue::i64(s)], InterpConfig::default())
                .unwrap();
        }
    }
}
