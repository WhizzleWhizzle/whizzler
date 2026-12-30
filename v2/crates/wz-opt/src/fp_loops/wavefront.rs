//! Bit-exact 4-wide AVX2 `V256_F64` anti-diagonal wavefront vectorization for 2D in-place
//! 5-point Gauss-Seidel stencils (`x86-64-v3`).
//!
//! Transforms a row-major Gauss-Seidel loop nest:
//! ```text
//! for y in y0..y1 {
//!     let mut left = a[y * S + (x0 - 1)];
//!     for x in x0..x1 {
//!         left = c * (((left + a[y*S + x + 1]) + a[(y-1)*S + x]) + a[(y+1)*S + x]);
//!         a[y * S + x] = left;
//!     }
//! }
//! ```
//! into 4-row anti-diagonal wavefront strips computing `[a[y, t], a[y+1, t-1], a[y+2, t-2],
//! a[y+3, t-3]]` in a single `V256_F64` register (`v_left`). Every cell executes the exact same
//! IEEE-754 operations in the exact same association order, reducing the 16-cycle serial
//! recurrence chain to ~3.5 cycles/cell while sharing `up` (in-register from `v_left[0..2]`)
//! and `down`/`right` loads across lanes.

use super::*;
use crate::passes::util::{const_int_of, remove_phi_incoming, rename_phi_pred, replace_terminator_target};
use crate::{CfgInfo, LoopForest};
use Opcode::*;
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V128: TypeId = TypeId::V128_F64;
const V256: TypeId = TypeId::V256_F64;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum StencilTerm {
    Left,
    Right,
    Up,
    Down,
}

#[derive(Clone, Debug)]
enum AddTree {
    Leaf(StencilTerm),
    Add(Box<AddTree>, Box<AddTree>),
}

struct WavefrontPlan {
    outer_pre: BlockId,
    outer_hdr: BlockId,
    outer_latch: BlockId,
    outer_exit: BlockId,
    outer_iv_phi: InstId,
    base: ValueId,
    scale: ValueId,
    scale_lhs: bool,
    tree: AddTree,
    y_init: i64,
    y_end: i64,
    x_init: i64,
    x_end: i64,
    stride: i64,
}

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

fn const_i64(f: &Function, v: ValueId) -> Option<i64> {
    let (c, 64) = const_int_of(f, v)? else {
        return None;
    };
    Some(c as i64)
}

/// Evaluates a simple linear expression of `var` (`var * k`, `var << s`, `var + c`, `var - c`).
fn eval_affine(f: &Function, v: ValueId, var: ValueId, depth: u8) -> Option<(i64, i64)> {
    if depth > 6 {
        return None;
    }
    if v == var {
        return Some((1, 0));
    }
    if let Some(c) = const_i64(f, v) {
        return Some((0, c));
    }
    let i = def(f, v)?;
    if !wrap_only(i.flags) {
        return None;
    }
    let &[a_raw, b_raw] = f.inst_raw_operands(&i) else {
        return None;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    match i.op {
        Add => {
            let (ma, ca) = eval_affine(f, a, var, depth + 1)?;
            let (mb, cb) = eval_affine(f, b, var, depth + 1)?;
            Some((ma.checked_add(mb)?, ca.checked_add(cb)?))
        }
        Sub => {
            let (ma, ca) = eval_affine(f, a, var, depth + 1)?;
            let (mb, cb) = eval_affine(f, b, var, depth + 1)?;
            Some((ma.checked_sub(mb)?, ca.checked_sub(cb)?))
        }
        Shl => {
            let sh = const_i64(f, b)?;
            if !(0..63).contains(&sh) {
                return None;
            }
            let (ma, ca) = eval_affine(f, a, var, depth + 1)?;
            let factor = 1i64.checked_shl(sh as u32)?;
            Some((ma.checked_mul(factor)?, ca.checked_mul(factor)?))
        }
        Mul => {
            if let Some(k) = const_i64(f, b) {
                let (ma, ca) = eval_affine(f, a, var, depth + 1)?;
                Some((ma.checked_mul(k)?, ca.checked_mul(k)?))
            } else if let Some(k) = const_i64(f, a) {
                let (mb, cb) = eval_affine(f, b, var, depth + 1)?;
                Some((mb.checked_mul(k)?, cb.checked_mul(k)?))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_add_tree(
    f: &Function,
    v: ValueId,
    leaves: &[(ValueId, StencilTerm)],
    seen: &mut u8,
) -> Option<AddTree> {
    for &(lv, term) in leaves {
        if v == lv {
            let bit = 1u8 << (term as u8);
            if (*seen & bit) != 0 {
                return None;
            }
            *seen |= bit;
            return Some(AddTree::Leaf(term));
        }
    }
    let i = def(f, v)?;
    if i.op != FAdd || i.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    let lt = match_add_tree(f, ValueId::new(a), leaves, seen)?;
    let rt = match_add_tree(f, ValueId::new(b), leaves, seen)?;
    Some(AddTree::Add(Box::new(lt), Box::new(rt)))
}

fn is_outside(f: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM) || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
}

fn analyze(f: &Function, g: &CfgInfo, loops: &LoopForest) -> Option<WavefrontPlan> {
    for outer in &loops.loops {
        if outer.children.len() != 1
            || outer.blocks.len() != 3
            || outer.latches.len() != 1
            || f.blocks[outer.header.index()].cold
            || outer.blocks.iter().any(|b| f.blocks[b.index()].region.is_valid())
        {
            continue;
        }
        let inner = &loops.loops[outer.children[0].index()];
        if inner.blocks.len() != 1 || inner.latches != [inner.header] {
            continue;
        }
        let outer_hdr = outer.header;
        let outer_latch = outer.latches[0];
        let inner_bb = inner.header;
        let outer_preds: Vec<BlockId> = g
            .preds(outer_hdr)
            .iter()
            .copied()
            .filter(|p| !outer.blocks.contains(p))
            .collect();
        if outer_preds.len() != 1 {
            continue;
        }
        let outer_pre = outer_preds[0];
        if f.blocks[outer_pre.index()].region.is_valid()
            || !matches!(
                f.insts[f.blocks[outer_pre.index()].last_inst.index()].op,
                Jump | Branch
            )
        {
            continue;
        }
        if outer_hdr == outer_latch || g.preds(outer_hdr).len() != 2 || g.preds(inner_bb).len() != 2
        {
            continue;
        }
        // Check outer_hdr jumps unconditionally to inner_bb.
        let oh_term = f.insts[f.blocks[outer_hdr.index()].last_inst.index()];
        if oh_term.op != Jump || BlockId::new(f.inst_raw_operands(&oh_term)[0]) != inner_bb {
            continue;
        }
        // Check outer_latch: `y_next = y + 1; icmp.slt y_next, y_end; br outer_hdr, outer_exit`.
        let ol_term = f.insts[f.blocks[outer_latch.index()].last_inst.index()];
        if ol_term.op != Branch {
            continue;
        }
        let &[olc, olt, ole] = f.inst_raw_operands(&ol_term) else {
            continue;
        };
        if BlockId::new(olt) != outer_hdr {
            continue;
        }
        let outer_exit = BlockId::new(ole);
        if outer.blocks.contains(&outer_exit) {
            continue;
        }
        let ol_cmp = def(f, ValueId::new(olc))?;
        if ol_cmp.op != ICmp || ol_cmp.aux != ICmpPred::Slt as u16 {
            continue;
        }
        let &[ol_l, ol_r] = f.inst_raw_operands(&ol_cmp) else {
            continue;
        };
        let Some(y_end) = const_i64(f, ValueId::new(ol_r)) else {
            continue;
        };
        let Some((ya, yb)) = bin_wrap(f, ValueId::new(ol_l), Add) else {
            continue;
        };
        let (y_val, y_step) = if const_i64(f, yb) == Some(1) {
            (ya, 1i64)
        } else if const_i64(f, ya) == Some(1) {
            (yb, 1i64)
        } else {
            continue;
        };
        let _ = y_step;
        // Outer header must have a single Phi `y`.
        let outer_phis: Vec<InstId> = f
            .block_insts(outer_hdr)
            .take_while(|id| f.insts[id.index()].op == Phi)
            .collect();
        if outer_phis.len() != 1 || f.insts[outer_phis[0].index()].result != y_val {
            continue;
        }
        let outer_iv_phi = outer_phis[0];
        let Some(y_init_v) = incoming(f, f.insts[outer_iv_phi.index()], outer_pre) else {
            continue;
        };
        if incoming(f, f.insts[outer_iv_phi.index()], outer_latch) != Some(ValueId::new(ol_l)) {
            continue;
        }
        let Some(y_init) = const_i64(f, y_init_v) else {
            continue;
        };
        if y_init < 1 || y_end - y_init < 4 {
            continue;
        }

        // Inner block: exactly 2 Phis (`x` and `left`), one `Store`, one `Branch` to `(inner_bb, outer_latch)`.
        let inner_phis: Vec<InstId> = f
            .block_insts(inner_bb)
            .take_while(|id| f.insts[id.index()].op == Phi)
            .collect();
        if inner_phis.len() != 2 {
            continue;
        }
        let in_term = f.insts[f.blocks[inner_bb.index()].last_inst.index()];
        if in_term.op != Branch {
            continue;
        }
        let &[ic_raw, it_raw, ie_raw] = f.inst_raw_operands(&in_term) else {
            continue;
        };
        if BlockId::new(it_raw) != inner_bb || BlockId::new(ie_raw) != outer_latch {
            continue;
        }
        let in_cmp = def(f, ValueId::new(ic_raw))?;
        if in_cmp.op != ICmp || in_cmp.aux != ICmpPred::Slt as u16 {
            continue;
        }
        let &[il, ir] = f.inst_raw_operands(&in_cmp) else {
            continue;
        };
        let Some(x_end) = const_i64(f, ValueId::new(ir)) else {
            continue;
        };
        let Some((xa, xb)) = bin_wrap(f, ValueId::new(il), Add) else {
            continue;
        };
        let x_val = if const_i64(f, xb) == Some(1) {
            xa
        } else if const_i64(f, xa) == Some(1) {
            xb
        } else {
            continue;
        };
        let (x_phi, left_phi) = if f.insts[inner_phis[0].index()].result == x_val {
            (inner_phis[0], inner_phis[1])
        } else if f.insts[inner_phis[1].index()].result == x_val {
            (inner_phis[1], inner_phis[0])
        } else {
            continue;
        };
        let Some(x_init_v) = incoming(f, f.insts[x_phi.index()], outer_hdr) else {
            continue;
        };
        if incoming(f, f.insts[x_phi.index()], inner_bb) != Some(ValueId::new(il)) {
            continue;
        }
        let Some(x_init) = const_i64(f, x_init_v) else {
            continue;
        };
        if x_init < 1 || x_end - x_init < 4 {
            continue;
        }
        let left_val = f.insts[left_phi.index()].result;
        if f.value_type(left_val) != Some(F) {
            continue;
        }
        let Some(left_init_v) = incoming(f, f.insts[left_phi.index()], outer_hdr) else {
            continue;
        };
        let Some(left_next_v) = incoming(f, f.insts[left_phi.index()], inner_bb) else {
            continue;
        };

        // Ensure no side effects except the single store in inner_bb and no outside-used defs.
        let mut stores = Vec::new();
        let mut bad = false;
        for &bb in &outer.blocks {
            for iid in f.block_insts(bb) {
                let inst = f.insts[iid.index()];
                match inst.op {
                    Store => {
                        if bb != inner_bb || inst.flags != InstFlags::NONE {
                            bad = true;
                        } else {
                            stores.push(iid);
                        }
                    }
                    Call | IndirectCall | TailCall | Invoke | AtomicLoad | AtomicStore
                    | AtomicRmw | AtomicCmpXchg | Fence | InlineAsm | InlineAsmBr | Trap => {
                        bad = true;
                    }
                    _ => {}
                }
            }
        }
        if bad || stores.len() != 1 {
            continue;
        }
        let store_inst = f.insts[stores[0].index()];
        let st_ops = f.inst_raw_operands(&store_inst);
        if st_ops.len() < 2 {
            continue;
        }
        let st_ptr = ValueId::new(st_ops[0]);
        let st_val = ValueId::new(st_ops[1]);
        if st_val != left_next_v {
            continue;
        }

        // Verify store pointer is `ptr_offset(row_ptr, x << 3)` where `row_ptr = ptr_offset(base, (y * stride) << 3)`.
        let Some((row_ptr, x_byte_off)) = binary_args(f, st_ptr, PtrOffset) else {
            continue;
        };
        if eval_affine(f, x_byte_off, x_val, 0) != Some((8, 0)) {
            continue;
        }
        let Some((base, row_byte_off)) = binary_args(f, row_ptr, PtrOffset) else {
            continue;
        };
        if !is_outside(f, outer, base) {
            continue;
        }
        let Some((row_byte_stride, 0)) = eval_affine(f, row_byte_off, y_val, 0) else {
            continue;
        };
        if row_byte_stride < 64 || (row_byte_stride % 8) != 0 {
            continue;
        }
        let stride = row_byte_stride / 8;
        if x_end + 1 > stride {
            continue;
        }

        // Verify `left_init_v` loads `base + ((y * stride + (x_init - 1)) * 8)` in `outer_hdr`.
        let Some(li_inst) = def(f, left_init_v) else {
            continue;
        };
        if li_inst.op != Load || li_inst.flags != InstFlags::NONE {
            continue;
        }
        let li_ptr = ValueId::new(f.inst_raw_operands(&li_inst)[0]);
        let Some((li_base, li_off)) = binary_args(f, li_ptr, PtrOffset) else {
            continue;
        };
        if li_base != base
            || eval_affine(f, li_off, y_val, 0) != Some((row_byte_stride, (x_init - 1) * 8))
        {
            continue;
        }

        // Verify `st_val = fmul(scale, sum_tree)` where `sum_tree` adds `left`, `right`, `up`, `down`.
        let Some(mul_inst) = def(f, st_val) else {
            continue;
        };
        if mul_inst.op != FMul || mul_inst.flags != InstFlags::NONE {
            continue;
        }
        let &[ma_raw, mb_raw] = f.inst_raw_operands(&mul_inst) else {
            continue;
        };
        let (ma, mb) = (ValueId::new(ma_raw), ValueId::new(mb_raw));
        let (scale, scale_lhs, sum_root) = if is_outside(f, outer, ma) {
            (ma, true, mb)
        } else if is_outside(f, outer, mb) {
            (mb, false, ma)
        } else {
            continue;
        };

        // Find the 3 neighbor loads off `st_ptr` (`+8`, `-row_byte_stride`, `+row_byte_stride`).
        let mut right_v = None;
        let mut up_v = None;
        let mut down_v = None;
        for iid in f.block_insts(inner_bb) {
            let inst = f.insts[iid.index()];
            if inst.op != Load || inst.flags != InstFlags::NONE || f.value_type(inst.result) != Some(F) {
                continue;
            }
            let ptr = ValueId::new(f.inst_raw_operands(&inst)[0]);
            let Some((pbase, poff)) = binary_args(f, ptr, PtrOffset) else {
                continue;
            };
            if pbase != st_ptr {
                continue;
            }
            let Some(disp) = const_i64(f, poff) else {
                continue;
            };
            if disp == 8 {
                right_v = Some(inst.result);
            } else if disp == -row_byte_stride {
                up_v = Some(inst.result);
            } else if disp == row_byte_stride {
                down_v = Some(inst.result);
            }
        }
        let (Some(right_v), Some(up_v), Some(down_v)) = (right_v, up_v, down_v) else {
            continue;
        };
        let leaves = [
            (left_val, StencilTerm::Left),
            (right_v, StencilTerm::Right),
            (up_v, StencilTerm::Up),
            (down_v, StencilTerm::Down),
        ];
        let mut seen = 0u8;
        let Some(tree) = match_add_tree(f, sum_root, &leaves, &mut seen) else {
            continue;
        };
        if seen != 0b1111 {
            continue;
        }

        // Verify no value defined inside the outer loop is used outside the outer loop.
        let mut outer_set = FxHashSet::default();
        for &bb in &outer.blocks {
            outer_set.insert(bb);
        }
        let mut escapes = false;
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if outer_set.contains(&bb) {
                continue;
            }
            for iid in f.block_insts(bb) {
                for_each_inst_value_use(f, &f.insts[iid.index()], |v| {
                    if let Some(m) = f.value_meta(v)
                        && !m.flags.contains(ValueFlags::IS_PARAM)
                        && outer_set.contains(&f.inst_links[m.def as usize].block)
                    {
                        escapes = true;
                    }
                });
            }
        }
        if escapes {
            continue;
        }

        return Some(WavefrontPlan {
            outer_pre,
            outer_hdr,
            outer_latch,
            outer_exit,
            outer_iv_phi,
            base,
            scale,
            scale_lhs,
            tree,
            y_init,
            y_end,
            x_init,
            x_end,
            stride,
        });
    }
    None
}

fn eval_tree(
    b: &mut FunctionBuilder<'_>,
    tree: &AddTree,
    left: ValueId,
    right: ValueId,
    up: ValueId,
    down: ValueId,
) -> ValueId {
    match tree {
        AddTree::Leaf(StencilTerm::Left) => left,
        AddTree::Leaf(StencilTerm::Right) => right,
        AddTree::Leaf(StencilTerm::Up) => up,
        AddTree::Leaf(StencilTerm::Down) => down,
        AddTree::Add(l, r) => {
            let lv = eval_tree(b, l, left, right, up, down);
            let rv = eval_tree(b, r, left, right, up, down);
            b.binop(FAdd, InstFlags::NONE, lv, rv)
        }
    }
}

fn load_at(b: &mut FunctionBuilder<'_>, row: ValueId, col: i64) -> ValueId {
    let p = if col == 0 {
        row
    } else {
        let off = b.const_int(I, (col * 8) as u64 as u128);
        b.ptr_offset(row, off)
    };
    b.load(p, F, 8)
}

#[allow(clippy::too_many_arguments)]
fn scalar_cell(
    b: &mut FunctionBuilder<'_>,
    plan: &WavefrontPlan,
    row: ValueId,
    col: i64,
    left: ValueId,
    right: ValueId,
    up: ValueId,
    down: ValueId,
) -> ValueId {
    let sum = eval_tree(b, &plan.tree, left, right, up, down);
    let res = if plan.scale_lhs {
        b.binop(FMul, InstFlags::NONE, plan.scale, sum)
    } else {
        b.binop(FMul, InstFlags::NONE, sum, plan.scale)
    };
    let off = b.const_int(I, (col * 8) as u64 as u128);
    let p = b.ptr_offset(row, off);
    b.store(p, res, 8);
    res
}

fn pack_v256_f64(
    b: &mut FunctionBuilder<'_>,
    v0: ValueId,
    v1: ValueId,
    v2: ValueId,
    v3: ValueId,
) -> ValueId {
    let lo_s = b.vec_splat(v0, V128);
    let lo = b.vec_insert_lane(lo_s, 1, v1);
    let hi_s = b.vec_splat(v2, V128);
    let hi = b.vec_insert_lane(hi_s, 1, v3);
    let e0 = b.vec_extract_lane(lo, 0);
    let e1 = b.vec_extract_lane(lo, 1);
    let e2 = b.vec_extract_lane(hi, 0);
    let e3 = b.vec_extract_lane(hi, 1);
    let z = b.const_zero(V256);
    let r0 = b.vec_insert_lane(z, 0, e0);
    let r1 = b.vec_insert_lane(r0, 1, e1);
    let r2 = b.vec_insert_lane(r1, 2, e2);
    b.vec_insert_lane(r2, 3, e3)
}

fn transform(f: &mut Function, plan: WavefrontPlan) {
    let num_strips = (plan.y_end - plan.y_init) / 4;
    let y_wf_end = plan.y_init + num_strips * 4;
    let has_tail_rows = y_wf_end < plan.y_end;
    let row_bytes = plan.stride * 8;
    let x0 = plan.x_init;
    let x1 = plan.x_end;

    let mut b = FunctionBuilder::new(f);
    let wf_pre = b.create_block();
    let wf_outer_hdr = b.create_block();
    let wf_inner = b.create_block();
    let wf_outer_latch = b.create_block();

    // Preheader: splat scale and compute constants once across all 4-row strips.
    b.switch_to_block(wf_pre);
    let v_scale = b.vec_splat(plan.scale, V256);
    let c_y_init = b.const_int(I, plan.y_init as u64 as u128);
    let c_y_step = b.const_int(I, 4);
    let c_y_wf_end = b.const_int(I, y_wf_end as u64 as u128);
    let c_row_bytes = b.const_int(I, row_bytes as u64 as u128);
    let c_neg_row_bytes = b.const_int(I, (-row_bytes) as u64 as u128);
    let c_row_bytes_2 = b.const_int(I, (row_bytes * 2) as u64 as u128);
    let c_row_bytes_3 = b.const_int(I, (row_bytes * 3) as u64 as u128);
    let c_row_bytes_4 = b.const_int(I, (row_bytes * 4) as u64 as u128);
    let c_t_init = b.const_int(I, ((x0 + 3) * 8) as u64 as u128);
    let c_t_end = b.const_int(I, (x1 * 8) as u64 as u128);
    let c_8 = b.const_int(I, 8);
    let c_neg_8 = b.const_int(I, (-8i64) as u64 as u128);
    let c_neg_16 = b.const_int(I, (-16i64) as u64 as u128);
    let c_neg_24 = b.const_int(I, (-24i64) as u64 as u128);
    b.jump(wf_outer_hdr);

    // Outer 4-row strip header + 6-cell anti-diagonal prologue.
    b.switch_to_block(wf_outer_hdr);
    let (y_phi_id, y_val) = b.phi(I, &[(wf_pre, c_y_init)]);
    let row0_off = b.mul(y_val, c_row_bytes);
    let row0 = b.ptr_offset(plan.base, row0_off);
    let row_up = b.ptr_offset(row0, c_neg_row_bytes);
    let row1 = b.ptr_offset(row0, c_row_bytes);
    let row2 = b.ptr_offset(row0, c_row_bytes_2);
    let row3 = b.ptr_offset(row0, c_row_bytes_3);
    let row_dn = b.ptr_offset(row0, c_row_bytes_4);

    // Row 0: x = x0, x0+1, x0+2
    let a0_0 = load_at(&mut b, row0, x0 - 1);
    let r0_1 = load_at(&mut b, row0, x0 + 1);
    let u0_1 = load_at(&mut b, row_up, x0);
    let d0_1 = load_at(&mut b, row1, x0);
    let a0_1 = scalar_cell(&mut b, &plan, row0, x0, a0_0, r0_1, u0_1, d0_1);

    let r0_2 = load_at(&mut b, row0, x0 + 2);
    let u0_2 = load_at(&mut b, row_up, x0 + 1);
    let d0_2 = load_at(&mut b, row1, x0 + 1);
    let a0_2 = scalar_cell(&mut b, &plan, row0, x0 + 1, a0_1, r0_2, u0_2, d0_2);

    let r0_3 = load_at(&mut b, row0, x0 + 3);
    let u0_3 = load_at(&mut b, row_up, x0 + 2);
    let d0_3 = load_at(&mut b, row1, x0 + 2);
    let a0_3 = scalar_cell(&mut b, &plan, row0, x0 + 2, a0_2, r0_3, u0_3, d0_3);

    // Row 1: x = x0, x0+1 (up = a0_1, a0_2)
    let a1_0 = load_at(&mut b, row1, x0 - 1);
    let d1_1 = load_at(&mut b, row2, x0);
    let a1_1 = scalar_cell(&mut b, &plan, row1, x0, a1_0, d0_2, a0_1, d1_1);

    let d1_2 = load_at(&mut b, row2, x0 + 1);
    let a1_2 = scalar_cell(&mut b, &plan, row1, x0 + 1, a1_1, d0_3, a0_2, d1_2);

    // Row 2: x = x0 (up = a1_1)
    let a2_0 = load_at(&mut b, row2, x0 - 1);
    let d2_1 = load_at(&mut b, row3, x0);
    let a2_1 = scalar_cell(&mut b, &plan, row2, x0, a2_0, d1_2, a1_1, d2_1);

    // Row 3 boundary: a[y+3, x0-1]
    let a3_0 = load_at(&mut b, row3, x0 - 1);
    let v_left_init = pack_v256_f64(&mut b, a0_3, a1_2, a2_1, a3_0);
    b.jump(wf_inner);

    // Inner 4-wide AVX2 wavefront loop: t_bytes from (x0+3)*8 to (x1-1)*8 step 8.
    b.switch_to_block(wf_inner);
    let (t_phi_id, t_off) = b.phi(I, &[(wf_outer_hdr, c_t_init)]);
    let (vl_phi_id, v_left) = b.phi(V256, &[(wf_outer_hdr, v_left_init)]);

    // 6 scalar loads for 4 cells:
    //   u0 = a[y-1, t], r0 = a[y, t+1], r1 = a[y+1, t] (= d0),
    //   r2 = a[y+2, t-1] (= d1), r3 = a[y+3, t-2] (= d2), d3 = a[y+4, t-3].
    let p_u0 = b.ptr_offset(row_up, t_off);
    let u0 = b.load(p_u0, F, 8);
    let p_c0 = b.ptr_offset(row0, t_off);
    let p_r0 = b.ptr_offset(p_c0, c_8);
    let r0 = b.load(p_r0, F, 8);
    let p_r1 = b.ptr_offset(row1, t_off);
    let r1 = b.load(p_r1, F, 8);
    let p_c1 = b.ptr_offset(p_r1, c_neg_8);
    let p_r2_base = b.ptr_offset(row2, t_off);
    let p_r2 = b.ptr_offset(p_r2_base, c_neg_8);
    let r2 = b.load(p_r2, F, 8);
    let p_c2 = b.ptr_offset(p_r2_base, c_neg_16);
    let p_r3_base = b.ptr_offset(row3, t_off);
    let p_r3 = b.ptr_offset(p_r3_base, c_neg_16);
    let r3 = b.load(p_r3, F, 8);
    let p_c3 = b.ptr_offset(p_r3_base, c_neg_24);
    let p_d3_base = b.ptr_offset(row_dn, t_off);
    let p_d3 = b.ptr_offset(p_d3_base, c_neg_24);
    let d3 = b.load(p_d3, F, 8);

    // Pack v_right = [r0, r1, r2, r3], v_down = [r1, r2, r3, d3], v_up = [u0, L0, L1, L2].
    let v_right = pack_v256_f64(&mut b, r0, r1, r2, r3);
    let v_d3 = b.vec_splat(d3, V256);
    let perm_r = b.vec_shuffle(v_right, v_right, &[1, 2, 3, 3]);
    let v_down = b.vec_shuffle(perm_r, v_d3, &[0, 1, 2, 7]);
    let v_u0 = b.vec_splat(u0, V256);
    let perm_l = b.vec_shuffle(v_left, v_left, &[0, 0, 1, 2]);
    let v_up = b.vec_shuffle(v_u0, perm_l, &[0, 5, 6, 7]);

    let v_sum = eval_tree(&mut b, &plan.tree, v_left, v_right, v_up, v_down);
    let v_res = if plan.scale_lhs {
        b.binop(FMul, InstFlags::NONE, v_scale, v_sum)
    } else {
        b.binop(FMul, InstFlags::NONE, v_sum, v_scale)
    };

    // Store all 4 updated diagonal cells.
    let s0 = b.vec_extract_lane(v_res, 0);
    let s1 = b.vec_extract_lane(v_res, 1);
    let s2 = b.vec_extract_lane(v_res, 2);
    let s3 = b.vec_extract_lane(v_res, 3);
    b.store(p_c0, s0, 8);
    b.store(p_c1, s1, 8);
    b.store(p_c2, s2, 8);
    b.store(p_c3, s3, 8);

    let t_next = b.add(t_off, c_8);
    b.add_phi_incoming(t_phi_id, wf_inner, t_next);
    b.add_phi_incoming(vl_phi_id, wf_inner, v_res);
    let t_more = b.icmp(ICmpPred::Slt, t_next, c_t_end);
    b.branch(t_more, wf_inner, wf_outer_latch);

    // Outer strip epilogue: finish the trailing 6 corner cells.
    b.switch_to_block(wf_outer_latch);
    let l0 = b.vec_extract_lane(v_res, 0);
    let l1 = b.vec_extract_lane(v_res, 1);
    let l2 = b.vec_extract_lane(v_res, 2);
    let l3 = b.vec_extract_lane(v_res, 3);

    // Row 1: x = x1 - 1
    let r1_e = load_at(&mut b, row1, x1);
    let d1_e = load_at(&mut b, row2, x1 - 1);
    let e1_0 = scalar_cell(&mut b, &plan, row1, x1 - 1, l1, r1_e, l0, d1_e);

    // Row 2: x = x1 - 2, x1 - 1
    let d2_e0 = load_at(&mut b, row3, x1 - 2);
    let e2_0 = scalar_cell(&mut b, &plan, row2, x1 - 2, l2, d1_e, l1, d2_e0);
    let r2_e1 = load_at(&mut b, row2, x1);
    let d2_e1 = load_at(&mut b, row3, x1 - 1);
    let e2_1 = scalar_cell(&mut b, &plan, row2, x1 - 1, e2_0, r2_e1, e1_0, d2_e1);

    // Row 3: x = x1 - 3, x1 - 2, x1 - 1
    let d3_e0 = load_at(&mut b, row_dn, x1 - 3);
    let e3_0 = scalar_cell(&mut b, &plan, row3, x1 - 3, l3, d2_e0, l2, d3_e0);
    let d3_e1 = load_at(&mut b, row_dn, x1 - 2);
    let e3_1 = scalar_cell(&mut b, &plan, row3, x1 - 2, e3_0, d2_e1, e2_0, d3_e1);
    let r3_e2 = load_at(&mut b, row3, x1);
    let d3_e2 = load_at(&mut b, row_dn, x1 - 1);
    let _e3_2 = scalar_cell(&mut b, &plan, row3, x1 - 1, e3_1, r3_e2, e2_1, d3_e2);

    let y_next = b.add(y_val, c_y_step);
    b.add_phi_incoming(y_phi_id, wf_outer_latch, y_next);
    let y_more = b.icmp(ICmpPred::Slt, y_next, c_y_wf_end);
    let after_wf = if has_tail_rows {
        plan.outer_hdr
    } else {
        plan.outer_exit
    };
    b.branch(y_more, wf_outer_hdr, after_wf);

    // Redirect outer preheader -> wf_pre, and wire remainder rows into original scalar outer_hdr.
    replace_terminator_target(f, plan.outer_pre, plan.outer_hdr, wf_pre);
    if has_tail_rows {
        rename_phi_pred(f, plan.outer_hdr, plan.outer_pre, wf_outer_latch);
        let ops = f.inst_raw_operands(&f.insts[plan.outer_iv_phi.index()]).to_vec();
        let mut new_ops = ops;
        for pair in new_ops.as_chunks_mut::<2>().0 {
            if pair[0] == wf_outer_latch.raw() {
                pair[1] = c_y_wf_end.raw();
            }
        }
        let (ops_start, ops_len) = f.push_operands(&new_ops);
        f.insts[plan.outer_iv_phi.index()].ops_start = ops_start;
        f.insts[plan.outer_iv_phi.index()].ops_len = ops_len;
    } else {
        remove_phi_incoming(f, plan.outer_hdr, plan.outer_pre);
        // Disconnect the now-unreachable scalar loop from `outer_exit` so `outer_exit` Phis match CFG preds.
        let ol_term = f.blocks[plan.outer_latch.index()].last_inst;
        let (ops_start, ops_len) = f.push_operands(&[plan.outer_hdr.raw()]);
        f.insts[ol_term.index()] = Inst {
            op: Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        };
        rename_phi_pred(f, plan.outer_exit, plan.outer_latch, wf_outer_latch);
    }
}

pub(crate) fn run(f: &mut Function) -> bool {
    if f.blocks.len() < 4 || !f.insts.iter().any(|i| i.op == FMul) {
        return false;
    }
    let mut cache = FunctionAnalysisCache::new();
    let cfg = cache.cfg(f).clone();
    let loops = cache.loop_forest(f).clone();
    let Some(plan) = analyze(f, &cfg, &loops) else {
        return false;
    };
    transform(f, plan);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn wavefront_4x_gauss_seidel_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "gs_9x9",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let seed = fb.param(0);
            let entry = fb.create_block();
            let init_lp = fb.create_block();
            let outer_pre = fb.create_block();
            let outer_hdr = fb.create_block();
            let inner_bb = fb.create_block();
            let outer_latch = fb.create_block();
            let sum_lp = fb.create_block();
            let exit = fb.create_block();

            let buf_slot = fb.create_slot(160 * 8, 8);

            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(buf_slot);
            let c0 = fb.const_int(I, 0);
            let c1 = fb.const_int(I, 1);
            let c3 = fb.const_int(I, 3);
            let c4 = fb.const_int(I, 4);
            let c8 = fb.const_int(I, 8);
            let c9 = fb.const_int(I, 9);
            let c10 = fb.const_int(I, 10);
            let c160 = fb.const_int(I, 160);
            let c_neg128 = fb.const_int(I, (-128i64) as u64 as u128);
            let c_pos128 = fb.const_int(I, 128);
            let c_scale = fb.const_f64(0.25);
            let c_div = fb.const_f64(13.0);
            fb.jump(init_lp);

            fb.switch_to_block(init_lp);
            let (ii_id, ii) = fb.phi(I, &[(entry, c0)]);
            let x = fb.add(ii, seed);
            let xf = fb.cast(SIToFP, x, F);
            let vf = fb.binop(FDiv, InstFlags::NONE, xf, c_div);
            let ioff = fb.binop(Shl, InstFlags::NONE, ii, c3);
            let ip = fb.ptr_offset(base, ioff);
            fb.store(ip, vf, 8);
            let ii_n = fb.add(ii, c1);
            fb.add_phi_incoming(ii_id, init_lp, ii_n);
            let im = fb.icmp(ICmpPred::Slt, ii_n, c160);
            fb.branch(im, init_lp, outer_pre);

            fb.switch_to_block(outer_pre);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (y_id, y) = fb.phi(I, &[(outer_pre, c1)]);
            let row_idx = fb.binop(Shl, InstFlags::NONE, y, c4);
            let row_off = fb.binop(Shl, InstFlags::NONE, row_idx, c3);
            let row_ptr = fb.ptr_offset(base, row_off);
            let left0 = fb.load(row_ptr, F, 8);
            fb.jump(inner_bb);

            fb.switch_to_block(inner_bb);
            let (x_id, xv) = fb.phi(I, &[(outer_hdr, c1)]);
            let (l_id, lv) = fb.phi(F, &[(outer_hdr, left0)]);
            let xn = fb.add(xv, c1);
            let xoff = fb.binop(Shl, InstFlags::NONE, xv, c3);
            let p = fb.ptr_offset(row_ptr, xoff);
            let pr = fb.ptr_offset(p, c8);
            let rv = fb.load(pr, F, 8);
            let s1 = fb.binop(FAdd, InstFlags::NONE, lv, rv);
            let pu = fb.ptr_offset(p, c_neg128);
            let uv = fb.load(pu, F, 8);
            let s2 = fb.binop(FAdd, InstFlags::NONE, s1, uv);
            let pd = fb.ptr_offset(p, c_pos128);
            let dv = fb.load(pd, F, 8);
            let s3 = fb.binop(FAdd, InstFlags::NONE, s2, dv);
            let res = fb.binop(FMul, InstFlags::NONE, c_scale, s3);
            fb.store(p, res, 8);
            fb.add_phi_incoming(x_id, inner_bb, xn);
            fb.add_phi_incoming(l_id, inner_bb, res);
            let xm = fb.icmp(ICmpPred::Slt, xn, c10);
            fb.branch(xm, inner_bb, outer_latch);

            fb.switch_to_block(outer_latch);
            let yn = fb.add(y, c1);
            fb.add_phi_incoming(y_id, outer_latch, yn);
            let ym = fb.icmp(ICmpPred::Slt, yn, c9);
            fb.branch(ym, outer_hdr, sum_lp);

            fb.switch_to_block(sum_lp);
            let (si_id, si) = fb.phi(I, &[(outer_latch, c0)]);
            let (h_id, h) = fb.phi(I, &[(outer_latch, c0)]);
            let soff = fb.binop(Shl, InstFlags::NONE, si, c3);
            let sp = fb.ptr_offset(base, soff);
            let sv = fb.load(sp, F, 8);
            let sb = fb.cast(Bitcast, sv, I);
            let h1 = fb.binop(Xor, InstFlags::NONE, h, sb);
            let h2 = fb.add(h1, sb);
            let si_n = fb.add(si, c1);
            fb.add_phi_incoming(si_id, sum_lp, si_n);
            fb.add_phi_incoming(h_id, sum_lp, h2);
            let sm = fb.icmp(ICmpPred::Slt, si_n, c160);
            fb.branch(sm, sum_lp, exit);

            fb.switch_to_block(exit);
            fb.ret(&[h2]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        assert!(run(&mut after.functions[0]));
        after.functions[0].recompute_cfg();
        verify_module(&after).unwrap();
        diff_check_module(&before, &after, fid, &[InterpValue::i64(17)], InterpConfig::default())
            .unwrap();
    }
}
