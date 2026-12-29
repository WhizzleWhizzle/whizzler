//! NEON 8/16-byte hex-encode loop vectorization and shifted-IV constant byte-copy folding
//! (`hex_encode_simd`).
//!
//! 1. **Hex-encode vectorization**: recognizes single-block `for i in 0..N` loops reading
//!    `b = src[i]` and storing `hex(b >> 4)` to `dst[2*i]` and `hex(b & 0xf)` to `dst[2*i + 1]`
//!    (exhaustively verified across all 256 byte values against lowercase/uppercase hex ASCII),
//!    when `src` and `dst` are statically `NoAlias`.
//!    - For exact `N == 16` (e.g. `uuid::Uuid::LowerHex::fmt`, 128-bit IDs), replaces the
//!      entire 16-iteration scalar loop with 8 straight-line NEON instructions (`ldr q; ushr #4;
//!      and #0xf; tbl; tbl; zip1; zip2; stp q, q`).
//!    - Handle exact 8-byte inputs and 8-byte tails with one interleaved lookup.
//!      Recognize guarded Vec pushes before and after append batching, retaining
//!      their original growth and unwind paths for the scalar fallback.
//! 2. **Shifted constant-trip byte-copy loop folding**: recognizes `for i in start..end`
//!    (`4 <= end - start <= 1024`) copying `dst[i + dst_off] = src[i + src_off]` with static
//!    `NoAlias` and lowers it to a single `Opcode::Memcpy`, unlocking DSE of dead zero-inits.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, ShuffleMask,
    TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::alias::{
    alias_decomposed_with_param_safe, compute_escape_map, compute_noalias_param_safe,
    decompose_ptr,
};
use crate::analysis::{AliasResult, CfgInfo, EscapeKind, LoopInfo};
use crate::passes::util::{
    const_int_of, mask_bits, replace_all_uses_with, replace_terminator_target, resolve_rodata_ptr,
    sign_extend_bits,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

const HEX_LOWER: [u8; 16] = *b"0123456789abcdef";
const HEX_UPPER: [u8; 16] = *b"0123456789ABCDEF";
const ZIP1_16B: [u8; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
const ZIP2_16B: [u8; 16] = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];

fn def_inst(func: &Function, v: ValueId) -> Option<Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

fn is_inv(func: &Function, v: ValueId, bb: BlockId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let idx = meta.def as usize;
    idx < func.inst_links.len() && func.inst_links[idx].block != bb
}

fn match_add_const(func: &Function, v: ValueId, base: ValueId) -> Option<i64> {
    if v == base {
        return Some(0);
    }
    let inst = def_inst(func, v)?;
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Add => {
            if a == base {
                const_int_of(func, b).map(|(c, w)| sign_extend_bits(c, w) as i64)
            } else if b == base {
                const_int_of(func, a).map(|(c, w)| sign_extend_bits(c, w) as i64)
            } else {
                None
            }
        }
        Opcode::Sub if a == base => {
            const_int_of(func, b).map(|(c, w)| -(sign_extend_bits(c, w) as i64))
        }
        _ => None,
    }
}

/// Matches `PtrOffset(base, idx + off)` (including `PtrOffset(PtrOffset(base, idx), off)`).
fn match_indexed_ptr(func: &Function, ptr: ValueId, idx: ValueId, bb: BlockId) -> Option<(ValueId, i64)> {
    let inst = def_inst(func, ptr)?;
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (base, off_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if is_inv(func, base, bb)
        && let Some(off) = match_add_const(func, off_v, idx)
    {
        return Some((base, off));
    }
    if let Some((c, w)) = const_int_of(func, off_v)
        && let Some((inner_base, inner_off)) = match_indexed_ptr(func, base, idx, bb)
    {
        return Some((inner_base, inner_off.checked_add(sign_extend_bits(c, w) as i64)?));
    }
    None
}

/// Matches `2 * idx + off` where `off in {0, 1}` (via `Shl(idx, 1)`, `Add(idx, idx)`, or `Mul(idx, 2)`).
fn match_twice_idx(func: &Function, v: ValueId, idx: ValueId) -> Option<u64> {
    let is_2i = |cand: ValueId| -> bool {
        let Some(inst) = def_inst(func, cand) else {
            return false;
        };
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            return false;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        match inst.op {
            Opcode::Shl => a == idx && const_int_of(func, b).is_some_and(|(c, _)| c == 1),
            Opcode::Add => a == idx && b == idx,
            Opcode::Mul => {
                (a == idx && const_int_of(func, b).is_some_and(|(c, _)| c == 2))
                    || (b == idx && const_int_of(func, a).is_some_and(|(c, _)| c == 2))
            }
            _ => false,
        }
    };
    if is_2i(v) {
        return Some(0);
    }
    let inst = def_inst(func, v)?;
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if matches!(inst.op, Opcode::Add | Opcode::Or) {
        if is_2i(a) && const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
            return Some(1);
        }
        if is_2i(b) && const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
            return Some(1);
        }
    }
    None
}

fn match_dst_2i_ptr(func: &Function, ptr: ValueId, idx: ValueId, bb: BlockId) -> Option<(ValueId, u64)> {
    let inst = def_inst(func, ptr)?;
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (base, off_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if is_inv(func, base, bb)
        && let Some(lane) = match_twice_idx(func, off_v, idx)
    {
        return Some((base, lane));
    }
    if const_int_of(func, off_v).is_some_and(|(c, _)| c == 1)
        && let Some((inner_base, 0)) = match_dst_2i_ptr(func, base, idx, bb)
    {
        return Some((inner_base, 1));
    }
    None
}

fn is_rodata_lut_load(func: &Function, module: Option<&Module>, ptr: ValueId) -> bool {
    let Some(m) = module else {
        return false;
    };
    let Some(pinst) = def_inst(func, ptr) else {
        return false;
    };
    if pinst.op != Opcode::PtrOffset {
        return false;
    }
    let pops = func.inst_raw_operands(&pinst);
    if pops.len() < 2 {
        return false;
    }
    let Some((data_id, _)) = resolve_rodata_ptr(func, ValueId::new(pops[0])) else {
        return false;
    };
    let Some(dobj) = m.data_object(data_id) else {
        return false;
    };
    !dobj.writable && dobj.section == wz_ir::DataSection::Rodata && dobj.relocs.is_empty()
}

fn eval_byte_expr(
    func: &Function,
    module: Option<&Module>,
    v: ValueId,
    byte_val: ValueId,
    b: u8,
    memo: &mut FxHashMap<ValueId, (u128, u8)>,
    depth: u8,
) -> Option<(u128, u8)> {
    if depth > 16 {
        return None;
    }
    if v == byte_val {
        return Some((u128::from(b), 8));
    }
    if let Some(&c) = memo.get(&v) {
        return Some(c);
    }
    if let Some((c, w)) = const_int_of(func, v) {
        let r = (mask_bits(c, w), w);
        memo.insert(v, r);
        return Some(r);
    }
    let inst = def_inst(func, v)?;
    let out_w = func.value_type(v)?.int_bits()?;
    let ops = func.inst_raw_operands(&inst);
    let mut ev = |raw: u32| eval_byte_expr(func, module, ValueId::new(raw), byte_val, b, memo, depth + 1);
    let r = match inst.op {
        Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && out_w == 8 && !ops.is_empty() => {
            let m = module?;
            let pinst = def_inst(func, ValueId::new(ops[0]))?;
            if pinst.op != Opcode::PtrOffset {
                return None;
            }
            let pops = func.inst_raw_operands(&pinst);
            if pops.len() < 2 {
                return None;
            }
            let (data_id, base_off) = resolve_rodata_ptr(func, ValueId::new(pops[0]))?;
            let dobj = m.data_object(data_id)?;
            if dobj.writable
                || dobj.section != wz_ir::DataSection::Rodata
                || !dobj.relocs.is_empty()
            {
                return None;
            }
            let (idx, _) = ev(pops[1])?;
            let off = base_off.checked_add(usize::try_from(idx).ok()?)?;
            (u128::from(*dobj.bytes.get(off)?), 8)
        }
        Opcode::ZExt if ops.len() == 1 => {
            let (x, xw) = ev(ops[0])?;
            (mask_bits(x, xw), out_w)
        }
        Opcode::SExt if ops.len() == 1 => {
            let (x, xw) = ev(ops[0])?;
            (mask_bits(sign_extend_bits(x, xw) as u128, out_w), out_w)
        }
        Opcode::Trunc if ops.len() == 1 => (mask_bits(ev(ops[0])?.0, out_w), out_w),
        Opcode::Add if ops.len() >= 2 => (mask_bits(ev(ops[0])?.0.wrapping_add(ev(ops[1])?.0), out_w), out_w),
        Opcode::Sub if ops.len() >= 2 => (mask_bits(ev(ops[0])?.0.wrapping_sub(ev(ops[1])?.0), out_w), out_w),
        Opcode::And if ops.len() >= 2 => (mask_bits(ev(ops[0])?.0 & ev(ops[1])?.0, out_w), out_w),
        Opcode::Or if ops.len() >= 2 => (mask_bits(ev(ops[0])?.0 | ev(ops[1])?.0, out_w), out_w),
        Opcode::Xor if ops.len() >= 2 => (mask_bits(ev(ops[0])?.0 ^ ev(ops[1])?.0, out_w), out_w),
        Opcode::LShr if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            if y >= u128::from(out_w) {
                return None;
            }
            (mask_bits(mask_bits(x, out_w) >> (y as u32), out_w), out_w)
        }
        Opcode::Shl if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            if y >= u128::from(out_w) {
                return None;
            }
            (mask_bits(x << (y as u32), out_w), out_w)
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let ((x, xw), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            let (ux, uy) = (mask_bits(x, xw), mask_bits(y, xw));
            let (sx, sy) = (sign_extend_bits(ux, xw), sign_extend_bits(uy, xw));
            let hit = match pred {
                ICmpPred::Eq => ux == uy,
                ICmpPred::Ne => ux != uy,
                ICmpPred::Ult => ux < uy,
                ICmpPred::Ule => ux <= uy,
                ICmpPred::Ugt => ux > uy,
                ICmpPred::Uge => ux >= uy,
                ICmpPred::Slt => sx < sy,
                ICmpPred::Sle => sx <= sy,
                ICmpPred::Sgt => sx > sy,
                ICmpPred::Sge => sx >= sy,
            };
            (u128::from(hit), 1)
        }
        Opcode::Select if ops.len() >= 3 => {
            let (c, _) = ev(ops[0])?;
            let (val, _) = ev(if (c & 1) != 0 { ops[1] } else { ops[2] })?;
            (mask_bits(val, out_w), out_w)
        }
        _ => return None,
    };
    memo.insert(v, r);
    Some(r)
}

fn verify_hex_table(
    func: &Function,
    module: Option<&Module>,
    byte_val: ValueId,
    hi_v: ValueId,
    lo_v: ValueId,
) -> Option<[u8; 16]> {
    let mut memo = FxHashMap::default();
    let mut is_lower = true;
    let mut is_upper = true;
    for b in 0u8..=255 {
        memo.clear();
        let (hv, _) = eval_byte_expr(func, module, hi_v, byte_val, b, &mut memo, 0)?;
        let (lv, _) = eval_byte_expr(func, module, lo_v, byte_val, b, &mut memo, 0)?;
        let (hb, lb) = ((hv & 0xff) as u8, (lv & 0xff) as u8);
        let (hi_nib, lo_nib) = (usize::from(b >> 4), usize::from(b & 0x0f));
        if hb != HEX_LOWER[hi_nib] || lb != HEX_LOWER[lo_nib] {
            is_lower = false;
        }
        if hb != HEX_UPPER[hi_nib] || lb != HEX_UPPER[lo_nib] {
            is_upper = false;
        }
        if !is_lower && !is_upper {
            return None;
        }
    }
    if is_lower {
        Some(HEX_LOWER)
    } else if is_upper {
        Some(HEX_UPPER)
    } else {
        None
    }
}

fn has_live_out_defs(func: &Function, bb: BlockId, allowed_live_out: ValueId) -> bool {
    let mut defs: FxHashSet<ValueId> = FxHashSet::default();
    for iid in func.block_insts(bb) {
        let r = func.insts[iid.index()].result;
        if r.is_valid() && r != allowed_live_out {
            defs.insert(r);
        }
    }
    for bi in 0..func.blocks.len() {
        let ob = BlockId::from_usize(bi);
        if ob == bb {
            continue;
        }
        for iid in func.block_insts(ob) {
            let inst = func.insts[iid.index()];
            let mut escaped = false;
            crate::passes::util::for_each_inst_value_use(func, &inst, |v| {
                if defs.contains(&v) {
                    escaped = true;
                }
            });
            if escaped {
                return true;
            }
        }
    }
    false
}

struct HexEncodeLoop {
    pre: BlockId,
    bb: BlockId,
    exit: BlockId,
    i_phi_iid: InstId,
    i_next: ValueId,
    src: ValueId,
    dst: ValueId,
    bound: ValueId,
    const_trip: Option<u64>,
    hex_tbl: [u8; 16],
    push: Option<Push>,
}

struct Push {
    latch: BlockId,
    init: ValueId,
    pointer_iv: bool,
}

struct ShiftedCopyLoop {
    bb: BlockId,
    exit: BlockId,
    i_next: ValueId,
    src: ValueId,
    src_off: i64,
    dst: ValueId,
    dst_off: i64,
    start_c: u64,
    end_c: u64,
}

fn match_single_block_counted_iv(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
) -> Option<(BlockId, BlockId, BlockId, InstId, ValueId, ValueId, ValueId, ValueId, Option<u64>)> {
    if !lp.children.is_empty() || lp.blocks.len() != 1 {
        return None;
    }
    let bb = lp.header;
    if bb.index() == 0 || func.blocks[bb.index()].cold {
        return None;
    }
    let preds = cfg_info.preds(bb);
    if preds.len() != 2 || !preds.contains(&bb) {
        return None;
    }
    let pre = preds.iter().copied().find(|&p| p != bb)?;
    let pre_last = func.blocks[pre.index()].last_inst;
    if pre_last.is_invalid()
        || !matches!(func.insts[pre_last.index()].op, Opcode::Jump | Opcode::Branch)
    {
        return None;
    }
    // Single Phi `i_phi: I64`.
    let mut phis = func
        .block_insts(bb)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi);
    let i_phi_iid = phis.next()?;
    if phis.next().is_some() {
        return None;
    }
    let i_phi = func.insts[i_phi_iid.index()].result;
    if func.value_type(i_phi) != Some(TypeId::I64) {
        return None;
    }
    let incs = func.phi_incomings(&func.insts[i_phi_iid.index()]);
    let init_v = incs.iter().find(|&&(p, _)| p == pre)?.1;
    let i_next = incs.iter().find(|&&(p, _)| p == bb)?.1;
    if match_add_const(func, i_next, i_phi) != Some(1) {
        return None;
    }

    let last = func.blocks[bb.index()].last_inst;
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let (bt, bf) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
    let (exit, cont_on_true) = if bt == bb && bf != bb {
        (bf, true)
    } else if bf == bb && bt != bb {
        (bt, false)
    } else {
        return None;
    };
    let cinst = def_inst(func, ValueId::new(tops[0]))?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let mut pred = ICmpPred::from_u16(cinst.aux)?;
    if !cont_on_true {
        pred = match pred {
            ICmpPred::Eq => ICmpPred::Ne,
            ICmpPred::Ne => ICmpPred::Eq,
            ICmpPred::Ult => ICmpPred::Uge,
            ICmpPred::Uge => ICmpPred::Ult,
            ICmpPred::Ugt => ICmpPred::Ule,
            ICmpPred::Ule => ICmpPred::Ugt,
            _ => return None,
        };
    }
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return None;
    }
    let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let (bound, inclusive) = if lhs == i_next && matches!(pred, ICmpPred::Ult | ICmpPred::Ne) {
        (rhs, false)
    } else if rhs == i_next && matches!(pred, ICmpPred::Ugt | ICmpPred::Ne) {
        (lhs, false)
    } else if lhs == i_next && pred == ICmpPred::Ule {
        (rhs, true)
    } else if rhs == i_next && pred == ICmpPred::Uge {
        (lhs, true)
    } else {
        return None;
    };
    let bound_const = const_int_of(func, bound).and_then(|(c, _)| {
        let v = u64::try_from(c).ok()?;
        if inclusive { v.checked_add(1) } else { Some(v) }
    });
    if inclusive && bound_const.is_none() {
        return None;
    }
    if bound_const.is_none() && !is_inv(func, bound, bb) {
        return None;
    }
    Some((pre, bb, exit, i_phi_iid, i_phi, init_v, i_next, bound, bound_const))
}

fn match_hex_or_copy(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    escapes: &[EscapeKind],
    param_safe: &[bool],
) -> Option<Result<HexEncodeLoop, ShiftedCopyLoop>> {
    let (pre, bb, exit, i_phi_iid, i_phi, init_v, i_next, bound, bound_const) =
        match_single_block_counted_iv(func, cfg_info, lp)?;
    let (start_raw, _) = const_int_of(func, init_v)?;
    let start_c = u64::try_from(start_raw).ok()?;

    let mut loads = Vec::new();
    let mut stores = Vec::new();
    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE)
                    || func.value_type(inst.result) != Some(TypeId::I8)
                {
                    return None;
                }
                let ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
                if !is_rodata_lut_load(func, module, ptr) {
                    loads.push((inst.result, ptr));
                }
            }
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 || func.value_type(ValueId::new(ops[1])) != Some(TypeId::I8) {
                    return None;
                }
                stores.push((ValueId::new(ops[0]), ValueId::new(ops[1])));
            }
            Opcode::Phi
            | Opcode::Branch
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::Bitcast
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::PtrOffset
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::ICmp
            | Opcode::Select => {}
            _ => return None,
        }
    }
    if loads.len() != 1 {
        return None;
    }
    let (byte_val, load_ptr) = loads[0];
    if has_live_out_defs(func, bb, i_next) {
        return None;
    }

    // Case 1: Shifted constant-trip byte-copy loop (`for i in start..end { dst[i+off] = src[i] }`).
    if stores.len() == 1 && stores[0].1 == byte_val {
        let end_c = bound_const?;
        let len = end_c.checked_sub(start_c)?;
        if !(4..=1024).contains(&len) {
            return None;
        }
        let (src, src_off) = match_indexed_ptr(func, load_ptr, i_phi, bb)?;
        let (dst, dst_off) = match_indexed_ptr(func, stores[0].0, i_phi, bb)?;
        let mut d_src = decompose_ptr(func, module, src);
        let mut d_dst = decompose_ptr(func, module, dst);
        d_src.const_off = d_src
            .const_off
            .wrapping_add(i128::from(start_c))
            .wrapping_add(i128::from(src_off));
        d_dst.const_off = d_dst
            .const_off
            .wrapping_add(i128::from(start_c))
            .wrapping_add(i128::from(dst_off));
        if alias_decomposed_with_param_safe(func, escapes, param_safe, &d_src, len, &d_dst, len)
            != AliasResult::NoAlias
        {
            return None;
        }
        return Some(Err(ShiftedCopyLoop {
            bb,
            exit,
            i_next,
            src,
            src_off,
            dst,
            dst_off,
            start_c,
            end_c,
        }));
    }

    // Case 2: Hex-encode loop (`for i in 0..N { dst[2*i] = hex(b>>4); dst[2*i+1] = hex(b&0xf) }`).
    if stores.len() == 2 && start_c == 0 {
        let (src, 0) = match_indexed_ptr(func, load_ptr, i_phi, bb)? else {
            return None;
        };
        let (d0, lane0) = match_dst_2i_ptr(func, stores[0].0, i_phi, bb)?;
        let (d1, lane1) = match_dst_2i_ptr(func, stores[1].0, i_phi, bb)?;
        if d0 != d1 || lane0 == lane1 {
            return None;
        }
        let (hi_v, lo_v) = if lane0 == 0 {
            (stores[0].1, stores[1].1)
        } else {
            (stores[1].1, stores[0].1)
        };
        let hex_tbl = verify_hex_table(func, module, byte_val, hi_v, lo_v)?;
        let const_trip = bound_const;
        if const_trip.is_some_and(|n| n < 8) {
            return None;
        }
        let d_src = decompose_ptr(func, module, src);
        let d_dst = decompose_ptr(func, module, d0);
        let (s_sz, d_sz) = match const_trip {
            Some(n) => (n, n.saturating_mul(2)),
            None => (u64::MAX, u64::MAX),
        };
        if alias_decomposed_with_param_safe(func, escapes, param_safe, &d_src, s_sz, &d_dst, d_sz)
            != AliasResult::NoAlias
        {
            return None;
        }
        return Some(Ok(HexEncodeLoop {
            pre,
            bb,
            exit,
            i_phi_iid,
            i_next,
            src,
            dst: d0,
            bound,
            const_trip,
            hex_tbl,
            push: None,
        }));
    }
    None
}

fn pair(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def_inst(f, v)?;
    if i.op != op {
        return None;
    }
    let [x, y, ..] = *f.inst_raw_operands(&i) else { return None };
    Some((ValueId::new(x), ValueId::new(y)))
}

fn constant(f: &Function, v: ValueId, n: u128) -> bool {
    const_int_of(f, v).is_some_and(|(c, _)| c == n)
}

fn field(f: &Function, ptr: ValueId, off: u128) -> Option<ValueId> {
    let (base, delta) = pair(f, ptr, Opcode::PtrOffset)?;
    constant(f, delta, off).then_some(base)
}

fn compare(f: &Function, cond: ValueId) -> Option<(ICmpPred, ValueId, ValueId)> {
    let (a, b) = pair(f, cond, Opcode::ICmp)?;
    Some((ICmpPred::from_u16(def_inst(f, cond)?.aux)?, a, b))
}

// BufferAppendBatchPass combines the two checks into len <= cap && cap-len >= 2.
fn batch_guard(f: &Function, cond: ValueId, len: ValueId, cap: ValueId) -> bool {
    let Some((a, b)) = pair(f, cond, Opcode::And) else { return false };
    [(a, b), (b, a)].into_iter().any(|(ordered, room)| {
        let Some((p, x, y)) = compare(f, ordered) else { return false };
        let Some((q, d, k)) = compare(f, room) else { return false };
        ((p == ICmpPred::Ule && x == len && y == cap)
            || (p == ICmpPred::Uge && x == cap && y == len))
            && pair(f, d, Opcode::Sub) == Some((cap, len))
            && ((q == ICmpPred::Uge && constant(f, k, 2))
                || (q == ICmpPred::Ugt && constant(f, k, 1)))
    })
}

/// Follow only the edges proved taken when the entire append fits. Slow
/// successors may contain arbitrary calls, Invoke trampolines and cleanup.
fn match_push(
    f: &Function,
    module: Option<&Module>,
    cfg: &CfgInfo,
    lp: &LoopInfo,
) -> Option<HexEncodeLoop> {
    let bb = lp.header;
    let [latch] = *lp.latches.as_slice() else { return None };
    if !lp.children.is_empty() || !(3..=24).contains(&lp.blocks.len())
        || bb.index() == 0 || f.blocks[bb.index()].cold || cfg.preds(bb).len() != 2
    {
        return None;
    }
    let pre = *cfg.preds(bb).iter().find(|&&p| !lp.blocks.contains(&p))?;
    if !matches!(f.insts[f.blocks[pre.index()].last_inst.index()].op, Opcode::Jump | Opcode::Branch) {
        return None;
    }
    let i_phi_iid = f.block_insts(bb).next()?;
    let phi = f.insts[i_phi_iid.index()];
    if phi.op != Opcode::Phi {
        return None;
    }
    let inc = f.phi_incomings(&phi);
    let init = inc.iter().find(|&&(p, _)| p == pre)?.1;
    let i_next = inc.iter().find(|&&(p, _)| p == latch)?.1;
    let iv = phi.result;
    let term = f.insts[f.blocks[latch.index()].last_inst.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let [c, t, u, ..] = *f.inst_raw_operands(&term) else { return None };
    let (pred, x, y) = compare(f, ValueId::new(c))?;
    let end = if x == i_next { y } else if y == i_next { x } else { return None };
    let exit = if t == bb.raw() && (pred == ICmpPred::Ne
        || (x == i_next && pred == ICmpPred::Ult) || (y == i_next && pred == ICmpPred::Ugt))
    {
        BlockId::new(u)
    } else if u == bb.raw() && pred == ICmpPred::Eq {
        BlockId::new(t)
    } else {
        return None;
    };
    let outside = |v| f.value_meta(v).is_some_and(|meta| {
        meta.flags.contains(ValueFlags::IS_PARAM)
            || !lp.blocks.contains(&f.inst_links[meta.def as usize].block)
    });
    if lp.blocks.contains(&exit) || !outside(init) {
        return None;
    }
    let pointer_iv = f.value_type(iv)? == TypeId::PTR;
    let bound = if pointer_iv {
        if field(f, i_next, 1)? != iv {
            return None;
        }
        let (base, n) = pair(f, end, Opcode::PtrOffset)?;
        if base != init {
            return None;
        }
        n
    } else {
        if !constant(f, init, 0) || match_add_const(f, i_next, iv) != Some(1) {
            return None;
        }
        end
    };
    let const_trip = const_int_of(f, bound).and_then(|(c, _)| u64::try_from(c).ok());
    if f.value_type(bound)? != TypeId::I64 || const_trip.is_some_and(|n| n < 8)
        || (const_trip.is_none() && !outside(bound))
    {
        return None;
    }

    let mut cur = bb;
    let mut visited = FxHashSet::default();
    let mut source = None;
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut checks = Vec::new();
    loop {
        if !lp.blocks.contains(&cur) || !visited.insert(cur) {
            return None;
        }
        for id in f.block_insts(cur) {
            let i = f.insts[id.index()];
            let ops = f.inst_raw_operands(&i);
            if i.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            match i.op {
                Opcode::Phi if id == i_phi_iid => {}
                Opcode::Load => {
                    let ptr = ValueId::new(*ops.first()?);
                    let ty = f.value_type(i.result)?;
                    if ty == TypeId::I8 {
                        if !is_rodata_lut_load(f, module, ptr)
                            && source.replace((i.result, ptr)).is_some()
                        {
                            return None;
                        }
                    } else if ty == TypeId::PTR || ty == TypeId::I64 {
                        loads.push((i.result, ptr, stores.len()));
                    } else {
                        return None;
                    }
                }
                Opcode::Store => stores.push((ValueId::new(ops[0]), ValueId::new(ops[1]))),
                Opcode::Jump | Opcode::Branch | Opcode::ConstInt | Opcode::ConstZero
                | Opcode::PtrOffset | Opcode::Add | Opcode::Sub | Opcode::And | Opcode::Or
                | Opcode::Xor | Opcode::Shl | Opcode::LShr | Opcode::ZExt | Opcode::SExt
                | Opcode::Trunc | Opcode::ICmp | Opcode::Select | Opcode::Bitcast
                | Opcode::AddrOfGlobal => {}
                _ => return None,
            }
        }
        if cur == latch {
            break;
        }
        let i = f.insts[f.blocks[cur.index()].last_inst.index()];
        let ops = f.inst_raw_operands(&i);
        cur = match i.op {
            Opcode::Jump => BlockId::new(ops[0]),
            Opcode::Branch => {
                let cond = ValueId::new(ops[0]);
                checks.push((cond, stores.len()));
                let slow_true = matches!(compare(f, cond), Some((ICmpPred::Eq, _, _)));
                BlockId::new(if slow_true { ops[2] } else { ops[1] })
            }
            _ => return None,
        };
    }

    let (byte, sp) = source?;
    let src = if pointer_iv && sp == iv {
        init
    } else if !pointer_iv {
        let (base, off) = pair(f, sp, Opcode::PtrOffset)?;
        if !outside(base) || off != iv {
            return None;
        }
        base
    } else {
        return None;
    };
    let (first, mid, second, last) = match stores.as_slice() {
        &[a, b, c, d] => (a, Some(b), c, d),
        &[a, b, c] => (a, None, b, c),
        _ => return None,
    };
    let header = field(f, last.0, 16)?;
    if !outside(header) || f.value_type(first.1)? != TypeId::I8
        || f.value_type(second.1)? != TypeId::I8 || f.value_type(last.1)? != TypeId::I64
    {
        return None;
    }
    let (buf, len) = pair(f, first.0, Opcode::PtrOffset)?;
    let mut caps = Vec::new();
    let mut buffers = Vec::new();
    let mut len_loaded = false;
    for (v, ptr, at) in loads {
        if f.value_type(v)? == TypeId::PTR && field(f, ptr, 8)? == header {
            buffers.push(v);
        } else if ptr == header && f.value_type(v)? == TypeId::I64 {
            caps.push(v);
        } else if v == len && at == 0 && field(f, ptr, 16)? == header {
            len_loaded = true;
        } else {
            return None;
        }
    }
    if !len_loaded || f.value_type(len)? != TypeId::I64 || !buffers.contains(&buf) {
        return None;
    }
    let (buf2, pos) = pair(f, second.0, Opcode::PtrOffset)?;
    if !(buf2 == first.0 && constant(f, pos, 1)
        || buffers.contains(&buf2) && match_add_const(f, pos, len) == Some(1))
    {
        return None;
    }
    if let Some((p, l)) = mid {
        if field(f, p, 16)? != header || match_add_const(f, l, len) != Some(1)
            || (match_add_const(f, last.1, l) != Some(1) && match_add_const(f, last.1, len) != Some(2))
        {
            return None;
        }
        let [(a, 0), (b, 2)] = *checks.as_slice() else { return None };
        for (cond, offset) in [(a, 0), (b, 1)] {
            let (pred, x, y) = compare(f, cond)?;
            let index = if caps.contains(&x) { y } else if caps.contains(&y) { x } else { return None };
            if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
                || match_add_const(f, index, len) != Some(offset)
            {
                return None;
            }
        }
    } else {
        let [(cond, 0)] = *checks.as_slice() else { return None };
        if match_add_const(f, last.1, len) != Some(2)
            || !caps.iter().any(|&cap| batch_guard(f, cond, len, cap))
        {
            return None;
        }
    }
    let hex_tbl = verify_hex_table(f, module, byte, first.1, second.1)?;
    // A bypass must not make any scalar definition unavailable downstream.
    for bi in 0..f.blocks.len() {
        let block = BlockId::from_usize(bi);
        if !lp.blocks.contains(&block) {
            for id in f.block_insts(block) {
                let mut escapes = false;
                crate::passes::util::for_each_inst_value_use(f, &f.insts[id.index()], |v| {
                    escapes |= !outside(v);
                });
                if escapes {
                    return None;
                }
            }
        }
    }
    Some(HexEncodeLoop {
        pre, bb, exit, i_phi_iid, i_next, src, dst: header, bound, const_trip, hex_tbl,
        push: Some(Push { latch, init, pointer_iv }),
    })
}

fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    vflags: ValueFlags,
) -> (InstId, ValueId) {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, vflags);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = iid.raw();
    (iid, vid)
}

fn append_void(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(words);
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
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_const_vec16(func: &mut Function, bb: BlockId, b16: [u8; 16]) -> ValueId {
    let mut bytes = [0u8; 64];
    bytes[..16].copy_from_slice(&b16);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len: 16 });
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, TypeId::V128_I8, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn value(f: &mut Function, bb: BlockId, op: Opcode, ty: TypeId, words: &[u32]) -> ValueId {
    append_val(f, bb, op, ty, words, 0, ValueFlags::NONE).1
}

fn bin(f: &mut Function, bb: BlockId, op: Opcode, x: ValueId, y: ValueId) -> ValueId {
    let ty = f.value_type(x).unwrap();
    value(f, bb, op, ty, &[x.raw(), y.raw()])
}

fn cmp(f: &mut Function, bb: BlockId, p: ICmpPred, x: ValueId, y: ValueId) -> ValueId {
    append_val(f, bb, Opcode::ICmp, TypeId::I1, &[x.raw(), y.raw()], p as u16, ValueFlags::NONE).1
}

fn emit_neon_hex_8(
    f: &mut Function, bb: BlockId, src: ValueId, dst: ValueId, tbl: ValueId, zip: u16,
) {
    // Load exactly the source extent. ZIP1 ignores lanes 8..16.
    let word = value(f, bb, Opcode::Load, TypeId::F64, &[src.raw(), 1]);
    let zero = append_const_vec16(f, bb, [0; 16]);
    let seed = value(f, bb, Opcode::Bitcast, TypeId::V128_F64, &[zero.raw()]);
    let packed = value(f, bb, Opcode::VecInsertLane, TypeId::V128_F64, &[seed.raw(), word.raw()]);
    let v = value(f, bb, Opcode::Bitcast, TypeId::V128_I8, &[packed.raw()]);
    let four = append_const_vec16(f, bb, [4; 16]);
    let mask = append_const_vec16(f, bb, [15; 16]);
    let hi = bin(f, bb, Opcode::LShr, v, four);
    let lo = bin(f, bb, Opcode::And, v, mask);
    let idx = append_val(f, bb, Opcode::VecShuffle, TypeId::V128_I8,
        &[hi.raw(), lo.raw()], zip, ValueFlags::NONE).1;
    let bytes = bin(f, bb, Opcode::VecSwizzle, tbl, idx);
    append_void(f, bb, Opcode::Store, &[dst.raw(), bytes.raw(), 1]);
}

// Compare unsigned distances in both directions, without forming end pointers.
fn separate(
    f: &mut Function, bb: BlockId, x: ValueId, nx: ValueId, y: ValueId, ny: ValueId,
) -> ValueId {
    let a = value(f, bb, Opcode::PtrToInt, TypeId::I64, &[x.raw()]);
    let b = value(f, bb, Opcode::PtrToInt, TypeId::I64, &[y.raw()]);
    let ab = bin(f, bb, Opcode::Sub, a, b);
    let ba = bin(f, bb, Opcode::Sub, b, a);
    let left = cmp(f, bb, ICmpPred::Uge, ab, ny);
    let right = cmp(f, bb, ICmpPred::Uge, ba, nx);
    bin(f, bb, Opcode::And, left, right)
}

fn emit_neon_hex_16(
    func: &mut Function,
    bb: BlockId,
    src_ptr: ValueId,
    dst_ptr: ValueId,
    v_tbl: ValueId,
    v_0f: ValueId,
    v_4: ValueId,
    zip1_aux: u16,
    zip2_aux: u16,
    c16: ValueId,
) {
    let v = append_val(func, bb, Opcode::Load, TypeId::V128_I8, &[src_ptr.raw(), 1], 0, ValueFlags::NONE).1;
    let hi_i = append_val(func, bb, Opcode::LShr, TypeId::V128_I8, &[v.raw(), v_4.raw()], 0, ValueFlags::NONE).1;
    let lo_i = append_val(func, bb, Opcode::And, TypeId::V128_I8, &[v.raw(), v_0f.raw()], 0, ValueFlags::NONE).1;
    let hi_c = append_val(func, bb, Opcode::VecSwizzle, TypeId::V128_I8, &[v_tbl.raw(), hi_i.raw()], 0, ValueFlags::NONE).1;
    let lo_c = append_val(func, bb, Opcode::VecSwizzle, TypeId::V128_I8, &[v_tbl.raw(), lo_i.raw()], 0, ValueFlags::NONE).1;
    let out0 = append_val(func, bb, Opcode::VecShuffle, TypeId::V128_I8, &[hi_c.raw(), lo_c.raw()], zip1_aux, ValueFlags::NONE).1;
    let out1 = append_val(func, bb, Opcode::VecShuffle, TypeId::V128_I8, &[hi_c.raw(), lo_c.raw()], zip2_aux, ValueFlags::NONE).1;
    append_void(func, bb, Opcode::Store, &[dst_ptr.raw(), out0.raw(), 1]);
    let dst16 = append_val(func, bb, Opcode::PtrOffset, TypeId::PTR, &[dst_ptr.raw(), c16.raw()], 0, ValueFlags::NONE).1;
    append_void(func, bb, Opcode::Store, &[dst16.raw(), out1.raw(), 1]);
}

fn clear_block(func: &mut Function, bb: BlockId) {
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() {
        let next = func.inst_links[cur.index()].next;
        func.inst_links[cur.index()].prev = InstId::INVALID;
        func.inst_links[cur.index()].next = InstId::INVALID;
        cur = next;
    }
    func.blocks[bb.index()].first_inst = InstId::INVALID;
    func.blocks[bb.index()].last_inst = InstId::INVALID;
}

fn apply_hex_encode_loop(func: &mut Function, h: &HexEncodeLoop) {
    let zip1_aux = func.aux_shuffles.len() as u16;
    func.aux_shuffles.push(ShuffleMask::from_slice(&ZIP1_16B).unwrap());
    let zip2_aux = func.aux_shuffles.len() as u16;
    func.aux_shuffles.push(ShuffleMask::from_slice(&ZIP2_16B).unwrap());

    if h.push.is_none() && matches!(h.const_trip, Some(8 | 16)) {
        clear_block(func, h.bb);
        let v_tbl = append_const_vec16(func, h.bb, h.hex_tbl);
        let n = append_const_int(func, h.bb, TypeId::I64, u128::from(h.const_trip.unwrap()));
        if h.const_trip == Some(8) {
            emit_neon_hex_8(func, h.bb, h.src, h.dst, v_tbl, zip1_aux);
        } else {
            let v_0f = append_const_vec16(func, h.bb, [0x0f; 16]);
            let v_4 = append_const_vec16(func, h.bb, [4; 16]);
            emit_neon_hex_16(func, h.bb, h.src, h.dst, v_tbl, v_0f, v_4, zip1_aux, zip2_aux, n);
        }
        append_void(func, h.bb, Opcode::Jump, &[h.exit.raw()]);
        replace_all_uses_with(func, h.i_next, n);
        return;
    }

    // Version the entire loop. All guard failures enter the original scalar loop.
    let guard = func.create_block();
    let setup = func.create_block();
    let fallback = func.create_block();
    let done_check = func.create_block();
    let merge = func.create_block();
    let n = match h.const_trip {
        Some(k) => append_const_int(func, guard, TypeId::I64, u128::from(k)),
        None => h.bound,
    };
    let c0 = append_const_int(func, guard, TypeId::I64, 0);
    let c16 = append_const_int(func, guard, TypeId::I64, 16);
    let c8 = append_const_int(func, guard, TypeId::I64, 8);
    let enough = cmp(func, guard, ICmpPred::Uge, n, c8);
    let (dst, commit) = if h.push.is_some() {
        let header = h.dst;
        let lp = bin(func, guard, Opcode::PtrOffset, header, c16);
        let len = value(func, guard, Opcode::Load, TypeId::I64, &[lp.raw(), 1]);
        let cap = value(func, guard, Opcode::Load, TypeId::I64, &[header.raw(), 1]);
        let valid = cmp(func, guard, ICmpPred::Ule, len, cap);
        let spare = bin(func, guard, Opcode::Sub, cap, len);
        let one = append_const_int(func, guard, TypeId::I64, 1);
        let pairs = bin(func, guard, Opcode::LShr, spare, one);
        let fits = cmp(func, guard, ICmpPred::Ule, n, pairs);
        let ok = bin(func, guard, Opcode::And, valid, fits);
        let fast = bin(func, guard, Opcode::And, ok, enough);
        let check = func.create_block();
        append_void(func, guard, Opcode::Branch, &[fast.raw(), check.raw(), fallback.raw()]);

        let pp = bin(func, check, Opcode::PtrOffset, header, c8);
        let buf = value(func, check, Opcode::Load, TypeId::PTR, &[pp.raw(), 1]);
        let dst = bin(func, check, Opcode::PtrOffset, buf, len);
        let bytes = bin(func, check, Opcode::Add, n, n);
        let size = append_const_int(func, check, TypeId::I64, 24);
        let a = separate(func, check, h.src, n, dst, bytes);
        let b = separate(func, check, h.src, n, header, size);
        let c = separate(func, check, dst, bytes, header, size);
        let ab = bin(func, check, Opcode::And, a, b);
        let safe = bin(func, check, Opcode::And, ab, c);
        append_void(func, check, Opcode::Branch, &[safe.raw(), setup.raw(), fallback.raw()]);
        (dst, Some((lp, len)))
    } else {
        append_void(func, guard, Opcode::Branch, &[enough.raw(), setup.raw(), fallback.raw()]);
        (h.dst, None)
    };
    append_void(func, fallback, Opcode::Jump, &[h.bb.raw()]);

    let v_tbl = append_const_vec16(func, setup, h.hex_tbl);
    let processed = if h.const_trip == Some(8) {
        emit_neon_hex_8(func, setup, h.src, dst, v_tbl, zip1_aux);
        append_void(func, setup, Opcode::Jump, &[done_check.raw()]);
        c8
    } else {
        emit_chunks(func, setup, done_check, h.src, dst, n, v_tbl, zip1_aux, zip2_aux, c0, c8, c16)
    };
    if let Some((lp, len)) = commit {
        let delta = bin(func, done_check, Opcode::Add, processed, processed);
        let new_len = bin(func, done_check, Opcode::Add, len, delta);
        append_void(func, done_check, Opcode::Store, &[lp.raw(), new_len.raw(), 1]);
    }
    let (init, latch, cursor) = if let Some(p) = &h.push {
        let next = if p.pointer_iv {
            bin(func, done_check, Opcode::PtrOffset, p.init, processed)
        } else {
            processed
        };
        (p.init, p.latch, next)
    } else {
        (c0, h.bb, processed)
    };
    let done = cmp(func, done_check, ICmpPred::Eq, processed, n);
    append_void(func, done_check, Opcode::Branch, &[done.raw(), merge.raw(), h.bb.raw()]);
    replace_terminator_target(func, h.pre, h.bb, guard);
    let (ps, pl) = func.push_operands(&[
        fallback.raw(), init.raw(), done_check.raw(), cursor.raw(), latch.raw(), h.i_next.raw(),
    ]);
    func.insts[h.i_phi_iid.index()].ops_start = ps;
    func.insts[h.i_phi_iid.index()].ops_len = pl;

    // Preserve direct uses of the scalar final index as well as exit Phis.
    replace_terminator_target(func, latch, h.exit, merge);
    crate::passes::util::rename_phi_pred(func, h.exit, latch, merge);
    if h.push.is_none() {
        let final_i = value(func, merge, Opcode::Phi, TypeId::I64,
            &[latch.raw(), h.i_next.raw(), done_check.raw(), processed.raw()]);
        for bi in 0..func.blocks.len() {
            let b = BlockId::from_usize(bi);
            if b != h.bb && b != merge {
                let ids: Vec<_> = func.block_insts(b).collect();
                for id in ids {
                    crate::passes::util::replace_use_in_inst(func, id, h.i_next, final_i);
                }
            }
        }
    }
    append_void(func, merge, Opcode::Jump, &[h.exit.raw()]);
}

#[allow(clippy::too_many_arguments)]
fn emit_chunks(
    func: &mut Function, setup: BlockId, done_check: BlockId, src: ValueId, dst: ValueId,
    n: ValueId, v_tbl: ValueId, zip1_aux: u16, zip2_aux: u16,
    c0: ValueId, c8: ValueId, c16: ValueId,
) -> ValueId {
    let vloop = func.create_block();
    let tail = func.create_block();
    let half = func.create_block();
    let v_0f = append_const_vec16(func, setup, [0x0f; 16]);
    let v_4 = append_const_vec16(func, setup, [4; 16]);
    let limit = bin(func, setup, Opcode::Sub, n, c16);
    let ge16 = cmp(func, setup, ICmpPred::Uge, n, c16);
    append_void(func, setup, Opcode::Branch, &[ge16.raw(), vloop.raw(), tail.raw()]);

    let (vi_iid, vi) = append_val(func, vloop, Opcode::Phi, TypeId::I64, &[setup.raw(), c0.raw()], 0, ValueFlags::NONE);
    let s_ptr = bin(func, vloop, Opcode::PtrOffset, src, vi);
    let d_off = bin(func, vloop, Opcode::Add, vi, vi);
    let d_ptr = bin(func, vloop, Opcode::PtrOffset, dst, d_off);
    emit_neon_hex_16(func, vloop, s_ptr, d_ptr, v_tbl, v_0f, v_4, zip1_aux, zip2_aux, c16);
    let vi_next = append_val(func, vloop, Opcode::Add, TypeId::I64, &[vi.raw(), c16.raw()], 0, ValueFlags::NONE).1;
    let (ps, pl) = func.push_operands(&[setup.raw(), c0.raw(), vloop.raw(), vi_next.raw()]);
    func.insts[vi_iid.index()].ops_start = ps;
    func.insts[vi_iid.index()].ops_len = pl;
    let more = append_val(func, vloop, Opcode::ICmp, TypeId::I1, &[vi_next.raw(), limit.raw()], ICmpPred::Ule as u16, ValueFlags::NONE).1;
    append_void(func, vloop, Opcode::Branch, &[more.raw(), vloop.raw(), tail.raw()]);

    let base = value(func, tail, Opcode::Phi, TypeId::I64,
        &[setup.raw(), c0.raw(), vloop.raw(), vi_next.raw()]);
    let rem = bin(func, tail, Opcode::Sub, n, base);
    let ge8 = cmp(func, tail, ICmpPred::Uge, rem, c8);
    append_void(func, tail, Opcode::Branch, &[ge8.raw(), half.raw(), done_check.raw()]);
    let sp = bin(func, half, Opcode::PtrOffset, src, base);
    let off = bin(func, half, Opcode::Add, base, base);
    let dp = bin(func, half, Opcode::PtrOffset, dst, off);
    emit_neon_hex_8(func, half, sp, dp, v_tbl, zip1_aux);
    let next = bin(func, half, Opcode::Add, base, c8);
    append_void(func, half, Opcode::Jump, &[done_check.raw()]);
    value(func, done_check, Opcode::Phi, TypeId::I64,
        &[tail.raw(), base.raw(), half.raw(), next.raw()])
}

fn apply_shifted_copy_loop(func: &mut Function, c: &ShiftedCopyLoop) {
    clear_block(func, c.bb);
    let s_off = (c.start_c as i64).wrapping_add(c.src_off);
    let d_off = (c.start_c as i64).wrapping_add(c.dst_off);
    let src_p = if s_off == 0 {
        c.src
    } else {
        let co = append_const_int(func, c.bb, TypeId::I64, s_off as u64 as u128);
        append_val(func, c.bb, Opcode::PtrOffset, TypeId::PTR, &[c.src.raw(), co.raw()], 0, ValueFlags::NONE).1
    };
    let dst_p = if d_off == 0 {
        c.dst
    } else {
        let co = append_const_int(func, c.bb, TypeId::I64, d_off as u64 as u128);
        append_val(func, c.bb, Opcode::PtrOffset, TypeId::PTR, &[c.dst.raw(), co.raw()], 0, ValueFlags::NONE).1
    };
    let len_v = append_const_int(func, c.bb, TypeId::I64, u128::from(c.end_c - c.start_c));
    append_void(func, c.bb, Opcode::Memcpy, &[dst_p.raw(), src_p.raw(), len_v.raw(), 1]);
    let end_v = append_const_int(func, c.bb, TypeId::I64, u128::from(c.end_c));
    append_void(func, c.bb, Opcode::Jump, &[c.exit.raw()]);
    replace_all_uses_with(func, c.i_next, end_v);
}

/// Runs NEON hex-encode vectorization and shifted constant-trip byte-copy folding on `func`.
pub(crate) fn run_hex_encode_simd(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
        || cfg.target.target.arch != Arch::AArch64
        || func.meta.cold
        || func.blocks.len() < 3
    {
        return false;
    }
    if !func.insts.iter().any(|i| i.op == Opcode::Store && !i.flags.contains(InstFlags::VOLATILE)) {
        return false;
    }

    let found: Vec<Result<HexEncodeLoop, ShiftedCopyLoop>> = {
        let escapes = compute_escape_map(func, None);
        let param_safe = compute_noalias_param_safe(func, None);
        let (cfg_info, _dom, loops) = analyses.cfg_dom_loops(func);
        let mut out = Vec::new();
        for lp in &loops.loops {
            if let Some(m) = match_hex_or_copy(func, module, cfg_info, lp, &escapes, &param_safe) {
                out.push(m);
            } else if let Some(h) = match_push(func, module, cfg_info, lp) {
                out.push(Ok(h));
            }
        }
        out
    };
    if found.is_empty() {
        return false;
    }

    let mut dynamic_exits: FxHashSet<BlockId> = FxHashSet::default();
    let mut changed = false;
    for item in &found {
        match item {
            Ok(h) => {
                if dynamic_exits.contains(&h.bb) {
                    continue;
                }
                if h.push.is_some() || !matches!(h.const_trip, Some(8 | 16)) {
                    dynamic_exits.insert(h.exit);
                }
                apply_hex_encode_loop(func, h);
                changed = true;
            }
            Err(c) => {
                if dynamic_exits.contains(&c.bb) {
                    continue;
                }
                apply_shifted_copy_loop(func, c);
                changed = true;
            }
        }
    }
    if !changed {
        return false;
    }
    func.recompute_cfg();
    analyses.invalidate(crate::pipeline::PreservedAnalyses::NONE);
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, OptLevel, TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    use crate::passes::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn hex_chunks_match_scalar() {
        for exact in [false, true] {
            for push in [false, true] {
                check_chunks(exact, push);
            }
        }
    }

    fn check_chunks(exact: bool, push: bool) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let table = mb.add_data("digits", 1, wz_ir::DataSection::Rodata, super::HEX_LOWER.to_vec());
        let id = mb.declare_function("encode", vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            let (src, out, cap) = (b.param(0), b.param(1), b.param(3));
            let [entry, hdr, exit, empty] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let z = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let eight = b.const_int(TypeId::I64, 8);
            let sixteen = b.const_int(TypeId::I64, 16);
            let n = if exact { eight } else { b.param(2) };
            let lut = b.addr_of_data(table);
            let slot = b.create_slot(80, 8);
            let base = b.addr_of_slot(slot);
            let pp = b.ptr_offset(base, eight);
            let lp = b.ptr_offset(base, sixteen);
            if push {
                b.store(base, cap, 8);
                b.store(pp, out, 8);
                b.store(lp, one, 8);
            }
            let ptr = push && exact;
            let end = if ptr { b.ptr_offset(src, n) } else { n };
            let none = b.icmp(ICmpPred::Eq, n, z);
            b.branch(none, empty, hdr);
            b.switch_to_block(empty);
            b.ret(&[if push { one } else { z }]);

            b.switch_to_block(hdr);
            let (phi, iv) = if ptr {
                b.phi(TypeId::PTR, &[(entry, src)])
            } else {
                b.phi(TypeId::I64, &[(entry, z)])
            };
            let sp = if ptr { iv } else { b.ptr_offset(src, iv) };
            let byte = b.load(sp, TypeId::I8, 1);
            let four = b.const_int(TypeId::I8, 4);
            let mask = b.const_int(TypeId::I8, 15);
            let high = b.binop(Opcode::LShr, InstFlags::NONE, byte, four);
            let low = b.binop(Opcode::And, InstFlags::NONE, byte, mask);
            let mut pos = if push { b.load(lp, TypeId::I64, 8) } else { b.add(iv, iv) };
            let mut latch = hdr;
            for nibble in [high, low] {
                let off = b.cast(Opcode::ZExt, nibble, TypeId::I64);
                let digit = b.ptr_offset(lut, off);
                let ch = b.load(digit, TypeId::I8, 1);
                let buf = if push {
                    let grow = b.create_block();
                    latch = b.create_block();
                    let old = b.load(base, TypeId::I64, 8);
                    let full = b.icmp(ICmpPred::Eq, pos, old);
                    b.branch(full, grow, latch);
                    b.switch_to_block(grow);
                    // The backing allocation has space. Simulate growth in place.
                    let larger = b.add(old, eight);
                    b.store(base, larger, 8);
                    b.jump(latch);
                    b.switch_to_block(latch);
                    b.load(pp, TypeId::PTR, 8)
                } else {
                    base
                };
                let dp = b.ptr_offset(buf, pos);
                b.store(dp, ch, 1);
                pos = b.add(pos, one);
                if push {
                    b.store(lp, pos, 8);
                }
            }
            let next = if ptr { b.ptr_offset(iv, one) } else { b.add(iv, one) };
            b.add_phi_incoming(phi, latch, next);
            let done = b.icmp(ICmpPred::Eq, next, end);
            b.branch(done, exit, hdr);
            b.switch_to_block(exit);
            let result = if push {
                let final_len = b.load(lp, TypeId::I64, 8);
                let final_cap = b.load(base, TypeId::I64, 8);
                let high_bits = b.binop(Opcode::Shl, InstFlags::NONE, final_cap, sixteen);
                b.add(high_bits, final_len)
            } else {
                let size = b.add(next, next);
                b.memcpy(out, base, size, 1, false);
                size
            };
            b.ret(&[result]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        let f = opt.defined_func(id).unwrap();
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecInsertLane));
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecSwizzle));
        for n in 0..=33usize {
            if exact && n != 8 {
                continue;
            }
            let input: Vec<_> = (0..n.max(1)).map(|i| (i * 71 + 19) as u8).collect();
            for cap in [1, (2 * n).max(1), 2 * n + 1, 80] {
                for alias in [false, true] {
                    let run = |module: &wz_ir::Module| {
                        let mut vm = Interpreter::new(module, InterpConfig::default());
                        let mut output = [0xa5; 80];
                        output[..input.len()].copy_from_slice(&input);
                        let dst = vm.memory_mut().alloc_external(&output, 1, true);
                        let src = if alias { dst } else { vm.memory_mut().alloc_external(&input, 1, false) };
                        let args = [InterpValue::Ptr(src), InterpValue::Ptr(dst),
                            InterpValue::i64(n as i64), InterpValue::i64(cap as i64)];
                        let InterpStatus::Returned(r) = vm.run(id, &args).unwrap().status else {
                            panic!("encode failed");
                        };
                        (r[0].as_u64(), vm.memory().read_alloc_bytes(dst.alloc.unwrap()).unwrap().to_vec())
                    };
                    assert_eq!(run(&orig), run(&opt), "n={n}, cap={cap}, alias={alias}");
                }
            }
        }
    }

    #[test]
    fn uuid_16_byte_hex_and_shifted_copy_lower_to_neon_and_memcpy() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "uuid_hex_and_shift",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (src, out) = (b.param(0), b.param(1));
            let [entry, hex_lp, copy_lp, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let tmp_slot = b.create_slot(32, 1);
            let tmp = b.addr_of_slot(tmp_slot);
            let z = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let c16 = b.const_int(TypeId::I64, 16);
            let c20 = b.const_int(TypeId::I64, 20);
            let c32 = b.const_int(TypeId::I64, 32);
            let c4 = b.const_int(TypeId::I64, 4);
            b.jump(hex_lp);

            b.switch_to_block(hex_lp);
            let (i_phi, i) = b.phi(TypeId::I64, &[(entry, z)]);
            let sp = b.ptr_offset(src, i);
            let byte = b.load(sp, TypeId::I8, 1);
            let c4_8 = b.const_int(TypeId::I8, 4);
            let c0f_8 = b.const_int(TypeId::I8, 0x0f);
            let c30_8 = b.const_int(TypeId::I8, 0x30);
            let c27_8 = b.const_int(TypeId::I8, 0x27);
            let c0_8 = b.const_int(TypeId::I8, 0);
            let c9_8 = b.const_int(TypeId::I8, 9);
            let hi = b.binop(Opcode::LShr, InstFlags::NONE, byte, c4_8);
            let hi_gt = b.icmp(ICmpPred::Ugt, hi, c9_8);
            let hi_adj = b.select(hi_gt, c27_8, c0_8);
            let hi_b = b.binop(Opcode::Add, InstFlags::NONE, hi, c30_8);
            let hi_ch = b.binop(Opcode::Add, InstFlags::NONE, hi_b, hi_adj);
            let two_i = b.binop(Opcode::Shl, InstFlags::NONE, i, one);
            let dp0 = b.ptr_offset(tmp, two_i);
            b.store(dp0, hi_ch, 1);
            let lo = b.binop(Opcode::And, InstFlags::NONE, byte, c0f_8);
            let lo_gt = b.icmp(ICmpPred::Ugt, lo, c9_8);
            let lo_adj = b.select(lo_gt, c27_8, c0_8);
            let lo_b = b.binop(Opcode::Add, InstFlags::NONE, lo, c30_8);
            let lo_ch = b.binop(Opcode::Add, InstFlags::NONE, lo_b, lo_adj);
            let two_i1 = b.binop(Opcode::Add, InstFlags::NONE, two_i, one);
            let dp1 = b.ptr_offset(tmp, two_i1);
            b.store(dp1, lo_ch, 1);
            let next_i = b.binop(Opcode::Add, InstFlags::NONE, i, one);
            b.add_phi_incoming(i_phi, hex_lp, next_i);
            let more = b.icmp(ICmpPred::Ult, next_i, c16);
            b.branch(more, hex_lp, copy_lp);

            b.switch_to_block(copy_lp);
            let (j_phi, j) = b.phi(TypeId::I64, &[(hex_lp, c20)]);
            let p_in = b.ptr_offset(tmp, j);
            let v_in = b.load(p_in, TypeId::I8, 1);
            let j4 = b.binop(Opcode::Add, InstFlags::NONE, j, c4);
            let p_out = b.ptr_offset(out, j4);
            b.store(p_out, v_in, 1);
            let next_j = b.binop(Opcode::Add, InstFlags::NONE, j, one);
            b.add_phi_incoming(j_phi, copy_lp, next_j);
            let more2 = b.icmp(ICmpPred::Ult, next_j, c32);
            b.branch(more2, copy_lp, exit);

            b.switch_to_block(exit);
            // Hash output bytes `24..36` to verify exact byte values.
            let c24 = b.const_int(TypeId::I64, 24);
            let p24 = b.ptr_offset(out, c24);
            let w0 = b.load(p24, TypeId::I64, 1);
            let c32b = b.const_int(TypeId::I64, 32);
            let p32 = b.ptr_offset(out, c32b);
            let w1 = b.load(p32, TypeId::I32, 1);
            let w1e = b.cast(Opcode::ZExt, w1, TypeId::I64);
            let ans = b.binop(Opcode::Xor, InstFlags::NONE, w0, w1e);
            b.ret(&[ans]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let orig = m.clone();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.add_function_pass(crate::passes::CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecSwizzle), "expected NEON hex tbl");
        assert!(f.insts.iter().any(|i| i.op == Opcode::Memcpy), "expected shifted copy Memcpy");

        // Verify bit-exact parity via WZIR interpreter.
        let src_bytes: Vec<u8> = (0u8..16).map(|x| x.wrapping_mul(17).wrapping_add(5)).collect();
        let mut vr = Interpreter::new(&orig, InterpConfig::default());
        let mut vo = Interpreter::new(&m, InterpConfig::default());
        let sr = vr.memory_mut().alloc_external(&src_bytes, 1, false);
        let dr = vr.memory_mut().alloc_external(&vec![0u8; 40], 1, true);
        let so = vo.memory_mut().alloc_external(&src_bytes, 1, false);
        let d_o = vo.memory_mut().alloc_external(&vec![0u8; 40], 1, true);
        let InterpStatus::Returned(r1) =
            vr.run(f_id, &[InterpValue::Ptr(sr), InterpValue::Ptr(dr)]).unwrap().status
        else {
            panic!("ref failed");
        };
        let InterpStatus::Returned(r2) =
            vo.run(f_id, &[InterpValue::Ptr(so), InterpValue::Ptr(d_o)]).unwrap().status
        else {
            panic!("opt failed");
        };
        assert_eq!(r1[0].as_u64(), r2[0].as_u64());
    }
}
