//! NEON 16-byte hex-encode loop vectorization and shifted-IV constant byte-copy folding
//! (`hex_encode_simd`).
//!
//! 1. **Hex-encode vectorization**: recognizes single-block `for i in 0..N` loops reading
//!    `b = src[i]` and storing `hex(b >> 4)` to `dst[2*i]` and `hex(b & 0xf)` to `dst[2*i + 1]`
//!    (exhaustively verified across all 256 byte values against lowercase/uppercase hex ASCII),
//!    when `src` and `dst` are statically `NoAlias`.
//!    - For exact `N == 16` (e.g. `uuid::Uuid::LowerHex::fmt`, 128-bit IDs), replaces the
//!      entire 16-iteration scalar loop with 8 straight-line NEON instructions (`ldr q; ushr #4;
//!      and #0xf; tbl; tbl; zip1; zip2; stp q, q`).
//!    - For `N > 16` (constant or dynamic, e.g. `hex::encode`), prepends a 16-byte-per-iter
//!      NEON pre-loop and falls through to the scalar loop for `< 16` remaining bytes.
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
        if const_trip.is_some_and(|n| n < 16) {
            return None;
        }
        if const_trip.is_some_and(|n| n != 16) && !is_inv(func, bound, bb) {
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
        }));
    }
    None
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

    if h.const_trip == Some(16) {
        // Exact 16-byte encode (`Uuid::LowerHex::fmt`): replace loop in-place inside `h.bb`.
        clear_block(func, h.bb);
        let v_tbl = append_const_vec16(func, h.bb, h.hex_tbl);
        let v_0f = append_const_vec16(func, h.bb, [0x0f; 16]);
        let v_4 = append_const_vec16(func, h.bb, [4; 16]);
        let c16 = append_const_int(func, h.bb, TypeId::I64, 16);
        emit_neon_hex_16(func, h.bb, h.src, h.dst, v_tbl, v_0f, v_4, zip1_aux, zip2_aux, c16);
        append_void(func, h.bb, Opcode::Jump, &[h.exit.raw()]);
        replace_all_uses_with(func, h.i_next, c16);
        return;
    }

    // General `N >= 16` or dynamic `N`: prepend 16-byte NEON pre-loop before scalar tail `h.bb`.
    let guard = func.create_block();
    let setup = func.create_block();
    let vloop = func.create_block();
    let done_check = func.create_block();

    let c0 = append_const_int(func, guard, TypeId::I64, 0);
    let c16 = append_const_int(func, guard, TypeId::I64, 16);
    let ge16 = append_val(func, guard, Opcode::ICmp, TypeId::I1, &[h.bound.raw(), c16.raw()], ICmpPred::Uge as u16, ValueFlags::NONE).1;
    append_void(func, guard, Opcode::Branch, &[ge16.raw(), setup.raw(), h.bb.raw()]);

    let v_tbl = append_const_vec16(func, setup, h.hex_tbl);
    let v_0f = append_const_vec16(func, setup, [0x0f; 16]);
    let v_4 = append_const_vec16(func, setup, [4; 16]);
    let limit = append_val(func, setup, Opcode::Sub, TypeId::I64, &[h.bound.raw(), c16.raw()], 0, ValueFlags::NONE).1;
    append_void(func, setup, Opcode::Jump, &[vloop.raw()]);

    let (vi_iid, vi) = append_val(func, vloop, Opcode::Phi, TypeId::I64, &[setup.raw(), c0.raw()], 0, ValueFlags::NONE);
    let s_ptr = append_val(func, vloop, Opcode::PtrOffset, TypeId::PTR, &[h.src.raw(), vi.raw()], 0, ValueFlags::NONE).1;
    let c1 = append_const_int(func, vloop, TypeId::I64, 1);
    let d_off = append_val(func, vloop, Opcode::Shl, TypeId::I64, &[vi.raw(), c1.raw()], 0, ValueFlags::NONE).1;
    let d_ptr = append_val(func, vloop, Opcode::PtrOffset, TypeId::PTR, &[h.dst.raw(), d_off.raw()], 0, ValueFlags::NONE).1;
    emit_neon_hex_16(func, vloop, s_ptr, d_ptr, v_tbl, v_0f, v_4, zip1_aux, zip2_aux, c16);
    let vi_next = append_val(func, vloop, Opcode::Add, TypeId::I64, &[vi.raw(), c16.raw()], 0, ValueFlags::NONE).1;
    let (ps, pl) = func.push_operands(&[setup.raw(), c0.raw(), vloop.raw(), vi_next.raw()]);
    func.insts[vi_iid.index()].ops_start = ps;
    func.insts[vi_iid.index()].ops_len = pl;
    let more = append_val(func, vloop, Opcode::ICmp, TypeId::I1, &[vi_next.raw(), limit.raw()], ICmpPred::Ule as u16, ValueFlags::NONE).1;
    append_void(func, vloop, Opcode::Branch, &[more.raw(), vloop.raw(), done_check.raw()]);

    let done = append_val(func, done_check, Opcode::ICmp, TypeId::I1, &[vi_next.raw(), h.bound.raw()], ICmpPred::Eq as u16, ValueFlags::NONE).1;
    append_void(func, done_check, Opcode::Branch, &[done.raw(), h.exit.raw(), h.bb.raw()]);

    replace_terminator_target(func, h.pre, h.bb, guard);
    // Update `h.bb`'s `i_phi` to take `0` from `guard` and `vi_next` from `done_check`.
    let (ps, pl) = func.push_operands(&[
        guard.raw(),
        c0.raw(),
        done_check.raw(),
        vi_next.raw(),
        h.bb.raw(),
        h.i_next.raw(),
    ]);
    func.insts[h.i_phi_iid.index()].ops_start = ps;
    func.insts[h.i_phi_iid.index()].ops_len = pl;
    // If `h.exit` has Phis using `h.bb`, add `done_check` incoming with `vi_next`.
    let ephis: Vec<InstId> = func
        .block_insts(h.exit)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
        .collect();
    for piid in ephis {
        let mut incs = func.phi_incomings(&func.insts[piid.index()]);
        if let Some(&(_, from_b)) = incs.iter().find(|&&(p, _)| p == h.bb) {
            let v = if from_b == h.i_next { vi_next } else { from_b };
            incs.push((done_check, v));
            let mut words = Vec::with_capacity(incs.len() * 2);
            for (p, iv) in incs {
                words.push(p.raw());
                words.push(iv.raw());
            }
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[piid.index()].ops_start = ops_start;
            func.insts[piid.index()].ops_len = ops_len;
        }
    }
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
                if h.const_trip != Some(16) {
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
