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
use crate::analysis::{AliasResult, CfgInfo, DomTree, EscapeKind, LoopInfo};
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

enum Push { Mem(MemPush), Ssa(SsaPush) }

struct MemPush { latch: BlockId, init: ValueId, pointer_iv: bool }

#[derive(Clone, Copy, PartialEq, Eq)]
enum LiveOutKind { LenFinal, Cap, Ptr, IvEnd }

enum RewriteSite {
    Inst(InstId, ValueId),
    PhiIncoming { iid: InstId, pred: BlockId, val: ValueId },
}

struct SsaPush {
    latch: BlockId, init: ValueId, end: ValueId, end_outside: bool, pointer_iv: bool,
    len_phi_iid: InstId, len_init: ValueId, len_next: ValueId,
    cap_phi: Option<(InstId, ValueId)>, cap_init: ValueId,
    ptr_phi: Option<(InstId, ValueId)>, static_noalias: bool,
    live_outs: Vec<(ValueId, LiveOutKind)>, rewrite_sites: Vec<RewriteSite>,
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

#[allow(clippy::type_complexity)]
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

#[derive(Clone, Copy)]
struct HeaderPhi { iid: InstId, val: ValueId, ty: TypeId, init: ValueId, latch_val: ValueId }

fn add_const_resolved(
    f: &Function, alias: &FxHashMap<ValueId, ValueId>, v: ValueId, base: ValueId, depth: u8,
) -> Option<i64> {
    let v = alias.get(&v).copied().unwrap_or(v);
    if v == base { return Some(0); }
    if depth >= 3 { return None; }
    let inst = def_inst(f, v)?;
    let [a, b, ..] = *f.inst_raw_operands(&inst) else { return None };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    match inst.op {
        Opcode::Add => if let Some((c, w)) = const_int_of(f, b) {
            add_const_resolved(f, alias, a, base, depth + 1)?.checked_add(sign_extend_bits(c, w) as i64)
        } else if let Some((c, w)) = const_int_of(f, a) {
            add_const_resolved(f, alias, b, base, depth + 1)?.checked_add(sign_extend_bits(c, w) as i64)
        } else { None },
        Opcode::Sub => {
            let (c, w) = const_int_of(f, b)?;
            add_const_resolved(f, alias, a, base, depth + 1)?.checked_sub(sign_extend_bits(c, w) as i64)
        }
        _ => None,
    }
}

fn batch_guard_ssa(
    f: &Function, alias: &FxHashMap<ValueId, ValueId>, cond: ValueId, len: ValueId,
) -> Option<ValueId> {
    let res = |v: ValueId| alias.get(&v).copied().unwrap_or(v);
    let (a, b) = pair(f, cond, Opcode::And)?;
    for (ordered, room) in [(a, b), (b, a)] {
        let Some((p, x, y)) = compare(f, ordered) else { continue };
        let cap = if p == ICmpPred::Ule && res(x) == len { res(y) }
            else if p == ICmpPred::Uge && res(y) == len { res(x) } else { continue };
        let Some((q, d, k)) = compare(f, room) else { continue };
        let ok = |sv, kv, ge, gt| pair(f, sv, Opcode::Sub)
            .is_some_and(|(sa, sb)| res(sa) == cap && res(sb) == len)
            && ((q == ge && constant(f, kv, 2)) || (q == gt && constant(f, kv, 1)));
        if ok(d, k, ICmpPred::Uge, ICmpPred::Ugt) || ok(k, d, ICmpPred::Ule, ICmpPred::Ult) { return Some(cap); }
    }
    None
}

/// Follow only the edges proved taken when the entire append fits. Slow
/// successors may contain arbitrary calls, Invoke trampolines and cleanup.
/// Matches both memory-header (1-Phi) and SSA-promoted (2..=4-Phi) push loops.
fn match_push(
    f: &Function, module: Option<&Module>, cfg: &CfgInfo, dom: &DomTree,
    lp: &LoopInfo, escapes: &[EscapeKind], param_safe: &[bool],
) -> Option<HexEncodeLoop> {
    let bb = lp.header;
    let [latch] = *lp.latches.as_slice() else { return None };
    if !lp.children.is_empty() || !(2..=24).contains(&lp.blocks.len())
        || bb.index() == 0 || f.blocks[bb.index()].cold || cfg.preds(bb).len() != 2
    { return None; }
    let lp_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let pre = *cfg.preds(bb).iter().find(|&&p| !lp_set.contains(&p))?;
    let pre_last = f.blocks[pre.index()].last_inst;
    if pre_last.is_invalid() || !matches!(f.insts[pre_last.index()].op, Opcode::Jump | Opcode::Branch) {
        return None;
    }
    let mut phis = Vec::new();
    for id in f.block_insts(bb) {
        let inst = f.insts[id.index()];
        if inst.op != Opcode::Phi { break; }
        let inc = f.phi_incomings(&inst);
        if inc.len() != 2 { return None; }
        let init = inc.iter().find(|&&(p, _)| p == pre)?.1;
        let latch_val = inc.iter().find(|&&(p, _)| p == latch)?.1;
        phis.push(HeaderPhi { iid: id, val: inst.result, ty: f.value_type(inst.result)?, init, latch_val });
    }
    if phis.is_empty() || phis.len() > 4 { return None; }
    let is_ssa = phis.len() > 1;
    if !is_ssa && lp.blocks.len() < 3 { return None; }
    let latch_last = f.blocks[latch.index()].last_inst;
    if latch_last.is_invalid() || f.insts[latch_last.index()].op != Opcode::Branch { return None; }
    let [c, t, u, ..] = *f.inst_raw_operands(&f.insts[latch_last.index()]) else { return None };
    let (pred, x, y) = compare(f, ValueId::new(c))?;
    let is_iv = |p: &HeaderPhi| (p.ty == TypeId::PTR && field(f, p.latch_val, 1) == Some(p.val))
        || (p.ty == TypeId::I64 && constant(f, p.init, 0) && match_add_const(f, p.latch_val, p.val) == Some(1));
    let iv_idx = phis.iter().position(|p| (p.latch_val == x || p.latch_val == y) && is_iv(p))?;
    let iv_phi = phis[iv_idx];
    let (i_phi_iid, iv, init, i_next) = (iv_phi.iid, iv_phi.val, iv_phi.init, iv_phi.latch_val);
    let end = if x == i_next { y } else { x };
    let exit = if t == bb.raw() && (pred == ICmpPred::Ne
        || (x == i_next && pred == ICmpPred::Ult) || (y == i_next && pred == ICmpPred::Ugt))
    { BlockId::new(u) } else if u == bb.raw() && (pred == ICmpPred::Eq
        || (x == i_next && pred == ICmpPred::Uge) || (y == i_next && pred == ICmpPred::Ule))
    { BlockId::new(t) } else { return None };
    let outside = |v: ValueId| f.value_meta(v).is_some_and(|meta| {
        meta.flags.contains(ValueFlags::IS_PARAM)
            || ((meta.def as usize) < f.inst_links.len() && !lp_set.contains(&f.inst_links[meta.def as usize].block))
    });
    if lp_set.contains(&exit) || !outside(init)
        || lp.exiting_blocks.iter().any(|&b| b != latch && cfg.succs(b).contains(&exit))
    { return None; }
    let pointer_iv = iv_phi.ty == TypeId::PTR;
    let (bound, const_trip) = if pointer_iv {
        if let Some((base, n)) = pair(f, end, Opcode::PtrOffset) && base == init {
            if f.value_type(n)? != TypeId::I64 { return None; }
            (n, const_int_of(f, n).and_then(|(v, _)| u64::try_from(v).ok()))
        } else if let Some((b0, o0)) = pair(f, init, Opcode::PtrOffset)
            && let Some((b1, o1)) = pair(f, end, Opcode::PtrOffset)
            && b0 == b1 && f.value_type(o0) == Some(TypeId::I64) && f.value_type(o1) == Some(TypeId::I64)
        {
            let ct = if let Some(d) = match_add_const(f, o1, o0) { u64::try_from(d).ok()? } else {
                let ((c0, w0), (c1, w1)) = (const_int_of(f, o0)?, const_int_of(f, o1)?);
                u64::try_from(sign_extend_bits(c1, w1).checked_sub(sign_extend_bits(c0, w0))?).ok()?
            };
            (ValueId::INVALID, Some(ct))
        } else { return None }
    } else {
        if f.value_type(end)? != TypeId::I64 { return None; }
        (end, const_int_of(f, end).and_then(|(v, _)| u64::try_from(v).ok()))
    };
    if const_trip.is_some_and(|n| !(8..=(u64::MAX >> 2)).contains(&n)) || (const_trip.is_none() && !outside(bound)) {
        return None;
    }

    let (mut cur, mut prev) = (bb, BlockId::INVALID);
    let (mut visited, mut fast_alias) = (FxHashSet::default(), FxHashMap::default());
    let (mut source, mut loads, mut stores, mut checks) = (None, Vec::new(), Vec::new(), Vec::new());
    loop {
        if !lp_set.contains(&cur) || !visited.insert(cur) { return None; }
        for id in f.block_insts(cur) {
            let i = f.insts[id.index()];
            let ops = f.inst_raw_operands(&i);
            if i.flags.contains(InstFlags::VOLATILE) { return None; }
            match i.op {
                Opcode::Phi if cur == bb => {}
                Opcode::Phi if is_ssa => {
                    let mut chosen = None;
                    for (p, v) in f.phi_incomings(&i) {
                        if p == prev {
                            if chosen.is_some_and(|old| old != v) { return None; }
                            chosen = Some(v);
                        }
                    }
                    let v = chosen?;
                    let r = fast_alias.get(&v).copied().unwrap_or(v);
                    fast_alias.insert(i.result, r);
                }
                Opcode::Load => {
                    let ptr = ValueId::new(*ops.first()?);
                    let ty = f.value_type(i.result)?;
                    if ty == TypeId::I8 {
                        if !is_rodata_lut_load(f, module, ptr) && source.replace((i.result, ptr)).is_some() { return None; }
                    } else if !is_ssa && (ty == TypeId::PTR || ty == TypeId::I64) {
                        loads.push((i.result, ptr, stores.len()));
                    } else { return None; }
                }
                Opcode::Store => {
                    if ops.len() < 2 || (is_ssa && f.value_type(ValueId::new(ops[1])) != Some(TypeId::I8)) { return None; }
                    stores.push((ValueId::new(ops[0]), ValueId::new(ops[1])));
                }
                Opcode::Jump | Opcode::Branch | Opcode::ConstInt | Opcode::ConstZero
                | Opcode::ConstUndef | Opcode::ConstPoison | Opcode::LifetimeStart
                | Opcode::LifetimeEnd | Opcode::PtrOffset | Opcode::Add | Opcode::Sub
                | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor | Opcode::Shl
                | Opcode::LShr | Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::ICmp
                | Opcode::Select | Opcode::Bitcast | Opcode::AddrOfGlobal => {}
                _ => return None,
            }
        }
        if cur == latch { break; }
        let last = f.blocks[cur.index()].last_inst;
        if last.is_invalid() { return None; }
        let term = f.insts[last.index()];
        let ops = f.inst_raw_operands(&term);
        prev = cur;
        cur = match term.op {
            Opcode::Jump => BlockId::new(*ops.first()?),
            Opcode::Branch => {
                if ops.len() < 3 || ops[1] == ops[2] { return None; }
                let cond = ValueId::new(ops[0]);
                let slow_true = matches!(compare(f, cond), Some((ICmpPred::Eq | ICmpPred::Uge | ICmpPred::Ule, _, _)));
                checks.push((cond, stores.len(), !slow_true));
                BlockId::new(if slow_true { ops[2] } else { ops[1] })
            }
            _ => return None,
        };
    }

    let resolve = |v: ValueId| fast_alias.get(&v).copied().unwrap_or(v);
    let (byte, sp_raw) = source?;
    let sp = resolve(sp_raw);
    let src = if pointer_iv && sp == iv { init } else if !pointer_iv {
        let (b, o) = pair(f, sp, Opcode::PtrOffset)?;
        let (base, off) = (resolve(b), resolve(o));
        if !outside(base) || off != iv { return None; }
        base
    } else { return None };
    if is_ssa {
        let &[s0, s1] = stores.as_slice() else { return None };
        let (buf0_raw, pos0_raw) = pair(f, s0.0, Opcode::PtrOffset)?;
        let (buf0, pos0) = (resolve(buf0_raw), resolve(pos0_raw));
        let len_idx = phis.iter().enumerate()
            .find(|&(idx, p)| idx != iv_idx && p.ty == TypeId::I64 && p.val == pos0)?.0;
        let len_phi = phis[len_idx];
        if !outside(len_phi.init) || add_const_resolved(f, &fast_alias, len_phi.latch_val, len_phi.val, 0) != Some(2) {
            return None;
        }
        let phi_or_inv = |val: ValueId, ty: TypeId, skip: Option<usize>| -> Option<(Option<usize>, ValueId)> {
            if let Some((idx, &p)) = phis.iter().enumerate()
                .find(|&(idx, p)| idx != iv_idx && idx != len_idx && Some(idx) != skip && p.ty == ty && p.val == val)
            {
                if !outside(p.init) || resolve(p.latch_val) != p.val { return None; }
                Some((Some(idx), p.init))
            } else if outside(val) && f.value_type(val) == Some(ty) {
                Some((None, val))
            } else { None }
        };
        let (ptr_idx, ptr_init) = phi_or_inv(buf0, TypeId::PTR, None)?;
        let (buf1_raw, pos1_raw) = pair(f, s1.0, Opcode::PtrOffset)?;
        let buf1 = resolve(buf1_raw);
        if !((buf1 == s0.0 && constant(f, pos1_raw, 1))
            || (buf1 == buf0 && add_const_resolved(f, &fast_alias, pos1_raw, len_phi.val, 0) == Some(1)))
        { return None; }
        let cap_val = match checks.as_slice() {
            [(c0, 0, f0), (c1, st1, f1)] if *st1 <= 1 => {
                let mut found_cap = None;
                for (cond, fast_true, offset) in [(*c0, *f0, 0i64), (*c1, *f1, 1i64)] {
                    let (pred, x, y) = compare(f, cond)?;
                    let cand = [(x, y, ICmpPred::Ult, ICmpPred::Uge), (y, x, ICmpPred::Ugt, ICmpPred::Ule)]
                        .into_iter().find_map(|(iv_v, cv, lt, ge)| {
                            let ok = if fast_true { pred == ICmpPred::Ne || pred == lt }
                                else { pred == ICmpPred::Eq || pred == ge };
                            (ok && add_const_resolved(f, &fast_alias, iv_v, len_phi.val, 0) == Some(offset))
                                .then(|| resolve(cv))
                        })?;
                    if found_cap.is_some_and(|pc| pc != cand) { return None; }
                    found_cap = Some(cand);
                }
                found_cap?
            }
            &[(cond, 0, true)] => batch_guard_ssa(f, &fast_alias, cond, len_phi.val)?,
            _ => return None,
        };
        let (cap_idx, cap_init) = phi_or_inv(cap_val, TypeId::I64, ptr_idx)?;
        let (ptr_phi, cap_phi) = (ptr_idx.map(|i| phis[i]), cap_idx.map(|i| phis[i]));
        if 2 + usize::from(ptr_idx.is_some()) + usize::from(cap_idx.is_some()) != phis.len() { return None; }
        let hex_tbl = verify_hex_table(f, module, byte, s0.1, s1.1)?;
        let (mut exit_reach, mut stack) = (FxHashSet::default(), vec![exit]);
        while let Some(b) = stack.pop() {
            if lp_set.contains(&b) || !exit_reach.insert(b) { continue; }
            for &s in cfg.succs(b) { if !lp_set.contains(&s) && !exit_reach.contains(&s) { stack.push(s); } }
        }
        let classify = |v: ValueId| -> Option<LiveOutKind> {
            if v == i_next { Some(LiveOutKind::IvEnd) }
            else if v == len_phi.latch_val || add_const_resolved(f, &fast_alias, v, len_phi.val, 0) == Some(2) { Some(LiveOutKind::LenFinal) }
            else if cap_phi.is_some_and(|c| v == c.val || resolve(v) == c.val) { Some(LiveOutKind::Cap) }
            else if ptr_phi.is_some_and(|p| v == p.val || resolve(v) == p.val) { Some(LiveOutKind::Ptr) }
            else { None }
        };
        let (mut seen_live, mut live_outs, mut rewrite_sites) = (FxHashMap::default(), Vec::new(), Vec::new());
        let mut record = |v: ValueId| -> Option<()> {
            let kind = classify(v)?;
            if seen_live.insert(v, kind).is_none() { live_outs.push((v, kind)); }
            Some(())
        };
        for &block in &cfg.rpo {
            if lp_set.contains(&block) { continue; }
            for id in f.block_insts(block) {
                let inst = f.insts[id.index()];
                if inst.op == Opcode::Phi {
                    for (pred, v) in f.phi_incomings(&inst) {
                        if outside(v) { continue; }
                        if (block == exit && pred == latch) || (!lp_set.contains(&pred) && dom.dominates(latch, pred)) {
                            record(v)?;
                            rewrite_sites.push(RewriteSite::PhiIncoming { iid: id, pred, val: v });
                        } else if !lp_set.contains(&pred) && exit_reach.contains(&pred) { return None; }
                    }
                } else {
                    let mut bad = false;
                    crate::passes::util::for_each_inst_value_use(f, &inst, |v| {
                        if bad || outside(v) { return; }
                        if dom.dominates(latch, block) {
                            if record(v).is_some() { rewrite_sites.push(RewriteSite::Inst(id, v)); } else { bad = true; }
                        } else if exit_reach.contains(&block) { bad = true; }
                    });
                    if bad { return None; }
                }
            }
        }
        let (d_src, d_dst) = (decompose_ptr(f, module, src), decompose_ptr(f, module, ptr_init));
        let static_noalias = alias_decomposed_with_param_safe(
            f, escapes, param_safe, &d_src, const_trip.unwrap_or(u64::MAX), &d_dst, u64::MAX,
        ) == AliasResult::NoAlias;
        return Some(HexEncodeLoop {
            pre, bb, exit, i_phi_iid, i_next, src, dst: ptr_init, bound, const_trip, hex_tbl,
            push: Some(Push::Ssa(SsaPush {
                latch, init, end, end_outside: outside(end), pointer_iv,
                len_phi_iid: len_phi.iid, len_init: len_phi.init, len_next: len_phi.latch_val,
                cap_phi: cap_phi.map(|c| (c.iid, c.latch_val)), cap_init,
                ptr_phi: ptr_phi.map(|p| (p.iid, p.latch_val)), static_noalias, live_outs, rewrite_sites,
            })),
        });
    }
    let (first, mid, second, last) = match *stores.as_slice() {
        [a, b, c, d] => (a, Some(b), c, d),
        [a, b, c] => (a, None, b, c),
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
        let [(a, 0, _), (b, 2, _)] = *checks.as_slice() else { return None };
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
        let [(cond, 0, true)] = *checks.as_slice() else { return None };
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
        push: Some(Push::Mem(MemPush { latch, init, pointer_iv })),
    })
}

fn append_val(
    func: &mut Function, bb: BlockId, op: Opcode, ty: TypeId, words: &[u32], aux: u16, vflags: ValueFlags,
) -> (InstId, ValueId) {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32; let vid = func.alloc_value(est, ty, vflags);
    let iid = func.append_inst(bb, Inst { op, flags: InstFlags::NONE, result: vid, ops_start, ops_len, aux });
    func.values[vid.index()].def = iid.raw();
    (iid, vid)
}

fn append_void(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(bb, Inst { op, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start, ops_len, aux: 0 });
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32; let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(bb, Inst {
        op: Opcode::ConstInt, flags: InstFlags::NONE, result: vid, ops_start: cidx, ops_len: 0, aux: 0,
    });
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_const_vec16(func: &mut Function, bb: BlockId, b16: [u8; 16]) -> ValueId {
    let mut bytes = [0u8; 64];
    bytes[..16].copy_from_slice(&b16);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len: 16 });
    let est = func.insts.len() as u32; let vid = func.alloc_value(est, TypeId::V128_I8, ValueFlags::CONST);
    let iid = func.append_inst(bb, Inst {
        op: Opcode::ConstVec, flags: InstFlags::NONE, result: vid, ops_start: cidx, ops_len: 0, aux: 0,
    });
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

#[allow(clippy::too_many_arguments)]
fn emit_neon_hex_16(
    func: &mut Function, bb: BlockId, src_ptr: ValueId, dst_ptr: ValueId,
    v_tbl: ValueId, v_0f: ValueId, v_4: ValueId, zip1_aux: u16, zip2_aux: u16, c16: ValueId,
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
        let l = &mut func.inst_links[cur.index()]; l.prev = InstId::INVALID; l.next = InstId::INVALID;
        cur = next;
    }
    let b = &mut func.blocks[bb.index()]; b.first_inst = InstId::INVALID; b.last_inst = InstId::INVALID;
}

fn apply_hex_encode_loop(func: &mut Function, h: &HexEncodeLoop) {
    let zip1_aux = func.aux_shuffles.len() as u16;
    func.aux_shuffles.push(ShuffleMask::from_slice(&ZIP1_16B).unwrap());
    let zip2_aux = func.aux_shuffles.len() as u16;
    func.aux_shuffles.push(ShuffleMask::from_slice(&ZIP2_16B).unwrap());

    if let Some(Push::Ssa(ssa)) = &h.push {
        apply_ssa_push(func, h, ssa, zip1_aux, zip2_aux);
        return;
    }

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
    let (init, latch, cursor) = if let Some(Push::Mem(p)) = &h.push {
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

fn replace_phi_incoming_val(func: &mut Function, iid: InstId, pred: BlockId, old: ValueId, new: ValueId) {
    let inst = func.insts[iid.index()];
    let (start, len) = crate::passes::util::operand_pool_span(func, &inst);
    for i in (0..len.saturating_sub(1)).step_by(2) {
        if func.operand_pool[start + i] == pred.raw() && func.operand_pool[start + i + 1] == old.raw() {
            func.operand_pool[start + i + 1] = new.raw();
        }
    }
}

fn set_phi_incomings(f: &mut Function, iid: InstId, inc: [(BlockId, ValueId); 3]) {
    let (ps, pl) = f.push_operands(&[
        inc[0].0.raw(), inc[0].1.raw(), inc[1].0.raw(), inc[1].1.raw(), inc[2].0.raw(), inc[2].1.raw(),
    ]);
    let inst = &mut f.insts[iid.index()]; inst.ops_start = ps; inst.ops_len = pl;
}

fn apply_ssa_push(func: &mut Function, h: &HexEncodeLoop, ssa: &SsaPush, zip1_aux: u16, zip2_aux: u16) {
    let (guard, setup, fallback, merge) = (func.create_block(), func.create_block(), func.create_block(), func.create_block());
    let (ptr_init, straight) = (h.dst, h.const_trip.filter(|&k| k == 8 || k == 16));
    let n = h.const_trip.map_or(h.bound, |k| append_const_int(func, guard, TypeId::I64, u128::from(k)));
    let valid = cmp(func, guard, ICmpPred::Ule, ssa.len_init, ssa.cap_init);
    let spare = bin(func, guard, Opcode::Sub, ssa.cap_init, ssa.len_init);
    let dst = bin(func, guard, Opcode::PtrOffset, ptr_init, ssa.len_init);
    let (c_aux, mut fast) = if let Some(k) = straight {
        let c_2n = append_const_int(func, guard, TypeId::I64, u128::from(k * 2));
        let fits = cmp(func, guard, ICmpPred::Uge, spare, c_2n);
        (c_2n, bin(func, guard, Opcode::And, valid, fits))
    } else {
        let (c8, one) = (append_const_int(func, guard, TypeId::I64, 8), append_const_int(func, guard, TypeId::I64, 1));
        let pairs = bin(func, guard, Opcode::LShr, spare, one);
        let fits = cmp(func, guard, ICmpPred::Ule, n, pairs);
        let mut ok = bin(func, guard, Opcode::And, valid, fits);
        if h.const_trip.is_none() {
            let enough = cmp(func, guard, ICmpPred::Uge, n, c8);
            ok = bin(func, guard, Opcode::And, ok, enough);
        }
        (c8, ok)
    };
    if !ssa.static_noalias {
        let bytes = if straight.is_some() { c_aux } else { bin(func, guard, Opcode::Add, n, n) };
        let safe = separate(func, guard, h.src, n, dst, bytes);
        fast = bin(func, guard, Opcode::And, fast, safe);
    }
    append_void(func, guard, Opcode::Branch, &[fast.raw(), setup.raw(), fallback.raw()]);
    append_void(func, fallback, Opcode::Jump, &[h.bb.raw()]);
    let v_tbl = append_const_vec16(func, setup, h.hex_tbl);
    let (fast_pred, len_final, iv_end) = if let Some(k) = straight {
        func.blocks[fallback.index()].cold = true;
        func.blocks[h.bb.index()].cold = true;
        if k == 8 {
            emit_neon_hex_8(func, setup, h.src, dst, v_tbl, zip1_aux);
        } else {
            let (v_0f, v_4) = (append_const_vec16(func, setup, [0x0f; 16]), append_const_vec16(func, setup, [4; 16]));
            emit_neon_hex_16(func, setup, h.src, dst, v_tbl, v_0f, v_4, zip1_aux, zip2_aux, n);
        }
        let len_f = if ssa.live_outs.iter().any(|&(_, lk)| lk == LiveOutKind::LenFinal) {
            bin(func, setup, Opcode::Add, ssa.len_init, c_aux)
        } else { ValueId::INVALID };
        let iv_e = if ssa.live_outs.iter().any(|&(_, lk)| lk == LiveOutKind::IvEnd) {
            if ssa.end_outside { ssa.end }
            else if ssa.pointer_iv { bin(func, setup, Opcode::PtrOffset, ssa.init, n) } else { n }
        } else { ValueId::INVALID };
        append_void(func, setup, Opcode::Jump, &[merge.raw()]);
        crate::passes::util::rename_phi_pred(func, h.bb, h.pre, fallback);
        (setup, len_f, iv_e)
    } else {
        let done_check = func.create_block();
        let (c0, c16) = (append_const_int(func, setup, TypeId::I64, 0), append_const_int(func, setup, TypeId::I64, 16));
        let processed = emit_chunks(func, setup, done_check, h.src, dst, n, v_tbl, zip1_aux, zip2_aux, c0, c_aux, c16);
        let delta = bin(func, done_check, Opcode::Add, processed, processed);
        let len_after = bin(func, done_check, Opcode::Add, ssa.len_init, delta);
        let cursor = if ssa.pointer_iv { bin(func, done_check, Opcode::PtrOffset, ssa.init, processed) } else { processed };
        let done = cmp(func, done_check, ICmpPred::Eq, processed, n);
        append_void(func, done_check, Opcode::Branch, &[done.raw(), merge.raw(), h.bb.raw()]);
        set_phi_incomings(func, h.i_phi_iid, [(fallback, ssa.init), (done_check, cursor), (ssa.latch, h.i_next)]);
        set_phi_incomings(func, ssa.len_phi_iid, [(fallback, ssa.len_init), (done_check, len_after), (ssa.latch, ssa.len_next)]);
        if let Some((iid, cl)) = ssa.cap_phi { set_phi_incomings(func, iid, [(fallback, ssa.cap_init), (done_check, ssa.cap_init), (ssa.latch, cl)]); }
        if let Some((iid, pl)) = ssa.ptr_phi { set_phi_incomings(func, iid, [(fallback, ptr_init), (done_check, ptr_init), (ssa.latch, pl)]); }
        (done_check, len_after, cursor)
    };
    replace_terminator_target(func, h.pre, h.bb, guard);
    let mut merged: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &(orig, kind) in &ssa.live_outs {
        let fast_v = match kind {
            LiveOutKind::LenFinal => len_final, LiveOutKind::Cap => ssa.cap_init,
            LiveOutKind::Ptr => ptr_init, LiveOutKind::IvEnd => iv_end,
        };
        let ty = func.value_type(orig).unwrap();
        merged.insert(orig, value(func, merge, Opcode::Phi, ty, &[ssa.latch.raw(), orig.raw(), fast_pred.raw(), fast_v.raw()]));
    }
    for site in &ssa.rewrite_sites {
        match *site {
            RewriteSite::Inst(iid, orig) => { crate::passes::util::replace_use_in_inst(func, iid, orig, merged[&orig]); }
            RewriteSite::PhiIncoming { iid, pred, val } => replace_phi_incoming_val(func, iid, pred, val, merged[&val]),
        }
    }
    replace_terminator_target(func, ssa.latch, h.exit, merge);
    crate::passes::util::rename_phi_pred(func, h.exit, ssa.latch, merge);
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
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || !crate::passes::multiversion_post_fp::x86_can_use_v3_simd(func, cfg)
        || func.meta.cold
        || func.blocks.len() < 3
    {
        return false;
    }
    if !func.insts.iter().any(|i| i.op == Opcode::Store && !i.flags.contains(InstFlags::VOLATILE)) {
        return false;
    }

    let mut changed = false;
    let mut transformed: FxHashSet<BlockId> = FxHashSet::default();
    for _ in 0..8 {
        let found: Vec<Result<HexEncodeLoop, ShiftedCopyLoop>> = {
            let escapes = compute_escape_map(func, None);
            let param_safe = compute_noalias_param_safe(func, None);
            let (cfg_info, dom, loops) = analyses.cfg_dom_loops(func);
            let mut out = Vec::new();
            for lp in &loops.loops {
                if transformed.contains(&lp.header) { continue; }
                if let Some(m) = match_hex_or_copy(func, module, cfg_info, lp, &escapes, &param_safe) {
                    out.push(m);
                } else if let Some(h) = match_push(func, module, cfg_info, dom, lp, &escapes, &param_safe) {
                    out.push(Ok(h));
                }
            }
            out
        };
        if found.is_empty() { break; }
        let mut dynamic_exits: FxHashSet<BlockId> = FxHashSet::default();
        let (mut round_changed, mut retry_after_ssa) = (false, false);
        for item in &found {
            match item {
                Ok(h) => {
                    if dynamic_exits.contains(&h.bb) { continue; }
                    let is_ssa = matches!(h.push, Some(Push::Ssa(_)));
                    if h.push.is_some() || !matches!(h.const_trip, Some(8 | 16)) {
                        dynamic_exits.insert(h.exit);
                    }
                    transformed.insert(h.bb);
                    apply_hex_encode_loop(func, h);
                    round_changed = true; changed = true;
                    if is_ssa && found.len() > 1 { retry_after_ssa = true; break; }
                }
                Err(c) => {
                    if dynamic_exits.contains(&c.bb) { continue; }
                    transformed.insert(c.bb);
                    apply_shifted_copy_loop(func, c);
                    round_changed = true; changed = true;
                }
            }
        }
        if !round_changed { break; }
        func.recompute_cfg();
        analyses.invalidate(crate::pipeline::PreservedAnalyses::NONE);
        if !retry_after_ssa { break; }
    }
    changed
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
        let dr = vr.memory_mut().alloc_external(&[0u8; 40], 1, true);
        let so = vo.memory_mut().alloc_external(&src_bytes, 1, false);
        let d_o = vo.memory_mut().alloc_external(&[0u8; 40], 1, true);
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

    #[test]
    fn ssa_promoted_4phi_hex_push_matches_scalar() {
        for exact in [true, false] { check_ssa_push(exact); }
    }

    fn check_ssa_push(exact: bool) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let table = mb.add_data("digits", 1, wz_ir::DataSection::Rodata, super::HEX_LOWER.to_vec());
        let grow_id = mb.declare_function("grow_one", vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(grow_id);
            let (slot, grown) = (b.param(0), b.param(1));
            let [g_entry, g_copy, g_done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(g_entry);
            let (c8, c16, c64) = (b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16), b.const_int(TypeId::I64, 64));
            let (pp, lp) = (b.ptr_offset(slot, c8), b.ptr_offset(slot, c16));
            let (cap, ptr, len) = (b.load(slot, TypeId::I64, 8), b.load(pp, TypeId::PTR, 8), b.load(lp, TypeId::I64, 8));
            let same = b.icmp(ICmpPred::Eq, ptr, grown);
            b.branch(same, g_done, g_copy);
            b.switch_to_block(g_copy);
            b.memcpy(grown, ptr, len, 1, false);
            b.jump(g_done);
            b.switch_to_block(g_done);
            let new_cap = b.add(cap, c64);
            b.store(slot, new_cap, 8); b.store(pp, grown, 8);
            b.ret(&[]); b.finish();
        }
        let id = mb.declare_function(
            "ssa_hex", vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64], CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(id);
            let (src, out, n_param, len_init, cap_init, grown) = (b.param(0), b.param(1), b.param(2), b.param(3), b.param(4), b.param(5));
            let [entry, hdr, slow0, join0, slow1, latch, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (c1, c8, c16) = (b.const_int(TypeId::I64, 1), b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16));
            let (c4_8, c0f_8) = (b.const_int(TypeId::I8, 4), b.const_int(TypeId::I8, 0x0f));
            let slot = b.create_slot(24, 8);
            let hdr_p = b.addr_of_slot(slot);
            let (pp, lp) = (b.ptr_offset(hdr_p, c8), b.ptr_offset(hdr_p, c16));
            let tbl = b.addr_of_data(table);
            let bound = if exact { c8 } else { n_param };
            let end = b.ptr_offset(src, bound);
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (sp_phi, sp) = b.phi(TypeId::PTR, &[(entry, src)]);
            let (len_phi, len) = b.phi(TypeId::I64, &[(entry, len_init)]);
            let (cap_phi, cap) = b.phi(TypeId::I64, &[(entry, cap_init)]);
            let (ptr_phi, ptr) = b.phi(TypeId::PTR, &[(entry, out)]);
            let byte = b.load(sp, TypeId::I8, 1);
            let full0 = b.icmp(ICmpPred::Eq, len, cap);
            b.branch(full0, slow0, join0);
            b.switch_to_block(slow0);
            b.store(hdr_p, cap, 8); b.store(pp, ptr, 8); b.store(lp, len, 8);
            b.call(grow_id, &[hdr_p, grown], TypeId::VOID, None, None);
            let (cap_s0, ptr_s0) = (b.load(hdr_p, TypeId::I64, 8), b.load(pp, TypeId::PTR, 8));
            b.jump(join0);
            b.switch_to_block(join0);
            let (_, cap0) = b.phi(TypeId::I64, &[(hdr, cap), (slow0, cap_s0)]);
            let (_, ptr0) = b.phi(TypeId::PTR, &[(hdr, ptr), (slow0, ptr_s0)]);
            let hi = b.binop(Opcode::LShr, InstFlags::NONE, byte, c4_8);
            let hi_i = b.cast(Opcode::ZExt, hi, TypeId::I64);
            let hi_p = b.ptr_offset(tbl, hi_i); let hi_c = b.load(hi_p, TypeId::I8, 1);
            let d0 = b.ptr_offset(ptr0, len); b.store(d0, hi_c, 1);
            let len1 = b.add(len, c1);
            let full1 = b.icmp(ICmpPred::Eq, len1, cap0);
            b.branch(full1, slow1, latch);
            b.switch_to_block(slow1);
            b.store(hdr_p, cap0, 8); b.store(pp, ptr0, 8); b.store(lp, len1, 8);
            b.call(grow_id, &[hdr_p, grown], TypeId::VOID, None, None);
            let (cap_s1, ptr_s1) = (b.load(hdr_p, TypeId::I64, 8), b.load(pp, TypeId::PTR, 8));
            b.jump(latch);
            b.switch_to_block(latch);
            let (_, cap1) = b.phi(TypeId::I64, &[(join0, cap0), (slow1, cap_s1)]);
            let (_, ptr1) = b.phi(TypeId::PTR, &[(join0, ptr0), (slow1, ptr_s1)]);
            let lo = b.binop(Opcode::And, InstFlags::NONE, byte, c0f_8);
            let lo_i = b.cast(Opcode::ZExt, lo, TypeId::I64);
            let lo_p = b.ptr_offset(tbl, lo_i); let lo_c = b.load(lo_p, TypeId::I8, 1);
            let d1 = b.ptr_offset(ptr1, len1); b.store(d1, lo_c, 1);
            let len2 = b.add(len1, c1);
            let sp_next = b.ptr_offset(sp, c1);
            b.add_phi_incoming(sp_phi, latch, sp_next); b.add_phi_incoming(len_phi, latch, len2);
            b.add_phi_incoming(cap_phi, latch, cap1); b.add_phi_incoming(ptr_phi, latch, ptr1);
            let more = b.icmp(ICmpPred::Ne, sp_next, end);
            b.branch(more, hdr, exit);
            b.switch_to_block(exit);
            let mut h = len2;
            let c0_64 = b.const_int(TypeId::I64, 0);
            let (h_lp, hb, h_done) = (b.create_block(), b.create_block(), b.create_block());
            b.jump(h_lp);
            b.switch_to_block(h_lp);
            let (ki_p, ki) = b.phi(TypeId::I64, &[(exit, c0_64)]);
            let (ha_p, ha) = b.phi(TypeId::I64, &[(exit, h)]);
            let done_h = b.icmp(ICmpPred::Uge, ki, len2);
            b.branch(done_h, h_done, hb);
            b.switch_to_block(hb);
            let cp = b.ptr_offset(ptr1, ki); let cb = b.load(cp, TypeId::I8, 1);
            let ch = b.cast(Opcode::ZExt, cb, TypeId::I64);
            let mult = b.const_int(TypeId::I64, 131);
            let hm = b.mul(ha, mult); let nh = b.add(hm, ch);
            let nk = b.add(ki, c1);
            b.add_phi_incoming(ki_p, hb, nk); b.add_phi_incoming(ha_p, hb, nh);
            b.jump(h_lp);
            b.switch_to_block(h_done);
            h = b.binop(Opcode::Xor, InstFlags::NONE, ha, cap1);
            b.ret(&[h]); b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let orig = m.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        assert!(m.defined_func(id).unwrap().insts.iter().any(|i| i.op == Opcode::VecSwizzle));
        let cases: &[(u64, u64, u64, bool)] = if exact {
            &[(8, 2, 32, false), (8, 2, 18, false), (8, 2, 10, false), (8, 0, 32, true)]
        } else {
            &[(5, 1, 32, false), (8, 2, 18, false), (19, 3, 64, false), (25, 0, 64, false), (19, 2, 12, false), (16, 0, 64, true)]
        };
        for &(n, l0, c0, overlap) in cases {
            let src_data: Vec<u8> = (0u8..32).map(|x| x.wrapping_mul(29).wrapping_add(7)).collect();
            let mut buf_init = vec![0x5au8; 96];
            if overlap { buf_init[..32].copy_from_slice(&src_data); }
            let run_one = |mod_ref: &wz_ir::Module| -> u64 {
                let mut vm = Interpreter::new(mod_ref, InterpConfig::default());
                let out_p = vm.memory_mut().alloc_external(&buf_init, 1, true);
                let src_p = if overlap { out_p } else { vm.memory_mut().alloc_external(&src_data, 1, false) };
                let grown_p = vm.memory_mut().alloc_external(&[0u8; 160], 1, true);
                let InterpStatus::Returned(r) = vm.run(id, &[
                    InterpValue::Ptr(src_p), InterpValue::Ptr(out_p), InterpValue::i64(n as i64),
                    InterpValue::i64(l0 as i64), InterpValue::i64(c0 as i64), InterpValue::Ptr(grown_p),
                ]).unwrap().status else { panic!("interp failed") };
                r[0].as_u64().unwrap()
            };
            assert_eq!(run_one(&orig), run_one(&m), "exact={exact} n={n} l0={l0} c0={c0} overlap={overlap}");
        }
    }
}
