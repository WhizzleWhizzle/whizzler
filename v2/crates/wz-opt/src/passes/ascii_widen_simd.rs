//! 16-byte NEON ASCII widening fast path (`u8 -> u16` / `u8 -> u32`) for UTF-8 transcoding
//! `Vec::extend` / `SpecFromIterNested::from_iter` loops (e.g. `EncodeUtf16::from_iter`,
//! `str::chars().collect::<Vec<char>>()`).
//!
//! Recognizes single-latch loops whose ASCII fast path (`*src_ptr < 0x80` when optional
//! `pending == 0`) strictly performs:
//!   `dst_ptr[dst_len] = (*src_ptr) as u16|u32; src_ptr += 1; dst_len += 1;`
//! with all other loop-carried state unchanged.
//!
//! Prepends a 16-byte `V128_I8` SIMD loop guarded by a wrap-safe dynamic no-overlap check:
//!   `v = Load(V128_I8, cur_src)` -> `Uge(v, 0x80)` -> `VecMovemask`
//!   all-ASCII => `VecShuffle(v, 0, ZIP1/ZIP2)` (`zip1.16b`/`zip2.16b` -> `stp q, q`)!
//! On any non-ASCII byte, drains the `0..=15` leading ASCII bytes and returns to the
//! scalar header with `simd_mode = false` (re-enabled automatically after capacity growth
//! or any multi-byte UTF-8 / surrogate step), preserving 100% bit-exactness on arbitrary UTF-8.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, ShuffleMask,
    TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::{CfgInfo, LoopInfo};
use crate::passes::util::{
    const_int_of, first_non_phi_inst, insert_const_int_at_block_top, insert_const_int_before,
    replace_terminator_target, split_block_before,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig, PreservedAnalyses};

const ZIP1_16B: [u8; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
const ZIP2_16B: [u8; 16] = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];
const ZIP1_8H: [u8; 8] = [0, 8, 1, 9, 2, 10, 3, 11];
const ZIP2_8H: [u8; 8] = [4, 12, 5, 13, 6, 14, 7, 15];

const MAX_LOOP_BLOCKS: usize = 48;
const MAX_ASCII_HOPS: usize = 12;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SymVal {
    Const(u128, u8),
    AsciiByte(u8),
    SrcPtr,
    SrcPtrPlus1,
    PhiRef(ValueId),
    PhiPlus1(ValueId),
    Unknown,
}

struct AsciiWidenLoop {
    hdr: BlockId,
    latch: BlockId,
    check_eof: BlockId,
    outside_preds: Vec<BlockId>,
    pending_phi: Option<(InstId, ValueId, TypeId)>,
    src_ptr_phi_iid: InstId,
    src_ptr_phi: ValueId,
    src_ptr_latch: ValueId,
    src_end: ValueId,
    dst_ptr: ValueId,
    dst_cap_phi: Option<ValueId>,
    dst_cap: ValueId,
    dst_cap_latch: ValueId,
    dst_len_phi_iid: InstId,
    dst_len_phi: ValueId,
    elem_shift: u8, // 1 for u16, 2 for u32
}

#[inline]
fn def_inst(func: &Function, v: ValueId) -> Option<&Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize)
}

fn is_loop_invariant_val(func: &Function, v: ValueId, loop_blocks: &FxHashSet<BlockId>) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.flags.contains(ValueFlags::CONST) {
        return true;
    }
    let def_iid = InstId::new(meta.def);
    for &bb in loop_blocks {
        if func.block_insts(bb).any(|id| id == def_iid) {
            return false;
        }
    }
    true
}

fn block_has_side_effects_before_term(func: &Function, bb: BlockId, allow_byte_load: bool) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    for iid in func.block_insts(bb) {
        if iid == last {
            break;
        }
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Phi
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::PtrToInt
            | Opcode::IntToPtr
            | Opcode::Bitcast
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Add
            | Opcode::Sub
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {}
            Opcode::Load if allow_byte_load && !inst.flags.contains(InstFlags::VOLATILE) => {}
            _ => return true,
        }
    }
    false
}

fn match_zero_branch(
    func: &Function,
    bb: BlockId,
    hdr_phis: &FxHashMap<ValueId, InstId>,
) -> Option<(InstId, ValueId, TypeId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let cmp = def_inst(func, ValueId::new(ops[0]))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cops = func.inst_raw_operands(cmp);
    if cops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let v = if const_int_of(func, b).is_some_and(|(k, _)| k == 0) {
        a
    } else if const_int_of(func, a).is_some_and(|(k, _)| k == 0) {
        b
    } else {
        return None;
    };
    let &piid = hdr_phis.get(&v)?;
    let ty = func.value_type(v)?;
    if !matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64) {
        return None;
    }
    let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
    let zero_bb = match pred {
        ICmpPred::Eq => t_bb,
        ICmpPred::Ne => f_bb,
        _ => return None,
    };
    Some((piid, v, ty, zero_bb))
}

fn match_eof_branch(
    func: &Function,
    bb: BlockId,
    hdr_phis: &FxHashMap<ValueId, InstId>,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(InstId, ValueId, ValueId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let cmp = def_inst(func, ValueId::new(ops[0]))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cops = func.inst_raw_operands(cmp);
    if cops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    if func.value_type(a) != Some(TypeId::PTR) || func.value_type(b) != Some(TypeId::PTR) {
        return None;
    }
    let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
    let (src_ptr, src_end, swapped) = if hdr_phis.contains_key(&a) && is_loop_invariant_val(func, b, loop_blocks) {
        (a, b, false)
    } else if hdr_phis.contains_key(&b) && is_loop_invariant_val(func, a, loop_blocks) {
        (b, a, true)
    } else {
        return None;
    };
    let (eof_bb, load_bb) = match (pred, swapped) {
        (ICmpPred::Eq, _) => (t_bb, f_bb),
        (ICmpPred::Ne, _) => (f_bb, t_bb),
        (ICmpPred::Uge, false) | (ICmpPred::Ule, true) => (t_bb, f_bb),
        (ICmpPred::Ult, false) | (ICmpPred::Ugt, true) => (f_bb, t_bb),
        _ => return None,
    };
    if loop_blocks.contains(&eof_bb) || !loop_blocks.contains(&load_bb) {
        return None;
    }
    Some((hdr_phis[&src_ptr], src_ptr, src_end, load_bb))
}

fn match_ascii_byte_branch(
    func: &Function,
    bb: BlockId,
    src_ptr: ValueId,
) -> Option<(ValueId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));

    // Find non-volatile `I8` load from `src_ptr` in `bb`.
    let mut byte_val = ValueId::INVALID;
    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Load
            && !inst.flags.contains(InstFlags::VOLATILE)
            && func.value_type(inst.result) == Some(TypeId::I8)
            && func.inst_raw_operands(&inst).first().copied() == Some(src_ptr.raw())
        {
            byte_val = inst.result;
            break;
        }
    }
    if byte_val.is_invalid() {
        return None;
    }

    let cmp = def_inst(func, ValueId::new(ops[0]))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cops = func.inst_raw_operands(cmp);
    if cops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    let is_byte_or_zext = |v: ValueId| -> bool {
        if v == byte_val {
            return true;
        }
        def_inst(func, v).is_some_and(|i| {
            i.op == Opcode::ZExt && func.inst_raw_operands(i).first().copied() == Some(byte_val.raw())
        })
    };

    // Pattern 1: `b <u 0x80` / `b <=u 0x7f` / `b >=u 0x80` / `b >u 0x7f` / `b >=s 0` / `b <s 0`
    let ascii_on_true = if is_byte_or_zext(a) {
        let (k, w) = const_int_of(func, b)?;
        match pred {
            ICmpPred::Ult if k == 0x80 => true,
            ICmpPred::Ule if k == 0x7f => true,
            ICmpPred::Uge if k == 0x80 => false,
            ICmpPred::Ugt if k == 0x7f => false,
            ICmpPred::Sge if k == 0 && w == 8 => true,
            ICmpPred::Slt if k == 0 && w == 8 => false,
            _ => return None,
        }
    } else if is_byte_or_zext(b) {
        let (k, w) = const_int_of(func, a)?;
        match pred {
            ICmpPred::Ugt if k == 0x80 => true,
            ICmpPred::Uge if k == 0x7f => true,
            ICmpPred::Ule if k == 0x80 => false,
            ICmpPred::Ult if k == 0x7f => false,
            ICmpPred::Sle if k == 0 && w == 8 => true,
            ICmpPred::Sgt if k == 0 && w == 8 => false,
            _ => return None,
        }
    } else {
        // Pattern 2: `(b & 0x80) == 0` / `!= 0`
        let (and_v, zero_k) = if const_int_of(func, b).is_some_and(|(k, _)| k == 0) {
            (a, 0u128)
        } else if const_int_of(func, a).is_some_and(|(k, _)| k == 0) {
            (b, 0u128)
        } else {
            return None;
        };
        let _ = zero_k;
        let and_i = def_inst(func, and_v)?;
        if and_i.op != Opcode::And {
            return None;
        }
        let aops = func.inst_raw_operands(and_i);
        if aops.len() < 2 {
            return None;
        }
        let (x, y) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
        let ok = (is_byte_or_zext(x) && const_int_of(func, y).is_some_and(|(k, _)| k == 0x80))
            || (is_byte_or_zext(y) && const_int_of(func, x).is_some_and(|(k, _)| k == 0x80));
        if !ok {
            return None;
        }
        match pred {
            ICmpPred::Eq => true,
            ICmpPred::Ne => false,
            _ => return None,
        }
    };

    Some((byte_val, if ascii_on_true { t_bb } else { f_bb }))
}

fn eval_sym_val(
    func: &Function,
    env: &FxHashMap<ValueId, SymVal>,
    v: ValueId,
) -> SymVal {
    if let Some(&sv) = env.get(&v) {
        return sv;
    }
    if let Some((k, w)) = const_int_of(func, v) {
        return SymVal::Const(k, w);
    }
    SymVal::Unknown
}

fn eval_sym_icmp(pred: ICmpPred, lhs: SymVal, rhs: SymVal) -> Option<bool> {
    match (lhs, rhs) {
        (SymVal::Const(a, _), SymVal::Const(b, _)) => Some(match pred {
            ICmpPred::Eq => a == b,
            ICmpPred::Ne => a != b,
            ICmpPred::Ult => a < b,
            ICmpPred::Ule => a <= b,
            ICmpPred::Ugt => a > b,
            ICmpPred::Uge => a >= b,
            _ => return None,
        }),
        (SymVal::AsciiByte(_), SymVal::AsciiByte(_)) => match pred {
            ICmpPred::Eq | ICmpPred::Ule | ICmpPred::Uge => Some(true),
            ICmpPred::Ne | ICmpPred::Ult | ICmpPred::Ugt => Some(false),
            _ => None,
        },
        (SymVal::AsciiByte(_), SymVal::Const(c, _)) => match pred {
            ICmpPred::Ult if c >= 0x80 => Some(true),
            ICmpPred::Ule if c >= 0x7f => Some(true),
            ICmpPred::Uge if c >= 0x80 => Some(false),
            ICmpPred::Ugt if c >= 0x7f => Some(false),
            ICmpPred::Eq if c >= 0x80 => Some(false),
            ICmpPred::Ne if c >= 0x80 => Some(true),
            _ => None,
        },
        (SymVal::Const(c, _), SymVal::AsciiByte(_)) => match pred {
            ICmpPred::Ugt if c >= 0x80 => Some(true),
            ICmpPred::Uge if c >= 0x7f => Some(true),
            ICmpPred::Ule if c >= 0x80 => Some(false),
            ICmpPred::Ult if c >= 0x7f => Some(false),
            ICmpPred::Eq if c >= 0x80 => Some(false),
            ICmpPred::Ne if c >= 0x80 => Some(true),
            _ => None,
        },
        _ => None,
    }
}

fn match_scaled_index(func: &Function, off_v: ValueId, dst_len: ValueId, elem_shift: u8) -> bool {
    let Some(inst) = def_inst(func, off_v) else {
        return false;
    };
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Shl => a == dst_len && const_int_of(func, b).is_some_and(|(k, _)| k == u128::from(elem_shift)),
        Opcode::Mul => {
            let stride = 1u128 << elem_shift;
            (a == dst_len && const_int_of(func, b).is_some_and(|(k, _)| k == stride))
                || (b == dst_len && const_int_of(func, a).is_some_and(|(k, _)| k == stride))
        }
        _ => false,
    }
}

fn try_match_ascii_widen_loop(
    func: &Function,
    cfg: &CfgInfo,
    lp: &LoopInfo,
) -> Option<AsciiWidenLoop> {
    let hdr = lp.header;
    if func.blocks[hdr.index()].cold
        || lp.blocks.len() > MAX_LOOP_BLOCKS
        || lp.latches.len() != 1
    {
        return None;
    }
    let latch = lp.latches[0];
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    let outside_preds: Vec<BlockId> = cfg
        .preds(hdr)
        .iter()
        .copied()
        .filter(|p| !loop_blocks.contains(p))
        .collect();
    if outside_preds.is_empty() {
        return None;
    }

    let mut hdr_phis: FxHashMap<ValueId, InstId> = FxHashMap::default();
    let mut hdr_phi_list: Vec<(InstId, ValueId)> = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        hdr_phis.insert(inst.result, iid);
        hdr_phi_list.push((iid, inst.result));
    }
    if hdr_phi_list.len() < 2 || hdr_phi_list.len() > 10 {
        return None;
    }
    if block_has_side_effects_before_term(func, hdr, false) {
        return None;
    }

    // 1. Optional `pending == 0` guard in `hdr`.
    let (pending_phi, check_eof) = if let Some((piid, pval, pty, zbb)) =
        match_zero_branch(func, hdr, &hdr_phis)
    {
        if !loop_blocks.contains(&zbb)
            || zbb == hdr
            || cfg.preds(zbb) != [hdr]
            || func.block_insts(zbb).next().is_some_and(|id| func.insts[id.index()].op == Opcode::Phi)
            || block_has_side_effects_before_term(func, zbb, false)
        {
            return None;
        }
        (Some((piid, pval, pty)), zbb)
    } else {
        (None, hdr)
    };

    // 2. EOF check `src_ptr == src_end` -> exit else `load_bb`.
    let (src_ptr_phi_iid, src_ptr_phi, src_end, load_bb) =
        match_eof_branch(func, check_eof, &hdr_phis, &loop_blocks)?;
    if load_bb == hdr
        || load_bb == check_eof
        || cfg.preds(load_bb) != [check_eof]
        || func.block_insts(load_bb).next().is_some_and(|id| func.insts[id.index()].op == Opcode::Phi)
        || block_has_side_effects_before_term(func, load_bb, true)
    {
        return None;
    }

    // 3. Load byte `b` and branch `b < 0x80 -> ascii_bb`.
    let (byte_val, ascii_bb) = match_ascii_byte_branch(func, load_bb, src_ptr_phi)?;
    if !loop_blocks.contains(&ascii_bb) || ascii_bb == hdr {
        return None;
    }

    // 4. Symbolic simulation of the ASCII-only path from `load_bb -> ascii_bb -> ... -> hdr`.
    let mut env: FxHashMap<ValueId, SymVal> = FxHashMap::default();
    for &(_, pv) in &hdr_phi_list {
        env.insert(pv, SymVal::PhiRef(pv));
    }
    env.insert(src_ptr_phi, SymVal::SrcPtr);
    if let Some((_, pval, pty)) = pending_phi {
        env.insert(pval, SymVal::Const(0, pty.int_bits()?));
    }
    env.insert(byte_val, SymVal::AsciiByte(8));

    // Seed pure instructions in `load_bb` (e.g. `next_src = PtrOffset(src_ptr, 1)`).
    let load_last = func.blocks[load_bb.index()].last_inst;
    for iid in func.block_insts(load_bb) {
        if iid == load_last {
            break;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::PtrOffset {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2
                && eval_sym_val(func, &env, ValueId::new(ops[0])) == SymVal::SrcPtr
                && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(k, _)| k == 1)
            {
                env.insert(inst.result, SymVal::SrcPtrPlus1);
            }
        }
    }

    let mut visited_path: FxHashSet<BlockId> = FxHashSet::default();
    let mut prev_bb = load_bb;
    let mut cur_bb = ascii_bb;
    let mut cap_pair: Option<(ValueId, ValueId)> = None; // (dst_len_phi, dst_cap)
    let mut store_match: Option<(ValueId, u8)> = None; // (dst_ptr, elem_shift)

    for _ in 0..MAX_ASCII_HOPS {
        if !visited_path.insert(cur_bb) || !loop_blocks.contains(&cur_bb) {
            return None;
        }
        let last = func.blocks[cur_bb.index()].last_inst;
        if last.is_invalid() {
            return None;
        }

        for iid in func.block_insts(cur_bb) {
            if iid == last {
                break;
            }
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi => {
                    let inc = func
                        .phi_incomings(&inst)
                        .into_iter()
                        .find_map(|(p, v)| (p == prev_bb).then_some(v))?;
                    let sv = eval_sym_val(func, &env, inc);
                    env.insert(inst.result, sv);
                }
                Opcode::ConstInt | Opcode::ConstZero => {
                    if let Some((k, w)) = const_int_of(func, inst.result) {
                        env.insert(inst.result, SymVal::Const(k, w));
                    }
                }
                Opcode::ZExt if !ops.is_empty() => {
                    let dst_w = func.value_type(inst.result).and_then(|t| t.int_bits()).unwrap_or(0);
                    let sv = match eval_sym_val(func, &env, ValueId::new(ops[0])) {
                        SymVal::AsciiByte(_) if dst_w >= 8 => SymVal::AsciiByte(dst_w),
                        SymVal::Const(k, _) if dst_w > 0 => SymVal::Const(k, dst_w),
                        _ => SymVal::Unknown,
                    };
                    env.insert(inst.result, sv);
                }
                Opcode::Trunc if !ops.is_empty() => {
                    let dst_w = func.value_type(inst.result).and_then(|t| t.int_bits()).unwrap_or(0);
                    let sv = match eval_sym_val(func, &env, ValueId::new(ops[0])) {
                        SymVal::AsciiByte(_) if dst_w >= 8 => SymVal::AsciiByte(dst_w),
                        SymVal::Const(k, _) if dst_w > 0 && dst_w <= 64 => {
                            let mask = if dst_w == 64 { u128::MAX } else { (1u128 << dst_w) - 1 };
                            SymVal::Const(k & mask, dst_w)
                        }
                        _ => SymVal::Unknown,
                    };
                    env.insert(inst.result, sv);
                }
                Opcode::And if ops.len() >= 2 => {
                    let a = eval_sym_val(func, &env, ValueId::new(ops[0]));
                    let b = eval_sym_val(func, &env, ValueId::new(ops[1]));
                    let sv = match (a, b) {
                        (SymVal::AsciiByte(w), SymVal::Const(m, _))
                        | (SymVal::Const(m, _), SymVal::AsciiByte(w))
                            if (m & 0x7f) == 0x7f =>
                        {
                            SymVal::AsciiByte(w)
                        }
                        (SymVal::Const(x, w), SymVal::Const(y, _)) => SymVal::Const(x & y, w),
                        _ => SymVal::Unknown,
                    };
                    env.insert(inst.result, sv);
                }
                Opcode::Add if ops.len() >= 2 => {
                    let a = eval_sym_val(func, &env, ValueId::new(ops[0]));
                    let b = eval_sym_val(func, &env, ValueId::new(ops[1]));
                    let sv = match (a, b) {
                        (SymVal::PhiRef(p), SymVal::Const(1, _))
                        | (SymVal::Const(1, _), SymVal::PhiRef(p)) => SymVal::PhiPlus1(p),
                        (SymVal::Const(x, w), SymVal::Const(y, _)) if w <= 64 => {
                            let mask = if w == 64 { u128::MAX } else { (1u128 << w) - 1 };
                            SymVal::Const(x.wrapping_add(y) & mask, w)
                        }
                        _ => SymVal::Unknown,
                    };
                    env.insert(inst.result, sv);
                }
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let a = eval_sym_val(func, &env, ValueId::new(ops[0]));
                    let b = eval_sym_val(func, &env, ValueId::new(ops[1]));
                    let sv = match (a, b) {
                        (SymVal::SrcPtr, SymVal::Const(1, _)) => SymVal::SrcPtrPlus1,
                        _ => SymVal::Unknown,
                    };
                    env.insert(inst.result, sv);
                }
                Opcode::ICmp if ops.len() >= 2 => {
                    let sv = ICmpPred::from_u16(inst.aux)
                        .and_then(|pred| {
                            let a = eval_sym_val(func, &env, ValueId::new(ops[0]));
                            let b = eval_sym_val(func, &env, ValueId::new(ops[1]));
                            eval_sym_icmp(pred, a, b)
                        })
                        .map_or(SymVal::Unknown, |res| SymVal::Const(u128::from(res), 1));
                    env.insert(inst.result, sv);
                }
                Opcode::Select if ops.len() >= 3 => {
                    let c = eval_sym_val(func, &env, ValueId::new(ops[0]));
                    let sv = match c {
                        SymVal::Const(k, _) => {
                            let chosen = if k != 0 { ops[1] } else { ops[2] };
                            eval_sym_val(func, &env, ValueId::new(chosen))
                        }
                        _ => SymVal::Unknown,
                    };
                    env.insert(inst.result, sv);
                }
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                    // Must happen after capacity check and at most once.
                    let (dst_len_phi, _) = cap_pair?;
                    if store_match.is_some() {
                        return None;
                    }
                    let addr_v = ValueId::new(ops[0]);
                    let val_v = ValueId::new(ops[1]);
                    let elem_shift = match eval_sym_val(func, &env, val_v) {
                        SymVal::AsciiByte(16) if func.value_type(val_v) == Some(TypeId::I16) => 1u8,
                        SymVal::AsciiByte(32) if func.value_type(val_v) == Some(TypeId::I32) => 2u8,
                        _ => return None,
                    };
                    let addr_i = def_inst(func, addr_v)?;
                    if addr_i.op != Opcode::PtrOffset {
                        return None;
                    }
                    let aops = func.inst_raw_operands(addr_i);
                    if aops.len() < 2 {
                        return None;
                    }
                    let base_v = ValueId::new(aops[0]);
                    let off_v = ValueId::new(aops[1]);
                    if !match_scaled_index(func, off_v, dst_len_phi, elem_shift) {
                        return None;
                    }
                    let resolved_dst = match eval_sym_val(func, &env, base_v) {
                        SymVal::PhiRef(p) if func.value_type(p) == Some(TypeId::PTR) => p,
                        _ if is_loop_invariant_val(func, base_v, &loop_blocks)
                            && func.value_type(base_v) == Some(TypeId::PTR) =>
                        {
                            base_v
                        }
                        _ => return None,
                    };
                    store_match = Some((resolved_dst, elem_shift));
                }
                Opcode::Bitcast
                | Opcode::Sub
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::Mul
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                _ => return None, // Reject any call, volatile, extra load, trap, etc.
            }
        }

        let term = func.insts[last.index()];
        let tops = func.inst_raw_operands(&term);
        match term.op {
            Opcode::Jump if !tops.is_empty() => {
                let tgt = BlockId::new(tops[0]);
                if tgt == hdr {
                    if cur_bb != latch {
                        return None;
                    }
                    break;
                }
                prev_bb = cur_bb;
                cur_bb = tgt;
            }
            Opcode::Branch if tops.len() >= 3 && tops[1] != tops[2] => {
                let cond_v = ValueId::new(tops[0]);
                let (t_bb, f_bb) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
                if let SymVal::Const(k, _) = eval_sym_val(func, &env, cond_v) {
                    prev_bb = cur_bb;
                    cur_bb = if k != 0 { t_bb } else { f_bb };
                    continue;
                }
                // Check for capacity check `dst_len == dst_cap` / `dst_len <u dst_cap`!
                if cap_pair.is_some() {
                    return None;
                }
                let cmp = def_inst(func, cond_v)?;
                if cmp.op != Opcode::ICmp {
                    return None;
                }
                let pred = ICmpPred::from_u16(cmp.aux)?;
                let cops = func.inst_raw_operands(cmp);
                if cops.len() < 2 {
                    return None;
                }
                let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                if func.value_type(a) != Some(TypeId::I64) || func.value_type(b) != Some(TypeId::I64) {
                    return None;
                }
                let a_is_phi = hdr_phis.contains_key(&a);
                let b_is_phi = hdr_phis.contains_key(&b);
                let (len_v, cap_v, swapped) = if a_is_phi && (b_is_phi || is_loop_invariant_val(func, b, &loop_blocks)) {
                    (a, b, false)
                } else if b_is_phi && is_loop_invariant_val(func, a, &loop_blocks) {
                    (b, a, true)
                } else {
                    return None;
                };
                if len_v == cap_v {
                    return None;
                }
                let spare_bb = match (pred, swapped) {
                    (ICmpPred::Eq, _) => f_bb,
                    (ICmpPred::Ne, _) => t_bb,
                    (ICmpPred::Uge, false) | (ICmpPred::Ule, true) => f_bb,
                    (ICmpPred::Ult, false) | (ICmpPred::Ugt, true) => t_bb,
                    _ => return None,
                };
                cap_pair = Some((len_v, cap_v));
                prev_bb = cur_bb;
                cur_bb = spare_bb;
            }
            _ => return None,
        }
    }

    let (dst_len_phi, dst_cap) = cap_pair?;
    let (dst_ptr, elem_shift) = store_match?;
    let dst_len_phi_iid = *hdr_phis.get(&dst_len_phi)?;
    if dst_len_phi == src_ptr_phi || dst_ptr == src_ptr_phi {
        return None;
    }

    // 5. Verify EVERY header Phi's latch incoming on the fast ASCII path!
    let mut src_ptr_latch = ValueId::INVALID;
    let mut dst_cap_latch = dst_cap;
    let dst_cap_phi = hdr_phis.contains_key(&dst_cap).then_some(dst_cap);
    for &(piid, pv) in &hdr_phi_list {
        let inst = func.insts[piid.index()];
        let latch_v = func
            .phi_incomings(&inst)
            .into_iter()
            .find_map(|(p, v)| (p == latch).then_some(v))?;
        let sym = eval_sym_val(func, &env, latch_v);
        if pv == src_ptr_phi {
            if sym != SymVal::SrcPtrPlus1 {
                return None;
            }
            src_ptr_latch = latch_v;
        } else if pv == dst_len_phi {
            if sym != SymVal::PhiPlus1(dst_len_phi) {
                return None;
            }
        } else if pending_phi.is_some_and(|(_, pval, _)| pv == pval) {
            if !matches!(sym, SymVal::Const(0, _)) {
                return None;
            }
        } else if pv == dst_ptr {
            if sym != SymVal::PhiRef(dst_ptr) {
                return None;
            }
        } else if pv == dst_cap {
            if sym != SymVal::PhiRef(dst_cap) {
                return None;
            }
            dst_cap_latch = latch_v;
        } else if sym != SymVal::PhiRef(pv) {
            return None;
        }
    }
    if src_ptr_latch.is_invalid() {
        return None;
    }

    Some(AsciiWidenLoop {
        hdr,
        latch,
        check_eof,
        outside_preds,
        pending_phi,
        src_ptr_phi_iid,
        src_ptr_phi,
        src_ptr_latch,
        src_end,
        dst_ptr,
        dst_cap_phi,
        dst_cap,
        dst_cap_latch,
        dst_len_phi_iid,
        dst_len_phi,
        elem_shift,
    })
}

fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    flags: ValueFlags,
) -> (InstId, ValueId) {
    let est = func.insts.len() as u32;
    let res = if ty.is_void() {
        ValueId::INVALID
    } else {
        func.alloc_value(est, ty, flags)
    };
    let (ops_start, ops_len) = func.push_operands(words);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux,
        },
    );
    if res.is_valid() {
        func.values[res.index()].def = iid.raw();
    }
    (iid, res)
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let res = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: res,
            ops_start: cid,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_const_vec16(func: &mut Function, bb: BlockId, ty: TypeId, bytes: [u8; 16]) -> ValueId {
    let cid = func.aux_consts.len() as u32;
    let mut buf = [0u8; 64];
    buf[..16].copy_from_slice(&bytes);
    func.aux_consts.push(ConstData::Vec { bytes: buf, len: 16 });
    let est = func.insts.len() as u32;
    let res = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: res,
            ops_start: cid,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_shuffle(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    a: ValueId,
    b: ValueId,
    lanes: &[u8],
) -> ValueId {
    let aux = func.aux_shuffles.len() as u16;
    func.aux_shuffles.push(ShuffleMask::from_slice(lanes).unwrap());
    append_val(
        func,
        bb,
        Opcode::VecShuffle,
        ty,
        &[a.raw(), b.raw()],
        aux,
        ValueFlags::NONE,
    )
    .1
}

fn add_phi_inc(func: &mut Function, phi_iid: InstId, pred: BlockId, val: ValueId) {
    let mut incs = func.phi_incomings(&func.insts[phi_iid.index()]);
    incs.push((pred, val));
    let mut words = Vec::with_capacity(incs.len() * 2);
    for (p, v) in incs {
        words.push(p.raw());
        words.push(v.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_iid.index()].ops_start = ops_start;
    func.insts[phi_iid.index()].ops_len = ops_len;
}

fn insert_before_val(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let est = func.insts.len() as u32;
    let res = func.alloc_value(est, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(words);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn apply_ascii_widen_simd(func: &mut Function, m: &AsciiWidenLoop) {
    let hdr = m.hdr;
    let latch = m.latch;

    // 1. Snapshot original header Phis before inserting `simd_mode_phi`.
    let orig_hdr_phis: Vec<(InstId, ValueId)> = func
        .block_insts(hdr)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
        .map(|id| (id, func.insts[id.index()].result))
        .collect();

    // 2. Compute `re_enable` in `latch` before its terminator:
    //    re-enable SIMD after capacity growth or any multi-byte UTF-8 / surrogate step.
    let latch_term = func.blocks[latch.index()].last_inst;
    let c1_latch = insert_const_int_before(func, latch_term, TypeId::I64, 1);
    let src_i_phi = insert_before_val(func, latch_term, Opcode::PtrToInt, TypeId::I64, &[m.src_ptr_phi.raw()], 0);
    let src_i_latch = insert_before_val(func, latch_term, Opcode::PtrToInt, TypeId::I64, &[m.src_ptr_latch.raw()], 0);
    let src_plus1 = insert_before_val(func, latch_term, Opcode::Add, TypeId::I64, &[src_i_phi.raw(), c1_latch.raw()], 0);
    let not_ascii_step = insert_before_val(
        func,
        latch_term,
        Opcode::ICmp,
        TypeId::I1,
        &[src_i_latch.raw(), src_plus1.raw()],
        ICmpPred::Ne as u16,
    );
    let re_enable = if let Some(cap_phi) = m.dst_cap_phi {
        let cap_changed = insert_before_val(
            func,
            latch_term,
            Opcode::ICmp,
            TypeId::I1,
            &[m.dst_cap_latch.raw(), cap_phi.raw()],
            ICmpPred::Ne as u16,
        );
        insert_before_val(
            func,
            latch_term,
            Opcode::Or,
            TypeId::I1,
            &[cap_changed.raw(), not_ascii_step.raw()],
            0,
        )
    } else {
        not_ascii_step
    };

    // 3. Create new SIMD blocks and wire `hdr` -> `simd_guard` vs `check_eof`.
    let c1_entry = insert_const_int_at_block_top(func, BlockId::new(0), TypeId::I1, 1);
    let simd_guard = func.create_block();
    let simd_loop = func.create_block();
    let simd_step = func.create_block();
    let simd_hit = func.create_block();
    let simd_hit_loop = func.create_block();
    let simd_exit = func.create_block();

    // Insert `simd_mode_phi` at top of `hdr`.
    let first_hdr_inst = func.blocks[hdr.index()].first_inst;
    let c0_exit = append_const_int(func, simd_exit, TypeId::I1, 0);
    let mut mode_words = Vec::with_capacity((m.outside_preds.len() + 2) * 2);
    for &op in &m.outside_preds {
        mode_words.push(op.raw());
        mode_words.push(c1_entry.raw());
    }
    mode_words.push(latch.raw());
    mode_words.push(re_enable.raw());
    mode_words.push(simd_exit.raw());
    mode_words.push(c0_exit.raw());
    let simd_mode_phi = insert_before_val(func, first_hdr_inst, Opcode::Phi, TypeId::I1, &mode_words, 0);

    let check_eof = if m.check_eof == hdr {
        let split_at = first_non_phi_inst(func, hdr).unwrap();
        let new_eof = split_block_before(func, hdr, split_at);
        let h_last = func.blocks[hdr.index()].last_inst;
        let (os, ol) = func.push_operands(&[simd_mode_phi.raw(), simd_guard.raw(), new_eof.raw()]);
        func.insts[h_last.index()].op = Opcode::Branch;
        func.insts[h_last.index()].ops_start = os;
        func.insts[h_last.index()].ops_len = ol;
        func.set_branch_weight(hdr, 16, 1);
        new_eof
    } else {
        let mode_chk = func.create_block();
        replace_terminator_target(func, hdr, m.check_eof, mode_chk);
        append_val(
            func,
            mode_chk,
            Opcode::Branch,
            TypeId::VOID,
            &[simd_mode_phi.raw(), simd_guard.raw(), m.check_eof.raw()],
            0,
            ValueFlags::NONE,
        );
        func.set_branch_weight(mode_chk, 16, 1);
        m.check_eof
    };

    // 4. `simd_guard`: wrap-safe remaining length, capacity, and no-overlap check.
    let c0_64 = append_const_int(func, simd_guard, TypeId::I64, 0);
    let c4_64 = append_const_int(func, simd_guard, TypeId::I64, 4);
    let c_eshift = append_const_int(func, simd_guard, TypeId::I64, u128::from(m.elem_shift));
    let src_i = append_val(func, simd_guard, Opcode::PtrToInt, TypeId::I64, &[m.src_ptr_phi.raw()], 0, ValueFlags::NONE).1;
    let end_i = append_val(func, simd_guard, Opcode::PtrToInt, TypeId::I64, &[m.src_end.raw()], 0, ValueFlags::NONE).1;
    let dst_base_i = append_val(func, simd_guard, Opcode::PtrToInt, TypeId::I64, &[m.dst_ptr.raw()], 0, ValueFlags::NONE).1;

    let src_ok = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[src_i.raw(), end_i.raw()], ICmpPred::Ult as u16, ValueFlags::NONE).1;
    let cap_ok = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[m.dst_len_phi.raw(), m.dst_cap.raw()], ICmpPred::Ult as u16, ValueFlags::NONE).1;
    let src_rem = append_val(func, simd_guard, Opcode::Sub, TypeId::I64, &[end_i.raw(), src_i.raw()], 0, ValueFlags::NONE).1;
    let cap_rem = append_val(func, simd_guard, Opcode::Sub, TypeId::I64, &[m.dst_cap.raw(), m.dst_len_phi.raw()], 0, ValueFlags::NONE).1;
    let src_lt_cap = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[src_rem.raw(), cap_rem.raw()], ICmpPred::Ult as u16, ValueFlags::NONE).1;
    let min_rem = append_val(func, simd_guard, Opcode::Select, TypeId::I64, &[src_lt_cap.raw(), src_rem.raw(), cap_rem.raw()], 0, ValueFlags::NONE).1;
    let chunks = append_val(func, simd_guard, Opcode::LShr, TypeId::I64, &[min_rem.raw(), c4_64.raw()], 0, ValueFlags::NONE).1;
    let has_chunk = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[chunks.raw(), c0_64.raw()], ICmpPred::Ne as u16, ValueFlags::NONE).1;

    let n_bytes = append_val(func, simd_guard, Opcode::Shl, TypeId::I64, &[chunks.raw(), c4_64.raw()], 0, ValueFlags::NONE).1;
    let dst_off0 = append_val(func, simd_guard, Opcode::Shl, TypeId::I64, &[m.dst_len_phi.raw(), c_eshift.raw()], 0, ValueFlags::NONE).1;
    let dst_start_i = append_val(func, simd_guard, Opcode::Add, TypeId::I64, &[dst_base_i.raw(), dst_off0.raw()], 0, ValueFlags::NONE).1;
    let dst_span = append_val(func, simd_guard, Opcode::Shl, TypeId::I64, &[n_bytes.raw(), c_eshift.raw()], 0, ValueFlags::NONE).1;
    let src_hi = append_val(func, simd_guard, Opcode::Add, TypeId::I64, &[src_i.raw(), n_bytes.raw()], 0, ValueFlags::NONE).1;
    let dst_hi = append_val(func, simd_guard, Opcode::Add, TypeId::I64, &[dst_start_i.raw(), dst_span.raw()], 0, ValueFlags::NONE).1;

    let src_nowrap = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[src_hi.raw(), src_i.raw()], ICmpPred::Uge as u16, ValueFlags::NONE).1;
    let dst_nowrap = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[dst_hi.raw(), dst_start_i.raw()], ICmpPred::Uge as u16, ValueFlags::NONE).1;
    let dst_before = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[dst_hi.raw(), src_i.raw()], ICmpPred::Ule as u16, ValueFlags::NONE).1;
    let src_before = append_val(func, simd_guard, Opcode::ICmp, TypeId::I1, &[src_hi.raw(), dst_start_i.raw()], ICmpPred::Ule as u16, ValueFlags::NONE).1;
    let disjoint = append_val(func, simd_guard, Opcode::Or, TypeId::I1, &[dst_before.raw(), src_before.raw()], 0, ValueFlags::NONE).1;

    let ok1 = append_val(func, simd_guard, Opcode::And, TypeId::I1, &[src_ok.raw(), cap_ok.raw()], 0, ValueFlags::NONE).1;
    let ok2 = append_val(func, simd_guard, Opcode::And, TypeId::I1, &[ok1.raw(), has_chunk.raw()], 0, ValueFlags::NONE).1;
    let ok3 = append_val(func, simd_guard, Opcode::And, TypeId::I1, &[ok2.raw(), src_nowrap.raw()], 0, ValueFlags::NONE).1;
    let ok4 = append_val(func, simd_guard, Opcode::And, TypeId::I1, &[ok3.raw(), dst_nowrap.raw()], 0, ValueFlags::NONE).1;
    let go_simd = append_val(func, simd_guard, Opcode::And, TypeId::I1, &[ok4.raw(), disjoint.raw()], 0, ValueFlags::NONE).1;

    let v_80 = append_const_vec16(func, simd_guard, TypeId::V128_I8, [0x80; 16]);
    let v_zero8 = append_const_vec16(func, simd_guard, TypeId::V128_I8, [0u8; 16]);
    let v_zero16 = if m.elem_shift == 2 {
        append_const_vec16(func, simd_guard, TypeId::V128_I16, [0u8; 16])
    } else {
        ValueId::INVALID
    };
    let c0_16 = append_const_int(func, simd_guard, TypeId::I16, 0);
    let c16_64 = append_const_int(func, simd_guard, TypeId::I64, 16);
    let c1_64 = append_const_int(func, simd_guard, TypeId::I64, 1);

    append_val(
        func,
        simd_guard,
        Opcode::Branch,
        TypeId::VOID,
        &[go_simd.raw(), simd_loop.raw(), check_eof.raw()],
        0,
        ValueFlags::NONE,
    );
    func.set_branch_weight(simd_guard, 16, 1);

    // 5. `simd_loop`: load 16 bytes, test high bit `< 0x80`, branch on non-ASCII.
    let (cur_src_iid, cur_src) = append_val(func, simd_loop, Opcode::Phi, TypeId::PTR, &[simd_guard.raw(), m.src_ptr_phi.raw()], 0, ValueFlags::NONE);
    let (cur_len_iid, cur_len) = append_val(func, simd_loop, Opcode::Phi, TypeId::I64, &[simd_guard.raw(), m.dst_len_phi.raw()], 0, ValueFlags::NONE);
    let (rem_c_iid, rem_c) = append_val(func, simd_loop, Opcode::Phi, TypeId::I64, &[simd_guard.raw(), chunks.raw()], 0, ValueFlags::NONE);

    let v_bytes = append_val(func, simd_loop, Opcode::Load, TypeId::V128_I8, &[cur_src.raw(), 1], 0, ValueFlags::NONE).1;
    let non_ascii = append_val(func, simd_loop, Opcode::ICmp, TypeId::V128_I8, &[v_bytes.raw(), v_80.raw()], ICmpPred::Uge as u16, ValueFlags::NONE).1;
    let mask16 = append_val(func, simd_loop, Opcode::VecMovemask, TypeId::I16, &[non_ascii.raw()], 0, ValueFlags::NONE).1;
    let has_non_ascii = append_val(func, simd_loop, Opcode::ICmp, TypeId::I1, &[mask16.raw(), c0_16.raw()], ICmpPred::Ne as u16, ValueFlags::NONE).1;
    append_val(
        func,
        simd_loop,
        Opcode::Branch,
        TypeId::VOID,
        &[has_non_ascii.raw(), simd_hit.raw(), simd_step.raw()],
        0,
        ValueFlags::NONE,
    );
    func.set_branch_weight(simd_loop, 1, 64);

    // 6. `simd_step`: widen 16 ASCII bytes via `zip1.16b` + `zip2.16b` and store!
    let v_lo = append_shuffle(func, simd_step, TypeId::V128_I8, v_bytes, v_zero8, &ZIP1_16B);
    let v_hi = append_shuffle(func, simd_step, TypeId::V128_I8, v_bytes, v_zero8, &ZIP2_16B);
    let dst_off = append_val(func, simd_step, Opcode::Shl, TypeId::I64, &[cur_len.raw(), c_eshift.raw()], 0, ValueFlags::NONE).1;
    let d0 = append_val(func, simd_step, Opcode::PtrOffset, TypeId::PTR, &[m.dst_ptr.raw(), dst_off.raw()], 0, ValueFlags::NONE).1;
    if m.elem_shift == 1 {
        let d1 = append_val(func, simd_step, Opcode::PtrOffset, TypeId::PTR, &[d0.raw(), c16_64.raw()], 0, ValueFlags::NONE).1;
        append_val(func, simd_step, Opcode::Store, TypeId::VOID, &[d0.raw(), v_lo.raw(), 2], 0, ValueFlags::NONE);
        append_val(func, simd_step, Opcode::Store, TypeId::VOID, &[d1.raw(), v_hi.raw(), 2], 0, ValueFlags::NONE);
    } else {
        let v_lo16 = append_val(func, simd_step, Opcode::Bitcast, TypeId::V128_I16, &[v_lo.raw()], 0, ValueFlags::NONE).1;
        let v_hi16 = append_val(func, simd_step, Opcode::Bitcast, TypeId::V128_I16, &[v_hi.raw()], 0, ValueFlags::NONE).1;
        let q0 = append_shuffle(func, simd_step, TypeId::V128_I16, v_lo16, v_zero16, &ZIP1_8H);
        let q1 = append_shuffle(func, simd_step, TypeId::V128_I16, v_lo16, v_zero16, &ZIP2_8H);
        let q2 = append_shuffle(func, simd_step, TypeId::V128_I16, v_hi16, v_zero16, &ZIP1_8H);
        let q3 = append_shuffle(func, simd_step, TypeId::V128_I16, v_hi16, v_zero16, &ZIP2_8H);
        let c32_64 = append_const_int(func, simd_step, TypeId::I64, 32);
        let c48_64 = append_const_int(func, simd_step, TypeId::I64, 48);
        let d1 = append_val(func, simd_step, Opcode::PtrOffset, TypeId::PTR, &[d0.raw(), c16_64.raw()], 0, ValueFlags::NONE).1;
        let d2 = append_val(func, simd_step, Opcode::PtrOffset, TypeId::PTR, &[d0.raw(), c32_64.raw()], 0, ValueFlags::NONE).1;
        let d3 = append_val(func, simd_step, Opcode::PtrOffset, TypeId::PTR, &[d0.raw(), c48_64.raw()], 0, ValueFlags::NONE).1;
        append_val(func, simd_step, Opcode::Store, TypeId::VOID, &[d0.raw(), q0.raw(), 4], 0, ValueFlags::NONE);
        append_val(func, simd_step, Opcode::Store, TypeId::VOID, &[d1.raw(), q1.raw(), 4], 0, ValueFlags::NONE);
        append_val(func, simd_step, Opcode::Store, TypeId::VOID, &[d2.raw(), q2.raw(), 4], 0, ValueFlags::NONE);
        append_val(func, simd_step, Opcode::Store, TypeId::VOID, &[d3.raw(), q3.raw(), 4], 0, ValueFlags::NONE);
    }
    let next_src = append_val(func, simd_step, Opcode::PtrOffset, TypeId::PTR, &[cur_src.raw(), c16_64.raw()], 0, ValueFlags::NONE).1;
    let next_len = append_val(func, simd_step, Opcode::Add, TypeId::I64, &[cur_len.raw(), c16_64.raw()], 0, ValueFlags::NONE).1;
    let next_c = append_val(func, simd_step, Opcode::Sub, TypeId::I64, &[rem_c.raw(), c1_64.raw()], 0, ValueFlags::NONE).1;
    let more_c = append_val(func, simd_step, Opcode::ICmp, TypeId::I1, &[next_c.raw(), c0_64.raw()], ICmpPred::Ne as u16, ValueFlags::NONE).1;
    add_phi_inc(func, cur_src_iid, simd_step, next_src);
    add_phi_inc(func, cur_len_iid, simd_step, next_len);
    add_phi_inc(func, rem_c_iid, simd_step, next_c);
    append_val(
        func,
        simd_step,
        Opcode::Branch,
        TypeId::VOID,
        &[more_c.raw(), simd_loop.raw(), simd_exit.raw()],
        0,
        ValueFlags::NONE,
    );
    func.set_branch_weight(simd_step, 32, 1);

    // 7. `simd_hit` -> `simd_hit_loop`: drain `k = ctz(mask)` (`0..=15`) leading ASCII bytes.
    let mask64 = append_val(func, simd_hit, Opcode::ZExt, TypeId::I64, &[mask16.raw()], 0, ValueFlags::NONE).1;
    let k_ascii = append_val(func, simd_hit, Opcode::Ctz, TypeId::I64, &[mask64.raw()], 0, ValueFlags::NONE).1;
    let k_is_zero = append_val(func, simd_hit, Opcode::ICmp, TypeId::I1, &[k_ascii.raw(), c0_64.raw()], ICmpPred::Eq as u16, ValueFlags::NONE).1;
    append_val(
        func,
        simd_hit,
        Opcode::Branch,
        TypeId::VOID,
        &[k_is_zero.raw(), simd_exit.raw(), simd_hit_loop.raw()],
        0,
        ValueFlags::NONE,
    );

    let (hi_i_iid, hi_i) = append_val(func, simd_hit_loop, Opcode::Phi, TypeId::I64, &[simd_hit.raw(), c0_64.raw()], 0, ValueFlags::NONE);
    let sp = append_val(func, simd_hit_loop, Opcode::PtrOffset, TypeId::PTR, &[cur_src.raw(), hi_i.raw()], 0, ValueFlags::NONE).1;
    let b8 = append_val(func, simd_hit_loop, Opcode::Load, TypeId::I8, &[sp.raw(), 1], 0, ValueFlags::NONE).1;
    let elem_ty = if m.elem_shift == 1 { TypeId::I16 } else { TypeId::I32 };
    let elem_align = 1u32 << m.elem_shift;
    let w_val = append_val(func, simd_hit_loop, Opcode::ZExt, elem_ty, &[b8.raw()], 0, ValueFlags::NONE).1;
    let idx = append_val(func, simd_hit_loop, Opcode::Add, TypeId::I64, &[cur_len.raw(), hi_i.raw()], 0, ValueFlags::NONE).1;
    let d_off = append_val(func, simd_hit_loop, Opcode::Shl, TypeId::I64, &[idx.raw(), c_eshift.raw()], 0, ValueFlags::NONE).1;
    let dp = append_val(func, simd_hit_loop, Opcode::PtrOffset, TypeId::PTR, &[m.dst_ptr.raw(), d_off.raw()], 0, ValueFlags::NONE).1;
    append_val(func, simd_hit_loop, Opcode::Store, TypeId::VOID, &[dp.raw(), w_val.raw(), elem_align], 0, ValueFlags::NONE);
    let hi_i_next = append_val(func, simd_hit_loop, Opcode::Add, TypeId::I64, &[hi_i.raw(), c1_64.raw()], 0, ValueFlags::NONE).1;
    let hit_src_end = append_val(func, simd_hit_loop, Opcode::PtrOffset, TypeId::PTR, &[cur_src.raw(), hi_i_next.raw()], 0, ValueFlags::NONE).1;
    let hit_len_end = append_val(func, simd_hit_loop, Opcode::Add, TypeId::I64, &[cur_len.raw(), hi_i_next.raw()], 0, ValueFlags::NONE).1;
    let hit_done = append_val(func, simd_hit_loop, Opcode::ICmp, TypeId::I1, &[hi_i_next.raw(), k_ascii.raw()], ICmpPred::Eq as u16, ValueFlags::NONE).1;
    add_phi_inc(func, hi_i_iid, simd_hit_loop, hi_i_next);
    append_val(
        func,
        simd_hit_loop,
        Opcode::Branch,
        TypeId::VOID,
        &[hit_done.raw(), simd_exit.raw(), simd_hit_loop.raw()],
        0,
        ValueFlags::NONE,
    );

    // 8. `simd_exit`: merge `(src, len)` and jump back to `hdr` with `simd_mode = 0`!
    let first_exit = func.blocks[simd_exit.index()].first_inst;
    let exit_src = insert_before_val(
        func,
        first_exit,
        Opcode::Phi,
        TypeId::PTR,
        &[
            simd_step.raw(),
            next_src.raw(),
            simd_hit.raw(),
            cur_src.raw(),
            simd_hit_loop.raw(),
            hit_src_end.raw(),
        ],
        0,
    );
    let exit_len = insert_before_val(
        func,
        first_exit,
        Opcode::Phi,
        TypeId::I64,
        &[
            simd_step.raw(),
            next_len.raw(),
            simd_hit.raw(),
            cur_len.raw(),
            simd_hit_loop.raw(),
            hit_len_end.raw(),
        ],
        0,
    );
    let pending_zero = m
        .pending_phi
        .map(|(_, _, pty)| append_const_int(func, simd_exit, pty, 0));
    append_val(func, simd_exit, Opcode::Jump, TypeId::VOID, &[hdr.raw()], 0, ValueFlags::NONE);

    // 9. Add `simd_exit` incoming edge to every original header Phi.
    for (piid, pv) in orig_hdr_phis {
        let val = if piid == m.src_ptr_phi_iid {
            exit_src
        } else if piid == m.dst_len_phi_iid {
            exit_len
        } else if m.pending_phi.is_some_and(|(id, _, _)| id == piid) {
            pending_zero.unwrap()
        } else {
            pv
        };
        add_phi_inc(func, piid, simd_exit, val);
    }

    func.recompute_cfg();
}

pub(super) fn run_ascii_widen_simd(
    func: &mut Function,
    _module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if cfg.level != OptLevel::Aggressive
        || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || func.meta.cold
        || func.blocks.len() < 4
    {
        return false;
    }

    let mut changed = false;
    for _round in 0..2 {
        let (cfg_info, _dom, loops) = analyses.cfg_dom_loops(func);
        let mut found = None;
        for lp in &loops.loops {
            if let Some(m) = try_match_ascii_widen_loop(func, cfg_info, lp) {
                found = Some(m);
                break;
            }
        }
        let Some(m) = found else {
            break;
        };
        apply_ascii_widen_simd(func, &m);
        analyses.invalidate(PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn vectorizes_encode_utf16_ascii_loop_and_matches_scalar_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "encode_utf16_like",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (src0, slen, dst0, cap0) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let [
                b_entry,
                b_hdr,
                b_pend,
                b_eof,
                b_load,
                b_ascii,
                b_nonascii,
                b_merge,
                b_chk,
                b_grow,
                b_store,
                b_exit,
            ] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b_entry);
            let src_end = b.ptr_offset(src0, slen);
            let z0_16 = b.const_int(TypeId::I16, 0);
            let z0_64 = b.const_int(TypeId::I64, 0);
            let c1_64 = b.const_int(TypeId::I64, 1);
            let c80_8 = b.const_int(TypeId::I8, 0x80);
            let cff_32 = b.const_int(TypeId::I32, 0xffff);
            let c1_32 = b.const_int(TypeId::I32, 1);
            let c2_32 = b.const_int(TypeId::I32, 2);
            b.jump(b_hdr);

            b.switch_to_block(b_hdr);
            let (p_src, cur_src) = b.phi(TypeId::PTR, &[(b_entry, src0)]);
            let (p_pend, cur_pend) = b.phi(TypeId::I16, &[(b_entry, z0_16)]);
            let (p_dst, cur_dst) = b.phi(TypeId::PTR, &[(b_entry, dst0)]);
            let (p_cap, cur_cap) = b.phi(TypeId::I64, &[(b_entry, cap0)]);
            let (p_len, cur_len) = b.phi(TypeId::I64, &[(b_entry, z0_64)]);
            let no_pend = b.icmp(ICmpPred::Eq, cur_pend, z0_16);
            b.branch(no_pend, b_eof, b_pend);

            b.switch_to_block(b_pend);
            b.jump(b_chk);

            b.switch_to_block(b_eof);
            let at_end = b.icmp(ICmpPred::Eq, cur_src, src_end);
            b.branch(at_end, b_exit, b_load);

            b.switch_to_block(b_load);
            let byte = b.load(cur_src, TypeId::I8, 1);
            let next_src1 = b.ptr_offset(cur_src, c1_64);
            let is_ascii = b.icmp(ICmpPred::Ult, byte, c80_8);
            b.branch(is_ascii, b_ascii, b_nonascii);

            b.switch_to_block(b_ascii);
            let ascii_32 = b.cast(Opcode::ZExt, byte, TypeId::I32);
            b.jump(b_merge);

            // Simplified 2-byte UTF-8 decoder for non-ASCII test coverage (emits surrogate pair marker).
            b.switch_to_block(b_nonascii);
            let byte2 = b.load(next_src1, TypeId::I8, 1);
            let next_src2 = b.ptr_offset(next_src1, c1_64);
            let b1_32 = b.cast(Opcode::ZExt, byte, TypeId::I32);
            let b2_32 = b.cast(Opcode::ZExt, byte2, TypeId::I32);
            let c8_32 = b.const_int(TypeId::I32, 8);
            let hi = b.binop(Opcode::Shl, InstFlags::NONE, b1_32, c8_32);
            let comb = b.binop(Opcode::Or, InstFlags::NONE, hi, b2_32);
            b.jump(b_merge);

            b.switch_to_block(b_merge);
            let (_, cp32) = b.phi(TypeId::I32, &[(b_ascii, ascii_32), (b_nonascii, comb)]);
            let (_, dec_src) = b.phi(TypeId::PTR, &[(b_ascii, next_src1), (b_nonascii, next_src2)]);
            let masked = b.binop(Opcode::And, InstFlags::NONE, cp32, cff_32);
            let is_bmp = b.icmp(ICmpPred::Eq, cp32, masked);
            let u16_v = b.cast(Opcode::Trunc, cp32, TypeId::I16);
            let kind = b.select(is_bmp, c1_32, c2_32);
            let is_two = b.icmp(ICmpPred::Eq, kind, c2_32);
            let next_pend_dec = b.select(is_two, u16_v, z0_16);
            b.jump(b_chk);

            b.switch_to_block(b_chk);
            let (_, out_u16) = b.phi(TypeId::I16, &[(b_pend, cur_pend), (b_merge, u16_v)]);
            let (_, next_src) = b.phi(TypeId::PTR, &[(b_pend, cur_src), (b_merge, dec_src)]);
            let (_, next_pend) = b.phi(TypeId::I16, &[(b_pend, z0_16), (b_merge, next_pend_dec)]);
            let need_grow = b.icmp(ICmpPred::Eq, cur_len, cur_cap);
            b.branch(need_grow, b_grow, b_store);

            b.switch_to_block(b_grow);
            // Stop cleanly if out of test capacity.
            b.jump(b_exit);

            b.switch_to_block(b_store);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, cur_len, c1_64);
            let dp = b.ptr_offset(cur_dst, off);
            b.store(dp, out_u16, 2);
            let next_len = b.add(cur_len, c1_64);
            b.add_phi_incoming(p_src, b_store, next_src);
            b.add_phi_incoming(p_pend, b_store, next_pend);
            b.add_phi_incoming(p_dst, b_store, cur_dst);
            b.add_phi_incoming(p_cap, b_store, cur_cap);
            b.add_phi_incoming(p_len, b_store, next_len);
            b.jump(b_hdr);

            b.switch_to_block(b_exit);
            b.ret(&[cur_len]);
            b.finish();
        }
        let scalar_mod = mb.finish();
        verify_module(&scalar_mod).unwrap();

        let mut opt_mod = scalar_mod.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut opt_mod, None).unwrap();
        verify_module(&opt_mod).expect("vectorized ascii_widen_simd IR must verify");

        let f = opt_mod.defined_func(fid).unwrap();
        assert!(
            f.insts.iter().any(|i| i.op == Opcode::VecShuffle),
            "EncodeUtf16-like loop must emit NEON zip1/zip2 VecShuffle widening"
        );

        // Bit-exact interpreter parity across pure ASCII, mixed non-ASCII, and short tails!
        let cases: &[&[u8]] = &[
            b"",
            b"short",
            b"0123456789abcdef",
            b"0123456789abcdefghijklmnopqrstuvwxyz0123456789ABCDE",
            b"prefix_ascii_1234567890\xc3\xa9middle_ascii_1234567890123456\xc3\xbc_tail!",
            b"\xc3\xa90123456789abcdef0123456789abcdef\xc3\xa9",
        ];
        for &inp in cases {
            let pad = if inp.is_empty() { vec![0u8] } else { inp.to_vec() };
            let run_one = |m: &wz_ir::Module| -> (u64, Vec<u8>) {
                let mut interp = Interpreter::new(m, InterpConfig::default());
                let src_addr = interp.memory_mut().alloc_external(&pad, 1, false);
                let dst_bytes = vec![0u8; (inp.len() + 4) * 2];
                let dst_addr = interp.memory_mut().alloc_external(&dst_bytes, 2, true);
                let res = interp
                    .run(
                        fid,
                        &[
                            InterpValue::Ptr(src_addr),
                            InterpValue::i64(inp.len() as i64),
                            InterpValue::Ptr(dst_addr),
                            InterpValue::i64((inp.len() + 4) as i64),
                        ],
                    )
                    .unwrap();
                let InterpStatus::Returned(vals) = res.status else {
                    panic!("expected return, got {:?}", res.status);
                };
                let InterpValue::Int { bits: n, width: 64 } = vals[0] else {
                    panic!("expected i64 return, got {:?}", vals[0]);
                };
                let out = interp
                    .memory_mut()
                    .read_alloc_bytes(dst_addr.alloc.unwrap())
                    .unwrap()[..(n as usize) * 2]
                    .to_vec();
                (n as u64, out)
            };
            assert_eq!(
                run_one(&scalar_mod),
                run_one(&opt_mod),
                "SIMD ascii_widen parity mismatch on input len={}",
                inp.len()
            );
        }
    }
}
