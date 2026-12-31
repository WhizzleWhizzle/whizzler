//! Cross-block sequential byte-compare merging (`byte_chain_merge`).
//!
//! Collapses Rust slice-pattern short-circuit byte chains of the form:
//!   `bb0: if load_u8(p + k)   != c0 { goto fail }`
//!   `bb1: if load_u8(p + k+1) != c1 { goto fail }`
//!   ...
//!   `bbN: if load_u8(p + k+N) != cN { goto fail } else { goto ok }`
//! (such as `http::header::StandardHeader::from_bytes`, `HeaderName::from_bytes`,
//! `httparse`, `url`, `toml`, and `match bytes { b"..." => ... }`) into 1–4 wide
//! little-endian loads (`I16`/`I32`/`I64`, using overlapping 8B/4B tail loads for
//! non-power-of-two lengths like 6 or 14) combined via `Xor` + `Or` into a **single**
//! `ICmp(Eq, acc, 0)` branch.
//!
//! Strict soundness invariant (zero speculative OOB reads or data races):
//! Widening `[lo .. lo + m)` is permitted ONLY when `base_ptr` is proven dereferenceable
//! for at least `lo + m` bytes at `bb0`, via one of:
//! 1. Local `StackSlot` with `size >= lo + m`,
//! 2. Global data object (`AddrOfGlobal`) with `bytes.len() >= lo + m`,
//! 3. `func.param_dereferenceable(idx) >= lo + m`,
//! 4. A strictly dominating non-volatile `Load` at `base_ptr + d` with `d + size >= lo + m`,
//! 5. Rust `&[u8]` / `&str` fat-pointer slice proof: `CallingConv::Rust`, `base_ptr` is
//!    `param(i)` with `READ_ONLY | NON_NULL` and `param_dereferenceable(i) == None`,
//!    `param(i + 1)` has type `I64`, and a dominating `Switch` / `Branch` proves
//!    `param(i + 1) >= lo + m` on all paths reaching `bb0`.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};
use wz_target::{Arch, CallingConv, OptLevel};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, remove_phi_incoming, rename_phi_pred,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

const MAX_CHAIN_BYTES: usize = 32;

#[derive(Clone, Copy, Debug)]
struct ByteTestStep {
    bb: BlockId,
    load_iid: InstId,
    base: ValueId,
    off: i64,
    expected: u8,
    match_bb: BlockId,
    fail_bb: BlockId,
}

fn decompose_const_ptr(func: &Function, mut p: ValueId) -> Option<(ValueId, i64)> {
    let mut off: i64 = 0;
    for _ in 0..8 {
        let meta = func.value_meta(p)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return Some((p, off));
        }
        let inst = func.insts.get(meta.def as usize)?;
        match inst.op {
            Opcode::Bitcast => {
                p = ValueId::new(*func.inst_raw_operands(inst).first()?);
            }
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(inst);
                if ops.len() < 2 {
                    return None;
                }
                let (c, bits) = const_int_of(func, ValueId::new(ops[1]))?;
                let signed = match bits {
                    32 => c as u32 as i32 as i64,
                    64 => c as u64 as i64,
                    _ => return None,
                };
                off = off.checked_add(signed)?;
                p = ValueId::new(ops[0]);
            }
            _ => return Some((p, off)),
        }
    }
    Some((p, off))
}

fn is_pure_chain_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::ZExt
            | Opcode::Trunc
            | Opcode::And
            | Opcode::ICmp
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    )
}

fn value_used_outside_block(func: &Function, def_bb: BlockId, target: ValueId) -> bool {
    if !target.is_valid() {
        return false;
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == def_bb {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut found = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
                if v == target {
                    found = true;
                }
            });
            if found {
                return true;
            }
        }
    }
    false
}

/// Matches a block ending in `Branch(ICmp(Eq|Ne, Load(I8, base + off), const_u8), ...)`.
/// When `require_pure_block` is `true` (all chain blocks after the head), every instruction in
/// `bb` must be side-effect-free (no Phis, no other loads/stores/calls) and unused outside `bb`.
fn match_byte_test_block(
    func: &Function,
    bb: BlockId,
    require_pure_block: bool,
) -> Option<ByteTestStep> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 || tops[1] == tops[2] {
        return None;
    }
    let cond = ValueId::new(tops[0]);
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    let cmeta = func.value_meta(cond)?;
    if cmeta.flags.contains(ValueFlags::IS_PARAM)
        || func.inst_links[cmeta.def as usize].block != bb
    {
        return None;
    }
    let cinst = func.insts[cmeta.def as usize];
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let (match_bb, fail_bb) = match pred {
        ICmpPred::Eq => (t_bb, f_bb),
        ICmpPred::Ne => (f_bb, t_bb),
        _ => return None,
    };
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return None;
    }
    let (va, vb) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let (mut val_side, c_raw) = if let Some((c, _)) = const_int_of(func, vb) {
        (va, c)
    } else if let Some((c, _)) = const_int_of(func, va) {
        (vb, c)
    } else {
        return None;
    };
    if c_raw > 0xff {
        return None;
    }
    let expected = c_raw as u8;

    // Unwrap optional same-block `ZExt(i8 -> i32|i64)` or `And(x, 0xff)`.
    let mut unwrap_vals = vec![cond];
    for _ in 0..2 {
        let m = func.value_meta(val_side)?;
        if m.flags.contains(ValueFlags::IS_PARAM)
            || func.inst_links[m.def as usize].block != bb
        {
            return None;
        }
        let di = func.insts[m.def as usize];
        match di.op {
            Opcode::ZExt => {
                unwrap_vals.push(val_side);
                val_side = ValueId::new(*func.inst_raw_operands(&di).first()?);
            }
            Opcode::And => {
                let aops = func.inst_raw_operands(&di);
                if aops.len() < 2 {
                    return None;
                }
                let (x, y) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                if const_int_of(func, y).is_some_and(|(k, _)| k == 0xff) {
                    unwrap_vals.push(val_side);
                    val_side = x;
                } else if const_int_of(func, x).is_some_and(|(k, _)| k == 0xff) {
                    unwrap_vals.push(val_side);
                    val_side = y;
                } else {
                    return None;
                }
            }
            _ => break,
        }
    }

    let lmeta = func.value_meta(val_side)?;
    if lmeta.flags.contains(ValueFlags::IS_PARAM)
        || func.inst_links[lmeta.def as usize].block != bb
        || lmeta.ty != TypeId::I8
    {
        return None;
    }
    let load_iid = InstId::new(lmeta.def);
    let linst = func.insts[load_iid.index()];
    if linst.op != Opcode::Load || linst.flags.contains(InstFlags::VOLATILE) {
        return None;
    }
    unwrap_vals.push(val_side);

    let lptr = ValueId::new(*func.inst_raw_operands(&linst).first()?);
    let (base, off) = decompose_const_ptr(func, lptr)?;
    if !(0..=4096).contains(&off) {
        return None;
    }

    if require_pure_block {
        let mut count = 0usize;
        for iid in func.block_insts(bb) {
            if iid == last {
                break;
            }
            count += 1;
            if count > 16 {
                return None;
            }
            let inst = func.insts[iid.index()];
            if iid != load_iid && !is_pure_chain_op(inst.op) {
                return None;
            }
            if inst.result.is_valid()
                && !matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero)
                && value_used_outside_block(func, bb, inst.result)
            {
                return None;
            }
        }
    } else {
        // Head block: require zero side-effecting ops after `load_iid` and zero outside uses
        // of the loaded byte or its compare chain.
        let mut seen_load = false;
        for iid in func.block_insts(bb) {
            if iid == last {
                break;
            }
            if iid == load_iid {
                seen_load = true;
                continue;
            }
            if seen_load && !is_pure_chain_op(func.insts[iid.index()].op) {
                return None;
            }
        }
        if !seen_load {
            return None;
        }
        for &v in &unwrap_vals {
            if value_used_outside_block(func, bb, v) {
                return None;
            }
        }
    }

    Some(ByteTestStep {
        bb,
        load_iid,
        base,
        off,
        expected,
        match_bb,
        fail_bb,
    })
}

/// Checks that `fail_bb` Phis (if any) supply the exact same incoming value for `cand_bb`
/// as for `head_bb`, so bypassing `cand_bb` directly from `head_bb -> fail_bb` is exact.
fn fail_phis_compatible(
    func: &Function,
    fail_bb: BlockId,
    head_bb: BlockId,
    cand_bb: BlockId,
) -> bool {
    for iid in func.block_insts(fail_bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        let v_head = incs.iter().find(|&&(p, _)| p == head_bb).map(|&(_, v)| v);
        let v_cand = incs.iter().find(|&&(p, _)| p == cand_bb).map(|&(_, v)| v);
        if v_head != v_cand {
            return false;
        }
    }
    true
}

/// Decomposes a switch/icmp scrutinee `v` as `target - bias` (or `target + (-bias)`).
fn match_biased_val(func: &Function, v: ValueId, target: ValueId) -> Option<u64> {
    if v == target {
        return Some(0);
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    match inst.op {
        Opcode::Sub => {
            if ValueId::new(ops[0]) == target
                && let Some((c, 64)) = const_int_of(func, ValueId::new(ops[1]))
            {
                return Some(c as u64);
            }
        }
        Opcode::Add => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let c_opt = if a == target {
                const_int_of(func, b)
            } else if b == target {
                const_int_of(func, a)
            } else {
                None
            };
            if let Some((c, 64)) = c_opt {
                // `len + (-bias)` where `-bias` is negative in two's complement.
                let neg = (c as u64).wrapping_neg();
                if neg <= 4096 {
                    return Some(neg);
                }
            }
        }
        _ => {}
    }
    None
}

fn invert_icmp(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

fn swap_icmp(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

/// Computes a provably sound lower bound on `len_v` at `bb` by walking its dominator tree
/// through single-predecessor `Switch` / `Branch` edges.
fn proven_lower_bound_on_val(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    bb: BlockId,
    len_v: ValueId,
) -> u64 {
    let mut best: u64 = 0;
    let mut cur = bb;
    for _ in 0..32 {
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom == cur {
            break;
        }
        if cfg.preds(cur) == [idom] {
            let last = func.blocks[idom.index()].last_inst;
            if last.is_valid() {
                let term = func.insts[last.index()];
                match term.op {
                    Opcode::Switch => {
                        let ops = func.inst_raw_operands(&term);
                        if ops.len() >= 2
                            && BlockId::new(ops[1]) != cur
                            && let Some(bias) = match_biased_val(func, ValueId::new(ops[0]), len_v)
                            && let Some(sw) = func.aux_switches.get(term.aux as usize)
                        {
                            let mut min_case: Option<u64> = None;
                            let mut overflow = false;
                            for &(val, tgt) in &sw.cases {
                                if tgt == cur {
                                    if let Some(real) = (val as u64).checked_add(bias) {
                                        min_case = Some(min_case.map_or(real, |m| m.min(real)));
                                    } else {
                                        overflow = true;
                                        break;
                                    }
                                }
                            }
                            if !overflow && let Some(lb) = min_case {
                                best = best.max(lb);
                            }
                        }
                    }
                    Opcode::Branch => {
                        let ops = func.inst_raw_operands(&term);
                        if ops.len() >= 3 && ops[1] != ops[2] {
                            let is_true = BlockId::new(ops[1]) == cur;
                            let is_false = BlockId::new(ops[2]) == cur;
                            if is_true || is_false {
                                let cond = ValueId::new(ops[0]);
                                if let Some(cm) = func.value_meta(cond)
                                    && !cm.flags.contains(ValueFlags::IS_PARAM)
                                    && let Some(ci) = func.insts.get(cm.def as usize)
                                    && ci.op == Opcode::ICmp
                                    && let Some(pred) = ICmpPred::from_u16(ci.aux)
                                {
                                    let cops = func.inst_raw_operands(ci);
                                    if cops.len() >= 2 {
                                        let (va, vb) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                                        let (eff_pred, k_opt) = if va == len_v {
                                            (
                                                if is_true { pred } else { invert_icmp(pred) },
                                                const_int_of(func, vb).map(|(c, _)| c as u64),
                                            )
                                        } else if vb == len_v {
                                            (
                                                if is_true {
                                                    swap_icmp(pred)
                                                } else {
                                                    invert_icmp(swap_icmp(pred))
                                                },
                                                const_int_of(func, va).map(|(c, _)| c as u64),
                                            )
                                        } else {
                                            (pred, None)
                                        };
                                        if let Some(k) = k_opt {
                                            match eff_pred {
                                                ICmpPred::Eq | ICmpPred::Uge => {
                                                    best = best.max(k);
                                                }
                                                ICmpPred::Ugt => {
                                                    if let Some(kp1) = k.checked_add(1) {
                                                        best = best.max(kp1);
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        cur = idom;
    }
    best
}

fn load_byte_width(ty: TypeId) -> u64 {
    match ty {
        TypeId::I1 | TypeId::I8 => 1,
        TypeId::I16 | TypeId::F16 => 2,
        TypeId::I32 | TypeId::F32 => 4,
        TypeId::I64 | TypeId::PTR | TypeId::F64 => 8,
        TypeId::I128 => 16,
        _ => 0,
    }
}

/// Returns a provably sound dereferenceable byte length starting at `base` valid at `bb`.
fn proven_deref_bytes(
    func: &Function,
    module: Option<&Module>,
    cfg: &CfgInfo,
    dom: &DomTree,
    bb: BlockId,
    base: ValueId,
) -> u64 {
    let mut best: u64 = 0;

    if let Some(meta) = func.value_meta(base) {
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            if let Some(pidx) = func.params.iter().position(|&p| p == base) {
                if let Some((bytes, _)) = func.param_dereferenceable(pidx as u32) {
                    best = best.max(u64::from(bytes));
                } else if func.sig.calling_conv == CallingConv::Rust
                    && meta.flags.contains(ValueFlags::READ_ONLY)
                    && meta.flags.contains(ValueFlags::NON_NULL)
                    && let Some(&len_v) = func.params.get(pidx + 1)
                    && func.value_type(len_v) == Some(TypeId::I64)
                {
                    best = best.max(proven_lower_bound_on_val(func, cfg, dom, bb, len_v));
                }
            }
        } else if let Some(def) = func.insts.get(meta.def as usize) {
            match def.op {
                Opcode::AddrOfSlot => {
                    if let Some(&slot_raw) = func.inst_raw_operands(def).first()
                        && let Some(slot) = func.slots.get(slot_raw as usize)
                        && !slot.scalable
                    {
                        best = best.max(u64::from(slot.size));
                    }
                }
                Opcode::AddrOfGlobal if !def.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                    if let Some(&did_raw) = func.inst_raw_operands(def).first()
                        && let Some(m) = module
                        && let Some(d) = m.data_objects.iter().find(|d| d.id.raw() == did_raw)
                    {
                        best = best.max(d.bytes.len() as u64);
                    }
                }
                _ => {}
            }
        }
    }

    // Also harvest any strictly dominating non-volatile `Load` from `base + d`.
    let mut cur = dom.idom(bb);
    for _ in 0..16 {
        let Some(db) = cur else { break };
        for iid in func.block_insts(db) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load
                && !inst.flags.contains(InstFlags::VOLATILE)
                && let Some(&p_raw) = func.inst_raw_operands(&inst).first()
                && let Some((lb, loff)) = decompose_const_ptr(func, ValueId::new(p_raw))
                && lb == base
                && loff >= 0
                && let Some(ty) = func.value_type(inst.result)
            {
                let w = load_byte_width(ty);
                if w > 0 {
                    best = best.max((loff as u64).saturating_add(w));
                }
            }
        }
        let next = dom.idom(db);
        if next == Some(db) {
            break;
        }
        cur = next;
    }
    best
}

fn insert_const_int_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    val: u128,
) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.insert_inst_before(
        before,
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

fn insert_val_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(words);
    let iid = func.insert_inst_before(
        before,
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
    vid
}

fn pack_le_bytes(bytes: &[u8]) -> u128 {
    let mut v = 0u128;
    for (i, &b) in bytes.iter().enumerate() {
        v |= u128::from(b) << (i * 8);
    }
    v
}

/// Rewrites a contiguous byte-compare chain `steps` (`steps.len() >= 2`, all proven
/// dereferenceable in `[min_off .. min_off + len)`) into 1–4 wide loads + single `Branch`.
fn rewrite_chain(func: &mut Function, steps: &[ByteTestStep], min_off: i64, expected: &[u8]) {
    let head_bb = steps[0].bb;
    let last_bb = steps[steps.len() - 1].bb;
    let after_bb = steps[steps.len() - 1].match_bb;
    let fail_bb = steps[0].fail_bb;
    let base = steps[0].base;
    let len = expected.len();
    let term_iid = func.blocks[head_bb.index()].last_inst;

    // Partition `[0 .. len)` into minimal wide chunks (using overlapping 8B / 4B tails when helpful).
    let mut chunks: Vec<(i64, TypeId, u128)> = Vec::new();
    let mut pos = 0usize;
    while len - pos >= 8 {
        chunks.push((
            min_off + pos as i64,
            TypeId::I64,
            pack_le_bytes(&expected[pos..pos + 8]),
        ));
        pos += 8;
    }
    let rem = len - pos;
    if rem > 0 {
        if len >= 8 {
            let tail_start = len - 8;
            chunks.push((
                min_off + tail_start as i64,
                TypeId::I64,
                pack_le_bytes(&expected[tail_start..len]),
            ));
        } else if rem >= 4 {
            chunks.push((
                min_off + pos as i64,
                TypeId::I32,
                pack_le_bytes(&expected[pos..pos + 4]),
            ));
            if len > pos + 4 {
                let tail_start = len - 4;
                chunks.push((
                    min_off + tail_start as i64,
                    TypeId::I32,
                    pack_le_bytes(&expected[tail_start..len]),
                ));
            }
        } else if rem >= 2 {
            chunks.push((
                min_off + pos as i64,
                TypeId::I16,
                pack_le_bytes(&expected[pos..pos + 2]),
            ));
            if rem == 3 {
                chunks.push((
                    min_off + (pos + 2) as i64,
                    TypeId::I8,
                    u128::from(expected[pos + 2]),
                ));
            }
        } else {
            chunks.push((
                min_off + pos as i64,
                TypeId::I8,
                u128::from(expected[pos]),
            ));
        }
    }

    let make_ptr = |func: &mut Function, off: i64| -> ValueId {
        if off == 0 {
            base
        } else {
            let coff = insert_const_int_before(func, term_iid, TypeId::I64, off as u128);
            insert_val_before(
                func,
                term_iid,
                Opcode::PtrOffset,
                TypeId::PTR,
                &[base.raw(), coff.raw()],
                0,
            )
        }
    };

    let eq_cond = if chunks.len() == 1 {
        let (coff, ty, cval) = chunks[0];
        let ptr = make_ptr(func, coff);
        let ld = insert_val_before(func, term_iid, Opcode::Load, ty, &[ptr.raw(), 1], 0);
        let cv = insert_const_int_before(func, term_iid, ty, cval);
        insert_val_before(
            func,
            term_iid,
            Opcode::ICmp,
            TypeId::I1,
            &[ld.raw(), cv.raw()],
            ICmpPred::Eq as u16,
        )
    } else {
        let acc_ty = if chunks.iter().any(|c| c.1 == TypeId::I64) {
            TypeId::I64
        } else if chunks.iter().any(|c| c.1 == TypeId::I32) {
            TypeId::I32
        } else {
            TypeId::I16
        };
        let mut acc: Option<ValueId> = None;
        for &(coff, ty, cval) in &chunks {
            let ptr = make_ptr(func, coff);
            let ld = insert_val_before(func, term_iid, Opcode::Load, ty, &[ptr.raw(), 1], 0);
            let cv = insert_const_int_before(func, term_iid, ty, cval);
            let mut diff = insert_val_before(
                func,
                term_iid,
                Opcode::Xor,
                ty,
                &[ld.raw(), cv.raw()],
                0,
            );
            if ty != acc_ty {
                diff = insert_val_before(
                    func,
                    term_iid,
                    Opcode::ZExt,
                    acc_ty,
                    &[diff.raw()],
                    0,
                );
            }
            acc = Some(match acc {
                None => diff,
                Some(prev) => insert_val_before(
                    func,
                    term_iid,
                    Opcode::Or,
                    acc_ty,
                    &[prev.raw(), diff.raw()],
                    0,
                ),
            });
        }
        let acc_v = acc.unwrap();
        let zero = insert_const_int_before(func, term_iid, acc_ty, 0);
        insert_val_before(
            func,
            term_iid,
            Opcode::ICmp,
            TypeId::I1,
            &[acc_v.raw(), zero.raw()],
            ICmpPred::Eq as u16,
        )
    };

    // Rewrite `head_bb`'s terminating `Branch` to `Branch(eq_cond, after_bb, fail_bb)`.
    let (ops_start, ops_len) =
        func.push_operands(&[eq_cond.raw(), after_bb.raw(), fail_bb.raw()]);
    func.insts[term_iid.index()].ops_start = ops_start;
    func.insts[term_iid.index()].ops_len = ops_len;

    // Move any `ConstInt`/`ConstZero` defined in bypassed chain blocks that is still used
    // outside the bypassed blocks into `head_bb` (e.g., GVN-CSE'd constants).
    let bypassed_set: FxHashSet<BlockId> = steps[1..].iter().map(|s| s.bb).collect();
    let mut keep_consts: Vec<InstId> = Vec::new();
    for step in &steps[1..] {
        for iid in func.block_insts(step.bb) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero) && inst.result.is_valid() {
                keep_consts.push(iid);
            }
        }
    }
    for ciid in keep_consts {
        let v = func.insts[ciid.index()].result;
        let used_outside = (0..func.blocks.len()).any(|bi| {
            let bb = BlockId::from_usize(bi);
            if bypassed_set.contains(&bb) {
                return false;
            }
            func.block_insts(bb).any(|iid| {
                let mut found = false;
                for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                    if u == v {
                        found = true;
                    }
                });
                found
            })
        });
        if used_outside {
            let inst = func.insts[ciid.index()];
            func.unlink_inst(ciid);
            let new_iid = func.insert_inst_before(term_iid, inst);
            func.values[v.index()].def = new_iid.raw();
        }
    }

    // Bypassed blocks no longer end in a conditional branch.
    func.branch_weights.retain(|(bb, _, _)| !bypassed_set.contains(bb));

    // Clear bypassed single-predecessor chain blocks to `Unreachable` so their outgoing CFG
    // edges vanish immediately (keeping `Phi` incoming lists valid before `CfgSimplifyPass`).
    for step in &steps[1..] {
        let iids: Vec<InstId> = func.block_insts(step.bb).collect();
        for iid in iids {
            func.unlink_inst(iid);
        }
        func.append_inst(
            step.bb,
            Inst {
                op: Opcode::Unreachable,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: 0,
                ops_len: 0,
                aux: 0,
            },
        );
    }

    // Update Phis in `after_bb` (`last_bb -> head_bb`) and `fail_bb` (drop bypassed blocks).
    rename_phi_pred(func, after_bb, last_bb, head_bb);
    for step in &steps[1..] {
        remove_phi_incoming(func, fail_bb, step.bb);
    }
    let _ = steps[0].load_iid;
}

/// Runs cross-block sequential byte-compare merging on `func`. Returns `true` if modified.
pub(super) fn run_byte_chain_merge(
    func: &mut Function,
    module: Option<&Module>,
    cfg_opt: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if matches!(cfg_opt.level, OptLevel::None | OptLevel::Less)
        || !matches!(cfg_opt.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || func.blocks.len() < 3
    {
        return false;
    }

    // Fast O(B) pre-scan: require at least 2 blocks ending in `Branch` with an `I8` Load.
    let mut cand_blocks = 0usize;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_valid()
            && func.insts[last.index()].op == Opcode::Branch
            && func.block_insts(bb).any(|iid| {
                let i = &func.insts[iid.index()];
                i.op == Opcode::Load
                    && !i.flags.contains(InstFlags::VOLATILE)
                    && func.value_type(i.result) == Some(TypeId::I8)
            })
        {
            cand_blocks += 1;
            if cand_blocks >= 2 {
                break;
            }
        }
    }
    if cand_blocks < 2 {
        return false;
    }

    let (cfg, dom) = {
        let (c, d) = analyses.cfg_and_dom(func);
        (c.clone(), d.clone())
    };

    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut changed = false;

    for bi in 0..func.blocks.len() {
        let head_bb = BlockId::from_usize(bi);
        if visited.contains(&head_bb) || !cfg.is_reachable(head_bb) {
            continue;
        }
        let Some(first) = match_byte_test_block(func, head_bb, false) else {
            continue;
        };
        // Avoid starting in the middle of a longer chain whose single predecessor also matches.
        if cfg.preds(head_bb).len() == 1 {
            let p = cfg.preds(head_bb)[0];
            if !visited.contains(&p)
                && let Some(prev_step) = match_byte_test_block(func, p, false)
                && prev_step.match_bb == head_bb
                && prev_step.base == first.base
                && prev_step.fail_bb == first.fail_bb
            {
                continue;
            }
        }

        let deref_len = proven_deref_bytes(func, module, &cfg, &dom, head_bb, first.base);
        if deref_len < 2 || (first.off as u64) + 1 > deref_len {
            continue;
        }

        // Extend chain through single-predecessor pure byte-test blocks with same `base` & `fail_bb`.
        let mut chain = vec![first];
        let mut seen_chain: FxHashSet<BlockId> = FxHashSet::default();
        seen_chain.insert(head_bb);

        while chain.len() < MAX_CHAIN_BYTES {
            let prev = *chain.last().unwrap();
            let next_bb = prev.match_bb;
            if seen_chain.contains(&next_bb)
                || next_bb == first.fail_bb
                || cfg.preds(next_bb) != [prev.bb]
            {
                break;
            }
            let Some(step) = match_byte_test_block(func, next_bb, true) else {
                break;
            };
            if step.base != first.base
                || step.fail_bb != first.fail_bb
                || (step.off as u64) + 1 > deref_len
                || !fail_phis_compatible(func, first.fail_bb, head_bb, next_bb)
            {
                break;
            }
            seen_chain.insert(next_bb);
            chain.push(step);
        }

        if chain.len() < 2 {
            continue;
        }

        // Find the longest prefix `chain[0..best_len]` (`best_len >= 2`) whose offsets form a
        // duplicate-free contiguous byte interval `[min_off .. min_off + best_len)` and whose
        // `after_bb` does not already list `head_bb` as a predecessor.
        let mut best_prefix: Option<(usize, i64, Vec<u8>)> = None;
        let mut min_off = chain[0].off;
        let mut max_off = chain[0].off;
        let mut seen_offs: FxHashSet<i64> = FxHashSet::default();
        seen_offs.insert(chain[0].off);

        for (idx, step) in chain.iter().enumerate().skip(1) {
            if !seen_offs.insert(step.off) {
                break;
            }
            min_off = min_off.min(step.off);
            max_off = max_off.max(step.off);
            let k = idx + 1;
            if (max_off - min_off + 1) as usize == k
                && (max_off as u64) < deref_len
                && !cfg.preds(step.match_bb).contains(&head_bb)
                && step.match_bb != head_bb
            {
                let mut bytes = vec![0u8; k];
                for s in &chain[..k] {
                    bytes[(s.off - min_off) as usize] = s.expected;
                }
                best_prefix = Some((k, min_off, bytes));
            }
        }

        if let Some((k, lo, bytes)) = best_prefix {
            for s in &chain[..k] {
                visited.insert(s.bb);
            }
            rewrite_chain(func, &chain[..k], lo, &bytes);
            changed = true;
        }
    }

    if changed {
        func.recompute_cfg();
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, TypeId, ValueFlags, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::{CfgSimplifyPass, DseAdcePass, LoadJoinPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn merges_rust_slice_switch_byte_chain_to_overlapping_wide_loads_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "match_header_like",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (ptr, len) = (b.param(0), b.param(1));
            b.add_value_flags(ptr, ValueFlags::READ_ONLY.union(ValueFlags::NON_NULL));
            let b_entry = b.create_block();
            let b_fail = b.create_block();
            let b_ok14 = b.create_block();
            let b_ok6 = b.create_block();
            let target14 = b"content-length";
            let target6 = b"accept";
            let b14: Vec<_> = (0..14).map(|_| b.create_block()).collect();
            let b6: Vec<_> = (0..6).map(|_| b.create_block()).collect();

            b.switch_to_block(b_entry);
            let c2 = b.const_int(TypeId::I64, 2);
            let biased = b.sub(len, c2);
            b.switch(biased, b_fail, vec![(4, b6[0]), (12, b14[0])]);

            for (i, &ch) in target14.iter().enumerate() {
                b.switch_to_block(b14[i]);
                let p = if i == 0 {
                    ptr
                } else {
                    let off = b.const_int(TypeId::I64, i as u128);
                    b.ptr_offset(ptr, off)
                };
                let byte = b.load(p, TypeId::I8, 1);
                let exp = b.const_int(TypeId::I8, u128::from(ch));
                let eq = b.icmp(ICmpPred::Eq, byte, exp);
                let next = if i + 1 < 14 { b14[i + 1] } else { b_ok14 };
                b.branch(eq, next, b_fail);
                b.set_branch_weight(b14[i], 10, 1);
            }
            for (i, &ch) in target6.iter().enumerate() {
                b.switch_to_block(b6[i]);
                let p = if i == 0 {
                    ptr
                } else {
                    let off = b.const_int(TypeId::I64, i as u128);
                    b.ptr_offset(ptr, off)
                };
                let byte = b.load(p, TypeId::I8, 1);
                let exp = b.const_int(TypeId::I8, u128::from(ch));
                let eq = b.icmp(ICmpPred::Eq, byte, exp);
                let next = if i + 1 < 6 { b6[i + 1] } else { b_ok6 };
                b.branch(eq, next, b_fail);
            }

            b.switch_to_block(b_ok14);
            let r14 = b.const_int(TypeId::I64, 14);
            b.ret(&[r14]);

            b.switch_to_block(b_ok6);
            let r6 = b.const_int(TypeId::I64, 6);
            b.ret(&[r6]);

            b.switch_to_block(b_fail);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LoadJoinPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).expect("merged byte chain IR must verify right after LoadJoinPass");
        assert_eq!(opt.defined_func(fid).unwrap().branch_weights.len(), 1);
        let mut cleanup = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        cleanup.add_function_pass(CfgSimplifyPass);
        cleanup.add_function_pass(DseAdcePass);
        cleanup.run_module(&mut opt, None).unwrap();
        verify_module(&opt).expect("merged byte chain IR must verify after cleanup");

        let f = opt.defined_func(fid).unwrap();
        let i64_loads = f
            .insts
            .iter()
            .filter(|i| i.op == Opcode::Load && f.value_type(i.result) == Some(TypeId::I64))
            .count();
        let i32_loads = f
            .insts
            .iter()
            .filter(|i| i.op == Opcode::Load && f.value_type(i.result) == Some(TypeId::I32))
            .count();
        assert_eq!(i64_loads, 2, "14-byte chain must merge into 2 overlapping I64 loads");
        assert_eq!(i32_loads, 2, "6-byte chain must merge into 2 overlapping I32 loads");

        let mut test_inputs: Vec<Vec<u8>> = vec![
            b"content-length".to_vec(),
            b"accept".to_vec(),
            b"other".to_vec(),
        ];
        for pos in 0..14 {
            let mut s = b"content-length".to_vec();
            s[pos] ^= 1;
            test_inputs.push(s);
        }
        for pos in 0..6 {
            let mut s = b"accept".to_vec();
            s[pos] ^= 1;
            test_inputs.push(s);
        }
        for s in &test_inputs {
            let run = |m: &wz_ir::Module| -> u64 {
                let mut vm = Interpreter::new(m, InterpConfig::default());
                let p = vm.memory_mut().alloc_external(s, 1, false);
                let out = vm
                    .run(fid, &[InterpValue::Ptr(p), InterpValue::i64(s.len() as i64)])
                    .unwrap();
                let InterpStatus::Returned(vs) = out.status else {
                    panic!("unexpected status: {:?}", out.status);
                };
                let InterpValue::Int { bits, .. } = vs[0] else {
                    panic!("expected int");
                };
                bits as u64
            };
            assert_eq!(run(&opt), run(&orig), "mismatch on {:?}", String::from_utf8_lossy(s));
        }
    }

    #[test]
    fn rejects_unproven_raw_pointer_byte_chain() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "raw_ptr_no_proof",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            // Notice: raw pointer WITHOUT READ_ONLY|NON_NULL flags!
            let (ptr, len) = (b.param(0), b.param(1));
            let [b0, b1, b2, bok, bfail] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c2 = b.const_int(TypeId::I64, 2);
            let eq2 = b.icmp(ICmpPred::Eq, len, c2);
            b.branch(eq2, b1, bfail);

            b.switch_to_block(b1);
            let x0 = b.load(ptr, TypeId::I8, 1);
            let ca = b.const_int(TypeId::I8, b'a' as u128);
            let e0 = b.icmp(ICmpPred::Eq, x0, ca);
            b.branch(e0, b2, bfail);

            b.switch_to_block(b2);
            let c1 = b.const_int(TypeId::I64, 1);
            let p1 = b.ptr_offset(ptr, c1);
            let x1 = b.load(p1, TypeId::I8, 1);
            let cb = b.const_int(TypeId::I8, b'b' as u128);
            let e1 = b.icmp(ICmpPred::Eq, x1, cb);
            b.branch(e1, bok, bfail);

            b.switch_to_block(bok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bfail);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LoadJoinPass);
        pipe.run_module(&mut m, None).unwrap();
        let f = m.defined_func(fid).unwrap();
        assert!(
            !f.insts.iter().any(|i| i.op == Opcode::Load && f.value_type(i.result) == Some(TypeId::I16)),
            "unproven raw pointer must never speculatively widen byte loads"
        );
    }
}
