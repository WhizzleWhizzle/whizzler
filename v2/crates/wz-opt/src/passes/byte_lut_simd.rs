//! Exact 128-ASCII `.rodata` byte-translation LUT NEON vectorizer (`byte_lut_simd`).
//!
//! Recognizes innermost byte-translation loops of the form:
//! ```text
//! for i in 0..len {
//!     dst[i] = LUT[src[i] as usize];
//! }
//! ```
//! where `LUT` is a 256-byte immutable `.rodata` table with `LUT[128..256] == 0` and every
//! non-zero entry satisfying either identity (`LUT[b] == b`), ASCII lowercase (`A..=Z -> a..=z`),
//! or ASCII uppercase (`a..=z -> A..=Z`) — for example `http::HeaderName::from_bytes`
//! (`HEADER_CHARS`).
//!
//! When `src` and `dst` are provably non-aliasing, prepends three fast paths before the
//! original scalar loop (retaining the scalar loop untouched for `< 4` bytes and overflow):
//! - `16 <= len <= isize::MAX`: 16-byte AArch64 NEON loop + single overlapping final 16-byte
//!   chunk at `len - 16` -> jumps straight to `exit_bb` (zero scalar tail).
//! - `8 <= len < 16`: packs `src[0..8]` and `src[len-8..len]` into a single 128-bit vector
//!   (`ldr d` + `ins`), runs the NEON nibble-matrix `tbl.16b` + case transform **once**, and
//!   stores both 8-byte halves -> jumps straight to `exit_bb`.
//! - `4 <= len < 8`: packs `src[0..4]` and `src[len-4..len]` into a single 128-bit vector
//!   (`ldr s` + `ins`), runs the transform **once**, and stores both 4-byte halves -> `exit_bb`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, DataId, DataSection, Function, ICmpPred, Inst, InstFlags, InstId, Module,
    Opcode, SlotId, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::alias::{AliasResult, compute_noalias_param_safe, decompose_ptr};
use crate::analysis::{
    CfgInfo, DomTree, EffectKind, LoopInfo, Tier, classify_inst_effect, compute_escape_map,
};
use crate::passes::gvn::alias_cached;
use crate::passes::util::{
    const_int_of, inst_value_uses, rename_phi_pred, replace_terminator_target, resolve_rodata_ptr,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

const MAX_LUT_LOOPS_PER_FN: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LutMode {
    Identity,
    AsciiLower,
    AsciiUpper,
}

struct ByteLutLoop {
    preheader: BlockId,
    header: BlockId,
    exit_bb: BlockId,
    src_base: ValueId,
    dst_base: ValueId,
    count: ValueId,
    mode: LutMode,
    lo_tbl: [u8; 16],
    hi_tbl: [u8; 16],
    exit_phis: Vec<(InstId, ValueId)>,
}

fn invert_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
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

fn value_dominates_block(func: &Function, dom: &DomTree, v: ValueId, bb: BlockId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_bb = func.inst_links[meta.def as usize].block;
    def_bb.is_valid() && dom.dominates(def_bb, bb)
}

fn classify_ascii_lut(bytes: &[u8]) -> Option<(LutMode, [u8; 16], [u8; 16])> {
    if bytes.len() < 256 {
        return None;
    }
    if bytes[128..256].iter().any(|&b| b != 0) {
        return None;
    }
    let mut is_id = true;
    let mut is_lower = true;
    let mut is_upper = true;
    let mut any_nonzero = false;
    let mut lo_tbl = [0u8; 16];
    let mut hi_tbl = [0u8; 16];
    for (h, slot) in hi_tbl.iter_mut().enumerate().take(8) {
        *slot = 1u8 << h;
    }
    for (i, &out) in bytes[..128].iter().enumerate() {
        let b = i as u8;
        if out == 0 {
            continue;
        }
        any_nonzero = true;
        lo_tbl[i & 0x0f] |= 1u8 << (i >> 4);
        if out != b {
            is_id = false;
        }
        let lower_exp = if b.is_ascii_uppercase() { b | 0x20 } else { b };
        if out != lower_exp {
            is_lower = false;
        }
        let upper_exp = if b.is_ascii_lowercase() { b & !0x20 } else { b };
        if out != upper_exp {
            is_upper = false;
        }
    }
    if !any_nonzero {
        return None;
    }
    let mode = if is_id {
        LutMode::Identity
    } else if is_lower {
        LutMode::AsciiLower
    } else if is_upper {
        LutMode::AsciiUpper
    } else {
        return None;
    };
    Some((mode, lo_tbl, hi_tbl))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PtrOrigin {
    Slot(SlotId),
    Param(u32),
    Global(DataId, bool),
    Unknown,
}

fn trace_origin(func: &Function, module: &Module, mut v: ValueId) -> PtrOrigin {
    for _ in 0..6 {
        let Some(meta) = func.value_meta(v) else {
            return PtrOrigin::Unknown;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return PtrOrigin::Param(meta.def);
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return PtrOrigin::Unknown;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot if !ops.is_empty() => {
                return PtrOrigin::Slot(SlotId::new(ops[0]));
            }
            Opcode::AddrOfGlobal
                if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) && !ops.is_empty() =>
            {
                let did = DataId::new(ops[0]);
                let ro = module
                    .data_objects
                    .get(did.index())
                    .is_some_and(|d| d.section == DataSection::Rodata && !d.writable);
                return PtrOrigin::Global(did, ro);
            }
            Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                v = ValueId::new(ops[0]);
            }
            _ => return PtrOrigin::Unknown,
        }
    }
    PtrOrigin::Unknown
}

/// Returns `true` when `src` and `dst` are provably non-aliasing for arbitrary byte lengths.
fn ptrs_no_alias_for_lut(
    func: &Function,
    module: &Module,
    src_base: ValueId,
    dst_base: ValueId,
) -> bool {
    let so = trace_origin(func, module, src_base);
    let do_ = trace_origin(func, module, dst_base);
    match (so, do_) {
        (PtrOrigin::Slot(s1), PtrOrigin::Slot(s2)) if s1 != s2 => return true,
        (PtrOrigin::Slot(_), PtrOrigin::Param(_) | PtrOrigin::Global(_, _))
        | (PtrOrigin::Param(_) | PtrOrigin::Global(_, _), PtrOrigin::Slot(_)) => return true,
        (PtrOrigin::Global(_, true), _) => return true,
        (PtrOrigin::Global(g1, _), PtrOrigin::Global(g2, _)) if g1 != g2 => return true,
        _ => {}
    }
    let escapes = compute_escape_map(func, None);
    let param_safe = compute_noalias_param_safe(func, None);
    let mut cache = FxHashMap::default();
    cache.insert(src_base, decompose_ptr(func, Some(module), src_base));
    cache.insert(dst_base, decompose_ptr(func, Some(module), dst_base));
    alias_cached(
        func,
        Some(module),
        &escapes,
        &param_safe,
        &cache,
        src_base,
        u64::MAX / 2,
        dst_base,
        u64::MAX / 2,
    ) == AliasResult::NoAlias
}

fn match_unit_add_one(func: &Function, v: ValueId, iv: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    (a == iv && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
        || (b == iv && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
}

fn match_base_plus_idx(func: &Function, ptr: ValueId, iv: ValueId) -> Option<ValueId> {
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 || ValueId::new(ops[1]) != iv {
        return None;
    }
    Some(ValueId::new(ops[0]))
}

fn match_zext_of(func: &Function, v: ValueId, byte_val: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => ValueId::new(ops[0]) == byte_val,
        Opcode::And if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            (match_zext_of(func, a, byte_val) && const_int_of(func, b).is_some_and(|(c, _)| c >= 255))
                || (match_zext_of(func, b, byte_val)
                    && const_int_of(func, a).is_some_and(|(c, _)| c >= 255))
        }
        _ => false,
    }
}

fn match_byte_lut_loop(
    func: &Function,
    module: &Module,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<ByteLutLoop> {
    if !lp.children.is_empty() || lp.latches.len() != 1 || lp.blocks.len() > 2 {
        return None;
    }
    let header = lp.header;
    let latch = lp.latches[0];
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let preds = cfg_info.preds(header);
    if preds.len() != 2 {
        return None;
    }
    let mut outside_iter = preds.iter().copied().filter(|p| !loop_blocks.contains(p));
    let preheader = outside_iter.next()?;
    if outside_iter.next().is_some() {
        return None;
    }
    for &bb in &lp.blocks {
        if func.blocks[bb.index()].region.is_valid() {
            return None;
        }
    }
    let ph_term = func.blocks[preheader.index()].last_inst;
    if !ph_term.is_valid()
        || !matches!(
            func.insts[ph_term.index()].op,
            Opcode::Jump | Opcode::Branch
        )
    {
        return None;
    }
    let is_bottom_tested = lp.blocks.len() == 1 && latch == header;
    let (body_bb, stay_on_true, exit_bb, cond_val) = if is_bottom_tested {
        let term = func.blocks[header.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            return None;
        }
        let ops = func.inst_raw_operands(&func.insts[term.index()]);
        if ops.len() < 3 {
            return None;
        }
        let t_bb = BlockId::new(ops[1]);
        let f_bb = BlockId::new(ops[2]);
        if t_bb == header && !loop_blocks.contains(&f_bb) {
            (header, true, f_bb, ValueId::new(ops[0]))
        } else if f_bb == header && !loop_blocks.contains(&t_bb) {
            (header, false, t_bb, ValueId::new(ops[0]))
        } else {
            return None;
        }
    } else {
        if lp.blocks.len() != 2 || latch == header {
            return None;
        }
        let h_term = func.blocks[header.index()].last_inst;
        let l_term = func.blocks[latch.index()].last_inst;
        if !h_term.is_valid() || !l_term.is_valid() {
            return None;
        }
        if func.insts[h_term.index()].op != Opcode::Branch
            || func.insts[l_term.index()].op != Opcode::Jump
        {
            return None;
        }
        if func.inst_raw_operands(&func.insts[l_term.index()]).first().copied()
            != Some(header.raw())
        {
            return None;
        }
        let ops = func.inst_raw_operands(&func.insts[h_term.index()]);
        if ops.len() < 3 {
            return None;
        }
        let t_bb = BlockId::new(ops[1]);
        let f_bb = BlockId::new(ops[2]);
        if t_bb == latch && !loop_blocks.contains(&f_bb) {
            (latch, true, f_bb, ValueId::new(ops[0]))
        } else if f_bb == latch && !loop_blocks.contains(&t_bb) {
            (latch, false, t_bb, ValueId::new(ops[0]))
        } else {
            return None;
        }
    };

    // Scan loop instructions: require exactly 2 I8 Loads + 1 I8 Store in `body_bb` and
    // everything else pure, with zero escaping loop defs.
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut loads: Vec<InstId> = Vec::new();
    let mut store_iid: Option<InstId> = None;
    let mut hdr_phis: Vec<InstId> = Vec::new();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
            if inst.op == Opcode::Phi {
                if bb != header {
                    return None;
                }
                hdr_phis.push(iid);
                continue;
            }
            if inst.op.is_terminator() {
                continue;
            }
            if inst.op.is_eh_pad() {
                return None;
            }
            match inst.op {
                Opcode::Load => {
                    if bb != body_bb
                        || inst.flags.contains(InstFlags::VOLATILE)
                        || !inst.result.is_valid()
                        || func.value_type(inst.result) != Some(TypeId::I8)
                    {
                        return None;
                    }
                    loads.push(iid);
                }
                Opcode::Store => {
                    if bb != body_bb || inst.flags.contains(InstFlags::VOLATILE) || store_iid.is_some() {
                        return None;
                    }
                    store_iid = Some(iid);
                }
                _ => {
                    if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                        return None;
                    }
                }
            }
        }
    }
    if loads.len() != 2 || hdr_phis.len() != 1 {
        return None;
    }
    let store_iid = store_iid?;

    // Reject if any loop-defined value escapes outside the loop.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            for u in inst_value_uses(func, &func.insts[iid.index()]) {
                if loop_defs.contains(&u) {
                    return None;
                }
            }
        }
    }

    // Check `exit_bb` Phis: every incoming from `header` must dominate `preheader`.
    let mut exit_phis = Vec::new();
    for iid in func
        .block_insts(exit_bb)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
    {
        let inst = func.insts[iid.index()];
        let (_, inc_val) = func
            .phi_incomings(&inst)
            .into_iter()
            .find(|&(p, _)| p == header)?;
        if !value_dominates_block(func, dom, inc_val, preheader) {
            return None;
        }
        exit_phis.push((iid, inc_val));
    }

    // Match single `I64` index IV `0..count` with unit step `+1`.
    let phi_iid = hdr_phis[0];
    let phi_inst = func.insts[phi_iid.index()];
    let iv = phi_inst.result;
    if func.value_type(iv) != Some(TypeId::I64) {
        return None;
    }
    let mut init_val = None;
    let mut step_val = None;
    for (p, v) in func.phi_incomings(&phi_inst) {
        if p == preheader {
            init_val = Some(v);
        } else if p == latch {
            step_val = Some(v);
        } else {
            return None;
        }
    }
    if const_int_of(func, init_val?)?.0 != 0 {
        return None;
    }
    let next_iv = step_val?;
    if !match_unit_add_one(func, next_iv, iv) {
        return None;
    }

    // Match loop-continue `ICmp`: bottom-tested compares `next_iv` vs `count`, top-tested
    // compares `iv` vs `count` with `Ult` or `Ne`.
    let cmp_meta = func.value_meta(cond_val)?;
    if cmp_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts[cmp_meta.def as usize];
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let cmp_ops = func.inst_raw_operands(&cmp_inst);
    if cmp_ops.len() < 2 {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let pred = if stay_on_true {
        raw_pred
    } else {
        invert_pred(raw_pred)
    };
    let want_cmp_iv = if is_bottom_tested { next_iv } else { iv };
    let (lhs, rhs) = (ValueId::new(cmp_ops[0]), ValueId::new(cmp_ops[1]));
    let count = match pred {
        ICmpPred::Ult | ICmpPred::Ne if lhs == want_cmp_iv && !loop_defs.contains(&rhs) => rhs,
        ICmpPred::Ugt | ICmpPred::Ne if rhs == want_cmp_iv && !loop_defs.contains(&lhs) => lhs,
        _ => return None,
    };
    if func.value_type(count) != Some(TypeId::I64)
        || !value_dominates_block(func, dom, count, preheader)
    {
        return None;
    }

    // Match `dst_store`: `Store(PtrOffset(dst_base, iv), lut_byte)`.
    let st_ops = func.inst_raw_operands(&func.insts[store_iid.index()]);
    if st_ops.len() < 3 {
        return None;
    }
    let dst_ptr = ValueId::new(st_ops[0]);
    let stored_val = ValueId::new(st_ops[1]);
    if func.value_type(stored_val) != Some(TypeId::I8) {
        return None;
    }
    let dst_base = match_base_plus_idx(func, dst_ptr, iv)?;
    if !value_dominates_block(func, dom, dst_base, preheader) {
        return None;
    }

    // Identify `lut_load` (produces `stored_val`) and `src_load` (the other I8 Load).
    let (lut_load, src_load) = if func.insts[loads[0].index()].result == stored_val {
        (loads[0], loads[1])
    } else if func.insts[loads[1].index()].result == stored_val {
        (loads[1], loads[0])
    } else {
        return None;
    };
    let src_ptr = ValueId::new(*func.inst_raw_operands(&func.insts[src_load.index()]).first()?);
    let src_byte = func.insts[src_load.index()].result;
    let src_base = match_base_plus_idx(func, src_ptr, iv)?;
    if !value_dominates_block(func, dom, src_base, preheader) {
        return None;
    }

    // Match `lut_load` pointer: `PtrOffset(lut_base, ZExt(src_byte))` into immutable `.rodata`.
    let lut_ptr = ValueId::new(*func.inst_raw_operands(&func.insts[lut_load.index()]).first()?);
    let lut_ptr_meta = func.value_meta(lut_ptr)?;
    if lut_ptr_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let lut_ptr_inst = func.insts[lut_ptr_meta.def as usize];
    if lut_ptr_inst.op != Opcode::PtrOffset {
        return None;
    }
    let lut_ptr_ops = func.inst_raw_operands(&lut_ptr_inst);
    if lut_ptr_ops.len() < 2 {
        return None;
    }
    let lut_base = ValueId::new(lut_ptr_ops[0]);
    let lut_idx = ValueId::new(lut_ptr_ops[1]);
    if !match_zext_of(func, lut_idx, src_byte) {
        return None;
    }
    let (did, ro_off) = resolve_rodata_ptr(func, lut_base)?;
    let dobj = module.data_objects.get(did.index())?;
    if dobj.section != DataSection::Rodata
        || dobj.writable
        || ro_off.checked_add(256).is_none_or(|e| e > dobj.bytes.len())
    {
        return None;
    }
    let (mode, lo_tbl, hi_tbl) = classify_ascii_lut(&dobj.bytes[ro_off..ro_off + 256])?;

    if !ptrs_no_alias_for_lut(func, module, src_base, dst_base) {
        return None;
    }

    Some(ByteLutLoop {
        preheader,
        header,
        exit_bb,
        src_base,
        dst_base,
        count,
        mode,
        lo_tbl,
        hi_tbl,
        exit_phis,
    })
}

fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
    flags: ValueFlags,
) -> (InstId, ValueId) {
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, ty, flags);
    let (os, ol) = func.push_operands(ops);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    (iid, res)
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cid,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_const_vec16(func: &mut Function, bb: BlockId, ty: TypeId, bytes: [u8; 16]) -> ValueId {
    let mut arr = [0u8; 64];
    arr[..16].copy_from_slice(&bytes);
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes: arr, len: 16 });
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cid,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_store(func: &mut Function, bb: BlockId, ptr: ValueId, val: ValueId, align: u32) {
    let (os, ol) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

fn append_term(func: &mut Function, bb: BlockId, op: Opcode, ops: &[u32]) {
    let (os, ol) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

fn add_phi_inc(func: &mut Function, phi_iid: InstId, pred: BlockId, val: ValueId) {
    let inst = func.insts[phi_iid.index()];
    let mut words = Vec::with_capacity(inst.ops_len as usize + 2);
    for (p, v) in func.phi_incomings(&inst) {
        words.push(p.raw());
        words.push(v.raw());
    }
    words.push(pred.raw());
    words.push(val.raw());
    let (os, ol) = func.push_operands(&words);
    func.insts[phi_iid.index()].ops_start = os;
    func.insts[phi_iid.index()].ops_len = ol;
}

struct LutConsts {
    lo_tbl: ValueId,
    hi_tbl: ValueId,
    v_0f: ValueId,
    v_4: ValueId,
    v_zero: ValueId,
    case_consts: Option<(ValueId, ValueId, ValueId, bool)>,
}

fn emit_lut_consts(
    func: &mut Function,
    bb: BlockId,
    mode: LutMode,
    lo_tbl: [u8; 16],
    hi_tbl: [u8; 16],
) -> LutConsts {
    let lo_v = append_const_vec16(func, bb, TypeId::V128_I8, lo_tbl);
    let hi_v = append_const_vec16(func, bb, TypeId::V128_I8, hi_tbl);
    let v_0f = append_const_vec16(func, bb, TypeId::V128_I8, [0x0f; 16]);
    let v_4 = append_const_vec16(func, bb, TypeId::V128_I8, [4; 16]);
    let v_zero = append_const_vec16(func, bb, TypeId::V128_I8, [0; 16]);
    let case_consts = match mode {
        LutMode::Identity => None,
        LutMode::AsciiLower => Some((
            append_const_vec16(func, bb, TypeId::V128_I8, [b'A'; 16]),
            append_const_vec16(func, bb, TypeId::V128_I8, [25; 16]),
            append_const_vec16(func, bb, TypeId::V128_I8, [0x20; 16]),
            false,
        )),
        LutMode::AsciiUpper => Some((
            append_const_vec16(func, bb, TypeId::V128_I8, [b'a'; 16]),
            append_const_vec16(func, bb, TypeId::V128_I8, [25; 16]),
            append_const_vec16(func, bb, TypeId::V128_I8, [0x20; 16]),
            true,
        )),
    };
    LutConsts {
        lo_tbl: lo_v,
        hi_tbl: hi_v,
        v_0f,
        v_4,
        v_zero,
        case_consts,
    }
}

fn emit_lut_transform(func: &mut Function, bb: BlockId, v: ValueId, c: &LutConsts) -> ValueId {
    // 1. Exact 128-ASCII nibble-matrix membership -> `cmtst.16b` valid mask.
    let lo_idx = append_val(
        func,
        bb,
        Opcode::And,
        TypeId::V128_I8,
        &[v.raw(), c.v_0f.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi_idx = append_val(
        func,
        bb,
        Opcode::LShr,
        TypeId::V128_I8,
        &[v.raw(), c.v_4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let lm = append_val(
        func,
        bb,
        Opcode::VecSwizzle,
        TypeId::V128_I8,
        &[c.lo_tbl.raw(), lo_idx.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hm = append_val(
        func,
        bb,
        Opcode::VecSwizzle,
        TypeId::V128_I8,
        &[c.hi_tbl.raw(), hi_idx.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hit = append_val(
        func,
        bb,
        Opcode::And,
        TypeId::V128_I8,
        &[lm.raw(), hm.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let valid_mask = append_val(
        func,
        bb,
        Opcode::ICmp,
        TypeId::V128_I8,
        &[hit.raw(), c.v_zero.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;

    // 2. Parallel ASCII case fold (independent of the `tbl` chain).
    let mapped = if let Some((v_base, v_span, v_bit, is_xor)) = c.case_consts {
        let diff = append_val(
            func,
            bb,
            Opcode::Sub,
            TypeId::V128_I8,
            &[v.raw(), v_base.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let in_rng = append_val(
            func,
            bb,
            Opcode::ICmp,
            TypeId::V128_I8,
            &[diff.raw(), v_span.raw()],
            ICmpPred::Ule as u16,
            ValueFlags::NONE,
        )
        .1;
        let delta = append_val(
            func,
            bb,
            Opcode::And,
            TypeId::V128_I8,
            &[in_rng.raw(), v_bit.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let fold_op = if is_xor { Opcode::Xor } else { Opcode::Or };
        append_val(
            func,
            bb,
            fold_op,
            TypeId::V128_I8,
            &[v.raw(), delta.raw()],
            0,
            ValueFlags::NONE,
        )
        .1
    } else {
        v
    };

    append_val(
        func,
        bb,
        Opcode::And,
        TypeId::V128_I8,
        &[mapped.raw(), valid_mask.raw()],
        0,
        ValueFlags::NONE,
    )
    .1
}

fn apply_byte_lut_simd(func: &mut Function, m: &ByteLutLoop) {
    let outside_pred = m.preheader;
    let dispatch_bb = func.create_block();
    let simd16_pre = func.create_block();
    let simd16_loop = func.create_block();
    let simd16_tail = func.create_block();
    let check8_bb = func.create_block();
    let simd8_bb = func.create_block();
    let check4_bb = func.create_block();
    let simd4_bb = func.create_block();

    let region = func.blocks[m.header.index()].region;
    for bb in [
        dispatch_bb,
        simd16_pre,
        simd16_loop,
        simd16_tail,
        check8_bb,
        simd8_bb,
        check4_bb,
        simd4_bb,
    ] {
        func.blocks[bb.index()].region = region;
    }
    replace_terminator_target(func, outside_pred, m.header, dispatch_bb);

    // 1. Dispatch block: check `16 <= count <= isize::MAX` with one unsigned compare.
    let ph = dispatch_bb;
    let c16 = append_const_int(func, ph, TypeId::I64, 16);
    let max16 = append_const_int(func, ph, TypeId::I64, (i64::MAX as u128) - 16);
    let exc16 = append_val(
        func,
        ph,
        Opcode::Sub,
        TypeId::I64,
        &[m.count.raw(), c16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let is_ge16 = append_val(
        func,
        ph,
        Opcode::ICmp,
        TypeId::I1,
        &[exc16.raw(), max16.raw()],
        ICmpPred::Ule as u16,
        ValueFlags::NONE,
    )
    .1;
    append_term(
        func,
        ph,
        Opcode::Branch,
        &[is_ge16.raw(), simd16_pre.raw(), check8_bb.raw()],
    );

    // 2. `16 <= count <= isize::MAX`: 16B NEON loop + single overlapping tail chunk at `count - 16`.
    let c_zero = append_const_int(func, simd16_pre, TypeId::I64, 0);
    let c_16 = append_const_int(func, simd16_pre, TypeId::I64, 16);
    let consts16 = emit_lut_consts(func, simd16_pre, m.mode, m.lo_tbl, m.hi_tbl);
    append_term(func, simd16_pre, Opcode::Jump, &[simd16_loop.raw()]);

    let (off_phi_iid, off_v) = append_val(
        func,
        simd16_loop,
        Opcode::Phi,
        TypeId::I64,
        &[simd16_pre.raw(), c_zero.raw()],
        0,
        ValueFlags::NONE,
    );
    let s_ptr = append_val(
        func,
        simd16_loop,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.src_base.raw(), off_v.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let d_ptr = append_val(
        func,
        simd16_loop,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.dst_base.raw(), off_v.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let chunk = append_val(
        func,
        simd16_loop,
        Opcode::Load,
        TypeId::V128_I8,
        &[s_ptr.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let out16 = emit_lut_transform(func, simd16_loop, chunk, &consts16);
    append_store(func, simd16_loop, d_ptr, out16, 1);
    let next_off = append_val(
        func,
        simd16_loop,
        Opcode::Add,
        TypeId::I64,
        &[off_v.raw(), c_16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    add_phi_inc(func, off_phi_iid, simd16_loop, next_off);
    let more16 = append_val(
        func,
        simd16_loop,
        Opcode::ICmp,
        TypeId::I1,
        &[next_off.raw(), exc16.raw()],
        ICmpPred::Ule as u16,
        ValueFlags::NONE,
    )
    .1;
    let done_exact = append_val(
        func,
        simd16_loop,
        Opcode::ICmp,
        TypeId::I1,
        &[next_off.raw(), m.count.raw()],
        ICmpPred::Eq as u16,
        ValueFlags::NONE,
    )
    .1;
    let tail_check_bb = func.create_block();
    func.blocks[tail_check_bb.index()].region = region;
    append_term(
        func,
        simd16_loop,
        Opcode::Branch,
        &[more16.raw(), simd16_loop.raw(), tail_check_bb.raw()],
    );
    append_term(
        func,
        tail_check_bb,
        Opcode::Branch,
        &[done_exact.raw(), m.exit_bb.raw(), simd16_tail.raw()],
    );

    let ts_ptr = append_val(
        func,
        simd16_tail,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.src_base.raw(), exc16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let td_ptr = append_val(
        func,
        simd16_tail,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.dst_base.raw(), exc16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let t_chunk = append_val(
        func,
        simd16_tail,
        Opcode::Load,
        TypeId::V128_I8,
        &[ts_ptr.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let t_out = emit_lut_transform(func, simd16_tail, t_chunk, &consts16);
    append_store(func, simd16_tail, td_ptr, t_out, 1);
    append_term(func, simd16_tail, Opcode::Jump, &[m.exit_bb.raw()]);

    // 3. `8 <= count < 16`: pack two overlapping 8-byte chunks into ONE V128 transform!
    let c8 = append_const_int(func, check8_bb, TypeId::I64, 8);
    let exc8 = append_val(
        func,
        check8_bb,
        Opcode::Sub,
        TypeId::I64,
        &[m.count.raw(), c8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let is_8_15 = append_val(
        func,
        check8_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[exc8.raw(), c8.raw()],
        ICmpPred::Ult as u16,
        ValueFlags::NONE,
    )
    .1;
    append_term(
        func,
        check8_bb,
        Opcode::Branch,
        &[is_8_15.raw(), simd8_bb.raw(), check4_bb.raw()],
    );

    let consts8 = emit_lut_consts(func, simd8_bb, m.mode, m.lo_tbl, m.hi_tbl);
    let s8_hi_ptr = append_val(
        func,
        simd8_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.src_base.raw(), exc8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let d8_hi_ptr = append_val(
        func,
        simd8_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.dst_base.raw(), exc8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let lo8 = append_val(
        func,
        simd8_bb,
        Opcode::Load,
        TypeId::F64,
        &[m.src_base.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi8 = append_val(
        func,
        simd8_bb,
        Opcode::Load,
        TypeId::F64,
        &[s8_hi_ptr.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let z_f64v = append_const_vec16(func, simd8_bb, TypeId::V128_F64, [0; 16]);
    let v8_a = append_val(
        func,
        simd8_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F64,
        &[z_f64v.raw(), lo8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let v8_b = append_val(
        func,
        simd8_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F64,
        &[v8_a.raw(), hi8.raw()],
        1,
        ValueFlags::NONE,
    )
    .1;
    let v8_i8 = append_val(
        func,
        simd8_bb,
        Opcode::Bitcast,
        TypeId::V128_I8,
        &[v8_b.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let out8_i8 = emit_lut_transform(func, simd8_bb, v8_i8, &consts8);
    let out8_f64 = append_val(
        func,
        simd8_bb,
        Opcode::Bitcast,
        TypeId::V128_F64,
        &[out8_i8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let res8_lo = append_val(
        func,
        simd8_bb,
        Opcode::VecExtractLane,
        TypeId::F64,
        &[out8_f64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let res8_hi = append_val(
        func,
        simd8_bb,
        Opcode::VecExtractLane,
        TypeId::F64,
        &[out8_f64.raw()],
        1,
        ValueFlags::NONE,
    )
    .1;
    append_store(func, simd8_bb, m.dst_base, res8_lo, 1);
    append_store(func, simd8_bb, d8_hi_ptr, res8_hi, 1);
    append_term(func, simd8_bb, Opcode::Jump, &[m.exit_bb.raw()]);

    // 4. `4 <= count < 8`: pack two overlapping 4-byte chunks into ONE V128 transform!
    let c4 = append_const_int(func, check4_bb, TypeId::I64, 4);
    let exc4 = append_val(
        func,
        check4_bb,
        Opcode::Sub,
        TypeId::I64,
        &[m.count.raw(), c4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let is_4_7 = append_val(
        func,
        check4_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[exc4.raw(), c4.raw()],
        ICmpPred::Ult as u16,
        ValueFlags::NONE,
    )
    .1;
    append_term(
        func,
        check4_bb,
        Opcode::Branch,
        &[is_4_7.raw(), simd4_bb.raw(), m.header.raw()],
    );

    let consts4 = emit_lut_consts(func, simd4_bb, m.mode, m.lo_tbl, m.hi_tbl);
    let s4_hi_ptr = append_val(
        func,
        simd4_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.src_base.raw(), exc4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let d4_hi_ptr = append_val(
        func,
        simd4_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.dst_base.raw(), exc4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let lo4 = append_val(
        func,
        simd4_bb,
        Opcode::Load,
        TypeId::F32,
        &[m.src_base.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi4 = append_val(
        func,
        simd4_bb,
        Opcode::Load,
        TypeId::F32,
        &[s4_hi_ptr.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let z_f32v = append_const_vec16(func, simd4_bb, TypeId::V128_F32, [0; 16]);
    let v4_a = append_val(
        func,
        simd4_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F32,
        &[z_f32v.raw(), lo4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let v4_b = append_val(
        func,
        simd4_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F32,
        &[v4_a.raw(), hi4.raw()],
        1,
        ValueFlags::NONE,
    )
    .1;
    let v4_i8 = append_val(
        func,
        simd4_bb,
        Opcode::Bitcast,
        TypeId::V128_I8,
        &[v4_b.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let out4_i8 = emit_lut_transform(func, simd4_bb, v4_i8, &consts4);
    let out4_f32 = append_val(
        func,
        simd4_bb,
        Opcode::Bitcast,
        TypeId::V128_F32,
        &[out4_i8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let res4_lo = append_val(
        func,
        simd4_bb,
        Opcode::VecExtractLane,
        TypeId::F32,
        &[out4_f32.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let res4_hi = append_val(
        func,
        simd4_bb,
        Opcode::VecExtractLane,
        TypeId::F32,
        &[out4_f32.raw()],
        1,
        ValueFlags::NONE,
    )
    .1;
    append_store(func, simd4_bb, m.dst_base, res4_lo, 1);
    append_store(func, simd4_bb, d4_hi_ptr, res4_hi, 1);
    append_term(func, simd4_bb, Opcode::Jump, &[m.exit_bb.raw()]);

    // 5. Rewire `header` Phis (`outside_pred` -> `check4_bb`) and `exit_bb` Phis.
    rename_phi_pred(func, m.header, outside_pred, check4_bb);
    for &(phi_iid, inc_val) in &m.exit_phis {
        for pred in [tail_check_bb, simd16_tail, simd8_bb, simd4_bb] {
            add_phi_inc(func, phi_iid, pred, inc_val);
        }
    }
}

/// Runs exact 128-ASCII `.rodata` byte-translation LUT NEON vectorization on `func`.
pub(super) fn run_byte_lut_simd(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let Some(module) = module else {
        return false;
    };
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || !crate::passes::multiversion_post_fp::x86_can_use_v3_simd(func, cfg)
        || cfg.target.target.max_simd_width().bytes() < 16
        || func.meta.cold
        || func.blocks.len() < 3
    {
        return false;
    }

    // Cheap O(I) pre-scan: require I8 Load, I8 Store, and immutable Rodata global address.
    let mut has_i8_load = false;
    let mut has_i8_store = false;
    let mut has_rodata = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Load
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && inst.result.is_valid()
                        && func.value_type(inst.result) == Some(TypeId::I8) =>
                {
                    has_i8_load = true;
                }
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2 && func.value_type(ValueId::new(ops[1])) == Some(TypeId::I8) {
                        has_i8_store = true;
                    }
                }
                Opcode::AddrOfGlobal if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                    if let Some(&raw) = func.inst_raw_operands(&inst).first()
                        && module
                            .data_objects
                            .get(DataId::new(raw).index())
                            .is_some_and(|d| {
                                d.section == DataSection::Rodata && !d.writable && d.bytes.len() >= 256
                            })
                    {
                        has_rodata = true;
                    }
                }
                _ => {}
            }
        }
    }
    if !(has_i8_load && has_i8_store && has_rodata) {
        return false;
    }

    let mut seen_hdrs: FxHashSet<BlockId> = FxHashSet::default();
    let mut changed = false;
    for _ in 0..MAX_LUT_LOOPS_PER_FN {
        let next_match = {
            let (cfg_info, dom, loops, cold_tiers) =
                analyses.cfg_dom_loops_cold_tiers(func, Some(module));
            let mut found = None;
            for lp in &loops.loops {
                if seen_hdrs.contains(&lp.header)
                    || func.blocks[lp.header.index()].cold
                    || cold_tiers.tier(lp.header) == Tier::Cold
                {
                    continue;
                }
                if let Some(m) = match_byte_lut_loop(func, module, cfg_info, dom, lp) {
                    found = Some(m);
                    break;
                }
            }
            found
        };
        let Some(m) = next_match else {
            break;
        };
        seen_hdrs.insert(m.header);
        apply_byte_lut_simd(func, &m);
        func.recompute_cfg();
        analyses.invalidate(crate::pipeline::PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode,
        OptLevel, TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    use crate::fuzz::diff_check_pipeline;
    use crate::passes::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn http_header_chars_table() -> Vec<u8> {
        let mut tbl = vec![0u8; 256];
        for b in 33u8..=126u8 {
            if matches!(
                b,
                b'(' | b')'
                    | b'<'
                    | b'>'
                    | b'@'
                    | b','
                    | b';'
                    | b':'
                    | b'\\'
                    | b'"'
                    | b'/'
                    | b'['
                    | b']'
                    | b'?'
                    | b'='
                    | b'{'
                    | b'}'
            ) {
                continue;
            }
            tbl[b as usize] = if b.is_ascii_uppercase() { b | 0x20 } else { b };
        }
        tbl
    }

    #[test]
    fn header_name_ascii_lut_matches_scalar_across_all_256_bytes_and_lengths() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let lut_id = mb.add_data(
            "HEADER_CHARS",
            1,
            DataSection::Rodata,
            http_header_chars_table(),
        );

        let fid = mb.declare_function(
            "translate_header_name",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (len, seed) = (b.param(0), b.param(1));
            let src_slot = b.create_slot(64, 1);
            let dst_slot = b.create_slot(64, 1);
            let [entry, fill_bb, pre, hdr, exit] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(entry);
            let src = b.addr_of_slot(src_slot);
            let dst = b.addr_of_slot(dst_slot);
            let z64 = b.const_int(TypeId::I64, 0);
            let one64 = b.const_int(TypeId::I64, 1);
            let c64 = b.const_int(TypeId::I64, 64);
            let guard = b.const_int(TypeId::I8, 0xa5);
            b.memset(dst, guard, c64, 1, false);
            b.jump(fill_bb);

            // Fill `src[0..64]` with deterministic bytes covering all 0..=255 across seeds.
            b.switch_to_block(fill_bb);
            let (fp, fi) = b.phi(TypeId::I64, &[(entry, z64)]);
            let mixed = b.add(fi, seed);
            let byte_v = b.cast(Opcode::Trunc, mixed, TypeId::I8);
            let sp = b.ptr_offset(src, fi);
            b.store(sp, byte_v, 1);
            let fi1 = b.add(fi, one64);
            b.add_phi_incoming(fp, fill_bb, fi1);
            let fmore = b.icmp(ICmpPred::Ult, fi1, c64);
            b.branch(fmore, fill_bb, pre);

            // Preheader guarding empty length -> 1-block bottom-tested LUT loop.
            b.switch_to_block(pre);
            let lut = b.addr_of_data(lut_id);
            let is_empty = b.icmp(ICmpPred::Eq, len, z64);
            b.branch(is_empty, exit, hdr);

            b.switch_to_block(hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(pre, z64)]);
            let iv1 = b.add(iv, one64);
            let s_p = b.ptr_offset(src, iv);
            let ch = b.load(s_p, TypeId::I8, 1);
            let idx = b.cast(Opcode::ZExt, ch, TypeId::I64);
            let l_p = b.ptr_offset(lut, idx);
            let mapped = b.load(l_p, TypeId::I8, 1);
            let d_p = b.ptr_offset(dst, iv);
            b.store(d_p, mapped, 1);
            b.add_phi_incoming(ip, hdr, iv1);
            let done = b.icmp(ICmpPred::Uge, iv1, len);
            b.branch(done, exit, hdr);

            // Hash all 64 bytes of `dst` (including untouched guard bytes past `len`!).
            b.switch_to_block(exit);
            let mut acc = z64;
            let mul_k = b.const_int(TypeId::I64, 131);
            for k in 0..64u128 {
                let off = b.const_int(TypeId::I64, k);
                let p = b.ptr_offset(dst, off);
                let bv = b.load(p, TypeId::I8, 1);
                let bv64 = b.cast(Opcode::ZExt, bv, TypeId::I64);
                let prev = b.mul(acc, mul_k);
                acc = b.add(prev, bv64);
            }
            b.ret(&[acc]);
        }

        let before = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SwarToSimdPass);
        let mut saw_swizzle = false;
        for seed in [0i64, 64, 128, 192] {
            for len in [0i64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64] {
                let after = diff_check_pipeline(
                    &before,
                    &pipe,
                    fid,
                    &[InterpValue::i64(len), InterpValue::i64(seed)],
                    InterpConfig::default(),
                )
                .expect("LUT NEON pass must match scalar bit-for-bit");
                verify_module(&after).expect("transformed IR must verify");
                if after
                    .defined_func(fid)
                    .unwrap()
                    .insts
                    .iter()
                    .any(|i| i.op == Opcode::VecSwizzle)
                {
                    saw_swizzle = true;
                }
            }
        }
        assert!(saw_swizzle, "expected VecSwizzle NEON LUT vectorization");
    }
}
