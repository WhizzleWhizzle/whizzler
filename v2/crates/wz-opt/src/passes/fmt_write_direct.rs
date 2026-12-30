//! Plain single-placeholder `core::fmt::write` devirtualization (`fmt_write_direct`).
//!
//! Recognizes Rust 1.101 `core::fmt::write(out_ptr, vtable_ptr, template_ptr, args_ptr)` calls
//! whose immutable `.rodata` template is `[0xC0, 0x00]` (plain `"{}"` with default
//! `FormattingOptions::new()` = `0x0000_0000_6000_0020`) and whose aligned local `Argument`
//! slot stores `(val_ptr, AddrOfGlobal(Func(fmt_fid)))`. Rewrites the call directly into
//! `fmt_fid(val_ptr, &mut Formatter::new(out, FormattingOptions::new()))`, preserving CFG/EH
//! edges without splitting blocks and exposing direct formatter calls for inlining,
//! `rodata_devirt`, and `const_ctor_fold`.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, CallData, CallTarget, ConstData, DataId, DataSection, FuncId, Function, ICmpPred,
    Inst, InstFlags, InstId, Linkage, Module, Opcode, Signature, SlotId, StackSlot, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    const_int_of, insert_const_int_before, rename_phi_pred, replace_all_uses_with,
    resolve_rodata_ptr, sign_extend_bits,
};

const PTR: TypeId = TypeId::PTR;
const WORD: TypeId = TypeId::I64;
/// Rust 1.101 `FormattingOptions::new()`: `{ flags: ' ' (0x20) | ALIGN_UNKNOWN (3<<29), width: 0, prec: 0 }`.
const DEFAULT_FMT_OPTIONS_U64: u128 = 0x0000_0000_6000_0020;
/// Bitmask of `FormattingFlags::{HAS_WIDTH (1<<27), HAS_PRECISION (1<<28)}`.
const FMT_WIDTH_OR_PREC_MASK_U32: u128 = 0x1800_0000;

enum VtSource {
    Val(ValueId),
    Data(DataId),
}

struct DevirtPlan {
    iid: InstId,
    out_p: ValueId,
    vt: VtSource,
    val_p: ValueId,
    ffid: FuncId,
}

fn strip_rust_base(name: &str) -> Option<&str> {
    let base = name.split_once(".__wz").map_or(name, |(p, _)| p);
    let clean = if let Some((prefix, rest)) = base.rsplit_once("__wzm")
        && let Some((m_digits, tail)) = rest.split_once('_')
        && !m_digits.is_empty()
        && m_digits.bytes().all(|b| b.is_ascii_digit())
        && tail.starts_with('f')
    {
        prefix
    } else {
        base
    };
    clean.strip_prefix("_R").or_else(|| clean.strip_prefix("__R"))
}

fn is_core_fmt_write(m: &Module, fid: FuncId) -> bool {
    let Some(sig) = m.func_signature(fid) else { return false };
    if sig.variadic
        || sig.sret_index().is_some()
        || sig.params != [PTR, PTR, PTR, PTR]
        || sig.returns.len() != 1
        || !matches!(sig.returns[0], TypeId::I1 | TypeId::I8)
    {
        return false;
    }
    let Some(name) = m.func_name(fid) else { return false };
    if name == "core::fmt::write" {
        return true;
    }
    strip_rust_base(name).is_some_and(|rn| rn.ends_with("4core3fmt5write"))
}

fn call_args<'a>(f: &'a Function, inst: &Inst) -> &'a [u32] {
    let raw = f.inst_raw_operands(inst);
    if inst.op == Opcode::Invoke {
        if raw.len() >= 2 { &raw[2..] } else { &[] }
    } else {
        raw
    }
}

fn slot_const_off(f: &Function, mut v: ValueId) -> Option<(SlotId, u64)> {
    let mut off = 0u64;
    for _ in 0..6 {
        let meta = f.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = f.insts.get(meta.def as usize)?;
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot => return Some((SlotId::new(*ops.first()?), off)),
            Opcode::Bitcast if !ops.is_empty() && f.value_type(v) == Some(PTR) => {
                v = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (bits, w) = const_int_of(f, ValueId::new(ops[1]))?;
                let d = u64::try_from(sign_extend_bits(bits, w)).ok()?;
                off = off.checked_add(d)?;
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

fn resolve_func_addr(f: &Function, mut v: ValueId) -> Option<FuncId> {
    for _ in 0..6 {
        let meta = f.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = f.insts.get(meta.def as usize)?;
        let ops = f.inst_raw_operands(inst);
        if matches!(inst.op, Opcode::Bitcast | Opcode::PtrToInt | Opcode::IntToPtr) && !ops.is_empty() {
            v = ValueId::new(ops[0]);
            continue;
        }
        if inst.op == Opcode::AddrOfGlobal
            && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
            && !ops.is_empty()
        {
            return Some(FuncId::new(ops[0]));
        }
        return None;
    }
    None
}

fn resolve_ptr_val(f: &Function, mut v: ValueId) -> Option<ValueId> {
    for _ in 0..4 {
        if f.value_type(v) == Some(PTR) {
            return Some(v);
        }
        let meta = f.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = f.insts.get(meta.def as usize)?;
        let ops = f.inst_raw_operands(inst);
        if matches!(inst.op, Opcode::PtrToInt | Opcode::Bitcast) && !ops.is_empty() {
            v = ValueId::new(ops[0]);
            continue;
        }
        return None;
    }
    None
}

fn unique_reachable_pred(cfg: &CfgInfo, target: BlockId) -> Option<BlockId> {
    let preds = cfg.preds(target);
    let mut found: Option<BlockId> = None;
    for &p in preds {
        if !cfg.is_reachable(p) {
            continue;
        }
        if p == target || found.is_some_and(|prev| prev != p) {
            return None;
        }
        found = Some(p);
    }
    found
}

fn collect_ptrtoint_clobbers(
    func: &Function,
    v: ValueId,
    allowed_call: Option<InstId>,
) -> Result<Vec<InstId>, String> {
    let mut stack: Vec<(ValueId, String)> = vec![(v, "p2i".to_owned())];
    let mut seen: FxHashSet<ValueId> = FxHashSet::default();
    let mut sinks: Vec<InstId> = Vec::new();
    let mut steps = 0usize;
    while let Some((cur, path)) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        steps += 1;
        if steps > 32 {
            return Err(format!("steps>32:{path}"));
        }
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let mut used = false;
                crate::passes::util::for_each_inst_value_use(func, &inst, |u| {
                    if u == cur {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                let step = format!("{path}->b{bi}:{:?}", inst.op);
                match inst.op {
                    Opcode::ICmp | Opcode::Branch => {}
                    Opcode::Call | Opcode::Invoke if allowed_call == Some(iid) => {}
                    Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Shl
                    | Opcode::LShr
                    | Opcode::AShr
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::Bitcast
                    | Opcode::IntToPtr
                    | Opcode::Phi
                    | Opcode::Select => {
                        if inst.result.is_valid() {
                            stack.push((inst.result, step));
                        }
                    }
                    Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall
                    | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset | Opcode::Store => {
                        sinks.push(iid);
                    }
                    _ => return Err(step),
                }
            }
        }
    }
    Ok(sinks)
}

/// Returns `true` if `slot`'s address never escapes (no store of the address, no call/invoke
/// other than `allowed_call`, no phi/select/escaping-ptrtoint/volatile/indirect use).
fn slot_is_local_only(func: &Function, slot: SlotId, allowed_call: Option<InstId>) -> bool {
    if func.slots.get(slot.index()).is_none_or(|s| s.scalable) {
        return false;
    }
    let mut derived: FxHashSet<ValueId> = FxHashSet::default();
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() || derived.contains(&inst.result) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                let is_der = match inst.op {
                    Opcode::AddrOfSlot => ops.first() == Some(&slot.raw()),
                    Opcode::PtrOffset | Opcode::Bitcast => {
                        !ops.is_empty() && derived.contains(&ValueId::new(ops[0]))
                    }
                    _ => false,
                };
                if is_der {
                    derived.insert(inst.result);
                    changed = true;
                }
            }
        }
    }
    if derived.is_empty() {
        return false;
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let mut hit_pos: Vec<usize> = Vec::new();
            let mut pos = 0usize;
            crate::passes::util::for_each_inst_value_use(func, &inst, |u| {
                if derived.contains(&u) {
                    hit_pos.push(pos);
                }
                pos += 1;
            });
            if hit_pos.is_empty() {
                continue;
            }
            if inst.flags.contains(InstFlags::VOLATILE) {
                return false;
            }
            let ok = match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => hit_pos == [0],
                Opcode::PtrToInt => hit_pos == [0] && collect_ptrtoint_clobbers(func, inst.result, allowed_call).is_ok_and(|s| s.is_empty()),
                Opcode::Load | Opcode::Store => hit_pos == [0],
                Opcode::Memcpy => hit_pos.iter().all(|&p| p == 0 || p == 1),
                Opcode::Call | Opcode::Invoke => allowed_call == Some(iid),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

fn resolve_local_slot_load(
    func: &Function,
    cfg: &CfgInfo,
    load_iid: InstId,
    slot: SlotId,
    want_off: u64,
) -> Option<ValueId> {
    if !slot_is_local_only(func, slot, None) {
        return None;
    }
    let mut bb = func.inst_links[load_iid.index()].block;
    let mut cur = func.inst_links[load_iid.index()].prev;
    for _ in 0..4 {
        while cur.is_valid() {
            let pi = func.insts[cur.index()];
            cur = func.inst_links[cur.index()].prev;
            match pi.op {
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if func.inst_raw_operands(&pi).first() == Some(&slot.raw()) {
                        return None;
                    }
                }
                Opcode::Store => {
                    let ops = func.inst_raw_operands(&pi);
                    if ops.len() >= 2
                        && let Some((sl, off)) = slot_const_off(func, ValueId::new(ops[0]))
                        && sl == slot
                    {
                        if off == want_off {
                            return Some(ValueId::new(ops[1]));
                        }
                        if off + 8 > want_off && off < want_off + 8 {
                            return None;
                        }
                    }
                }
                Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                    let ops = func.inst_raw_operands(&pi);
                    if !ops.is_empty()
                        && let Some((sl, _)) = slot_const_off(func, ValueId::new(ops[0]))
                        && sl == slot
                    {
                        return None;
                    }
                }
                _ => {}
            }
        }
        let pred = unique_reachable_pred(cfg, bb)?;
        bb = pred;
        cur = func.blocks[bb.index()].last_inst;
    }
    None
}

fn dominates_inst(func: &Function, dom: &DomTree, a: InstId, b: InstId) -> bool {
    let ba = func.inst_links[a.index()].block;
    let bb = func.inst_links[b.index()].block;
    if ba == bb {
        let mut cur = func.inst_links[a.index()].next;
        while cur.is_valid() {
            if cur == b {
                return true;
            }
            cur = func.inst_links[cur.index()].next;
        }
        return false;
    }
    dom.strictly_dominates(ba, bb)
}

fn dom_store_pair(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    call_iid: InstId,
    slot: SlotId,
    arg_off: u64,
) -> Result<(ValueId, FuncId), String> {
    // Only apply when `slot` is never captured into memory/escaped except direct calls,
    // and collect all stores/clobbers to `slot`.
    let mut derived: FxHashSet<ValueId> = FxHashSet::default();
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() || derived.contains(&inst.result) { continue; }
                let ops = func.inst_raw_operands(&inst);
                let hit = match inst.op {
                    Opcode::AddrOfSlot => ops.first() == Some(&slot.raw()),
                    Opcode::PtrOffset | Opcode::Bitcast => !ops.is_empty() && derived.contains(&ValueId::new(ops[0])),
                    _ => false,
                };
                if hit {
                    derived.insert(inst.result);
                    changed = true;
                }
            }
        }
    }
    let mut s0: Option<(InstId, ValueId)> = None;
    let mut s8: Option<(InstId, FuncId)> = None;
    let mut clobbers: Vec<InstId> = Vec::new();
    let mut p2i_escaped = false;
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            if iid == call_iid { continue; }
            let inst = func.insts[iid.index()];
            let mut hit_pos = Vec::new();
            let mut pos = 0usize;
            crate::passes::util::for_each_inst_value_use(func, &inst, |u| {
                if derived.contains(&u) { hit_pos.push(pos); }
                pos += 1;
            });
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && func.inst_raw_operands(&inst).first() == Some(&slot.raw())
            {
                clobbers.push(iid);
                continue;
            }
            if hit_pos.is_empty() { continue; }
            if inst.flags.contains(InstFlags::VOLATILE) { return Err("dom_volatile".to_owned()); }
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::Load if hit_pos == [0] => {}
                Opcode::PtrToInt if hit_pos == [0] => {
                    match collect_ptrtoint_clobbers(func, inst.result, Some(call_iid)) {
                        Ok(sinks) => {
                            if !sinks.is_empty() {
                                p2i_escaped = true;
                                clobbers.extend(sinks);
                            }
                        }
                        Err(why) => return Err(format!("dom_p2i({why})")),
                    }
                }
                Opcode::Store if hit_pos == [0] => {
                    let ops = func.inst_raw_operands(&inst);
                    let Some((sl, off)) = slot_const_off(func, ValueId::new(ops[0])) else { return Err("dom_store_ptr".to_owned()) };
                    if sl != slot { continue; }
                    if off == arg_off && dominates_inst(func, dom, iid, call_iid) {
                        if let Some(p) = resolve_ptr_val(func, ValueId::new(ops[1])) {
                            if s0.is_none_or(|(prev, _)| dominates_inst(func, dom, prev, iid)) {
                                s0 = Some((iid, p));
                            }
                            continue;
                        }
                    } else if off == arg_off + 8
                        && dominates_inst(func, dom, iid, call_iid)
                        && let Some(fid) = resolve_func_addr(func, ValueId::new(ops[1]))
                    {
                        if s8.is_none_or(|(prev, _)| dominates_inst(func, dom, prev, iid)) {
                            s8 = Some((iid, fid));
                        }
                        continue;
                    }
                    if off + 8 > arg_off && off < arg_off + 16 {
                        clobbers.push(iid);
                    }
                }
                Opcode::Call | Opcode::Invoke | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                    clobbers.push(iid);
                }
                Opcode::PtrToInt => return Err("dom_ptrtoint_pos".to_owned()),
                _ => return Err(format!("dom_other({:?})", inst.op)),
            }
        }
    }
    let Some((s0_iid, vp)) = s0 else { return Err("dom_no_s0".to_owned()) };
    let Some((s8_iid, ffid)) = s8 else { return Err("dom_no_s8".to_owned()) };
    let call_bb = func.inst_links[call_iid.index()].block;
    let inst_may_clobber = |iid: InstId| -> bool {
        if iid == s0_iid || iid == s8_iid {
            return false;
        }
        if clobbers.contains(&iid) {
            return true;
        }
        if !p2i_escaped {
            return false;
        }
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall
            | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::Memcpy | Opcode::Memmove
            | Opcode::Memset => true,
            Opcode::Store => {
                let ops = func.inst_raw_operands(&inst);
                ops.first()
                    .and_then(|&r| slot_const_off(func, ValueId::new(r)))
                    .is_none_or(|(s, _)| s == slot)
            }
            _ => false,
        }
    };
    let no_clobber_between = |src_iid: InstId| -> bool {
        let src_bb = func.inst_links[src_iid.index()].block;
        // Reverse BFS from `call_bb` to `src_bb` checking no clobber lies strictly between.
        let mut work = Vec::new();
        let mut seen = FxHashSet::default();
        // Check instructions in `call_bb` before `call_iid` (stopping at `src_iid` if same block).
        let mut cur = func.inst_links[call_iid.index()].prev;
        while cur.is_valid() {
            if cur == src_iid { return true; }
            if inst_may_clobber(cur) { return false; }
            cur = func.inst_links[cur.index()].prev;
        }
        if src_bb == call_bb { return false; }
        for &p in cfg.preds(call_bb) {
            if cfg.is_reachable(p) && seen.insert(p) { work.push(p); }
        }
        while let Some(b) = work.pop() {
            let mut c = func.blocks[b.index()].last_inst;
            let mut reached_src = false;
            while c.is_valid() {
                if c == src_iid { reached_src = true; break; }
                if inst_may_clobber(c) { return false; }
                c = func.inst_links[c.index()].prev;
            }
            if !reached_src {
                for &p in cfg.preds(b) {
                    if cfg.is_reachable(p) && seen.insert(p) { work.push(p); }
                }
            }
        }
        true
    };
    if no_clobber_between(s0_iid) && no_clobber_between(s8_iid) {
        Ok((vp, ffid))
    } else {
        Err("dom_clobbered".to_owned())
    }
}

fn trace_arg_slot_stores(
    func: &Function,
    call_bb: BlockId,
    call_iid: InstId,
    arg_slot: SlotId,
    arg_off: u64,
) -> Result<(ValueId, FuncId), String> {
    let cfg = CfgInfo::compute(func);
    let mut cur_slot = arg_slot;
    let mut cur_off = arg_off;
    let mut cur_local = slot_is_local_only(func, cur_slot, Some(call_iid));
    let mut val_ptr: Option<ValueId> = None;
    let mut fmt_fid: Option<FuncId> = None;
    let mut hops = 0u8;
    let mut bb = call_bb;
    let mut cur = func.inst_links[call_iid.index()].prev;

    for _ in 0..8 {
        while cur.is_valid() {
            let pi_iid = cur;
            let pi = func.insts[cur.index()];
            cur = func.inst_links[cur.index()].prev;
            match pi.op {
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if func.inst_raw_operands(&pi).first() == Some(&cur_slot.raw()) {
                        break;
                    }
                }
                Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall
                | Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    if !cur_local {
                        break;
                    }
                }
                Opcode::Memcpy => {
                    let ops = func.inst_raw_operands(&pi);
                    if ops.len() < 3 {
                        if !cur_local { break; }
                        continue;
                    }
                    if let Some((sl, off)) = slot_const_off(func, ValueId::new(ops[0])) {
                        if sl == cur_slot {
                            if off == cur_off
                                && const_int_of(func, ValueId::new(ops[2])).is_some_and(|(n, _)| n == 16)
                                && val_ptr.is_none()
                                && fmt_fid.is_none()
                                && hops < 4
                                && let Some((ssl, soff)) = slot_const_off(func, ValueId::new(ops[1]))
                                && soff % 8 == 0
                                && !func.slots[ssl.index()].scalable
                                && func.slots[ssl.index()].align >= 8
                            {
                                cur_slot = ssl;
                                cur_off = soff;
                                cur_local = slot_is_local_only(func, ssl, None);
                                hops += 1;
                                continue;
                            }
                            break;
                        }
                    } else if !cur_local {
                        break;
                    }
                }
                Opcode::Memmove | Opcode::Memset => {
                    let ops = func.inst_raw_operands(&pi);
                    let hits_cur = ops.first().and_then(|&r| slot_const_off(func, ValueId::new(r)))
                        .is_some_and(|(sl, _)| sl == cur_slot);
                    if hits_cur || !cur_local {
                        break;
                    }
                }
                Opcode::Store => {
                    let ops = func.inst_raw_operands(&pi);
                    if ops.len() < 2 {
                        if !cur_local { break; }
                        continue;
                    }
                    let Some((sl, off)) = slot_const_off(func, ValueId::new(ops[0])) else {
                        if !cur_local { break; }
                        continue;
                    };
                    if sl != cur_slot {
                        continue;
                    }
                    let mut sv = ValueId::new(ops[1]);
                    let sv_ty = func.value_type(sv);
                    if off == cur_off
                        && matches!(sv_ty, Some(TypeId::V128_I64 | TypeId::I128))
                        && val_ptr.is_none()
                        && fmt_fid.is_none()
                        && hops < 4
                        && let Some(meta) = func.value_meta(sv)
                        && !meta.flags.contains(ValueFlags::IS_PARAM)
                        && let Some(li) = func.insts.get(meta.def as usize)
                        && li.op == Opcode::Load
                        && let Some(&lp) = func.inst_raw_operands(li).first()
                        && let Some((ssl, soff)) = slot_const_off(func, ValueId::new(lp))
                        && soff % 8 == 0
                        && !func.slots[ssl.index()].scalable
                        && func.slots[ssl.index()].align >= 8
                    {
                        cur_slot = ssl;
                        cur_off = soff;
                        cur_local = slot_is_local_only(func, ssl, None);
                        hops += 1;
                        continue;
                    }
                    if let Some(meta) = func.value_meta(sv)
                        && !meta.flags.contains(ValueFlags::IS_PARAM)
                        && let Some(li) = func.insts.get(meta.def as usize)
                        && li.op == Opcode::Load
                        && let Some(&lp) = func.inst_raw_operands(li).first()
                        && let Some((lsl, loff)) = slot_const_off(func, ValueId::new(lp))
                        && let Some(orig) = resolve_local_slot_load(func, &cfg, InstId::new(meta.def), lsl, loff)
                    {
                        sv = orig;
                    }
                    if off == cur_off && val_ptr.is_none() {
                        if let Some(p) = resolve_ptr_val(func, sv) {
                            val_ptr = Some(p);
                        } else {
                            break;
                        }
                    } else if off == cur_off + 8 && fmt_fid.is_none() {
                        if let Some(fid) = resolve_func_addr(func, sv) {
                            fmt_fid = Some(fid);
                        } else {
                            break;
                        }
                    } else if off + 8 > cur_off && off < cur_off + 16 {
                        let _ = pi_iid;
                        break;
                    }
                    if let (Some(vp), Some(ffid)) = (val_ptr, fmt_fid) {
                        return Ok((vp, ffid));
                    }
                }
                _ => {}
            }
        }
        let Some(pred) = unique_reachable_pred(&cfg, bb) else {
            break;
        };
        bb = pred;
        cur = func.blocks[bb.index()].last_inst;
    }

    // Fallback: dominator-tree proof for hoisted/cross-diamond `Argument` slot stores.
    let dom = DomTree::compute(func, &cfg);
    dom_store_pair(func, &cfg, &dom, call_iid, arg_slot, arg_off)
        .map_err(|dom_why| format!("cur_local={cur_local} hops={hops} vp={} ff={} dom={dom_why}", val_ptr.is_some(), fmt_fid.is_some()))
}

fn insert_slot_addr_before(f: &mut Function, before: InstId, slot: SlotId) -> ValueId {
    let v = f.alloc_value(f.insts.len() as u32, PTR, ValueFlags::NONE);
    let (os, ol) = f.push_operands(&[slot.raw()]);
    let iid = f.insert_inst_before(
        before,
        Inst { op: Opcode::AddrOfSlot, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: v },
    );
    f.values[v.index()].def = iid.raw();
    v
}

fn insert_ptr_off_before(f: &mut Function, before: InstId, base: ValueId, off: u64) -> ValueId {
    if off == 0 {
        return base;
    }
    let off_v = insert_const_int_before(f, before, WORD, u128::from(off));
    let v = f.alloc_value(f.insts.len() as u32, PTR, ValueFlags::NONE);
    let (os, ol) = f.push_operands(&[base.raw(), off_v.raw()]);
    let iid = f.insert_inst_before(
        before,
        Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: v },
    );
    f.values[v.index()].def = iid.raw();
    v
}

fn insert_store_before(f: &mut Function, before: InstId, ptr: ValueId, val: ValueId, align: u32) {
    let (os, ol) = f.push_operands(&[ptr.raw(), val.raw(), align]);
    f.insert_inst_before(
        before,
        Inst { op: Opcode::Store, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: ValueId::INVALID },
    );
}

fn extract_write_fmt_wrapper(m: &Module, cid: FuncId) -> Option<(DataId, &Signature)> {
    let df = m.defined_func(cid)?;
    if df.blocks.len() != 1
        || df.sig.variadic
        || df.sig.sret_index().is_some()
        || df.sig.params != [PTR, PTR, PTR]
        || df.sig.returns.len() != 1
        || !matches!(df.sig.returns[0], TypeId::I1 | TypeId::I8)
    {
        return None;
    }
    let bb = BlockId::new(0);
    let (mut vt_did, mut inner_sig, mut call_res) = (None, None, None);
    for iid in df.block_insts(bb) {
        let inst = df.insts[iid.index()];
        match inst.op {
            Opcode::AddrOfGlobal | Opcode::Bitcast | Opcode::ConstInt | Opcode::PtrOffset
            | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Call | Opcode::TailCall => {
                if inner_sig.is_some() {
                    return None;
                }
                let cd = df.aux_calls.get(inst.aux as usize)?;
                if cd.funclet.is_some() || cd.fixed_arg_count.is_some() {
                    return None;
                }
                let CallTarget::Direct(inner_cid) = cd.target else { return None };
                if !is_core_fmt_write(m, inner_cid) {
                    return None;
                }
                let args = call_args(df, &inst);
                if args.len() != 4
                    || ValueId::new(args[0]) != df.params[0]
                    || ValueId::new(args[2]) != df.params[1]
                    || ValueId::new(args[3]) != df.params[2]
                {
                    return None;
                }
                let (did, ro_off) = resolve_rodata_ptr(df, ValueId::new(args[1]))?;
                if ro_off != 0 {
                    return None;
                }
                vt_did = Some(did);
                inner_sig = m.func_signature(inner_cid);
                call_res = Some((inst.op == Opcode::TailCall, inst.result));
            }
            Opcode::Return => {
                let (is_tail, res_v) = call_res?;
                if is_tail {
                    return None;
                }
                let ops = df.inst_raw_operands(&inst);
                if ops.len() != 1 || ValueId::new(ops[0]) != res_v {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let (did, sig, (is_tail, _)) = (vt_did?, inner_sig?, call_res?);
    if !is_tail && df.insts[df.blocks[0].last_inst.index()].op != Opcode::Return {
        return None;
    }
    if sig.returns != df.sig.returns || sig.calling_conv != df.sig.calling_conv {
        return None;
    }
    Some((did, sig))
}

fn insert_data_addr_before(f: &mut Function, before: InstId, did: DataId) -> ValueId {
    let v = f.alloc_value(f.insts.len() as u32, PTR, ValueFlags::NONE);
    let (os, ol) = f.push_operands(&[did.raw()]);
    let iid = f.insert_inst_before(
        before,
        Inst { op: Opcode::AddrOfGlobal, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: v },
    );
    f.values[v.index()].def = iid.raw();
    v
}

/// Fast callee predicate for `devirt_plain_fmt_write` (precomputed in `HeapOptSummary`).
pub(crate) fn is_plain_fmt_write_callee(m: &Module, fid: FuncId) -> bool {
    is_core_fmt_write(m, fid) || extract_write_fmt_wrapper(m, fid).is_some()
}

fn find_plain_fmt_write_plans(func: &Function, module: &Module) -> Vec<DevirtPlan> {
    if func.blocks.is_empty() || func.aux_calls.is_empty() || func.slots.is_empty() {
        return Vec::new();
    }
    if !func.aux_calls.iter().any(|cd| {
        cd.funclet.is_none()
            && cd.fixed_arg_count.is_none()
            && matches!(cd.target, CallTarget::Direct(cid) if is_plain_fmt_write_callee(module, cid))
    }) {
        return Vec::new();
    }
    let mut plans = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                continue;
            }
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else { continue };
            if cd.funclet.is_some() || cd.fixed_arg_count.is_some() { continue; }
            let CallTarget::Direct(cid) = cd.target else { continue };
            let args = call_args(func, &inst);
            let (csig, out_p, vt, tmpl_p, args_p) = if is_core_fmt_write(module, cid) && args.len() == 4 {
                let Some(sig) = module.func_signature(cid) else { continue };
                (
                    sig,
                    ValueId::new(args[0]),
                    VtSource::Val(ValueId::new(args[1])),
                    ValueId::new(args[2]),
                    ValueId::new(args[3]),
                )
            } else if args.len() == 3
                && let Some((vt_did, sig)) = extract_write_fmt_wrapper(module, cid)
            {
                (
                    sig,
                    ValueId::new(args[0]),
                    VtSource::Data(vt_did),
                    ValueId::new(args[1]),
                    ValueId::new(args[2]),
                )
            } else {
                continue;
            };
            let Some((did, ro_off)) = resolve_rodata_ptr(func, tmpl_p) else {
                continue;
            };
            let Some(obj) = module.data_object(did) else { continue };
            if obj.writable
                || obj.section != DataSection::Rodata
                || !obj.relocs.is_empty()
                || matches!(obj.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
                || obj.bytes.get(ro_off..ro_off + 2) != Some(&[0xC0, 0x00])
            {
                continue;
            }
            let Some((arg_slot, arg_off)) = slot_const_off(func, args_p) else {
                continue;
            };
            let sinfo = &func.slots[arg_slot.index()];
            if sinfo.scalable || sinfo.align < 8 || arg_off % 8 != 0 {
                continue;
            }
            let Ok((vp, ffid)) = trace_arg_slot_stores(func, bb, iid, arg_slot, arg_off) else {
                continue;
            };
            let Some(fsig) = module.func_signature(ffid) else { continue };
            if fsig.variadic
                || fsig.sret_index().is_some()
                || fsig.params != [PTR, PTR]
                || fsig.returns != csig.returns
                || fsig.calling_conv != csig.calling_conv
            {
                continue;
            }
            plans.push(DevirtPlan { iid, out_p, vt, val_p: vp, ffid });
        }
    }
    plans
}

fn apply_plain_fmt_write_plans(func: &mut Function, plans: Vec<DevirtPlan>) -> bool {
    if plans.is_empty() {
        return false;
    }
    let mut changed = false;
    for p in plans {
        if func.aux_calls.len() >= (u16::MAX as usize) - 1 {
            break;
        }
        let mut fmt_s = StackSlot::new(24, 8);
        fmt_s.addr_taken = true;
        let fmt_slot = func.create_slot(fmt_s);
        let fmt_addr = insert_slot_addr_before(func, p.iid, fmt_slot);
        insert_store_before(func, p.iid, fmt_addr, p.out_p, 8);
        let vt_p = match p.vt {
            VtSource::Val(v) => v,
            VtSource::Data(did) => insert_data_addr_before(func, p.iid, did),
        };
        let p8 = insert_ptr_off_before(func, p.iid, fmt_addr, 8);
        insert_store_before(func, p.iid, p8, vt_p, 8);
        let p16 = insert_ptr_off_before(func, p.iid, fmt_addr, 16);
        let opts = insert_const_int_before(func, p.iid, WORD, DEFAULT_FMT_OPTIONS_U64);
        insert_store_before(func, p.iid, p16, opts, 8);

        let caux = func.aux_calls.len() as u16;
        func.aux_calls.push(CallData {
            target: CallTarget::Direct(p.ffid),
            fixed_arg_count: None,
            funclet: None,
        });
        let inst = func.insts[p.iid.index()];
        let (os, ol) = if inst.op == Opcode::Invoke {
            let old = func.inst_raw_operands(&inst);
            func.push_operands(&[old[0], old[1], p.val_p.raw(), fmt_addr.raw()])
        } else {
            func.push_operands(&[p.val_p.raw(), fmt_addr.raw()])
        };
        func.insts[p.iid.index()].aux = caux;
        func.insts[p.iid.index()].ops_start = os;
        func.insts[p.iid.index()].ops_len = ol;
        changed = true;
    }
    changed
}

fn is_str_display_fmt(m: &Module, fid: FuncId) -> bool {
    let Some(sig) = m.func_signature(fid) else { return false };
    if sig.variadic
        || sig.sret_index().is_some()
        || sig.params != [PTR, WORD, PTR]
        || sig.returns.len() != 1
        || !matches!(sig.returns[0], TypeId::I1 | TypeId::I8)
    {
        return false;
    }
    let Some(name) = m.func_name(fid) else { return false };
    if name == "<str as core::fmt::Display>::fmt" {
        return true;
    }
    strip_rust_base(name).is_some_and(|rn| rn.contains("4core3fmte") && rn.ends_with("7Display3fmt"))
}

struct StrDisplayPlan {
    iid: InstId,
    s_ptr: ValueId,
    s_len: ValueId,
    fmt_ptr: ValueId,
    ret_ty: TypeId,
    cc: wz_target::CallingConv,
}

fn find_str_display_plans(func: &Function, module: &Module) -> Vec<StrDisplayPlan> {
    if func.blocks.is_empty() || func.aux_calls.is_empty() || func.meta.cold {
        return Vec::new();
    }
    let mut plans = Vec::new();
    for bi in 0..func.blocks.len() {
        if func.blocks[bi].cold {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Call {
                continue;
            }
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else { continue };
            if cd.funclet.is_some() || cd.fixed_arg_count.is_some() { continue; }
            let CallTarget::Direct(cid) = cd.target else { continue };
            if !is_str_display_fmt(module, cid) { continue; }
            let Some(csig) = module.func_signature(cid) else { continue };
            let args = call_args(func, &inst);
            if args.len() != 3 { continue; }
            plans.push(StrDisplayPlan {
                iid,
                s_ptr: ValueId::new(args[0]),
                s_len: ValueId::new(args[1]),
                fmt_ptr: ValueId::new(args[2]),
                ret_ty: csig.returns[0],
                cc: csig.calling_conv,
            });
            if plans.len() >= 4 {
                return plans;
            }
        }
    }
    plans
}

fn append_ci(func: &mut Function, bb: BlockId, ty: TypeId, bits: u128) -> ValueId {
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(bits));
    let v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, aux: 0, ops_start: cid, ops_len: 0, result: v },
    );
    func.values[v.index()].def = iid.raw();
    v
}

fn append_ptr_off(func: &mut Function, bb: BlockId, base: ValueId, off: u64) -> ValueId {
    if off == 0 {
        return base;
    }
    let ov = append_ci(func, bb, WORD, u128::from(off));
    let v = func.alloc_value(func.insts.len() as u32, PTR, ValueFlags::NONE);
    let (os, ol) = func.push_operands(&[base.raw(), ov.raw()]);
    let iid = func.append_inst(
        bb,
        Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: v },
    );
    func.values[v.index()].def = iid.raw();
    v
}

fn append_load(func: &mut Function, bb: BlockId, ptr: ValueId, ty: TypeId, align: u32) -> ValueId {
    let v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let (os, ol) = func.push_operands(&[ptr.raw(), align]);
    let iid = func.append_inst(
        bb,
        Inst { op: Opcode::Load, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: v },
    );
    func.values[v.index()].def = iid.raw();
    v
}

fn append_existing(func: &mut Function, bb: BlockId, iid: InstId) {
    let last = func.blocks[bb.index()].last_inst;
    func.inst_links[iid.index()].block = bb;
    func.inst_links[iid.index()].prev = last;
    func.inst_links[iid.index()].next = InstId::INVALID;
    if last.is_valid() {
        func.inst_links[last.index()].next = iid;
    } else {
        func.blocks[bb.index()].first_inst = iid;
    }
    func.blocks[bb.index()].last_inst = iid;
}

fn apply_str_display_plans(func: &mut Function, plans: Vec<StrDisplayPlan>) -> bool {
    if plans.is_empty() {
        return false;
    }
    let mut changed = false;
    for p in plans {
        if func.aux_calls.len() >= (u16::MAX as usize) - 1 {
            break;
        }
        let call_bb = func.inst_links[p.iid.index()].block;
        if !call_bb.is_valid() || func.blocks[call_bb.index()].cold {
            continue;
        }
        let orig_res = func.insts[p.iid.index()].result;
        let fast_bb = func.create_block();
        let slow_bb = func.create_block();
        func.blocks[slow_bb.index()].cold = true;
        let merge_bb = func.create_block();
        let reg = func.blocks[call_bb.index()].region;
        func.blocks[fast_bb.index()].region = reg;
        func.blocks[slow_bb.index()].region = reg;
        func.blocks[merge_bb.index()].region = reg;

        for entry in &mut func.branch_weights {
            if entry.0 == call_bb {
                entry.0 = merge_bb;
            }
        }
        let mut after = Vec::new();
        let mut cur = func.inst_links[p.iid.index()].next;
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for id in after {
            func.unlink_inst(id);
            append_existing(func, merge_bb, id);
        }
        let last = func.blocks[merge_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for s in func.terminator_succs(&term) {
                if seen.insert(s) {
                    rename_phi_pred(func, s, call_bb, merge_bb);
                }
            }
        }
        func.unlink_inst(p.iid);
        append_existing(func, slow_bb, p.iid);
        let (sjos, sjol) = func.push_operands(&[merge_bb.raw()]);
        func.append_inst(
            slow_bb,
            Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: sjos, ops_len: sjol, result: ValueId::INVALID },
        );

        // In `call_bb`: test `(flags & 0x1800_0000) == 0` -> fast path.
        let p16 = append_ptr_off(func, call_bb, p.fmt_ptr, 16);
        let flags = append_load(func, call_bb, p16, TypeId::I32, 4);
        let mask = append_ci(func, call_bb, TypeId::I32, FMT_WIDTH_OR_PREC_MASK_U32);
        let masked = func.alloc_value(func.insts.len() as u32, TypeId::I32, ValueFlags::NONE);
        let (aos, aol) = func.push_operands(&[flags.raw(), mask.raw()]);
        let aiid = func.append_inst(
            call_bb,
            Inst { op: Opcode::And, flags: InstFlags::NONE, aux: 0, ops_start: aos, ops_len: aol, result: masked },
        );
        func.values[masked.index()].def = aiid.raw();
        let z32 = append_ci(func, call_bb, TypeId::I32, 0);
        let is_plain = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
        let (cos, col) = func.push_operands(&[masked.raw(), z32.raw()]);
        let ciid = func.append_inst(
            call_bb,
            Inst { op: Opcode::ICmp, flags: InstFlags::NONE, aux: ICmpPred::Eq as u16, ops_start: cos, ops_len: col, result: is_plain },
        );
        func.values[is_plain.index()].def = ciid.raw();
        let (bos, bol) = func.push_operands(&[is_plain.raw(), fast_bb.raw(), slow_bb.raw()]);
        func.append_inst(
            call_bb,
            Inst { op: Opcode::Branch, flags: InstFlags::NONE, aux: 0, ops_start: bos, ops_len: bol, result: ValueId::INVALID },
        );
        func.set_branch_weight(call_bb, 2000, 1);

        // In `fast_bb`: `(fmt.buf.vtable.write_str)(fmt.buf.data, s_ptr, s_len)`.
        let out_ptr = append_load(func, fast_bb, p.fmt_ptr, PTR, 8);
        let p8 = append_ptr_off(func, fast_bb, p.fmt_ptr, 8);
        let vt_ptr = append_load(func, fast_bb, p8, PTR, 8);
        let ws_slot = append_ptr_off(func, fast_bb, vt_ptr, 24);
        let ws_fn = append_load(func, fast_bb, ws_slot, PTR, 8);
        let ws_sig = Signature::new(vec![PTR, PTR, WORD], vec![p.ret_ty], p.cc);
        let caux = func.aux_calls.len() as u16;
        func.aux_calls.push(CallData {
            target: CallTarget::Indirect(ws_sig),
            fixed_arg_count: None,
            funclet: None,
        });
        let fast_res = func.alloc_value(func.insts.len() as u32, p.ret_ty, ValueFlags::NONE);
        let (icos, icol) = func.push_operands(&[ws_fn.raw(), out_ptr.raw(), p.s_ptr.raw(), p.s_len.raw()]);
        let iciid = func.append_inst(
            fast_bb,
            Inst { op: Opcode::IndirectCall, flags: InstFlags::NONE, aux: caux, ops_start: icos, ops_len: icol, result: fast_res },
        );
        func.values[fast_res.index()].def = iciid.raw();
        let (fjos, fjol) = func.push_operands(&[merge_bb.raw()]);
        func.append_inst(
            fast_bb,
            Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: fjos, ops_len: fjol, result: ValueId::INVALID },
        );

        if orig_res.is_valid() {
            let merged = func.alloc_value(func.insts.len() as u32, p.ret_ty, ValueFlags::NONE);
            replace_all_uses_with(func, orig_res, merged);
            let (pos, pol) = func.push_operands(&[fast_bb.raw(), fast_res.raw(), slow_bb.raw(), orig_res.raw()]);
            let phi = Inst { op: Opcode::Phi, flags: InstFlags::NONE, aux: 0, ops_start: pos, ops_len: pol, result: merged };
            let first = func.blocks[merge_bb.index()].first_inst;
            let pid = if first.is_valid() { func.insert_inst_before(first, phi) } else { func.append_inst(merge_bb, phi) };
            func.values[merged.index()].def = pid.raw();
        }
        changed = true;
    }
    changed
}

/// Rewrites plain `"{}"` `core::fmt::write` calls in `func` directly to their target formatter.
pub(crate) fn devirt_plain_fmt_write(func: &mut Function, module: &Module) -> bool {
    let plans = find_plain_fmt_write_plans(func, module);
    apply_plain_fmt_write_plans(func, plans)
}

/// Rewrites plain `"{}"` `core::fmt::write` calls (and `<str as Display>::fmt` default-options
/// fast paths) across every defined function in `module`, returning mutated `FuncId`s.
pub fn devirt_plain_fmt_write_in_module(module: &mut Module) -> Vec<FuncId> {
    let mut all_plans: Vec<(usize, Vec<DevirtPlan>)> = Vec::new();
    let mut all_str_plans: Vec<(usize, Vec<StrDisplayPlan>)> = Vec::new();
    for fi in 0..module.functions.len() {
        let plans = find_plain_fmt_write_plans(&module.functions[fi], module);
        if !plans.is_empty() {
            all_plans.push((fi, plans));
        }
        let splans = find_str_display_plans(&module.functions[fi], module);
        if !splans.is_empty() {
            all_str_plans.push((fi, splans));
        }
    }
    let mut mutated = Vec::new();
    for (fi, plans) in all_plans {
        let fid = module.functions[fi].id;
        if apply_plain_fmt_write_plans(&mut module.functions[fi], plans) && !mutated.contains(&fid) {
            mutated.push(fid);
        }
    }
    for (fi, splans) in all_str_plans {
        let fid = module.functions[fi].id;
        if apply_str_display_plans(&mut module.functions[fi], splans) && !mutated.contains(&fid) {
            mutated.push(fid);
        }
    }
    mutated
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, Signature, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn devirtualizes_plain_placeholder_core_fmt_write() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let tmpl = mb.add_data("tmpl_plain", 1, DataSection::Rodata, vec![0xC0, 0x00]);
        let fmt_write = mb.declare_extern(
            "core::fmt::write",
            Signature::new(vec![PTR, PTR, PTR, PTR], vec![TypeId::I1], CallingConv::Rust),
        );
        let host_fmt = mb.declare_function_sig(
            "host_display_fmt",
            Signature::new(vec![PTR, PTR], vec![TypeId::I1], CallingConv::Rust),
        );
        {
            let mut b = mb.build_function(host_fmt);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let z = b.const_int(TypeId::I1, 0);
            b.ret(&[z]);
            b.finish();
        }
        let caller = mb.declare_function_sig(
            "caller",
            Signature::new(vec![PTR, PTR, PTR], vec![TypeId::I1], CallingConv::Rust),
        );
        {
            let mut b = mb.build_function(caller);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let arg_slot = b.create_slot(16, 8);
            let arg_p = b.addr_of_slot(arg_slot);
            let off8 = b.const_int(WORD, 8);
            let arg_p8 = b.ptr_offset(arg_p, off8);
            let fn_p = b.addr_of_func(host_fmt);
            b.store(arg_p, b.param(2), 8);
            b.store(arg_p8, fn_p, 8);
            let tmpl_p = b.addr_of_data(tmpl);
            let r = b
                .call(fmt_write, &[b.param(0), b.param(1), tmpl_p, arg_p], TypeId::I1, None, None)
                .unwrap();
            b.ret(&[r]);
            b.finish();
        }
        let mut m = mb.finish();
        let mutated = devirt_plain_fmt_write_in_module(&mut m);
        assert_eq!(mutated, vec![caller]);
        verify_module(&m).unwrap();
        let cf = m.defined_func(caller).unwrap();
        assert!(cf.aux_calls.iter().any(|cd| cd.target == CallTarget::Direct(host_fmt)));
    }

    #[test]
    fn devirtualizes_memcpy_and_non_slot_store_before_fmt_write() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let tmpl = mb.add_data("tmpl_plain", 1, DataSection::Rodata, vec![0xC0, 0x00]);
        let fmt_write = mb.declare_extern(
            "core::fmt::write",
            Signature::new(vec![PTR, PTR, PTR, PTR], vec![TypeId::I1], CallingConv::Rust),
        );
        let host_fmt = mb.declare_function_sig(
            "host_display_fmt",
            Signature::new(vec![PTR, PTR], vec![TypeId::I1], CallingConv::Rust),
        );
        {
            let mut b = mb.build_function(host_fmt);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let z = b.const_int(TypeId::I1, 0);
            b.ret(&[z]);
            b.finish();
        }
        let caller = mb.declare_function_sig(
            "caller",
            Signature::new(vec![PTR, PTR, PTR], vec![TypeId::I1], CallingConv::Rust),
        );
        {
            let mut b = mb.build_function(caller);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let tmp_slot = b.create_slot(16, 8);
            let arg_slot = b.create_slot(16, 8);
            let tmp_p = b.addr_of_slot(tmp_slot);
            let arg_p = b.addr_of_slot(arg_slot);
            let off8 = b.const_int(WORD, 8);
            let tmp_p8 = b.ptr_offset(tmp_p, off8);
            let fn_p = b.addr_of_func(host_fmt);
            b.store(tmp_p, b.param(2), 8);
            b.store(tmp_p8, fn_p, 8);
            let len16 = b.const_int(WORD, 16);
            b.memcpy(arg_p, tmp_p, len16, 8, false);
            // Intervening non-slot store to param 0 must not block tracing non-escaping arg_slot.
            let z64 = b.const_int(WORD, 0);
            b.store(b.param(0), z64, 8);
            let tmpl_p = b.addr_of_data(tmpl);
            let r = b
                .call(fmt_write, &[b.param(0), b.param(1), tmpl_p, arg_p], TypeId::I1, None, None)
                .unwrap();
            b.ret(&[r]);
            b.finish();
        }
        let mut m = mb.finish();
        let mutated = devirt_plain_fmt_write_in_module(&mut m);
        assert_eq!(mutated, vec![caller]);
        verify_module(&m).unwrap();
        let cf = m.defined_func(caller).unwrap();
        assert!(cf.aux_calls.iter().any(|cd| cd.target == CallTarget::Direct(host_fmt)));
    }
}
