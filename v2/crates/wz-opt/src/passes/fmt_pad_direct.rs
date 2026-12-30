//! Direct `Display::fmt` -> `Formatter::pad` Temporary-`String` Bypass (`fmt_pad_direct`).
//!
//! Eliminates the redundant temporary `String` allocation, copy, `core::fmt::Formatter::pad`
//! call, and `___rust_dealloc` produced by Rust `Display::fmt` / `ToString::to_string` patterns
//! such as `chrono::DelayedFormat::fmt`:
//! ```text
//!   out = String::new();                          // {cap=0, ptr=1, len=0}
//!   fmt = Formatter { buf: (&mut out, <String as fmt::Write>), flags: no_width_no_prec };
//!   tmp = String::new();                          // {cap=0, ptr=1, len=0}
//!   err = write_fn(..., &mut tmp);                // sole writer of `tmp`
//!   if !err { pad_err = Formatter::pad(&mut fmt, tmp.ptr, tmp.len); }
//!   drop(tmp);
//! ```
//! When `fmt` targets `&mut out` via `<alloc::string::String as core::fmt::Write>` with no width
//! and no precision (`flags & 0x1800_0000 == 0`), `Formatter::pad` unconditionally calls
//! `String::write_str` (infallible), so redirecting `write_fn` directly to `&mut out` and folding
//! `Formatter::pad` to `Ok(())` (`0`) leaves `tmp` empty so downstream SROA/SCCP/DSE removes
//! `tmp`, `fmt`, and `tmp`'s deallocation completely.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, Inst, InstFlags, InstId, Module, Opcode, SlotId, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::{AllocatorKind, CfgInfo, DomTree, classify_callee_allocator};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, remove_phi_incoming,
    replace_all_uses_with, resolve_rodata_ptr,
};

use super::super::{
    HeapOptSummary, call_arg_slice, collect_live_insts, const_dangling_ptr_align,
    insert_slot_addr_before, slot_and_const_offset,
};
use super::{PTR, WORD, rust_name};
use super::to_string_buf::{is_bytes_drop, is_str_write_vtable};

/// Bitmask of `FormattingFlags::{HAS_WIDTH (1<<27), HAS_PRECISION (1<<28)}` in `core::fmt::Formatter`.
const FMT_WIDTH_OR_PREC_MASK: u128 = 0x1800_0000;

pub(super) fn is_formatter_pad(m: &Module, fid: FuncId) -> bool {
    let Some(sig) = m.func_signature(fid) else { return false };
    if sig.variadic
        || sig.sret_index().is_some()
        || sig.params != [PTR, PTR, WORD]
        || sig.returns.len() != 1
        || !matches!(sig.returns[0], TypeId::I1 | TypeId::I8)
    {
        return false;
    }
    let Some(name) = m.func_name(fid) else { return false };
    if name == "core::fmt::Formatter::pad" {
        return true;
    }
    let Some(rn) = rust_name(name) else { return false };
    rn.contains("4core3fmt") && rn.contains("9Formatter3pad")
}

fn is_empty_string_init_in_block(
    f: &Function,
    bb: BlockId,
    before: InstId,
    slot: SlotId,
) -> bool {
    let (mut saw_cap0, mut saw_ptr1, mut saw_len0) = (false, false, false);
    for iid in f.block_insts(bb) {
        if iid == before {
            break;
        }
        let inst = f.insts[iid.index()];
        if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        let ops = f.inst_raw_operands(&inst);
        if ops.len() < 2 {
            continue;
        }
        let Some((sl, off)) = slot_and_const_offset(f, ValueId::new(ops[0])) else {
            continue;
        };
        if sl != slot {
            continue;
        }
        let val = ValueId::new(ops[1]);
        match (off, f.value_type(val)) {
            (0, Some(WORD)) => saw_cap0 = const_int_of(f, val).is_some_and(|(b, _)| b == 0),
            (8, Some(PTR)) => saw_ptr1 = const_dangling_ptr_align(f, val) == Some(1),
            (8, Some(WORD)) => saw_ptr1 = const_int_of(f, val).is_some_and(|(b, _)| b == 1),
            (16, Some(WORD)) => saw_len0 = const_int_of(f, val).is_some_and(|(b, _)| b == 0),
            _ => return false,
        }
    }
    saw_cap0 && saw_ptr1 && saw_len0
}

fn is_slot_drop_or_dealloc_use(
    f: &Function,
    m: &Module,
    s: Option<&HeapOptSummary>,
    iid: InstId,
    slot: SlotId,
) -> bool {
    let inst = f.insts[iid.index()];
    match inst.op {
        Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::AddrOfSlot => true,
        Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
            let Some(cd) = f.aux_calls.get(inst.aux as usize) else { return false };
            let CallTarget::Direct(cid) = cd.target else { return false };
            let Some(sig) = m.func_signature(cid) else { return false };
            if is_bytes_drop(m, s, cid, 2) {
                return true;
            }
            if let Some(name) = m.func_name(cid)
                && sig.params == [PTR]
                && sig.returns.is_empty()
                && (name.contains("drop_glue") || name.contains("drop_in_place"))
                && (name.contains("5alloc6string6String")
                    || name.contains("5alloc3vec3Vech")
                    || name.contains("5alloc7raw_vec6RawVech")
                    || name.contains("5alloc7raw_vec11RawVecInner"))
            {
                return true;
            }
            if classify_callee_allocator(m, cid) == Some(AllocatorKind::Dealloc) {
                return true;
            }
            let _ = (sig, slot);
            false
        }
        _ => false,
    }
}

/// Inspects stores into `fmt_slot` before `pad_iid` in `fmt_bb`, verifying:
/// - `fmt_slot + 0` stores `AddrOfSlot(out_slot)` (`out_slot` is 24B, non-scalable)
/// - `fmt_slot + 8` stores `<alloc::string::String as core::fmt::Write>` vtable
/// - `fmt_slot + 16` stores constant flags with `(flags & 0x1800_0000) == 0` (no width/precision)
fn match_plain_string_formatter(
    f: &Function,
    m: &Module,
    fmt_bb: BlockId,
    before: InstId,
    fmt_slot: SlotId,
) -> Option<SlotId> {
    let mut out_slot: Option<SlotId> = None;
    let mut vtable_ok = false;
    let mut flags_ok = false;
    for iid in f.block_insts(fmt_bb) {
        if iid == before {
            break;
        }
        let inst = f.insts[iid.index()];
        if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        let ops = f.inst_raw_operands(&inst);
        if ops.len() < 2 {
            continue;
        }
        let Some((sl, off)) = slot_and_const_offset(f, ValueId::new(ops[0])) else {
            continue;
        };
        if sl != fmt_slot {
            continue;
        }
        let val = ValueId::new(ops[1]);
        match off {
            0 => {
                if let Some((os, 0)) = slot_and_const_offset(f, val)
                    && os != fmt_slot
                    && !f.slots[os.index()].scalable
                    && f.slots[os.index()].size == 24
                {
                    out_slot = Some(os);
                } else {
                    out_slot = None;
                }
            }
            8 => {
                vtable_ok = resolve_rodata_ptr(f, val)
                    .is_some_and(|(did, ro_off)| ro_off == 0 && is_str_write_vtable(m, did));
            }
            16 => {
                flags_ok = const_int_of(f, val).is_some_and(|(bits, w)| {
                    (w == 32 || w == 64) && (bits & FMT_WIDTH_OR_PREC_MASK) == 0
                });
            }
            off if off >= 20 => {}
            _ => return None,
        }
    }
    if vtable_ok && flags_ok { out_slot } else { None }
}

/// Checks whether a `Load` from `tmp_slot` at `off` is ONLY used by dealloc/drop/cmp-zero
/// (never escaping or feeding real data reads outside `pad_iid`).
fn is_dealloc_only_load(
    f: &Function,
    m: &Module,
    load_res: ValueId,
    off: u64,
    pad_iid: InstId,
    val_users: &FxHashMap<ValueId, Vec<InstId>>,
) -> bool {
    is_dealloc_only_val(f, m, load_res, off, pad_iid, val_users, 0)
}

fn is_dealloc_only_val(
    f: &Function,
    m: &Module,
    val: ValueId,
    off: u64,
    pad_iid: InstId,
    val_users: &FxHashMap<ValueId, Vec<InstId>>,
    depth: u8,
) -> bool {
    if depth > 2 {
        return false;
    }
    let Some(us) = val_users.get(&val) else { return true };
    for &u in us {
        if u == pad_iid && (off == 8 || off == 16) {
            continue;
        }
        let ui = f.insts[u.index()];
        match ui.op {
            Opcode::Bitcast if ui.result.is_valid() => {
                if !is_dealloc_only_val(f, m, ui.result, off, pad_iid, val_users, depth + 1) {
                    return false;
                }
            }
            Opcode::ICmp | Opcode::Branch if off == 0 => {}
            Opcode::Call | Opcode::Invoke | Opcode::TailCall if off == 0 || off == 8 => {
                let Some(cd) = f.aux_calls.get(ui.aux as usize) else { return false };
                let CallTarget::Direct(cid) = cd.target else { return false };
                if classify_callee_allocator(m, cid) != Some(AllocatorKind::Dealloc) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn find_inst_order(f: &Function, bb: BlockId, a: InstId, b: InstId) -> Option<(usize, usize)> {
    let (mut pa, mut pb) = (None, None);
    for (idx, iid) in f.block_insts(bb).enumerate() {
        if iid == a { pa = Some(idx); }
        if iid == b { pb = Some(idx); }
    }
    Some((pa?, pb?))
}

fn dominates_inst(f: &Function, dom: &DomTree, a: InstId, b: InstId) -> bool {
    let ba = f.inst_links[a.index()].block;
    let bb = f.inst_links[b.index()].block;
    if ba == bb {
        find_inst_order(f, ba, a, b).is_some_and(|(pa, pb)| pa < pb)
    } else {
        dom.dominates(ba, bb)
    }
}

/// Runs plain `core::fmt::write` devirtualization and direct `Formatter::pad` temporary-`String` bypass.
pub(super) fn run(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
) -> bool {
    let maybe_fmt_write = summary.is_none_or(|s| {
        !s.format.fmt_write_callees.is_empty()
            && func.aux_calls.iter().any(|cd| {
                cd.funclet.is_none()
                    && cd.fixed_arg_count.is_none()
                    && matches!(cd.target, CallTarget::Direct(cid) if s.format.fmt_write_callees.contains(&cid))
            })
    });
    let devirt_changed = if maybe_fmt_write {
        crate::passes::const_specialize::fmt_write_direct::devirt_plain_fmt_write(func, module)
    } else {
        false
    };
    if func.blocks.is_empty() || func.aux_calls.is_empty() || func.slots.len() < 3 {
        return devirt_changed;
    }
    let maybe_pad = summary.is_none_or(|s| {
        !s.format.pad_callees.is_empty()
            && func.aux_calls.iter().any(|cd| {
                cd.funclet.is_none()
                    && matches!(cd.target, CallTarget::Direct(cid) if s.format.pad_callees.contains(&cid))
            })
    });
    if !maybe_pad {
        return devirt_changed;
    }
    let live = collect_live_insts(func);

    // Quick scan for any `core::fmt::Formatter::pad` direct call/invoke.
    let mut pad_sites: Vec<InstId> = Vec::new();
    for &iid in &live {
        let inst = func.insts[iid.index()];
        if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
            continue;
        }
        let Some(cd) = func.aux_calls.get(inst.aux as usize) else { continue };
        if cd.funclet.is_some() { continue; }
        let CallTarget::Direct(cid) = cd.target else { continue };
        if is_formatter_pad(module, cid) {
            pad_sites.push(iid);
        }
    }
    if pad_sites.is_empty() {
        return devirt_changed;
    }

    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);

    // Build reverse value-use map once.
    let mut val_users: FxHashMap<ValueId, Vec<InstId>> = FxHashMap::default();
    let mut slot_users: Vec<Vec<InstId>> = vec![Vec::new(); func.slots.len()];
    for &iid in &live {
        let inst = func.insts[iid.index()];
        for_each_inst_value_use(func, &inst, |v| {
            val_users.entry(v).or_default().push(iid);
            if let Some((sl, _)) = slot_and_const_offset(func, v) {
                let list = &mut slot_users[sl.index()];
                if list.last().copied() != Some(iid) {
                    list.push(iid);
                }
            }
        });
    }

    struct BypassPlan {
        write_iid: InstId,
        write_arg_idx: usize,
        pad_iid: InstId,
        out_slot: SlotId,
        tmp_slot: SlotId,
    }
    let mut chosen: Option<BypassPlan> = None;

    for pad_iid in pad_sites {
        let pad_inst = func.insts[pad_iid.index()];
        let pad_args = call_arg_slice(func, &pad_inst);
        if pad_args.len() != 3 {
            continue;
        }
        let (fmt_v, ptr_v, len_v) = (
            ValueId::new(pad_args[0]),
            ValueId::new(pad_args[1]),
            ValueId::new(pad_args[2]),
        );
        let Some((fmt_slot, 0)) = slot_and_const_offset(func, fmt_v) else {
            continue;
        };
        if func.slots[fmt_slot.index()].scalable || func.slots[fmt_slot.index()].size < 24 {
            continue;
        }

        // Resolve `tmp_slot` from `ptr_v = Load(tmp_slot + 8)` and `len_v = Load(tmp_slot + 16)`.
        let resolve_load_slot = |mut v: ValueId, want_off: u64| -> Option<(SlotId, InstId)> {
            for _ in 0..4 {
                let meta = func.value_meta(v)?;
                if meta.flags.contains(ValueFlags::IS_PARAM) { return None; }
                let liid = InstId::new(meta.def);
                let li = func.insts.get(liid.index())?;
                if matches!(li.op, Opcode::Bitcast | Opcode::IntToPtr | Opcode::PtrToInt) {
                    v = ValueId::new(*func.inst_raw_operands(li).first()?);
                    continue;
                }
                if li.op != Opcode::Load || li.flags.contains(InstFlags::VOLATILE) { return None; }
                let (sl, off) = slot_and_const_offset(func, ValueId::new(*func.inst_raw_operands(li).first()?))?;
                return (off == want_off).then_some((sl, liid));
            }
            None
        };
        let Some((tmp_slot, _ptr_ld)) = resolve_load_slot(ptr_v, 8) else {
            continue;
        };
        let Some((tmp_slot2, _len_ld)) = resolve_load_slot(len_v, 16) else {
            continue;
        };
        if tmp_slot != tmp_slot2
            || tmp_slot == fmt_slot
            || func.slots[tmp_slot.index()].scalable
            || func.slots[tmp_slot.index()].size != 24
        {
            continue;
        }

        // Verify `fmt_slot` is ONLY written in its init block and ONLY passed to `pad_iid`.
        let mut fmt_init_bb: Option<BlockId> = None;
        let mut fmt_clean = true;
        for &u in &slot_users[fmt_slot.index()] {
            if u == pad_iid { continue; }
            let ui = func.insts[u.index()];
            match ui.op {
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Store => {
                    let b = func.inst_links[u.index()].block;
                    if fmt_init_bb.is_some_and(|pb| pb != b) {
                        fmt_clean = false;
                        break;
                    }
                    fmt_init_bb = Some(b);
                }
                _ => {
                    fmt_clean = false;
                    break;
                }
            }
        }
        let Some(fmt_bb) = fmt_init_bb else {
            continue;
        };
        if !fmt_clean {
            continue;
        }
        let pad_bb = func.inst_links[pad_iid.index()].block;
        if fmt_bb != pad_bb && !dom.dominates(fmt_bb, pad_bb) {
            continue;
        }
        let stop_fmt = if fmt_bb == pad_bb { pad_iid } else { func.blocks[fmt_bb.index()].last_inst };
        let Some(out_slot) = match_plain_string_formatter(func, module, fmt_bb, stop_fmt, fmt_slot) else {
            continue;
        };
        if out_slot == tmp_slot || out_slot == fmt_slot {
            continue;
        }

        // Locate the unique writer `Call`/`Invoke` passing `&mut tmp_slot` (at offset 0), and
        // verify every other use of `tmp_slot` is only empty-String init, dealloc/drop, or
        // `ptr_v`/`len_v` loads feeding `pad_iid`.
        let mut write_site: Option<(InstId, usize)> = None;
        let mut tmp_clean = true;
        let mut tmp_init_bb: Option<BlockId> = None;
        for &u in &slot_users[tmp_slot.index()] {
            let ui = func.insts[u.index()];
            match ui.op {
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Store => {
                    let b = func.inst_links[u.index()].block;
                    if tmp_init_bb.is_some_and(|pb| pb != b) {
                        tmp_clean = false;
                        break;
                    }
                    tmp_init_bb = Some(b);
                }
                Opcode::Load => {
                    let Some((_, off)) = slot_and_const_offset(func, ValueId::new(func.inst_raw_operands(&ui)[0])) else {
                        tmp_clean = false;
                        break;
                    };
                    if !is_dealloc_only_load(func, module, ui.result, off, pad_iid, &val_users) {
                        tmp_clean = false;
                        break;
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    if u == pad_iid {
                        tmp_clean = false;
                        break;
                    }
                    if is_slot_drop_or_dealloc_use(func, module, summary, u, tmp_slot) {
                        continue;
                    }
                    let args = call_arg_slice(func, &ui);
                    let mut matched_pos = None;
                    for (ai, &raw) in args.iter().enumerate() {
                        if slot_and_const_offset(func, ValueId::new(raw)) == Some((tmp_slot, 0)) {
                            if matched_pos.is_some() {
                                tmp_clean = false;
                                break;
                            }
                            matched_pos = Some(ai);
                        } else if slot_and_const_offset(func, ValueId::new(raw)).is_some_and(|(s, _)| s == tmp_slot) {
                            tmp_clean = false;
                            break;
                        }
                    }
                    if !tmp_clean || matched_pos.is_none() || write_site.is_some() {
                        tmp_clean = false;
                        break;
                    }
                    write_site = Some((u, matched_pos.unwrap()));
                }
                _ => {
                    tmp_clean = false;
                    break;
                }
            }
        }
        let (Some((write_iid, write_arg_idx)), Some(t_init_bb)) = (write_site, tmp_init_bb) else {
            continue;
        };
        if !tmp_clean || !dominates_inst(func, &dom, write_iid, pad_iid) {
            continue;
        }
        let write_bb = func.inst_links[write_iid.index()].block;
        if t_init_bb != write_bb {
            continue;
        }
        if !is_empty_string_init_in_block(func, write_bb, write_iid, tmp_slot) {
            continue;
        }

        // Verify `out_slot` is initialized as an empty `String` in `write_bb` (or a dominating
        // block), is NEVER accessed between init and `write_iid` (except storing `&out_slot`
        // into `fmt_slot + 0`), and every post-`write_iid` non-drop use is dominated by `pad_iid`.
        let mut out_init_bb: Option<BlockId> = None;
        let mut out_clean = true;
        for &u in &slot_users[out_slot.index()] {
            let ui = func.insts[u.index()];
            match ui.op {
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Store => {
                    let ops = func.inst_raw_operands(&ui);
                    // Allow storing `&out_slot` into `fmt_slot + 0`.
                    if slot_and_const_offset(func, ValueId::new(ops[0])) == Some((fmt_slot, 0)) {
                        continue;
                    }
                    if slot_and_const_offset(func, ValueId::new(ops[0])).is_some_and(|(s, _)| s == out_slot)
                        && dominates_inst(func, &dom, u, write_iid)
                    {
                        let b = func.inst_links[u.index()].block;
                        if out_init_bb.is_some_and(|pb| pb != b) {
                            out_clean = false;
                            break;
                        }
                        out_init_bb = Some(b);
                        continue;
                    }
                    if !dominates_inst(func, &dom, pad_iid, u) {
                        out_clean = false;
                        break;
                    }
                }
                _ => {
                    if is_slot_drop_or_dealloc_use(func, module, summary, u, out_slot) {
                        continue;
                    }
                    if !dominates_inst(func, &dom, pad_iid, u) {
                        out_clean = false;
                        break;
                    }
                }
            }
        }
        let Some(o_init_bb) = out_init_bb else {
            continue;
        };
        if !out_clean {
            continue;
        }
        let stop_out = if o_init_bb == write_bb { write_iid } else { func.blocks[o_init_bb.index()].last_inst };
        if !is_empty_string_init_in_block(func, o_init_bb, stop_out, out_slot) {
            continue;
        }
        // Also ensure `write_iid` does not already reference `out_slot` or `fmt_slot`.
        let wargs = call_arg_slice(func, &func.insts[write_iid.index()]);
        if wargs.iter().any(|&raw| {
            slot_and_const_offset(func, ValueId::new(raw))
                .is_some_and(|(s, _)| s == out_slot || s == fmt_slot)
        }) {
            continue;
        }

        chosen = Some(BypassPlan {
            write_iid,
            write_arg_idx,
            pad_iid,
            out_slot,
            tmp_slot,
        });
        break;
    }

    let Some(plan) = chosen else {
        return devirt_changed;
    };

    // 1. Redirect `write_iid`'s `&mut tmp_slot` argument directly to `&mut out_slot`.
    let out_addr = insert_slot_addr_before(func, plan.write_iid, plan.out_slot);
    let w_inst = func.insts[plan.write_iid.index()];
    let arg_base = (w_inst.ops_start as usize) + if w_inst.op == Opcode::Invoke { 2 } else { 0 };
    func.operand_pool[arg_base + plan.write_arg_idx] = out_addr.raw();

    // 2. Fold `pad_iid` (`Formatter::pad` with no width/precision on `String`) to `Ok(())` (`0`).
    let pad_inst = func.insts[plan.pad_iid.index()];
    let pad_bb = func.inst_links[plan.pad_iid.index()].block;
    if pad_inst.result.is_valid()
        && let Some(rty) = func.value_type(pad_inst.result)
    {
        let zero = insert_const_int_before(func, plan.pad_iid, rty, 0);
        replace_all_uses_with(func, pad_inst.result, zero);
    }
    if pad_inst.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&pad_inst);
        let normal_bb = BlockId::new(ops[0]);
        let unwind_bb = BlockId::new(ops[1]);
        remove_phi_incoming(func, unwind_bb, pad_bb);
        let (os, ol) = func.push_operands(&[normal_bb.raw()]);
        func.insts[plan.pad_iid.index()] = Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        };
    } else {
        func.unlink_inst(plan.pad_iid);
    }

    // 3. Strip `LifetimeStart`/`LifetimeEnd` on `out_slot` and `tmp_slot` so live-range extension
    //    cannot conflict with `StackColoringPass`.
    let mut dead_lt = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && let Some(&raw) = func.inst_raw_operands(&inst).first()
                && (SlotId::new(raw) == plan.out_slot || SlotId::new(raw) == plan.tmp_slot)
            {
                dead_lt.push(iid);
            }
        }
    }
    for iid in dead_lt {
        func.unlink_inst(iid);
    }
    func.recompute_cfg();
    true
}

#[cfg(test)]
mod tests {
    use crate::passes::{CfgSimplifyPass, DseAdcePass, FormatOptPass, InstCombinePass, SccpPass, SroaMem2RegPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        CallingConv, DataReloc, DataSection, ExternAction, GlobalRef, ICmpPred, InterpConfig,
        InterpStatus, InterpValue, Interpreter, Linkage, ModuleBuilder, Opcode, Signature,
        TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    const PAD_SYM: &str = "_RNvMsa_NtCsfPyaJjaLHKj_4core3fmtNtB5_9Formatter3pad";
    const WRITE_STR: &str = "_RNvXs_NtCs2W0zrHI5lMA_5alloc6stringNtB4_6StringNtNtCsfPyaJjaLHKj_4core3fmt5Write9write_str.__wzs_ti_1_deadbeef";
    const WRITE_CHAR: &str = "_RNvXs_NtCs2W0zrHI5lMA_5alloc6stringNtB4_6StringNtNtCsfPyaJjaLHKj_4core3fmt5Write10write_char.__wzs_ti_1_cafebabe";
    const WRITE_FMT: &str = "_RNvYNtNtCs2W0zrHI5lMA_5alloc6string6StringNtNtCsfPyaJjaLHKj_4core3fmt5Write9write_fmtB6_";

    #[test]
    fn bypasses_temp_string_and_formatter_pad_when_no_width_or_precision() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern("___rust_alloc", Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C));
        let dealloc = mb.declare_extern("___rust_dealloc", Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C));
        let pad = mb.declare_function(PAD_SYM, vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![TypeId::I1], CallingConv::Rust);
        {
            let mut b = mb.build_function(pad);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (fp, tp, tl) = (b.param(0), b.param(1), b.param(2));
            let (c1, c8, c16) = (b.const_int(TypeId::I64, 1), b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16));
            let out_p = b.load(fp, TypeId::PTR, 8);
            let copy = b.call(alloc, &[tl, c1], TypeId::PTR, None, None).unwrap();
            b.memcpy(copy, tp, tl, 1, false);
            b.store(out_p, tl, 8);
            let o8 = b.ptr_offset(out_p, c8);
            b.store(o8, copy, 8);
            let o16 = b.ptr_offset(out_p, c16);
            b.store(o16, tl, 8);
            let ok = b.const_int(TypeId::I1, 0);
            b.ret(&[ok]);
            b.finish();
        }
        let wstr = mb.declare_extern(WRITE_STR, Signature::new(vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![TypeId::I1], CallingConv::Rust));
        let wchar = mb.declare_extern(WRITE_CHAR, Signature::new(vec![TypeId::PTR, TypeId::I32], vec![TypeId::I1], CallingConv::Rust));
        let wfmt = mb.declare_extern(WRITE_FMT, Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![TypeId::I1], CallingConv::Rust));
        let write_to = mb.declare_function("delayed_write_to", vec![TypeId::I64, TypeId::PTR], vec![TypeId::I1], CallingConv::Rust);
        {
            let mut b = mb.build_function(write_to);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (val, sp) = (b.param(0), b.param(1));
            let (c1, c4, c8, c16) = (
                b.const_int(TypeId::I64, 1), b.const_int(TypeId::I64, 4),
                b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16),
            );
            let buf = b.call(alloc, &[c4, c1], TypeId::PTR, None, None).unwrap();
            let b0 = b.cast(Opcode::Trunc, val, TypeId::I8);
            b.store(buf, b0, 1);
            b.store(sp, c4, 8);
            let s8 = b.ptr_offset(sp, c8);
            b.store(s8, buf, 8);
            let s16 = b.ptr_offset(sp, c16);
            b.store(s16, c4, 8);
            let ok = b.const_int(TypeId::I1, 0);
            b.ret(&[ok]);
            b.finish();
        }

        let mut vtbl_bytes = vec![0u8; 48];
        vtbl_bytes[8..16].copy_from_slice(&24u64.to_le_bytes());
        vtbl_bytes[16..24].copy_from_slice(&8u64.to_le_bytes());
        let vtbl = mb.add_data("STR_FMT_VTABLE", 8, DataSection::Rodata, vtbl_bytes);

        let f = mb.declare_function("fmt_direct_test", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(f);
            let [entry, ok_w, drop_tmp, done, err_bb] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let val = b.param(0);
            let out_s = b.create_slot(24, 8);
            let fmt_s = b.create_slot(32, 8);
            let tmp_s = b.create_slot(24, 8);
            let (out_p, fmt_p, tmp_p) = (b.addr_of_slot(out_s), b.addr_of_slot(fmt_s), b.addr_of_slot(tmp_s));
            let (c0, c1, c8, c16) = (
                b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16),
            );
            let dptr = b.cast(Opcode::IntToPtr, c1, TypeId::PTR);
            // Init `out_s` = String::new()
            b.store(out_p, c0, 8);
            let out8 = b.ptr_offset(out_p, c8);
            b.store(out8, dptr, 8);
            let out16 = b.ptr_offset(out_p, c16);
            b.store(out16, c0, 8);
            // Init `fmt_s` = Formatter { buf: &out_s, vtable: STR_FMT_VTABLE, flags: 0x60000020 }
            b.store(fmt_p, out_p, 8);
            let fmt8 = b.ptr_offset(fmt_p, c8);
            let vp = b.addr_of_data(vtbl);
            b.store(fmt8, vp, 8);
            let fmt16 = b.ptr_offset(fmt_p, c16);
            let flags = b.const_int(TypeId::I32, 0x6000_0020);
            b.store(fmt16, flags, 4);
            // Init `tmp_s` = String::new()
            b.store(tmp_p, c0, 8);
            let tmp8 = b.ptr_offset(tmp_p, c8);
            b.store(tmp8, dptr, 8);
            let tmp16 = b.ptr_offset(tmp_p, c16);
            b.store(tmp16, c0, 8);
            let werr = b.call(write_to, &[val, tmp_p], TypeId::I1, None, None).unwrap();
            b.branch(werr, err_bb, ok_w);
            b.switch_to_block(ok_w);
            let tp = b.load(tmp8, TypeId::PTR, 8);
            let tl = b.load(tmp16, TypeId::I64, 8);
            let perr = b.call(pad, &[fmt_p, tp, tl], TypeId::I1, None, None).unwrap();
            let tcap = b.load(tmp_p, TypeId::I64, 8);
            let has_cap = b.icmp(ICmpPred::Ne, tcap, c0);
            b.branch(has_cap, drop_tmp, done);
            b.switch_to_block(drop_tmp);
            let tp2 = b.load(tmp8, TypeId::PTR, 8);
            b.call(dealloc, &[tp2, tcap, c1], TypeId::VOID, None, None);
            b.jump(done);
            b.switch_to_block(done);
            b.branch(perr, err_bb, done); // replaced right below
            b.switch_to_block(err_bb);
            let neg1 = b.const_int(TypeId::I64, u128::from(u64::MAX));
            b.ret(&[neg1]);
            b.finish();
        }

        let mut m = mb.finish();
        // Fix `done` terminator to return `out_s.len + first_byte`.
        {
            let df = m.defined_func_mut(f).unwrap();
            let done_bb = wz_ir::BlockId::new(3);
            let term = df.blocks[done_bb.index()].last_inst;
            df.unlink_inst(term);
            let mut b = wz_ir::FunctionBuilder::new(df);
            let ret_bb = b.create_block();
            b.switch_to_block(done_bb);
            let perr = b.func().insts.iter().find(|i| i.op == Opcode::Call && b.func().aux_calls[i.aux as usize].target == wz_ir::CallTarget::Direct(pad)).unwrap().result;
            b.branch(perr, wz_ir::BlockId::new(4), ret_bb);
            b.switch_to_block(ret_bb);
            let out_p = b.addr_of_slot(wz_ir::SlotId::new(0));
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let p_ptr = b.ptr_offset(out_p, c8);
            let l_ptr = b.ptr_offset(out_p, c16);
            let buf = b.load(p_ptr, TypeId::PTR, 8);
            let len = b.load(l_ptr, TypeId::I64, 8);
            let b0 = b.load(buf, TypeId::I8, 1);
            let b0_64 = b.cast(Opcode::ZExt, b0, TypeId::I64);
            let sum = b.add(len, b0_64);
            b.ret(&[sum]);
            b.finish();
        }
        m.data_objects[vtbl.index()].linkage = Linkage::Private;
        m.data_objects[vtbl.index()].relocs = vec![
            DataReloc::abs_ptr(24, GlobalRef::Func(wstr), 0),
            DataReloc::abs_ptr(32, GlobalRef::Func(wchar), 0),
            DataReloc::abs_ptr(40, GlobalRef::Func(wfmt), 0),
        ];
        let _ = alloc;
        verify_module(&m).unwrap();
        let before = m.clone();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(FormatOptPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        // After optimization, `Formatter::pad` and `___rust_dealloc` must be completely gone!
        let af = m.defined_func(f).unwrap();
        let live_calls: Vec<wz_ir::FuncId> = (0..af.blocks.len())
            .flat_map(|bi| af.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let i = af.insts[iid.index()];
                matches!(i.op, Opcode::Call | Opcode::Invoke)
                    .then(|| match af.aux_calls[i.aux as usize].target {
                        wz_ir::CallTarget::Direct(id) => Some(id),
                        _ => None,
                    })
                    .flatten()
            })
            .collect();
        assert!(!live_calls.contains(&pad), "Formatter::pad must be bypassed");
        assert!(!live_calls.contains(&dealloc), "temp String dealloc must be folded away");
        assert!(live_calls.contains(&write_to), "direct write_to call must remain");

        // Verify bit-identical execution on before and after (`len=4 + byte=65 => 69`).
        for mref in [&before, &m] {
            let mut interp = Interpreter::new(mref, InterpConfig::default());
            interp.register_extern("___rust_alloc", |mem, a| {
                let sz = a[0].as_u64().unwrap() as usize;
                let al = a[1].as_u64().unwrap() as u32;
                let p = mem.alloc_external(&vec![0u8; sz], al.max(1), true);
                Ok(ExternAction::Return(vec![InterpValue::Ptr(p)]))
            });
            interp.register_extern("___rust_dealloc", |_, _| Ok(ExternAction::Return(vec![])));
            let out = interp.run(f, &[InterpValue::i64(65)]).unwrap();
            assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(69)]));
        }
    }
}
