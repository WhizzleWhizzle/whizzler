//! Remove only fills whose complete observable prefix is redefined.
use rustc_hash::FxHashSet;

use super::*;
use crate::analysis::alias_scope::alias_read_bounds::{
    Action, PrefixFact, Walk, arg, binary, def, direct, field, lookup_prefix_summary,
    num, uses, width,
};

pub(super) fn prove(
    func: &Function, module: &Module, cfg: &CfgInfo, dom: &DomTree, plan: &ConstPair16Plan,
) -> bool {
    match plan.const_count {
        Some(16) => prove_zip_scratch(func, module, cfg, dom, plan),
        Some(64) => prove_accumulated_prefix(func, module, cfg, dom, plan),
        _ => false,
    }
}

fn prove_zip_scratch(
    f: &Function, m: &Module, cfg: &CfgInfo, dom: &DomTree, p: &ConstPair16Plan,
) -> bool {
    check(f, m, cfg, dom, p, 16).is_some()
}

fn prove_accumulated_prefix(
    f: &Function, m: &Module, cfg: &CfgInfo, dom: &DomTree, p: &ConstPair16Plan,
) -> bool {
    check(f, m, cfg, dom, p, 64).is_some()
}

fn slot_roots(f: &Function, cfg: &CfgInfo, p: ValueId) -> Option<(SlotId, Vec<ValueId>)> {
    let i = def(f, p)?;
    if i.op != Opcode::AddrOfSlot {
        return None;
    }
    let raw = *f.inst_raw_operands(i).first()?;
    let slot = SlotId::new(raw);
    if f.slots.get(slot.index())?.scalable {
        return None;
    }
    let mut roots = vec![p];
    for &bb in cfg.rpo() {
        for id in f.block_insts(bb) {
            let j = &f.insts[id.index()];
            if j.op == Opcode::AddrOfSlot
                && j.result != p
                && f.inst_raw_operands(j).first() == Some(&raw)
            {
                roots.push(j.result);
            }
        }
    }
    Some((slot, roots))
}

fn private_slot(f: &Function, cfg: &CfgInfo, p: ValueId) -> Option<SlotId> {
    let (slot, roots) = slot_roots(f, cfg, p)?;
    (roots.len() == 1).then_some(slot)
}

// All recovered values must be loads from the same constructor invocation.
// No intervening alias, partial overwrite, lifetime change or field escape.
fn zip_result(
    f: &Function, cfg: &CfgInfo, id: InstId, scratch: bool, walk: &mut Walk<'_>,
) -> Option<ValueId> {
    let call = &f.insts[id.index()];
    let out = arg(f, call, 0)?;
    let slot = private_slot(f, cfg, out)?;
    if f.slots[slot.index()].size < 48 {
        return None;
    }
    let (dst, src) = (arg(f, call, 1)?, arg(f, call, 3)?);
    let (d, bytes) = binary(f, arg(f, call, 2)?, Opcode::PtrOffset)?;
    let (k, shift) = binary(f, bytes, Opcode::Shl)?;
    if d != dst || num(f, shift)? != 4 || field(f, arg(f, call, 4)?, src)? != 256 {
        return None;
    }
    let bb = f.inst_links[id.index()].block;
    let mut after = FxHashSet::default();
    for j in f.block_insts(bb).skip_while(|&j| j != id).skip(1) {
        let i = &f.insts[j.index()];
        if matches!(i.op, Opcode::LifetimeEnd | Opcode::LifetimeStart)
            && f.inst_raw_operands(i).first() == Some(&slot.raw())
        {
            break;
        }
        after.insert(j);
    }
    let mut base = None;
    for (j, positions) in uses(f, cfg, &[out])? {
        if j == id && positions == [0] {
            continue;
        }
        let i = &f.insts[j.index()];
        if !after.contains(&j) || !matches!(i.op, Opcode::Load | Opcode::Store) || width(f, i)? != 8 {
            return None;
        }
        let offset = field(f, arg(f, i, 0)?, out)?;
        if i.op == Opcode::Store {
            if offset != 48 || f.slots[slot.index()].size < 56 {
                return None;
            }
            continue;
        }
        let v = i.result;
        match (offset, f.value_type(v)?) {
            (0 | 16, TypeId::PTR) => {
                if (offset == 16) == scratch {
                    if base.replace(v).is_some() { return None; }
                    walk.copies.push((v, if scratch { src } else { dst }));
                }
            }
            (32, TypeId::I64) => walk.zeros.push(v),
            (40, TypeId::I64) => walk.copies.push((v, k)),
            _ => return None,
        }
    }
    walk.actions[id.index()] = Some(Action::Zip(if scratch { src } else { dst }, k));
    base
}

fn check(
    f: &Function, m: &Module, cfg: &CfgInfo, dom: &DomTree, p: &ConstPair16Plan, cap: u64,
) -> Option<()> {
    let is_ioslice = (p.c0 == 1 && p.c1 == 0) || (p.c0 == 0 && p.c1 == 1);
    if p.base_off != 0 || p.is_ptr_iv || !is_ioslice
        || !cfg.is_reachable(p.header)
        || cfg.preds(p.exit_bb) != [p.header] || f.insts.len() > 12_288
    {
        return None;
    }
    let body_bb = if p.is_bottom_tested {
        p.header
    } else {
        *cfg.succs(p.header).iter().find(|&&s| s != p.exit_bb)?
    };
    let allow_low4 = p.c0 == 0 && p.c1 == 1;
    check_core(f, m, cfg, dom, p.base_root, Some(body_bb), p.exit_bb, Some(p.header), &FxHashSet::default(), cap, allow_low4)
}

/// Returns `Some((vec_bytes, is_wsabuf))` when `v` is a 16B or 32B `ConstVec` repeating an
/// empty `IoSlice` (`(1, 0)` on Unix `iovec` or `(0, 1)` on Windows `WSABUF`).
fn const_vec_ioslice(f: &Function, v: ValueId) -> Option<(u8, bool)> {
    let i = def(f, v)?;
    if i.op != Opcode::ConstVec {
        return None;
    }
    let ConstData::Vec { bytes, len } = f.aux_consts.get(i.ops_start as usize)? else {
        return None;
    };
    if *len == 16 {
        let c0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let c1 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        if c0 == 1 && c1 == 0 {
            return Some((16, false));
        }
        if c0 == 0 && c1 == 1 {
            return Some((16, true));
        }
    } else if *len == 32 {
        let c0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let c1 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let c2 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let c3 = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        if c0 == 1 && c1 == 0 && c2 == 1 && c3 == 0 {
            return Some((32, false));
        }
        if c0 == 0 && c1 == 1 && c2 == 0 && c3 == 1 {
            return Some((32, true));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn check_core(
    f: &Function,
    m: &Module,
    cfg: &CfgInfo,
    dom: &DomTree,
    root: ValueId,
    skip_store_bb: Option<BlockId>,
    start_bb: BlockId,
    start_from: Option<BlockId>,
    skip_stores: &FxHashSet<InstId>,
    cap: u64,
    allow_low4: bool,
) -> Option<()> {
    if f.insts.len() > 12_288 {
        return None;
    }
    let (slot, mut roots) = slot_roots(f, cfg, root)?;
    if u64::from(f.slots[slot.index()].size) != cap * 16 {
        return None;
    }
    let scratch = cap == 16;
    let mut walk = Walk::new(f, cfg, dom, root);
    for &alias_r in &roots[1..] {
        walk.copies.push((alias_r, root));
    }
    let mut reader = None;
    let mut zip = None;
    for (id, pos) in uses(f, cfg, &roots)? {
        let i = &f.insts[id.index()];
        if i.op != Opcode::Call {
            continue;
        }
        let fid = direct(f, i)?;
        let summary = lookup_prefix_summary(m, fid)?;
        let get = |n: u16| arg(f, i, n as usize);
        match summary.fact {
            PrefixFact::Read { ptr_arg, len_arg, stride: 16, low4_at_zero }
                if !scratch && pos == [ptr_arg as usize] && roots.contains(&get(ptr_arg)?) =>
            {
                if reader.replace(id).is_some() {
                    return None;
                }
                walk.actions[id.index()] = Some(Action::Read(root, get(len_arg)?, low4_at_zero));
            }
            PrefixFact::InitReturnedPrefix { ptr_arg, capacity_arg, stride: 16, low4_at_zero }
                if !scratch && pos == [ptr_arg as usize] && i.result.is_valid() =>
            {
                walk.actions[id.index()] = Some(Action::Produce(
                    get(ptr_arg)?, get(capacity_arg)?, i.result, low4_at_zero,
                ));
            }
            PrefixFact::ZipRanges16 {
                sret: 0, dst_begin: 1, dst_end: 2, src_begin: 3, src_end: 4,
            } if pos == (if scratch { [3, 4] } else { [1, 2] }) => {
                if zip.replace(id).is_some() || (scratch && !roots.contains(&get(3)?)) {
                    return None;
                }
                let recovered = zip_result(f, cfg, id, scratch, &mut walk)?;
                if uses(f, cfg, &[recovered])?.iter().any(|(j, _)| f.insts[j.index()].op == Opcode::Call) {
                    return None;
                }
                roots.push(recovered);
            }
            _ => return None,
        }
    }
    if (scratch && zip.is_none()) || (!scratch && reader.is_none()) {
        return None;
    }
    let mut loads = 0;
    for (id, pos) in uses(f, cfg, &roots)? {
        let i = &f.insts[id.index()];
        let bb = f.inst_links[id.index()].block;
        if (Some(bb) == skip_store_bb && i.op == Opcode::Store) || skip_stores.contains(&id) {
            continue;
        }
        if !dom.dominates(start_bb, bb) {
            return None;
        }
        match i.op {
            Opcode::Call if walk.actions[id.index()].is_some() => {}
            Opcode::ICmp if !scratch && pos == [0]
                && def(f, arg(f, i, 1)?)?.op == Opcode::ConstZero =>
            {
                walk.nonnull.push(arg(f, i, 0)?);
            }
            Opcode::Load => {
                if scratch {
                    loads += 1;
                }
                walk.memory(id)?;
            }
            Opcode::Store => {
                walk.memory(id)?;
            }
            _ => return None,
        }
    }
    if scratch && loads == 0 {
        return None;
    }
    for &b in cfg.rpo() {
        for id in f.block_insts(b) {
            let i = &f.insts[id.index()];
            if matches!(i.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && f.inst_raw_operands(i).first() == Some(&slot.raw())
            {
                walk.actions[id.index()] = Some(if i.op == Opcode::LifetimeEnd {
                    Action::End
                } else {
                    Action::Reject
                });
            }
        }
    }
    let mut seen = FxHashSet::default();
    let mut work = Vec::new();
    for &bb in cfg.rpo() {
        let mut ended = false;
        for id in f.block_insts(bb) {
            match walk.actions[id.index()] {
                Some(Action::End) => ended = true,
                Some(Action::Reject) | None => {}
                _ if ended => return None,
                _ => {}
            }
        }
        if ended {
            work.extend_from_slice(cfg.succs(bb));
        }
    }
    while let Some(bb) = work.pop() {
        if Some(bb) == skip_store_bb || Some(bb) == start_from || !seen.insert(bb) {
            continue;
        }
        if f.block_insts(bb).any(|id| !matches!(walk.actions[id.index()],
            None | Some(Action::End | Action::Reject)))
        {
            return None;
        }
        work.extend_from_slice(cfg.succs(bb));
    }
    walk.check(start_bb, start_from, cap, None, allow_low4)
}

/// Phase-2 follow-up: eliminates dead `[IoSlice::new(&[]); 64]` 8x-unrolled `ConstVec(1, 0)`
/// loops and dead `[IoSlice::new(&[]); 16]` 16-store straight-line `ConstVec(1, 0)` initializers
/// that Phase 1 `FillMemsetPass` lowered before cross-partition `extern_effects` were available.
pub(super) fn eliminate_lowered_vec_inits(
    f: &mut Function,
    m: &Module,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &crate::analysis::LoopForest,
) -> bool {
    if f.insts.len() > 12_288 || f.blocks.len() < 3 {
        return false;
    }
    let mut loop_bypasses: Vec<(BlockId, BlockId, BlockId)> = Vec::new();
    for lp in &loops.loops {
        if !lp.children.is_empty() || lp.blocks.len() != 1 || lp.latches.len() != 1 {
            continue;
        }
        let header = lp.header;
        if !cfg.is_reachable(header) {
            continue;
        }
        let preds = cfg.preds(header);
        if preds.len() != 2 {
            continue;
        }
        let preheader = if preds[0] == header { preds[1] } else if preds[1] == header { preds[0] } else { continue };
        let term = &f.insts[f.blocks[header.index()].last_inst.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = f.inst_raw_operands(term);
        let exit_bb = if tops[1] == header.raw() { BlockId::new(tops[2]) } else if tops[2] == header.raw() { BlockId::new(tops[1]) } else { continue };
        if exit_bb == header || cfg.preds(exit_bb) != [header] {
            continue;
        }
        // Check that `header` ONLY stores `ConstVec(1, 0)` into a 1024B slot and has no exit phis.
        let has_exit_phi = f.block_insts(exit_bb).any(|id| f.insts[id.index()].op == Opcode::Phi);
        if has_exit_phi {
            continue;
        }
        let mut store_bytes = 0u64;
        let mut wsabuf_opt: Option<bool> = None;
        let mut root_opt: Option<ValueId> = None;
        let mut ok = true;
        for id in f.block_insts(header) {
            let inst = &f.insts[id.index()];
            match inst.op {
                Opcode::Store => {
                    let Some(p) = arg(f, inst, 0) else { ok = false; break; };
                    let Some(v) = arg(f, inst, 1) else { ok = false; break; };
                    let Some((vbytes, is_wsabuf)) = (!inst.flags.contains(InstFlags::VOLATILE))
                        .then(|| const_vec_ioslice(f, v))
                        .flatten()
                    else {
                        ok = false; break;
                    };
                    if wsabuf_opt.is_some_and(|w| w != is_wsabuf) {
                        ok = false; break;
                    }
                    wsabuf_opt = Some(is_wsabuf);
                    // Peel PtrOffsets, Bitcasts, and LSR pointer induction Phis back to AddrOfSlot.
                    let mut cur = p;
                    for _ in 0..8 {
                        let Some(d) = def(f, cur) else { break };
                        match d.op {
                            Opcode::AddrOfSlot => break,
                            Opcode::PtrOffset | Opcode::Bitcast => {
                                let Some(base) = arg(f, d, 0) else { break };
                                cur = base;
                            }
                            Opcode::Phi if f.inst_links[f.value_meta(cur).unwrap().def as usize].block == header => {
                                let incs = f.phi_incomings(d);
                                if incs.len() == 2 {
                                    let pre_v = incs.iter().find(|&&(b, _)| b == preheader).map(|&(_, v)| v);
                                    let lat_v = incs.iter().find(|&&(b, _)| b == header).map(|&(_, v)| v);
                                    if let (Some(pv), Some(lv)) = (pre_v, lat_v)
                                        && binary(f, lv, Opcode::PtrOffset).is_some_and(|(b, _)| b == cur)
                                    {
                                        cur = pv;
                                        continue;
                                    }
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                    if def(f, cur).is_none_or(|d| d.op != Opcode::AddrOfSlot) {
                        ok = false; break;
                    }
                    if root_opt.is_some_and(|r| r != cur) {
                        ok = false; break;
                    }
                    root_opt = Some(cur);
                    store_bytes += u64::from(vbytes);
                }
                Opcode::Phi | Opcode::PtrOffset | Opcode::Bitcast | Opcode::Add | Opcode::Sub
                | Opcode::Shl | Opcode::ICmp | Opcode::Branch | Opcode::ConstInt
                | Opcode::ConstZero | Opcode::ConstVec => {}
                _ => { ok = false; break; }
            }
        }
        if !ok || store_bytes != 128 {
            continue;
        }
        let Some(root) = root_opt else { continue };
        let allow_low4 = wsabuf_opt.unwrap_or(false);
        if check_core(f, m, cfg, dom, root, Some(header), exit_bb, Some(header), &FxHashSet::default(), 64, allow_low4).is_some() {
            loop_bypasses.push((preheader, header, exit_bb));
        }
    }

    // Also find 16-store straight-line `ConstVec(1, 0)` / `(0, 1)` initializers into a 256B slot.
    let mut dead_stores: Vec<InstId> = Vec::new();
    for &bb in cfg.rpo() {
        let mut by_root: rustc_hash::FxHashMap<ValueId, Vec<(u64, InstId, bool)>> = Default::default();
        for id in f.block_insts(bb) {
            let inst = &f.insts[id.index()];
            if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let (Some(p), Some(v)) = (arg(f, inst, 0), arg(f, inst, 1)) else { continue };
            let Some((16, is_wsabuf)) = const_vec_ioslice(f, v) else {
                continue;
            };
            let mut cur = p;
            let mut off = 0u64;
            let mut ok = true;
            for _ in 0..16 {
                let Some(d) = def(f, cur) else { ok = false; break; };
                match d.op {
                    Opcode::AddrOfSlot => break,
                    Opcode::Bitcast => {
                        let Some(base) = arg(f, d, 0) else { ok = false; break; };
                        cur = base;
                    }
                    Opcode::PtrOffset => {
                        if let Some((base, delta)) = binary(f, cur, Opcode::PtrOffset)
                            && let Some(n) = num(f, delta)
                        {
                            off = off.saturating_add(n);
                            cur = base;
                        } else {
                            ok = false; break;
                        }
                    }
                    _ => { ok = false; break; }
                }
            }
            if ok && def(f, cur).is_some_and(|d| d.op == Opcode::AddrOfSlot) {
                by_root.entry(cur).or_default().push((off, id, is_wsabuf));
            }
        }
        for (root, stores) in by_root {
            if stores.len() != 16 {
                continue;
            }
            let is_wsabuf = stores[0].2;
            if stores.iter().any(|s| s.2 != is_wsabuf) {
                continue;
            }
            let mut mask = 0u16;
            let mut set = FxHashSet::default();
            for &(off, id, _) in &stores {
                if off % 16 == 0 && off < 256 {
                    mask |= 1u16 << (off / 16);
                    set.insert(id);
                }
            }
            if mask != u16::MAX {
                continue;
            }
            // Verify all non-fill uses in `bb` happen strictly after the last fill store.
            let last_fill = stores.last().unwrap().1;
            let mut seen_last = false;
            let mut order_ok = true;
            let Some((_, roots)) = slot_roots(f, cfg, root) else { continue };
            let Some(all_uses) = uses(f, cfg, &roots) else { continue };
            let bb_use_set: FxHashSet<InstId> = all_uses.iter()
                .filter(|&&(id, _)| f.inst_links[id.index()].block == bb && !set.contains(&id))
                .map(|&(id, _)| id)
                .collect();
            for id in f.block_insts(bb) {
                if id == last_fill {
                    seen_last = true;
                } else if !seen_last && bb_use_set.contains(&id) {
                    order_ok = false;
                    break;
                }
            }
            if !order_ok {
                continue;
            }
            if check_core(f, m, cfg, dom, root, None, bb, None, &set, 16, is_wsabuf).is_some() {
                dead_stores.extend(set);
            }
        }
    }

    let mut changed = false;
    for (preheader, header, exit_bb) in loop_bypasses {
        replace_terminator_target(f, preheader, header, exit_bb);
        remove_phi_incoming(f, header, preheader);
        changed = true;
    }
    for id in dead_stores {
        f.unlink_inst(id);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{FnEffectSummary, LoopForest};
    use crate::analysis::alias_scope::{alias_read_bounds::PrefixSummary, push_scoped_extern_effects};
    use rustc_hash::FxHashMap;
    use std::sync::Arc;
    use wz_ir::{ModuleBuilder, ParamAttrs, Signature};
    use wz_target::{CallingConv, TargetSpec};

    #[derive(Clone, Copy, PartialEq)]
    enum Fault { None, Half, Overread, WrongSig, Escape, NoEnd }

    fn case(scratch: bool, fault: Fault) -> bool {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let (ptr, int, cc) = (TypeId::PTR, TypeId::I64, CallingConv::Rust);
        let mut effects = FxHashMap::default();
        let mut declare = |name: &str, sig: Signature, fact| {
            let id = mb.declare_extern(name, sig.clone());
            let mut summary = PrefixSummary { sig, fact };
            if fault == Fault::WrongSig {
                summary.sig.variadic = true;
            }
            effects.insert(name.to_owned(), FnEffectSummary {
                prefix_summary: Some(Box::new(summary)), ..Default::default()
            });
            id
        };
        let read = declare("read", Signature::new(vec![ptr, int], vec![], cc),
            PrefixFact::Read { ptr_arg: 0, len_arg: 1, stride: 16, low4_at_zero: false });
        let produce = declare("produce", Signature::new(vec![ptr, int], vec![int], cc),
            PrefixFact::InitReturnedPrefix { ptr_arg: 0, capacity_arg: 1, stride: 16, low4_at_zero: false });
        let mut attrs = vec![ParamAttrs::PLAIN; 5];
        attrs[0] = ParamAttrs::SRET;
        let zip = declare("zip", Signature::new(vec![ptr; 5], vec![], cc).with_param_attrs(attrs),
            PrefixFact::ZipRanges16 { sret: 0, dst_begin: 1, dst_end: 2, src_begin: 3, src_end: 4 });
        let _guard = push_scoped_extern_effects(Some(Arc::new(effects)));
        let id = mb.declare_function("caller", vec![], vec![], cc);
        let mut b = mb.build_function(id);
        let entry = b.create_block();
        let header = b.create_block();
        let exit = b.create_block();
        b.switch_to_block(entry);
        let n = if scratch { 16 } else { 64 };
        let slot = b.create_slot(n * 16, 8);
        b.lifetime_start(slot);
        let p = b.addr_of_slot(slot);
        let zero = b.const_int(int, 0);
        let one = b.const_int(int, 1);
        let four = b.const_int(int, 4);
        let eight = b.const_int(int, 8);
        let count = b.const_int(int, n.into());
        let dangling = b.cast(Opcode::IntToPtr, one, ptr);
        b.jump(header);
        b.switch_to_block(header);
        let (phi, iv) = b.phi(int, &[(entry, zero)]);
        let offset = b.binop(Opcode::Shl, InstFlags::NONE, iv, four);
        let dst = b.ptr_offset(p, offset);
        b.store(dst, dangling, 8);
        let high = b.ptr_offset(dst, eight);
        b.store(high, zero, 8);
        let next = b.add(iv, one);
        b.add_phi_incoming(phi, header, next);
        let more = b.icmp(ICmpPred::Ult, next, count);
        b.branch(more, header, exit);
        b.switch_to_block(exit);
        if scratch {
            let result = b.create_slot(48, 8);
            let dest = b.create_slot(16, 8);
            let out = b.addr_of_slot(result);
            let d = b.addr_of_slot(dest);
            let sixteen = b.const_int(int, 16);
            let len = b.binop(Opcode::Shl, InstFlags::NONE, one, four);
            let de = b.ptr_offset(d, len);
            let size = b.const_int(int, 256);
            let end = b.ptr_offset(p, size);
            b.store(p, dangling, 8);
            if fault != Fault::Half {
                let hi = b.ptr_offset(p, eight);
                b.store(hi, one, 8);
            }
            b.call(zip, &[out, d, de, p, end], TypeId::VOID, None, None);
            let a = b.ptr_offset(out, sixteen);
            let src = b.load(a, ptr, 8);
            let off = if fault == Fault::Overread { sixteen } else { eight };
            let addr = b.ptr_offset(src, off);
            b.load(addr, int, 8);
        } else {
            let r = b.call(produce, &[p, count], int, None, None).unwrap();
            let k = if fault == Fault::Overread { b.add(r, one) } else { r };
            b.call(read, &[p, k], TypeId::VOID, None, None);
        }
        if fault == Fault::Escape {
            let other = b.create_slot(8, 8);
            let q = b.addr_of_slot(other);
            b.store(q, p, 8);
        }
        if fault != Fault::NoEnd {
            b.lifetime_end(slot);
        }
        b.ret(&[]);
        b.finish();
        let mut m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(id).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let loops = LoopForest::compute(f, &cfg, &dom);
        let plan = plan_const_pair16_loop(f, &cfg, &dom, &loops.loops[0]).unwrap();
        let dead = prove(f, &m, &cfg, &dom, &plan);
        if dead {
            let f = m.defined_func_mut(id).unwrap();
            lower_const_pair16_loop(f, plan, true, false);
            f.recompute_cfg();
            assert!(!f.insts.iter().any(|i| i.op == Opcode::ConstVec));
        }
        dead
    }

    #[test]
    fn zip_scratch() {
        assert!(case(true, Fault::None));
    }

    #[test]
    fn cross_partition_accumulator() {
        assert!(case(false, Fault::None));
    }

    #[test]
    fn incomplete_proofs_keep_the_fill() {
        assert!(!case(true, Fault::Half));
        for scratch in [true, false] {
            for fault in [Fault::Overread, Fault::WrongSig, Fault::Escape, Fault::NoEnd] {
                assert!(!case(scratch, fault));
            }
        }
    }

    #[test]
    fn win64_wsabuf_i32_len_and_dangling_ptr_eliminates_dead_prefix_init() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("x86_64-pc-windows-msvc").unwrap());
        let (ptr, int, cc) = (TypeId::PTR, TypeId::I64, CallingConv::Rust);
        let mut effects = FxHashMap::default();
        let mut declare = |name: &str, sig: Signature, fact| {
            let id = mb.declare_extern(name, sig.clone());
            effects.insert(name.to_owned(), FnEffectSummary {
                prefix_summary: Some(Box::new(PrefixSummary { sig, fact })),
                ..Default::default()
            });
            id
        };
        let read = declare("read_wsabuf", Signature::new(vec![ptr, int], vec![], cc),
            PrefixFact::Read { ptr_arg: 0, len_arg: 1, stride: 16, low4_at_zero: true });
        let produce = declare("produce_wsabuf", Signature::new(vec![ptr, int], vec![int], cc),
            PrefixFact::InitReturnedPrefix { ptr_arg: 0, capacity_arg: 1, stride: 16, low4_at_zero: true });
        let _guard = push_scoped_extern_effects(Some(Arc::new(effects)));
        let id = mb.declare_function("caller_wsabuf", vec![], vec![], cc);
        let mut b = mb.build_function(id);
        let (entry, header, exit) = (b.create_block(), b.create_block(), b.create_block());
        b.switch_to_block(entry);
        let slot = b.create_slot(64 * 16, 8);
        b.lifetime_start(slot);
        let p = b.addr_of_slot(slot);
        let zero64 = b.const_int(int, 0);
        let zero32 = b.const_int(TypeId::I32, 0);
        let one = b.const_int(int, 1);
        let four = b.const_int(int, 4);
        let eight = b.const_int(int, 8);
        let count = b.const_int(int, 64);
        let dangling = b.cast(Opcode::IntToPtr, one, ptr);
        b.jump(header);
        b.switch_to_block(header);
        let (phi, iv) = b.phi(int, &[(entry, zero64)]);
        let offset = b.binop(Opcode::Shl, InstFlags::NONE, iv, four);
        let dst = b.ptr_offset(p, offset);
        b.store(dst, zero32, 4);
        let high = b.ptr_offset(dst, eight);
        b.store(high, dangling, 8);
        let next = b.add(iv, one);
        b.add_phi_incoming(phi, header, next);
        let more = b.icmp(ICmpPred::Ult, next, count);
        b.branch(more, header, exit);
        b.switch_to_block(exit);
        let r = b.call(produce, &[p, count], int, None, None).unwrap();
        b.call(read, &[p, r], TypeId::VOID, None, None);
        b.lifetime_end(slot);
        b.ret(&[]);
        b.finish();
        let mut m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(id).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let loops = LoopForest::compute(f, &cfg, &dom);
        let plan = plan_const_pair16_loop(f, &cfg, &dom, &loops.loops[0]).unwrap();
        assert_eq!((plan.c0, plan.c1), (0, 1));
        assert!(prove(f, &m, &cfg, &dom, &plan));
        let f = m.defined_func_mut(id).unwrap();
        lower_const_pair16_loop(f, plan, true, true);
        f.recompute_cfg();
        assert!(!f.insts.iter().any(|i| i.op == Opcode::ConstVec));
    }
}
