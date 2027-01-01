//! Shared, sound IR mutation and value-inspection helpers for `wz-opt` passes.

use wz_ir::{
    AsmOperandKind, BlockId, ConstData, DataId, DataSection, EhAux, Function, Inst, InstFlags,
    InstId, Linkage, Module, Opcode, TypeId, ValueFlags, ValueId,
};

/// Splits `orig_bb` right before `split_iid`, moving `split_iid..=last` into a fresh
/// `cont_bb` and updating all phi predecessor labels in `cont_bb`'s successors.
pub(crate) fn split_block_before(
    func: &mut Function,
    orig_bb: BlockId,
    split_iid: InstId,
) -> BlockId {
    let cont_bb = func.create_block();
    func.blocks[cont_bb.index()].cold = func.blocks[orig_bb.index()].cold;
    func.blocks[cont_bb.index()].region = func.blocks[orig_bb.index()].region;

    let prev_iid = func.inst_links[split_iid.index()].prev;
    let orig_last = func.blocks[orig_bb.index()].last_inst;

    if prev_iid.is_valid() {
        func.inst_links[prev_iid.index()].next = InstId::INVALID;
        func.blocks[orig_bb.index()].last_inst = prev_iid;
    } else {
        func.blocks[orig_bb.index()].first_inst = InstId::INVALID;
        func.blocks[orig_bb.index()].last_inst = InstId::INVALID;
    }

    func.inst_links[split_iid.index()].prev = InstId::INVALID;
    func.blocks[cont_bb.index()].first_inst = split_iid;
    func.blocks[cont_bb.index()].last_inst = orig_last;
    let mut cur = split_iid;
    while cur.is_valid() {
        func.inst_links[cur.index()].block = cont_bb;
        cur = func.inst_links[cur.index()].next;
    }

    // Rename `orig_bb` -> `cont_bb` in phis of all successors of `cont_bb`.
    let mut succs: Vec<BlockId> = Vec::new();
    if orig_last.is_valid() {
        let term = func.insts[orig_last.index()];
        let ops = func.inst_raw_operands(&term);
        match term.op {
            Opcode::Jump if !ops.is_empty() => succs.push(BlockId::new(ops[0])),
            Opcode::Branch if ops.len() >= 3 => {
                succs.push(BlockId::new(ops[1]));
                succs.push(BlockId::new(ops[2]));
            }
            Opcode::Invoke if ops.len() >= 2 => {
                succs.push(BlockId::new(ops[0]));
                succs.push(BlockId::new(ops[1]));
            }
            Opcode::Switch if ops.len() >= 2 => {
                succs.push(BlockId::new(ops[1]));
                if let Some(sw) = func.aux_switches.get(term.aux as usize) {
                    for &(_, b) in &sw.cases {
                        succs.push(b);
                    }
                }
            }
            _ => {}
        }
    }
    succs.sort_by_key(|b| b.raw());
    succs.dedup();
    for succ in succs {
        rename_phi_pred(func, succ, orig_bb, cont_bb);
    }
    cont_bb
}

/// Test two byte ranges for disjointness using distances in both
/// directions. Works with tagged AArch64 data pointers and does not
/// construct either (potentially overflowing) end pointer.
pub(crate) fn aarch64_ranges_disjoint(
    b: &mut wz_ir::FunctionBuilder<'_>,
    src: ValueId,
    dst: ValueId,
    src_size: ValueId,
    dst_size: ValueId,
) -> ValueId {
    let a = b.cast(Opcode::PtrToInt, src, TypeId::I64);
    let d = b.cast(Opcode::PtrToInt, dst, TypeId::I64);
    // The high byte of a data pointer can be a tag on AArch64. Comparing
    // the tag as part of the address could hide overlapping views. Reduce
    // distances modulo the untagged address space before comparing them.
    let mask = b.const_int(TypeId::I64, (1_u128 << 56) - 1);
    let da = b.sub(d, a);
    let ad = b.sub(a, d);
    let da = b.binop(Opcode::And, InstFlags::NONE, da, mask);
    let ad = b.binop(Opcode::And, InstFlags::NONE, ad, mask);
    let below = b.icmp(wz_ir::ICmpPred::Uge, da, src_size);
    let above = b.icmp(wz_ir::ICmpPred::Uge, ad, dst_size);
    b.binop(Opcode::And, InstFlags::NONE, below, above)
}

/// Invokes `f` for every [`ValueId`] operand read by `inst` (excluding `BlockId`,
/// `SlotId`, `ConstId`, `GlobalRef`, and non-value auxiliary indices) without allocating.
#[inline]
pub fn for_each_inst_value_use(func: &Function, inst: &Inst, mut f: impl FnMut(ValueId)) {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Fence
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::LandingPad => {}
        Opcode::Phi => {
            func.for_each_phi_incoming(inst, |_, v| f(v));
        }
        Opcode::Branch | Opcode::Switch => {
            if let Some(&v) = ops.first() {
                f(ValueId::new(v));
            }
        }
        Opcode::Invoke => {
            // [normal_bb, unwind_bb, (callee_ptr if indirect,) args...]
            for &w in ops.iter().skip(2) {
                f(ValueId::new(w));
            }
            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let Some(tok) = cd.funclet
            {
                f(tok);
            }
        }
        Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
            for &w in ops {
                f(ValueId::new(w));
            }
            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let Some(tok) = cd.funclet
            {
                f(tok);
            }
        }
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                parent_pad: Some(p),
                ..
            }) = func.aux_eh.get(inst.aux as usize)
            {
                f(*p);
            }
        }
        Opcode::CatchPad | Opcode::CleanupPad => {
            for &w in ops {
                f(ValueId::new(w));
            }
        }
        Opcode::CatchRet | Opcode::CleanupRet => {
            if let Some(&tok) = ops.first() {
                f(ValueId::new(tok));
            }
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                for op in &asm.operands {
                    match *op {
                        AsmOperandKind::In { value, .. }
                        | AsmOperandKind::InOut {
                            in_value: value, ..
                        }
                        | AsmOperandKind::InLateOut {
                            in_value: value, ..
                        } => f(value),
                        _ => {}
                    }
                }
            }
        }
        Opcode::Load | Opcode::AtomicLoad => {
            // [ptr, align]
            if let Some(&p) = ops.first() {
                f(ValueId::new(p));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
            // [ptr, val, align]
            for &w in ops.iter().take(2) {
                f(ValueId::new(w));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::AtomicWait
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            // [a, b, c, align]
            for &w in ops.iter().take(3) {
                f(ValueId::new(w));
            }
        }
        _ => {
            for &w in ops {
                f(ValueId::new(w));
            }
        }
    }
}

/// Returns all [`ValueId`] operands read by `inst` (excluding `BlockId`, `SlotId`,
/// `ConstId`, `GlobalRef`, and non-value auxiliary indices).
pub fn inst_value_uses(func: &Function, inst: &Inst) -> Vec<ValueId> {
    let mut out = Vec::new();
    for_each_inst_value_use(func, inst, |v| out.push(v));
    out
}

/// Counts live uses of every [`ValueId`] across all linked instructions in `func`.
pub fn value_use_counts(func: &Function) -> Vec<u32> {
    let mut counts = vec![0u32; func.values.len()];
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |v| {
                if v.is_valid() && v.index() < counts.len() {
                    counts[v.index()] = counts[v.index()].saturating_add(1);
                }
            });
        }
    }
    counts
}

/// Returns `(start, len)` in `func.operand_pool` for `inst`'s raw operands,
/// decoding the `ops_len == u16::MAX` overflow length prefix when present.
#[inline]
pub fn operand_pool_span(func: &Function, inst: &Inst) -> (usize, usize) {
    if inst.ops_len == 0 {
        return (0, 0);
    }
    let start = inst.ops_start as usize;
    if inst.ops_len == u16::MAX {
        let Some(&count) = func.operand_pool.get(start) else {
            return (0, 0);
        };
        let begin = start.saturating_add(1);
        let avail = func.operand_pool.len().saturating_sub(begin);
        (begin, (count as usize).min(avail))
    } else {
        let avail = func.operand_pool.len().saturating_sub(start);
        (start, (inst.ops_len as usize).min(avail))
    }
}

/// Replaces every operand occurrence of `old` with `new_val` inside instruction `iid`
/// (including `Phi` incomings, `Call`/`Invoke` funclet tokens, `CatchSwitch` parent pads,
/// and `InlineAsm` inputs, while preserving `BlockId`s and trailing alignment immediates).
/// Returns `true` if at least one operand site was replaced.
pub fn replace_use_in_inst(
    func: &mut Function,
    iid: InstId,
    old: ValueId,
    new_val: ValueId,
) -> bool {
    replace_use_in_inst_count(func, iid, old, new_val) > 0
}

fn replace_use_in_inst_count(
    func: &mut Function,
    iid: InstId,
    old: ValueId,
    new_val: ValueId,
) -> usize {
    if old == new_val || iid.is_invalid() || iid.index() >= func.insts.len() {
        return 0;
    }
    let old_raw = old.raw();
    let new_raw = new_val.raw();
    let inst = func.insts[iid.index()];
    let (start, len) = operand_pool_span(func, &inst);
    let mut replaced = 0usize;

    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Fence
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::LandingPad => {}
        Opcode::Phi => {
            // Pairs of [pred_bb, val_id]
            let mut i = 1;
            while i < len {
                if func.operand_pool[start + i] == old_raw {
                    func.operand_pool[start + i] = new_raw;
                    replaced += 1;
                }
                i += 2;
            }
        }
        Opcode::Branch | Opcode::Switch => {
            if len >= 1 && func.operand_pool[start] == old_raw {
                func.operand_pool[start] = new_raw;
                replaced += 1;
            }
        }
        Opcode::Invoke => {
            for i in 2..len {
                if func.operand_pool[start + i] == old_raw {
                    func.operand_pool[start + i] = new_raw;
                    replaced += 1;
                }
            }
            if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                && cd.funclet == Some(old)
            {
                cd.funclet = Some(new_val);
                replaced += 1;
            }
        }
        Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
            for i in 0..len {
                if func.operand_pool[start + i] == old_raw {
                    func.operand_pool[start + i] = new_raw;
                    replaced += 1;
                }
            }
            if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                && cd.funclet == Some(old)
            {
                cd.funclet = Some(new_val);
                replaced += 1;
            }
        }
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                func.aux_eh.get_mut(inst.aux as usize)
                && *parent_pad == Some(old)
            {
                *parent_pad = Some(new_val);
                replaced += 1;
            }
        }
        Opcode::CatchRet | Opcode::CleanupRet => {
            if len >= 1 && func.operand_pool[start] == old_raw {
                func.operand_pool[start] = new_raw;
                replaced += 1;
            }
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                for op in &mut asm.operands {
                    match op {
                        AsmOperandKind::In { value, .. }
                        | AsmOperandKind::InOut {
                            in_value: value, ..
                        }
                        | AsmOperandKind::InLateOut {
                            in_value: value, ..
                        } if *value == old => {
                            *value = new_val;
                            replaced += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
        Opcode::Load | Opcode::AtomicLoad => {
            if len >= 1 && func.operand_pool[start] == old_raw {
                func.operand_pool[start] = new_raw;
                replaced += 1;
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
            for i in 0..len.min(2) {
                if func.operand_pool[start + i] == old_raw {
                    func.operand_pool[start + i] = new_raw;
                    replaced += 1;
                }
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::AtomicWait
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for i in 0..len.min(3) {
                if func.operand_pool[start + i] == old_raw {
                    func.operand_pool[start + i] = new_raw;
                    replaced += 1;
                }
            }
        }
        _ => {
            for i in 0..len {
                if func.operand_pool[start + i] == old_raw {
                    func.operand_pool[start + i] = new_raw;
                    replaced += 1;
                }
            }
        }
    }
    replaced
}

/// Replaces every live operand occurrence of `old` with `new_val` across `func`
/// (including `Phi` incomings, `Call`/`Invoke` funclet tokens, `CatchSwitch` parent pads,
/// and `InlineAsm` inputs). Returns the number of replaced operand sites.
pub fn replace_all_uses_with(func: &mut Function, old: ValueId, new_val: ValueId) -> usize {
    if old == new_val {
        return 0;
    }
    let mut replaced = 0usize;
    let num_blocks = func.blocks.len();
    for bi in 0..num_blocks {
        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            let next = func.inst_links[cur.index()].next;
            replaced += replace_use_in_inst_count(func, cur, old, new_val);
            cur = next;
        }
    }
    replaced
}

/// Replaces every live operand occurrence mapped in `replacements` in a single `O(N)` sweep
/// (following transitive chains in `replacements`). Returns the total number of operand sites
/// rewritten.
pub fn batch_replace_uses(
    func: &mut Function,
    replacements: &rustc_hash::FxHashMap<ValueId, ValueId>,
) -> usize {
    if replacements.is_empty() {
        return 0;
    }
    // Pre-resolve transitive chains into a dense array indexed by `ValueId::index()` so hot
    // operand rewrites perform a single array lookup instead of hashing every operand.
    let mut remap_len = func.values.len();
    for &k in replacements.keys() {
        if k.is_valid() && k.index() >= remap_len {
            remap_len = k.index() + 1;
        }
    }
    let mut remap = vec![ValueId::INVALID; remap_len];
    let mut any_effective = false;
    let max_hops = replacements.len();
    for &k in replacements.keys() {
        if k.is_valid() && k.index() < remap.len() {
            if remap[k.index()].is_valid() {
                continue;
            }
            let mut v = k;
            let mut steps = 0usize;
            while steps < max_hops {
                if v.is_valid() && v.index() < remap.len() && remap[v.index()].is_valid() {
                    v = remap[v.index()];
                    break;
                }
                match replacements.get(&v) {
                    Some(&next) if next != v => {
                        v = next;
                        steps += 1;
                    }
                    _ => break,
                }
            }
            if v != k {
                remap[k.index()] = v;
                any_effective = true;
            }
        }
    }
    if !any_effective {
        return 0;
    }
    let resolve = |v: ValueId| -> ValueId {
        if v.is_valid() && v.index() < remap.len() {
            let mapped = remap[v.index()];
            if mapped.is_valid() {
                return mapped;
            }
        }
        v
    };
    let mut replaced = 0usize;
    let num_blocks = func.blocks.len();
    for bi in 0..num_blocks {
        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            let next = func.inst_links[cur.index()].next;
            let inst = func.insts[cur.index()];
            let (start, len) = operand_pool_span(func, &inst);
            match inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Fence
                | Opcode::Jump
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::LandingPad => {}
                Opcode::Phi => {
                    let mut i = 1;
                    while i < len {
                        let v = ValueId::new(func.operand_pool[start + i]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start + i] = rv.raw();
                            replaced += 1;
                        }
                        i += 2;
                    }
                }
                Opcode::Branch | Opcode::Switch | Opcode::Load | Opcode::AtomicLoad => {
                    if len >= 1 {
                        let v = ValueId::new(func.operand_pool[start]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start] = rv.raw();
                            replaced += 1;
                        }
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                    for i in 0..len.min(2) {
                        let v = ValueId::new(func.operand_pool[start + i]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start + i] = rv.raw();
                            replaced += 1;
                        }
                    }
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    for i in 0..len.min(3) {
                        let v = ValueId::new(func.operand_pool[start + i]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start + i] = rv.raw();
                            replaced += 1;
                        }
                    }
                }
                Opcode::Invoke => {
                    for i in 2..len {
                        let v = ValueId::new(func.operand_pool[start + i]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start + i] = rv.raw();
                            replaced += 1;
                        }
                    }
                    if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                        && let Some(tok) = cd.funclet
                    {
                        let rv = resolve(tok);
                        if rv != tok {
                            cd.funclet = Some(rv);
                            replaced += 1;
                        }
                    }
                }
                Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                    for i in 0..len {
                        let v = ValueId::new(func.operand_pool[start + i]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start + i] = rv.raw();
                            replaced += 1;
                        }
                    }
                    if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                        && let Some(tok) = cd.funclet
                    {
                        let rv = resolve(tok);
                        if rv != tok {
                            cd.funclet = Some(rv);
                            replaced += 1;
                        }
                    }
                }
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                        func.aux_eh.get_mut(inst.aux as usize)
                        && let Some(tok) = *parent_pad
                    {
                        let rv = resolve(tok);
                        if rv != tok {
                            *parent_pad = Some(rv);
                            replaced += 1;
                        }
                    }
                }
                Opcode::CatchRet | Opcode::CleanupRet => {
                    if len >= 1 {
                        let v = ValueId::new(func.operand_pool[start]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start] = rv.raw();
                            replaced += 1;
                        }
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                        for op in &mut asm.operands {
                            match op {
                                AsmOperandKind::In { value, .. }
                                | AsmOperandKind::InOut {
                                    in_value: value, ..
                                }
                                | AsmOperandKind::InLateOut {
                                    in_value: value, ..
                                } => {
                                    let rv = resolve(*value);
                                    if rv != *value {
                                        *value = rv;
                                        replaced += 1;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {
                    for i in 0..len {
                        let v = ValueId::new(func.operand_pool[start + i]);
                        let rv = resolve(v);
                        if rv != v {
                            func.operand_pool[start + i] = rv.raw();
                            replaced += 1;
                        }
                    }
                }
            }
            cur = next;
        }
    }
    replaced
}

/// Keeps only what both copies were promised before `kept` runs in place of `merged` as well.
pub(super) fn keep_shared_facts(func: &mut Function, kept: &[InstId], merged: &[InstId]) {
    for (&kept, &merged) in kept.iter().zip(merged) {
        if func.inst_alias_scope(kept) != func.inst_alias_scope(merged) {
            func.clear_inst_alias_scope(kept);
        }
        let (result, other) = (func.insts[kept.index()].result, func.insts[merged.index()].result);
        if !result.is_valid() || !other.is_valid() {
            continue;
        }
        if !func.values[other.index()].flags.contains(ValueFlags::NON_NULL) {
            let meta = &mut func.values[result.index()];
            meta.flags = meta.flags.without(ValueFlags::NON_NULL);
        }
        let range_of = |value| func.value_ranges.iter().find(|&&(v, _)| v == value).map(|&(_, range)| range);
        if range_of(result) != range_of(other) {
            func.value_ranges.retain(|&(v, _)| v != result);
        }
    }
}

/// Drops the alias scopes of every access through an address computed from one of `bases`, whose
/// memory a rewrite moves into another object: what the scopes promise was said of the old one.
pub(super) fn forget_alias_scopes_through(
    func: &mut Function,
    bases: impl IntoIterator<Item = ValueId>,
) {
    if !func.has_alias_scopes() {
        return;
    }
    let mut derived: rustc_hash::FxHashSet<ValueId> = bases.into_iter().collect();
    let mut accesses = Vec::new();
    loop {
        let before = derived.len();
        accesses.clear();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let mut uses_derived = false;
                for_each_inst_value_use(func, &inst, |v| uses_derived |= derived.contains(&v));
                if !uses_derived {
                    continue;
                }
                match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast | Opcode::Select | Opcode::Phi => {
                        derived.insert(inst.result);
                    }
                    _ => accesses.push(iid),
                }
            }
        }
        if derived.len() == before {
            break;
        }
    }
    for iid in accesses {
        func.clear_inst_alias_scope(iid);
    }
}

/// Unlinks `inst_id` from its basic block and removes any `value_ranges` entry for its result
/// (preserving the `wz-ir` verifier's `val_claimed` invariant on `value_ranges`).
pub fn unlink_inst_clean(func: &mut Function, inst_id: InstId) {
    let res = func.insts[inst_id.index()].result;
    func.unlink_inst(inst_id);
    if func.has_alias_scopes() {
        func.clear_inst_alias_scope(inst_id);
    }
    if res.is_valid() && !func.value_ranges.is_empty() {
        func.value_ranges.retain(|&(v, _)| v != res);
    }
}

/// Unlinks all instructions in `dead` and scrubs their results from `func.value_ranges` in a
/// single linear pass (`O(|dead| + |value_ranges|)` instead of `O(|dead| * |value_ranges|)`).
pub fn batch_unlink_insts_clean(func: &mut Function, dead: &[InstId]) {
    if dead.is_empty() {
        return;
    }
    let scrub_ranges = !func.value_ranges.is_empty();
    let scrub_scopes = func.has_alias_scopes();
    let use_dense = scrub_ranges && dead.len().saturating_mul(8) >= func.values.len();
    let mut removed_dense: Vec<bool> = if use_dense {
        vec![false; func.values.len()]
    } else {
        Vec::new()
    };
    let mut removed_set: rustc_hash::FxHashSet<ValueId> = rustc_hash::FxHashSet::default();
    let mut any_removed_val = false;

    for &inst_id in dead {
        if inst_id.is_invalid() || inst_id.index() >= func.insts.len() {
            continue;
        }
        let res = func.insts[inst_id.index()].result;
        if func.inst_links[inst_id.index()].block.is_valid() {
            func.unlink_inst(inst_id);
        }
        if scrub_scopes {
            func.clear_inst_alias_scope(inst_id);
        }
        if scrub_ranges && res.is_valid() {
            if use_dense {
                if res.index() < removed_dense.len() {
                    removed_dense[res.index()] = true;
                    any_removed_val = true;
                }
            } else {
                removed_set.insert(res);
                any_removed_val = true;
            }
        }
    }

    if any_removed_val {
        if use_dense {
            func.value_ranges.retain(|&(v, _)| {
                v.is_invalid() || v.index() >= removed_dense.len() || !removed_dense[v.index()]
            });
        } else {
            func.value_ranges.retain(|&(v, _)| !removed_set.contains(&v));
        }
    }
}

/// Returns the constant integer `(bits, bit_width)` if `v` is defined by `ConstInt` or `ConstZero`.
pub fn const_int_of(func: &Function, v: ValueId) -> Option<(u128, u8)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let bits = meta.ty.int_bits()?;
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some((0, bits)),
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Int(c)) => Some((mask_bits(*c, bits), bits)),
            _ => None,
        },
        _ => None,
    }
}

/// Masks `val` to the low `bits` bits (`1..=128`).
#[inline]
pub const fn mask_bits(val: u128, bits: u8) -> u128 {
    if bits >= 128 {
        val
    } else if bits == 0 {
        0
    } else {
        val & ((1u128 << bits) - 1)
    }
}

/// Sign-extends the low `bits` bits of `val` into an `i128`.
#[inline]
pub const fn sign_extend_bits(val: u128, bits: u8) -> i128 {
    if bits == 0 {
        0
    } else if bits >= 128 {
        val as i128
    } else {
        let shift = 128 - bits;
        ((val << shift) as i128) >> shift
    }
}

/// Inserts a new `ConstInt` (or `ConstZero` for `0`) immediately before `before` and returns its [`ValueId`].
pub fn insert_const_int_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    raw_bits: u128,
) -> ValueId {
    let bits = ty.int_bits().unwrap_or(64);
    let masked = mask_bits(raw_bits, bits);
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, ty, ValueFlags::NONE);
    let inst = if masked == 0 {
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len: 0,
            ops_start: 0,
            result: val,
        }
    } else {
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(ConstData::Int(masked));
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len: 0,
            ops_start: cidx,
            result: val,
        }
    };
    func.insert_inst_before(before, inst);
    val
}

/// Inserts a `ConstInt` at the start of `bb` (after all `Phi` nodes and EH pads) and returns its [`ValueId`].
///
/// If `bb` starts with a `CatchSwitch` terminator (where no non-`Phi` instruction may be inserted),
/// the constant is materialized at the top of the entry block `bb0` instead.
pub fn insert_const_int_at_block_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    raw_bits: u128,
) -> ValueId {
    let target_bb = if bb != BlockId::new(0) && block_starts_with_catchswitch(func, bb) {
        BlockId::new(0)
    } else {
        bb
    };
    let first_non_phi = first_non_phi_inst(func, target_bb);
    if let Some(before) = first_non_phi {
        insert_const_int_before(func, before, ty, raw_bits)
    } else {
        let bits = ty.int_bits().unwrap_or(64);
        let masked = mask_bits(raw_bits, bits);
        let next_inst_id = func.insts.len() as u32;
        let val = func.alloc_value(next_inst_id, ty, ValueFlags::NONE);
        let inst = if masked == 0 {
            Inst {
                op: Opcode::ConstZero,
                flags: InstFlags::NONE,
                aux: 0,
                ops_len: 0,
                ops_start: 0,
                result: val,
            }
        } else {
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Int(masked));
            Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                aux: 0,
                ops_len: 0,
                ops_start: cidx,
                result: val,
            }
        };
        func.append_inst(target_bb, inst);
        val
    }
}

/// Returns `true` if `bb`'s first non-`Phi` instruction is `Opcode::CatchSwitch`
/// (which is both an EH pad and a terminator, so no non-`Phi` instruction may be inserted
/// anywhere in `bb`).
pub fn block_starts_with_catchswitch(func: &Function, bb: BlockId) -> bool {
    func.block_insts(bb)
        .find(|&iid| func.insts[iid.index()].op != Opcode::Phi)
        .is_some_and(|iid| func.insts[iid.index()].op == Opcode::CatchSwitch)
}

/// Returns the first instruction in `bb` that is neither a `Phi` nor an EH pad entry
/// (`LandingPad`, `CatchPad`, `CleanupPad`, or `CatchSwitch`).
///
/// Note: for a block whose first non-`Phi` instruction is `CatchSwitch` (which is also the
/// block's terminator), this returns `None` so callers never insert before `CatchSwitch`.
/// Callers inserting into `bb` should check [`block_starts_with_catchswitch`] and hoist to a
/// dominating block (such as `bb0`) instead.
pub fn first_non_phi_inst(func: &Function, bb: BlockId) -> Option<InstId> {
    func.block_insts(bb).find(|&iid| {
        !matches!(
            func.insts[iid.index()].op,
            Opcode::Phi
                | Opcode::LandingPad
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::CatchSwitch
        )
    })
}

/// Removes all incoming edges from `pred` in every `Phi` at the top of `bb`.
pub fn remove_phi_incoming(func: &mut Function, bb: BlockId, pred: BlockId) {
    let mut cur = func.blocks[bb.index()].first_inst;
    let mut new_words = Vec::new();
    while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
        let next = func.inst_links[cur.index()].next;
        let inst = func.insts[cur.index()];
        let mut saw_pred = false;
        func.for_each_phi_incoming(&inst, |p, _| {
            if p == pred {
                saw_pred = true;
            }
        });
        if saw_pred {
            new_words.clear();
            func.for_each_phi_incoming(&inst, |p, v| {
                if p != pred {
                    new_words.push(p.raw());
                    new_words.push(v.raw());
                }
            });
            let (ops_start, ops_len) = func.push_operands(&new_words);
            func.insts[cur.index()].ops_start = ops_start;
            func.insts[cur.index()].ops_len = ops_len;
        }
        cur = next;
    }
}

/// Rewrites every incoming edge `(old_pred, v)` -> `(new_pred, v)` in all `Phi` nodes of `bb`.
pub fn rename_phi_pred(func: &mut Function, bb: BlockId, old_pred: BlockId, new_pred: BlockId) {
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
        let next = func.inst_links[cur.index()].next;
        let inst = func.insts[cur.index()];
        let (start, len) = operand_pool_span(func, &inst);
        let mut i = 0;
        while i + 1 < len {
            if func.operand_pool[start + i] == old_pred.raw() {
                func.operand_pool[start + i] = new_pred.raw();
            }
            i += 2;
        }
        cur = next;
    }
}

/// Replaces all occurrences of successor `old_target` with `new_target` in `bb`'s terminator.
pub fn replace_terminator_target(
    func: &mut Function,
    bb: BlockId,
    old_target: BlockId,
    new_target: BlockId,
) {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return;
    }
    let inst = func.insts[last.index()];
    let (start, len) = operand_pool_span(func, &inst);
    match inst.op {
        Opcode::Jump => {
            if len >= 1 && func.operand_pool[start] == old_target.raw() {
                func.operand_pool[start] = new_target.raw();
            }
        }
        Opcode::Branch => {
            for idx in 1..len.min(3) {
                if func.operand_pool[start + idx] == old_target.raw() {
                    func.operand_pool[start + idx] = new_target.raw();
                }
            }
        }
        Opcode::Switch => {
            if len >= 2 && func.operand_pool[start + 1] == old_target.raw() {
                func.operand_pool[start + 1] = new_target.raw();
            }
            if let Some(sw) = func.aux_switches.get_mut(inst.aux as usize) {
                for (_, tgt) in &mut sw.cases {
                    if *tgt == old_target {
                        *tgt = new_target;
                    }
                }
            }
        }
        Opcode::Invoke | Opcode::InlineAsmBr => {
            let count = if inst.op == Opcode::Invoke { len.min(2) } else { len };
            for word in &mut func.operand_pool[start..start + count] {
                if *word == old_target.raw() && old_target.is_valid() {
                    *word = new_target.raw();
                }
            }
        }
        Opcode::CatchRet => {
            if len >= 2 && func.operand_pool[start + 1] == old_target.raw() {
                func.operand_pool[start + 1] = new_target.raw();
            }
        }
        Opcode::CleanupRet if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) => {
            if len >= 2 && func.operand_pool[start + 1] == old_target.raw() {
                func.operand_pool[start + 1] = new_target.raw();
            }
        }
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            }) = func.aux_eh.get_mut(inst.aux as usize)
            {
                for h in handlers {
                    if *h == old_target {
                        *h = new_target;
                    }
                }
                if *unwind_dest == Some(old_target) {
                    *unwind_dest = Some(new_target);
                }
            }
        }
        _ => {}
    }
}

/// Resolves `ptr` through up to 8 constant `PtrOffset`/`Bitcast` steps back to a static
/// data global `(DataId, byte_offset)`.
pub(crate) fn resolve_rodata_ptr(func: &Function, mut ptr: ValueId) -> Option<(DataId, usize)> {
    let mut offset: i128 = 0;
    for _ in 0..8 {
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let def = func.insts.get(meta.def as usize)?;
        match def.op {
            Opcode::AddrOfGlobal => {
                if def.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                    return None;
                }
                let raw = *func.inst_raw_operands(def).first()?;
                let off_usize = usize::try_from(offset).ok()?;
                return Some((DataId::new(raw), off_usize));
            }
            Opcode::PtrOffset => {
                let pops = func.inst_raw_operands(def);
                if pops.len() < 2 {
                    return None;
                }
                let (c, w) = const_int_of(func, ValueId::new(pops[1]))?;
                offset = offset.checked_add(sign_extend_bits(c, w))?;
                ptr = ValueId::new(pops[0]);
            }
            Opcode::Bitcast => {
                let bops = func.inst_raw_operands(def);
                ptr = ValueId::new(*bops.first()?);
            }
            _ => return None,
        }
    }
    None
}

/// Resolves a pointer load from a non-interposable immutable `.rodata` object at an exact
/// `AbsPtr` relocation pointing to another data object `(target_data_id, addend)`.
pub(crate) fn resolve_rodata_ptr_reloc(
    func: &Function,
    module: &Module,
    ptr: ValueId,
) -> Option<(DataId, i64)> {
    let width = module.target.pointer_bytes() as u64;
    let (did, off) = resolve_rodata_ptr(func, ptr)?;
    let start = off as u64;
    let end = start.checked_add(width)?;
    let obj = module.data_objects.get(did.index())?;
    if end > obj.bytes.len() as u64
        || obj.writable
        || obj.section != DataSection::Rodata
        || obj.bytes.is_empty()
        || obj.relocs.len() > 256
        || !matches!(
            obj.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::External
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
                | Linkage::AvailableExternally
        )
    {
        return None;
    }
    let mut overlaps = obj.relocs.iter().filter(|r| {
        let pos = u64::from(r.offset);
        pos < end && pos + r.kind.byte_width(width) > start
    });
    let reloc = overlaps.next()?;
    if u64::from(reloc.offset) != start
        || overlaps.next().is_some()
        || reloc.kind != wz_ir::DataRelocKind::AbsPtr
    {
        return None;
    }
    match reloc.target {
        wz_ir::GlobalRef::Data(target) => Some((target, reloc.addend)),
        _ => None,
    }
}

/// Resolves `ptr` to an in-bounds byte slice inside a reloc-free immutable `DataSection::Rodata`
/// object (`AArch64` / `X86_64` little-endian targets).
pub(crate) fn resolve_immutable_rodata_slice<'m>(
    func: &Function,
    module: &'m Module,
    ptr: ValueId,
    extra_off: usize,
    byte_len: usize,
) -> Option<&'m [u8]> {
    if !matches!(
        module.target.arch,
        wz_target::Arch::AArch64 | wz_target::Arch::X86_64 | wz_target::Arch::Wasm32
    ) {
        return None;
    }
    let (did, off) = resolve_rodata_ptr(func, ptr)?;
    let obj = module.data_objects.get(did.index())?;
    if obj.section != DataSection::Rodata
        || obj.writable
        || obj.relocs.len() > 256
        || obj.bytes.is_empty()
        || !matches!(
            obj.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::External
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
                | Linkage::AvailableExternally
        )
    {
        return None;
    }
    let start = off.checked_add(extra_off)?;
    let end = start.checked_add(byte_len)?;
    let slice = obj.bytes.get(start..end)?;
    if !obj.relocs.is_empty() {
        let ptr_w = module.target.pointer_bytes() as u64;
        let (s64, e64) = (start as u64, end as u64);
        if obj.relocs.iter().any(|r| {
            let pos = u64::from(r.offset);
            pos < e64 && pos + r.kind.byte_width(ptr_w) > s64
        }) {
            return None;
        }
    }
    Some(slice)
}

/// Reads `byte_len` (`<= 16`) little-endian bytes from an immutable `Rodata` pointer at `extra_off`.
pub(crate) fn read_immutable_rodata_le_at(
    func: &Function,
    module: &Module,
    ptr: ValueId,
    extra_off: usize,
    byte_len: usize,
) -> Option<u128> {
    if byte_len > 16 {
        return None;
    }
    let slice = resolve_immutable_rodata_slice(func, module, ptr, extra_off, byte_len)?;
    let mut val: u128 = 0;
    for (i, &b) in slice.iter().enumerate() {
        val |= u128::from(b) << (i * 8);
    }
    Some(val)
}

/// Reads `byte_len` (`<= 16`) little-endian bytes from an immutable `Rodata` pointer.
pub(crate) fn read_immutable_rodata_le(
    func: &Function,
    module: &Module,
    ptr: ValueId,
    byte_len: usize,
) -> Option<u128> {
    read_immutable_rodata_le_at(func, module, ptr, 0, byte_len)
}

/// If `ptr` is `PtrOffset(base, idx)` where `base` resolves to byte offset 0 of a small
/// (`2..=256` byte) reloc-free immutable `DataSection::Rodata` object whose bytes form the
/// identity table `[0, 1, ..., N-1]` (e.g. Rust enum `ALL` arrays like `Kind::ALL`),
/// returns `idx` so a non-volatile `Load(I8, ptr)` can fold directly to `Trunc(idx, I8)`.
pub(crate) fn match_immutable_rodata_identity_byte_load(
    func: &Function,
    module: &Module,
    ptr: ValueId,
) -> Option<ValueId> {
    if !matches!(
        module.target.arch,
        wz_target::Arch::AArch64 | wz_target::Arch::X86_64 | wz_target::Arch::Wasm32
    ) {
        return None;
    }
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def = func.insts.get(meta.def as usize)?;
    if def.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(def);
    if ops.len() < 2 {
        return None;
    }
    let base = ValueId::new(ops[0]);
    let idx = ValueId::new(ops[1]);
    let (did, off) = resolve_rodata_ptr(func, base)?;
    if off != 0 {
        return None;
    }
    let obj = module.data_objects.get(did.index())?;
    if obj.section != DataSection::Rodata
        || obj.writable
        || !obj.relocs.is_empty()
        || !(2..=256).contains(&obj.bytes.len())
        || !matches!(
            obj.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::External
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
                | Linkage::AvailableExternally
        )
    {
        return None;
    }
    if obj
        .bytes
        .iter()
        .enumerate()
        .all(|(k, &b)| b == k as u8)
    {
        Some(idx)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, CallingConv, ModuleBuilder, Signature, TargetSpec,
        TypeId, verify_module,
    };

    use super::*;

    #[test]
    fn replace_use_in_inst_updates_inline_asm_and_preserves_eh_blocks() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let callee = mb.declare_extern(
            "may_throw",
            Signature::new(vec![], vec![], CallingConv::Win64),
        );

        // Function 1: InlineAsm operands + CatchRet whose BlockId raw index collides with `p1`.
        let fid_catch = mb.declare_function(
            "asm_and_catchret",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        let (p0, p1, asm_id, catch_ret_id, cp_tok, bb1);
        {
            let mut fb = mb.build_function(fid_catch);
            p0 = fb.param(0);
            p1 = fb.param(1);
            let bb0 = fb.create_block();
            bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            assert_eq!(bb1.raw(), p1.raw());

            fb.switch_to_block(bb0);
            fb.inline_asm(
                AsmData {
                    template: "nop".to_owned(),
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "r".to_owned(),
                            value: p1,
                        },
                        AsmOperandKind::InOut {
                            constraint: "r".to_owned(),
                            in_value: p1,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::InLateOut {
                            constraint: "r".to_owned(),
                            in_value: p1,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            asm_id = fb.func().blocks[bb0.index()].first_inst;
            fb.invoke(callee, &[], TypeId::VOID, bb1, bb2, None, None);

            fb.switch_to_block(bb1);
            fb.ret(&[p0]);

            fb.switch_to_block(bb2);
            let (_, cs_tok) = fb.catch_switch(None, vec![bb3], None);

            fb.switch_to_block(bb3);
            let (_, tok) = fb.catch_pad(cs_tok, &[]);
            cp_tok = tok;
            catch_ret_id = fb.catch_ret(cp_tok, bb1);
            fb.finish();
        }

        // Function 2: CleanupRet with HAS_UNWIND_DEST whose BlockId raw index collides with `q1`.
        let fid_cleanup = mb.declare_function(
            "cleanupret_unwind",
            vec![TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Win64,
        );
        let (q0, q1, cleanup_ret_id, inner_tok, cl_bb1);
        {
            let mut fb = mb.build_function(fid_cleanup);
            q0 = fb.param(0);
            q1 = fb.param(1);
            let bb0 = fb.create_block();
            cl_bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            assert_eq!(cl_bb1.raw(), q1.raw());

            fb.switch_to_block(bb0);
            fb.invoke(callee, &[], TypeId::VOID, bb2, bb3, None, None);

            fb.switch_to_block(bb2);
            fb.ret(&[]);

            fb.switch_to_block(bb3);
            let (_, tok) = fb.cleanup_pad(None, &[]);
            inner_tok = tok;
            cleanup_ret_id = fb.cleanup_ret(inner_tok, Some(cl_bb1));

            fb.switch_to_block(cl_bb1);
            let (_, outer_tok) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(outer_tok, None);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).expect("initial module must verify");

        {
            let func = module.defined_func_mut(fid_catch).unwrap();
            assert!(replace_use_in_inst(func, asm_id, p1, p0));
            for op in &func.aux_asm[0].operands {
                match op {
                    AsmOperandKind::In { value, .. }
                    | AsmOperandKind::InOut {
                        in_value: value, ..
                    }
                    | AsmOperandKind::InLateOut {
                        in_value: value, ..
                    } => assert_eq!(*value, p0),
                    other => panic!("unexpected asm operand: {other:?}"),
                }
            }

            // Must NOT replace `CatchRet` target BlockId (`ops[1] == bb1.raw() == p1.raw()`).
            assert!(!replace_use_in_inst(func, catch_ret_id, p1, p0));
            let ops = func.inst_raw_operands(&func.insts[catch_ret_id.index()]);
            assert_eq!(ops, &[cp_tok.raw(), bb1.raw()]);
        }

        {
            let func = module.defined_func_mut(fid_cleanup).unwrap();
            // Must NOT replace `CleanupRet` unwind BlockId (`ops[1] == cl_bb1.raw() == q1.raw()`).
            assert!(!replace_use_in_inst(func, cleanup_ret_id, q1, q0));
            let ops = func.inst_raw_operands(&func.insts[cleanup_ret_id.index()]);
            assert_eq!(ops, &[inner_tok.raw(), cl_bb1.raw()]);
        }

        verify_module(&module).expect("module must verify after replace_use_in_inst");
    }

    #[test]
    fn batch_unlink_insts_clean_scrubs_value_ranges_in_one_pass() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "batch_unlink_vr",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (dead_iids, kept_val);
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let kept = fb.add(p, c1);
            kept_val = kept;
            let mut dead = Vec::new();
            for i in 0..32u128 {
                let ci = fb.const_int(TypeId::I64, i + 2);
                let v = fb.add(p, ci);
                let iid = InstId::new(fb.func().values[v.index()].def);
                dead.push(iid);
            }
            dead_iids = dead;
            fb.ret(&[kept]);
            fb.finish();
        }
        let mut module = mb.finish();
        {
            let func = module.defined_func_mut(fid).unwrap();
            func.value_ranges.push((
                kept_val,
                wz_ir::ValueRange {
                    lo: 0,
                    hi: 100,
                },
            ));
            for &iid in &dead_iids {
                let res = func.insts[iid.index()].result;
                func.value_ranges.push((res, wz_ir::ValueRange { lo: 1, hi: 50 }));
            }
            assert_eq!(func.value_ranges.len(), 1 + dead_iids.len());

            batch_unlink_insts_clean(func, &dead_iids);

            assert_eq!(func.value_ranges.len(), 1);
            assert_eq!(func.value_ranges[0].0, kept_val);
            for &iid in &dead_iids {
                assert!(func.inst_links[iid.index()].block.is_invalid());
            }
        }
        verify_module(&module).expect("module must verify after batch_unlink_insts_clean");
    }

    #[test]
    fn batch_replace_uses_resolves_transitive_chains_densely() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "batch_replace_dense",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (p0, p1, p2);
        {
            let mut fb = mb.build_function(fid);
            p0 = fb.param(0);
            p1 = fb.param(1);
            p2 = fb.param(2);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let s = fb.add(p0, p1);
            fb.ret(&[s]);
            fb.finish();
        }
        let mut module = mb.finish();
        {
            let func = module.defined_func_mut(fid).unwrap();
            let mut map = rustc_hash::FxHashMap::default();
            map.insert(p0, p1);
            map.insert(p1, p2);
            let rewritten = batch_replace_uses(func, &map);
            assert_eq!(rewritten, 2);
            let add_iid = func.blocks[0].first_inst;
            let ops = func.inst_raw_operands(&func.insts[add_iid.index()]);
            assert_eq!(ops, &[p2.raw(), p2.raw()]);
        }
        verify_module(&module).expect("module must verify after batch_replace_uses");
    }

    #[test]
    fn atomic_wait_and_notify_preserve_trailing_literal_align_on_use_rewrite() {
        let target = TargetSpec::parse("wasm32-unknown-unknown").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // 9 params so `ValueId(4)` and `ValueId(8)` collide with literal align values 4 and 8.
        let fid = mb.declare_function(
            "atomic_wait_notify_align",
            vec![
                TypeId::PTR,
                TypeId::I32,
                TypeId::I64,
                TypeId::I32,
                TypeId::I32, // ValueId(4) collides with align=4
                TypeId::I32,
                TypeId::I32,
                TypeId::I32,
                TypeId::I64, // ValueId(8) collides with align=8
            ],
            vec![TypeId::I32],
            CallingConv::Wasm,
        );
        let (ptr, exp32, exp64, timeout, cnt, repl32, repl64);
        {
            let mut fb = mb.build_function(fid);
            ptr = fb.param(0);
            repl32 = fb.param(1);
            repl64 = fb.param(2);
            cnt = fb.param(3);
            exp32 = fb.param(4); // raw == 4
            timeout = fb.param(8); // raw == 8
            exp64 = fb.param(8); // raw == 8
            assert_eq!(exp32.raw(), 4);
            assert_eq!(exp64.raw(), 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let w32 = fb.atomic_wait(ptr, exp32, timeout, 4);
            let w64 = fb.atomic_wait(ptr, exp64, timeout, 8);
            let n4 = fb.atomic_notify(ptr, exp32, 4);
            let s0 = fb.add(w32, w64);
            let s1 = fb.add(s0, n4);
            fb.ret(&[s1]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).expect("initial module must verify");
        {
            let func = module.defined_func_mut(fid).unwrap();
            let insts: Vec<InstId> = func.block_insts(BlockId::new(0)).collect();
            let (wait32_id, wait64_id, notify_id) = (insts[0], insts[1], insts[2]);

            // 1. `for_each_inst_value_use` must NOT yield trailing align words.
            assert_eq!(
                inst_value_uses(func, &func.insts[wait32_id.index()]),
                vec![ptr, exp32, timeout]
            );
            assert_eq!(
                inst_value_uses(func, &func.insts[notify_id.index()]),
                vec![ptr, exp32]
            );

            // 2. `replace_use_in_inst_count` must rewrite ValueId(4) without touching align=4.
            assert_eq!(replace_use_in_inst_count(func, wait32_id, exp32, repl32), 1);
            assert_eq!(replace_use_in_inst_count(func, notify_id, exp32, cnt), 1);
            assert_eq!(
                func.inst_raw_operands(&func.insts[wait32_id.index()]),
                &[ptr.raw(), repl32.raw(), timeout.raw(), 4]
            );
            assert_eq!(
                func.inst_raw_operands(&func.insts[notify_id.index()]),
                &[ptr.raw(), cnt.raw(), 4]
            );

            // 3. `batch_replace_uses` must rewrite ValueId(8) without touching align=8.
            let mut map = rustc_hash::FxHashMap::default();
            map.insert(exp64, repl64);
            let rewritten = batch_replace_uses(func, &map);
            assert_eq!(rewritten, 3); // timeout in wait32 + expected & timeout in wait64
            assert_eq!(
                func.inst_raw_operands(&func.insts[wait64_id.index()]),
                &[ptr.raw(), repl64.raw(), repl64.raw(), 8]
            );
        }
        verify_module(&module).expect("module must verify after AtomicWait/AtomicNotify rewrites");
    }
}
