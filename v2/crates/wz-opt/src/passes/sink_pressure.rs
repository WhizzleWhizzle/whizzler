use super::*;
use rustc_hash::FxHashSet;

/// Intra-block sinking of `p_next = PtrOffset(p, imm9)` immediately after the last
/// `Load(p)` / non-self `Store(p, v)` where `p` dies, enabling post-indexed addressing
/// modes (`ldrb w, [x], #1`, `ldr x, [x], #8`) without changing the `InstId`/`ValueId`.
pub(super) fn sink_ptr_offsets_past_loads(func: &mut Function) -> bool {
    let mut use_counts: Option<Vec<u32>> = None;
    let mut moved_any = false;
    let mut candidates: Vec<InstId> = Vec::new();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        candidates.clear();
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op != Opcode::PtrOffset || !inst.result.is_valid() {
                continue;
            }
            let ops = func.inst_raw_operands(inst);
            if ops.len() < 2 {
                continue;
            }
            let off_val = ValueId::new(ops[1]);
            let Some((raw, bits)) = const_int_of(func, off_val) else {
                continue;
            };
            let off = sign_extend_bits(raw, bits);
            if off != 0 && (-256..=255).contains(&off) {
                candidates.push(iid);
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let use_counts = use_counts.get_or_insert_with(|| value_use_counts(func));

        for &p_next_id in &candidates {
            let p_next_inst = func.insts[p_next_id.index()];
            let p_next = p_next_inst.result;
            let p = ValueId::new(func.inst_raw_operands(&p_next_inst)[0]);
            if p == p_next || p.is_invalid() || p.index() >= use_counts.len() {
                continue;
            }
            let total_uses_of_p = use_counts[p.index()];
            if total_uses_of_p < 2 || total_uses_of_p == u32::MAX {
                continue;
            }

            // Count `p` uses inside `p_next` itself (normally 1, since `ops[1]` is ConstInt).
            let mut seen_p_uses: u32 = 0;
            for_each_inst_value_use(func, &p_next_inst, |v| {
                if v == p {
                    seen_p_uses = seen_p_uses.saturating_add(1);
                }
            });
            let mut last_load: Option<(InstId, u32)> = None;
            let mut cur = func.inst_links[p_next_id.index()].next;
            while cur.is_valid() {
                let cinst = &func.insts[cur.index()];
                if cinst.op.is_terminator()
                    || matches!(
                        cinst.op,
                        Opcode::Call
                            | Opcode::TailCall
                            | Opcode::IndirectCall
                            | Opcode::Invoke
                            | Opcode::InlineAsm
                            | Opcode::LandingPad
                            | Opcode::CatchPad
                            | Opcode::CleanupPad
                    )
                {
                    break;
                }
                let mut uses_p_next = false;
                let mut cur_p_uses: u32 = 0;
                for_each_inst_value_use(func, cinst, |v| {
                    if v == p_next {
                        uses_p_next = true;
                    }
                    if v == p {
                        cur_p_uses = cur_p_uses.saturating_add(1);
                    }
                });
                if uses_p_next {
                    break;
                }
                seen_p_uses = seen_p_uses.saturating_add(cur_p_uses);
                let cops = func.inst_raw_operands(cinst);
                let is_mem_on_p = cops.first().copied() == Some(p.raw())
                    && (cinst.op == Opcode::Load
                        || (cinst.op == Opcode::Store && cops.get(1).copied() != Some(p.raw())));
                if is_mem_on_p {
                    last_load = Some((cur, seen_p_uses));
                }
                cur = func.inst_links[cur.index()].next;
            }

            if let Some((target_load, uses_at_load)) = last_load
                && uses_at_load == total_uses_of_p
            {
                move_inst_after(func, p_next_id, target_load);
                moved_any = true;
            }
        }
    }

    moved_any
}

/// Intra-block GPR register-pressure-aware instruction sinking/scheduling.
///
/// When a basic block's peak live GPR count exceeds the target's comfortable GPR budget
/// (`18` on AArch64, `11` on x86-64), sinks long-lived pure GPR-producing definitions
/// (`distance >= 6`, used exclusively inside the same block, and with zero net operand-live
/// extension — e.g. constants, `AddrOfGlobal`, `AddrOfSlot`, and single-operand/const-rhs
/// pure ALU ops whose non-const operand is already live through the first use) down to just
/// before their first use.
///
/// Strictly preserves `ICmp + Branch` adjacency at the end of the block so hardware
/// macro-fusion (`cmp + b.cc` / `cmp + jcc`) is never broken.
pub(super) fn schedule_intra_block_gpr_pressure(func: &mut Function, arch: wz_target::Arch) -> bool {
    let gpr_budget: usize = match arch {
        wz_target::Arch::AArch64 => 18,
        wz_target::Arch::X86_64 => 11,
        wz_target::Arch::Wasm32 => return false,
    };

    let mut moved_any = false;
    let mut use_counts: Option<Vec<u32>> = None;

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        if bb_insts.len() < gpr_budget + 4 {
            continue;
        }

        let n = bb_insts.len();
        let mut def_pos: FxHashMap<ValueId, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut first_use: FxHashMap<ValueId, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut last_use: FxHashMap<ValueId, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut local_use_count: FxHashMap<ValueId, u32> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());

        let is_gpr_val = |v: ValueId| -> bool {
            func.value_type(v)
                .is_some_and(|t| t.is_int() || t == wz_ir::TypeId::PTR)
        };

        for (pos, &iid) in bb_insts.iter().enumerate() {
            let inst = &func.insts[iid.index()];
            if inst.result.is_valid() && is_gpr_val(inst.result) {
                def_pos.insert(inst.result, pos);
            }
            for_each_inst_value_use(func, inst, |v| {
                if v.is_valid() && is_gpr_val(v) {
                    first_use.entry(v).or_insert(pos);
                    last_use.insert(v, pos);
                    *local_use_count.entry(v).or_insert(0) += 1;
                }
            });
        }

        // Sweep-line live GPR count across `bb` (conservative lower bound over block-local +
        // live-in values used in `bb`).
        let mut delta = vec![0i32; n + 1];
        for (&v, &lu) in &last_use {
            let start = def_pos.get(&v).copied().unwrap_or(0);
            if start < lu {
                delta[start] += 1;
                delta[lu] -= 1;
            }
        }
        let mut cur_live = 0i32;
        let mut peak_live = 0usize;
        let mut live_at = vec![0usize; n];
        for pos in 0..n {
            cur_live += delta[pos];
            let l = cur_live.max(0) as usize;
            live_at[pos] = l;
            if l > peak_live {
                peak_live = l;
            }
        }
        if peak_live <= gpr_budget {
            continue;
        }

        // Identify the `ICmp + Branch` macro-fusion pair at the end of `bb` (if any) so we
        // never sink an instruction between them.
        let last_iid = bb_insts[n - 1];
        let macro_fusion_cmp: Option<InstId> = if func.insts[last_iid.index()].op == Opcode::Branch
            && n >= 2
        {
            let prev_iid = bb_insts[n - 2];
            let cond = ValueId::new(func.inst_raw_operands(&func.insts[last_iid.index()])[0]);
            (func.insts[prev_iid.index()].op == Opcode::ICmp
                && func.insts[prev_iid.index()].result == cond)
                .then_some(prev_iid)
        } else {
            None
        };

        let total_uses = use_counts.get_or_insert_with(|| value_use_counts(func));

        // Collect up to 8 profitable long-lived pure defs to sink toward their first use.
        let mut moves: Vec<(InstId, InstId)> = Vec::new();
        for (pos, &iid) in bb_insts.iter().enumerate() {
            if moves.len() >= 8 {
                break;
            }
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || !is_gpr_val(inst.result) {
                continue;
            }
            let is_cheap_pure = matches!(
                inst.op,
                Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::AddrOfGlobal
                    | Opcode::AddrOfSlot
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Not
                    | Opcode::Shl
                    | Opcode::LShr
                    | Opcode::AShr
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::PtrOffset
            );
            if !is_cheap_pure {
                continue;
            }
            // Only sink values used exclusively within `bb` so cross-block liveness never worsens.
            let loc_u = local_use_count.get(&inst.result).copied().unwrap_or(0);
            let tot_u = total_uses.get(inst.result.index()).copied().unwrap_or(u32::MAX);
            if loc_u == 0 || loc_u != tot_u {
                continue;
            }
            let Some(&fu_pos) = first_use.get(&inst.result) else {
                continue;
            };
            if fu_pos <= pos + 5 {
                continue;
            }
            // Require the skipped span `[pos, fu_pos)` to actually cross a high-pressure point.
            if !live_at[pos..fu_pos].iter().any(|&l| l > gpr_budget) {
                continue;
            }
            // Ensure sinking does not extend any non-constant operand's live range past its
            // last use (so net GPR pressure across `[pos, fu_pos)` strictly decreases or ties).
            let mut operand_ok = true;
            for_each_inst_value_use(func, &inst, |op_v| {
                if !operand_ok || !op_v.is_valid() {
                    return;
                }
                if const_int_of(func, op_v).is_some() {
                    return;
                }
                // Check if `op_v` is already live at least up to `fu_pos` via another use.
                if last_use.get(&op_v).copied().unwrap_or(0) < fu_pos {
                    operand_ok = false;
                }
            });
            if !operand_ok {
                continue;
            }

            let mut target_before = bb_insts[fu_pos];
            // Never break `ICmp + Branch` macro-fusion!
            if target_before == last_iid
                && let Some(cmp_iid) = macro_fusion_cmp
            {
                if cmp_iid == iid {
                    continue;
                }
                target_before = cmp_iid;
            }
            if target_before == iid || func.inst_links[iid.index()].next == target_before {
                continue;
            }
            moves.push((iid, target_before));
        }

        for (iid, target_before) in moves {
            if func.inst_links[iid.index()].block == bb
                && func.inst_links[target_before.index()].block == bb
                && iid != target_before
            {
                move_inst_before(func, iid, target_before);
                moved_any = true;
            }
        }
    }

    moved_any
}

pub(super) fn move_inst_after(func: &mut Function, inst_id: InstId, after: InstId) {
    debug_assert_ne!(inst_id, after);
    func.unlink_inst(inst_id);
    let bb = func.inst_links[after.index()].block;
    let next = func.inst_links[after.index()].next;
    func.inst_links[inst_id.index()] = InstLink {
        prev: after,
        next,
        block: bb,
    };
    func.inst_links[after.index()].next = inst_id;
    if next.is_valid() {
        func.inst_links[next.index()].prev = inst_id;
    } else {
        func.blocks[bb.index()].last_inst = inst_id;
    }
}

/// Sinks single-use non-volatile `Load` instructions past a terminating `Branch` into a
/// unique-predecessor successor when no memory write/call/barrier intervenes between the
/// `Load` and the `Branch`, and also folds `Or(x, 1<<k)` to `Add(x, 1<<k)` when a
/// dominating branch proves `(x & (1<<k)) == 0` (enabling single-insn `lea` on x86-64).
pub(super) fn sink_loads_and_fold_disjoint_or(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
) -> bool {
    let mut changed = false;
    let use_counts = value_use_counts(func);

    // Build use-block sets for non-volatile `Load` values only (cheap linear scan).
    let mut load_use_blocks: FxHashMap<ValueId, Option<BlockId>> = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Load && inst.flags == InstFlags::NONE && inst.result.is_valid() {
                load_use_blocks.insert(inst.result, None);
            }
        }
    }
    if !load_use_blocks.is_empty() {
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    // Conservatively refuse sinking if used in a Phi (edge placement differs).
                    for_each_inst_value_use(func, inst, |v| {
                        if let Some(slot) = load_use_blocks.get_mut(&v) {
                            *slot = Some(BlockId::INVALID);
                        }
                    });
                    continue;
                }
                for_each_inst_value_use(func, inst, |v| {
                    if let Some(slot) = load_use_blocks.get_mut(&v) {
                        match *slot {
                            None => *slot = Some(bb),
                            Some(prev) if prev == bb => {}
                            Some(_) => *slot = Some(BlockId::INVALID),
                        }
                    }
                });
            }
        }

        let mut moves: Vec<(InstId, BlockId)> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if func.blocks[bi].region.is_valid() {
                continue;
            }
            let term_id = func.blocks[bi].last_inst;
            if !term_id.is_valid() {
                continue;
            }
            let term = func.insts[term_id.index()];
            if term.op != Opcode::Branch {
                continue;
            }
            let tops = func.inst_raw_operands(&term);
            if tops.len() < 3 || tops[1] == tops[2] {
                continue;
            }
            let (t_bb, f_bb) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
            let mut cur = func.inst_links[term_id.index()].prev;
            while cur.is_valid() {
                let inst = func.insts[cur.index()];
                if matches!(
                    inst.op,
                    Opcode::Store
                        | Opcode::Call
                        | Opcode::Invoke
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::InlineAsm
                        | Opcode::Memcpy
                        | Opcode::Memmove
                        | Opcode::Memset
                        | Opcode::Fence
                        | Opcode::AtomicLoad
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::CatchSwitch
                        | Opcode::CatchPad
                        | Opcode::CleanupPad
                ) {
                    break;
                }
                if inst.op == Opcode::Load
                    && inst.flags == InstFlags::NONE
                    && inst.result.is_valid()
                    && use_counts.get(inst.result.index()).copied().unwrap_or(0) >= 1
                    && let Some(&Some(ub)) = load_use_blocks.get(&inst.result)
                    && ub.is_valid()
                    && ub != bb
                    && (ub == t_bb || ub == f_bb)
                    && cfg.preds(ub) == [bb]
                    && !func.blocks[ub.index()].region.is_valid()
                {
                    moves.push((cur, ub));
                }
                cur = func.inst_links[cur.index()].prev;
            }
        }
        // `moves` were collected backwards in `bb`, so moving each to the front of `ub`
        // preserves their original relative order.
        for (iid, dst_bb) in moves {
            if let Some(first_non_phi) = crate::passes::util::first_non_phi_inst(func, dst_bb)
                && func.inst_links[iid.index()].block != dst_bb
            {
                move_inst_before(func, iid, first_non_phi);
                changed = true;
            }
        }
    }

    // Fold `Or(x, mask)` -> `Add(x, mask)` when a dominating branch proves `(x & mask) == 0`
    // (or `((x >> k) & 1) == 0` with `mask == 1 << k`), enabling single-insn `lea` on x86-64.
    let mut zero_bit_facts: Vec<(BlockId, ValueId, u128)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let term_id = func.blocks[bi].last_inst;
        if !term_id.is_valid() {
            continue;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&term);
        if tops.len() < 3 || tops[1] == tops[2] {
            continue;
        }
        let (cond, t_bb, f_bb) = (
            ValueId::new(tops[0]),
            BlockId::new(tops[1]),
            BlockId::new(tops[2]),
        );
        let Some(cmeta) = func.value_meta(cond) else {
            continue;
        };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let cinst = func.insts[cmeta.def as usize];
        let mut extract_bit_zero = |src_v: ValueId, mask: u128, zero_bb: BlockId| {
            if mask == 0 || cfg.preds(zero_bb) != [bb] {
                return;
            }
            if let Some(smeta) = func.value_meta(src_v)
                && !smeta.flags.contains(ValueFlags::IS_PARAM)
            {
                let sdef = func.insts[smeta.def as usize];
                if sdef.op == Opcode::LShr {
                    let sops = func.inst_raw_operands(&sdef);
                    if sops.len() >= 2
                        && let Some((k, bits)) = const_int_of(func, ValueId::new(sops[1]))
                        && k < u128::from(bits)
                        && let Some(shifted) = mask.checked_shl(k as u32)
                        && (shifted >> (k as u32)) == mask
                    {
                        zero_bit_facts.push((zero_bb, ValueId::new(sops[0]), shifted));
                        return;
                    }
                }
            }
            zero_bit_facts.push((zero_bb, src_v, mask));
        };
        match cinst.op {
            Opcode::ICmp => {
                let Some(pred) = wz_ir::ICmpPred::from_u16(cinst.aux) else {
                    continue;
                };
                if !matches!(pred, wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne) {
                    continue;
                }
                let cops = func.inst_raw_operands(&cinst);
                if cops.len() < 2 {
                    continue;
                }
                let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                let Some((rhs_c, _)) = const_int_of(func, rhs) else {
                    continue;
                };
                let Some(lmeta) = func.value_meta(lhs) else {
                    continue;
                };
                if lmeta.flags.contains(ValueFlags::IS_PARAM) {
                    continue;
                }
                let ldef = func.insts[lmeta.def as usize];
                if ldef.op != Opcode::And {
                    continue;
                }
                let lops = func.inst_raw_operands(&ldef);
                if lops.len() < 2 {
                    continue;
                }
                let (a, b) = (ValueId::new(lops[0]), ValueId::new(lops[1]));
                let Some((src_v, mask)) = const_int_of(func, b)
                    .map(|(m, _)| (a, m))
                    .or_else(|| const_int_of(func, a).map(|(m, _)| (b, m)))
                else {
                    continue;
                };
                if rhs_c == 0 {
                    let zero_bb = if pred == wz_ir::ICmpPred::Eq { t_bb } else { f_bb };
                    extract_bit_zero(src_v, mask, zero_bb);
                } else if rhs_c == mask && mask.is_power_of_two() {
                    let zero_bb = if pred == wz_ir::ICmpPred::Ne { t_bb } else { f_bb };
                    extract_bit_zero(src_v, mask, zero_bb);
                }
            }
            Opcode::Trunc => {
                let cops = func.inst_raw_operands(&cinst);
                if !cops.is_empty() && func.value_type(cond) == Some(wz_ir::TypeId::I1) {
                    extract_bit_zero(ValueId::new(cops[0]), 1, f_bb);
                }
            }
            _ => {}
        }
    }

    if !zero_bit_facts.is_empty() {
        let mut to_add: Vec<InstId> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Or || inst.flags != InstFlags::NONE {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    continue;
                }
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let Some((src_v, c)) = const_int_of(func, b)
                    .map(|(c, _)| (a, c))
                    .or_else(|| const_int_of(func, a).map(|(c, _)| (b, c)))
                else {
                    continue;
                };
                if c != 0
                    && zero_bit_facts
                        .iter()
                        .any(|&(zbb, zv, zmask)| zv == src_v && (c & !zmask) == 0 && dom.dominates(zbb, bb))
                {
                    to_add.push(iid);
                }
            }
        }
        for iid in to_add {
            func.insts[iid.index()].op = Opcode::Add;
            changed = true;
        }
    }

    changed
}

/// Sinks pure 1- or 2-variable ALU / `PtrOffset` expressions (e.g. `next_sid = trans >> 43`
/// or `ptr = base + idx` in `onepass::DFA::search_imp`) from a multi-successor block `def_bb`
/// down to the deepest dominator `target` on `def_bb -> ... -> use_lca` where EVERY non-const
/// input is ALREADY live via another use dominated by `target` (zero live-range extension,
/// strictly eliminating computation and register pressure across intermediate branches/calls).
pub(super) fn sink_shared_input_pure_defs(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut candidates: Vec<(InstId, [ValueId; 2], u8)> = Vec::new();
    let mut use_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    let mut input_use_blocks: FxHashMap<ValueId, Vec<(InstId, BlockId)>> = FxHashMap::default();

    for &bb in cfg.rpo().iter().rev() {
        if cfg.succs(bb).len() < 2 {
            continue;
        }
        let mut iid = func.blocks[bb.index()].last_inst;
        while iid.is_valid() {
            let prev = func.inst_links[iid.index()].prev;
            let inst = &func.insts[iid.index()];
            if inst.result.is_valid()
                && matches!(
                    inst.op,
                    Opcode::LShr
                        | Opcode::AShr
                        | Opcode::Shl
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::Trunc
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::Not
                        | Opcode::Neg
                        | Opcode::PtrOffset
                )
            {
                let mut non_consts = [ValueId::INVALID; 2];
                let mut n_nc = 0u8;
                let mut too_many = false;
                for_each_safe_inst_use(func, inst, |v| {
                    let is_c = func
                        .value_meta(v)
                        .is_some_and(|m| m.flags.contains(ValueFlags::CONST));
                    if !is_c {
                        if n_nc == 0 {
                            non_consts[0] = v;
                            n_nc = 1;
                        } else if non_consts[0] == v {
                        } else if n_nc == 1 {
                            non_consts[1] = v;
                            n_nc = 2;
                        } else if non_consts[1] != v {
                            too_many = true;
                        }
                    }
                });
                if !too_many && n_nc >= 1 {
                    candidates.push((iid, non_consts, n_nc));
                    use_blocks.entry(inst.result).or_default();
                    for &x in &non_consts[..usize::from(n_nc)] {
                        input_use_blocks.entry(x).or_default();
                    }
                }
            }
            iid = prev;
        }
    }
    if candidates.is_empty() {
        return false;
    }

    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(inst);
                let mut i = 0;
                while i + 1 < ops.len() {
                    let pred = BlockId::new(ops[i]);
                    let val = ValueId::new(ops[i + 1]);
                    if cfg.is_reachable(pred) {
                        if let Some(ubs) = use_blocks.get_mut(&val) {
                            ubs.push(pred);
                        }
                        if let Some(ibs) = input_use_blocks.get_mut(&val) {
                            ibs.push((iid, pred));
                        }
                    }
                    i += 2;
                }
            } else if matches!(
                inst.op,
                Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad
            ) {
                let req_bb = dom.idom(bb).unwrap_or(bb);
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(req_bb);
                    }
                    if let Some(ibs) = input_use_blocks.get_mut(&v) {
                        ibs.push((iid, req_bb));
                    }
                });
            } else {
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(bb);
                    }
                    if let Some(ibs) = input_use_blocks.get_mut(&v) {
                        ibs.push((iid, bb));
                    }
                });
            }
        }
    }

    let mut moved_any = false;
    let mut op_buf: Vec<ValueId> = Vec::with_capacity(4);
    for (iid, non_consts, n_nc) in candidates {
        let def_bb = func.inst_links[iid.index()].block;
        if def_bb.is_invalid() || !cfg.is_reachable(def_bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        let res = inst.result;
        let Some(ublocks) = use_blocks.get(&res) else {
            continue;
        };
        if ublocks.is_empty() {
            continue;
        }
        let mut lca = ublocks[0];
        for &ub in &ublocks[1..] {
            lca = dom_lca(dom, lca, ub);
            if lca.is_invalid() {
                break;
            }
        }
        if lca.is_invalid() || lca == def_bb || !dom.dominates(def_bb, lca) {
            continue;
        }
        // For each non-const input `x`, find the deepest block on `def_bb -> ... -> lca`
        // that dominates another use of `x`. All candidates dominate `lca`, so they lie on
        // a linear domtree chain where `dom.dominates(a, b)` orders depth directly.
        let mut target = lca;
        let mut all_live = true;
        for &x in &non_consts[..usize::from(n_nc)] {
            let mut best_x = BlockId::INVALID;
            if let Some(ibs) = input_use_blocks.get(&x) {
                for &(u_iid, u_bb) in ibs {
                    if u_iid == iid {
                        continue;
                    }
                    let c = dom_lca(dom, lca, u_bb);
                    if c.is_valid()
                        && c != def_bb
                        && dom.dominates(def_bb, c)
                        && (best_x.is_invalid() || dom.dominates(best_x, c))
                    {
                        best_x = c;
                        if best_x == lca {
                            break;
                        }
                    }
                }
            }
            if best_x.is_invalid() {
                all_live = false;
                break;
            }
            if dom.dominates(best_x, target) {
                target = best_x;
            }
        }
        if !all_live {
            continue;
        }
        let def_depth = loops.loop_depth(def_bb);
        while target.is_valid()
            && target != def_bb
            && (loops.loop_depth(target) > def_depth || !is_non_eh_block(func, target))
        {
            target = dom.idom(target).unwrap_or(BlockId::INVALID);
        }
        if target.is_invalid() || target == def_bb || !dom.dominates(def_bb, target) {
            continue;
        }
        let insert_before = if target == lca {
            let Some(pt) = find_insert_point(func, target, res) else {
                continue;
            };
            pt
        } else {
            // `res` is only used in blocks strictly dominated by `target`: place right after
            // Phis at the top of `target` so inputs don't stretch to the terminator and
            // `ICmp + Branch` macro-fusion stays intact.
            let Some(pt) = func.block_insts(target).find(|&ti| {
                !matches!(
                    func.insts[ti.index()].op,
                    Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad
                )
            }) else {
                continue;
            };
            if func.insts[pt.index()].op == Opcode::CatchSwitch {
                continue;
            }
            pt
        };
        if insert_before == iid {
            continue;
        }
        op_buf.clear();
        for_each_safe_inst_use(func, &inst, |v| op_buf.push(v));
        if !inst_operands_dominate_block(func, dom, &op_buf, target, Some(insert_before)) {
            continue;
        }
        move_inst_before(func, iid, insert_before);
        for &op in &op_buf {
            if let Some(ubs) = use_blocks.get_mut(&op) {
                for ub in ubs {
                    if *ub == def_bb {
                        *ub = target;
                        break;
                    }
                }
            }
            if let Some(ibs) = input_use_blocks.get_mut(&op) {
                for (u_iid, u_bb) in ibs {
                    if *u_iid == iid {
                        *u_bb = target;
                    }
                }
            }
        }
        moved_any = true;
    }
    moved_any
}

#[derive(Copy, Clone)]
enum CloneUseSite {
    Direct(InstId),
    PhiIncoming(InstId),
}

/// Clones pure definitions hoisted into a branching block down into `2..=4` strictly
/// conditional single-predecessor branch arms when:
/// 1. `ICmp` (`I1`) used exclusively by `2..=4` `Branch` terminators in dominated arms
///    (re-enables `cmp + jcc` macro-fusion, eliminates `setcc + movzx + test`, and skips
///    the compare on non-matching arms, e.g. `httparse::parse_chunk_size`), OR
/// 2. 1-non-const-input + 1-const-input pure integer ALU (`Add`/`Sub`/`Shl`/`LShr`/`AShr`/
///    `And`/`Or`/`Xor`) used in `2..=3` strictly conditional single-predecessor arms whose
///    non-const input is already live beyond `def_bb` (reduces live registers and skips
///    speculative work on non-matching paths).
pub(super) fn clone_conditional_multi_arm_defs(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut block_has_call = vec![false; func.blocks.len()];
    let mut cmp_cands: Vec<InstId> = Vec::new();
    let mut alu_cands: Vec<(InstId, ValueId)> = Vec::new();
    let mut cand_set: FxHashSet<ValueId> = FxHashSet::default();
    let mut tracked_inputs: FxHashMap<ValueId, Vec<(InstId, BlockId)>> = FxHashMap::default();

    for &bb in cfg.rpo().iter().rev() {
        let can_branch = cfg.succs(bb).len() >= 2;
        let mut saw_call = false;
        let mut iid = func.blocks[bb.index()].last_inst;
        while iid.is_valid() {
            let prev = func.inst_links[iid.index()].prev;
            let inst = &func.insts[iid.index()];
            if is_call_like_barrier(inst.op) {
                saw_call = true;
                block_has_call[bb.index()] = true;
            } else if can_branch && !saw_call && inst.result.is_valid() {
                if inst.op == Opcode::ICmp
                    && func.value_type(inst.result) == Some(wz_ir::TypeId::I1)
                {
                    let ops = func.inst_raw_operands(inst);
                    if ops.len() >= 2
                        && func
                            .value_type(ValueId::new(ops[0]))
                            .is_some_and(|t| !t.is_vec())
                    {
                        cmp_cands.push(iid);
                        cand_set.insert(inst.result);
                    }
                } else if matches!(
                    inst.op,
                    Opcode::Add
                        | Opcode::Sub
                        | Opcode::Shl
                        | Opcode::LShr
                        | Opcode::AShr
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                ) && func
                    .value_type(inst.result)
                    .and_then(|t| t.int_bits())
                    .is_some_and(|b| b <= 64)
                {
                    let ops = func.inst_raw_operands(inst);
                    if ops.len() >= 2 {
                        let a = ValueId::new(ops[0]);
                        let b = ValueId::new(ops[1]);
                        let a_const = const_int_of(func, a).is_some();
                        let b_const = const_int_of(func, b).is_some();
                        let non_const = if !a_const && b_const {
                            Some(a)
                        } else if a_const && !b_const {
                            Some(b)
                        } else {
                            None
                        };
                        if let Some(x) = non_const {
                            alu_cands.push((iid, x));
                            cand_set.insert(inst.result);
                            tracked_inputs.entry(x).or_default();
                        }
                    }
                }
            }
            iid = prev;
        }
    }
    if cmp_cands.is_empty() && alu_cands.is_empty() {
        return false;
    }

    // Single scan recording exact uses of candidate values and tracked ALU inputs.
    let mut cand_uses: FxHashMap<ValueId, Vec<(BlockId, CloneUseSite)>> = FxHashMap::default();
    let mut cand_bad: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(inst);
                let mut i = 0;
                while i + 1 < ops.len() {
                    let pred = BlockId::new(ops[i]);
                    let val = ValueId::new(ops[i + 1]);
                    if cfg.is_reachable(pred) {
                        if cand_set.contains(&val) {
                            cand_uses
                                .entry(val)
                                .or_default()
                                .push((pred, CloneUseSite::PhiIncoming(iid)));
                        }
                        if let Some(ibs) = tracked_inputs.get_mut(&val) {
                            ibs.push((iid, pred));
                        }
                    }
                    i += 2;
                }
            } else if matches!(
                inst.op,
                Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad
            ) {
                for_each_safe_inst_use(func, inst, |v| {
                    if cand_set.contains(&v) {
                        cand_bad.insert(v);
                    }
                });
            } else {
                for_each_safe_inst_use(func, inst, |v| {
                    if cand_set.contains(&v) {
                        cand_uses
                            .entry(v)
                            .or_default()
                            .push((bb, CloneUseSite::Direct(iid)));
                    }
                    if let Some(ibs) = tracked_inputs.get_mut(&v) {
                        ibs.push((iid, bb));
                    }
                });
            }
        }
    }

    let mut changed = false;

    // Rule A: clone multi-branch `ICmp` directly before each dominated `Branch` terminator.
    for iid in cmp_cands {
        let def_bb = func.inst_links[iid.index()].block;
        if def_bb.is_invalid() || !cfg.is_reachable(def_bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        let res = inst.result;
        if cand_bad.contains(&res) {
            continue;
        }
        let Some(uses) = cand_uses.get(&res) else {
            continue;
        };
        if !(2..=4).contains(&uses.len()) {
            continue;
        }
        let def_depth = loops.loop_depth(def_bb);
        let mut branch_sites: Vec<(BlockId, InstId)> = Vec::with_capacity(uses.len());
        let mut ok = true;
        for &(ubb, site) in uses {
            let CloneUseSite::Direct(br_iid) = site else {
                ok = false;
                break;
            };
            let br_inst = func.insts[br_iid.index()];
            if br_inst.op != Opcode::Branch
                || func.inst_raw_operands(&br_inst).first() != Some(&res.raw())
                || ubb == def_bb
                || !dom.strictly_dominates(def_bb, ubb)
                || loops.loop_depth(ubb) > def_depth
                || !is_non_eh_block(func, ubb)
                || conditional_sink_hops(func, def_bb, ubb, cfg, dom, &block_has_call).is_none()
            {
                ok = false;
                break;
            }
            branch_sites.push((ubb, br_iid));
        }
        if !ok {
            continue;
        }
        let ops: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
        for &(_, br_iid) in &branch_sites {
            let clone_id = InstId::from_usize(func.insts.len());
            let fresh = func.alloc_value(clone_id.raw(), wz_ir::TypeId::I1, ValueFlags::NONE);
            let (os, ol) = func.push_operands(&ops);
            let cloned = Inst {
                op: Opcode::ICmp,
                flags: inst.flags,
                result: fresh,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            };
            func.insert_inst_before(br_iid, cloned);
            let br_start = func.insts[br_iid.index()].ops_start as usize;
            func.operand_pool[br_start] = fresh.raw();
        }
        func.unlink_inst(iid);
        changed = true;
    }

    // Rule B: clone 1-input const-RHS pure integer ALU into `2..=3` strictly conditional
    // single-predecessor arms when its non-const input is already live beyond `def_bb`.
    for (iid, input_x) in alu_cands {
        let def_bb = func.inst_links[iid.index()].block;
        if def_bb.is_invalid() || !cfg.is_reachable(def_bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        let res = inst.result;
        if cand_bad.contains(&res) {
            continue;
        }
        let Some(res_ty) = func.value_type(res) else {
            continue;
        };
        let Some(uses) = cand_uses.get(&res) else {
            continue;
        };
        if uses.is_empty() {
            continue;
        }
        let mut by_block: FxHashMap<BlockId, Vec<CloneUseSite>> = FxHashMap::default();
        for &(sbb, site) in uses {
            by_block.entry(sbb).or_default().push(site);
        }
        if !(2..=3).contains(&by_block.len()) {
            continue;
        }
        let def_depth = loops.loop_depth(def_bb);
        let mut site_blocks: Vec<BlockId> = by_block.keys().copied().collect();
        site_blocks.sort_unstable_by_key(|b| b.raw());
        let all_arms_ok = site_blocks.iter().all(|&sbb| {
            if sbb == def_bb
                || !dom.strictly_dominates(def_bb, sbb)
                || loops.loop_depth(sbb) > def_depth
                || !is_non_eh_block(func, sbb)
                || cfg.preds(sbb).len() != 1
                || cfg.succs(cfg.preds(sbb)[0]).len() < 2
                || conditional_sink_hops(func, def_bb, sbb, cfg, dom, &block_has_call).is_none()
            {
                return false;
            }
            let has_phi = by_block[&sbb]
                .iter()
                .any(|s| matches!(s, CloneUseSite::PhiIncoming(_)));
            if has_phi {
                let last = func.blocks[sbb.index()].last_inst;
                if !last.is_valid()
                    || !matches!(func.insts[last.index()].op, Opcode::Jump | Opcode::Branch)
                {
                    return false;
                }
            }
            true
        });
        if !all_arms_ok {
            continue;
        }
        // Require `input_x` to have at least one other use not dominated by any single arm
        // (so cloning does not extend `input_x`'s liveness out of `def_bb`).
        let x_already_live = tracked_inputs.get(&input_x).is_some_and(|ibs| {
            ibs.iter().any(|&(u_iid, u_bb)| {
                u_iid != iid
                    && u_bb != def_bb
                    && dom.dominates(def_bb, u_bb)
                    && !site_blocks.iter().any(|&sbb| dom.dominates(sbb, u_bb))
            })
        });
        if !x_already_live {
            continue;
        }

        let ops: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
        for sbb in site_blocks {
            let sites = &by_block[&sbb];
            let mut direct_set: FxHashSet<InstId> = FxHashSet::default();
            for &s in sites {
                if let CloneUseSite::Direct(u) = s {
                    direct_set.insert(u);
                }
            }
            let insert_before = if !direct_set.is_empty() {
                let Some(first_u) = func.block_insts(sbb).find(|u| direct_set.contains(u)) else {
                    continue;
                };
                first_u
            } else {
                let last = func.blocks[sbb.index()].last_inst;
                let prev = func.inst_links[last.index()].prev;
                if func.insts[last.index()].op == Opcode::Branch
                    && prev.is_valid()
                    && func.insts[prev.index()].op == Opcode::ICmp
                    && func.inst_raw_operands(&func.insts[last.index()]).first()
                        == Some(&func.insts[prev.index()].result.raw())
                {
                    prev
                } else {
                    last
                }
            };
            let clone_id = InstId::from_usize(func.insts.len());
            let fresh = func.alloc_value(clone_id.raw(), res_ty, ValueFlags::NONE);
            let (os, ol) = func.push_operands(&ops);
            let cloned = Inst {
                op: inst.op,
                flags: inst.flags,
                result: fresh,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            };
            func.insert_inst_before(insert_before, cloned);
            for &s in sites {
                match s {
                    CloneUseSite::Direct(u_iid) => {
                        crate::passes::util::replace_use_in_inst(func, u_iid, res, fresh);
                    }
                    CloneUseSite::PhiIncoming(phi_iid) => {
                        let pinst = func.insts[phi_iid.index()];
                        let pstart = pinst.ops_start as usize;
                        let plen = pinst.ops_len as usize;
                        let mut k = 0;
                        while k + 1 < plen {
                            if func.operand_pool[pstart + k] == sbb.raw()
                                && func.operand_pool[pstart + k + 1] == res.raw()
                            {
                                func.operand_pool[pstart + k + 1] = fresh.raw();
                            }
                            k += 2;
                        }
                    }
                }
            }
        }
        func.unlink_inst(iid);
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn sinks_shared_input_shift_to_deepest_live_dominator_and_ptroffset_into_arm() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "onepass_shape",
            vec![TypeId::I64, TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let trans = fb.param(0);
        let base = fb.param(1);
        let idx = fb.param(2);
        let cond = fb.param(3);

        let [entry, arm, merge, tail] = [(); 4].map(|_| fb.create_block());
        fb.switch_to_block(entry);
        let zero = fb.const_zero(TypeId::I64);
        let c43 = fb.const_int(TypeId::I64, 43);
        let next_sid = fb.binop(Opcode::LShr, InstFlags::NONE, trans, c43);
        let elem_ptr = fb.ptr_offset(base, idx);
        fb.branch(cond, arm, merge);

        fb.switch_to_block(arm);
        let b_byte = fb.load(elem_ptr, TypeId::I8, 1);
        let b_ext = fb.cast(Opcode::ZExt, b_byte, TypeId::I64);
        // Existing uses of `base` and `idx` inside `arm` keep both inputs live there.
        let one = fb.const_int(TypeId::I64, 1);
        let idx1 = fb.add(idx, one);
        let p2 = fb.ptr_offset(base, idx1);
        let b2 = fb.load(p2, TypeId::I8, 1);
        let b2_ext = fb.cast(Opcode::ZExt, b2, TypeId::I64);
        let arm_sum = fb.add(b_ext, b2_ext);
        fb.jump(merge);

        fb.switch_to_block(merge);
        let (_, m_val) = fb.phi(TypeId::I64, &[(entry, zero), (arm, arm_sum)]);
        // `trans` is still live here (last use before `tail`), while `next_sid` is only used in `tail`.
        let c10 = fb.const_int(TypeId::I64, 10);
        let slots = fb.binop(Opcode::LShr, InstFlags::NONE, trans, c10);
        let nz = fb.icmp(ICmpPred::Ne, slots, zero);
        fb.branch(nz, tail, tail);

        fb.switch_to_block(tail);
        let res = fb.add(next_sid, m_val);
        fb.ret(&[res]);
        fb.finish();

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let func = module.defined_func_mut(fid).unwrap();
        let mut analyses = FunctionAnalysisCache::default();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let _ = crate::passes::SinkColdDefsPass.run(func, None, &cfg, &mut analyses).unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(entry).any(|i| f.insts[i.index()].op == Opcode::LShr),
            "next_sid = trans >> 43 should sink out of entry down to merge"
        );
        assert!(
            f.block_insts(merge).any(|i| f.insts[i.index()].result == next_sid),
            "next_sid should sink into merge where trans is already live"
        );
        assert!(
            !f.block_insts(entry).any(|i| f.insts[i.index()].op == Opcode::PtrOffset),
            "elem_ptr = base + idx should sink out of entry into arm"
        );
        assert!(
            f.block_insts(arm).any(|i| f.insts[i.index()].result == elem_ptr),
            "elem_ptr should sink into arm where base and idx are already live"
        );
    }

    #[test]
    fn clones_multi_arm_icmp_and_const_alu_into_conditional_arms() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "chunk_size_shape",
            vec![TypeId::I8, TypeId::I32, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let ch = fb.param(0);
        let cnt = fb.param(1);
        let acc = fb.param(2);
        let [entry, check_low, arm_dig, arm_low, other, err_bb, ok_dig, ok_low, done] =
            std::array::from_fn(|_| fb.create_block());

        fb.switch_to_block(entry);
        let c30 = fb.const_int(TypeId::I8, 0x30);
        let c9 = fb.const_int(TypeId::I8, 9);
        let c15 = fb.const_int(TypeId::I32, 15);
        let c1 = fb.const_int(TypeId::I32, 1);
        let c4 = fb.const_int(TypeId::I64, 4);
        let d0 = fb.sub(ch, c30);
        let over = fb.icmp(ICmpPred::Sgt, cnt, c15);
        let cnt1 = fb.add(cnt, c1);
        let acc_sh = fb.binop(Opcode::Shl, InstFlags::NONE, acc, c4);
        let is_dig = fb.icmp(ICmpPred::Ule, d0, c9);
        fb.branch(is_dig, arm_dig, check_low);

        fb.switch_to_block(arm_dig);
        fb.branch(over, err_bb, ok_dig);

        fb.switch_to_block(ok_dig);
        let d0_64 = fb.cast(Opcode::ZExt, d0, TypeId::I64);
        let acc_d = fb.add(acc_sh, d0_64);
        fb.jump(done);

        fb.switch_to_block(check_low);
        let c61 = fb.const_int(TypeId::I8, 0x61);
        let c5 = fb.const_int(TypeId::I8, 5);
        let dl = fb.sub(ch, c61);
        let is_low = fb.icmp(ICmpPred::Ule, dl, c5);
        fb.branch(is_low, arm_low, other);

        fb.switch_to_block(arm_low);
        fb.branch(over, err_bb, ok_low);

        fb.switch_to_block(ok_low);
        let dl_64 = fb.cast(Opcode::ZExt, dl, TypeId::I64);
        let acc_l = fb.add(acc_sh, dl_64);
        fb.jump(done);

        fb.switch_to_block(other);
        fb.jump(done);

        fb.switch_to_block(err_bb);
        let neg1 = fb.const_int(TypeId::I64, u128::from(u64::MAX));
        fb.ret(&[neg1]);

        fb.switch_to_block(done);
        let (_, res_acc) = fb.phi(TypeId::I64, &[(ok_dig, acc_d), (ok_low, acc_l), (other, acc)]);
        let (_, res_cnt) = fb.phi(TypeId::I32, &[(ok_dig, cnt1), (ok_low, cnt1), (other, cnt)]);
        let cnt64 = fb.cast(Opcode::ZExt, res_cnt, TypeId::I64);
        let out = fb.add(res_acc, cnt64);
        fb.ret(&[out]);
        fb.finish();

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let func = module.defined_func_mut(fid).unwrap();
        let mut analyses = FunctionAnalysisCache::default();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let _ = crate::passes::SinkColdDefsPass.run(func, None, &cfg, &mut analyses).unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(entry).any(|i| f.insts[i.index()].op == Opcode::Shl),
            "acc << 4 must clone out of entry into ok_dig/ok_low"
        );
        assert!(
            !f.block_insts(entry).any(|i| f.insts[i.index()].op == Opcode::Add),
            "cnt + 1 must clone out of entry into ok_dig/ok_low"
        );
        assert_eq!(
            f.block_insts(entry)
                .filter(|&i| f.insts[i.index()].op == Opcode::ICmp)
                .count(),
            1,
            "cnt > 15 ICmp must clone out of entry into arm_dig/arm_low, leaving only is_dig"
        );
    }
}
