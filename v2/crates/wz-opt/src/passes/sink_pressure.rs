use super::*;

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

/// Sinks pure single-variable (unary or const-RHS) ALU expressions (e.g. `next_sid = trans >> 43`
/// in `onepass::DFA::search_imp`) from a multi-successor block `def_bb` down to their use-LCA
/// `lca` whenever their non-const input `x` is ALREADY used in a block dominated by `lca` (so
/// sinking strictly reduces live registers across intermediate branches/calls with zero
/// live-range extension).
pub(super) fn sink_shared_input_pure_defs(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut candidates: Vec<(InstId, ValueId)> = Vec::new();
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
                )
            {
                let mut non_const: Option<ValueId> = None;
                let mut multi = false;
                for_each_safe_inst_use(func, inst, |v| {
                    let is_c = func
                        .value_meta(v)
                        .is_some_and(|m| m.flags.contains(ValueFlags::CONST));
                    if !is_c {
                        match non_const {
                            None => non_const = Some(v),
                            Some(prev_v) if prev_v == v => {}
                            Some(_) => multi = true,
                        }
                    }
                });
                if !multi && let Some(x) = non_const {
                    candidates.push((iid, x));
                    use_blocks.entry(inst.result).or_default();
                    input_use_blocks.entry(x).or_default();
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
    for (iid, x) in candidates {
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
        if lca.is_invalid()
            || lca == def_bb
            || !dom.dominates(def_bb, lca)
            || loops.loop_depth(lca) > loops.loop_depth(def_bb)
            || !is_non_eh_block(func, lca)
        {
            continue;
        }
        let x_already_live_at_lca = input_use_blocks.get(&x).is_some_and(|ibs| {
            ibs.iter()
                .any(|&(u_iid, u_bb)| u_iid != iid && dom.dominates(lca, u_bb))
        });
        if !x_already_live_at_lca {
            continue;
        }
        let Some(insert_before) = find_insert_point(func, lca, res) else {
            continue;
        };
        if insert_before == iid {
            continue;
        }
        op_buf.clear();
        for_each_safe_inst_use(func, &inst, |v| op_buf.push(v));
        if !inst_operands_dominate_block(func, dom, &op_buf, lca, Some(insert_before)) {
            continue;
        }
        move_inst_before(func, iid, insert_before);
        for &op in &op_buf {
            if let Some(ubs) = use_blocks.get_mut(&op) {
                for ub in ubs {
                    if *ub == def_bb {
                        *ub = lca;
                        break;
                    }
                }
            }
            if let Some(ibs) = input_use_blocks.get_mut(&op) {
                for (u_iid, u_bb) in ibs {
                    if *u_iid == iid {
                        *u_bb = lca;
                    }
                }
            }
        }
        moved_any = true;
    }
    moved_any
}
