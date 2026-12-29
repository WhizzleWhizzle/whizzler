use super::*;

pub(super) fn merge_return_lane(
    caller: &mut Function,
    cont_bb: BlockId,
    ty: TypeId,
    ret_edges: &[(BlockId, Vec<ValueId>)],
    lane: usize,
) -> ValueId {
    if ret_edges.is_empty() {
        // Callee never returns (unreachable continuation): materialize undef at top of `cont_bb`.
        let next_iid = caller.insts.len() as u32;
        let vid = caller.alloc_value(next_iid, ty, ValueFlags::NONE);
        let inst = Inst {
            op: Opcode::ConstUndef,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: 0,
            ops_len: 0,
            result: vid,
        };
        insert_at_block_top(caller, cont_bb, inst);
        vid
    } else if ret_edges.len() == 1 {
        ret_edges[0].1[lane]
    } else {
        let mut words = Vec::with_capacity(ret_edges.len() * 2);
        for (pred_bb, vals) in ret_edges {
            words.push(pred_bb.raw());
            words.push(vals[lane].raw());
        }
        let (ops_start, ops_len) = caller.push_operands(&words);
        let all_nonnull = ty == TypeId::PTR
            && ret_edges.iter().all(|(_, vals)| {
                let v = vals[lane];
                caller.value_meta(v).is_some_and(|m| {
                    m.flags.contains(ValueFlags::NON_NULL)
                        || (!m.flags.contains(ValueFlags::IS_PARAM)
                            && caller
                                .insts
                                .get(m.def as usize)
                                .is_some_and(|i| i.op == Opcode::AddrOfSlot))
                })
            });
        let flags = if all_nonnull {
            ValueFlags::NON_NULL
        } else {
            ValueFlags::NONE
        };
        let next_iid = caller.insts.len() as u32;
        let vid = caller.alloc_value(next_iid, ty, flags);
        let phi = Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start,
            ops_len,
            result: vid,
        };
        insert_at_block_top(caller, cont_bb, phi);
        vid
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn clone_inst(
    caller: &mut Function,
    callee: &Function,
    cinst: &Inst,
    val_map: &[ValueId],
    block_map: &[BlockId],
    slot_map: &[SlotId],
    unwind_dest: Option<BlockId>,
    caller_pad: Option<ValueId>,
    callee_pad_parents: &FxHashMap<ValueId, Option<ValueId>>,
) -> (Inst, bool) {
    let new_res = if cinst.result.is_valid() {
        val_map[cinst.result.index()]
    } else {
        ValueId::INVALID
    };
    let ops = callee.inst_raw_operands(cinst);
    let map_v = |w: u32| val_map[ValueId::new(w).index()].raw();
    let map_b = |w: u32| block_map[BlockId::new(w).index()].raw();
    let map_s = |w: u32| slot_map[SlotId::new(w).index()].raw();
    let mut wired_to_caller_unwind = false;

    let inst = match cinst.op {
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
            let cidx = caller.aux_consts.len() as u32;
            caller
                .aux_consts
                .push(callee.aux_consts[cinst.ops_start as usize]);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start: cidx,
                ops_len: 0,
                aux: cinst.aux,
            }
        }
        Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::Fence
        | Opcode::Unreachable
        | Opcode::Trap => Inst {
            op: cinst.op,
            flags: cinst.flags,
            result: new_res,
            ops_start: 0,
            ops_len: 0,
            aux: cinst.aux,
        },
        Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            let (ops_start, ops_len) = caller.push_operands(&[map_s(ops[0])]);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::AddrOfGlobal => {
            let (ops_start, ops_len) = caller.push_operands(&[ops[0]]);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::Jump => {
            let (ops_start, ops_len) = caller.push_operands(&[map_b(ops[0])]);
            Inst {
                op: Opcode::Jump,
                flags: cinst.flags,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::Branch => {
            let (ops_start, ops_len) =
                caller.push_operands(&[map_v(ops[0]), map_b(ops[1]), map_b(ops[2])]);
            Inst {
                op: Opcode::Branch,
                flags: cinst.flags,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::Switch => {
            let (ops_start, ops_len) = caller.push_operands(&[map_v(ops[0]), map_b(ops[1])]);
            let old_sw = &callee.aux_switches[cinst.aux as usize];
            let new_cases = old_sw
                .cases
                .iter()
                .map(|&(k, b)| (k, block_map[b.index()]))
                .collect();
            let sw_idx = caller.aux_switches.len() as u16;
            caller.aux_switches.push(SwitchData { cases: new_cases });
            Inst {
                op: Opcode::Switch,
                flags: cinst.flags,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: sw_idx,
            }
        }
        Opcode::Phi => {
            let mut words = Vec::with_capacity(ops.len());
            let mut i = 0;
            while i + 1 < ops.len() {
                words.push(map_b(ops[i]));
                words.push(map_v(ops[i + 1]));
                i += 2;
            }
            let (ops_start, ops_len) = caller.push_operands(&words);
            Inst {
                op: Opcode::Phi,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::Call | Opcode::IndirectCall => {
            let words: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            let (ops_start, ops_len) = caller.push_operands(&words);
            let mut cd = callee.aux_calls[cinst.aux as usize].clone();
            cd.funclet = cd.funclet.map(|tok| val_map[tok.index()]).or(caller_pad);
            let call_idx = caller.aux_calls.len() as u16;
            caller.aux_calls.push(cd);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: call_idx,
            }
        }
        Opcode::Invoke => {
            let mut words = Vec::with_capacity(ops.len());
            if ops.len() >= 2 {
                words.push(map_b(ops[0]));
                words.push(map_b(ops[1]));
                for &w in &ops[2..] {
                    words.push(map_v(w));
                }
            }
            let (ops_start, ops_len) = caller.push_operands(&words);
            let mut cd = callee.aux_calls[cinst.aux as usize].clone();
            cd.funclet = cd.funclet.map(|tok| val_map[tok.index()]).or(caller_pad);
            let call_idx = caller.aux_calls.len() as u16;
            caller.aux_calls.push(cd);
            Inst {
                op: Opcode::Invoke,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: call_idx,
            }
        }
        Opcode::CatchSwitch => {
            let (new_parent, new_handlers, new_unwind) = match &callee.aux_eh[cinst.aux as usize] {
                EhAux::CatchSwitch {
                    parent_pad,
                    handlers,
                    unwind_dest: src_unwind,
                } => {
                    let mapped_parent = parent_pad.map(|p| val_map[p.index()]).or(caller_pad);
                    let mapped_handlers =
                        handlers.iter().map(|h| block_map[h.index()]).collect();
                    let mapped_unwind = match src_unwind {
                        Some(u) => Some(block_map[u.index()]),
                        None if parent_pad.is_none() && unwind_dest.is_some() => {
                            wired_to_caller_unwind = true;
                            unwind_dest
                        }
                        None => None,
                    };
                    (mapped_parent, mapped_handlers, mapped_unwind)
                }
                _ => unreachable!("CatchSwitch aux must be EhAux::CatchSwitch"),
            };
            let eh_idx = caller.aux_eh.len() as u16;
            caller.aux_eh.push(EhAux::CatchSwitch {
                parent_pad: new_parent,
                handlers: new_handlers,
                unwind_dest: new_unwind,
            });
            Inst {
                op: Opcode::CatchSwitch,
                flags: cinst.flags,
                result: new_res,
                ops_start: 0,
                ops_len: 0,
                aux: eh_idx,
            }
        }
        Opcode::CatchPad => {
            let words: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            let (ops_start, ops_len) = caller.push_operands(&words);
            Inst {
                op: Opcode::CatchPad,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::CleanupPad => {
            let (flags, words): (InstFlags, Vec<u32>) =
                if !cinst.flags.contains(InstFlags::HAS_PARENT_PAD)
                    && let Some(cpad) = caller_pad
                {
                    let mut w = Vec::with_capacity(ops.len() + 1);
                    w.push(cpad.raw());
                    w.extend(ops.iter().map(|&v| map_v(v)));
                    (
                        InstFlags(cinst.flags.raw() | InstFlags::HAS_PARENT_PAD.raw()),
                        w,
                    )
                } else {
                    (cinst.flags, ops.iter().map(|&w| map_v(w)).collect())
                };
            let (ops_start, ops_len) = caller.push_operands(&words);
            Inst {
                op: Opcode::CleanupPad,
                flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::CatchRet => {
            let (ops_start, ops_len) = caller.push_operands(&[map_v(ops[0]), map_b(ops[1])]);
            Inst {
                op: Opcode::CatchRet,
                flags: cinst.flags,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::CleanupRet => {
            let orig_pad = ValueId::new(ops[0]);
            if cinst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                let (ops_start, ops_len) = caller.push_operands(&[map_v(ops[0]), map_b(ops[1])]);
                Inst {
                    op: Opcode::CleanupRet,
                    flags: cinst.flags,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: cinst.aux,
                }
            } else if caller_pad.is_none()
                && let Some(u_bb) = unwind_dest
                && callee_pad_parents.get(&orig_pad).copied().flatten().is_none()
            {
                wired_to_caller_unwind = true;
                let (ops_start, ops_len) = caller.push_operands(&[map_v(ops[0]), u_bb.raw()]);
                Inst {
                    op: Opcode::CleanupRet,
                    flags: InstFlags(cinst.flags.raw() | InstFlags::HAS_UNWIND_DEST.raw()),
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: cinst.aux,
                }
            } else {
                let (ops_start, ops_len) = caller.push_operands(&[map_v(ops[0])]);
                Inst {
                    op: Opcode::CleanupRet,
                    flags: cinst.flags,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: cinst.aux,
                }
            }
        }
        Opcode::LandingPad => {
            let eh_idx = caller.aux_eh.len() as u16;
            caller.aux_eh.push(callee.aux_eh[cinst.aux as usize].clone());
            Inst {
                op: Opcode::LandingPad,
                flags: cinst.flags,
                result: new_res,
                ops_start: 0,
                ops_len: 0,
                aux: eh_idx,
            }
        }
        Opcode::Load | Opcode::AtomicLoad => {
            let (ops_start, ops_len) = caller.push_operands(&[map_v(ops[0]), ops[1]]);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
            let (ops_start, ops_len) =
                caller.push_operands(&[map_v(ops[0]), map_v(ops[1]), ops[2]]);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::AtomicWait
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            let (ops_start, ops_len) =
                caller.push_operands(&[map_v(ops[0]), map_v(ops[1]), map_v(ops[2]), ops[3]]);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
        Opcode::VecShuffle => {
            let words: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            let (ops_start, ops_len) = caller.push_operands(&words);
            let shuf_idx = caller.aux_shuffles.len() as u16;
            caller
                .aux_shuffles
                .push(callee.aux_shuffles[cinst.aux as usize]);
            Inst {
                op: Opcode::VecShuffle,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: shuf_idx,
            }
        }
        Opcode::SveOp => {
            let words: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            let (ops_start, ops_len) = caller.push_operands(&words);
            let sve_idx = caller.aux_sve.len() as u16;
            caller
                .aux_sve
                .push(callee.aux_sve[cinst.aux as usize].clone());
            Inst {
                op: Opcode::SveOp,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: sve_idx,
            }
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            let mut asm = callee.aux_asm[cinst.aux as usize].clone();
            for op in &mut asm.operands {
                match op {
                    AsmOperandKind::In { value, .. }
                    | AsmOperandKind::InOut {
                        in_value: value, ..
                    }
                    | AsmOperandKind::InLateOut {
                        in_value: value, ..
                    } => {
                        *value = val_map[value.index()];
                    }
                    _ => {}
                }
            }
            let asm_idx = caller.aux_asm.len() as u16;
            caller.aux_asm.push(asm);
            let (ops_start, ops_len) = if cinst.op == Opcode::InlineAsmBr {
                let words: Vec<u32> = ops
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| {
                        if i == 0 && w == BlockId::INVALID.raw() {
                            w
                        } else {
                            map_b(w)
                        }
                    })
                    .collect();
                caller.push_operands(&words)
            } else {
                (0, 0)
            };
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: asm_idx,
            }
        }
        _ => {
            let words: Vec<u32> = ops.iter().map(|&w| map_v(w)).collect();
            let (ops_start, ops_len) = caller.push_operands(&words);
            Inst {
                op: cinst.op,
                flags: cinst.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: cinst.aux,
            }
        }
    };
    (inst, wired_to_caller_unwind)
}

pub(super) fn rewrite_phi_pred_multi(
    func: &mut Function,
    bb: BlockId,
    old_pred: BlockId,
    new_preds: &[BlockId],
) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in phis {
        let inst = func.insts[pid.index()];
        let ops = func.inst_raw_operands(&inst);
        let mut words = Vec::with_capacity(ops.len() + new_preds.len() * 2);
        let mut changed = false;
        let mut i = 0;
        while i + 1 < ops.len() {
            if ops[i] == old_pred.raw() {
                changed = true;
                for &np in new_preds {
                    words.push(np.raw());
                    words.push(ops[i + 1]);
                }
            } else {
                words.push(ops[i]);
                words.push(ops[i + 1]);
            }
            i += 2;
        }
        if changed {
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[pid.index()].ops_start = ops_start;
            func.insts[pid.index()].ops_len = ops_len;
        }
    }
}

/// Replaces unreachable blocks (such as dead `LandingPad` blocks whose last `Invoke` was
/// inlined as a leaf) with a bare `Unreachable` terminator and strips their incoming edges
/// from reachable Phis so EH verifier invariants always hold.
#[allow(dead_code)]
pub(super) fn prune_unreachable_blocks(func: &mut Function) {
    if func.blocks.is_empty() {
        return;
    }
    let cfg = crate::analysis::CfgInfo::compute(func);
    let mut any_dead = false;
    for bi in 1..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if cfg.is_reachable(bb) {
            continue;
        }
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        if insts.len() == 1 && func.insts[insts[0].index()].op == Opcode::Unreachable {
            continue;
        }
        any_dead = true;
        for iid in insts {
            unlink_inst_clean(func, iid);
        }
        func.append_inst(
            bb,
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
    if !any_dead {
        return;
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        let phis: Vec<InstId> = func
            .block_insts(bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for pid in phis {
            let inst = func.insts[pid.index()];
            let ops = func.inst_raw_operands(&inst);
            let mut words = Vec::with_capacity(ops.len());
            let mut changed = false;
            let mut i = 0;
            while i + 1 < ops.len() {
                let pred = BlockId::new(ops[i]);
                if cfg.is_reachable(pred) {
                    words.push(ops[i]);
                    words.push(ops[i + 1]);
                } else {
                    changed = true;
                }
                i += 2;
            }
            if changed {
                let (ops_start, ops_len) = func.push_operands(&words);
                func.insts[pid.index()].ops_start = ops_start;
                func.insts[pid.index()].ops_len = ops_len;
            }
        }
    }
}

pub(super) fn ensure_tier_slot(tiers: &mut Vec<Tier>, bb: BlockId, tier: Tier) {
    if bb.index() >= tiers.len() {
        tiers.resize(bb.index() + 1, Tier::Default);
    }
    tiers[bb.index()] = tier;
}

pub(super) fn append_jump(func: &mut Function, bb: BlockId, target: BlockId) {
    let (ops_start, ops_len) = func.push_operands(&[target.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

pub(super) fn insert_at_block_top(func: &mut Function, bb: BlockId, inst: Inst) -> InstId {
    let first = func.blocks[bb.index()].first_inst;
    if first.is_valid() {
        func.insert_inst_before(first, inst)
    } else {
        func.append_inst(bb, inst)
    }
}

pub(super) fn move_inst_to_block_end(func: &mut Function, iid: InstId, dst_bb: BlockId) {
    func.unlink_inst(iid);
    let prev = func.blocks[dst_bb.index()].last_inst;
    func.inst_links[iid.index()] = InstLink {
        prev,
        next: InstId::INVALID,
        block: dst_bb,
    };
    if prev.is_valid() {
        func.inst_links[prev.index()].next = iid;
    } else {
        func.blocks[dst_bb.index()].first_inst = iid;
    }
    func.blocks[dst_bb.index()].last_inst = iid;
}

