//! Code sinking for entry-block hoisted address definitions (`AddrOfGlobal`,
//! `AddrOfSlot`, and constant-offset `PtrOffset`s thereof) into their lowest
//! common dominating use block when doing so reduces live register pressure
//! across hot loops without adding work to unconditional loop spines.

use rustc_hash::FxHashMap;
use wz_ir::{
    AsmOperandKind, BlockId, EhAux, Function, Inst, InstId, InstLink, Module, Opcode, ValueFlags,
    ValueId,
};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::const_int_of;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Sinks pure address materializations (`AddrOfGlobal`, `AddrOfSlot`, and constant-offset
/// `PtrOffset`s) out of outer/entry blocks into cold or conditional use blocks so cold
/// literals and panic metadata never occupy callee-saved registers across hot loops.
#[derive(Copy, Clone, Debug, Default)]
pub struct SinkColdDefsPass;

impl FunctionPass for SinkColdDefsPass {
    fn name(&self) -> &'static str {
        "sink-cold-defs"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        _cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.len() < 2 {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast pre-scan: skip CfgInfo/DomTree/LoopForest computation when no sinkable
        // address materialization exists in the function.
        let has_candidate = (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = &func.insts[iid.index()];
                inst.result.is_valid()
                    && matches!(
                        inst.op,
                        Opcode::AddrOfGlobal | Opcode::AddrOfSlot | Opcode::PtrOffset
                    )
            })
        });
        if !has_candidate {
            return Ok(PreservedAnalyses::ALL);
        }

        let (cfg, dom, loops) = analyses.cfg_dom_loops(func);

        let mut any_changed = false;

        // Up to 4 rounds so constant-offset `PtrOffset` children sink first and allow
        // their `AddrOfGlobal`/`AddrOfSlot` base producers to follow on the next round.
        for _ in 0..4 {
            if !sink_one_round(func, cfg, dom, loops) {
                break;
            }
            any_changed = true;
        }

        if any_changed {
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn sink_one_round(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    // 1. Collect candidate definitions first (reverse RPO + reverse block order via `prev`
    //    links) so we only track use blocks for candidate values (zero `n_vals`-sized vecs).
    let mut candidates: Vec<InstId> = Vec::new();
    let mut use_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    for &bb in cfg.rpo().iter().rev() {
        let mut iid = func.blocks[bb.index()].last_inst;
        while iid.is_valid() {
            let prev = func.inst_links[iid.index()].prev;
            let inst = &func.insts[iid.index()];
            if inst.result.is_valid() {
                let sinkable = match inst.op {
                    Opcode::AddrOfGlobal | Opcode::AddrOfSlot => true,
                    Opcode::PtrOffset => {
                        let ops = func.inst_raw_operands(inst);
                        ops.len() >= 2 && const_int_of(func, ValueId::new(ops[1])).is_some()
                    }
                    _ => false,
                };
                if sinkable {
                    candidates.push(iid);
                    use_blocks.entry(inst.result).or_default();
                }
            }
            iid = prev;
        }
    }
    if candidates.is_empty() {
        return false;
    }

    // 2. Collect all use blocks for candidate values in reachable blocks (zero Vec allocs per inst).
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(inst);
                let mut i = 0;
                while i + 1 < ops.len() {
                    let pred = BlockId::new(ops[i]);
                    let val = ValueId::new(ops[i + 1]);
                    if cfg.is_reachable(pred)
                        && let Some(ubs) = use_blocks.get_mut(&val)
                    {
                        ubs.push(pred);
                    }
                    i += 2;
                }
            } else if matches!(
                inst.op,
                Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad
            ) {
                // EH pads must remain the first non-Phi instruction in `bb`, so any
                // operand they use must be defined in a strict dominator of `bb`.
                let req_bb = dom.idom(bb).unwrap_or(bb);
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(req_bb);
                    }
                });
            } else {
                for_each_safe_inst_use(func, inst, |v| {
                    if let Some(ubs) = use_blocks.get_mut(&v) {
                        ubs.push(bb);
                    }
                });
            }
        }
    }

    let mut moved_any = false;
    let mut op_buf: Vec<ValueId> = Vec::with_capacity(4);
    for iid in candidates {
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

        // Compute lowest common dominator of all use blocks.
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

        // Never sink into the unconditional spine of a deeper loop; allow sinking when
        // loop depth does not increase OR when `lca` sits on a conditional/cold branch
        // inside the loop (does not dominate every latch of an enclosing deeper loop).
        let def_depth = loops.loop_depth(def_bb);
        let lca_depth = loops.loop_depth(lca);
        if lca_depth > def_depth && !is_cold_branch_in_loop(lca, def_depth, dom, loops) {
            continue;
        }

        // Find the safe insertion point in `lca`: after all Phis and EH pads, and
        // before the first non-Phi use in `lca` (or before the terminator).
        let Some(insert_before) = find_insert_point(func, lca, res) else {
            continue;
        };
        if insert_before == iid {
            continue;
        }

        // Verify every value operand of `iid` dominates the insertion point in `lca`.
        op_buf.clear();
        for_each_safe_inst_use(func, &inst, |v| op_buf.push(v));
        let operands_ok = op_buf.iter().all(|&op| {
            let Some(meta) = func.value_meta(op) else {
                return false;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return true;
            }
            let op_iid = InstId::new(meta.def);
            let op_bb = func.inst_links[op_iid.index()].block;
            if op_bb.is_invalid() {
                return false;
            }
            if op_bb == lca {
                appears_before(func, lca, op_iid, insert_before)
            } else {
                dom.dominates(op_bb, lca)
            }
        });
        if !operands_ok {
            continue;
        }

        move_inst_before(func, iid, insert_before);
        // Update operand use-block tracking so producers can sink into `lca` immediately.
        for &op in &op_buf {
            if let Some(ubs) = use_blocks.get_mut(&op) {
                for ub in ubs {
                    if *ub == def_bb {
                        *ub = lca;
                        break;
                    }
                }
            }
        }
        moved_any = true;
    }

    moved_any
}

/// Returns `true` when `lca` (which has `loop_depth > def_depth`) does NOT dominate
/// all backedge latches of every enclosing loop deeper than `def_depth` — i.e., `lca`
/// executes only on a conditional/cold branch inside the loop rather than every iteration.
fn is_cold_branch_in_loop(
    lca: BlockId,
    def_depth: u16,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut cur = loops.loop_of(lca);
    let mut checked_any = false;
    while let Some(lid) = cur {
        let lp = loops.get(lid);
        if lp.depth <= def_depth {
            break;
        }
        checked_any = true;
        // If `lca` dominates all latches of this loop, it is on the unconditional hot
        // spine (executes on every loop iteration) -> keep the def hoisted!
        if lp.latches.iter().all(|&latch| dom.dominates(lca, latch)) {
            return false;
        }
        cur = lp.parent;
    }
    checked_any
}

fn dom_lca(dom: &DomTree, mut a: BlockId, b: BlockId) -> BlockId {
    if a == b {
        return a;
    }
    if a.is_invalid() || b.is_invalid() {
        return BlockId::INVALID;
    }
    // Walk `a` up the dominator tree until it dominates `b`.
    let mut steps = 0usize;
    while !dom.dominates(a, b) {
        let Some(idom) = dom.idom(a) else {
            return BlockId::INVALID;
        };
        if idom == a || idom.is_invalid() || steps > 10_000 {
            return BlockId::INVALID;
        }
        a = idom;
        steps += 1;
    }
    a
}

fn find_insert_point(func: &Function, bb: BlockId, val: ValueId) -> Option<InstId> {
    let mut first_valid: Option<InstId> = None;
    let mut last_inst: Option<InstId> = None;
    for iid in func.block_insts(bb) {
        last_inst = Some(iid);
        let inst = &func.insts[iid.index()];
        match inst.op {
            Opcode::Phi => {
                continue;
            }
            Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad => {
                if inst_uses_val(func, inst, val) {
                    // Cannot insert before an EH pad, so `val` cannot be sunk into `bb`.
                    return None;
                }
                continue;
            }
            Opcode::CatchSwitch => {
                // CatchSwitch is the block's sole terminator and cannot be preceded by ordinary ops.
                return None;
            }
            _ => {
                if first_valid.is_none() {
                    first_valid = Some(iid);
                }
                if inst_uses_val(func, inst, val) {
                    return Some(iid);
                }
            }
        }
    }
    // No direct non-Phi use in `bb`: insert right before the terminator (provided `bb`
    // has a valid non-CatchSwitch terminator).
    let term = last_inst?;
    if matches!(
        func.insts[term.index()].op,
        Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
    ) {
        return None;
    }
    first_valid.map(|_| term)
}

fn appears_before(func: &Function, bb: BlockId, a: InstId, b: InstId) -> bool {
    for iid in func.block_insts(bb) {
        if iid == a {
            return true;
        }
        if iid == b {
            return false;
        }
    }
    false
}

fn move_inst_before(func: &mut Function, inst_id: InstId, before: InstId) {
    func.unlink_inst(inst_id);
    let bb = func.inst_links[before.index()].block;
    let prev = func.inst_links[before.index()].prev;
    func.inst_links[inst_id.index()] = InstLink {
        prev,
        next: before,
        block: bb,
    };
    func.inst_links[before.index()].prev = inst_id;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = inst_id;
    } else {
        func.blocks[bb.index()].first_inst = inst_id;
    }
}

#[inline]
fn inst_uses_val(func: &Function, inst: &Inst, target: ValueId) -> bool {
    let mut found = false;
    for_each_safe_inst_use(func, inst, |v| {
        if v == target {
            found = true;
        }
    });
    found
}

fn for_each_safe_inst_use(func: &Function, inst: &Inst, mut f: impl FnMut(ValueId)) {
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
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap => {}
        Opcode::Branch | Opcode::Switch => {
            if let Some(&w) = ops.first() {
                f(ValueId::new(w));
            }
        }
        Opcode::Phi => {
            let mut i = 1;
            while i < ops.len() {
                f(ValueId::new(ops[i]));
                i += 2;
            }
        }
        Opcode::Invoke => {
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
        Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&w) = ops.first() {
                f(ValueId::new(w));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            for &w in ops.iter().take(2) {
                f(ValueId::new(w));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for &w in ops.iter().take(3) {
                f(ValueId::new(w));
            }
        }
        Opcode::LandingPad => {}
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                parent_pad: Some(p),
                ..
            }) = func.aux_eh.get(inst.aux as usize)
            {
                f(*p);
            }
        }
        Opcode::CatchRet | Opcode::CleanupRet => {
            if let Some(&w) = ops.first() {
                f(ValueId::new(w));
            }
        }
        Opcode::InlineAsm => {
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
        _ => {
            for &w in ops {
                f(ValueId::new(w));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{DataSection, ICmpPred, ModuleBuilder, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn sink_cold_defs_sinks_conditional_branch_addr_but_keeps_loop_spine_hoisted() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let hot_data = mb.add_data("HOT_TBL", 1, DataSection::Rodata, vec![1, 2, 3, 4]);
        let cold_data = mb.add_data("COLD_LIT", 1, DataSection::Rodata, vec![9, 9]);
        let fid = mb.declare_function(
            "loop_with_cold_arm",
            vec![TypeId::I64],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        let (bb0, bb_loop, bb_cold, bb_latch, bb_exit);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            [bb0, bb_loop, bb_cold, bb_latch, bb_exit] = std::array::from_fn(|_| fb.create_block());

            fb.switch_to_block(bb0);
            let [p_hot, p_cold] = [hot_data, cold_data].map(|d| fb.addr_of_data(d));
            let [zero, one, mask3] = [0u128, 1, 3].map(|v| fb.const_int(TypeId::I64, v));
            let two = fb.const_int(TypeId::I8, 2);
            fb.jump(bb_loop);

            fb.switch_to_block(bb_loop);
            let (i_phi_inst, i_phi) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            let idx = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, i_phi, mask3);
            let elem_ptr = fb.ptr_offset(p_hot, idx);
            let v = fb.load(elem_ptr, TypeId::I8, 1);
            let is_cold = fb.icmp(ICmpPred::Eq, v, two);
            fb.branch(is_cold, bb_cold, bb_latch);

            fb.switch_to_block(bb_cold);
            let cv = fb.load(p_cold, TypeId::I8, 1);
            fb.ret(&[cv]);

            fb.switch_to_block(bb_latch);
            let next_i = fb.add(i_phi, one);
            let cont = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.branch(cont, bb_loop, bb_exit);

            fb.switch_to_block(bb_exit);
            fb.ret(&[v]);

            fb.add_phi_incoming(i_phi_inst, bb_latch, next_i);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .expect("SinkColdDefsPass must succeed");
        verify_module(&module).expect("module after SinkColdDefsPass must verify");

        let f = module.defined_func(fid).unwrap();
        let bb0_globals: Vec<u32> = f
            .block_insts(bb0)
            .filter_map(|iid| {
                let inst = f.insts[iid.index()];
                (inst.op == Opcode::AddrOfGlobal).then(|| f.inst_raw_operands(&inst)[0])
            })
            .collect();
        let cold_globals: Vec<u32> = f
            .block_insts(bb_cold)
            .filter_map(|iid| {
                let inst = f.insts[iid.index()];
                (inst.op == Opcode::AddrOfGlobal).then(|| f.inst_raw_operands(&inst)[0])
            })
            .collect();
        assert_eq!(bb0_globals, vec![hot_data.raw()], "hot loop-spine global must remain hoisted in bb0");
        assert_eq!(cold_globals, vec![cold_data.raw()], "cold branch global must sink into bb_cold");
    }

    #[test]
    fn sink_cold_defs_does_not_sink_catchpad_operand_after_catchpad() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let type_desc = mb.add_data("SEH_TYPE_DESC", 8, DataSection::Rodata, vec![0; 16]);
        let may_throw = mb.declare_extern(
            "may_throw",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let fid = mb.declare_function(
            "seh_catchpad_sink",
            vec![],
            vec![TypeId::I32],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_cont = fb.create_block();
            let bb_cs = fb.create_block();
            let bb_cp = fb.create_block();
            let bb_merge = fb.create_block();

            fb.switch_to_block(bb0);
            let td_ptr = fb.addr_of_data(type_desc);
            let catch_slot = fb.create_slot(8, 8);
            let catch_ptr = fb.addr_of_slot(catch_slot);
            let zero = fb.const_int(TypeId::I32, 0);
            let one = fb.const_int(TypeId::I32, 1);
            fb.invoke(may_throw, &[], TypeId::VOID, bb_cont, bb_cs, None, None);

            fb.switch_to_block(bb_cont);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_cs);
            let (_, cs_tok) = fb.catch_switch(None, vec![bb_cp], None);

            fb.switch_to_block(bb_cp);
            let (_, cp_tok) = fb.catch_pad(cs_tok, &[td_ptr, zero, catch_ptr]);
            fb.catch_ret(cp_tok, bb_merge);

            fb.switch_to_block(bb_merge);
            let (_, res) = fb.phi(TypeId::I32, &[(bb_cont, zero), (bb_cp, one)]);
            fb.ret(&[res]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).expect("initial SEH IR must verify");
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        SinkColdDefsPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .expect("SinkColdDefsPass must succeed on SEH catchpad");
        verify_module(&module).expect("SEH module after SinkColdDefsPass must verify");
    }
}
