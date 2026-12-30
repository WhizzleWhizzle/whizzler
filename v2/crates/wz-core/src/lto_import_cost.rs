//! Instruction cost estimation for ThinLTO cross-CGU importing.
//!
//! ThinLTO import planning runs after `for_pre_lto` (or on raw MIR-lowered WZIR).
//! Compact runtime helpers (`parse_integer`, `parse_number`,
//! `format_escaped_str_contents`, `empty::Array::deserialize`) often have 40–90
//! hot instructions plus 100+ cold error/panic/grow instructions (calling local or
//! cross-partition `#[cold]` helpers, or ending in `Trap`/`Unreachable`). Counting
//! those cold blocks and pre-`Mem2Reg` local stack-slot ops at 100% weight pushes
//! small hot helpers over `max_normal`.

use rustc_hash::FxHashSet;
use wz_ir::{BlockId, CallTarget, FuncEntry, Function, InstFlags, Module, Opcode, ValueId};

pub(crate) type ImportModule<'a> = (
    &'a Module,
    &'a FxHashSet<wz_ir::DataId>,
    &'a rustc_hash::FxHashMap<wz_ir::FuncId, String>,
    &'a rustc_hash::FxHashMap<wz_ir::DataId, String>,
);

/// Collects names of all defined `#[cold]` functions across the in-memory ThinLTO modules.
pub(crate) fn collect_cold_symbols<'a>(
    mods: &[Option<ImportModule<'a>>],
) -> FxHashSet<&'a str> {
    let mut cold = FxHashSet::default();
    for mod_opt in mods {
        let Some((ir, _, _, _)) = *mod_opt else {
            continue;
        };
        for f in &ir.functions {
            if f.meta.cold {
                cold.insert(f.name.as_str());
            }
        }
    }
    cold
}

fn block_is_cold_for_import(
    src_ir: &Module,
    func: &Function,
    bi: usize,
    cold_syms: &FxHashSet<&str>,
) -> bool {
    let blk = &func.blocks[bi];
    if blk.cold {
        return true;
    }
    if blk.last_inst.is_valid()
        && matches!(
            func.insts[blk.last_inst.index()].op,
            Opcode::Trap | Opcode::Unreachable | Opcode::Resume
        )
    {
        return true;
    }
    for iid in func.block_insts(BlockId::from_usize(bi)) {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::Call | Opcode::TailCall | Opcode::Invoke)
            && let Some(cd) = func.aux_calls.get(inst.aux as usize)
            && let CallTarget::Direct(callee) = cd.target
        {
            match src_ir.func_index.get(callee.index()).copied() {
                Some(FuncEntry::Defined(fi)) => {
                    let cf = &src_ir.functions[fi as usize];
                    if cf.meta.cold || cold_syms.contains(cf.name.as_str()) {
                        return true;
                    }
                }
                Some(FuncEntry::Extern(ei)) => {
                    let name = src_ir.extern_funcs[ei as usize].name.as_str();
                    if cold_syms.contains(name) {
                        return true;
                    }
                }
                None => {}
            }
        }
    }
    false
}

fn slot_derived_values(func: &Function) -> Vec<bool> {
    let mut derived = vec![false; func.values.len()];
    let mut bases = vec![ValueId::INVALID; func.values.len()];
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            match inst.op {
                Opcode::AddrOfSlot => derived[inst.result.index()] = true,
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(&raw) = func.inst_raw_operands(inst).first() {
                        bases[inst.result.index()] = ValueId::new(raw);
                    }
                }
                _ => {}
            }
        }
    }

    // Each result has at most one base. Consume each edge once and cache the
    // root's provenance along the path, independent of block numbering.
    let mut path = Vec::new();
    for start in 0..bases.len() {
        let mut v = start;
        while bases[v].is_valid() {
            path.push(v);
            v = std::mem::replace(&mut bases[v], ValueId::INVALID).index();
        }
        while let Some(i) = path.pop() {
            derived[i] = derived[v];
        }
    }
    derived
}

fn cold_import_blocks(src_ir: &Module, func: &Function, cold_syms: &FxHashSet<&str>) -> Vec<bool> {
    let mut cold: Vec<_> = (0..func.blocks.len())
        .map(|bi| block_is_cold_for_import(src_ir, func, bi, cold_syms))
        .collect();
    if !cold.contains(&true) {
        return cold;
    }

    // Propagate one edge per round. Entry keeps only its direct classification.
    let mut pending = Vec::new();
    for _ in 0..4 {
        for (bi, blk) in func.blocks.iter().enumerate().skip(1) {
            if cold[bi] || !blk.last_inst.is_valid() {
                continue;
            }
            let succs = func.terminator_succs(&func.insts[blk.last_inst.index()]);
            if !succs.is_empty() && succs.iter().all(|s| cold[s.index()]) {
                pending.push(bi);
            }
        }
        if pending.is_empty() {
            break;
        }
        for bi in pending.drain(..) {
            cold[bi] = true;
        }
    }
    cold
}

/// Counts substantive IR instructions for ThinLTO import budgeting.
///
/// Zero-cost ops (`Const*`, `Lifetime*`, `Jump`, `Return`, `ExtractResult`,
/// `AddrOfSlot`, `AddrOfGlobal`) are skipped; non-volatile `Load`/`Store`/
/// `PtrOffset`/`Bitcast` ops on `AddrOfSlot`-derived pointers are discounted
/// (`1/8`) because `Mem2Reg`/`Sroa` eliminates them; instructions in cold/abort/
/// `#[cold]`-callee blocks are discounted (`1/4`).
pub(crate) fn count_import_insts(
    src_ir: &Module,
    func: &Function,
    cold_syms: &FxHashSet<&str>,
) -> usize {
    let slot_derived = slot_derived_values(func);
    let cold = cold_import_blocks(src_ir, func, cold_syms);
    let mut hot_non_slot = 0usize;
    let mut cold_non_slot = 0usize;
    let mut slot_ops = 0usize;

    for (bi, is_cold) in cold.into_iter().enumerate() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot
                | Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Jump
                | Opcode::Return
                | Opcode::ExtractResult
                | Opcode::AddrOfGlobal => {}
                Opcode::PtrOffset | Opcode::Bitcast => {
                    let ops = func.inst_raw_operands(&inst);
                    let base_is_slot = ops
                        .first()
                        .map(|&raw| ValueId::new(raw))
                        .is_some_and(|v| v.is_valid() && slot_derived[v.index()]);
                    if base_is_slot {
                        slot_ops += 1;
                    } else if is_cold {
                        cold_non_slot += 1;
                    } else {
                        hot_non_slot += 1;
                    }
                }
                Opcode::Load | Opcode::Store => {
                    let ops = func.inst_raw_operands(&inst);
                    let ptr_is_slot = !inst.flags.contains(InstFlags::VOLATILE)
                        && ops
                            .first()
                            .map(|&raw| ValueId::new(raw))
                            .is_some_and(|v| v.is_valid() && slot_derived[v.index()]);
                    if ptr_is_slot {
                        slot_ops += 1;
                    } else if is_cold {
                        cold_non_slot += 1;
                    } else {
                        hot_non_slot += 1;
                    }
                }
                _ => {
                    if is_cold {
                        cold_non_slot += 1;
                    } else {
                        hot_non_slot += 1;
                    }
                }
            }
        }
    }

    hot_non_slot + (cold_non_slot / 4) + (slot_ops / 8)
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, Signature, TypeId};
    use wz_target::TargetSpec;

    use super::count_import_insts;

    #[test]
    fn discounts_slot_uses_before_their_dominators_in_block_order() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("reverse_slots", vec![], vec![], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let slot = fb.create_slot(16, 8);
        let entry = fb.create_block();
        let uses = fb.create_block();
        let offset = fb.create_block();
        let def = fb.create_block();
        fb.switch_to_block(entry);
        fb.jump(def);
        fb.switch_to_block(def);
        let base = fb.addr_of_slot(slot);
        let eight = fb.const_int(TypeId::I64, 8);
        fb.jump(offset);
        fb.switch_to_block(offset);
        let field = fb.ptr_offset(base, eight);
        fb.jump(uses);
        fb.switch_to_block(uses);
        for _ in 0..4 {
            fb.store(field, eight, 8);
            let _ = fb.load(field, TypeId::I64, 8);
        }
        fb.ret(&[]);
        fb.finish();

        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        // One offset and eight memory operations cost 9 / 8.
        assert_eq!(count_import_insts(&m, f, &FxHashSet::default()), 1);
    }

    #[test]
    fn discounts_only_branches_with_all_cold_successors() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("errors", vec![TypeId::I64], vec![], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let mixed = fb.create_block();
        let setup = fb.create_block();
        let hot = fb.create_block();
        let err1 = fb.create_block();
        let err2 = fb.create_block();
        fb.switch_to_block(entry);
        fb.jump(mixed);
        fb.switch_to_block(mixed);
        let p = fb.param(0);
        let zero = fb.const_int(TypeId::I64, 0);
        let ok = fb.icmp(ICmpPred::Eq, p, zero);
        fb.branch(ok, hot, setup);
        fb.switch_to_block(hot);
        fb.ret(&[]);
        fb.switch_to_block(setup);
        let one = fb.const_int(TypeId::I64, 1);
        let first = fb.icmp(ICmpPred::Eq, p, one);
        fb.branch(first, err1, err2);
        fb.switch_to_block(err1);
        fb.trap(wz_ir::TrapCode::Abort);
        fb.switch_to_block(err2);
        fb.unreachable();
        fb.finish();

        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        // Mixed compare and branch cost 2. Setup and both exits cost 4 / 4.
        assert_eq!(count_import_insts(&m, f, &FxHashSet::default()), 3);
    }

    #[test]
    fn discounts_slot_traffic_and_cross_partition_cold_callee_blocks() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let cold_err = mb.declare_extern(
            "cross_cgu_cold_error",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "slot_heavy_helper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let slot = fb.create_slot(16, 8);
            let bb0 = fb.create_block();
            let bb_cold = fb.create_block();
            let bb_hot = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.param(0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let base = fb.addr_of_slot(slot);
            let field = fb.ptr_offset(base, c8);
            for _ in 0..16 {
                fb.store(base, p, 8);
                let v = fb.load(base, TypeId::I64, 8);
                fb.store(field, v, 8);
                let _ = fb.load(field, TypeId::I64, 8);
            }
            let cond = fb.icmp(ICmpPred::Eq, p, c0);
            fb.branch(cond, bb_cold, bb_hot);

            // Not marked `Block::cold`, but calls a cross-partition `#[cold]` extern.
            fb.switch_to_block(bb_cold);
            let mut acc = p;
            for _ in 0..19 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c8);
            }
            let er = fb.call(cold_err, &[acc], TypeId::I64, None, None).unwrap();
            fb.ret(&[er]);

            fb.switch_to_block(bb_hot);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, p, c8);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        let mut cold_syms: FxHashSet<&str> = FxHashSet::default();
        cold_syms.insert("cross_cgu_cold_error");

        // Hot non-slot = 3 (`icmp`, `br`, `add`), cold non-slot = 20 (`19 add + 1 call` -> 5),
        // slot ops = 65 (-> 8). Total = 16.
        assert_eq!(count_import_insts(&m, f, &cold_syms), 16);
    }
}
