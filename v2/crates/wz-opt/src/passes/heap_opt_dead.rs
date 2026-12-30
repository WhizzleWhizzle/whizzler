//! Standalone dead SSA heap-allocation (`___rust_alloc` / `___rust_alloc_zeroed`) elimination
//! for `HeapOptPass`. Removes unused constant-size allocations whose pointers never escape or
//! get read (for example, a scratch buffer left dead after `ConstSpecializePass` folds away
//! the branch that used it).

use rustc_hash::FxHashSet;
use wz_ir::{
    CallTarget, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use super::{
    call_arg_slice, collect_live_insts, const_dangling_ptr_align, insert_const_int_before,
    inst_uses_any, neutralize_void_call_or_invoke,
};
use crate::analysis::{AllocatorKind, classify_callee_allocator};
use crate::passes::util::{const_int_of, replace_all_uses_with, unlink_inst_clean};

const MAX_DEAD_ALLOC_BYTES: u64 = 16 * 1024 * 1024;

pub(super) fn eliminate_dead_ssa_allocs(func: &mut Function, module: &Module) -> bool {
    eliminate_dead_ssa_allocs_with(func, |cid| classify_callee_allocator(module, cid))
}

pub(crate) fn eliminate_dead_ssa_allocs_with(
    func: &mut Function,
    classify: impl Fn(FuncId) -> Option<AllocatorKind>,
) -> bool {
    let live_insts = collect_live_insts(func);
    let mut alloc_cands: Vec<(InstId, ValueId, u64)> = Vec::new();
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if !matches!(inst.op, Opcode::Call | Opcode::Invoke) || inst.result.is_invalid() {
            continue;
        }
        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
            continue;
        };
        let CallTarget::Direct(callee_id) = cd.target else {
            continue;
        };
        if !matches!(
            classify(callee_id),
            Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
        ) {
            continue;
        }
        let args = call_arg_slice(func, &inst);
        if args.len() < 2 {
            continue;
        }
        let Some((sz, _)) = const_int_of(func, ValueId::new(args[0])) else {
            continue;
        };
        let Some((al, _)) = const_int_of(func, ValueId::new(args[1])) else {
            continue;
        };
        let Ok(sz64) = u64::try_from(sz) else {
            continue;
        };
        let Ok(al64) = u64::try_from(al) else {
            continue;
        };
        if sz64 == 0
            || sz64 > MAX_DEAD_ALLOC_BYTES
            || !al64.is_power_of_two()
            || al64 > 4096
        {
            continue;
        }
        alloc_cands.push((iid, inst.result, al64));
    }
    if alloc_cands.is_empty() {
        return false;
    }

    let mut any_changed = false;
    for (alloc_iid, alloc_val, align) in alloc_cands {
        if !func.inst_links[alloc_iid.index()].block.is_valid() {
            continue;
        }
        let live_now = collect_live_insts(func);
        let mut heap_ptrs: FxHashSet<ValueId> = FxHashSet::default();
        heap_ptrs.insert(alloc_val);
        let mut changed_hp = true;
        while changed_hp {
            changed_hp = false;
            for &iid in &live_now {
                let inst = func.insts[iid.index()];
                if inst.result.is_invalid() || heap_ptrs.contains(&inst.result) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast
                        if !ops.is_empty() && heap_ptrs.contains(&ValueId::new(ops[0])) =>
                    {
                        heap_ptrs.insert(inst.result);
                        changed_hp = true;
                    }
                    Opcode::Select if ops.len() >= 3 => {
                        let t = ValueId::new(ops[1]);
                        let fv = ValueId::new(ops[2]);
                        let t_in = heap_ptrs.contains(&t);
                        let f_in = heap_ptrs.contains(&fv);
                        if (t_in || (f_in && const_dangling_ptr_align(func, t).is_some()))
                            && (f_in || const_dangling_ptr_align(func, fv).is_some())
                        {
                            heap_ptrs.insert(inst.result);
                            changed_hp = true;
                        }
                    }
                    Opcode::Phi => {
                        let mut any_in = false;
                        let mut all_ok = true;
                        for (_, inc) in func.phi_incomings(&inst) {
                            if inc == inst.result || heap_ptrs.contains(&inc) {
                                any_in = true;
                            } else if const_dangling_ptr_align(func, inc).is_none() {
                                all_ok = false;
                                break;
                            }
                        }
                        if any_in && all_ok {
                            heap_ptrs.insert(inst.result);
                            changed_hp = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut dead_mem_ops: Vec<InstId> = Vec::new();
        let mut oom_p2is: Vec<ValueId> = Vec::new();
        let mut dealloc_calls: Vec<InstId> = Vec::new();
        let mut ok = true;
        for &iid in &live_now {
            let inst = func.insts[iid.index()];
            if !inst_uses_any(func, &inst, |u| heap_ptrs.contains(&u)) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::Select | Opcode::Phi
                    if heap_ptrs.contains(&inst.result) => {}
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    if heap_ptrs.contains(&dst) && !heap_ptrs.contains(&val) {
                        dead_mem_ops.push(iid);
                    } else {
                        ok = false;
                        break;
                    }
                }
                Opcode::Memset if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                    if heap_ptrs.contains(&ValueId::new(ops[0])) {
                        dead_mem_ops.push(iid);
                    } else {
                        ok = false;
                        break;
                    }
                }
                Opcode::PtrToInt if inst.result.is_valid() => {
                    oom_p2is.push(inst.result);
                }
                Opcode::ICmp if ops.len() >= 2 => {
                    let pred = ICmpPred::from_u16(inst.aux);
                    let lhs = ValueId::new(ops[0]);
                    let rhs = ValueId::new(ops[1]);
                    let is_null = |v: ValueId| {
                        let Some(m) = func.value_meta(v) else {
                            return false;
                        };
                        !m.flags.contains(ValueFlags::IS_PARAM)
                            && (func.insts[m.def as usize].op == Opcode::ConstZero
                                || const_int_of(func, v).is_some_and(|(c, _)| c == 0))
                    };
                    if !(matches!(pred, Some(ICmpPred::Eq | ICmpPred::Ne))
                        && ((heap_ptrs.contains(&lhs) && is_null(rhs))
                            || (heap_ptrs.contains(&rhs) && is_null(lhs))))
                    {
                        ok = false;
                        break;
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                        ok = false;
                        break;
                    };
                    let CallTarget::Direct(callee_id) = cd.target else {
                        ok = false;
                        break;
                    };
                    let args = call_arg_slice(func, &inst);
                    if classify(callee_id) == Some(AllocatorKind::Dealloc)
                        && !args.is_empty()
                        && heap_ptrs.contains(&ValueId::new(args[0]))
                        && args.iter().skip(1).all(|&w| !heap_ptrs.contains(&ValueId::new(w)))
                    {
                        dealloc_calls.push(iid);
                    } else {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || dealloc_calls.is_empty() {
            continue;
        }
        for &p2i in &oom_p2is {
            for &iid in &live_now {
                let inst = func.insts[iid.index()];
                if !inst_uses_any(func, &inst, |u| u == p2i) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                let ok_cmp = inst.op == Opcode::ICmp
                    && ops.len() >= 2
                    && matches!(ICmpPred::from_u16(inst.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
                    && ((ValueId::new(ops[0]) == p2i
                        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 0))
                        || (ValueId::new(ops[1]) == p2i
                            && const_int_of(func, ValueId::new(ops[0]))
                                .is_some_and(|(c, _)| c == 0)));
                if !ok_cmp {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }

        // Replace `alloc` with non-null aligned dangling pointer `IntToPtr(align)`,
        // drop dead stores/memsets, and neutralize dealloc calls.
        let al_i = insert_const_int_before(func, alloc_iid, TypeId::I64, u128::from(align));
        let (ops_start, ops_len) = func.push_operands(&[al_i.raw()]);
        let dummy_v = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
        let dummy_iid = func.insert_inst_before(
            alloc_iid,
            Inst {
                op: Opcode::IntToPtr,
                flags: InstFlags::NONE,
                result: dummy_v,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        func.values[dummy_v.index()].def = dummy_iid.raw();
        replace_all_uses_with(func, alloc_val, dummy_v);
        neutralize_void_call_or_invoke(func, alloc_iid);
        for iid in dead_mem_ops {
            if func.inst_links[iid.index()].block.is_valid() {
                unlink_inst_clean(func, iid);
            }
        }
        for iid in dealloc_calls {
            if func.inst_links[iid.index()].block.is_valid() {
                neutralize_void_call_or_invoke(func, iid);
            }
        }
        any_changed = true;
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::super::HeapOptPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        BlockId, CallTarget, ICmpPred, ModuleBuilder, Opcode, Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn eliminates_dead_ssa_alloc_zeroed_dealloc_pair() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let allocz = mb.declare_extern(
            "__rust_alloc_zeroed",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let oom = mb.declare_extern(
            "__rust_alloc_error_handler",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let f = mb.declare_function(
            "unused_buf",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f);
            let [entry, ok_bb, oom_bb] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let sz = b.const_int(TypeId::I64, 32768);
            let al = b.const_int(TypeId::I64, 8);
            let zero = b.const_zero(TypeId::PTR);
            let p = b.call(allocz, &[sz, al], TypeId::PTR, None, None).unwrap();
            let is_null = b.icmp(ICmpPred::Eq, p, zero);
            b.branch(is_null, oom_bb, ok_bb);
            b.switch_to_block(oom_bb);
            b.call(oom, &[sz, al], TypeId::VOID, None, None);
            b.unreachable();
            b.switch_to_block(ok_bb);
            b.call(dealloc, &[p, sz, al], TypeId::VOID, None, None);
            b.ret(&[b.param(0)]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let fd = m.defined_func(f).unwrap();
        let calls: usize = (0..fd.blocks.len())
            .map(|bi| {
                fd.block_insts(BlockId::from_usize(bi))
                    .filter(|&iid| {
                        let ins = fd.insts[iid.index()];
                        ins.op == Opcode::Call
                            && fd.aux_calls.get(ins.aux as usize).is_some_and(|cd| {
                                matches!(cd.target, CallTarget::Direct(cid) if cid == allocz || cid == dealloc)
                            })
                    })
                    .count()
            })
            .sum();
        assert_eq!(calls, 0, "dead SSA alloc_zeroed + dealloc pair must be eliminated");
    }
}
