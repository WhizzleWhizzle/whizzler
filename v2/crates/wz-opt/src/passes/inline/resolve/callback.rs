//! Predict one exact function-table resolution before paying to clone the helper.
use super::{callee_matches_sig, def, resolve_rodata_ptr, rodata_abs_reloc};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, GlobalRef, Inst, InstFlags, Linkage, Module, Opcode,
    ParamKind, TypeId, ValueId,
};

pub(crate) fn entry_target(
    module: &Module,
    caller: &Function,
    site: &Inst,
    callee: &Function,
) -> Option<FuncId> {
    if site.op != Opcode::Call
        || !matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
        || callee.blocks.len() > 24
        || !matches!(
            callee.sig.returns.as_slice(),
            [TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64]
        )
        || callee.sig.params.first() != Some(&TypeId::PTR)
        || callee
            .sig
            .param_attrs
            .first()
            .is_some_and(|a| a.kind != ParamKind::Plain)
    {
        return None;
    }

    let arg = ValueId::new(*caller.inst_raw_operands(site).first()?);
    let (id, 0) = resolve_rodata_ptr(caller, arg)? else {
        return None;
    };
    let width = module.target.pointer_bytes();
    let table = module.data_object(id)?;
    if table.bytes.len() != width || (table.align as usize) < width {
        return None;
    }
    let (GlobalRef::Func(fid), 0) = rodata_abs_reloc(module, id, 0)? else {
        return None;
    };
    if fid == caller.id || fid == callee.id {
        return None;
    }

    let call = callee
        .block_insts(BlockId::new(0))
        .map(|iid| &callee.insts[iid.index()])
        .find(|i| i.op == Opcode::IndirectCall)?;
    let CallTarget::Indirect(sig) = &callee.aux_calls.get(call.aux as usize)?.target else {
        return None;
    };
    let ptr = ValueId::new(*callee.inst_raw_operands(call).first()?);
    let load = def(callee, ptr)?;
    if load.op != Opcode::Load
        || load.flags.contains(InstFlags::VOLATILE)
        || callee.value_type(ptr) != Some(TypeId::PTR)
        || callee.inst_raw_operands(load) != [callee.params.first()?.raw(), width as u32]
    {
        return None;
    }
    callee_matches_sig(module, fid, sig).then_some(fid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::inline::InlinePass;
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Signature, TargetSpec, verify_module};
    use wz_target::OptLevel;

    fn check(level: OptLevel, addend: i64, looped: bool, sites: usize, expected: bool) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let cc = CallingConv::Rust;
        let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], cc);
        let get = mb.declare_extern("get", sig.clone());
        let step_sig = Signature::new(vec![TypeId::I32], vec![TypeId::I32], cc);
        let step = mb.declare_extern("step", step_sig);
        let data = mb.add_data("table", 8, wz_ir::DataSection::Rodata, vec![0; 8]);
        mb.module_mut().data_objects[data.index()].linkage = Linkage::Internal;
        mb.add_data_reloc(data, 0, GlobalRef::Func(get), addend);

        let helper = mb.declare_function("helper", vec![TypeId::PTR], vec![TypeId::I32], cc);
        let mut b = mb.build_function(helper);
        let entry = b.create_block();
        let absent = b.create_block();
        let ready = b.create_block();
        b.switch_to_block(entry);
        let table = b.param(0);
        let ptr = b.load(table, TypeId::PTR, 8);
        let null = b.const_zero(TypeId::PTR);
        let ctx = b.indirect_call(ptr, sig, &[null], None, None).unwrap();
        let missing = b.icmp(ICmpPred::Eq, ctx, null);
        b.branch(missing, absent, ready);
        b.switch_to_block(absent);
        b.set_block_cold(absent, true);
        let zero = b.const_int(TypeId::I32, 0);
        let fallback = b.call(step, &[zero], TypeId::I32, None, None).unwrap();
        b.ret(&[fallback]);
        b.switch_to_block(ready);
        let mut value = b.load(ctx, TypeId::I32, 4);
        for _ in 0..3 {
            value = b.call(step, &[value], TypeId::I32, None, None).unwrap();
        }
        let one = b.const_int(TypeId::I32, 1);
        // Four non-cold calls and 50 substantive instructions, above the usual hint budget.
        for _ in 0..42 {
            value = b.add(value, one);
        }
        if looped {
            let header = b.create_block();
            let exit = b.create_block();
            b.jump(header);
            b.switch_to_block(header);
            let again = b.icmp(ICmpPred::Eq, value, one);
            b.branch(again, header, exit);
            b.switch_to_block(exit);
        }
        b.ret(&[value]);
        b.finish();

        let mut callers = Vec::new();
        for i in 0..sites {
            let id = mb.declare_function(format!("caller{i}"), vec![], vec![TypeId::I32], cc);
            callers.push(id);
            let mut b = mb.build_function(id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let addr = b.addr_of_data(data);
            let result = b.call(helper, &[addr], TypeId::I32, None, None).unwrap();
            b.ret(&[result]);
            b.finish();
        }
        let mut module = mb.finish();
        let meta = &mut module.defined_func_mut(helper).unwrap().meta;
        meta.inline_hint = true;
        meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(level, target);
        InlinePass
            .run(&mut module, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&module).unwrap();
        for id in callers {
            let f = module.defined_func(id).unwrap();
            let mut targets = Vec::new();
            for bi in 0..f.blocks.len() {
                for iid in f.block_insts(BlockId::from_usize(bi)) {
                    let inst = &f.insts[iid.index()];
                    assert_ne!(inst.op, Opcode::IndirectCall);
                    if inst.op == Opcode::Call {
                        let CallTarget::Direct(t) = f.aux_calls[inst.aux as usize].target else {
                            panic!("expected a direct call");
                        };
                        targets.push(t);
                    }
                }
            }
            if expected {
                assert_eq!(targets.len(), 5);
                assert!(targets.contains(&get));
                assert_eq!(targets.iter().filter(|&&t| t == step).count(), 4);
            } else {
                assert_eq!(targets, [helper]);
            }
        }
    }

    #[test]
    fn inlines_and_resolves_shared_entry_callback() {
        for sites in [2, 6] {
            check(OptLevel::Aggressive, 0, false, sites, true);
        }
    }

    #[test]
    fn keeps_unprofitable_callbacks_outlined() {
        check(OptLevel::Default, 0, false, 3, false);
        check(OptLevel::Aggressive, 1, false, 3, false);
        check(OptLevel::Aggressive, 0, true, 3, false);
        check(OptLevel::Aggressive, 0, false, 9, false);
    }
}
