//! What value numbering may still claim about a value after another computation is merged into it.
//!
//! `add.nuw x, 1` and `add x, 1` have the same value whenever both are defined, so one can stand in
//! for the other once it stops promising what only one of them did.

use rustc_hash::FxHashSet;
use wz_ir::{Function, Inst, InstFlags, InstId, Opcode, ValueFlags, ValueId};

use super::gvn_side_block::forget_all_facts;

/// The bits of the no-wrap and exactness flags that say what makes the result poison, not what it is.
fn wrap_promises(op: Opcode) -> u16 {
    match op {
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl => InstFlags::NSW.union(InstFlags::NUW).raw(),
        Opcode::LShr | Opcode::AShr => InstFlags::EXACT.raw(),
        _ => 0,
    }
}

/// The flags of `inst` that tell its value apart from that of the same operation on the same operands.
pub(super) fn without_wrap_promises(inst: &Inst) -> InstFlags {
    InstFlags(inst.flags.raw() & !wrap_promises(inst.op))
}

pub(super) fn forget_wrap_promises(func: &mut Function, iid: InstId) {
    let inst = &mut func.insts[iid.index()];
    inst.flags = InstFlags(inst.flags.raw() & !wrap_promises(inst.op));
}

/// Values that lost a promise. Ranges of values computed from them may rest on it.
#[derive(Default)]
pub(super) struct Weakened(FxHashSet<ValueId>);

impl Weakened {
    /// Takes from `leader` what `twin`, whose uses it takes over, does not promise too.
    pub(super) fn merge(
        &mut self,
        func: &mut Function,
        leader: ValueId,
        twin: &Inst,
        replacements: &[Option<ValueId>],
    ) {
        let lost_a_promise = keep_shared_promises(func, leader, twin);
        let rests_on_one = !self.0.is_empty()
            && func.inst_raw_operands(twin).iter().any(|&raw| {
                let operand = ValueId::new(raw);
                let operand = replacements.get(operand.index()).copied().flatten().unwrap_or(operand);
                self.0.contains(&operand)
            });
        if lost_a_promise || rests_on_one {
            forget_all_facts(func, leader);
            self.0.insert(leader);
        }
    }
}

/// Returns whether `leader` made a promise that `twin` does not.
fn keep_shared_promises(func: &mut Function, leader: ValueId, twin: &Inst) -> bool {
    let promises = wrap_promises(twin.op);
    let Some(meta) = func.value_meta(leader).copied() else { return false };
    if promises == 0 || meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let def = &mut func.insts[meta.def as usize];
    if def.op != twin.op {
        return false;
    }
    let shared = InstFlags(def.flags.raw() & (twin.flags.raw() | !promises));
    let lost = shared != def.flags;
    def.flags = shared;
    lost
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode, TargetSpec, TypeId, ValueRange};
    use wz_target::OptLevel;

    use crate::fuzz::diff_check_pipeline;
    use crate::pipeline::OptPipeline;

    /// `add.nuw x, 1` is known to be at least one, `add x, 1` is not: the maximum wraps to zero.
    #[test]
    fn a_range_that_rests_on_a_lost_promise_goes_with_it() {
        for widened in [false, true] {
            let mut mb = ModuleBuilder::new(TargetSpec::host());
            let fid = mb.declare_function(
                "wraps",
                vec![TypeId::I32, TypeId::I32],
                vec![TypeId::I32],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            let (x, checked) = (b.param(0), b.param(1));
            let (entry, promised, plain, yes, no) =
                (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
            b.switch_to_block(entry);
            let one = b.const_int(TypeId::I32, 1);
            let zero = b.const_int(TypeId::I32, 0);
            let first = b.binop(Opcode::Add, InstFlags::NUW, x, one);
            let first = if widened { b.cast(Opcode::ZExt, first, TypeId::I64) } else { first };
            let asks = b.icmp(ICmpPred::Ne, checked, zero);
            b.branch(asks, promised, plain);
            b.switch_to_block(promised);
            let low = if widened { b.cast(Opcode::Trunc, first, TypeId::I32) } else { first };
            b.ret(&[low]);
            b.switch_to_block(plain);
            let second = b.binop(Opcode::Add, InstFlags::NONE, x, one);
            let second = if widened { b.cast(Opcode::ZExt, second, TypeId::I64) } else { second };
            let none = if widened { b.const_int(TypeId::I64, 0) } else { zero };
            let wrapped = b.icmp(ICmpPred::Eq, second, none);
            b.branch(wrapped, yes, no);
            b.switch_to_block(yes);
            b.ret(&[one]);
            b.switch_to_block(no);
            b.ret(&[zero]);
            b.finish();
            let mut module = mb.finish();
            let range = ValueRange::new(1, u128::from(u32::MAX));
            module.defined_func_mut(fid).unwrap().value_ranges.push((first, range));
            let pipeline = OptPipeline::for_level(OptLevel::Aggressive, TargetSpec::host());
            let args = [u128::from(u32::MAX), 0].map(|bits| InterpValue::Int { bits, width: 32 });
            diff_check_pipeline(&module, &pipeline, fid, &args, InterpConfig::default()).unwrap();
        }
    }
}
