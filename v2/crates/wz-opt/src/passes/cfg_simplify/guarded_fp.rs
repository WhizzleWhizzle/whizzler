use super::*;

// A clamp and a guarded running update share a branch. Speculating the
// multiply and update would put a select on the state dependency chain
// even on the path that leaves the accumulator unchanged.
pub(super) fn keep(
    f: &Function,
    cond: ValueId,
    t_bb: BlockId,
    f_bb: BlockId,
    phis: &[InstId],
    yes: &[InstId],
    no: &[InstId],
) -> bool {
    let (([mul, add], []) | ([], [mul, add])) = (yes, no) else {
        return false;
    };
    if phis.len() != 2 {
        return false;
    }
    let (m, a) = (f.insts[mul.index()], f.insts[add.index()]);
    if m.op != Opcode::FMul
        || !matches!(a.op, Opcode::FAdd | Opcode::FSub)
        || !f.inst_raw_operands(&a).contains(&m.result.raw())
    {
        return false;
    }
    let Some(v) = f.value_meta(cond) else {
        return false;
    };
    if v.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let cmp = f.insts[v.def as usize];
    if cmp.op != Opcode::FCmp {
        return false;
    }
    let mut clamp = false;
    let mut update = false;
    for &id in phis {
        let p = f.insts[id.index()];
        let mut x = None;
        let mut y = None;
        f.for_each_phi_incoming(&p, |pred, val| {
            if pred == t_bb {
                x = Some(val.raw());
            } else if pred == f_bb {
                y = Some(val.raw());
            }
        });
        let (Some(x), Some(y)) = (x, y) else {
            return false;
        };
        let args = f.inst_raw_operands(&cmp);
        clamp |= args == [x, y] || args == [y, x];
        let args = f.inst_raw_operands(&a);
        update |= (x == a.result.raw() && args.contains(&y))
            || (y == a.result.raw() && args.contains(&x));
    }
    clamp && update
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, FCmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    /// Nested clamp + guarded accumulator (`if u > 1.0 { u = 1.0 } else if u < -1.0 { u = -1.0 }
    /// else { acc += 0.01 * err }`): even after trampoline collapse merges all 3 arms into one
    /// 3-predecessor join block, `guarded_fp::keep` must preserve the inner branch instead of
    /// if-converting into two `Select` (`fcsel`) ops on the FP recurrence.
    #[test]
    fn preserves_branch_on_three_predecessor_clamp_and_update_merge() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "pid_clamp_merge",
            vec![TypeId::F64, TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (u, err, acc) = (b.param(0), b.param(1), b.param(2));
            let [entry, hi_bb, chk_lo, lo_bb, else_bb, merge_bb] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(entry);
            let c1 = b.const_f64(1.0);
            let cm1 = b.const_f64(-1.0);
            let c01 = b.const_f64(0.01);
            let is_hi = b.fcmp(FCmpPred::Ogt, u, c1);
            b.branch(is_hi, hi_bb, chk_lo);

            b.switch_to_block(hi_bb);
            b.jump(merge_bb);

            b.switch_to_block(chk_lo);
            let is_lo = b.fcmp(FCmpPred::Olt, u, cm1);
            b.branch(is_lo, lo_bb, else_bb);

            b.switch_to_block(lo_bb);
            b.jump(merge_bb);

            b.switch_to_block(else_bb);
            let delta = b.binop(Opcode::FMul, InstFlags::NONE, c01, err);
            let next_acc = b.binop(Opcode::FAdd, InstFlags::NONE, acc, delta);
            b.jump(merge_bb);

            b.switch_to_block(merge_bb);
            let (_, u_out) = b.phi(TypeId::F64, &[(hi_bb, c1), (lo_bb, cm1), (else_bb, u)]);
            let (_, acc_out) = b.phi(
                TypeId::F64,
                &[(hi_bb, acc), (lo_bb, acc), (else_bb, next_acc)],
            );
            let sum = b.binop(Opcode::FAdd, InstFlags::NONE, u_out, acc_out);
            b.ret(&[sum]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let has_select = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::Select);
        assert!(
            !has_select,
            "3-predecessor clamp+accumulator diamond must not if-convert into Select"
        );
    }
}
