//! Fold a select of a two-way PHI and its value on the bypass edge.

use super::{Function, InstId, Opcode, ValueFlags, ValueId, const_int_of, defining_inst};

pub(super) fn fold(
    func: &Function,
    iid: InstId,
    cond: ValueId,
    t: ValueId,
    f: ValueId,
) -> Option<ValueId> {
    if let Some((c, _)) = const_int_of(func, cond) {
        return Some(if c != 0 { t } else { f });
    }
    let block = func.inst_links[iid.index()].block;
    let phi = |v| -> Option<[u32; 4]> {
        let def = defining_inst(func, v)?;
        let link = &func.inst_links[func.value_meta(v)?.def as usize];
        if def.op != Opcode::Phi || link.block != block {
            return None;
        }
        func.inst_raw_operands(&def).try_into().ok()
    };

    let [a, x, b, y] = phi(cond)?;
    if a == b {
        return None;
    }
    let bit = |raw| const_int_of(func, ValueId::new(raw));
    let (yes, no) = match (bit(x)?, bit(y)?) {
        ((1, 1), (0, 1)) => (a, b),
        ((0, 1), (1, 1)) => (b, a),
        _ => return None,
    };

    for (value, fallback, take, skip) in [(t, f, yes, no), (f, t, no, yes)] {
        let Some([p, u, q, v]) = phi(value) else {
            continue;
        };
        // The taken edge already selects this PHI. Match both predecessors by ID.
        if !((p == skip && q == take && u == fallback.raw())
            || (q == skip && p == take && v == fallback.raw()))
        {
            continue;
        }
        // An outside definition dominates this block. A local definition on a
        // backedge could instead denote the previous iteration's value.
        let meta = func.value_meta(fallback)?;
        if !meta.flags.contains(ValueFlags::IS_PARAM) {
            let op = defining_inst(func, fallback)?.op;
            if func.inst_links[meta.def as usize].block == block
                || matches!(op, Opcode::ConstUndef | Opcode::ConstPoison)
            {
                return None;
            }
        }
        return Some(value);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::InstCombinePass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, TargetSpec, TypeId, verify_module};
    use wz_target::OptLevel;

    fn combine(mb: ModuleBuilder, id: wz_ir::FuncId) -> wz_ir::Module {
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let f = m.defined_func_mut(id).unwrap();
        InstCombinePass
            .run(f, None, &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
        verify_module(&m).unwrap();
        m
    }

    #[test]
    fn matches_by_predecessor_and_preserves_the_guard() {
        let (bit, ty) = (TypeId::I1, TypeId::I64);
        for case in ["normal", "inverse", "wrong_edge", "undef", "poison"] {
            let mut mb = ModuleBuilder::new(TargetSpec::host());
            let id = mb.declare_function(case, vec![bit, bit, ty, ty], vec![ty], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, arm, join, flush, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (old, new) = (b.param(2), b.param(3));
            let zero = b.const_zero(bit);
            let one = match case {
                "undef" => b.const_undef(bit),
                "poison" => b.const_poison(bit),
                _ => b.const_int(bit, 1),
            };
            b.branch(b.param(0), arm, join);
            b.switch_to_block(arm);
            b.jump(join);
            b.switch_to_block(join);
            let inverse = case == "inverse";
            let (x, y) = if inverse { (one, zero) } else { (zero, one) };
            let (_, c) = b.phi(bit, &[(entry, x), (arm, y)]);
            let (_, p) = b.phi(ty, &[(arm, new), (entry, old)]);
            let fallback = if case == "wrong_edge" { new } else { old };
            let s = if inverse {
                b.select(c, old, p)
            } else {
                b.select(c, p, fallback)
            };
            let dirty = b.binop(Opcode::Or, InstFlags::NONE, c, b.param(1));
            let branch = b.branch(dirty, flush, exit);
            b.switch_to_block(flush);
            let ret = b.ret(&[s]);
            b.switch_to_block(exit);
            b.ret(&[p]);
            b.finish();
            let m = combine(mb, id);
            let f = m.defined_func(id).unwrap();
            let expected = if case == "normal" || inverse { p } else { s };
            assert_eq!(
                f.inst_raw_operands(&f.insts[ret.index()]),
                &[expected.raw()],
                "{case}"
            );
            assert_eq!(
                f.inst_raw_operands(&f.insts[branch.index()])[0],
                dirty.raw()
            );
        }
    }

    #[test]
    fn backedge_input_can_be_the_previous_iteration() {
        let (bit, ty) = (TypeId::I1, TypeId::I64);
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let id = mb.declare_function("loop", vec![ty], vec![ty], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [entry, header, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let yes = b.const_int(bit, 1);
        let no = b.const_zero(bit);
        let zero = b.const_zero(ty);
        let one = b.const_int(ty, 1);
        b.jump(header);
        b.switch_to_block(header);
        let (_, c) = b.phi(bit, &[(entry, yes), (header, no)]);
        let (counter, cur) = b.phi(ty, &[(entry, zero)]);
        let (_, prev) = b.phi(ty, &[(entry, b.param(0)), (header, cur)]);
        let s = b.select(c, prev, cur);
        let next = b.binop(Opcode::Add, InstFlags::NONE, cur, one);
        b.add_phi_incoming(counter, header, next);
        b.branch(c, header, exit);
        b.switch_to_block(exit);
        let ret = b.ret(&[s]);
        b.finish();
        let m = combine(mb, id);
        let f = m.defined_func(id).unwrap();
        assert_eq!(f.inst_raw_operands(&f.insts[ret.index()]), &[s.raw()]);
    }
}
