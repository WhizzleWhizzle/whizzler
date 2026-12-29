//! Keep a dedicated side exit shared when specializing a short dispatch.
//! Instead of duplicating its continuation or unwind machinery, merge
//! the loop values on the precise iteration that took the side edge.
use super::*;

#[derive(Default)]
pub(super) struct Exits {
    edges: Vec<(BlockId, BlockId)>,
    values: Vec<LiveOut>,
}

struct LiveOut {
    source: BlockId,
    dest: BlockId,
    value: ValueId,
    uses: Vec<InstId>,
}

impl Exits {
    pub(super) fn add(&mut self, f: &Function, cfg: &CfgInfo, from: BlockId, to: BlockId) -> bool {
        let block = &f.blocks[to.index()];
        if self.edges.len() >= 8
            || cfg.preds(to) != [from]
            || block.region.is_valid()
            || !block.first_inst.is_valid()
            || !matches!(
                f.insts[f.blocks[from.index()].last_inst.index()].op,
                Opcode::Branch
            )
        {
            return false;
        }
        let first = f.insts[block.first_inst.index()].op;
        if first == Opcode::Phi || first.is_eh_pad() {
            return false;
        }
        self.edges.push((from, to));
        true
    }

    pub(super) fn record(&mut self, dom: &DomTree, bb: BlockId, id: InstId, v: ValueId) -> bool {
        let Some(&(from, to)) = self.edges.iter().find(|&&(_, to)| dom.dominates(to, bb)) else {
            return false;
        };
        if let Some(entry) = self
            .values
            .iter_mut()
            .find(|e| e.dest == to && e.value == v)
        {
            if !entry.uses.contains(&id) {
                entry.uses.push(id);
            }
        } else {
            if self.values.len() >= 16 {
                return false;
            }
            self.values.push(LiveOut {
                source: from,
                dest: to,
                value: v,
                uses: vec![id],
            });
        }
        true
    }

    /// Records a `Phi` incoming use `(pred_bb, v)` routed through a shared side exit `to`
    /// when every incoming occurrence of `v` in `phi_id` is dominated by `to`.
    pub(super) fn record_phi(
        &mut self,
        f: &Function,
        dom: &DomTree,
        phi_id: InstId,
        pred_bb: BlockId,
        v: ValueId,
    ) -> bool {
        let Some(&(_, to)) = self.edges.iter().find(|&&(_, to)| dom.dominates(to, pred_bb)) else {
            return false;
        };
        let phi = &f.insts[phi_id.index()];
        let all_dom = f
            .inst_raw_operands(phi)
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&[p_raw, v_raw]| {
                ValueId::new(v_raw) != v || dom.dominates(to, BlockId::new(p_raw))
            });
        all_dom && self.record(dom, pred_bb, phi_id, v)
    }

    pub(super) fn destination(&self, b: BlockId) -> bool {
        self.edges.iter().any(|&(_, dest)| dest == b)
    }

    pub(super) fn prepare(&self, f: &mut Function) -> Vec<InstId> {
        self.values
            .iter()
            .map(|entry| {
                let first = f.blocks[entry.dest.index()].first_inst;
                let ty = f.value_type(entry.value).unwrap();
                let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
                // The original unreachable loop is removed by CFG cleanup.
                let (ops_start, ops_len) =
                    f.push_operands(&[entry.source.raw(), entry.value.raw()]);
                let id = f.insert_inst_before(
                    first,
                    Inst {
                        op: Opcode::Phi,
                        flags: InstFlags::NONE,
                        result,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                for &user in &entry.uses {
                    replace_use_in_inst(f, user, entry.value, result);
                }
                id
            })
            .collect()
    }

    pub(super) fn extend(
        &self,
        f: &mut Function,
        phis: &[InstId],
        blocks: &FxHashMap<BlockId, BlockId>,
        values: &FxHashMap<ValueId, ValueId>,
    ) {
        for (entry, id) in self.values.iter().zip(phis) {
            let mut ops = f.inst_raw_operands(&f.insts[id.index()]).to_vec();
            ops.extend([blocks[&entry.source].raw(), values[&entry.value].raw()]);
            let args = f.push_operands(&ops);
            let phi = &mut f.insts[id.index()];
            (phi.ops_start, phi.ops_len) = args;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn early_return_gets_the_value_of_the_taken_iteration() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let ty = TypeId::I64;
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("dispatch", vec![ty], vec![ty], CallingConv::C);
        let mut b = m.build_function(id);
        let [pre, h, left, right, test, back, found, end] =
            std::array::from_fn(|_| b.create_block());
        let path: [_; 13] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let z = b.const_int(ty, 0);
        let one = b.const_int(ty, 1);
        let limit = b.const_int(ty, 4);
        b.jump(h);
        b.switch_to_block(h);
        let (p, i) = b.phi(ty, &[(pre, z)]);
        let first = b.icmp(ICmpPred::Eq, i, z);
        b.branch(first, left, right);
        for a in [left, right] {
            b.switch_to_block(a);
            b.jump(test);
        }
        b.switch_to_block(test);
        let (_, bias) = b.phi(ty, &[(left, one), (right, limit)]);
        let val = b.add(i, bias);
        let stop = b.icmp(ICmpPred::Eq, i, b.param(0));
        b.branch(stop, found, path[0]);
        for (k, a) in path.iter().enumerate() {
            b.switch_to_block(*a);
            b.jump(path.get(k + 1).copied().unwrap_or(back));
        }
        b.switch_to_block(back);
        let next = b.add(i, one);
        b.add_phi_incoming(p, back, next);
        let more = b.icmp(ICmpPred::Slt, next, limit);
        b.branch(more, h, end);
        b.switch_to_block(found);
        let r = b.mul(val, bias);
        b.ret(&[r]);
        b.switch_to_block(end);
        b.ret(&[next]);
        b.finish();
        let before = m.finish();
        for n in -1..=4 {
            let after = diff_check_pass(
                &before,
                &SmallConstLoopUnrollPass,
                id,
                &[InterpValue::i64(n)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(CfgInfo::compute(f).preds(found).len() >= 4);
        }
    }
}
