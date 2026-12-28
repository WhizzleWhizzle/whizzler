//! Share the original panic block between unrolled iterations. Its invoke
//! retains both targets and remains a single predecessor of the cleanup.
use super::{
    BlockId, CfgInfo, Function, FxHashMap, FxHashSet, InstId, Opcode, ValueId,
    for_each_inst_value_use, insert_phi_at_top, replace_use_in_inst,
};

pub(super) struct ColdInputs {
    block: BlockId,
    preds: Vec<BlockId>,
    values: Vec<ValueId>,
}

pub(super) fn analyze(
    func: &Function,
    cfg: &CfgInfo,
    cold: &FxHashSet<BlockId>,
    defs: &FxHashMap<ValueId, BlockId>,
) -> Option<Vec<ColdInputs>> {
    let mut inputs = Vec::with_capacity(cold.len());
    for &block in cold {
        let mut values = Vec::new();
        for iid in func.block_insts(block) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                return None;
            }
            for_each_inst_value_use(func, inst, |v| {
                if defs.contains_key(&v) && !values.contains(&v) {
                    values.push(v);
                }
            });
        }
        inputs.push(ColdInputs {
            block,
            preds: cfg.preds(block).to_vec(),
            values,
        });
    }
    Some(inputs)
}

pub(super) fn prepare(
    func: &mut Function,
    inputs: &[ColdInputs],
) -> FxHashMap<BlockId, Vec<(ValueId, InstId)>> {
    let mut phis = FxHashMap::default();
    for input in inputs {
        let bb = input.block;
        let mut incoming = Vec::new();
        for &v in &input.values {
            // The old loop stays in the CFG until unreachable-block removal.
            let edges: Vec<_> = input.preds.iter().map(|&pred| (pred, v)).collect();
            let ty = func.value_type(v).unwrap();
            let (phi, merged) = insert_phi_at_top(func, bb, ty, &edges);
            let mut iid = func.inst_links[phi.index()].next;
            while iid.is_valid() {
                replace_use_in_inst(func, iid, v, merged);
                iid = func.inst_links[iid.index()].next;
            }
            incoming.push((v, phi));
        }
        phis.insert(bb, incoming);
    }
    phis
}
