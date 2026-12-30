//! Inline a single child after tail recursion elimination. Tree descents
//! that exit via one of several read-only tests can then return without
//! paying for a recursive frame at every rejected child.
use super::*;
pub(crate) fn expand(f: &mut Function, lp: &crate::analysis::LoopInfo) -> Option<()> {
    use Opcode::*;
    if f.meta.cold
        || f.meta.no_inline
        || f.meta.calling_conv != CallingConv::Rust
        || !matches!(f.meta.linkage, Linkage::Internal | Linkage::Private)
        || f.sig.param_attrs.iter().any(|a| a.kind != ParamKind::Plain)
        || f.sig.variadic
        || f.sig.returns != [TypeId::I64]
        || f.blocks.len() > 32
        || f.slots.len() > 8
        || f.insts.len() > 512
        || f.aux_calls.len() > 32
        || f.blocks.iter().any(|b| b.region.is_valid())
        || !lp.children.is_empty()
    {
        return None;
    }
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    let mut site = None;
    let mut loads = 0;
    let mut cost = 0;
    for (k, block) in f.blocks.iter().enumerate() {
        let bb = BlockId::from_usize(k);
        for id in f.block_insts(bb) {
            cost += 1;
            let i = f.insts[id.index()];
            if i.flags != InstFlags::NONE {
                return None;
            }
            match i.op {
                Call => {
                    let cd = f.aux_calls.get(i.aux as usize)?;
                    if cd.funclet.is_some() || cd.fixed_arg_count.is_some() {
                        return None;
                    }
                    if cd.target == CallTarget::Direct(f.id) {
                        if site.is_some()
                            || bb != back
                            || f.inst_raw_operands(&i).len() != f.params.len()
                        {
                            return None;
                        }
                        site = Some(id);
                    } else if !block.cold
                        || f.insts[block.last_inst.index()].op != Unreachable
                        || !matches!(cd.target, CallTarget::Direct(_))
                    {
                        return None;
                    }
                }
                Load if i.aux == 0 => loads += 1,
                Add | Sub | Mul | Shl | PtrOffset | ICmp | Branch | Jump | Phi | Return
                | ConstInt | ConstZero | Unreachable | AddrOfGlobal => (),
                _ => return None,
            }
        }
    }
    let site = site?;
    // A small, purely arithmetic recursive child also benefits from
    // removing the call frame for the base case.
    let scalar = loads == 0 && f.params.len() == 1 && f.sig.params == [TypeId::I64] && cost <= 32;
    if (!scalar && loads < 3) || cost > 110 {
        return None;
    }
    let body = f.clone();
    let mut tiers = vec![Tier::Default; f.blocks.len()];
    inline_call_site(
        f,
        &body,
        back,
        site,
        Tier::Hot,
        None,
        &mut tiers,
        None,
        None,
        None,
        TypeId::I64,
        &FxHashSet::default(),
        None,
    );
    // Forward immutable fields of a borrowed input when the recursive
    // call passes that parameter through unchanged.
    let &[entry] = f.inst_raw_operands(&f.insts[f.blocks[back.index()].last_inst.index()]) else {
        unreachable!()
    };
    let mut map = FxHashMap::default();
    let mut reads = FxHashMap::default();
    for bb in [BlockId::new(0), BlockId::new(entry)] {
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.op != Load {
                continue;
            }
            let &[ptr, align] = f.inst_raw_operands(&i) else {
                continue;
            };
            let addr = f.values[ptr as usize];
            if addr.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let Some(offset) = f.insts.get(addr.def as usize) else {
                continue;
            };
            if offset.op != PtrOffset {
                continue;
            }
            let &[base, bytes] = f.inst_raw_operands(offset) else {
                continue;
            };
            let m = f.values[base as usize];
            if ![
                ValueFlags::IS_PARAM,
                ValueFlags::READ_ONLY,
                ValueFlags::NO_ALIAS,
            ]
            .into_iter()
            .all(|bit| m.flags.contains(bit))
            {
                continue;
            }
            let Some(k) = const_int_of(f, ValueId::new(bytes)) else {
                continue;
            };
            let key = (base, k, align, f.value_type(i.result));
            if let Some(original) = reads.get(&key) {
                map.insert(i.result, *original);
            } else {
                reads.insert(key, i.result);
            }
        }
    }
    batch_replace_uses(f, &map);
    Some(())
}
