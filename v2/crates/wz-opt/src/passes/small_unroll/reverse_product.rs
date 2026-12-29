//! For small opposing-stride products, expose constant displacements and
//! eliminate inner loop branches. The regular unroller retains scalar memory
//! order, even if an update aliases a later input, and never regroups sums.
use super::*;

fn operands(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ins = f.insts.get(m.def as usize)?;
    if ins.op != op {
        return None;
    }
    let &[x, y] = f.inst_raw_operands(ins) else {
        return None;
    };
    Some((ValueId::new(x), ValueId::new(y)))
}

pub(super) fn matches(f: &Function, lp: &LoopInfo, iv: ValueId) -> bool {
    let mut mul = false;
    let mut sum = false;
    let mut forward = false;
    let mut reverse = false;
    let mut reads = 0;
    for &bb in &lp.blocks {
        for id in f.block_insts(bb) {
            let i = &f.insts[id.index()];
            match i.op {
                Opcode::FMul => mul = true,
                Opcode::FAdd => sum = true,
                Opcode::Load if f.value_type(i.result) == Some(TypeId::F64) => {
                    reads += 1;
                    let addr = ValueId::new(f.inst_raw_operands(i)[0]);
                    let Some((_, off)) = operands(f, addr, Opcode::PtrOffset) else {
                        return false;
                    };
                    let Some((index, scale)) = operands(f, off, Opcode::Shl) else {
                        return false;
                    };
                    if !matches!(const_int_of(f, scale), Some((3, _))) {
                        return false;
                    }
                    forward |= index == iv;
                    reverse |= operands(f, index, Opcode::Sub).is_some_and(|(base, k)| {
                        k == iv
                            && f.value_meta(base).is_some_and(|m| {
                                m.flags.contains(ValueFlags::IS_PARAM)
                                    || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
                            })
                    });
                }
                _ => {}
            }
        }
    }
    forward && reverse && mul && sum && reads == 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn unrolls_bounded_reverse_products_in_alias_order() {
        const I: TypeId = TypeId::I64;
        const F: TypeId = TypeId::F64;
        for (arch, reverse, n, should_unroll) in [
            ("aarch64-apple-darwin", true, 16, true),
            ("aarch64-apple-darwin", false, 16, false),
            ("aarch64-apple-darwin", true, 17, false),
            ("x86_64-unknown-linux-gnu", true, 16, true),
            ("wasm32-unknown-unknown", true, 16, false),
        ] {
            let target = TargetSpec::parse(arch).unwrap();
            let mut m = ModuleBuilder::new(target);
            let fid = m.declare_function("update", vec![I], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [entry, head, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let slot = b.create_slot(8 * 17, 8);
            let base = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let limit = b.const_int(I, n);
            let end = b.const_int(I, n - 1);
            let arg = b.param(0);
            let seed = b.cast(Opcode::Bitcast, arg, F);
            for j in 0..n {
                let off = b.const_int(I, j * 8);
                let p = b.ptr_offset(base, off);
                let v = b.const_float_bits(F, ((j as f64 + 1.0) / 11.0).to_bits() as u128);
                b.store(p, v, 8);
            }
            b.jump(head);
            b.switch_to_block(head);
            let (counter, i) = b.phi(I, &[(entry, zero)]);
            let j = if reverse { b.sub(end, i) } else { i };
            let a = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let p = b.ptr_offset(base, a);
            let x = b.load(p, F, 8);
            let c = b.binop(Opcode::Shl, InstFlags::NONE, j, three);
            let q = b.ptr_offset(base, c);
            let y = b.load(q, F, 8);
            let t = b.binop(Opcode::FMul, InstFlags::NONE, y, seed);
            let v = b.binop(Opcode::FAdd, InstFlags::NONE, x, t);
            b.store(p, v, 8);
            let next = b.add(i, one);
            b.add_phi_incoming(counter, head, next);
            let again = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(again, head, exit);
            b.switch_to_block(exit);
            let bits = b.cast(Opcode::Bitcast, v, I);
            b.ret(&[bits]);
            b.finish();
            let before = m.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &SmallConstLoopUnrollPass,
                fid,
                &[InterpValue::i64(0)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.insts.iter().filter(|i| i.op == Opcode::FMul).count() > 1,
                should_unroll,
                "{arch} {reverse} {n}"
            );
            for arg in [1.0_f64, -0.5, 0.1, 0.0] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::i64(arg.to_bits() as i64)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
