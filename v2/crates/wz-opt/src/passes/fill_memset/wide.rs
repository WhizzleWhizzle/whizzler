//! Fill four i64 elements at a time with two adjacent 128-bit stores.
//! Sharing the scalar loop for both short fills and the tail preserves
//! the original exit edge, including the zero-length path.
use super::*;
use crate::passes::util::unlink_inst_clean;
use wz_ir::FunctionBuilder;

pub(super) fn eligible(f: &Function, lp: &LoopInfo, cfg: &OptPipelineConfig) -> bool {
    if cfg.level != wz_target::OptLevel::Aggressive
        || !matches!(
            cfg.target.target.arch,
            wz_target::Arch::AArch64 | wz_target::Arch::X86_64
        )
        || cfg.target.target.max_simd_width().bytes() < 16
        || f.meta.cold
        || f.blocks[lp.header.index()].cold
    {
        return false;
    }
    // The original recognizer has verified a zero-based i64 index, unit
    // step and a single contiguous invariant write. Only that index may
    // need a new incoming value when we rejoin the scalar loop.
    let mut phis = 0;
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return false;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            match i.op {
                Opcode::Phi if bb == lp.header => phis += 1,
                Opcode::Add
                | Opcode::Mul
                | Opcode::Shl
                | Opcode::ConstInt
                | Opcode::ICmp
                | Opcode::PtrOffset
                | Opcode::Store
                | Opcode::Branch
                | Opcode::Jump => {}
                _ => return false,
            }
        }
    }
    phis == 1
}

pub(super) fn lower(f: &mut Function, p: &FillPattern, word: ValueId) {
    let iv_phi = f.blocks[p.header.index()].first_inst;
    let term = f.blocks[p.preheader.index()].last_inst;
    unlink_inst_clean(f, term);
    let mut b = FunctionBuilder::new(f);
    let body = b.create_block();
    b.switch_to_block(p.preheader);
    let zero = b.const_int(TypeId::I64, 0);
    let step = b.const_int(TypeId::I64, 4);
    let mask = b.const_int(TypeId::I64, u128::from(!3u64));
    let end = b.binop(Opcode::And, InstFlags::NONE, p.count, mask);
    // Test 4 <= count <= isize::MAX / 8 with one unsigned comparison.
    let excess = b.binop(Opcode::Sub, InstFlags::NONE, p.count, step);
    let max = b.const_int(TypeId::I64, (i64::MAX as u128 / 8) - 4);
    let bulk = b.icmp(ICmpPred::Ule, excess, max);
    let v = b.vec_splat(word, TypeId::V128_I64);
    b.branch(bulk, body, p.header);
    b.switch_to_block(body);
    let (phi, idx) = b.phi(TypeId::I64, &[(p.preheader, zero)]);
    let shift = b.const_int(TypeId::I64, 3);
    let bytes = b.binop(Opcode::Shl, InstFlags::NONE, idx, shift);
    let pos = b.ptr_offset(p.base, bytes);
    let stride = b.const_int(TypeId::I64, 16);
    let second = b.ptr_offset(pos, stride);
    b.store(pos, v, p.align.min(8));
    b.store(second, v, p.align.min(8));
    let next = b.add(idx, step);
    b.add_phi_incoming(phi, body, next);
    let more = b.icmp(ICmpPred::Ult, next, end);
    b.add_phi_incoming(iv_phi, body, next);
    b.branch(more, body, p.header);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec};

    #[test]
    fn arbitrary_patterns_keep_the_tail_and_neighboring_words() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ModuleBuilder::new(target);
        let i = TypeId::I64;
        let id = m.declare_function("repeat", vec![i, i], vec![i], CallingConv::C);
        let mut b = m.build_function(id);
        let [entry, h, body, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let n = b.param(0);
        let value = b.param(1);
        let slot = b.create_slot(160, 8);
        let buffer = b.addr_of_slot(slot);
        let size = b.const_int(i, 160);
        let guard = b.const_int(TypeId::I8, 0x5a);
        b.memset(buffer, guard, size, 8, false);
        let zero = b.const_int(i, 0);
        let one = b.const_int(i, 1);
        let eight = b.const_int(i, 8);
        let base = b.ptr_offset(buffer, eight);
        b.jump(h);
        b.switch_to_block(h);
        let (phi, iv) = b.phi(i, &[(entry, zero)]);
        let more = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(more, body, exit);
        b.switch_to_block(body);
        let off = b.mul(iv, eight);
        let pos = b.ptr_offset(base, off);
        b.store(pos, value, 8);
        let next = b.add(iv, one);
        b.add_phi_incoming(phi, body, next);
        b.jump(h);
        b.switch_to_block(exit);
        let mut result = zero;
        let factor = b.const_int(i, 31);
        for j in 0..20 {
            let off = b.const_int(i, j * 8);
            let ptr = b.ptr_offset(buffer, off);
            let x = b.load(ptr, i, 8);
            let prev = b.mul(result, factor);
            result = b.add(prev, x);
        }
        b.ret(&[result]);
        b.finish();
        let before = m.finish();
        for level in [
            wz_target::OptLevel::Aggressive,
            wz_target::OptLevel::Default,
        ] {
            let cfg = OptPipelineConfig::for_level(level, target);
            for n in 0..=18 {
                for v in [1, -5, 0x102030405060708, i64::MIN] {
                    let args = [n, v].map(InterpValue::i64);
                    let after = diff_check_pass(
                        &before,
                        &FillMemsetPass,
                        id,
                        &args,
                        cfg.clone(),
                        InterpConfig::default(),
                    )
                    .unwrap();
                    let f = after.defined_func(id).unwrap();
                    assert_eq!(
                        f.insts.iter().any(|i| i.op == Opcode::VecSplat),
                        level == wz_target::OptLevel::Aggressive
                    );
                }
            }
        }
    }
}
