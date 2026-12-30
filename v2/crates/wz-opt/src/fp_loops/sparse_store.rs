//! Skip groups of nonnegative i64 values in a conditional update.
//! Every element is unconditionally read by the original loop. Use a
//! sign mask for constant stores, otherwise replay affected groups.
//! On a private, writable allocation we can also store a whole vector
//! without changing the contents of the lanes skipped by the scalar loop.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;

pub(super) fn args(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op || i.flags != InstFlags::NONE {
        return None;
    }
    let &[x, y] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(x), ValueId::new(y)))
}

pub(super) fn branch(
    f: &Function,
    bb: BlockId,
    pred: ICmpPred,
) -> Option<(ValueId, ValueId, BlockId, BlockId)> {
    let br = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[c, y, n] = f.inst_raw_operands(&br) else {
        return None;
    };
    let v = ValueId::new(c);
    if br.op != Opcode::Branch || y == n || def(f, v)?.aux != pred as u16 {
        return None;
    }
    let (a, b) = args(f, v, Opcode::ICmp)?;
    Some((a, b, BlockId::new(y), BlockId::new(n)))
}

#[path = "sparse_store/initialized.rs"]
pub(super) mod initialized;

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> Option<()> {
    use Opcode::*;
    let head = lp.header;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 4
        || g.preds(head).len() != 2
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid() || f.blocks[b.index()].cold)
    {
        return None;
    }
    let &pre = g.preds(head).iter().find(|&&b| b != latch)?;
    if lp.blocks.contains(&pre)
        || f.blocks[pre.index()].region.is_valid()
        || !matches!(
            f.insts[f.blocks[pre.index()].last_inst.index()].op,
            Jump | Branch
        )
    {
        return None;
    }
    let id = f.blocks[head.index()].first_inst;
    let phi = f.insts[id.index()];
    let iv = phi.result;
    if phi.op != Phi || f.value_type(iv)? != I || f.inst_raw_operands(&phi).len() != 4 {
        return None;
    }
    let init = incoming(f, phi, pre)?;
    let next = incoming(f, phi, latch)?;
    let (v, one) = args(f, next, Add)?;
    let (test, limit, again, exit) = branch(f, latch, ICmpPred::Slt)?;
    let (n, 64) = const_int_of(f, limit)? else {
        return None;
    };
    if v != iv
        || test != next
        || const_int_of(f, init)?.0 != 0
        || const_int_of(f, one)?.0 != 1
        || !(64..=1 << 24).contains(&n)
        || !n.is_multiple_of(8)
        || again != head
        || lp.blocks.contains(&exit)
    {
        return None;
    }
    let (val, z, yes, no) = branch(f, head, ICmpPred::Slt)?;
    if const_int_of(f, z)?.0 != 0
        || f.value_type(val)? != I
        || !lp.blocks.contains(&yes)
        || !lp.blocks.contains(&no)
    {
        return None;
    }
    let load = def(f, val)?;
    let &[ptr, 8] = f.inst_raw_operands(&load) else {
        return None;
    };
    if load.op != Load || f.inst_links[f.value_meta(val)?.def as usize].block != head {
        return None;
    }
    let (base, offset) = args(f, ValueId::new(ptr), PtrOffset)?;
    let (index, shift) = args(f, offset, Shl)?;
    let m = f.value_meta(base)?;
    if index != iv
        || const_int_of(f, shift)?.0 != 3
        || (!m.flags.contains(ValueFlags::IS_PARAM)
            && lp.blocks.contains(&f.inst_links[m.def as usize].block))
    {
        return None;
    }
    for bb in [yes, no] {
        if g.preds(bb) != [head] || g.succs(bb) != [latch] {
            return None;
        }
        let mut arm = f.block_insts(bb);
        if bb == yes {
            let op = f.insts[arm.next()?.index()];
            let &[dst, x, 8] = f.inst_raw_operands(&op) else {
                return None;
            };
            if op.op != Store
                || op.flags != InstFlags::NONE
                || dst != ptr
                || f.value_type(ValueId::new(x))? != I
            {
                return None;
            }
        }
        if f.insts[arm.next()?.index()].op != Jump || arm.next().is_some() {
            return None;
        }
    }
    for inst in f.block_insts(head).chain(f.block_insts(latch)) {
        let op = f.insts[inst.index()];
        if op.flags != InstFlags::NONE
            || !match op.op {
                Phi => inst == id,
                Load => op.result == val,
                Shl | PtrOffset | Add | ICmp | Branch => true,
                _ => false,
            }
        {
            return None;
        }
    }
    let store = f.insts[f.blocks[yes.index()].first_inst.index()];
    let replacement = ValueId::new(f.inst_raw_operands(&store)[1]);
    if n.is_multiple_of(16)
        && f.aux_shuffles.len() + 7 <= u16::MAX as usize
        && let Some((constant, 64)) = const_int_of(f, replacement)
    {
        if arch == wz_target::Arch::X86_64 {
            // Fast AVX2 16-element (`4 x V256_I64`) sign-bit skip-scan: bitwise-OR all 4
            // vectors and check `vmovmskpd(any) == 0` (8 insns for 16 elements, zero shuffles,
            // zero speculative stores). Only compute the 16-bit mask and store when any lane < 0.
            let [enter, scan, hit_mask, write, advance, resume] =
                std::array::from_fn(|_| f.create_block());
            replace_terminator_target(f, pre, head, enter);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(enter);
            let step = b.const_int(I, 16);
            let full = b.const_int(I, n - 16);
            let three = b.const_int(I, 3);
            let unit = b.const_int(I, 1);
            let value = b.const_int(I, constant);
            let z32 = b.const_int(TypeId::I32, 0);
            let sh4 = b.const_int(TypeId::I32, 4);
            let sh8 = b.const_int(TypeId::I32, 8);
            let sh12 = b.const_int(TypeId::I32, 12);
            b.jump(scan);
            b.switch_to_block(scan);
            let (counter, i) = b.phi(I, &[(enter, init)]);
            let off = b.binop(Shl, InstFlags::NONE, i, three);
            let start = b.ptr_offset(base, off);
            let chunks: [ValueId; 4] = std::array::from_fn(|k| {
                let addr = if k == 0 {
                    start
                } else {
                    let offset = b.const_int(I, 32 * k as u128);
                    b.ptr_offset(start, offset)
                };
                b.load(addr, TypeId::V256_I64, 8)
            });
            let or01 = b.binop(Or, InstFlags::NONE, chunks[0], chunks[1]);
            let or23 = b.binop(Or, InstFlags::NONE, chunks[2], chunks[3]);
            let any = b.binop(Or, InstFlags::NONE, or01, or23);
            let any_m = b.vec_movemask(any, TypeId::I32);
            let has_neg = b.icmp(ICmpPred::Ne, any_m, z32);
            b.branch(has_neg, hit_mask, advance);
            b.set_branch_weight(scan, 1, 32);
            b.switch_to_block(hit_mask);
            let m0 = b.vec_movemask(chunks[0], TypeId::I32);
            let m1_raw = b.vec_movemask(chunks[1], TypeId::I32);
            let m1 = b.binop(Shl, InstFlags::NONE, m1_raw, sh4);
            let m2_raw = b.vec_movemask(chunks[2], TypeId::I32);
            let m2 = b.binop(Shl, InstFlags::NONE, m2_raw, sh8);
            let m3_raw = b.vec_movemask(chunks[3], TypeId::I32);
            let m3 = b.binop(Shl, InstFlags::NONE, m3_raw, sh12);
            let m01 = b.binop(Or, InstFlags::NONE, m0, m1);
            let m23 = b.binop(Or, InstFlags::NONE, m2, m3);
            let m_all = b.binop(Or, InstFlags::NONE, m01, m23);
            let bits = b.cast(ZExt, m_all, I);
            b.jump(write);
            b.switch_to_block(write);
            let (pending, word) = b.phi(I, &[(hit_mask, bits)]);
            let pos = b.unop(Ctz, InstFlags::NONE, word);
            let byte = b.binop(Shl, InstFlags::NONE, pos, three);
            let dst = b.ptr_offset(start, byte);
            b.store(dst, value, 8);
            let dec = b.sub(word, unit);
            let rest = b.binop(And, InstFlags::NONE, word, dec);
            b.add_phi_incoming(pending, write, rest);
            let again = b.icmp(ICmpPred::Ne, rest, init);
            b.branch(again, write, advance);
            b.switch_to_block(advance);
            let index = b.add(i, step);
            b.add_phi_incoming(counter, advance, index);
            let more = b.icmp(ICmpPred::Ult, index, full);
            b.branch(more, scan, resume);
            b.switch_to_block(resume);
            b.jump(head);
            let ops = f.push_operands(&[resume.raw(), full.raw(), latch.raw(), next.raw()]);
            (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
            return Some(());
        }
        if module
            .and_then(|m| initialized::available(f, g, m, head, base, n))
            .is_some()
        {
            let [enter, scan, resume] = std::array::from_fn(|_| f.create_block());
            replace_terminator_target(f, pre, head, enter);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(enter);
            let step = b.const_int(I, 16);
            let full = b.const_int(I, n - 16);
            let three = b.const_int(I, 3);
            let value = b.const_int(I, constant);
            let replacement = b.vec_splat(value, V);
            let zero = b.vec_splat(init, V);
            b.jump(scan);
            b.switch_to_block(scan);
            let (counter, i) = b.phi(I, &[(enter, init)]);
            let off = b.binop(Shl, InstFlags::NONE, i, three);
            let start = b.ptr_offset(base, off);
            for k in 0..8 {
                let offset = b.const_int(I, 16 * k);
                let addr = b.ptr_offset(start, offset);
                let orig = b.load(addr, V, 8);
                let negative = b.icmp(ICmpPred::Slt, orig, zero);
                let updated = b.vec_select(negative, replacement, orig, false);
                b.store(addr, updated, 8);
            }
            let index = b.add(i, step);
            b.add_phi_incoming(counter, scan, index);
            let more = b.icmp(ICmpPred::Ult, index, full);
            b.branch(more, scan, resume);
            b.switch_to_block(resume);
            b.jump(head);
            let ops = f.push_operands(&[resume.raw(), full.raw(), latch.raw(), next.raw()]);
            (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
            return Some(());
        }
        // Extract the sign bit from each 64-bit lane, retaining address
        // order. Only negative elements receive stores. The final
        // group stays scalar to supply every existing live-out without
        // a per-batch tail mask or speculative stores.
        let [enter, scan, write, advance, resume] = std::array::from_fn(|_| f.create_block());
        replace_terminator_target(f, pre, head, enter);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(enter);
        let step = b.const_int(I, 16);
        let full = b.const_int(I, n - 16);
        let three = b.const_int(I, 3);
        let unit = b.const_int(I, 1);
        let value = b.const_int(I, constant);
        b.jump(scan);
        b.switch_to_block(scan);
        let (counter, i) = b.phi(I, &[(enter, init)]);
        let off = b.binop(Shl, InstFlags::NONE, i, three);
        let start = b.ptr_offset(base, off);
        let mut data: [ValueId; 8] = std::array::from_fn(|k| {
            let offset = b.const_int(I, 16 * k as u128);
            let addr = b.ptr_offset(start, offset);
            b.load(addr, V, 8)
        });
        const ODD: [u8; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];
        for (ty, lanes) in [
            (TypeId::V128_I32, 4),
            (TypeId::V128_I16, 8),
            (TypeId::V128_I8, 16),
        ] {
            for k in 0..16 / lanes {
                let [lo, hi] = [data[2 * k], data[2 * k + 1]].map(|v| b.cast(Bitcast, v, ty));
                data[k] = b.vec_shuffle(lo, hi, &ODD[..lanes]);
            }
        }
        let bits = b.vec_movemask(data[0], I);
        let active = b.icmp(ICmpPred::Ne, bits, init);
        b.branch(active, write, advance);
        b.switch_to_block(write);
        let (pending, word) = b.phi(I, &[(scan, bits)]);
        let pos = b.unop(Ctz, InstFlags::NONE, word);
        let byte = b.binop(Shl, InstFlags::NONE, pos, three);
        let dst = b.ptr_offset(start, byte);
        b.store(dst, value, 8);
        let dec = b.sub(word, unit);
        let rest = b.binop(And, InstFlags::NONE, word, dec);
        b.add_phi_incoming(pending, write, rest);
        let again = b.icmp(ICmpPred::Ne, rest, init);
        b.branch(again, write, advance);
        b.switch_to_block(advance);
        let index = b.add(i, step);
        b.add_phi_incoming(counter, advance, index);
        let more = b.icmp(ICmpPred::Ult, index, full);
        b.branch(more, scan, resume);
        b.switch_to_block(resume);
        b.jump(head);
        let ops = f.push_operands(&[resume.raw(), full.raw(), latch.raw(), next.raw()]);
        (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
        return Some(());
    }
    let scan = f.create_block();
    let resume = f.create_block();
    replace_terminator_target(f, pre, head, scan);
    replace_terminator_target(f, latch, head, resume);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(scan);
    let (counter, i) = b.phi(I, &[(pre, init), (resume, next)]);
    let three = b.const_int(I, 3);
    let bytes = b.binop(Shl, InstFlags::NONE, i, three);
    let origin = b.ptr_offset(base, bytes);
    let words = [0, 16, 32, 48].map(|k| {
        let off = b.const_int(I, k);
        let p = b.ptr_offset(origin, off);
        b.load(p, V, 8)
    });
    let left = b.binop(Or, InstFlags::NONE, words[0], words[1]);
    let right = b.binop(Or, InstFlags::NONE, words[2], words[3]);
    let bits = b.binop(Or, InstFlags::NONE, left, right);
    let lo = b.vec_extract_lane(bits, 0);
    let hi = b.vec_extract_lane(bits, 1);
    let either = b.binop(Or, InstFlags::NONE, lo, hi);
    let dirty = b.icmp(ICmpPred::Slt, either, init);
    let block = b.const_int(I, 8);
    let step = b.add(i, block);
    b.add_phi_incoming(counter, scan, step);
    // The last chunk always runs in full, preserving all loop live-outs.
    let bound = b.const_int(I, n);
    let last = b.icmp(ICmpPred::Eq, step, bound);
    let slow = b.binop(Or, InstFlags::NONE, dirty, last);
    b.branch(slow, head, scan);
    b.switch_to_block(resume);
    let mask = b.const_int(I, 7);
    let low = b.binop(And, InstFlags::NONE, next, mask);
    let inside = b.icmp(ICmpPred::Ne, low, init);
    b.branch(inside, head, scan);
    let ops = f.push_operands(&[scan.raw(), i.raw(), resume.raw(), next.raw()]);
    (f.insts[id.index()].ops_start, f.insts[id.index()].ops_len) = ops;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn sparse_writes_keep_unmodified_elements_and_scalar_exit() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for volatile in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("sparse", vec![I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let [entry, head, yes, no, latch, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let arg = b.param(0);
            let slot = b.create_slot(64 * 8, 8);
            let base = b.addr_of_slot(slot);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let limit = b.const_int(I, 64);
            let mut all = Vec::new();
            for k in 0..64 {
                let off = b.const_int(I, k * 8);
                let ptr = b.ptr_offset(base, off);
                let c = b.const_int(I, k);
                let val = b.sub(c, arg);
                b.store(ptr, val, 8);
                all.push(ptr);
            }
            b.jump(head);
            b.switch_to_block(head);
            let (id, i) = b.phi(I, &[(entry, zero)]);
            let next = b.add(i, one);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
            let ptr = b.ptr_offset(base, off);
            let val = b.load_with_flags(
                ptr,
                I,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            let neg = b.icmp(ICmpPred::Slt, val, zero);
            b.branch(neg, yes, no);
            b.switch_to_block(yes);
            b.store(ptr, one, 8);
            b.jump(latch);
            b.switch_to_block(no);
            b.jump(latch);
            b.switch_to_block(latch);
            b.add_phi_incoming(id, latch, next);
            let more = b.icmp(ICmpPred::Slt, next, limit);
            b.branch(more, head, exit);
            b.switch_to_block(exit);
            let mut hash = val;
            for ptr in all {
                let x = b.load(ptr, I, 8);
                hash = b.mul(hash, three);
                hash = b.add(hash, x);
            }
            b.ret(&[hash]);
            b.finish();
            let before = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                fid,
                &[InterpValue::i64(14)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert_eq!(
                f.insts
                    .iter()
                    .any(|i| i.op == Opcode::Load && f.value_type(i.result) == Some(V)),
                !volatile
            );
            for n in [
                i64::MIN,
                i64::MIN + 1,
                -1,
                0,
                1,
                7,
                8,
                9,
                15,
                16,
                17,
                56,
                63,
                64,
                i64::MAX,
            ] {
                diff_check_module(
                    &before,
                    &after,
                    fid,
                    &[InterpValue::i64(n)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
