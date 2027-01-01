//! Expand dynamic byte tables before rotation. Leave constant tables for SIMD.
use super::*;
use crate::passes::util::resolve_rodata_ptr;

pub(super) fn run(
    f: &mut Function,
    dom: &DomTree,
    lp: &LoopInfo,
    iv: &State,
    end: ValueId,
) -> Option<()> {
    let pre = lp.preheader?;
    let latch = lp.latches[0];
    if const_int_of(f, iv.initial)?.0 != 0
        || [pre, lp.header, latch]
            .iter()
            .any(|bb| f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }

    // The sole IV step has already been checked (including add.nuw).
    let mut store = None;
    let mut loads = 0;
    for (pos, id) in f.block_insts(latch).enumerate() {
        let i = f.insts[id.index()];
        if i.result == iv.next {
            continue;
        }
        if pos >= 9 || i.flags != InstFlags::NONE {
            return None;
        }
        match i.op {
            Opcode::Load => loads += 1,
            Opcode::Store if store.is_none() => store = Some(i),
            Opcode::PtrOffset | Opcode::ZExt | Opcode::Jump => {}
            _ => return None,
        }
    }
    let operands = |raw, op| {
        let (id, i) = def(f, ValueId::new(raw))?;
        (i.op == op && f.inst_links[id.index()].block == latch).then(|| f.inst_raw_operands(&i))
    };
    let [dst_ptr, mapped, 1] = *f.inst_raw_operands(&store?) else {
        return None;
    };
    let [dst, di] = *operands(dst_ptr, Opcode::PtrOffset)? else {
        return None;
    };
    let [lut_ptr, 1] = *operands(mapped, Opcode::Load)? else {
        return None;
    };
    let [lut, index] = *operands(lut_ptr, Opcode::PtrOffset)? else {
        return None;
    };
    let [byte] = *operands(index, Opcode::ZExt)? else {
        return None;
    };
    let [src_ptr, 1] = *operands(byte, Opcode::Load)? else {
        return None;
    };
    let [src, si] = *operands(src_ptr, Opcode::PtrOffset)? else {
        return None;
    };
    let [src, dst, lut] = [src, dst, lut].map(ValueId::new);
    if loads != 2
        || di != iv.value.raw()
        || si != di
        || f.value_type(ValueId::new(byte))? != TypeId::I8
        || f.value_type(ValueId::new(index))? != TypeId::I64
        || f.value_type(ValueId::new(mapped))? != TypeId::I8
        || resolve_rodata_ptr(f, lut).is_some()
    {
        return None;
    }
    for base in [src, dst, lut] {
        let meta = f.value_meta(base)?;
        if !meta.flags.contains(ValueFlags::IS_PARAM)
            && !dom.dominates(f.inst_links[meta.def as usize].block, pre)
        {
            return None;
        }
    }

    unlink_inst_clean(f, f.blocks[pre.index()].last_inst);
    let mut b = FunctionBuilder::new(f);
    let fast = b.create_block();
    let tail = b.create_block();
    b.switch_to_block(pre);
    // Rounding down never overflows, even when end is u64::MAX.
    let mask = b.const_int(TypeId::I64, u64::MAX as u128 - (WIDTH - 1));
    let limit = b.binop(Opcode::And, InstFlags::NONE, end, mask);
    let enter = b.icmp(ICmpPred::Ne, limit, iv.initial);
    b.branch(enter, fast, tail);
    b.switch_to_block(fast);
    let (phi, base) = b.phi(TypeId::I64, &[(pre, iv.initial)]);
    let from = b.ptr_offset(src, base);
    let to = b.ptr_offset(dst, base);
    for lane in 0..WIDTH {
        // Either input may alias a previous store, including the table.
        let (read, write) = if lane == 0 {
            (from, to)
        } else {
            let k = b.const_int(TypeId::I64, lane);
            (b.ptr_offset(from, k), b.ptr_offset(to, k))
        };
        let ch = b.load(read, TypeId::I8, 1);
        let index = b.cast(Opcode::ZExt, ch, TypeId::I64);
        let entry = b.ptr_offset(lut, index);
        let value = b.load(entry, TypeId::I8, 1);
        b.store(write, value, 1);
    }
    let step = b.const_int(TypeId::I64, WIDTH);
    let next = b.add(base, step);
    b.add_phi_incoming(phi, fast, next);
    let more = b.icmp(ICmpPred::Ne, next, limit);
    b.branch(more, fast, tail);
    // Both edges arrive at limit. Preserve even live-out IVs via the old test.
    b.switch_to_block(tail);
    b.jump(lp.header);
    set_inputs(f, iv, tail, limit, latch, iv.next);
    Some(())
}
