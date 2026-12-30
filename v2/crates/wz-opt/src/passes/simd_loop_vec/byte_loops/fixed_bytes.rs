//! Straight-line NEON for small fixed byte maps. A parser can produce both
//! decoded bytes and an OR of per-byte validation flags in the same loop.
//! The two roots share a lane DAG, including loads and comparisons.

use super::*;

const V: TypeId = TypeId::V128_I8;

pub(super) struct Plan {
    block: BlockId,
    exit: BlockId,
    bytes: u32,
    dst: ValueId,
    op: Operation,
}

enum Operation {
    Copy {
        src: ValueId,
        start: u32,
        delta: u32,
    },
    Validate {
        inputs: Vec<ValueId>,
        nodes: Vec<LaneNode>,
        mapped: usize,
        flags: usize,
        live_out: ValueId,
        reduce: Opcode,
    },
    Pack {
        src: ValueId,
        shift: u64,
        op: Opcode,
    },
}

pub(super) fn apply(f: &mut Function, plans: Vec<Plan>) -> bool {
    use crate::passes::util::{batch_replace_uses, batch_unlink_insts_clean};
    let shuffles: usize = plans
        .iter()
        .filter(|p| matches!(p.op, Operation::Pack { .. }))
        .map(|p| p.bytes as usize / 8)
        .sum();
    if plans.is_empty() || f.aux_shuffles.len() + shuffles > u16::MAX as usize {
        return false;
    }
    let mut remap = FxHashMap::default();
    let mut dead = Vec::new();
    for p in &plans {
        dead.extend(f.block_insts(p.block));
    }
    batch_unlink_insts_clean(f, &dead);
    for p in plans {
        emit(f, p, &mut remap);
    }
    batch_replace_uses(f, &remap);
    true
}

fn def(f: &Function, v: ValueId, op: Opcode) -> Option<&Inst> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i = f.insts.get(meta.def as usize)?;
    (i.op == op).then_some(i)
}

// Require a direct, sufficiently large local destination. An incoming pointer
// cannot name this stack frame. Other inputs must be distinct local objects.
fn slot(f: &Function, ptr: ValueId, bytes: u32) -> Option<u32> {
    let index = f.inst_raw_operands(def(f, ptr, Opcode::AddrOfSlot)?)[0];
    let s = f.slots.get(index as usize)?;
    (!s.scalable && s.size >= bytes).then_some(index)
}

pub(super) fn analyze(
    f: &Function,
    b: &CountedLoopBase,
    uses: &OnceCell<Vec<u32>>,
    arch: Arch,
) -> Option<Plan> {
    use Opcode::*;
    if b.top_tested || b.hdr != b.latch {
        return None;
    }
    let start = u32::try_from(const_int_of(f, b.iv_start)?.0).ok()?;
    let bytes = u32::try_from(const_int_of(f, b.iv_end)?.0).ok()?;
    if start >= bytes || bytes - start > 64 {
        return None;
    }
    // Replacing the loop removes every instruction. Reject side effects, hidden
    // control flow, volatile memory and any unsupported carried dependency.
    let mut store = None;
    let mut carry = None;
    let mut loads = 0;
    for iid in f.block_insts(b.hdr) {
        let i = &f.insts[iid.index()];
        if matches!(i.op, Load | Store)
            && (i.flags.contains(InstFlags::VOLATILE) || i.flags.contains(InstFlags::NONTEMPORAL))
        {
            return None;
        }
        match i.op {
            Phi if iid == b.iv_phi_id => (),
            Phi if carry.is_none() && f.value_type(i.result) == Some(TypeId::I8) => carry = Some(i),
            Store if store.is_none() => store = Some(f.inst_raw_operands(i)),
            Load if f.value_type(i.result) == Some(TypeId::I8) => loads += 1,
            PtrOffset | ConstInt | ConstZero | Add | Sub | Mul | Shl | LShr | AShr | ICmp
            | Select | Or | And | Xor | Not | Branch => (),
            _ => return None,
        }
    }
    let store = store?;
    let val = ValueId::new(store[1]);
    if f.value_type(val) != Some(TypeId::I8) || !(1..=4).contains(&loads) {
        return None;
    }
    let defs = block_def_map(f, &[b.hdr]);
    let dst = match_indexed_ptr(f, ValueId::new(store[0]), b.iv_phi, 1, &defs)?;
    let out = slot(f, dst, bytes)?;
    let (op, allowed) = if carry.is_none() && loads == 1 {
        // A fixed contiguous slice, often the last group after an unrolled
        // gather. Preserve the exact interval even when its length is odd.
        let load = def(f, val, Load)?;
        let addr = ValueId::new(f.inst_raw_operands(load)[0]);
        let parts = f.inst_raw_operands(def(f, addr, PtrOffset)?);
        let src = ValueId::new(parts[0]);
        let index = ValueId::new(parts[1]);
        if defs.contains_key(&src) || !defs.contains_key(&val) {
            return None;
        }
        let delta = if index == b.iv_phi {
            0
        } else {
            let args = f.inst_raw_operands(def(f, index, Add)?);
            if args[0] != b.iv_phi.raw() {
                return None;
            }
            u32::try_from(const_int_of(f, ValueId::new(args[1]))?.0).ok()?
        };
        (Operation::Copy { src, start, delta }, None)
    } else if start != 0 || !bytes.is_multiple_of(16) {
        return None;
    } else if let Some(carry) = carry {
        let inc = f.phi_incomings(carry);
        let init = inc.iter().find(|x| x.0 == b.ph)?.1;
        let next = inc.iter().find(|x| x.0 == b.hdr)?.1;
        if inc.len() != 2 || const_int_of(f, init)?.0 != 0 || !defs.contains_key(&next) {
            return None;
        }
        let args = f.inst_raw_operands(def(f, next, Or)?);
        let term = if args[0] == carry.result.raw() {
            ValueId::new(args[1])
        } else if args[1] == carry.result.raw() {
            ValueId::new(args[0])
        } else {
            return None;
        };
        let mut dag = LaneDagBuilder::new_for_arch(TypeId::I8, arch, false, vec![]);
        let mapped = dag.build(f, val, b.iv_phi, &defs, 0)?;
        let flags = dag.build(f, term, b.iv_phi, &defs, 0)?;
        if dag.bases.is_empty() || dag.nodes.len() > 32 {
            return None;
        }
        // For booleans UMAXV implements OR in a single horizontal reduction.
        let boolean = def(f, term, Select).is_some_and(|i| {
            f.inst_raw_operands(i)[1..]
                .iter()
                .all(|&x| const_int_of(f, ValueId::new(x)).is_some_and(|(n, _)| n <= 1))
        });
        (
            Operation::Validate {
                inputs: dag.bases,
                nodes: dag.nodes,
                mapped,
                flags,
                live_out: next,
                reduce: if boolean { VecReduceUMax } else { VecReduceOr },
            },
            Some(next),
        )
    } else {
        if loads != 2 {
            return None;
        }
        (pack(f, val, b.iv_phi, &defs)?, None)
    };
    let (inputs, size) = match &op {
        Operation::Copy { src, delta, .. } => {
            (std::slice::from_ref(src), bytes.checked_add(*delta)?)
        }
        Operation::Validate { inputs, .. } => (inputs.as_slice(), bytes),
        Operation::Pack { src, .. } => (std::slice::from_ref(src), 2 * bytes),
    };
    for &ptr in inputs {
        if !f.value_meta(ptr)?.flags.contains(ValueFlags::IS_PARAM) && slot(f, ptr, size)? == out {
            return None;
        }
    }
    if !live_outs_ok(f, b.hdr, &defs, uses, allowed, false) {
        return None;
    }
    Some(Plan {
        block: b.hdr,
        exit: b.exit_bb,
        bytes,
        dst,
        op,
    })
}

// Match (src[2*i] << k) OP src[2*i+1]. Both byte streams must be present:
// deinterleaving will read the entire 32-byte region.
fn pack(
    f: &Function,
    val: ValueId,
    iv: ValueId,
    defs: &FxHashMap<ValueId, BlockId>,
) -> Option<Operation> {
    let i = f.insts.get(f.value_meta(val)?.def as usize)?;
    if !defs.contains_key(&val)
        || !matches!(i.op, Opcode::Or | Opcode::Xor | Opcode::And | Opcode::Add)
    {
        return None;
    }
    let args = f.inst_raw_operands(i);
    let stream = |raw, index| {
        let load = def(f, ValueId::new(raw), Opcode::Load)?;
        let addr = ValueId::new(f.inst_raw_operands(load)[0]);
        let parts = f.inst_raw_operands(def(f, addr, Opcode::PtrOffset)?);
        let src = ValueId::new(parts[0]);
        let offset = match_scaled_iv_offset(f, ValueId::new(parts[1]), iv, 2)?;
        (offset == index && !defs.contains_key(&src)).then_some(src)
    };
    let shifted = f.inst_raw_operands(def(f, ValueId::new(args[0]), Opcode::Shl)?);
    let shift = const_int_of(f, ValueId::new(shifted[1]))?.0;
    let src = stream(shifted[0], 0)?;
    if shift >= 8 || stream(args[1], 1)? != src {
        return None;
    }
    Some(Operation::Pack {
        src,
        shift: shift as u64,
        op: i.op,
    })
}

fn offset(f: &mut Function, bb: BlockId, ptr: ValueId, at: u32) -> ValueId {
    if at == 0 {
        return ptr;
    }
    let n = append_const_int(f, bb, TypeId::I64, at.into());
    append_val_inst(
        f,
        bb,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[ptr.raw(), n.raw()],
        0,
    )
}

fn binary(f: &mut Function, bb: BlockId, op: Opcode, a: ValueId, b: ValueId) -> ValueId {
    append_val_inst(f, bb, op, InstFlags::NONE, V, &[a.raw(), b.raw()], 0)
}

fn write(f: &mut Function, bb: BlockId, dst: ValueId, at: u32, val: ValueId) {
    let ptr = offset(f, bb, dst, at);
    append_void_inst(
        f,
        bb,
        Opcode::Store,
        InstFlags::NONE,
        &[ptr.raw(), val.raw(), 1],
        0,
    );
}

fn emit(f: &mut Function, p: Plan, remap: &mut FxHashMap<ValueId, ValueId>) {
    let bb = p.block;
    match p.op {
        Operation::Copy { src, start, delta } => {
            let from = offset(f, bb, src, start + delta);
            let to = offset(f, bb, p.dst, start);
            let n = append_const_int(f, bb, TypeId::I64, (p.bytes - start).into());
            append_void_inst(
                f,
                bb,
                Opcode::Memcpy,
                InstFlags::NONE,
                &[to.raw(), from.raw(), n.raw(), 1],
                0,
            );
        }
        Operation::Validate {
            inputs,
            nodes,
            mapped,
            flags,
            live_out,
            reduce,
        } => {
            let splats = precompute_splats(f, bb, V, &nodes);
            let mut acc = None;
            for at in (0..p.bytes).step_by(16) {
                let vals =
                    eval_lane_dag_chunk(f, bb, V, 1, &nodes, &splats, &inputs, &[], at.into());
                write(f, bb, p.dst, at, vals[mapped]);
                acc = Some(match acc {
                    None => vals[flags],
                    Some(prev) => binary(f, bb, Opcode::Or, prev, vals[flags]),
                });
            }
            let result = append_val_inst(
                f,
                bb,
                reduce,
                InstFlags::NONE,
                TypeId::I8,
                &[acc.unwrap().raw()],
                0,
            );
            remap.insert(live_out, result);
        }
        Operation::Pack { src, shift, op } => {
            let amount = append_const_vec_splat(f, bb, V, shift);
            let even = std::array::from_fn::<_, 16, _>(|k| 2 * k as u8);
            let odd = even.map(|k| k + 1);
            for at in (0..p.bytes).step_by(16) {
                let mut load = |n| {
                    let ptr = offset(f, bb, src, n);
                    append_val_inst(f, bb, Opcode::Load, InstFlags::NONE, V, &[ptr.raw(), 1], 0)
                };
                let a = load(2 * at);
                let b = load(2 * at + 16);
                let hi = append_vec_shuffle(f, bb, V, a, b, &even);
                let lo = append_vec_shuffle(f, bb, V, a, b, &odd);
                let top = binary(f, bb, Opcode::Shl, hi, amount);
                let val = binary(f, bb, op, top, lo);
                write(f, bb, p.dst, at, val);
            }
        }
    }
    append_void_inst(f, bb, Opcode::Jump, InstFlags::NONE, &[p.exit.raw()], 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, DataSection, InterpConfig, ModuleBuilder};

    #[derive(PartialEq, Clone, Copy, Debug)]
    enum Case {
        CopyTail,
        Boolean,
        Bits,
        Pack,
        Alias,
        Volatile,
        LiveIndex,
    }

    fn check(case: Case, n: u32, vectorizes: bool) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let input = mb.add_data(
            "input",
            1,
            DataSection::Rodata,
            (0..128).map(|k| ((k * 47 + 19) % 256) as u8).collect(),
        );
        let id = mb.declare_function("decode", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            let ph = b.create_block();
            let body = b.create_block();
            let exit = b.create_block();
            b.switch_to_block(ph);
            let data = b.addr_of_data(input);
            let a = b.create_slot(128, 1);
            let d = b.create_slot(64, 1);
            let src = b.addr_of_slot(a);
            let dst = if case == Case::Alias {
                src
            } else {
                b.addr_of_slot(d)
            };
            let len = b.const_int(TypeId::I64, 128);
            b.memcpy(src, data, len, 1, false);
            let start = if case == Case::CopyTail { 7 } else { 0 };
            let zero = b.const_int(TypeId::I64, start);
            let step = b.const_int(TypeId::I64, 1);
            let end = b.const_int(TypeId::I64, n.into());
            let init = b.const_int(TypeId::I8, 0);
            let one = b.const_int(TypeId::I8, 1);
            let shift = b.const_int(TypeId::I8, 4);
            let cutoff = b.const_int(TypeId::I8, 80);
            b.jump(body);
            b.switch_to_block(body);
            let (iphi, idx) = b.phi(TypeId::I64, &[(ph, zero)]);
            let (mapped, flags) = if case == Case::CopyTail {
                let shifted = b.binop(Opcode::Add, InstFlags::NONE, idx, step);
                let ptr = b.ptr_offset(src, shifted);
                (b.load(ptr, TypeId::I8, 1), init)
            } else if case == Case::Pack {
                let even = b.binop(Opcode::Shl, InstFlags::NONE, idx, step);
                let odd = b.binop(Opcode::Add, InstFlags::NONE, even, step);
                let pa = b.ptr_offset(src, even);
                let pb = b.ptr_offset(src, odd);
                let hi = b.load(pa, TypeId::I8, 1);
                let lo = b.load(pb, TypeId::I8, 1);
                let hi = b.binop(Opcode::Shl, InstFlags::NONE, hi, shift);
                (b.binop(Opcode::Or, InstFlags::NONE, hi, lo), init)
            } else {
                let (aphi, acc) = b.phi(TypeId::I8, &[(ph, init)]);
                let ptr = b.ptr_offset(src, idx);
                let c = b.load(ptr, TypeId::I8, 1);
                let small = b.icmp(ICmpPred::Ult, c, cutoff);
                let delta = b.binop(Opcode::Sub, InstFlags::NONE, c, cutoff);
                let mapped = b.select(small, c, delta);
                let flag = if case == Case::Bits {
                    b.select(small, shift, one)
                } else {
                    b.select(small, init, one)
                };
                let next = b.binop(Opcode::Or, InstFlags::NONE, acc, flag);
                b.add_phi_incoming(aphi, body, next);
                (mapped, next)
            };
            let ptr = b.ptr_offset(dst, idx);
            b.store(ptr, mapped, 1);
            let next = b.binop(Opcode::Add, InstFlags::NONE, idx, step);
            b.add_phi_incoming(iphi, body, next);
            let cond = b.icmp(ICmpPred::Ult, next, end);
            b.branch(cond, body, exit);
            b.switch_to_block(exit);
            let mut hash = b.cast(Opcode::ZExt, flags, TypeId::I64);
            if case == Case::LiveIndex {
                hash = b.binop(Opcode::Add, InstFlags::NONE, hash, idx);
            }
            let factor = b.const_int(TypeId::I64, 31);
            for k in start as u32..n {
                let offset = b.const_int(TypeId::I64, k.into());
                let ptr = b.ptr_offset(dst, offset);
                let byte = b.load(ptr, TypeId::I8, 1);
                let x = b.cast(Opcode::ZExt, byte, TypeId::I64);
                hash = b.binop(Opcode::Mul, InstFlags::NONE, hash, factor);
                hash = b.binop(Opcode::Add, InstFlags::NONE, hash, x);
            }
            b.ret(&[hash]);
            b.finish();
        }
        let mut m = mb.finish();
        if case == Case::Volatile {
            let f = m.defined_func_mut(id).unwrap();
            let store = f.insts.iter_mut().find(|i| i.op == Opcode::Store).unwrap();
            store.flags = InstFlags::VOLATILE;
        }
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let after =
            diff_check_pass(&m, &SimdLoopVecPass, id, &[], cfg, InterpConfig::default()).unwrap();
        let f = after.defined_func(id).unwrap();
        if case == Case::CopyTail {
            assert_eq!(f.insts.iter().filter(|i| i.op == Opcode::Memcpy).count(), 2);
            return;
        }
        assert_eq!(
            f.insts.iter().any(|i| matches!(
                i.op,
                Opcode::VecShuffle | Opcode::VecReduceOr | Opcode::VecReduceUMax
            )),
            vectorizes,
            "{case:?}, length {n}"
        );
    }

    #[test]
    fn byte_maps_preserve_every_output_and_flag() {
        check(Case::CopyTail, 20, true);
        for n in [16, 32, 48, 64] {
            for case in [Case::Boolean, Case::Bits, Case::Pack] {
                check(case, n, true);
            }
        }
    }

    #[test]
    fn keep_partial_chunks_aliases_volatile_and_live_indices_scalar() {
        for case in [Case::Boolean, Case::Pack] {
            check(case, 31, false);
        }
        for case in [Case::Alias, Case::Volatile, Case::LiveIndex] {
            check(case, 32, false);
        }
    }
}
