//! Unroll runs of equal adjacent bytes with an effectful mismatch edge.
//! The mismatch can change the rest of the table or unwind. A masked
//! index proves arithmetic bounds, not that later bytes are readable.
#[path = "ptr_base_split.rs"]
mod ptr_base_split;

use wz_ir::{
    BlockId, Function, FunctionBuilder, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use super::util::{const_int_of, replace_use_in_inst, split_block_before, value_use_counts};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

const WIDTH: u128 = 8;

pub(crate) struct RepeatedBytePass;

impl FunctionPass for RepeatedBytePass {
    fn name(&self) -> &'static str {
        "repeated-byte"
    }

    fn run(
        &self,
        f: &mut Function,
        _: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive
            || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
            || crate::optimize_for_size(cfg.level)
            || f.meta.cold
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let split_changed = ptr_base_split::split_large_ptr_offsets(f);
        if f.blocks.len() < 4 {
            return Ok(if split_changed {
                PreservedAnalyses::CFG
            } else {
                PreservedAnalyses::ALL
            });
        }
        // Only inspect the original blocks. The two address temporaries
        // stay on the scalar path and must have no other users.
        let mut counts = None;
        let mut changed = 0;
        for bi in 0..f.blocks.len() {
            let head = BlockId::from_usize(bi);
            let Some(scan) = recognize(f, head) else {
                continue;
            };
            // A run is unlikely when the profile favours a change of byte.
            if f.branch_weight(head)
                .is_some_and(|(same, changed)| same <= changed)
            {
                continue;
            }
            let uses = counts.get_or_insert_with(|| value_use_counts(f));
            if [scan.mask, scan.addr]
                .iter()
                .any(|id| uses[f.insts[id.index()].result.index()] != 1)
            {
                continue;
            }
            expand(f, head, scan);
            changed += 1;
            if changed == 4 {
                break;
            }
        }
        if changed == 0 {
            Ok(if split_changed {
                PreservedAnalyses::CFG
            } else {
                PreservedAnalyses::ALL
            })
        } else {
            f.recompute_cfg();
            Ok(PreservedAnalyses::NONE)
        }
    }
}

struct Scan {
    index: InstId,
    previous: InstId,
    mask: InstId,
    addr: InstId,
    load: InstId,
    cmp: InstId,
    base: ValueId,
    limit: u128,
}

fn shape<const N: usize>(f: &Function, bb: BlockId, ops: [Opcode; N]) -> Option<[InstId; N]> {
    let block = &f.blocks[bb.index()];
    if block.cold || block.region.is_valid() {
        return None;
    }
    let mut ids = [InstId::INVALID; N];
    let mut iter = f.block_insts(bb);
    for (id, op) in ids.iter_mut().zip(ops) {
        *id = iter.next()?;
        let inst = f.insts[id.index()];
        if inst.op != op || inst.flags != InstFlags::NONE {
            return None;
        }
    }
    iter.next().is_none().then_some(ids)
}

fn recognize(f: &Function, head: BlockId) -> Option<Scan> {
    use Opcode::{Add, And, Branch, ICmp, Load, Phi, PtrOffset};

    let [a, b, mask, addr, load, cmp, br] =
        shape(f, head, [Phi, Phi, And, PtrOffset, Load, ICmp, Branch])?;
    let inst = |id: InstId| &f.insts[id.index()];
    let val = |id| inst(id).result;
    let args = |id| f.inst_raw_operands(inst(id));
    let (index, previous) = match (f.value_type(val(a))?, f.value_type(val(b))?) {
        (TypeId::I64, TypeId::I8) => (a, b),
        (TypeId::I8, TypeId::I64) => (b, a),
        _ => return None,
    };
    let [iv, bits] = *args(mask) else { return None };
    let [base, offset] = *args(addr) else {
        return None;
    };
    let [cond, yes, no] = *args(br) else {
        return None;
    };
    let latch = BlockId::new(yes);
    if latch == head
        || yes == no
        || iv != val(index).raw()
        || offset != val(mask).raw()
        || args(load) != [val(addr).raw(), 1]
        || inst(load).aux != 0
        || f.value_type(val(load))? != TypeId::I8
        || inst(cmp).aux != ICmpPred::Eq as u16
        || args(cmp) != [val(load).raw(), val(previous).raw()]
        || cond != val(cmp).raw()
    {
        return None;
    }

    let [add, test, branch] = shape(f, latch, [Add, ICmp, Branch])?;
    let [i, step] = *args(add) else { return None };
    let [next, bound] = *args(test) else {
        return None;
    };
    let [more, back, exit] = *args(branch) else {
        return None;
    };
    let carries = |id, v| args(id).len() == 4 && args(id).as_chunks::<2>().0.contains(&[yes, v]);
    if i != iv
        || const_int_of(f, ValueId::new(step))? != (1, 64)
        || next != val(add).raw()
        || more != val(test).raw()
        || back != head.raw()
        || exit == back
        || !carries(index, next)
        || !carries(previous, val(load).raw())
    {
        return None;
    }
    let (bound, 64) = const_int_of(f, ValueId::new(bound))? else {
        return None;
    };
    let limit = match ICmpPred::from_u16(inst(test).aux)? {
        ICmpPred::Ule => bound,
        ICmpPred::Ult => bound.checked_sub(1)?,
        _ => return None,
    };
    let (mask_bits, 64) = const_int_of(f, ValueId::new(bits))? else {
        return None;
    };
    if limit < 2 * WIDTH
        || limit > i64::MAX as u128
        || limit > mask_bits
        || !(mask_bits + 1).is_power_of_two()
    {
        return None;
    }
    Some(Scan {
        index,
        previous,
        mask,
        addr,
        load,
        cmp,
        base: ValueId::new(base),
        limit,
    })
}

// Give the original instruction a local result. Its old SSA name is
// defined by a phi at the join so even nonlocal uses see the right lane.
fn local_result(f: &mut Function, id: InstId) -> ValueId {
    let old = f.insts[id.index()].result;
    let ty = f.values[old.index()].ty;
    let local = f.alloc_value(id.raw(), ty, ValueFlags::NONE);
    f.insts[id.index()].result = local;
    local
}

fn expand(f: &mut Function, head: BlockId, s: Scan) {
    let (same, changed) = f.branch_weight(head).unwrap_or((8, 1));
    let scalar = split_block_before(f, head, s.mask);
    let join = split_block_before(f, scalar, s.cmp);
    let original = [s.index, s.previous, s.load].map(|id| f.insts[id.index()].result);
    let i = local_result(f, s.index);
    let previous = local_result(f, s.previous);
    let byte = local_result(f, s.load);
    replace_use_in_inst(f, s.mask, original[0], i);
    let mut incoming = vec![(scalar, [i, previous, byte])];

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(scalar);
    b.jump(join);
    b.switch_to_block(head);
    // Use subtraction on the constant. Even an out-of-range initial
    // index must fall back to the original masked load and wrapping add.
    // Reserve one scalar iteration to preserve every exit definition.
    let last = b.const_int(TypeId::I64, s.limit - WIDTH);
    let fits = b.icmp(ICmpPred::Ule, i, last);
    let first = b.create_block();
    b.branch(fits, first, scalar);
    b.set_branch_weight(head, 8, 1);

    b.switch_to_block(first);
    let start = b.ptr_offset(s.base, i);
    let mut prev = previous;
    for k in 0..WIDTH {
        let ptr = if k == 0 {
            start
        } else {
            let delta = b.const_int(TypeId::I64, k);
            b.ptr_offset(start, delta)
        };
        let cur = b.load(ptr, TypeId::I8, 1);
        let equal = b.icmp(ICmpPred::Eq, cur, prev);
        let next = b.create_block();
        let miss = b.create_block();
        // Keep matching lanes contiguous and put the mismatch stubs out of line.
        b.set_branch_weight(b.current_block(), same, changed);
        b.branch(equal, next, miss);
        b.switch_to_block(miss);
        let at = if k == 0 {
            i
        } else {
            let delta = b.const_int(TypeId::I64, k);
            b.add(i, delta)
        };
        incoming.push((miss, [at, prev, cur]));
        b.jump(join);
        b.switch_to_block(next);
        prev = cur;
    }
    let width = b.const_int(TypeId::I64, WIDTH);
    let advanced = b.add(i, width);
    let done = b.current_block();
    b.jump(head);
    b.add_phi_incoming(s.index, done, advanced);
    b.add_phi_incoming(s.previous, done, prev);

    for (column, result) in original.into_iter().enumerate() {
        let mut words = Vec::with_capacity(incoming.len() * 2);
        for (pred, values) in &incoming {
            words.extend([pred.raw(), values[column].raw()]);
        }
        let (ops_start, ops_len) = f.push_operands(&words);
        let phi = Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            result,
            ops_start,
            ops_len,
            aux: 0,
        };
        let id = f.insert_inst_before(s.cmp, phi);
        f.values[result.index()].def = id.raw();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        FuncId, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    fn sample(stop: bool, mask: u128, step: u128, flags: InstFlags) -> (Module, FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function(
            "runs",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(id);
        let [entry, head, miss, latch, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let base = b.param(0);
        let start = b.param(1);
        let initial = b.const_int(TypeId::I8, 0);
        let limit = b.const_int(TypeId::I64, 31);
        let bits = b.const_int(TypeId::I64, mask);
        let stride = b.const_int(TypeId::I64, step);
        b.jump(head);
        b.switch_to_block(head);
        let (iv, i) = b.phi(TypeId::I64, &[(entry, start)]);
        let (last, prev) = b.phi(TypeId::I8, &[(entry, initial)]);
        let offset = b.binop(Opcode::And, InstFlags::NONE, i, bits);
        let ptr = b.ptr_offset(base, offset);
        let byte = b.load_with_flags(ptr, TypeId::I8, 1, flags);
        let same = b.icmp(ICmpPred::Eq, byte, prev);
        b.branch(same, latch, miss);
        b.switch_to_block(miss);
        if stop {
            b.ret(&[i]);
        } else {
            // Overwrite both this byte and the next. The next iteration
            // must still compare against the original value of this byte.
            let at = b.binop(Opcode::And, InstFlags::NONE, i, bits);
            let here = b.ptr_offset(base, at);
            b.store(here, prev, 1);
            let after = b.add(i, stride);
            let wrapped = b.binop(Opcode::And, InstFlags::NONE, after, bits);
            let future = b.ptr_offset(base, wrapped);
            b.store(future, byte, 1);
            b.jump(latch);
        }
        b.switch_to_block(latch);
        let next = b.add(i, stride);
        b.add_phi_incoming(iv, latch, next);
        b.add_phi_incoming(last, latch, byte);
        let more = b.icmp(ICmpPred::Ule, next, limit);
        b.branch(more, head, exit);
        b.switch_to_block(exit);
        let wide = b.cast(Opcode::ZExt, byte, TypeId::I64);
        let out = b.add(next, wide);
        b.ret(&[out]);
        b.finish();
        (mb.finish(), id)
    }

    fn optimize(m: &mut Module, id: FuncId) -> bool {
        verify_module(m).unwrap();
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let result = RepeatedBytePass
            .run(
                m.defined_func_mut(id).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        verify_module(m).unwrap();
        result == PreservedAnalyses::NONE
    }

    fn run(m: &Module, id: FuncId, buf: &[u8], start: i64) -> (u64, Vec<u8>) {
        let mut vm = Interpreter::new(m, InterpConfig::default());
        let p = vm.memory_mut().alloc_external(buf, 1, true);
        let args = [InterpValue::Ptr(p), InterpValue::i64(start)];
        let InterpStatus::Returned(values) = vm.run(id, &args).unwrap().status else {
            panic!("scan did not return");
        };
        let bytes = vm.memory().read_alloc_bytes(p.alloc.unwrap()).unwrap();
        (values[0].as_u64().unwrap(), bytes.to_vec())
    }

    #[test]
    fn no_load_after_first_difference() {
        let (mut m, id) = sample(true, 31, 1, InstFlags::NONE);
        assert!(optimize(&mut m, id));
        for pos in 0..32 {
            let mut bytes = vec![0; pos + 1];
            bytes[pos] = 255;
            assert_eq!(run(&m, id, &bytes, 0).0, pos as u64);
        }
    }

    #[test]
    fn changed_bytes_tail_and_wrapping_entry() {
        let (m, id) = sample(false, 31, 1, InstFlags::NONE);
        let mut opt = m.clone();
        assert!(optimize(&mut opt, id));
        for pos in 0..=32 {
            let mut bytes = [0; 32];
            bytes[pos..].fill(201);
            for start in [-1, 0, 1, 7, 23, 24, 31, 32] {
                assert_eq!(run(&opt, id, &bytes, start), run(&m, id, &bytes, start));
            }
        }
    }

    #[test]
    fn skip_when_mismatches_are_likely() {
        let (mut m, id) = sample(true, 31, 1, InstFlags::NONE);
        m.defined_func_mut(id)
            .unwrap()
            .set_branch_weight(BlockId::new(1), 1, 8);
        assert!(!optimize(&mut m, id));
    }

    #[test]
    fn rejects_volatile_mask_holes_and_other_strides() {
        for (mask, step, flags) in [
            (31, 1, InstFlags::VOLATILE),
            (47, 1, InstFlags::NONE),
            (15, 1, InstFlags::NONE),
            (31, 2, InstFlags::NONE),
        ] {
            let (mut m, id) = sample(false, mask, step, flags);
            assert!(!optimize(&mut m, id));
        }
    }
}
