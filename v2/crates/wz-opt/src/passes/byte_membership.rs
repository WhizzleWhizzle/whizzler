//! Lower a rotated, early-exit byte search over an immutable slice to
//! two ASCII membership masks. Only the choice of exit may be observable.
use super::util::{
    const_int_of, insert_const_int_before, remove_phi_incoming, resolve_rodata_ptr,
    value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};
use wz_ir::{
    BlockId, DataRelocKind, DataSection, Function, GlobalRef, ICmpPred, Inst, InstFlags, InstId,
    Linkage, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

pub(crate) struct ByteMembershipPass;

impl FunctionPass for ByteMembershipPass {
    fn name(&self) -> &'static str {
        "byte-membership"
    }

    fn run(
        &self,
        f: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        let Some(m) = module else {
            return Ok(PreservedAnalyses::ALL);
        };
        if cfg.level != OptLevel::Aggressive
            || !matches!(m.target.arch, Arch::AArch64 | Arch::X86_64)
            || crate::optimize_for_size(cfg.level)
            || f.meta.cold
            || f.blocks.len() < 5
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut uses = None;
        let mut plans = Vec::new();
        for bi in 1..f.blocks.len() {
            let head = BlockId::from_usize(bi);
            if let Some(plan) = recognize(f, m, head, &mut uses) {
                plans.push(plan);
                if plans.len() == 8 {
                    break;
                }
            }
        }
        if plans.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        for plan in plans {
            lower(f, plan);
        }
        f.recompute_cfg();
        Ok(PreservedAnalyses::NONE)
    }
}

fn def(f: &Function, v: ValueId, op: Opcode) -> Option<&Inst> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i = f.insts.get(meta.def as usize)?;
    (i.op == op && i.flags == InstFlags::NONE).then_some(i)
}

fn masks_direct(m: &Module, data: wz_ir::DataId, off: usize, n: u64) -> Option<[u64; 2]> {
    if !(6..=128).contains(&n) {
        return None;
    }
    let bytes = m.data_object(data)?;
    if bytes.writable
        || bytes.section != DataSection::Rodata
        || bytes.relocs.len() > 256
        || !matches!(
            bytes.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::External
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
                | Linkage::AvailableExternally
        )
    {
        return None;
    }
    let end = off.checked_add(n as usize)?;
    let slice = bytes.bytes.get(off..end)?;
    if !bytes.relocs.is_empty() {
        let ptr_w = m.target.pointer_bytes() as u64;
        let (s64, e64) = (off as u64, end as u64);
        if bytes.relocs.iter().any(|r| {
            let pos = u64::from(r.offset);
            pos < e64 && pos + r.kind.byte_width(ptr_w) > s64
        }) {
            return None;
        }
    }
    let mut bits = [0u64; 2];
    for &b in slice {
        *bits.get_mut(usize::from(b >> 6))? |= 1u64 << (b & 63);
    }
    Some(bits)
}

// Accept either a private two-word descriptor with one absolute relocation
// (pre-fold) or a direct immutable `.rodata` pointer + constant/descriptor length
// (post-`fold_rodata_ptr_loads`). Neither descriptor nor pointee may be interposed.
fn masks(f: &Function, m: &Module, base: ValueId, len: ValueId) -> Option<[u64; 2]> {
    let slot = |v| {
        let load = def(f, v, Opcode::Load)?;
        let [addr, 8] = *f.inst_raw_operands(load) else {
            return None;
        };
        resolve_rodata_ptr(f, ValueId::new(addr))
    };
    if let Some((id, 0)) = slot(base) {
        if slot(len)? != (id, 8) || f.value_type(len)? != TypeId::I64 {
            return None;
        }
        let desc = m.data_object(id)?;
        let [rel] = desc.relocs.as_slice() else {
            return None;
        };
        let GlobalRef::Data(data) = rel.target else {
            return None;
        };
        if desc.bytes.len() != 16
            || rel.offset != 0
            || rel.kind != DataRelocKind::AbsPtr
            || rel.addend != 0
            || desc.writable
            || desc.section != DataSection::Rodata
            || !matches!(desc.linkage, Linkage::Internal | Linkage::Private)
        {
            return None;
        }
        let n = u64::from_le_bytes(desc.bytes[8..].try_into().ok()?);
        return masks_direct(m, data, 0, n);
    }
    let (data, off) = resolve_rodata_ptr(f, base)?;
    if let Some((n, 64)) = const_int_of(f, len) {
        return masks_direct(m, data, off, n as u64);
    }
    let (id, 8) = slot(len)? else { return None };
    if f.value_type(len)? != TypeId::I64 {
        return None;
    }
    let desc = m.data_object(id)?;
    let [rel] = desc.relocs.as_slice() else {
        return None;
    };
    let GlobalRef::Data(rel_data) = rel.target else {
        return None;
    };
    if desc.bytes.len() != 16
        || rel.offset != 0
        || rel.kind != DataRelocKind::AbsPtr
        || rel_data != data
        || rel.addend != off as i64
        || desc.writable
        || desc.section != DataSection::Rodata
        || !matches!(
            desc.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::External
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
                | Linkage::AvailableExternally
        )
    {
        return None;
    }
    let n = u64::from_le_bytes(desc.bytes[8..].try_into().ok()?);
    masks_direct(m, data, off, n)
}

struct Plan {
    pre: BlockId,
    pre_has_empty_guard: bool,
    head: BlockId,
    latch: BlockId,
    hit: BlockId,
    miss: BlockId,
    needle: ValueId,
    bits: [u64; 2],
}

fn shape<const N: usize>(f: &Function, bb: BlockId, ops: [Opcode; N]) -> Option<[Inst; N]> {
    let mut it = f.block_insts(bb);
    let mut ids = [InstId::INVALID; N];
    for (id, op) in ids.iter_mut().zip(ops) {
        *id = it.next()?;
        let i = f.insts[id.index()];
        if i.op != op || i.flags != InstFlags::NONE {
            return None;
        }
    }
    it.next()
        .is_none()
        .then(|| ids.map(|id| f.insts[id.index()]))
}

fn recognize(
    f: &Function,
    m: &Module,
    head: BlockId,
    counts: &mut Option<Vec<u32>>,
) -> Option<Plan> {
    use Opcode::{Branch, ICmp, Load, Phi, PtrOffset, ZExt};
    // Rotation can leave the induction update in the header or sink it
    // into the latch. Both shapes must advance the same cursor once.
    let (first, update) = if let Some([phi, inc, load, wide, eq, br]) =
        shape(f, head, [Phi, PtrOffset, Load, ZExt, ICmp, Branch])
    {
        ([phi, load, wide, eq, br], Some(inc))
    } else {
        (shape(f, head, [Phi, Load, ZExt, ICmp, Branch])?, None)
    };
    let [phi, load, wide, eq, br] = first;
    let args = |i: &Inst| f.inst_raw_operands(i);
    let [test, yes, no] = *args(&br) else {
        return None;
    };
    let hit = BlockId::new(yes);
    let latch = BlockId::new(no);
    if hit == latch
        || f.block_preds(latch) != [head]
        || args(&load) != [phi.result.raw(), 1]
        || load.aux != 0
        || f.value_type(load.result)? != TypeId::I8
        || args(&wide) != [load.result.raw()]
        || eq.aux != ICmpPred::Eq as u16
        || test != eq.result.raw()
    {
        return None;
    }
    let [a, b] = *args(&eq) else { return None };
    let other = match wide.result.raw() {
        v if v == a => b,
        v if v == b => a,
        _ => return None,
    };
    let [raw] = *args(def(f, ValueId::new(other), ZExt)?) else {
        return None;
    };
    let needle = ValueId::new(raw);
    if f.value_type(needle)? != TypeId::I8 {
        return None;
    }

    let [inc, done, back] = if let Some(inc) = update {
        let [done, back] = shape(f, latch, [ICmp, Branch])?;
        [inc, done, back]
    } else {
        shape(f, latch, [PtrOffset, ICmp, Branch])?
    };
    let [p, step] = *args(&inc) else { return None };
    let [next, end] = *args(&done) else {
        return None;
    };
    let [stop, exit, repeat] = *args(&back) else {
        return None;
    };
    if p != phi.result.raw()
        || const_int_of(f, ValueId::new(step))? != (1, 64)
        || done.aux != ICmpPred::Eq as u16
        || next != inc.result.raw()
        || stop != done.result.raw()
        || repeat != head.raw()
    {
        return None;
    }
    let miss = BlockId::new(exit);
    let [x, y, z, w] = *args(&phi) else {
        return None;
    };
    let (entry, start, from, update) = if x == no { (z, w, x, y) } else { (x, y, z, w) };
    let pre = BlockId::new(entry);
    if hit == miss
        || from != no
        || update != next
        || pre == latch
        || pre == head
        || f.block_preds(head).len() != 2
        || [hit, miss].iter().any(|bb| [pre, head, latch].contains(bb))
        || [pre, head, latch]
            .iter()
            .any(|bb| f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let (bits, size_opt) = if let Some(po) = def(f, ValueId::new(end), PtrOffset)
        && let [base, size] = *args(po)
        && start == base
    {
        (masks(f, m, ValueId::new(base), ValueId::new(size))?, Some(size))
    } else if let Some((d1, o1)) = resolve_rodata_ptr(f, ValueId::new(start))
        && let Some((d2, o2)) = resolve_rodata_ptr(f, ValueId::new(end))
        && d1 == d2
        && o2 > o1
    {
        (masks_direct(m, d1, o1, (o2 - o1) as u64)?, None)
    } else {
        return None;
    };
    // `pre`: either `if size == 0 { miss } else { head }`, or (when length is already a
    // non-zero compile-time constant `6..=128`) any non-guarded predecessor edge to `head`.
    let mut pre_has_empty_guard = false;
    if let Some(size) = size_opt
        && let Some(guard) = f.insts.get(f.blocks[pre.index()].last_inst.index())
        && guard.op == Branch
        && guard.flags == InstFlags::NONE
        && let [cond, empty, scan] = *args(guard)
        && empty == exit
        && scan == head.raw()
        && let Some(check) = def(f, ValueId::new(cond), ICmp)
        && let [n, zero] = *args(check)
        && check.aux == ICmpPred::Eq as u16
        && n == size
        && const_int_of(f, ValueId::new(zero)) == Some((0, 64))
    {
        pre_has_empty_guard = true;
    } else if size_opt.is_some_and(|s| const_int_of(f, ValueId::new(s)).is_none()) {
        return None;
    }
    // All expected uses are checked above. In particular, neither exit
    // can consume the matched position, loaded value or iteration count.
    let uses = counts.get_or_insert_with(|| value_use_counts(f));
    for (inst, count) in [(phi, 2), (load, 1), (wide, 1), (eq, 1), (inc, 2), (done, 1)] {
        if uses[inst.result.index()] != count {
            return None;
        }
    }
    Some(Plan {
        pre,
        pre_has_empty_guard,
        head,
        latch,
        hit,
        miss,
        needle,
        bits,
    })
}

fn lower(f: &mut Function, p: Plan) {
    let at = f.blocks[p.head.index()].last_inst;
    let [lo, hi, mask, split, limit, one] = [p.bits[0], p.bits[1], 63, 64, 128, 1]
        .map(|n| insert_const_int_before(f, at, TypeId::I64, u128::from(n)));
    let mut emit = |op, ty, aux, ops: &[u32]| {
        let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
        let (ops_start, ops_len) = f.push_operands(ops);
        f.insert_inst_before(
            at,
            Inst {
                op,
                flags: InstFlags::NONE,
                result,
                ops_start,
                ops_len,
                aux,
            },
        );
        result.raw()
    };
    let byte = emit(Opcode::ZExt, TypeId::I64, 0, &[p.needle.raw()]);
    let ult = ICmpPred::Ult as u16;
    let low = emit(Opcode::ICmp, TypeId::I1, ult, &[byte, split.raw()]);
    let word = emit(Opcode::Select, TypeId::I64, 0, &[low, lo.raw(), hi.raw()]);
    // Mask before shifting even for non-ASCII input. Reject high bytes
    // independently so 128..255 can never alias the second word.
    let shift = emit(Opcode::And, TypeId::I64, 0, &[byte, mask.raw()]);
    let shr = emit(Opcode::LShr, TypeId::I64, 0, &[word, shift]);
    let bit = emit(Opcode::And, TypeId::I64, 0, &[shr, one.raw()]);
    let set = emit(
        Opcode::ICmp,
        TypeId::I1,
        ICmpPred::Eq as u16,
        &[bit, one.raw()],
    );
    let ascii = emit(Opcode::ICmp, TypeId::I1, ult, &[byte, limit.raw()]);
    let found = emit(Opcode::And, TypeId::I1, 0, &[ascii, set]);
    let (ops_start, ops_len) = f.push_operands(&[found, p.hit.raw(), p.latch.raw()]);
    f.insts[at.index()].ops_start = ops_start;
    f.insts[at.index()].ops_len = ops_len;
    let mut rewrites = Vec::with_capacity(2);
    if p.pre_has_empty_guard {
        rewrites.push((p.pre, p.head, p.miss));
    }
    rewrites.push((p.latch, p.miss, p.head));
    for (bb, to, dropped) in rewrites {
        let term = f.blocks[bb.index()].last_inst;
        let (ops_start, ops_len) = f.push_operands(&[to.raw()]);
        f.insts[term.index()] = Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        };
        remove_phi_incoming(f, dropped, bb);
    }
    f.branch_weights.retain(|&(bb, _, _)| {
        bb != p.head && bb != p.latch && !(p.pre_has_empty_guard && bb == p.pre)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        DataReloc, FuncId, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    const SET: [u8; 8] = [0, 7, 30, 63, 64, 92, 92, 127];

    fn build(flags: InstFlags, step: u128, escape: bool, early: bool) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function(
            "contains",
            vec![TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let m = mb.module_mut();
        let data = m.add_data_object("bytes", 1, DataSection::Rodata, SET.to_vec());
        m.data_objects[data.index()].linkage = Linkage::Internal;
        let mut bytes = vec![0; 8];
        bytes.extend_from_slice(&(SET.len() as u64).to_le_bytes());
        let desc = m.add_data_object("slice", 8, DataSection::Rodata, bytes);
        let d = &mut m.data_objects[desc.index()];
        d.linkage = Linkage::Internal;
        d.relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(data), 0));

        let mut b = mb.build_function(id);
        let [pre, head, latch, hit, miss] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let arg = b.param(0);
        let key = b.cast(Opcode::ZExt, arg, TypeId::I32);
        let zero = b.const_int(TypeId::I64, 0);
        let stride = b.const_int(TypeId::I64, step);
        let eight = b.const_int(TypeId::I64, 8);
        let slot = b.addr_of_data(desc);
        let start = b.load(slot, TypeId::PTR, 8);
        let field = b.ptr_offset(slot, eight);
        let len = b.load(field, TypeId::I64, 8);
        let end = b.ptr_offset(start, len);
        let empty = b.icmp(ICmpPred::Eq, len, zero);
        b.branch(empty, miss, head);

        b.switch_to_block(head);
        let (iv, p) = b.phi(TypeId::PTR, &[(pre, start)]);
        let next = early.then(|| b.ptr_offset(p, stride));
        let byte = b.load_with_flags(p, TypeId::I8, 1, flags);
        let wide = b.cast(Opcode::ZExt, byte, TypeId::I32);
        let found = b.icmp(ICmpPred::Eq, wide, key);
        b.branch(found, hit, latch);
        b.switch_to_block(latch);
        let next = next.unwrap_or_else(|| b.ptr_offset(p, stride));
        b.add_phi_incoming(iv, latch, next);
        let done = b.icmp(ICmpPred::Eq, next, end);
        b.branch(done, miss, head);

        b.switch_to_block(hit);
        let yes = if escape {
            wide
        } else {
            b.const_int(TypeId::I32, 1)
        };
        b.ret(&[yes]);
        b.switch_to_block(miss);
        let no = b.const_int(TypeId::I32, 0);
        b.ret(&[no]);
        b.finish();
        (mb.finish(), id)
    }

    fn apply(m: &mut Module, id: FuncId) -> bool {
        let mut f = m.defined_func(id).unwrap().clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, m.target);
        let changed = ByteMembershipPass
            .run(&mut f, Some(m), &cfg, &mut FunctionAnalysisCache::default())
            .unwrap();
        *m.defined_func_mut(id).unwrap() = f;
        changed == PreservedAnalyses::NONE
    }

    #[test]
    fn all_bytes_match_including_word_boundaries() {
        for early in [true, false] {
            let (mut m, id) = build(InstFlags::NONE, 1, false, early);
            verify_module(&m).unwrap();
            assert!(apply(&mut m, id));
            verify_module(&m).unwrap();
            let mut vm = Interpreter::new(&m, InterpConfig::default());
            for byte in 0..=255u8 {
                let arg = InterpValue::int(u128::from(byte), 8);
                let InterpStatus::Returned(out) = vm.run(id, &[arg]).unwrap().status else {
                    panic!("unexpected exit for {byte}");
                };
                assert_eq!(
                    out[0].as_u64(),
                    Some(u64::from(SET.contains(&byte))),
                    "{byte}"
                );
            }
        }
    }

    #[test]
    fn rejects_observable_or_non_unit_scans() {
        for (flags, step, escape) in [
            (InstFlags::VOLATILE, 1, false),
            (InstFlags::NONE, 2, false),
            (InstFlags::NONE, 1, true),
        ] {
            let (mut m, id) = build(flags, step, escape, true);
            assert!(!apply(&mut m, id));
        }
    }

    #[test]
    fn rejects_unproven_slice_contents() {
        for case in 0..6 {
            let (mut m, id) = build(InstFlags::NONE, 1, false, true);
            match case {
                0 => m.data_objects[0].writable = true,
                1 => m.data_objects[1].writable = true,
                2 => m.data_objects[1].relocs[0].addend = 1,
                3 => m.data_objects[1].bytes[8] = 9,
                4 => m.data_objects[1].bytes[8] = 0,
                _ => m.data_objects[0].bytes[0] = 128,
            }
            assert!(!apply(&mut m, id));
        }
    }

    #[test]
    fn folds_direct_folded_rodata_ptr_and_const_len_without_empty_guard() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function(
            "contains_direct",
            vec![TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let m = mb.module_mut();
        let data = m.add_data_object("bytes", 1, DataSection::Rodata, SET.to_vec());
        m.data_objects[data.index()].linkage = Linkage::Internal;
        // Also verify `resolve_immutable_rodata_slice` reads reloc-free bytes inside a
        // fat-pointer descriptor that carries an AbsPtr reloc at offset 0.
        let mut desc_bytes = vec![0u8; 8];
        desc_bytes.extend_from_slice(&(SET.len() as u64).to_le_bytes());
        let desc = m.add_data_object("slice_desc", 8, DataSection::Rodata, desc_bytes);
        let d = &mut m.data_objects[desc.index()];
        d.linkage = Linkage::Internal;
        d.relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(data), 0));

        let mut b = mb.build_function(id);
        let [pre, head, latch, hit, miss] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let arg = b.param(0);
        let key = b.cast(Opcode::ZExt, arg, TypeId::I32);
        let stride = b.const_int(TypeId::I64, 1);
        let start = b.addr_of_data(data);
        let len = b.const_int(TypeId::I64, SET.len() as u128);
        let end = b.ptr_offset(start, len);
        b.jump(head);

        b.switch_to_block(head);
        let (iv, p) = b.phi(TypeId::PTR, &[(pre, start)]);
        let next = b.ptr_offset(p, stride);
        let byte = b.load(p, TypeId::I8, 1);
        let wide = b.cast(Opcode::ZExt, byte, TypeId::I32);
        let found = b.icmp(ICmpPred::Eq, wide, key);
        b.branch(found, hit, latch);

        b.switch_to_block(latch);
        b.add_phi_incoming(iv, latch, next);
        let done = b.icmp(ICmpPred::Eq, next, end);
        b.branch(done, miss, head);

        b.switch_to_block(hit);
        let yes = b.const_int(TypeId::I32, 1);
        b.ret(&[yes]);
        b.switch_to_block(miss);
        let no = b.const_int(TypeId::I32, 0);
        b.ret(&[no]);
        b.finish();

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        assert!(apply(&mut m, id), "direct AddrOfGlobal + ConstInt(len) loop must fold");
        verify_module(&m).unwrap();
        let mut vm = Interpreter::new(&m, InterpConfig::default());
        for byte in 0..=255u8 {
            let arg = InterpValue::int(u128::from(byte), 8);
            let InterpStatus::Returned(out) = vm.run(id, &[arg]).unwrap().status else {
                panic!("unexpected exit for {byte}");
            };
            assert_eq!(out[0].as_u64(), Some(u64::from(SET.contains(&byte))), "{byte}");
        }
    }
}
