//! Direct calls through immutable function tables exposed by inlining.
pub(super) mod callback;
use crate::passes::util::resolve_rodata_ptr;
use wz_ir::{
    CallTarget, DataId, DataRelocKind, DataSection, FuncId, Function, GlobalRef, Inst, InstFlags,
    Linkage, Module, Opcode, Signature, TypeId, ValueFlags, ValueId,
};

fn is_non_interposable(linkage: Linkage) -> bool {
    !matches!(linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
}

fn def(f: &Function, v: ValueId) -> Option<&Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize)
}

fn rodata_abs_reloc(module: &Module, id: DataId, offset: usize) -> Option<(GlobalRef, i64)> {
    let width = module.target.pointer_bytes() as u64;
    let start = offset as u64;
    let end = start.checked_add(width)?;
    let data = module.data_object(id)?;
    if end > data.bytes.len() as u64
        || data.writable
        || data.section != DataSection::Rodata
        || data.bytes.is_empty()
        || !is_non_interposable(data.linkage)
        || data.relocs.len() > 256
    {
        return None;
    }
    // The entire load must be covered by one absolute pointer relocation.
    let mut overlaps = data.relocs.iter().filter(|r| {
        let pos = u64::from(r.offset);
        pos < end && pos + r.kind.byte_width(width) > start
    });
    let reloc = overlaps.next()?;
    if u64::from(reloc.offset) != start
        || overlaps.next().is_some()
        || reloc.kind != DataRelocKind::AbsPtr
    {
        return None;
    }
    Some((reloc.target, reloc.addend))
}

fn resolve_rodata_ptr_ind(module: &Module, f: &Function, addr: ValueId) -> Option<(DataId, usize)> {
    if let Some(hit) = resolve_rodata_ptr(f, addr) {
        return Some(hit);
    }
    let mut cur = addr;
    let mut extra_off: i64 = 0;
    for _ in 0..8 {
        let Some(inst) = def(f, cur) else { break };
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::Bitcast if f.value_type(cur) == Some(TypeId::PTR) && !ops.is_empty() => {
                cur = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (bits, w) = crate::passes::util::const_int_of(f, ValueId::new(ops[1]))?;
                let d = crate::passes::util::sign_extend_bits(bits, w) as i64;
                extra_off = extra_off.checked_add(d)?;
                cur = ValueId::new(ops[0]);
            }
            _ => break,
        }
    }
    let load = def(f, cur)?;
    if load.op != Opcode::Load
        || load.flags.contains(InstFlags::VOLATILE)
        || f.value_type(cur) != Some(TypeId::PTR)
    {
        return None;
    }
    let base_addr = ValueId::new(*f.inst_raw_operands(load).first()?);
    let (outer_id, outer_off) = resolve_rodata_ptr(f, base_addr)?;
    let (GlobalRef::Data(inner_id), addend) = rodata_abs_reloc(module, outer_id, outer_off)? else {
        return None;
    };
    let final_off = usize::try_from(addend.checked_add(extra_off)?).ok()?;
    Some((inner_id, final_off))
}

fn callee_matches_sig(module: &Module, fid: FuncId, sig: &Signature) -> bool {
    if let Some(callee) = module.defined_func(fid) {
        is_non_interposable(callee.meta.linkage) && callee.sig == *sig
    } else if let Some(ext) = module.extern_func(fid) {
        is_non_interposable(ext.linkage) && ext.sig == *sig
    } else {
        false
    }
}

fn target(module: &Module, f: &Function, call: &Inst) -> Option<FuncId> {
    let CallTarget::Indirect(sig) = &f.aux_calls.get(call.aux as usize)?.target else {
        return None;
    };
    let ptr_idx = if call.op == Opcode::Invoke { 2 } else { 0 };
    let mut ptr = ValueId::new(*f.inst_raw_operands(call).get(ptr_idx)?);
    for _ in 0..8 {
        let Some(inst) = def(f, ptr) else { break };
        if inst.op == Opcode::Bitcast
            && f.value_type(ptr) == Some(TypeId::PTR)
            && let Some(&src) = f.inst_raw_operands(inst).first()
        {
            ptr = ValueId::new(src);
        } else {
            break;
        }
    }
    let inst = def(f, ptr)?;
    if inst.op == Opcode::AddrOfGlobal && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
        let fid = FuncId::new(*f.inst_raw_operands(inst).first()?);
        return callee_matches_sig(module, fid, sig).then_some(fid);
    }
    if inst.op != Opcode::Load
        || inst.flags.contains(InstFlags::VOLATILE)
        || f.value_type(ptr) != Some(TypeId::PTR)
    {
        return None;
    }
    let addr = ValueId::new(*f.inst_raw_operands(inst).first()?);
    let (id, offset) = resolve_rodata_ptr_ind(module, f, addr)?;
    let (GlobalRef::Func(fid), 0) = rodata_abs_reloc(module, id, offset)? else {
        return None;
    };
    callee_matches_sig(module, fid, sig).then_some(fid)
}

/// Inspect newly cloned instructions (and rewrite `IndirectCall` / indirect `Invoke` /
/// indirect `TailCall`). Leave the dead load to normal dead-code elimination.
pub(super) fn resolve_calls(module: &mut Module, ci: usize, start: usize) {
    for i in start..module.functions[ci].insts.len() {
        let (op, fid) = {
            let f = &module.functions[ci];
            if f.aux_calls.len() >= u16::MAX as usize {
                break;
            }
            let inst = &f.insts[i];
            if !matches!(inst.op, Opcode::IndirectCall | Opcode::Invoke | Opcode::TailCall)
                || matches!(inst.ops_len, 0 | u16::MAX)
            {
                continue;
            }
            let Some(fid) = target(module, f, inst) else {
                continue;
            };
            (inst.op, fid)
        };
        let f = &mut module.functions[ci];
        let mut cd = f.aux_calls[f.insts[i].aux as usize].clone();
        cd.target = CallTarget::Direct(fid);
        let new_aux = f.aux_calls.len() as u16;
        f.aux_calls.push(cd);
        match op {
            Opcode::IndirectCall => {
                let call = &mut f.insts[i];
                call.op = Opcode::Call;
                call.aux = new_aux;
                call.ops_start += 1;
                call.ops_len -= 1;
            }
            Opcode::TailCall => {
                let call = &mut f.insts[i];
                call.aux = new_aux;
                call.ops_start += 1;
                call.ops_len -= 1;
            }
            Opcode::Invoke => {
                let old_ops = f.inst_raw_operands(&f.insts[i]);
                let mut new_ops = Vec::with_capacity(old_ops.len() - 1);
                new_ops.push(old_ops[0]);
                new_ops.push(old_ops[1]);
                new_ops.extend_from_slice(&old_ops[3..]);
                let (os, ol) = f.push_operands(&new_ops);
                let call = &mut f.insts[i];
                call.aux = new_aux;
                call.ops_start = os;
                call.ops_len = ol;
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn direct_only_for_exact_immutable_slot() {
    use wz_ir::{CallingConv, DataReloc, ModuleBuilder, Signature, TargetSpec, verify_module};
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let id = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
    let callback = mb.declare_function(
        "identity",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut b = mb.build_function(callback);
    let bb = b.create_block();
    b.switch_to_block(bb);
    let arg = b.param(0);
    b.ret(&[arg]);
    b.finish();
    let data = mb
        .module_mut()
        .add_data_object("table", 8, DataSection::Rodata, vec![0; 16]);
    let table = &mut mb.module_mut().data_objects[data.index()];
    table.linkage = Linkage::Internal;
    table
        .relocs
        .push(DataReloc::abs_ptr(8, GlobalRef::Func(callback), 0));
    let mut b = mb.build_function(id);
    let bb = b.create_block();
    b.switch_to_block(bb);
    let ptr = b.addr_of_data(data);
    let offset = b.const_int(TypeId::I64, 8);
    let addr = b.ptr_offset(ptr, offset);
    let loaded = b.load(addr, TypeId::PTR, 8);
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    let result = b.indirect_call(loaded, sig, &[offset], None, None).unwrap();
    b.ret(&[result]);
    b.finish();
    let mut m = mb.finish();
    m.defined_func_mut(callback).unwrap().meta.linkage = Linkage::Internal;
    let ci = m.functions.iter().position(|f| f.id == id).unwrap();
    let index = m.functions[ci].value_meta(result).unwrap().def as usize;
    let relocs = &mut m.data_objects[data.index()].relocs;
    relocs.push(DataReloc::abs_ptr(7, GlobalRef::Func(callback), 0));
    resolve_calls(&mut m, ci, 0);
    assert_eq!(m.functions[ci].insts[index].op, Opcode::IndirectCall);
    m.data_objects[data.index()].relocs.pop();
    for (writable, addend, expected) in [(true, 0, false), (false, 1, false), (false, 0, true)] {
        let table = &mut m.data_objects[data.index()];
        table.writable = writable;
        table.relocs[0].addend = addend;
        resolve_calls(&mut m, ci, 0);
        let f = &m.functions[ci];
        assert_eq!(f.insts[index].op == Opcode::Call, expected);
    }
    m.functions[ci].compact_aux_tables();
    verify_module(&m).unwrap();
}
