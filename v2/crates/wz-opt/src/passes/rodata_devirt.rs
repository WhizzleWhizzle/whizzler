//! General `.rodata` function-pointer & direct-callee devirtualization (`IndirectCall` /
//! indirect `Invoke` / indirect `TailCall` -> direct `Call` / `Invoke` / `TailCall`).
//!
//! Resolves immutable non-interposable `.rodata` function-pointer tables (including `External`,
//! `LinkOnceOdr`, and `WeakOdr` statics such as Rust `std::thread::LocalKey` / Tokio `CONTEXT`,
//! `<String as fmt::Write>` vtables, and `WAKER_VTABLE`) to both defined and `ExternFunc`
//! targets, as well as direct `AddrOfGlobal(Func)` and 1-level `.rodata -> .rodata` chains.

use super::ParamConstState;
use crate::passes::util::resolve_rodata_ptr;
use wz_ir::{
    CallTarget, DataId, DataRelocKind, DataSection, FuncId, Function, GlobalRef, Inst,
    InstFlags, Linkage, Module, Opcode, Signature, TypeId, ValueFlags, ValueId,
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

fn strip_ptr_casts(f: &Function, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let Some(inst) = def(f, v) else { break };
        if inst.op == Opcode::Bitcast
            && f.value_type(v) == Some(TypeId::PTR)
            && let Some(&src) = f.inst_raw_operands(inst).first()
        {
            v = ValueId::new(src);
        } else {
            break;
        }
    }
    v
}

/// Looks up the single exact `AbsPtr` relocation covering `[offset, offset + ptr_bytes)` in an
/// immutable non-interposable `.rodata` object.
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

/// Resolves `addr` to an immutable `.rodata` `(DataId, offset)` directly or through one level
/// of `.rodata -> .rodata` absolute-pointer indirection.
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
    let final_off = addend.checked_add(extra_off)?;
    let final_off = usize::try_from(final_off).ok()?;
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

/// An immutable pointer slot may be passed to a wrapper instead of loaded
/// locally. Record the target, never the placeholder bytes in the object.
pub(super) fn callback_at_base(module: &Module, f: &Function, arg: ValueId) -> Option<FuncId> {
    let (id, off) = resolve_rodata_ptr(f, arg)?;
    match rodata_abs_reloc(module, id, off)? {
        (GlobalRef::Func(fid), 0) => Some(fid),
        _ => None,
    }
}

/// Resolves an indirect callee pointer `raw_ptr` to a proven direct `FuncId` matching `sig`.
fn resolve_indirect_callee(
    module: &Module,
    f: &Function,
    raw_ptr: ValueId,
    sig: &Signature,
    params: &[ParamConstState],
) -> Option<FuncId> {
    let ptr = strip_ptr_casts(f, raw_ptr);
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
    if !params.is_empty()
        && let Some(idx) = f.params.iter().position(|&v| v == addr)
        && f.sig.param_attr(idx) == wz_ir::ParamAttrs::PLAIN
        && let ParamConstState::Callback(fid) = params[idx]
    {
        return callee_matches_sig(module, fid, sig).then_some(fid);
    }
    let (data_id, offset) = resolve_rodata_ptr_ind(module, f, addr)?;
    let (GlobalRef::Func(fid), 0) = rodata_abs_reloc(module, data_id, offset)? else {
        return None;
    };
    callee_matches_sig(module, fid, sig).then_some(fid)
}

/// Devirtualizes indirect calls (`IndirectCall`, indirect `Invoke`, indirect `TailCall`) in
/// `module.functions[ci]` using optional parameter facts. Returns `true` if any call changed.
pub(super) fn resolve_calls_in_func(module: &mut Module, ci: usize, params: &[ParamConstState]) -> bool {
    let mut changed = false;
    let inst_count = module.functions[ci].insts.len();
    for i in 0..inst_count {
        let (op, fid) = {
            let f = &module.functions[ci];
            if f.aux_calls.len() >= u16::MAX as usize {
                break;
            }
            let inst = &f.insts[i];
            if !matches!(inst.op, Opcode::IndirectCall | Opcode::Invoke | Opcode::TailCall)
                || inst.ops_len == u16::MAX
                || !f.inst_links[i].block.is_valid()
            {
                continue;
            }
            let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
                continue;
            };
            let CallTarget::Indirect(sig) = &cd.target else {
                continue;
            };
            let ops = f.inst_raw_operands(inst);
            let ptr_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
            let Some(&raw_ptr) = ops.get(ptr_idx) else {
                continue;
            };
            let Some(fid) = resolve_indirect_callee(module, f, ValueId::new(raw_ptr), sig, params) else {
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
        changed = true;
    }
    changed
}

/// Devirtualizes indirect `.rodata` function-pointer calls across every non-empty function in
/// `module`. Returns the list of mutated `FuncId`s so callers can invalidate caches selectively.
pub fn devirtualize_module(module: &mut Module) -> Vec<FuncId> {
    let mut mutated = Vec::new();
    for ci in 0..module.functions.len() {
        let has_indirect = {
            let f = &module.functions[ci];
            !f.blocks.is_empty()
                && f.aux_calls
                    .iter()
                    .any(|cd| matches!(cd.target, CallTarget::Indirect(_)))
        };
        if has_indirect && resolve_calls_in_func(module, ci, &[]) {
            mutated.push(module.functions[ci].id);
        }
    }
    mutated
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, DataReloc, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn devirtualizes_external_rodata_extern_def_indirection_and_invoke() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let ext_cb = mb.declare_extern("ext_add_ten", sig.clone());
        let def_cb = mb.declare_function_sig("def_add_one", sig.clone());
        {
            let mut fb = mb.build_function(def_cb);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let one = fb.const_int(TypeId::I64, 1);
            let r = fb.add(x, one);
            fb.ret(&[r]);
            fb.finish();
        }
        let weak_cb = mb.declare_function_sig("weak_cb", sig.clone());
        {
            let mut fb = mb.build_function(weak_cb);
            fb.func_mut().meta.linkage = Linkage::WeakAny;
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.finish();
        }
        let pers = mb.declare_extern(
            "personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );

        let vtable = mb.add_data("vtable", 8, DataSection::Rodata, vec![0; 24]);
        mb.module_mut().data_objects[vtable.index()].linkage = Linkage::LinkOnceOdr;
        mb.module_mut().data_objects[vtable.index()].relocs.extend([
            DataReloc::abs_ptr(0, GlobalRef::Func(ext_cb), 0),
            DataReloc::abs_ptr(8, GlobalRef::Func(def_cb), 0),
            DataReloc::abs_ptr(16, GlobalRef::Func(weak_cb), 0),
        ]);

        let outer = mb.add_data("outer_key", 8, DataSection::Rodata, vec![0; 8]);
        mb.module_mut().data_objects[outer.index()].linkage = Linkage::External;
        mb.module_mut().data_objects[outer.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(vtable), 0));

        let caller = mb.declare_function_sig("caller", sig.clone());
        {
            let mut fb = mb.build_function(caller);
            fb.func_mut().meta.personality = Some(pers);
            let [entry, normal, pad] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            // 1. Direct External .rodata -> ExternFunc (LocalKey::inner shape).
            let vt_p = fb.addr_of_data(vtable);
            let fp0 = fb.load(vt_p, TypeId::PTR, 8);
            let r0 = fb.indirect_call(fp0, sig.clone(), &[x], None, None).unwrap();
            // 2. 1-level .rodata -> .rodata -> External defined func.
            let out_p = fb.addr_of_data(outer);
            let inner_p = fb.load(out_p, TypeId::PTR, 8);
            let slot1 = fb.ptr_offset(inner_p, c8);
            let fp1 = fb.load(slot1, TypeId::PTR, 8);
            let r1 = fb.indirect_call(fp1, sig.clone(), &[r0], None, None).unwrap();
            // 3. Interposable WeakAny target must stay indirect.
            let slot2 = fb.ptr_offset(vt_p, c16);
            let fp2 = fb.load(slot2, TypeId::PTR, 8);
            let r2 = fb.indirect_call(fp2, sig.clone(), &[r1], None, None).unwrap();
            // 4. Direct AddrOfGlobal(Func) through Bitcast into IndirectCall.
            let raw_f = fb.addr_of_func(def_cb);
            let cast_f = fb.cast(Opcode::Bitcast, raw_f, TypeId::PTR);
            let r3 = fb.indirect_call(cast_f, sig.clone(), &[r2], None, None).unwrap();
            // 5. Indirect Invoke via External .rodata.
            let (_, r4) = fb.indirect_invoke(fp0, sig.clone(), &[r3], normal, pad, None, None);
            fb.switch_to_block(normal);
            fb.ret(&[r4.unwrap()]);
            fb.switch_to_block(pad);
            let ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(ty, pers, true, vec![]);
            fb.resume(exn);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mutated = devirtualize_module(&mut m);
        assert_eq!(mutated, vec![caller]);
        verify_module(&m).unwrap();

        let f = m.defined_func(caller).unwrap();
        let direct_calls: Vec<FuncId> = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter_map(|iid| {
                let inst = f.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke).then(|| {
                    match f.aux_calls[inst.aux as usize].target {
                        CallTarget::Direct(id) => Some(id),
                        _ => None,
                    }
                })?
            })
            .collect();
        let indirect_calls = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|iid| f.insts[iid.index()].op == Opcode::IndirectCall)
            .count();
        assert_eq!(direct_calls, vec![ext_cb, def_cb, def_cb, ext_cb]);
        assert_eq!(indirect_calls, 1, "WeakAny target must stay indirect");
    }

    #[test]
    fn uniform_callback_requires_a_closed_set_of_matching_immutable_slots() {
        for mode in ["same", "different", "writable", "escaped", "addend", "volatile", "wrong_sig"] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let sig = Signature::new(vec![], vec![TypeId::I64], CallingConv::Rust);
            let mut target_sig = sig.clone();
            if mode == "wrong_sig" {
                target_sig = Signature::new(vec![], vec![TypeId::I32], CallingConv::Rust);
            }
            let cb = mb.declare_extern("cb", target_sig);
            let other = mb.declare_extern("other", sig.clone());
            let wrapper = mb.declare_function("wrapper", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(wrapper);
                fb.func_mut().meta.linkage = Linkage::Internal;
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let arg = fb.param(0);
                let fp = fb.load(arg, TypeId::PTR, 8);
                if mode == "volatile" {
                    fb.func_mut().insts.last_mut().unwrap().flags = InstFlags::VOLATILE;
                }
                let r = fb.indirect_call(fp, sig, &[], None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            for name in ["first", "second"] {
                let second = name == "second";
                let slot = mb.add_data(format!("{name}_table"), 8, DataSection::Rodata, vec![0; 8]);
                let data = &mut mb.module_mut().data_objects[slot.index()];
                if second && mode == "writable" {
                    data.writable = true;
                    data.section = DataSection::Data;
                }
                let target = if second && mode == "different" { other } else { cb };
                let addend = i64::from(second && mode == "addend");
                data.relocs.push(DataReloc::abs_ptr(0, GlobalRef::Func(target), addend));
                let entry = mb.declare_function(name, vec![], vec![TypeId::I64], CallingConv::Rust);
                let mut fb = mb.build_function(entry);
                fb.func_mut().meta.linkage = Linkage::External;
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                if mode == "escaped" {
                    fb.addr_of_func(wrapper);
                }
                let ptr = fb.addr_of_data(slot);
                let r = fb.call(wrapper, &[ptr], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let changed = super::super::propagate_uniform_const_params(&mut m);
            verify_module(&m).unwrap();
            let f = m.defined_func(wrapper).unwrap();
            let call = f.insts.iter().find(|i| matches!(i.op, Opcode::Call | Opcode::IndirectCall)).unwrap();
            assert_eq!(changed.contains(&wrapper), mode == "same", "{mode}");
            assert_eq!(matches!(f.aux_calls[call.aux as usize].target, CallTarget::Direct(id) if id == cb),
                       mode == "same", "{mode}");
        }
    }
}
