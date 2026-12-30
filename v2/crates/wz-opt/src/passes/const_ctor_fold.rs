//! Compile-time `.rodata`-slice allocating constructor folding (`const_ctor_fold`).
//!
//! Evaluates direct non-cold `Call`/`Invoke` sites whose non-`sret` arguments are compile-time
//! constants (`.rodata` pointers + constant integers, with `>= 1` immutable `.rodata` pointer)
//! using `wz_ir::Interpreter` with **two-run differential provenance verification**:
//! - Run 1 fills `sret` with `0x00` and runs with baseline shadow-heap addresses.
//! - Run 2 fills `sret` with `0xA5` and inserts distinct padding before `sret` and every
//!   `___rust_alloc` / `___rust_alloc_zeroed` / `___rust_realloc` call so every surviving live
//!   heap allocation receives a unique address shift.
//!
//! Any byte written identically across both runs is a pure constant; any 8-byte aligned slot
//! shifting by a unique live-allocation delta `base2[i] - base1[i]` is a proven pointer
//! `p_i + const_off`; unwritten bytes (`0x00` vs `0xA5`) are skipped; any non-deterministic or
//! non-heap pointer rejects cleanly. Surviving heap buffers (`<= 2`, `<= 256B` each, pointer-free)
//! are materialized with `___rust_alloc` + cold OOM fallback to the original call + `Memcpy` from
//! immutable `.rodata`, letting downstream `HeapOptPass` stack-promote non-escaping buffers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AllocId, BlockId, CallData, CallTarget, ConstData, DataId, DataSection, ExternAction,
    FuncEntry, FuncId, Function, Inst, InstFlags, InstId, InterpConfig, InterpError, InterpStatus,
    InterpValue, Interpreter, Linkage, Module, ModuleBuilder, Opcode, Pointer, ShadowMemory,
    SlotId, TypeId, ValueFlags, ValueId,
};
use wz_target::CallingConv;

use crate::analysis::{AllocatorKind, classify_callee_allocator};
use crate::passes::util::{
    const_int_of, remove_phi_incoming, rename_phi_pred, replace_all_uses_with, resolve_rodata_ptr,
    sign_extend_bits, unlink_inst_clean,
};

#[path = "const_ctor_graph.rs"]
mod graph;

pub const PTR_TO_U64_HELPER_NAME: &str = "__wz_ctor_ptr_to_u64";

const MAX_CTOR_STEP_FUEL: u64 = 200_000;
const MAX_CTOR_CALL_DEPTH: usize = 32;
const MAX_SRET_BYTES: usize = 1_024;
const MAX_SURVIVING_ALLOCS: usize = 2;
const MAX_SURVIVING_ALLOC_BYTES: usize = 8_192;
const MAX_SINGLE_ALLOC_STEP_BYTES: usize = 65_536;
const MAX_TOTAL_EVAL_ALLOCS: usize = 64;
const MAX_FOLDS_PER_MODULE: usize = 128;

thread_local! {
    static SCOPED_CONST_CTOR_ORACLE: RefCell<Option<Arc<Module>>> = const { RefCell::new(None) };
    static ALLOC_LEDGER: RefCell<AllocLedger> = RefCell::new(AllocLedger::default());
}

/// RAII guard installing a cross-partition read-only constant-constructor oracle `Module`
/// on the current ThinLTO worker thread.
pub struct ConstCtorOracleGuard {
    prev: Option<Arc<Module>>,
}

impl Drop for ConstCtorOracleGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        SCOPED_CONST_CTOR_ORACLE.with(|c| *c.borrow_mut() = prev);
    }
}

/// Installs an optional cross-partition constant-constructor evaluation oracle for `-O3`
/// ThinLTO worker threads, restoring any previous oracle on drop.
pub fn push_scoped_const_ctor_oracle(oracle: Option<Arc<Module>>) -> ConstCtorOracleGuard {
    let prev = SCOPED_CONST_CTOR_ORACLE.with(|c| std::mem::replace(&mut *c.borrow_mut(), oracle));
    ConstCtorOracleGuard { prev }
}

/// Returns `true` when a cross-partition constant-constructor oracle is installed on this thread.
pub(crate) fn has_scoped_const_ctor_oracle() -> bool {
    SCOPED_CONST_CTOR_ORACLE.with(|c| c.borrow().is_some())
}

#[derive(Default)]
struct AllocLedger {
    run_two: bool,
    seq: usize,
    entries: Vec<HeapRec>,
}

#[derive(Clone, Debug)]
struct HeapRec {
    ptr: Pointer,
    alloc_id: AllocId,
    size: usize,
    align: u32,
    live: bool,
}

fn ledger_reset(run_two: bool) {
    ALLOC_LEDGER.with(|l| {
        let mut g = l.borrow_mut();
        g.run_two = run_two;
        g.seq = 0;
        g.entries.clear();
    });
}

fn ledger_take_live() -> Vec<HeapRec> {
    ALLOC_LEDGER.with(|l| {
        l.borrow()
            .entries
            .iter()
            .filter(|e| e.live)
            .cloned()
            .collect()
    })
}

fn alloc_from_ledger(mem: &mut ShadowMemory, size: usize, align: u32) -> Result<Pointer, InterpError> {
    if size == 0 || size > MAX_SINGLE_ALLOC_STEP_BYTES || align == 0 || !align.is_power_of_two() || align > 64 {
        return Err(InterpError::InvalidRuntimeState("ctor alloc out of bounds".into()));
    }
    let pad = ALLOC_LEDGER.with(|l| {
        let mut g = l.borrow_mut();
        if g.entries.len() >= MAX_TOTAL_EVAL_ALLOCS {
            return None;
        }
        g.seq += 1;
        Some(if g.run_two { 128 * g.seq } else { 0 })
    });
    let Some(pad_bytes) = pad else {
        return Err(InterpError::OutOfFuel);
    };
    if pad_bytes > 0 {
        let _ = mem.alloc_external(&vec![0u8; pad_bytes], 16, false);
    }
    let p = mem.alloc_external(&vec![0u8; size], align, true);
    let aid = p.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
    ALLOC_LEDGER.with(|l| {
        l.borrow_mut().entries.push(HeapRec {
            ptr: p,
            alloc_id: aid,
            size,
            align,
            live: true,
        });
    });
    Ok(p)
}

fn ext_rust_alloc(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    if args.len() != 2 {
        return Err(InterpError::InvalidRuntimeState("alloc arity".into()));
    }
    let sz = args[0].as_u64().ok_or(InterpError::PoisonUse)? as usize;
    let al = args[1].as_u64().ok_or(InterpError::PoisonUse)? as u32;
    let p = alloc_from_ledger(mem, sz, al)?;
    Ok(ExternAction::Return(vec![InterpValue::Ptr(p)]))
}

fn ext_rust_realloc(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    if args.len() != 4 {
        return Err(InterpError::InvalidRuntimeState("realloc arity".into()));
    }
    let InterpValue::Ptr(old_p) = args[0] else {
        return Err(InterpError::NullOrInvalidPtr);
    };
    let old_sz = args[1].as_u64().ok_or(InterpError::PoisonUse)? as usize;
    let align = args[2].as_u64().ok_or(InterpError::PoisonUse)? as u32;
    let new_sz = args[3].as_u64().ok_or(InterpError::PoisonUse)? as usize;
    let old_id = old_p.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
    if old_p.offset != 0 {
        return Err(InterpError::NullOrInvalidPtr);
    }
    let copy_bytes = {
        let raw = mem.read_alloc_bytes(old_id).ok_or(InterpError::UseAfterFree { alloc: old_id })?;
        let n = old_sz.min(new_sz).min(raw.len());
        raw[..n].to_vec()
    };
    let marked = ALLOC_LEDGER.with(|l| {
        let mut g = l.borrow_mut();
        if let Some(e) = g.entries.iter_mut().find(|e| e.alloc_id == old_id && e.live) {
            e.live = false;
            true
        } else {
            false
        }
    });
    if !marked {
        return Err(InterpError::InvalidRuntimeState(format!("ledger_realloc_uaf:{old_id:?}")));
    }
    let pad = ALLOC_LEDGER.with(|l| {
        let mut g = l.borrow_mut();
        if g.entries.len() >= MAX_TOTAL_EVAL_ALLOCS {
            return None;
        }
        g.seq += 1;
        Some(if g.run_two { 128 * g.seq } else { 0 })
    });
    let Some(pad_bytes) = pad else {
        return Err(InterpError::OutOfFuel);
    };
    if new_sz == 0 || new_sz > MAX_SINGLE_ALLOC_STEP_BYTES || align == 0 || !align.is_power_of_two() || align > 64 {
        return Err(InterpError::InvalidRuntimeState("realloc size".into()));
    }
    if pad_bytes > 0 {
        let _ = mem.alloc_external(&vec![0u8; pad_bytes], 16, false);
    }
    let mut buf = vec![0u8; new_sz];
    buf[..copy_bytes.len()].copy_from_slice(&copy_bytes);
    let new_p = mem.alloc_external(&buf, align, true);
    let new_id = new_p.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
    ALLOC_LEDGER.with(|l| {
        l.borrow_mut().entries.push(HeapRec {
            ptr: new_p,
            alloc_id: new_id,
            size: new_sz,
            align,
            live: true,
        });
    });
    Ok(ExternAction::Return(vec![InterpValue::Ptr(new_p)]))
}

fn ext_rust_dealloc(_mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    if args.len() != 3 {
        return Err(InterpError::InvalidRuntimeState("dealloc arity".into()));
    }
    let InterpValue::Ptr(p) = args[0] else {
        return Err(InterpError::NullOrInvalidPtr);
    };
    let aid = p.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
    if p.offset != 0 {
        return Err(InterpError::NullOrInvalidPtr);
    }
    let ok = ALLOC_LEDGER.with(|l| {
        let mut g = l.borrow_mut();
        if let Some(e) = g.entries.iter_mut().find(|e| e.alloc_id == aid && e.live) {
            e.live = false;
            true
        } else {
            false
        }
    });
    if !ok {
        return Err(InterpError::InvalidRuntimeState(format!("ledger_dealloc_uaf:{aid:?}")));
    }
    Ok(ExternAction::Return(Vec::new()))
}

fn read_slice(mem: &ShadowMemory, p: Pointer, len: usize) -> Result<&[u8], InterpError> {
    if len == 0 {
        return Ok(&[]);
    }
    let aid = p.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
    if p.offset < 0 {
        return Err(InterpError::NullOrInvalidPtr);
    }
    let off = p.offset as usize;
    let bytes = mem.read_alloc_bytes(aid).ok_or(InterpError::UseAfterFree { alloc: aid })?;
    let end = off.checked_add(len).ok_or(InterpError::OutOfBounds { alloc: aid, offset: p.offset, access_size: len, alloc_size: bytes.len() })?;
    bytes.get(off..end).ok_or(InterpError::OutOfBounds { alloc: aid, offset: p.offset, access_size: len, alloc_size: bytes.len() })
}

fn ext_memchr(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    if args.len() != 3 {
        return Err(InterpError::InvalidRuntimeState("memchr arity".into()));
    }
    let InterpValue::Ptr(p) = args[0] else {
        return Err(InterpError::NullOrInvalidPtr);
    };
    let needle = (args[1].as_u64().ok_or(InterpError::PoisonUse)? & 0xff) as u8;
    let len = args[2].as_u64().ok_or(InterpError::PoisonUse)? as usize;
    let slice = read_slice(mem, p, len)?;
    let out = match slice.iter().position(|&b| b == needle) {
        Some(idx) => Pointer { alloc: p.alloc, offset: p.offset + idx as i64 },
        None => Pointer::NULL,
    };
    Ok(ExternAction::Return(vec![InterpValue::Ptr(out)]))
}

fn ext_memrchr(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    if args.len() != 3 {
        return Err(InterpError::InvalidRuntimeState("memrchr arity".into()));
    }
    let InterpValue::Ptr(p) = args[0] else {
        return Err(InterpError::NullOrInvalidPtr);
    };
    let needle = (args[1].as_u64().ok_or(InterpError::PoisonUse)? & 0xff) as u8;
    let len = args[2].as_u64().ok_or(InterpError::PoisonUse)? as usize;
    let slice = read_slice(mem, p, len)?;
    let out = match slice.iter().rposition(|&b| b == needle) {
        Some(idx) => Pointer { alloc: p.alloc, offset: p.offset + idx as i64 },
        None => Pointer::NULL,
    };
    Ok(ExternAction::Return(vec![InterpValue::Ptr(out)]))
}

fn eval_core_slice_memchr(
    mem: &ShadowMemory,
    args: &[InterpValue],
    reverse: bool,
) -> Result<Option<usize>, InterpError> {
    if args.len() != 3 {
        return Err(InterpError::InvalidRuntimeState("core_memchr arity".into()));
    }
    let needle = (args[0].as_u64().ok_or(InterpError::PoisonUse)? & 0xff) as u8;
    let InterpValue::Ptr(p) = args[1] else {
        return Err(InterpError::NullOrInvalidPtr);
    };
    let len = args[2].as_u64().ok_or(InterpError::PoisonUse)? as usize;
    let slice = read_slice(mem, p, len)?;
    Ok(if reverse {
        slice.iter().rposition(|&b| b == needle)
    } else {
        slice.iter().position(|&b| b == needle)
    })
}

fn core_memchr_pair<const REV: bool, const TAG_BITS: u8>(
    mem: &mut ShadowMemory,
    args: &[InterpValue],
) -> Result<ExternAction, InterpError> {
    let found = eval_core_slice_memchr(mem, args, REV)?;
    let (tag, idx) = match found {
        Some(i) => (1u128, i as u128),
        None => (0u128, 0u128),
    };
    Ok(ExternAction::Return(vec![
        InterpValue::int(tag, TAG_BITS),
        InterpValue::int(idx, 64),
    ]))
}

fn core_memchr_i128<const REV: bool>(
    mem: &mut ShadowMemory,
    args: &[InterpValue],
) -> Result<ExternAction, InterpError> {
    let found = eval_core_slice_memchr(mem, args, REV)?;
    let bits = match found {
        Some(i) => 1u128 | ((i as u128) << 64),
        None => 0u128,
    };
    Ok(ExternAction::Return(vec![InterpValue::int(bits, 128)]))
}

fn register_core_memchr_extern(
    interp: &mut Interpreter<'_>,
    name: &str,
    sig: &wz_ir::Signature,
    reverse: bool,
) {
    #[allow(clippy::type_complexity)]
    let handler: Option<fn(&mut ShadowMemory, &[InterpValue]) -> Result<ExternAction, InterpError>> =
        match (reverse, sig.sret_index(), sig.params.len(), sig.returns.as_slice()) {
            (true, None, 3, [TypeId::I1, TypeId::I64]) => Some(core_memchr_pair::<true, 1>),
            (true, None, 3, [TypeId::I8, TypeId::I64]) => Some(core_memchr_pair::<true, 8>),
            (true, None, 3, [TypeId::I64, TypeId::I64]) => Some(core_memchr_pair::<true, 64>),
            (true, None, 3, [TypeId::I128]) => Some(core_memchr_i128::<true>),
            (false, None, 3, [TypeId::I1, TypeId::I64]) => Some(core_memchr_pair::<false, 1>),
            (false, None, 3, [TypeId::I8, TypeId::I64]) => Some(core_memchr_pair::<false, 8>),
            (false, None, 3, [TypeId::I64, TypeId::I64]) => Some(core_memchr_pair::<false, 64>),
            (false, None, 3, [TypeId::I128]) => Some(core_memchr_i128::<false>),
            _ => None,
        };
    if let Some(h) = handler {
        interp.register_extern(name.to_owned(), h);
    }
}

fn ext_memcmp(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    if args.len() != 3 {
        return Err(InterpError::InvalidRuntimeState("memcmp arity".into()));
    }
    let (InterpValue::Ptr(a), InterpValue::Ptr(b)) = (&args[0], &args[1]) else {
        return Err(InterpError::NullOrInvalidPtr);
    };
    let len = args[2].as_u64().ok_or(InterpError::PoisonUse)? as usize;
    let sa = read_slice(mem, *a, len)?;
    let sb = read_slice(mem, *b, len)?;
    let cmp = match sa.cmp(sb) {
        std::cmp::Ordering::Less => -1i32,
        std::cmp::Ordering::Equal => 0i32,
        std::cmp::Ordering::Greater => 1i32,
    };
    Ok(ExternAction::Return(vec![InterpValue::i32(cmp)]))
}

fn ext_strlen(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
    if args.len() != 1 {
        return Err(InterpError::InvalidRuntimeState("strlen arity".into()));
    }
    let InterpValue::Ptr(p) = args[0] else {
        return Err(InterpError::NullOrInvalidPtr);
    };
    let aid = p.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
    if p.offset < 0 {
        return Err(InterpError::NullOrInvalidPtr);
    }
    let bytes = mem.read_alloc_bytes(aid).ok_or(InterpError::UseAfterFree { alloc: aid })?;
    let tail = bytes.get(p.offset as usize..).ok_or(InterpError::NullOrInvalidPtr)?;
    let len = tail.iter().position(|&b| b == 0).ok_or(InterpError::NullOrInvalidPtr)?;
    Ok(ExternAction::Return(vec![InterpValue::i64(len as i64)]))
}

fn register_ctor_externs(eval_mod: &Module, interp: &mut Interpreter<'_>) {
    for ef in &eval_mod.extern_funcs {
        let name = ef.name.as_str();
        let bare = name.strip_prefix('_').unwrap_or(name);
        if name.ends_with("__rust_alloc") || name.ends_with("__rust_alloc_zeroed") {
            interp.register_extern(name.to_owned(), ext_rust_alloc);
        } else if name.ends_with("__rust_realloc") {
            interp.register_extern(name.to_owned(), ext_rust_realloc);
        } else if name.ends_with("__rust_dealloc") {
            interp.register_extern(name.to_owned(), ext_rust_dealloc);
        } else if bare == "memchr" {
            interp.register_extern(name.to_owned(), ext_memchr);
        } else if bare == "memrchr" {
            interp.register_extern(name.to_owned(), ext_memrchr);
        } else if name.contains("4core5slice6memchr15memrchr_aligned") {
            register_core_memchr_extern(interp, name, &ef.sig, true);
        } else if name.contains("4core5slice6memchr14memchr_aligned") {
            register_core_memchr_extern(interp, name, &ef.sig, false);
        } else if bare == "memcmp" || bare == "bcmp" {
            interp.register_extern(name.to_owned(), ext_memcmp);
        } else if bare == "strlen" {
            interp.register_extern(name.to_owned(), ext_strlen);
        }
    }
    graph::register_extra_ctor_externs(eval_mod, interp);
}

#[derive(Clone, Hash, PartialEq, Eq)]
enum ConstArgSpec {
    Int(u128, TypeId),
    RoPtr { buf_idx: usize, off: usize },
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct ConstArgsBundle {
    bufs: Vec<(Vec<u8>, u32)>,
    args: Vec<ConstArgSpec>,
}

#[derive(Clone)]
struct LiveAllocSpec {
    size: u32,
    align: u32,
    bytes: Vec<u8>,
}

#[derive(Clone)]
enum SretWrite {
    Const { off: u64, ty: TypeId, bits: u128 },
    HeapPtr { off: u64, alloc_idx: usize, ptr_off: u64 },
}

#[derive(Clone)]
enum FoldedRet {
    Void,
    ConstInt(u128, TypeId),
    HeapPtr { alloc_idx: usize, ptr_off: u64 },
}

#[derive(Clone)]
struct FoldedCtorPlan {
    allocs: Vec<LiveAllocSpec>,
    sret_writes: Vec<SretWrite>,
    ret: FoldedRet,
}

fn slot_const_off(f: &Function, mut v: ValueId) -> Option<(SlotId, u64)> {
    let mut off = 0u64;
    for _ in 0..8 {
        let meta = f.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = f.insts.get(meta.def as usize)?;
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot => return Some((SlotId::new(*ops.first()?), off)),
            Opcode::Bitcast if f.value_type(v) == Some(TypeId::PTR) => {
                v = ValueId::new(*ops.first()?);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (bits, w) = const_int_of(f, ValueId::new(ops[1]))?;
                let d = u64::try_from(sign_extend_bits(bits, w)).ok()?;
                off = off.checked_add(d)?;
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

fn is_plain_rodata(module: &Module, did: DataId, ro_off: usize, hint_len: Option<usize>) -> Option<(&[u8], u32)> {
    let obj = module.data_object(did)?;
    if obj.writable
        || obj.section != DataSection::Rodata
        || !obj.relocs.is_empty()
        || matches!(obj.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
        || ro_off > obj.bytes.len()
    {
        return None;
    }
    let tail = &obj.bytes[ro_off..];
    let take = match hint_len {
        Some(n) if n <= tail.len() && n <= 4096 => n.max(1).min(tail.len()),
        _ => tail.len().min(4096),
    };
    Some((&tail[..take], obj.align.clamp(1, 16)))
}

fn build_local_eval_module(module: &Module, root_fid: FuncId) -> Option<(Module, FuncId, FuncId)> {
    let mut mb = ModuleBuilder::new(module.target);
    let probe_fid = mb.declare_function(PTR_TO_U64_HELPER_NAME, vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut b = mb.build_function(probe_fid);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let p = b.param(0);
        let iv = b.cast(Opcode::PtrToInt, p, TypeId::I64);
        b.ret(&[iv]);
        b.finish();
    }
    let mut m = mb.finish();
    // Copy reachable defined functions + referenced rodata (including vtable reloc methods)
    // to a fixed point so IndirectCall through `.rodata` vtables evaluates defined methods.
    let mut queue = vec![root_fid];
    let mut d_queue: Vec<DataId> = Vec::new();
    let mut seen_f: FxHashSet<FuncId> = FxHashSet::default();
    let mut f_remap: HashMap<FuncId, FuncId> = HashMap::new();
    let mut d_remap: HashMap<DataId, DataId> = HashMap::new();
    let mut to_copy: Vec<FuncId> = Vec::new();
    while !queue.is_empty() || !d_queue.is_empty() {
        while let Some(sfid) = queue.pop() {
            if !seen_f.insert(sfid) {
                continue;
            }
            match module.func_index.get(sfid.index()).copied()? {
                FuncEntry::Defined(fi) => {
                    if to_copy.len() >= 6_000 {
                        return None;
                    }
                    let sf = &module.functions[fi as usize];
                    if sf.blocks.is_empty() || sf.insts.len() > 12_000 || !sf.aux_asm.is_empty() {
                        return None;
                    }
                    let nfid = m.define_function(sf.name.clone(), sf.sig.clone(), Some(sf.meta.clone()));
                    f_remap.insert(sfid, nfid);
                    to_copy.push(sfid);
                    for cd in &sf.aux_calls {
                        if let CallTarget::Direct(cid) = cd.target {
                            queue.push(cid);
                        }
                    }
                    for eh in &sf.aux_eh {
                        if let wz_ir::EhAux::LandingPad { personality, .. } = *eh {
                            queue.push(personality);
                        }
                    }
                    for inst in &sf.insts {
                        if inst.op == Opcode::AddrOfGlobal {
                            let ops = sf.inst_raw_operands(inst);
                            if !ops.is_empty() {
                                if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                                    queue.push(FuncId::new(ops[0]));
                                } else {
                                    d_queue.push(DataId::new(ops[0]));
                                }
                            }
                        }
                    }
                }
                FuncEntry::Extern(ei) => {
                    let ef = &module.extern_funcs[ei as usize];
                    let nfid = m.declare_extern_func(ef.name.clone(), ef.sig.clone());
                    f_remap.insert(sfid, nfid);
                }
            }
        }
        while let Some(sdid) = d_queue.pop() {
            if d_remap.contains_key(&sdid) {
                continue;
            }
            let sd = module.data_object(sdid)?;
            let (bytes, sec, writable) = if !sd.writable && sd.section == DataSection::Rodata && sd.bytes.len() <= 1_048_576 {
                (sd.bytes.clone(), DataSection::Rodata, false)
            } else if sd.section == DataSection::Tls && sd.name.contains("11RandomState3new4KEYS") {
                (vec![0u8; 24], DataSection::Tls, true)
            } else {
                (vec![0u8; 8], DataSection::Data, true)
            };
            let ndid = m.add_data_object(sd.name.clone(), sd.align.max(1), sec, bytes);
            m.data_objects[ndid.index()].linkage = Linkage::Private;
            m.data_objects[ndid.index()].writable = writable;
            d_remap.insert(sdid, ndid);
            if !writable {
                for r in &sd.relocs {
                    match r.target {
                        wz_ir::GlobalRef::Data(td) => d_queue.push(td),
                        wz_ir::GlobalRef::Func(tf) => {
                            if !seen_f.contains(&tf) {
                                match module.func_index.get(tf.index()).copied() {
                                    Some(FuncEntry::Defined(fi))
                                        if sd.bytes.len() <= 2_048
                                            && to_copy.len() < 5_900
                                            && module.functions[fi as usize].insts.len() <= 12_000
                                            && module.functions[fi as usize].aux_asm.is_empty()
                                            && !module.functions[fi as usize].blocks.is_empty() =>
                                    {
                                        queue.push(tf);
                                    }
                                    Some(FuncEntry::Defined(fi)) => {
                                        let df = &module.functions[fi as usize];
                                        seen_f.insert(tf);
                                        f_remap.insert(tf, m.declare_extern_func(df.name.clone(), df.sig.clone()));
                                    }
                                    Some(FuncEntry::Extern(ei)) => {
                                        let ef = &module.extern_funcs[ei as usize];
                                        seen_f.insert(tf);
                                        f_remap.insert(tf, m.declare_extern_func(ef.name.clone(), ef.sig.clone()));
                                    }
                                    None => {}
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Remap data relocs for copied read-only objects.
    for (&sdid, &ndid) in &d_remap {
        if m.data_objects[ndid.index()].writable {
            continue;
        }
        let mut relocs = Vec::new();
        for r in &module.data_object(sdid)?.relocs {
            let target = match r.target {
                wz_ir::GlobalRef::Data(td) => wz_ir::GlobalRef::Data(*d_remap.get(&td)?),
                wz_ir::GlobalRef::Func(tf) => wz_ir::GlobalRef::Func(*f_remap.get(&tf)?),
            };
            relocs.push(wz_ir::DataReloc { offset: r.offset, target, addend: r.addend, kind: r.kind });
        }
        m.data_objects[ndid.index()].relocs = relocs;
    }
    // Copy and remap function bodies.
    for sfid in to_copy {
        let nfid = f_remap[&sfid];
        let mut cloned = module.defined_func(sfid)?.clone();
        cloned.id = nfid;
        for cd in &mut cloned.aux_calls {
            if let CallTarget::Direct(cid) = &mut cd.target {
                *cid = *f_remap.get(cid)?;
            }
        }
        for eh in &mut cloned.aux_eh {
            if let wz_ir::EhAux::LandingPad { personality, .. } = eh {
                *personality = *f_remap.get(personality)?;
            }
        }
        for inst in &cloned.insts {
            if inst.op == Opcode::AddrOfGlobal && inst.ops_len >= 1 {
                let s = inst.ops_start as usize;
                if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                    let old = FuncId::new(cloned.operand_pool[s]);
                    cloned.operand_pool[s] = f_remap.get(&old)?.raw();
                } else {
                    let old = DataId::new(cloned.operand_pool[s]);
                    cloned.operand_pool[s] = d_remap.get(&old)?.raw();
                }
            }
        }
        let mut lt_insts = Vec::new();
        for bi in 0..cloned.blocks.len() {
            for iid in cloned.block_insts(BlockId::from_usize(bi)) {
                if matches!(cloned.insts[iid.index()].op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                    lt_insts.push(iid);
                }
            }
        }
        for iid in lt_insts {
            cloned.unlink_inst(iid);
        }
        if let FuncEntry::Defined(fi) = m.func_index[nfid.index()] {
            m.functions[fi as usize] = cloned;
        }
    }
    Some((m, f_remap[&root_fid], probe_fid))
}

#[allow(clippy::type_complexity)]
fn run_once(
    eval_mod: &Module,
    callee_fid: FuncId,
    probe_fid: FuncId,
    sret_size: Option<(usize, u32)>,
    bundle: &ConstArgsBundle,
    run_two: bool,
) -> Result<(Vec<u8>, Vec<(usize, AllocId)>, Vec<InterpValue>, Vec<(HeapRec, u64, Vec<u8>)>, Option<u64>), String> {
    ledger_reset(run_two);
    let cfg = InterpConfig { step_fuel: MAX_CTOR_STEP_FUEL, max_call_depth: MAX_CTOR_CALL_DEPTH };
    // Globals must move between the runs too: a global's address copied through an integer load has
    // no provenance left, and only a different value in the second run tells it from a constant.
    let base_addr = if run_two { 0x3000_0000 } else { 0x1000_0000 };
    let mut interp = Interpreter::new_with_base_addr(eval_mod, cfg, base_addr).with_zero_init_stack_slots(true);
    register_ctor_externs(eval_mod, &mut interp);

    if run_two {
        let _ = interp.memory_mut().alloc_external(&vec![0u8; 4096], 16, false);
    }

    let mut args = Vec::with_capacity(bundle.args.len() + usize::from(sret_size.is_some()));
    let sret_ptr = if let Some((sz, align)) = sret_size {
        let fill = if run_two { 0xA5u8 } else { 0x00u8 };
        let p = interp.memory_mut().alloc_external(&vec![fill; sz], align, true);
        args.push(InterpValue::Ptr(p));
        Some(p)
    } else {
        None
    };

    let mut buf_ptrs = Vec::with_capacity(bundle.bufs.len());
    for (bytes, align) in &bundle.bufs {
        buf_ptrs.push(interp.memory_mut().alloc_external(bytes, *align, false));
    }

    for a in &bundle.args {
        match a {
            ConstArgSpec::Int(bits, ty) => {
                let w = ty.int_bits().ok_or_else(|| "non-int arg".to_owned())?;
                args.push(InterpValue::int(*bits, w));
            }
            ConstArgSpec::RoPtr { buf_idx, off } => {
                let base = buf_ptrs[*buf_idx];
                args.push(InterpValue::Ptr(Pointer {
                    alloc: base.alloc,
                    offset: base.offset + *off as i64,
                }));
            }
        }
    }

    let init_digest = interp
        .run(probe_fid, &[InterpValue::Ptr(Pointer::NULL)])
        .map_err(|e| format!("probe_init:{e:?}"))?
        .memory_digest;

    let outcome = interp
        .run(callee_fid, &args)
        .map_err(|e| format!("interp:{e:?}"))?;
    if outcome.memory_digest != init_digest {
        return Err("global_mem_mutated".to_owned());
    }
    let InterpStatus::Returned(ret_vals) = outcome.status else {
        return Err(format!("non_ret:{:?}", outcome.status));
    };

    let live = ledger_take_live();
    if live.len() > MAX_SURVIVING_ALLOCS {
        return Err(format!("live_allocs={}", live.len()));
    }
    let mut heap_info = Vec::with_capacity(live.len());
    for rec in live {
        if rec.size == 0 || rec.size > MAX_SURVIVING_ALLOC_BYTES || rec.align > 16 {
            return Err(format!("alloc_shape sz={} al={}", rec.size, rec.align));
        }
        let base_out = interp
            .run(probe_fid, &[InterpValue::Ptr(rec.ptr)])
            .map_err(|e| format!("probe_alloc:{e:?}"))?;
        let InterpStatus::Returned(bv) = base_out.status else {
            return Err("probe_alloc_nonret".to_owned());
        };
        let base_addr = bv
            .first()
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "probe_alloc_val".to_owned())?;
        let bytes = interp
            .memory()
            .read_alloc_bytes(rec.alloc_id)
            .ok_or_else(|| "read_alloc".to_owned())?
            .to_vec();
        let prov = interp
            .memory()
            .read_alloc_provenance(rec.alloc_id)
            .ok_or_else(|| "read_alloc_prov".to_owned())?;
        if !prov.is_empty() {
            return Err("heap_has_ptr_provenance".to_owned());
        }
        heap_info.push((rec, base_addr, bytes));
    }

    let sret_base = if let Some(sp) = sret_ptr {
        let out = interp
            .run(probe_fid, &[InterpValue::Ptr(sp)])
            .map_err(|e| format!("probe_sret:{e:?}"))?;
        let InterpStatus::Returned(bv) = out.status else {
            return Err("probe_sret_nonret".to_owned());
        };
        Some(
            bv.first()
                .and_then(|v| v.as_u64())
                .ok_or_else(|| "probe_sret_val".to_owned())?,
        )
    } else {
        None
    };

    let (sret_bytes, sret_prov) = if let Some(sp) = sret_ptr {
        let aid = sp.alloc.ok_or_else(|| "sret_null".to_owned())?;
        let bytes = interp
            .memory()
            .read_alloc_bytes(aid)
            .ok_or_else(|| "read_sret".to_owned())?
            .to_vec();
        let prov = interp
            .memory()
            .read_alloc_provenance(aid)
            .ok_or_else(|| "read_sret_prov".to_owned())?;
        (bytes, prov)
    } else {
        (Vec::new(), Vec::new())
    };

    Ok((sret_bytes, sret_prov, ret_vals, heap_info, sret_base))
}

fn eval_two_run_plan(
    eval_mod: &Module,
    callee_fid: FuncId,
    probe_fid: FuncId,
    sret_size: Option<(usize, u32)>,
    ret_ty: Option<TypeId>,
    bundle: &ConstArgsBundle,
) -> Result<FoldedCtorPlan, String> {
    let (sret1, sret_prov1, ret1, heap1, sbase1) = run_once(eval_mod, callee_fid, probe_fid, sret_size, bundle, false)?;
    let (sret2, sret_prov2, ret2, heap2, sbase2) = run_once(eval_mod, callee_fid, probe_fid, sret_size, bundle, true)?;

    if heap1.len() != heap2.len() || sret1.len() != sret2.len() || ret1.len() != ret2.len() {
        return Err("run_len_mismatch".to_owned());
    }
    if sret_prov1.len() != sret_prov2.len() {
        return Err("sret_prov_len_mismatch".to_owned());
    }
    // Reject any sret pointer provenance that does not point into one of the surviving heap allocs
    // (for example `FuncPtr` or `GlobalData` pointers, which share identical synthetic interpreter
    // addresses across runs and must fall through to `const_ctor_graph` for real relocations).
    for (&(p1, a1), &(p2, a2)) in sret_prov1.iter().zip(&sret_prov2) {
        if p1 != p2 || p1 % 8 != 0 {
            return Err("sret_prov_pos_mismatch".to_owned());
        }
        let is_heap = heap1.iter().zip(&heap2).any(|((r1, _, _), (r2, _, _))| r1.alloc_id == a1 && r2.alloc_id == a2);
        if !is_heap {
            return Err("sret_non_heap_ptr_provenance".to_owned());
        }
    }

    let mut deltas: Vec<(u64, u64, usize)> = Vec::with_capacity(heap1.len());
    let mut allocs: Vec<LiveAllocSpec> = Vec::with_capacity(heap1.len());
    let sret_delta = sbase1.zip(sbase2).map(|(a, b)| b.wrapping_sub(a));
    for ((r1, b1, bytes1), (r2, b2, bytes2)) in heap1.iter().zip(&heap2) {
        if r1.size != r2.size || r1.align != r2.align || bytes1 != bytes2 {
            return Err("heap_bytes_differ".to_owned());
        }
        let d = b2.wrapping_sub(*b1);
        if d == 0 || Some(d) == sret_delta || deltas.iter().any(|&(pb1, pb2, _)| pb2.wrapping_sub(pb1) == d) {
            return Err("delta_collision".to_owned());
        }
        deltas.push((*b1, *b2, r1.size));
        allocs.push(LiveAllocSpec { size: r1.size as u32, align: r1.align, bytes: bytes1.clone() });
    }

    let match_heap_ptr = |u1: u64, u2: u64| -> Option<(usize, u64)> {
        for (i, &(b1, b2, sz)) in deltas.iter().enumerate() {
            let off1 = u1.wrapping_sub(b1);
            let off2 = u2.wrapping_sub(b2);
            if off1 == off2 && off1 <= sz as u64 {
                return Some((i, off1));
            }
        }
        None
    };

    let mut referenced_allocs = vec![false; allocs.len()];
    let mut sret_writes: Vec<SretWrite> = Vec::new();
    let mut pos = 0usize;
    let n = sret1.len();
    while pos < n {
        if pos % 8 == 0 && pos + 8 <= n {
            let u1 = u64::from_le_bytes(sret1[pos..pos + 8].try_into().map_err(|_| "slice8")?);
            let u2 = u64::from_le_bytes(sret2[pos..pos + 8].try_into().map_err(|_| "slice8")?);
            if let Some((ai, poff)) = match_heap_ptr(u1, u2) {
                referenced_allocs[ai] = true;
                sret_writes.push(SretWrite::HeapPtr { off: pos as u64, alloc_idx: ai, ptr_off: poff });
                pos += 8;
                continue;
            }
            if u1 == u2 {
                sret_writes.push(SretWrite::Const { off: pos as u64, ty: TypeId::I64, bits: u128::from(u1) });
                pos += 8;
                continue;
            }
        }
        // Inspect individual byte (or coalesce aligned 4/2/1 constant chunks).
        if sret1[pos] == 0x00 && sret2[pos] == 0xA5 {
            pos += 1;
            continue;
        }
        if sret1[pos] != sret2[pos] {
            return Err(format!("sret_nondet_at_{pos}"));
        }
        if pos % 4 == 0 && pos + 4 <= n && sret1[pos..pos + 4] == sret2[pos..pos + 4] {
            let v = u32::from_le_bytes(sret1[pos..pos + 4].try_into().map_err(|_| "slice4")?);
            sret_writes.push(SretWrite::Const { off: pos as u64, ty: TypeId::I32, bits: u128::from(v) });
            pos += 4;
        } else if pos % 2 == 0 && pos + 2 <= n && sret1[pos..pos + 2] == sret2[pos..pos + 2] {
            let v = u16::from_le_bytes(sret1[pos..pos + 2].try_into().map_err(|_| "slice2")?);
            sret_writes.push(SretWrite::Const { off: pos as u64, ty: TypeId::I16, bits: u128::from(v) });
            pos += 2;
        } else {
            sret_writes.push(SretWrite::Const { off: pos as u64, ty: TypeId::I8, bits: u128::from(sret1[pos]) });
            pos += 1;
        }
    }

    let ret = match (ret_ty, ret1.as_slice(), ret2.as_slice()) {
        (None, [], []) => FoldedRet::Void,
        (Some(ty), [InterpValue::Int { bits: b1, width: w1 }], [InterpValue::Int { bits: b2, width: w2 }])
            if b1 == b2 && w1 == w2 && ty.int_bits() == Some(*w1) =>
        {
            FoldedRet::ConstInt(*b1, ty)
        }
        (Some(TypeId::PTR), [InterpValue::Ptr(p1)], [InterpValue::Ptr(p2)]) => {
            let (Some(a1), Some(a2)) = (p1.alloc, p2.alloc) else {
                return Err("ret_null_ptr".to_owned());
            };
            let (ai, poff) = heap1
                .iter()
                .zip(&heap2)
                .enumerate()
                .find_map(|(i, ((r1, _, _), (r2, _, _)))| {
                    (r1.alloc_id == a1 && r2.alloc_id == a2 && p1.offset == p2.offset && p1.offset >= 0 && (p1.offset as usize) <= r1.size)
                        .then_some((i, p1.offset as u64))
                })
                .ok_or_else(|| "ret_non_heap_ptr".to_owned())?;
            referenced_allocs[ai] = true;
            FoldedRet::HeapPtr { alloc_idx: ai, ptr_off: poff }
        }
        _ => return Err("ret_shape_mismatch".to_owned()),
    };

    if referenced_allocs.iter().any(|&used| !used) {
        return Err("unreferenced_live_alloc".to_owned());
    }
    if sret_size.is_some() && sret_writes.is_empty() {
        return Err("empty_sret_writes".to_owned());
    }
    Ok(FoldedCtorPlan { allocs, sret_writes, ret })
}

fn find_rust_alloc(module: &Module) -> Option<FuncId> {
    let check = |fid: FuncId| -> bool {
        if classify_callee_allocator(module, fid) != Some(AllocatorKind::Alloc) {
            return false;
        }
        let name = module.func_name(fid).unwrap_or("");
        if !name.contains("rust_alloc") || name.contains("zeroed") {
            return false;
        }
        let sig = module.defined_func(fid).map(|f| &f.sig).or_else(|| module.extern_func(fid).map(|e| &e.sig));
        sig.is_some_and(|s| !s.variadic && s.params.as_slice() == [TypeId::I64, TypeId::I64] && s.returns.as_slice() == [TypeId::PTR])
    };
    module.extern_funcs.iter().map(|e| e.id).chain(module.functions.iter().map(|f| f.id)).find(|&id| check(id))
}

fn find_rust_dealloc(module: &Module) -> Option<FuncId> {
    let check = |fid: FuncId| -> bool {
        if classify_callee_allocator(module, fid) != Some(AllocatorKind::Dealloc) {
            return false;
        }
        let sig = module.defined_func(fid).map(|f| &f.sig).or_else(|| module.extern_func(fid).map(|e| &e.sig));
        sig.is_some_and(|s| !s.variadic && s.params.as_slice() == [TypeId::PTR, TypeId::I64, TypeId::I64] && s.returns.is_empty())
    };
    module.extern_funcs.iter().map(|e| e.id).chain(module.functions.iter().map(|f| f.id)).find(|&id| check(id))
}

fn append_ci(func: &mut Function, bb: BlockId, ty: TypeId, bits: u128) -> ValueId {
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(bits));
    let v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::CONST);
    let iid = func.append_inst(bb, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, aux: 0, ops_start: cid, ops_len: 0, result: v });
    func.values[v.index()].def = iid.raw();
    v
}

fn append_cz(func: &mut Function, bb: BlockId, ty: TypeId) -> ValueId {
    let v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::CONST);
    let iid = func.append_inst(bb, Inst { op: Opcode::ConstZero, flags: InstFlags::NONE, aux: 0, ops_start: 0, ops_len: 0, result: v });
    func.values[v.index()].def = iid.raw();
    v
}

fn append_ptr_off(func: &mut Function, bb: BlockId, base: ValueId, off: u64) -> ValueId {
    if off == 0 {
        return base;
    }
    let oc = append_ci(func, bb, TypeId::I64, u128::from(off));
    let v = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
    let (os, ol) = func.push_operands(&[base.raw(), oc.raw()]);
    let iid = func.append_inst(bb, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: v });
    func.values[v.index()].def = iid.raw();
    v
}

fn emit_sret_and_ret(
    func: &mut Function,
    bb: BlockId,
    sret_base: Option<ValueId>,
    alloc_ptrs: &[ValueId],
    ro_dids: &[DataId],
    plan: &FoldedCtorPlan,
) -> Option<ValueId> {
    for (i, a) in plan.allocs.iter().enumerate() {
        let ro_p = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[ro_dids[i].raw()]);
        let riid = func.append_inst(bb, Inst { op: Opcode::AddrOfGlobal, flags: InstFlags::NONE, aux: 0, ops_start: os, ops_len: ol, result: ro_p });
        func.values[ro_p.index()].def = riid.raw();
        let len_v = append_ci(func, bb, TypeId::I64, u128::from(a.size));
        let (mos, mol) = func.push_operands(&[alloc_ptrs[i].raw(), ro_p.raw(), len_v.raw(), 1]);
        func.append_inst(bb, Inst { op: Opcode::Memcpy, flags: InstFlags::NONE, aux: 0, ops_start: mos, ops_len: mol, result: ValueId::INVALID });
    }
    if let Some(sb) = sret_base {
        for w in &plan.sret_writes {
            let dst = append_ptr_off(func, bb, sb, match *w { SretWrite::Const { off, .. } | SretWrite::HeapPtr { off, .. } => off });
            let (val, align) = match *w {
                SretWrite::Const { ty, bits, .. } => {
                    let a = ty.byte_size(8).unwrap_or(1);
                    (append_ci(func, bb, ty, bits), a)
                }
                SretWrite::HeapPtr { alloc_idx, ptr_off, .. } => (append_ptr_off(func, bb, alloc_ptrs[alloc_idx], ptr_off), 8),
            };
            let (sos, sol) = func.push_operands(&[dst.raw(), val.raw(), align]);
            func.append_inst(bb, Inst { op: Opcode::Store, flags: InstFlags::NONE, aux: 0, ops_start: sos, ops_len: sol, result: ValueId::INVALID });
        }
    }
    match plan.ret {
        FoldedRet::Void => None,
        FoldedRet::ConstInt(bits, ty) => Some(append_ci(func, bb, ty, bits)),
        FoldedRet::HeapPtr { alloc_idx, ptr_off } => Some(append_ptr_off(func, bb, alloc_ptrs[alloc_idx], ptr_off)),
    }
}

fn emit_folded_call(
    func: &mut Function,
    call_iid: InstId,
    sret_base: Option<ValueId>,
    alloc_fid: Option<FuncId>,
    dealloc_fid: Option<FuncId>,
    ro_dids: &[DataId],
    plan: &FoldedCtorPlan,
) {
    let call_bb = func.inst_links[call_iid.index()].block;
    let call_inst = func.insts[call_iid.index()];
    let is_invoke = call_inst.op == Opcode::Invoke;
    let orig_res = call_inst.result;
    let orig_ops = func.inst_raw_operands(&call_inst).to_vec();

    // Pure zero-allocation fold: materialize in place before `call_iid` and delete call.
    if plan.allocs.is_empty() {
        let fast_bb = func.create_block();
        let merge_bb = if is_invoke {
            let normal_bb = BlockId::new(orig_ops[0]);
            let unwind_bb = BlockId::new(orig_ops[1]);
            remove_phi_incoming(func, unwind_bb, call_bb);
            unlink_inst_clean(func, call_iid);
            rename_phi_pred(func, normal_bb, call_bb, fast_bb);
            normal_bb
        } else {
            let after_bb = func.create_block();
            for entry in &mut func.branch_weights {
                if entry.0 == call_bb {
                    entry.0 = after_bb;
                }
            }
            let mut cur = func.inst_links[call_iid.index()].next;
            let mut after = Vec::new();
            while cur.is_valid() {
                after.push(cur);
                cur = func.inst_links[cur.index()].next;
            }
            for id in after {
                func.unlink_inst(id);
                func.append_existing_inst_raw(after_bb, id);
            }
            let last = func.blocks[after_bb.index()].last_inst;
            if last.is_valid() {
                let term = func.insts[last.index()];
                let mut seen: FxHashSet<BlockId> = FxHashSet::default();
                for s in func.terminator_succs(&term) {
                    if seen.insert(s) {
                        rename_phi_pred(func, s, call_bb, after_bb);
                    }
                }
            }
            unlink_inst_clean(func, call_iid);
            after_bb
        };
        let (jos, jol) = func.push_operands(&[fast_bb.raw()]);
        func.append_inst(call_bb, Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: jos, ops_len: jol, result: ValueId::INVALID });
        let fast_res = emit_sret_and_ret(func, fast_bb, sret_base, &[], ro_dids, plan);
        if let (Some(fr), true) = (fast_res, orig_res.is_valid()) {
            replace_all_uses_with(func, orig_res, fr);
        }
        let (jos2, jol2) = func.push_operands(&[merge_bb.raw()]);
        func.append_inst(fast_bb, Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: jos2, ops_len: jol2, result: ValueId::INVALID });
        return;
    }

    let afid = alloc_fid.expect("alloc_fid verified");
    let init_bb = func.create_block();
    let fallback_bb = func.create_block();
    func.blocks[fallback_bb.index()].cold = true;
    let merge_bb = func.create_block();

    if is_invoke {
        let normal_bb = BlockId::new(orig_ops[0]);
        let unwind_bb = BlockId::new(orig_ops[1]);
        rename_phi_pred(func, normal_bb, call_bb, merge_bb);
        rename_phi_pred(func, unwind_bb, call_bb, fallback_bb);
        func.unlink_inst(call_iid);
        let mut nops = orig_ops;
        nops[0] = merge_bb.raw();
        let (os, ol) = func.push_operands(&nops);
        func.insts[call_iid.index()].ops_start = os;
        func.insts[call_iid.index()].ops_len = ol;
        func.append_existing_inst_raw(fallback_bb, call_iid);
        let (jos, jol) = func.push_operands(&[normal_bb.raw()]);
        func.append_inst(merge_bb, Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: jos, ops_len: jol, result: ValueId::INVALID });
    } else {
        for entry in &mut func.branch_weights {
            if entry.0 == call_bb {
                entry.0 = merge_bb;
            }
        }
        let mut cur = func.inst_links[call_iid.index()].next;
        let mut after = Vec::new();
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for id in after {
            func.unlink_inst(id);
            func.append_existing_inst_raw(merge_bb, id);
        }
        let last = func.blocks[merge_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for s in func.terminator_succs(&term) {
                if seen.insert(s) {
                    rename_phi_pred(func, s, call_bb, merge_bb);
                }
            }
        }
        func.unlink_inst(call_iid);
        func.append_existing_inst_raw(fallback_bb, call_iid);
        let (jos, jol) = func.push_operands(&[merge_bb.raw()]);
        func.append_inst(fallback_bb, Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: jos, ops_len: jol, result: ValueId::INVALID });
    }

    let mut cur_bb = call_bb;
    let mut alloc_ptrs: Vec<ValueId> = Vec::with_capacity(plan.allocs.len());
    for (i, a) in plan.allocs.iter().enumerate() {
        let sz_v = append_ci(func, cur_bb, TypeId::I64, u128::from(a.size));
        let al_v = append_ci(func, cur_bb, TypeId::I64, u128::from(a.align));
        let caux = func.aux_calls.len() as u16;
        func.aux_calls.push(CallData { target: CallTarget::Direct(afid), fixed_arg_count: None, funclet: None });
        let p = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
        let (cos, col) = func.push_operands(&[sz_v.raw(), al_v.raw()]);
        let ciid = func.append_inst(cur_bb, Inst { op: Opcode::Call, flags: InstFlags::NONE, aux: caux, ops_start: cos, ops_len: col, result: p });
        func.values[p.index()].def = ciid.raw();
        alloc_ptrs.push(p);

        let null_p = append_cz(func, cur_bb, TypeId::PTR);
        let ok = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
        let (ios, iol) = func.push_operands(&[p.raw(), null_p.raw()]);
        let iiid = func.append_inst(cur_bb, Inst { op: Opcode::ICmp, flags: InstFlags::NONE, aux: wz_ir::ICmpPred::Ne as u16, ops_start: ios, ops_len: iol, result: ok });
        func.values[ok.index()].def = iiid.raw();

        let next_bb = if i + 1 == plan.allocs.len() { init_bb } else { func.create_block() };
        let oom_bb = if i == 0 {
            fallback_bb
        } else {
            // Free `alloc_ptrs[0]` before falling back to original call on 2nd alloc OOM.
            let cleanup = func.create_block();
            func.blocks[cleanup.index()].cold = true;
            let dfid = dealloc_fid.expect("dealloc_fid verified for 2-alloc");
            let s0 = append_ci(func, cleanup, TypeId::I64, u128::from(plan.allocs[0].size));
            let a0 = append_ci(func, cleanup, TypeId::I64, u128::from(plan.allocs[0].align));
            let daux = func.aux_calls.len() as u16;
            func.aux_calls.push(CallData { target: CallTarget::Direct(dfid), fixed_arg_count: None, funclet: None });
            let (dos, dol) = func.push_operands(&[alloc_ptrs[0].raw(), s0.raw(), a0.raw()]);
            func.append_inst(cleanup, Inst { op: Opcode::Call, flags: InstFlags::NONE, aux: daux, ops_start: dos, ops_len: dol, result: ValueId::INVALID });
            let (jos, jol) = func.push_operands(&[fallback_bb.raw()]);
            func.append_inst(cleanup, Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: jos, ops_len: jol, result: ValueId::INVALID });
            cleanup
        };
        let (bos, bol) = func.push_operands(&[ok.raw(), next_bb.raw(), oom_bb.raw()]);
        func.append_inst(cur_bb, Inst { op: Opcode::Branch, flags: InstFlags::NONE, aux: 0, ops_start: bos, ops_len: bol, result: ValueId::INVALID });
        func.set_branch_weight(cur_bb, 2000, 1);
        cur_bb = next_bb;
    }

    let fast_res = emit_sret_and_ret(func, init_bb, sret_base, &alloc_ptrs, ro_dids, plan);
    let (jos, jol) = func.push_operands(&[merge_bb.raw()]);
    func.append_inst(init_bb, Inst { op: Opcode::Jump, flags: InstFlags::NONE, aux: 0, ops_start: jos, ops_len: jol, result: ValueId::INVALID });

    if let (Some(fr), true) = (fast_res, orig_res.is_valid()) {
        let ty = func.value_type(orig_res).unwrap();
        let merged = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
        replace_all_uses_with(func, orig_res, merged);
        let (pos, pol) = func.push_operands(&[init_bb.raw(), fr.raw(), fallback_bb.raw(), orig_res.raw()]);
        let phi = Inst { op: Opcode::Phi, flags: InstFlags::NONE, aux: 0, ops_start: pos, ops_len: pol, result: merged };
        let first = func.blocks[merge_bb.index()].first_inst;
        let pid = if first.is_valid() { func.insert_inst_before(first, phi) } else { func.append_inst(merge_bb, phi) };
        func.values[merged.index()].def = pid.raw();
    }
}

trait FuncAppendRaw {
    fn append_existing_inst_raw(&mut self, bb: BlockId, iid: InstId);
}

impl FuncAppendRaw for Function {
    fn append_existing_inst_raw(&mut self, bb: BlockId, iid: InstId) {
        let last = self.blocks[bb.index()].last_inst;
        self.inst_links[iid.index()].block = bb;
        self.inst_links[iid.index()].prev = last;
        self.inst_links[iid.index()].next = InstId::INVALID;
        if last.is_valid() {
            self.inst_links[last.index()].next = iid;
        } else {
            self.blocks[bb.index()].first_inst = iid;
        }
        self.blocks[bb.index()].last_inst = iid;
    }
}

/// Scans `module` at `-O3` for non-cold constant-`.rodata` allocating constructor calls,
/// evaluates them via `wz_ir::Interpreter` (using the scoped cross-partition oracle when
/// present, else local definitions), and folds verified sites into `___rust_alloc` + `Memcpy`
/// + constant `sret` stores. Returns the list of mutated caller `FuncId`s.
pub(crate) fn fold_const_ctors(module: &mut Module) -> Vec<FuncId> {
    if !matches!(module.target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64) {
        return Vec::new();
    }
    let oracle: Option<Arc<Module>> = SCOPED_CONST_CTOR_ORACLE.with(|c| c.borrow().clone());
    let oracle_funcs: FxHashMap<String, FuncId> = oracle
        .as_ref()
        .map(|o| o.functions.iter().map(|f| (f.name.clone(), f.id)).collect())
        .unwrap_or_default();
    let oracle_probe = oracle_funcs.get(PTR_TO_U64_HELPER_NAME).copied();

    let alloc_fid = find_rust_alloc(module);
    let dealloc_fid = find_rust_dealloc(module);

    type CacheKey = (String, Option<(usize, u32)>, ConstArgsBundle);
    type GraphCacheKey = (String, (usize, u32), graph::GraphArgsBundle);
    let mut plan_cache: FxHashMap<CacheKey, Option<FoldedCtorPlan>> = FxHashMap::default();
    let mut graph_plan_cache: FxHashMap<GraphCacheKey, Option<graph::GraphPlan>> = FxHashMap::default();
    let mut local_mod_cache: FxHashMap<FuncId, Option<(Module, FuncId, FuncId)>> = FxHashMap::default();
    let mut oracle_submod_cache: FxHashMap<FuncId, Option<(Module, FuncId, FuncId)>> = FxHashMap::default();

    struct PendingFold {
        caller_id: FuncId,
        call_iid: InstId,
        sret_base: Option<ValueId>,
        plan: FoldedCtorPlan,
    }
    struct PendingGraphFold {
        caller_id: FuncId,
        call_iid: InstId,
        sret_base: ValueId,
        plan: graph::GraphPlan,
    }
    let mut pending: Vec<PendingFold> = Vec::new();
    let mut pending_graph: Vec<PendingGraphFold> = Vec::new();

    for fi in 0..module.functions.len() {
        if pending.len() + pending_graph.len() >= MAX_FOLDS_PER_MODULE {
            break;
        }
        let caller = &module.functions[fi];
        if caller.blocks.is_empty() || caller.aux_calls.is_empty() || caller.meta.cold {
            continue;
        }
        let caller_id = caller.id;
        for bi in 0..caller.blocks.len() {
            if caller.blocks[bi].cold {
                continue;
            }
            if pending.len() + pending_graph.len() >= MAX_FOLDS_PER_MODULE {
                break;
            }
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let inst = caller.insts[iid.index()];
                if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                    continue;
                }
                let Some(cd) = caller.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                if cd.funclet.is_some() {
                    continue;
                }
                let CallTarget::Direct(callee_id) = cd.target else {
                    continue;
                };
                if callee_id == caller_id {
                    continue;
                }
                let Some(callee_name) = module.func_name(callee_id) else {
                    continue;
                };
                if callee_name.contains("drop_glue") || callee_name.contains("panic") || callee_name.contains("unwrap_failed") {
                    continue;
                }
                let raw_ops = caller.inst_raw_operands(&inst);
                let arg_raws = if inst.op == Opcode::Invoke {
                    if raw_ops.len() < 2 || raw_ops[0] == raw_ops[1] {
                        continue;
                    }
                    &raw_ops[2..]
                } else {
                    raw_ops
                };
                if arg_raws.is_empty() || arg_raws.len() > 6 {
                    continue;
                }

                // Resolve target callee (prefer cross-partition oracle if present).
                let (use_oracle, callee_sig, param0_sret) = if let (Some(om), Some(&ofid), Some(_)) =
                    (oracle.as_ref(), oracle_funcs.get(callee_name), oracle_probe)
                    && let Some(ofn) = om.defined_func(ofid)
                {
                    let p0_sret = ofn.sig.sret_index() == Some(0);
                    (true, ofn.sig.clone(), p0_sret)
                } else if let Some(df) = module.defined_func(callee_id) {
                    if df.blocks.is_empty() || df.insts.len() < 12 || df.insts.len() > 1600 || !df.aux_asm.is_empty() {
                        continue;
                    }
                    let p0_sret = df.sig.sret_index() == Some(0);
                    (false, df.sig.clone(), p0_sret)
                } else {
                    continue;
                };
                if callee_sig.variadic || callee_sig.params.len() != arg_raws.len() || callee_sig.returns.len() > 1 {
                    continue;
                }

                // Check optional `sret` argument at index 0.
                let (sret_base, sret_size, start_idx) = if param0_sret && callee_sig.returns.is_empty() {
                    let a0 = ValueId::new(arg_raws[0]);
                    let Some((sl, off)) = slot_const_off(caller, a0) else {
                        continue;
                    };
                    let sinfo = &caller.slots[sl.index()];
                    if sinfo.scalable || off % 8 != 0 {
                        continue;
                    }
                    let rem = u64::from(sinfo.size).saturating_sub(off) as usize;
                    if !(8..=MAX_SRET_BYTES).contains(&rem) {
                        continue;
                    }
                    (Some(a0), Some((rem, sinfo.align.clamp(1, 16))), 1usize)
                } else {
                    (None, None, 0usize)
                };

                // Resolve all tail arguments; share one `ShadowMemory` buffer per `.rodata` `DataId`
                // so slice iterators `(start_ptr, end_ptr)` into the same table share an `AllocId`.
                enum RawArg {
                    Int(u128, TypeId),
                    Ro { did: DataId, off: usize, hint_len: Option<usize> },
                }
                let mut raw_args: Vec<RawArg> = Vec::with_capacity(arg_raws.len() - start_idx);
                let mut has_rodata = false;
                let mut all_const = true;
                let tail_args = &arg_raws[start_idx..];
                for (ai, &raw) in tail_args.iter().enumerate() {
                    let v = ValueId::new(raw);
                    let Some(ty) = caller.value_type(v) else {
                        all_const = false;
                        break;
                    };
                    if ty == TypeId::PTR {
                        let hint_len = tail_args.get(ai + 1).and_then(|&nr| {
                            let nv = ValueId::new(nr);
                            (caller.value_type(nv) == Some(TypeId::I64))
                                .then(|| const_int_of(caller, nv))
                                .flatten()
                                .and_then(|(bits, _)| usize::try_from(bits).ok())
                        });
                        if let Some((did, ro_off)) = resolve_rodata_ptr(caller, v) {
                            raw_args.push(RawArg::Ro { did, off: ro_off, hint_len });
                            has_rodata = true;
                        } else {
                            all_const = false;
                            break;
                        }
                    } else if ty.int_bits().is_some()
                        && let Some((bits, _)) = const_int_of(caller, v)
                    {
                        raw_args.push(RawArg::Int(bits, ty));
                    } else {
                        all_const = false;
                        break;
                    }
                }
                let mut plan_opt: Option<FoldedCtorPlan> = None;
                if all_const && has_rodata {
                    // Materialize deduplicated `.rodata` buffers per `DataId` span.
                    let mut did_spans: FxHashMap<DataId, (usize, usize, Option<usize>, usize)> = FxHashMap::default();
                    for ra in &raw_args {
                        if let RawArg::Ro { did, off, hint_len } = *ra {
                            did_spans
                                .entry(did)
                                .and_modify(|(mn, mx, hl, cnt)| {
                                    *mn = (*mn).min(off);
                                    *mx = (*mx).max(off);
                                    if hl.is_none() {
                                        *hl = hint_len;
                                    }
                                    *cnt += 1;
                                })
                                .or_insert((off, off, hint_len, 1));
                        }
                    }
                    let mut bufs: Vec<(Vec<u8>, u32)> = Vec::new();
                    let mut did_to_buf: FxHashMap<DataId, (usize, usize)> = FxHashMap::default();
                    let mut plain_ok = true;
                    for (&did, &(min_off, max_off, hint_len, cnt)) in &did_spans {
                        let Some(obj) = module.data_object(did) else {
                            plain_ok = false;
                            break;
                        };
                        if obj.writable
                            || obj.section != DataSection::Rodata
                            || !obj.relocs.is_empty()
                            || matches!(obj.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
                            || max_off > obj.bytes.len()
                        {
                            plain_ok = false;
                            break;
                        }
                        let slice = if cnt >= 2 && max_off > min_off {
                            let span = max_off - min_off;
                            if span > 65_536 {
                                plain_ok = false;
                                break;
                            }
                            (&obj.bytes[min_off..max_off], obj.align.clamp(1, 16))
                        } else if let Some(s) = is_plain_rodata(module, did, min_off, hint_len) {
                            s
                        } else {
                            plain_ok = false;
                            break;
                        };
                        let bidx = bufs.len();
                        bufs.push((slice.0.to_vec(), slice.1));
                        did_to_buf.insert(did, (bidx, min_off));
                    }
                    if plain_ok {
                        let mut const_args = Vec::with_capacity(raw_args.len());
                        for ra in raw_args {
                            match ra {
                                RawArg::Int(bits, ty) => const_args.push(ConstArgSpec::Int(bits, ty)),
                                RawArg::Ro { did, off, .. } => {
                                    let (buf_idx, base_off) = did_to_buf[&did];
                                    const_args.push(ConstArgSpec::RoPtr { buf_idx, off: off - base_off });
                                }
                            }
                        }
                        let bundle = ConstArgsBundle { bufs, args: const_args };
                        let ret_ty = callee_sig.returns.first().copied();
                        let key = (callee_name.to_owned(), sret_size, bundle.clone());
                        plan_opt = if let Some(cached) = plan_cache.get(&key) {
                            cached.clone()
                        } else {
                            let computed_res: Result<FoldedCtorPlan, String> = if use_oracle {
                                let om = oracle.as_ref().unwrap();
                                let ofid = oracle_funcs[callee_name];
                                if om.data_objects.len() > 128 {
                                    let sub = oracle_submod_cache
                                        .entry(ofid)
                                        .or_insert_with(|| build_local_eval_module(om, ofid));
                                    if let Some((sm, sfid, sprobe)) = sub.as_ref() {
                                        eval_two_run_plan(sm, *sfid, *sprobe, sret_size, ret_ty, &bundle)
                                    } else {
                                        eval_two_run_plan(om, ofid, oracle_probe.unwrap(), sret_size, ret_ty, &bundle)
                                    }
                                } else {
                                    eval_two_run_plan(om, ofid, oracle_probe.unwrap(), sret_size, ret_ty, &bundle)
                                }
                            } else {
                                let built = local_mod_cache.entry(callee_id).or_insert_with(|| build_local_eval_module(module, callee_id));
                                match built.as_ref() {
                                    Some((lm, lfid, lprobe)) => {
                                        eval_two_run_plan(lm, *lfid, *lprobe, sret_size, ret_ty, &bundle)
                                    }
                                    None => Err("local_mod_build_failed".to_owned()),
                                }
                            };
                            let computed = computed_res.ok();
                            plan_cache.insert(key, computed.clone());
                            computed
                        };
                    }
                }

                if let Some(plan) = plan_opt {
                    if !plan.allocs.is_empty() && alloc_fid.is_none() {
                        continue;
                    }
                    if plan.allocs.len() > 1 && dealloc_fid.is_none() {
                        continue;
                    }
                    pending.push(PendingFold { caller_id, call_iid: iid, sret_base, plan });
                    break;
                }

                // Multi-alloc / relocated-rodata / symbolic-RandomState graph staging fallback.
                let gbundle_opt = if let (Some(_), Some(_)) = (sret_base, sret_size)
                    && alloc_fid.is_some()
                    && dealloc_fid.is_some()
                {
                    graph::extract_graph_args_bundle(module, caller, tail_args)
                } else {
                    None
                };
                if let (Some(sb), Some(ssz), Some(gbundle)) = (sret_base, sret_size, gbundle_opt)
                    && gbundle.has_ptr_arg()
                {
                    let gkey = (callee_name.to_owned(), ssz, gbundle.clone());
                    let gplan_opt = if let Some(cached) = graph_plan_cache.get(&gkey) {
                        cached.clone()
                    } else {
                        let gres = if use_oracle {
                            let om = oracle.as_ref().unwrap();
                            let ofid = oracle_funcs[callee_name];
                            let sub = oracle_submod_cache
                                .entry(ofid)
                                .or_insert_with(|| build_local_eval_module(om, ofid));
                            if let Some((sm, sfid, _)) = sub.as_ref() {
                                graph::eval_graph_plan_result(sm, *sfid, ssz, &gbundle)
                            } else {
                                graph::eval_graph_plan_result(om, ofid, ssz, &gbundle)
                            }
                        } else {
                            let built = local_mod_cache.entry(callee_id).or_insert_with(|| build_local_eval_module(module, callee_id));
                            match built.as_ref() {
                                Some((lm, lfid, _)) => graph::eval_graph_plan_result(lm, *lfid, ssz, &gbundle),
                                None => Err("local_mod_build_failed".to_owned()),
                            }
                        };
                        let ok = gres.ok();
                        graph_plan_cache.insert(gkey, ok.clone());
                        ok
                    };
                    if let Some(gplan) = gplan_opt {
                        pending_graph.push(PendingGraphFold {
                            caller_id,
                            call_iid: iid,
                            sret_base: sb,
                            plan: gplan,
                        });
                        break;
                    }
                }
            }
        }
    }

    if pending.is_empty() && pending_graph.is_empty() {
        return Vec::new();
    }

    let mut mutated: Vec<FuncId> = Vec::new();
    let mut ro_seq = 0usize;
    for fold in pending {
        let mut ro_dids = Vec::with_capacity(fold.plan.allocs.len());
        for a in &fold.plan.allocs {
            ro_seq += 1;
            let name = format!("___wz_ctor_ro_{}_{}", fold.caller_id.raw(), ro_seq);
            let did = module.add_data_object(name, a.align, DataSection::Rodata, a.bytes.clone());
            module.data_objects[did.index()].linkage = Linkage::Private;
            ro_dids.push(did);
        }
        if let Some(caller) = module.defined_func_mut(fold.caller_id)
            && caller.inst_links[fold.call_iid.index()].block.is_valid()
        {
            emit_folded_call(caller, fold.call_iid, fold.sret_base, alloc_fid, dealloc_fid, &ro_dids, &fold.plan);
            if !mutated.contains(&fold.caller_id) {
                mutated.push(fold.caller_id);
            }
        }
    }
    for gf in pending_graph {
        if graph::emit_graph_folded_call(module, gf.caller_id, gf.call_iid, gf.sret_base, &gf.plan).is_some()
            && !mutated.contains(&gf.caller_id)
        {
            mutated.push(gf.caller_id);
        }
    }
    mutated
}

/// At `-O3`, tunes Rust's `RawVecInner::grow_amortized` `MIN_NON_ZERO_CAP` for 1-byte elements
/// (`String` / `Vec<u8>`) from `8` -> `128` bytes when verified by both `elem_size == 1` and
/// `elem_size <= 1024` checks, eliminating `8->16->32->64->128` realloc cascades across crates
/// with zero hot-path overhead and preserving empty `Vec::new()`/`reserve_exact()` semantics.
pub(super) fn tune_raw_vec_byte_min_cap(module: &mut Module) -> Vec<FuncId> {
    let mut mutated = Vec::new();
    for f in &mut module.functions {
        if f.blocks.is_empty()
            || !f.name.contains("5alloc7raw_vec")
            || !f.name.contains("14grow_amortized")
        {
            continue;
        }
        // Identify parameter `elem_size: I64` tested against both `1` and `1024`.
        let mut has_1024_cmp: FxHashSet<ValueId> = FxHashSet::default();
        let mut eq1_conds: FxHashMap<ValueId, (ValueId, bool)> = FxHashMap::default();
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                if inst.op != Opcode::ICmp {
                    continue;
                }
                let ops = f.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    continue;
                }
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let Some(pred) = wz_ir::ICmpPred::from_u16(inst.aux) else {
                    continue;
                };
                if matches!(pred, wz_ir::ICmpPred::Ule | wz_ir::ICmpPred::Ugt | wz_ir::ICmpPred::Ult | wz_ir::ICmpPred::Uge) {
                    if const_int_of(f, b).is_some_and(|(c, _)| c == 1024) {
                        has_1024_cmp.insert(a);
                    } else if const_int_of(f, a).is_some_and(|(c, _)| c == 1024) {
                        has_1024_cmp.insert(b);
                    }
                } else if matches!(pred, wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne) {
                    let is_eq = pred == wz_ir::ICmpPred::Eq;
                    if const_int_of(f, b).is_some_and(|(c, _)| c == 1) {
                        eq1_conds.insert(inst.result, (a, is_eq));
                    } else if const_int_of(f, a).is_some_and(|(c, _)| c == 1) {
                        eq1_conds.insert(inst.result, (b, is_eq));
                    }
                }
            }
        }
        if has_1024_cmp.is_empty() || eq1_conds.is_empty() {
            continue;
        }
        let mut patch_sites: Vec<(InstId, usize)> = Vec::new();
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                if inst.op != Opcode::Select || f.value_type(inst.result) != Some(TypeId::I64) {
                    continue;
                }
                let ops = f.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    continue;
                }
                let cond = ValueId::new(ops[0]);
                let Some(&(es, is_eq)) = eq1_conds.get(&cond) else {
                    continue;
                };
                if !has_1024_cmp.contains(&es) {
                    continue;
                }
                let arm_idx = if is_eq { 1 } else { 2 };
                if const_int_of(f, ValueId::new(ops[arm_idx])).is_some_and(|(c, _)| c == 8) {
                    patch_sites.push((iid, arm_idx));
                }
            }
        }
        if patch_sites.is_empty() {
            continue;
        }
        for (siid, arm_idx) in patch_sites {
            let c128 = crate::passes::util::insert_const_int_before(f, siid, TypeId::I64, 128);
            let start = f.insts[siid.index()].ops_start as usize;
            f.operand_pool[start + arm_idx] = c128.raw();
        }
        mutated.push(f.id);
    }
    mutated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::ConstSpecializePass;
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
    use wz_ir::{ICmpPred, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn folds_rodata_sret_allocating_constructor_via_two_run_differential_provenance() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern("___rust_alloc", wz_ir::Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C));
        let url_ro = mb.add_data("URL_STR", 1, DataSection::Rodata, b"http://store.test/events".to_vec());

        // Constructor `parse_fake_url(sret: PTR, s: PTR, len: I64)` allocating `len` bytes, copying `s`,
        // scanning for `':'` (`scheme_end = 4`), and writing `{ptr, len, scheme_end}` into `sret`.
        let ctor = mb.declare_function("parse_fake_url", vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(ctor);
            let [entry, hdr, body, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (sret, sptr, slen) = (b.param(0), b.param(1), b.param(2));
            let (c0, c1, c8, c16, colon) = (
                b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16), b.const_int(TypeId::I8, u128::from(b':')),
            );
            let buf = b.call(alloc, &[slen, c1], TypeId::PTR, None, None).unwrap();
            b.memcpy(buf, sptr, slen, 1, false);
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (ip, i) = b.phi(TypeId::I64, &[(entry, c0)]);
            let inb = b.icmp(ICmpPred::Ult, i, slen);
            b.branch(inb, body, done);
            b.switch_to_block(body);
            let bp = b.ptr_offset(sptr, i);
            let ch = b.load(bp, TypeId::I8, 1);
            let hit = b.icmp(ICmpPred::Eq, ch, colon);
            let next_i = b.add(i, c1);
            b.add_phi_incoming(ip, body, next_i);
            b.branch(hit, done, hdr);
            b.switch_to_block(done);
            let (_, scheme_end) = b.phi(TypeId::I64, &[(hdr, slen), (body, i)]);
            b.store(sret, buf, 8);
            let s8 = b.ptr_offset(sret, c8);
            b.store(s8, slen, 8);
            let s16 = b.ptr_offset(sret, c16);
            b.store(s16, scheme_end, 8);
            b.ret(&[]);
            b.finish();
        }

        let caller = mb.declare_function("call_parse", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(caller);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let out_slot = b.create_slot(24, 8);
            let sret = b.addr_of_slot(out_slot);
            let sp = b.addr_of_data(url_ro);
            let c24 = b.const_int(TypeId::I64, 24);
            let c16 = b.const_int(TypeId::I64, 16);
            let c7 = b.const_int(TypeId::I64, 7);
            b.call(ctor, &[sret, sp, c24], TypeId::VOID, None, None);
            let p = b.load(sret, TypeId::PTR, 8);
            let p7 = b.ptr_offset(p, c7);
            let ch7 = b.load(p7, TypeId::I8, 1);
            let ch7_64 = b.cast(Opcode::ZExt, ch7, TypeId::I64);
            let se_p = b.ptr_offset(sret, c16);
            let se = b.load(se_p, TypeId::I64, 8);
            let res = b.add(ch7_64, se);
            b.ret(&[res]);
            b.finish();
        }

        let mut m = mb.finish();
        // Mark param 0 of `parse_fake_url` as `ParamKind::SRet`.
        m.defined_func_mut(ctor).unwrap().sig.param_attrs = vec![
            wz_ir::ParamAttrs { kind: wz_ir::ParamKind::SRet, ..Default::default() },
            wz_ir::ParamAttrs::default(),
            wz_ir::ParamAttrs::default(),
        ];
        m.data_objects[url_ro.index()].linkage = Linkage::Private;
        verify_module(&m).unwrap();
        let before = m.clone();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = AnalysisCache::new();
        ConstSpecializePass.run(&mut m, &cfg, &mut analyses, None).unwrap();
        verify_module(&m).unwrap();

        // `call_parse` must now call `___rust_alloc` directly on fast path and keep `parse_fake_url` only in cold OOM block.
        let cf = m.defined_func(caller).unwrap();
        assert!(cf.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Direct(id) if id == alloc)));
        assert!(cf.blocks.iter().any(|b| b.cold));

        // Verify bit-identical execution (`b's' as i64 + 4 == 119`) on both before and after!
        for module_ref in [&before, &m] {
            let mut interp = Interpreter::new(module_ref, InterpConfig::default());
            interp.register_extern("___rust_alloc", ext_rust_alloc);
            let out = interp.run(caller, &[]).unwrap();
            assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(i64::from(b's') + 4)]));
        }
    }

    #[test]
    fn keeps_global_addresses_copied_through_integer_loads_out_of_constants() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let text = mb.add_data("TEXT", 1, DataSection::Rodata, b"content-type".to_vec());
        let vtable = mb.add_data("VTABLE", 8, DataSection::Rodata, vec![0; 16]);
        let ctor = mb.declare_function("from_static", vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(ctor);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (sret, sptr, slen) = (b.param(0), b.param(1), b.param(2));
            let pair = b.addr_of_data(vtable);
            let words = b.load(pair, TypeId::I128, 8);
            b.store(sret, words, 8);
            let mut sum = slen;
            for i in 0..4 {
                let at = b.const_int(TypeId::I64, i);
                let byte_ptr = b.ptr_offset(sptr, at);
                let byte = b.load(byte_ptr, TypeId::I8, 1);
                let wide = b.cast(Opcode::ZExt, byte, TypeId::I64);
                sum = b.add(sum, wide);
            }
            let c16 = b.const_int(TypeId::I64, 16);
            let tail = b.ptr_offset(sret, c16);
            b.store(tail, sum, 8);
            b.ret(&[]);
            b.finish();
        }
        let caller = mb.declare_function("call_from_static", vec![], vec![TypeId::PTR], CallingConv::Rust);
        {
            let mut b = mb.build_function(caller);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let slot = b.create_slot(24, 8);
            let sret = b.addr_of_slot(slot);
            let sp = b.addr_of_data(text);
            let len = b.const_int(TypeId::I64, 12);
            b.call(ctor, &[sret, sp, len], TypeId::VOID, None, None);
            let p = b.load(sret, TypeId::PTR, 8);
            b.ret(&[p]);
            b.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(ctor).unwrap().sig.param_attrs = vec![
            wz_ir::ParamAttrs { kind: wz_ir::ParamKind::SRet, ..Default::default() },
            wz_ir::ParamAttrs::default(),
            wz_ir::ParamAttrs::default(),
        ];
        for id in [text, vtable] {
            m.data_objects[id.index()].linkage = Linkage::Private;
        }
        m.data_objects[vtable.index()].relocs.push(wz_ir::DataReloc {
            offset: 0,
            target: wz_ir::GlobalRef::Data(text),
            addend: 0,
            kind: wz_ir::DataRelocKind::AbsPtr,
        });
        verify_module(&m).unwrap();

        fold_const_ctors(&mut m);
        verify_module(&m).unwrap();

        let caller_fn = m.defined_func(caller).unwrap();
        assert!(!caller_fn.aux_consts.iter().any(|c| matches!(c, ConstData::Int(bits) if *bits >= 0x1000_0000)));
    }

    #[test]
    fn folds_rodata_slice_iter_start_end_pair_after_cold_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern(
            "___rust_alloc",
            wz_ir::Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let tbl_ro = mb.add_data("TBL_BYTES", 1, DataSection::Rodata, vec![10, 20, 30, 40, 50, 60, 70, 80]);

        // Constructor `collect_slice(sret: PTR, start: PTR, end: PTR)` computing `len = end - start`,
        // allocating `len` bytes, copying `start[i] + 1` into heap, and writing `{ptr, len}` to `sret`.
        let ctor = mb.declare_function(
            "collect_slice",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(ctor);
            let [entry, hdr, body, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (sret, start_p, end_p) = (b.param(0), b.param(1), b.param(2));
            let (c0, c1, c8) = (
                b.const_int(TypeId::I64, 0),
                b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 8),
            );
            let one8 = b.const_int(TypeId::I8, 1);
            let s_int = b.cast(Opcode::PtrToInt, start_p, TypeId::I64);
            let e_int = b.cast(Opcode::PtrToInt, end_p, TypeId::I64);
            let len = b.sub(e_int, s_int);
            let buf = b.call(alloc, &[len, c1], TypeId::PTR, None, None).unwrap();
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (ip, i) = b.phi(TypeId::I64, &[(entry, c0)]);
            let more = b.icmp(ICmpPred::Ult, i, len);
            b.branch(more, body, done);
            b.switch_to_block(body);
            let sp = b.ptr_offset(start_p, i);
            let v = b.load(sp, TypeId::I8, 1);
            let vp = b.add(v, one8);
            let dp = b.ptr_offset(buf, i);
            b.store(dp, vp, 1);
            let ni = b.add(i, c1);
            b.add_phi_incoming(ip, body, ni);
            b.jump(hdr);
            b.switch_to_block(done);
            b.store(sret, buf, 8);
            let s8 = b.ptr_offset(sret, c8);
            b.store(s8, len, 8);
            b.ret(&[]);
            b.finish();
        }

        // Caller places an early cold trap block at bb1 BEFORE the live call in bb2 to verify
        // cold blocks are skipped (`continue`) rather than aborting the scan (`break`).
        let caller = mb.declare_function("call_collect", vec![TypeId::I1], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(caller);
            let [entry, cold_bb, work_bb] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let flag = b.param(0);
            b.branch(flag, cold_bb, work_bb);
            b.switch_to_block(cold_bb);
            b.trap(wz_ir::TrapCode::Unreachable);
            b.switch_to_block(work_bb);
            let out_slot = b.create_slot(16, 8);
            let sret = b.addr_of_slot(out_slot);
            let base = b.addr_of_data(tbl_ro);
            let c2 = b.const_int(TypeId::I64, 2);
            let c6 = b.const_int(TypeId::I64, 6);
            let c8 = b.const_int(TypeId::I64, 8);
            let start_p = b.ptr_offset(base, c2);
            let end_p = b.ptr_offset(base, c6);
            b.call(ctor, &[sret, start_p, end_p], TypeId::VOID, None, None);
            let hp = b.load(sret, TypeId::PTR, 8);
            let b0 = b.load(hp, TypeId::I8, 1);
            let b0_64 = b.cast(Opcode::ZExt, b0, TypeId::I64);
            let lp = b.ptr_offset(sret, c8);
            let len = b.load(lp, TypeId::I64, 8);
            let ans = b.add(b0_64, len);
            b.ret(&[ans]);
            b.finish();
        }

        let mut m = mb.finish();
        m.defined_func_mut(ctor).unwrap().sig.param_attrs = vec![
            wz_ir::ParamAttrs { kind: wz_ir::ParamKind::SRet, ..Default::default() },
            wz_ir::ParamAttrs::default(),
            wz_ir::ParamAttrs::default(),
        ];
        m.defined_func_mut(caller).unwrap().blocks[1].cold = true;
        m.data_objects[tbl_ro.index()].linkage = Linkage::Private;
        verify_module(&m).unwrap();
        let before = m.clone();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = AnalysisCache::new();
        ConstSpecializePass.run(&mut m, &cfg, &mut analyses, None).unwrap();
        verify_module(&m).unwrap();

        let cf = m.defined_func(caller).unwrap();
        assert!(cf.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Direct(id) if id == alloc)));

        for module_ref in [&before, &m] {
            let mut interp = Interpreter::new(module_ref, InterpConfig::default());
            interp.register_extern("___rust_alloc", ext_rust_alloc);
            let out = interp.run(caller, &[InterpValue::bool_val(false)]).unwrap();
            // `tbl_ro[2] + 1 == 31`, `len == 4`, `31 + 4 == 35`.
            assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(35)]));
        }
    }
}
