//! Inline ASCII fast path for `core::str::converts::from_utf8` and defined
//! `core::str::validations::run_utf8_validation`.
//!
//! Almost all real-world HTTP headers, URLs, JSON/TOML/XML tokens, and log lines are pure ASCII.
//! Inlining a branch-light ASCII validator directly at hot call sites eliminates the out-of-line
//! `libcore` call and lets downstream SROA/DSE fold the `Result<&str, Utf8Error>` fast path:
//! - `len == 0`: immediate `Ok`
//! - `1 <= len <= 3`: loop-free 3-byte overlap (`b[0] | b[len >> 1] | b[len - 1]`)
//! - `4 <= len <= 7`: loop-free two overlapping `i32` loads (`0` and `len - 4`)
//! - `8 <= len <= 15`: loop-free two overlapping `i64` loads (`0` and `len - 8`)
//! - `len >= 16`: 32B/iter SIMD OR-accumulation (`v128_i8`) + optional 16B + overlapping `len - 16`
//!   load, tested once via `ICmp(Slt, acc, 0)` + `VecMovemask`.
//!
//! Any byte `>= 0x80` falls cleanly through to the original `Call`/`Invoke` for full UTF-8 validation.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, FunctionBuilder, ICmpPred, InstFlags, InstId, Module,
    Opcode, TypeId, ValueId,
};
use wz_target::{Arch, CallingConv};

use crate::analysis::{ColdTierMap, Tier};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, for_each_inst_value_use,
};
use crate::pipeline::FunctionAnalysisCache;

use super::{
    EvalOutcome, EvalVal, FastPathOkVals, FastPathResultKind, begin_fast_path_splice,
    eval_pure_callee, finish_fast_path_splice, is_legacy_hash_end, remap_moved_pgo,
    strip_opt_v0_disamb, strip_wzm_suffix,
};

const MAX_UTF8_SITES: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Utf8CalleeKind {
    FromUtf8,
    RunUtf8Validation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Utf8OkAbi {
    /// `core::str::converts::from_utf8(sret, ptr, len)` on 64-bit LE Rust:
    /// `Result<&str, Utf8Error>` is 24 bytes with direct tag `0u64` at `[sret+0]`,
    /// `ptr` at `[sret+8]`, and `len` at `[sret+16]`.
    FromUtf8Sret,
    /// Defined `run_utf8_validation` returning a single scalar `Ok(())` tag.
    Scalar { ty: TypeId, ok_val: u128 },
    /// Defined `run_utf8_validation` returning a 2-register pair `Ok(())`.
    Pair { tys: [TypeId; 2], ok_vals: [u128; 2] },
    /// Defined `run_utf8_validation` storing constant `Ok(())` fields into `sret`.
    SretConsts { stores: Vec<(u64, TypeId, u32, u128)> },
}

struct Utf8Site {
    bb: BlockId,
    iid: InstId,
    sret: Option<ValueId>,
    ptr: ValueId,
    len: ValueId,
    invoke_normal: Option<BlockId>,
    abi: Utf8OkAbi,
    extracts: Option<Vec<InstId>>,
}

fn classify_utf8_name(name: &str) -> Option<Utf8CalleeKind> {
    let clean = strip_wzm_suffix(name);
    match clean {
        "core::str::converts::from_utf8" => return Some(Utf8CalleeKind::FromUtf8),
        "core::str::validations::run_utf8_validation" => {
            return Some(Utf8CalleeKind::RunUtf8Validation);
        }
        _ => {}
    }
    let sym = if clean.starts_with("__") {
        &clean[1..]
    } else {
        clean
    };
    if let Some(rest) = sym.strip_prefix("_RNvNtNtC") {
        let path = strip_opt_v0_disamb(rest)?;
        return match path {
            "4core3str8converts9from_utf8" => Some(Utf8CalleeKind::FromUtf8),
            "4core3str11validations19run_utf8_validation" => {
                Some(Utf8CalleeKind::RunUtf8Validation)
            }
            _ => None,
        };
    }
    if let Some(tail) = sym.strip_prefix("_ZN4core3str8converts9from_utf817h") {
        return is_legacy_hash_end(tail).then_some(Utf8CalleeKind::FromUtf8);
    }
    if let Some(tail) = sym.strip_prefix("_ZN4core3str11validations19run_utf8_validation17h") {
        return is_legacy_hash_end(tail).then_some(Utf8CalleeKind::RunUtf8Validation);
    }
    None
}

pub(super) fn matches_callee(module: &Module, id: FuncId) -> bool {
    let Some(kind) = module.func_name(id).and_then(classify_utf8_name) else {
        return false;
    };
    let Some(sig) = module.func_signature(id) else {
        return false;
    };
    if sig.variadic || sig.calling_conv != CallingConv::Rust {
        return false;
    }
    match kind {
        Utf8CalleeKind::FromUtf8 => {
            sig.params == [TypeId::PTR, TypeId::PTR, TypeId::I64]
                && sig.returns.is_empty()
                && sig.sret_index() == Some(0)
        }
        Utf8CalleeKind::RunUtf8Validation => {
            module.defined_func(id).is_some()
                && ((sig.params == [TypeId::PTR, TypeId::I64]
                    && sig.sret_index().is_none()
                    && (1..=2).contains(&sig.returns.len()))
                    || (sig.params == [TypeId::PTR, TypeId::PTR, TypeId::I64]
                        && sig.returns.is_empty()
                        && matches!(sig.sret_index(), Some(0) | None)))
        }
    }
}

fn prove_run_utf8_ok_abi(callee: &Function) -> Option<Utf8OkAbi> {
    let sig = &callee.sig;
    let run_buf = |sret: bool, buf: &[u8]| {
        let mut ps = Vec::with_capacity(3);
        if sret {
            ps.push(EvalVal::SretPtr(0));
        }
        ps.push(EvalVal::BufPtr(0));
        ps.push(EvalVal::Int(buf.len() as u128, 64));
        eval_pure_callee(callee, &ps, buf)
    };
    let int_val = |v: EvalVal| match v {
        EvalVal::Int(x, _) => Some(x),
        _ => None,
    };
    if sig.params == [TypeId::PTR, TypeId::I64] && sig.sret_index().is_none() {
        let (o0, o1) = (run_buf(false, b"")?, run_buf(false, b"a")?);
        if !o0.sret_stores.is_empty() || !o1.sret_stores.is_empty() {
            return None;
        }
        return match sig.returns.as_slice() {
            [t0] if t0.is_int() && o0.returns.len() == 1 && o1.returns.len() == 1 => {
                let (v0, v1) = (int_val(o0.returns[0])?, int_val(o1.returns[0])?);
                (v0 == v1).then_some(Utf8OkAbi::Scalar {
                    ty: *t0,
                    ok_val: v0,
                })
            }
            [t0, t1]
                if t0.is_int()
                    && t1.is_int()
                    && o0.returns.len() == 2
                    && o1.returns.len() == 2 =>
            {
                let pair = |o: &EvalOutcome| Some((int_val(o.returns[0])?, int_val(o.returns[1])?));
                let ((a0, b0), (a1, b1)) = (pair(&o0)?, pair(&o1)?);
                (a0 == a1 && b0 == b1).then_some(Utf8OkAbi::Pair {
                    tys: [*t0, *t1],
                    ok_vals: [a0, b0],
                })
            }
            _ => None,
        };
    }
    if sig.params == [TypeId::PTR, TypeId::PTR, TypeId::I64]
        && sig.returns.is_empty()
        && matches!(sig.sret_index(), Some(0) | None)
    {
        let (o0, o1) = (run_buf(true, b"")?, run_buf(true, b"a")?);
        if o0.sret_stores.is_empty() || o0.sret_stores.len() != o1.sret_stores.len() {
            return None;
        }
        let mut stores = Vec::with_capacity(o0.sret_stores.len());
        for (s0, s1) in o0.sret_stores.iter().zip(&o1.sret_stores) {
            if s0.0 != s1.0 || s0.1 != s1.1 || s0.2 != s1.2 || !s0.1.is_int() {
                return None;
            }
            let (v0, v1) = (int_val(s0.3)?, int_val(s1.3)?);
            if v0 != v1 {
                return None;
            }
            stores.push((s0.0, s0.1, s0.2, v0));
        }
        return Some(Utf8OkAbi::SretConsts { stores });
    }
    None
}

fn resolve_utf8_abi(module: &Module, id: FuncId) -> Option<Utf8OkAbi> {
    if !matches_callee(module, id) {
        return None;
    }
    match module.func_name(id).and_then(classify_utf8_name)? {
        Utf8CalleeKind::FromUtf8 => Some(Utf8OkAbi::FromUtf8Sret),
        Utf8CalleeKind::RunUtf8Validation => prove_run_utf8_ok_abi(module.defined_func(id)?),
    }
}

fn collect_sites(func: &Function, module: &Module, cold_tiers: &ColdTierMap) -> Vec<Utf8Site> {
    let mut cache: FxHashMap<FuncId, Option<Utf8OkAbi>> = FxHashMap::default();
    let mut sites: Vec<Utf8Site> = Vec::new();
    let mut by_pair: FxHashMap<ValueId, usize> = FxHashMap::default();
    'blocks: for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if func.blocks[bi].cold || cold_tiers.tier(bb) == Tier::Cold {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                continue;
            }
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(callee_id) = cd.target else {
                continue;
            };
            if cd.funclet.is_some() {
                continue;
            }
            let Some(abi) = cache
                .entry(callee_id)
                .or_insert_with(|| resolve_utf8_abi(module, callee_id))
                .clone()
            else {
                continue;
            };
            let (invoke_normal, args) = match (inst.op, func.inst_raw_operands(&inst)) {
                (Opcode::Call, args) if func.inst_links[iid.index()].next.is_valid() => (None, args),
                (Opcode::Invoke, [n, u, args @ ..]) if n != u => (Some(BlockId::new(*n)), args),
                _ => continue,
            };
            let (sret, ptr, len) = match &abi {
                Utf8OkAbi::FromUtf8Sret | Utf8OkAbi::SretConsts { .. } => {
                    let &[s, p, l] = args else { continue };
                    if inst.result.is_valid() || func.value_type(ValueId::new(s)) != Some(TypeId::PTR)
                    {
                        continue;
                    }
                    (Some(ValueId::new(s)), ValueId::new(p), ValueId::new(l))
                }
                Utf8OkAbi::Scalar { ty, .. } => {
                    let &[p, l] = args else { continue };
                    if func.value_type(inst.result) != Some(*ty) {
                        continue;
                    }
                    (None, ValueId::new(p), ValueId::new(l))
                }
                Utf8OkAbi::Pair { tys, .. } => {
                    let &[p, l] = args else { continue };
                    if func.value_type(inst.result) != TypeId::pair(tys[0], tys[1]) {
                        continue;
                    }
                    (None, ValueId::new(p), ValueId::new(l))
                }
            };
            if func.value_type(ptr) != Some(TypeId::PTR) || func.value_type(len) != Some(TypeId::I64)
            {
                continue;
            }
            let is_pair = matches!(abi, Utf8OkAbi::Pair { .. });
            if is_pair {
                by_pair.insert(inst.result, sites.len());
            }
            sites.push(Utf8Site {
                bb,
                iid,
                sret,
                ptr,
                len,
                invoke_normal,
                abi,
                extracts: is_pair.then(Vec::new),
            });
            if sites.len() >= MAX_UTF8_SITES {
                break 'blocks;
            }
        }
    }
    if !by_pair.is_empty() {
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                for_each_inst_value_use(func, inst, |v| {
                    let Some(&idx) = by_pair.get(&v) else {
                        return;
                    };
                    let site = &mut sites[idx];
                    let Utf8OkAbi::Pair { tys, .. } = &site.abi else {
                        return;
                    };
                    if inst.op != Opcode::ExtractResult
                        || inst.aux > 1
                        || func.inst_raw_operands(inst) != [v.raw()]
                        || func.value_type(inst.result) != Some(tys[usize::from(inst.aux)])
                    {
                        site.extracts = None;
                    } else if let Some(ids) = &mut site.extracts {
                        ids.push(iid);
                    }
                });
            }
        }
    }
    sites
}

fn emit_ascii_fast_path(
    func: &mut Function,
    entry: BlockId,
    ptr: ValueId,
    len: ValueId,
    ok_bb: BlockId,
    fallback_bb: BlockId,
    _arch: Arch,
) {
    let (region, is_cold) = (func.blocks[entry.index()].region, func.blocks[entry.index()].cold);
    let mut b = FunctionBuilder::new(func);
    let mk = |b: &mut FunctionBuilder<'_>| {
        let bb = b.create_block();
        b.set_block_region(bb, region);
        b.set_block_cold(bb, is_cold);
        bb
    };
    let [
        bb_nonempty,
        bb_lt16,
        bb_8_15,
        bb_lt8,
        bb_4_7,
        bb_1_3,
        bb_vec_init,
        bb_vec32,
        bb_vec_tail,
        bb_vec16,
        bb_vec_last,
    ] = std::array::from_fn(|_| mk(&mut b));

    b.switch_to_block(entry);
    let c0 = b.const_int(TypeId::I64, 0);
    let is_empty = b.icmp(ICmpPred::Eq, len, c0);
    b.branch(is_empty, ok_bb, bb_nonempty);

    b.switch_to_block(bb_nonempty);
    let c16 = b.const_int(TypeId::I64, 16);
    let ge16 = b.icmp(ICmpPred::Uge, len, c16);
    b.branch(ge16, bb_vec_init, bb_lt16);

    b.switch_to_block(bb_lt16);
    let c8 = b.const_int(TypeId::I64, 8);
    let ge8 = b.icmp(ICmpPred::Uge, len, c8);
    b.branch(ge8, bb_8_15, bb_lt8);

    b.switch_to_block(bb_8_15);
    let w0 = b.load(ptr, TypeId::I64, 1);
    let off8 = b.sub(len, c8);
    let p_end8 = b.ptr_offset(ptr, off8);
    let w1 = b.load(p_end8, TypeId::I64, 1);
    let w01 = b.binop(Opcode::Or, InstFlags::NONE, w0, w1);
    let m64 = b.const_int(TypeId::I64, 0x8080_8080_8080_8080);
    let hi64 = b.binop(Opcode::And, InstFlags::NONE, w01, m64);
    let ok8 = b.icmp(ICmpPred::Eq, hi64, c0);
    b.branch(ok8, ok_bb, fallback_bb);

    b.switch_to_block(bb_lt8);
    let c4 = b.const_int(TypeId::I64, 4);
    let ge4 = b.icmp(ICmpPred::Uge, len, c4);
    b.branch(ge4, bb_4_7, bb_1_3);

    b.switch_to_block(bb_4_7);
    let q0 = b.load(ptr, TypeId::I32, 1);
    let off4 = b.sub(len, c4);
    let p_end4 = b.ptr_offset(ptr, off4);
    let q1 = b.load(p_end4, TypeId::I32, 1);
    let q01 = b.binop(Opcode::Or, InstFlags::NONE, q0, q1);
    let m32 = b.const_int(TypeId::I32, 0x8080_8080);
    let z32 = b.const_int(TypeId::I32, 0);
    let hi32 = b.binop(Opcode::And, InstFlags::NONE, q01, m32);
    let ok4 = b.icmp(ICmpPred::Eq, hi32, z32);
    b.branch(ok4, ok_bb, fallback_bb);

    b.switch_to_block(bb_1_3);
    let c1 = b.const_int(TypeId::I64, 1);
    let b0 = b.load(ptr, TypeId::I8, 1);
    let mid_off = b.binop(Opcode::LShr, InstFlags::NONE, len, c1);
    let p_mid = b.ptr_offset(ptr, mid_off);
    let b1 = b.load(p_mid, TypeId::I8, 1);
    let last_off = b.sub(len, c1);
    let p_last = b.ptr_offset(ptr, last_off);
    let b2 = b.load(p_last, TypeId::I8, 1);
    let b01 = b.binop(Opcode::Or, InstFlags::NONE, b0, b1);
    let ball = b.binop(Opcode::Or, InstFlags::NONE, b01, b2);
    let m8 = b.const_int(TypeId::I8, 0x80);
    let z8 = b.const_int(TypeId::I8, 0);
    let hi8 = b.binop(Opcode::And, InstFlags::NONE, ball, m8);
    let ok1 = b.icmp(ICmpPred::Eq, hi8, z8);
    b.branch(ok1, ok_bb, fallback_bb);

    b.switch_to_block(bb_vec_init);
    let v_zero = b.const_zero(TypeId::V128_I8);
    let c32 = b.const_int(TypeId::I64, 32);
    let has32 = b.icmp(ICmpPred::Uge, len, c32);
    b.branch(has32, bb_vec32, bb_vec_tail);

    b.switch_to_block(bb_vec32);
    let (p_phi, p_cur) = b.phi(TypeId::PTR, &[(bb_vec_init, ptr)]);
    let (rem_phi, rem_cur) = b.phi(TypeId::I64, &[(bb_vec_init, len)]);
    let (acc_phi, acc_cur) = b.phi(TypeId::V128_I8, &[(bb_vec_init, v_zero)]);
    let v0 = b.load(p_cur, TypeId::V128_I8, 1);
    let p_cur16 = b.ptr_offset(p_cur, c16);
    let v1 = b.load(p_cur16, TypeId::V128_I8, 1);
    let v01 = b.binop(Opcode::Or, InstFlags::NONE, v0, v1);
    let acc_next = b.binop(Opcode::Or, InstFlags::NONE, acc_cur, v01);
    let p_next = b.ptr_offset(p_cur, c32);
    let rem_next = b.sub(rem_cur, c32);
    b.add_phi_incoming(p_phi, bb_vec32, p_next);
    b.add_phi_incoming(rem_phi, bb_vec32, rem_next);
    b.add_phi_incoming(acc_phi, bb_vec32, acc_next);
    let more32 = b.icmp(ICmpPred::Uge, rem_next, c32);
    b.branch(more32, bb_vec32, bb_vec_tail);

    b.switch_to_block(bb_vec_tail);
    let (_, p_t) = b.phi(TypeId::PTR, &[(bb_vec_init, ptr), (bb_vec32, p_next)]);
    let (_, rem_t) = b.phi(TypeId::I64, &[(bb_vec_init, len), (bb_vec32, rem_next)]);
    let (_, acc_t) = b.phi(
        TypeId::V128_I8,
        &[(bb_vec_init, v_zero), (bb_vec32, acc_next)],
    );
    let has16 = b.icmp(ICmpPred::Uge, rem_t, c16);
    b.branch(has16, bb_vec16, bb_vec_last);

    b.switch_to_block(bb_vec16);
    let v16 = b.load(p_t, TypeId::V128_I8, 1);
    let acc16 = b.binop(Opcode::Or, InstFlags::NONE, acc_t, v16);
    b.jump(bb_vec_last);

    b.switch_to_block(bb_vec_last);
    let (_, acc_pre) = b.phi(
        TypeId::V128_I8,
        &[(bb_vec_tail, acc_t), (bb_vec16, acc16)],
    );
    let off16 = b.sub(len, c16);
    let p_last16 = b.ptr_offset(ptr, off16);
    let v_last = b.load(p_last16, TypeId::V128_I8, 1);
    let acc_all = b.binop(Opcode::Or, InstFlags::NONE, acc_pre, v_last);
    let neg = b.icmp(ICmpPred::Slt, acc_all, v_zero);
    let mask = b.vec_movemask(neg, TypeId::I16);
    let z16 = b.const_int(TypeId::I16, 0);
    let is_ascii = b.icmp(ICmpPred::Eq, mask, z16);
    b.branch(is_ascii, ok_bb, fallback_bb);
}

pub(super) fn run(
    func: &mut Function,
    module: &Module,
    arch: Arch,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let cold_tiers = analyses.cold_tiers(func, Some(module));
    let sites = collect_sites(func, module, cold_tiers);
    if sites.is_empty() {
        return false;
    }

    let mut changed = false;
    let mut moved: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead: Vec<InstId> = Vec::new();

    for site in sites.into_iter().rev() {
        if matches!(site.abi, Utf8OkAbi::Pair { .. }) && site.extracts.is_none() {
            continue;
        }
        let kind = match &site.abi {
            Utf8OkAbi::FromUtf8Sret | Utf8OkAbi::SretConsts { .. } => FastPathResultKind::Void,
            Utf8OkAbi::Scalar { ty, .. } => FastPathResultKind::Scalar(*ty),
            Utf8OkAbi::Pair { tys, .. } => FastPathResultKind::Pair(*tys),
        };
        let sp = begin_fast_path_splice(
            func,
            site.bb,
            site.iid,
            site.invoke_normal,
            kind,
            &mut moved,
        );
        emit_ascii_fast_path(
            func,
            site.bb,
            site.ptr,
            site.len,
            sp.ok_bb,
            sp.fallback_bb,
            arch,
        );
        let ok_vals = {
            let mut b = FunctionBuilder::new(func);
            b.switch_to_block(sp.ok_bb);
            let out = match &site.abi {
                Utf8OkAbi::FromUtf8Sret => {
                    let sret = site.sret.unwrap();
                    let z64 = b.const_int(TypeId::I64, 0);
                    let c8 = b.const_int(TypeId::I64, 8);
                    let c16 = b.const_int(TypeId::I64, 16);
                    b.store(sret, z64, 8);
                    let p8 = b.ptr_offset(sret, c8);
                    b.store(p8, site.ptr, 8);
                    let p16 = b.ptr_offset(sret, c16);
                    b.store(p16, site.len, 8);
                    FastPathOkVals::Void
                }
                Utf8OkAbi::Scalar { ty, ok_val } => {
                    FastPathOkVals::Scalar(b.const_int(*ty, *ok_val))
                }
                Utf8OkAbi::Pair { tys, ok_vals } => FastPathOkVals::Pair([
                    b.const_int(tys[0], ok_vals[0]),
                    b.const_int(tys[1], ok_vals[1]),
                ]),
                Utf8OkAbi::SretConsts { stores } => {
                    let sret = site.sret.unwrap();
                    for &(off, ty, align, val) in stores {
                        let dst = if off == 0 {
                            sret
                        } else {
                            let off_v = b.const_int(TypeId::I64, u128::from(off));
                            b.ptr_offset(sret, off_v)
                        };
                        let cv = b.const_int(ty, val);
                        b.store(dst, cv, align);
                    }
                    FastPathOkVals::Void
                }
            };
            b.jump(sp.merge_bb);
            out
        };
        finish_fast_path_splice(
            func,
            &sp,
            ok_vals,
            site.extracts,
            &mut replacements,
            &mut dead,
        );
        changed = true;
    }

    if changed {
        batch_replace_uses(func, &replacements);
        batch_unlink_insts_clean(func, &dead);
        remap_moved_pgo(func, &moved);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::MemcmpInlinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        ExternAction, ICmpPred, InterpConfig, InterpError, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, ParamAttrs, ShadowMemory, Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    fn host_utf8_status(
        mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let InterpValue::Ptr(ptr) = args[0] else {
            panic!("ptr");
        };
        let len = args[1].as_u64().unwrap() as usize;
        let bytes = if len == 0 {
            Vec::new()
        } else {
            let all = mem.read_alloc_bytes(ptr.alloc.unwrap()).unwrap();
            all[ptr.offset as usize..ptr.offset as usize + len].to_vec()
        };
        match std::str::from_utf8(&bytes) {
            Ok(_) => Ok(ExternAction::Return(vec![
                InterpValue::i64(0),
                InterpValue::i64(len as i64),
            ])),
            Err(e) => Ok(ExternAction::Return(vec![
                InterpValue::i64(1),
                InterpValue::i64(e.valid_up_to() as i64),
            ])),
        }
    }

    #[test]
    fn from_utf8_ascii_fast_path_matches_std_across_lengths_and_non_ascii_positions() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let status_fn = mb.declare_extern(
            "host_utf8_status",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64, TypeId::I64],
                CallingConv::Rust,
            ),
        );
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        )
        .with_param_attrs(vec![
            ParamAttrs::SRET,
            ParamAttrs::PLAIN,
            ParamAttrs::PLAIN,
        ]);
        let from_utf8_fn = mb.declare_function_sig("core::str::converts::from_utf8", sig);
        {
            let mut b = mb.build_function(from_utf8_fn);
            let bb = b.create_block();
            let ok_bb = b.create_block();
            let err_bb = b.create_block();
            b.switch_to_block(bb);
            let (sret, ptr, len) = (b.param(0), b.param(1), b.param(2));
            let pair = b
                .call(
                    status_fn,
                    &[ptr, len],
                    TypeId::pair(TypeId::I64, TypeId::I64).unwrap(),
                    None,
                    None,
                )
                .unwrap();
            let tag = b.extract_result(pair, 0);
            let aux = b.extract_result(pair, 1);
            let z = b.const_int(TypeId::I64, 0);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            b.store(sret, tag, 8);
            let is_ok = b.icmp(ICmpPred::Eq, tag, z);
            b.branch(is_ok, ok_bb, err_bb);

            b.switch_to_block(ok_bb);
            let p8 = b.ptr_offset(sret, c8);
            b.store(p8, ptr, 8);
            let p16 = b.ptr_offset(sret, c16);
            b.store(p16, len, 8);
            b.ret(&[]);

            b.switch_to_block(err_bb);
            let e8 = b.ptr_offset(sret, c8);
            b.store(e8, aux, 8);
            let e16 = b.ptr_offset(sret, c16);
            b.store(e16, z, 8);
            b.ret(&[]);
            b.finish();
        }

        let f_id = mb.declare_function(
            "check_utf8_len",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let bb = b.create_block();
            let ok_bb = b.create_block();
            let err_bb = b.create_block();
            b.switch_to_block(bb);
            let (p, n) = (b.param(0), b.param(1));
            let slot = b.create_slot(24, 8);
            let sret = b.addr_of_slot(slot);
            b.call(from_utf8_fn, &[sret, p, n], TypeId::VOID, None, None);
            let tag = b.load(sret, TypeId::I64, 8);
            let z = b.const_int(TypeId::I64, 0);
            let is_ok = b.icmp(ICmpPred::Eq, tag, z);
            b.branch(is_ok, ok_bb, err_bb);

            b.switch_to_block(ok_bb);
            let c16 = b.const_int(TypeId::I64, 16);
            let p_len = b.ptr_offset(sret, c16);
            let out_len = b.load(p_len, TypeId::I64, 8);
            b.ret(&[out_len]);

            b.switch_to_block(err_bb);
            let c8 = b.const_int(TypeId::I64, 8);
            let p_vu = b.ptr_offset(sret, c8);
            let vu = b.load(p_vu, TypeId::I64, 8);
            let bias = b.const_int(TypeId::I64, 10_000);
            let err_code = b.add(bias, vu);
            b.ret(&[err_code]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(MemcmpInlinePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        assert!(
            opt.defined_func(f_id)
                .unwrap()
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecMovemask),
            "expected NEON VecMovemask in utf8 ASCII fast path"
        );

        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 79] {
            let mut cases: Vec<Vec<u8>> = vec![vec![b'a'; len]];
            if len > 0 {
                for pos in [0, len / 2, len - 1] {
                    let mut invalid = vec![b'a'; len];
                    invalid[pos] = 0xFF;
                    cases.push(invalid);
                    if pos + 2 <= len {
                        let mut valid_utf8 = vec![b'a'; len];
                        valid_utf8[pos] = 0xC3;
                        valid_utf8[pos + 1] = 0xA9; // 'é'
                        cases.push(valid_utf8);
                    }
                }
            }
            for buf in cases {
                let pad = if buf.is_empty() { vec![0u8] } else { buf.clone() };
                let mut vr = Interpreter::new(&orig, InterpConfig::default());
                let mut vo = Interpreter::new(&opt, InterpConfig::default());
                vr.register_extern("host_utf8_status", host_utf8_status);
                vo.register_extern("host_utf8_status", host_utf8_status);
                let pr = vr.memory_mut().alloc_external(&pad, 1, false);
                let po = vo.memory_mut().alloc_external(&pad, 1, false);
                let ar = [InterpValue::Ptr(pr), InterpValue::i64(buf.len() as i64)];
                let ao = [InterpValue::Ptr(po), InterpValue::i64(buf.len() as i64)];
                let InterpStatus::Returned(rr) = vr.run(f_id, &ar).unwrap().status else {
                    panic!("ref");
                };
                let InterpStatus::Returned(ro) = vo.run(f_id, &ao).unwrap().status else {
                    panic!("opt");
                };
                assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "len={len} buf={buf:?}");
            }
        }
    }
}
