//! Provably non-zero / non-null value analysis for `InstCombinePass`.
//!
//! Handles coinductive `Phi` cycles (e.g. `slice::Iter` pointer induction
//! variables whose preheader is `NON_NULL` and backedge steps remain `NON_NULL`)
//! while preserving strict soundness for nullable pointers, arbitrary
//! `PtrOffset` without `NON_NULL`, and weak external globals.

use wz_ir::{
    ConstData, DataId, FuncId, Function, Inst, InstFlags, Linkage, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

#[inline]
fn defining_inst(func: &Function, v: ValueId) -> Option<Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

#[inline]
fn const_int_of(func: &Function, v: ValueId) -> Option<(u128, u8)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let bits = meta.ty.int_bits()?;
    match inst.op {
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Int(c)) => Some((*c, bits)),
            _ => None,
        },
        Opcode::ConstZero => Some((0, bits)),
        _ => None,
    }
}

#[inline]
fn sign_extend_bits(val: u128, bits: u8) -> i128 {
    if bits == 0 || bits >= 128 {
        val as i128
    } else {
        let shift = 128 - u32::from(bits);
        ((val << shift) as i128) >> shift
    }
}

/// Matches `v` as `x * c` (either direct `Mul` or strength-reduced shift-add/sub such as
/// `(x + (x << s)) << k` or `((x << s) - x) << k`). Returns `(x, has_nuw)`.
fn match_mul_by_const(func: &Function, v: ValueId, target_c: u128, bits: u8) -> Option<(ValueId, bool)> {
    let def = defining_inst(func, v)?;
    let ops = func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let nuw = def.flags.contains(InstFlags::NUW);
    match def.op {
        Opcode::Mul => {
            if const_int_of(func, b).is_some_and(|(c, _)| c == target_c) {
                Some((a, nuw))
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == target_c) {
                Some((b, nuw))
            } else {
                None
            }
        }
        Opcode::Shl => {
            let (k, _) = const_int_of(func, b)?;
            if k == 0 || k >= u128::from(bits) || (target_c & ((1u128 << k) - 1)) != 0 {
                return None;
            }
            let inner_c = target_c >> k;
            if inner_c == 1 {
                return Some((a, nuw));
            }
            let (x, inner_nuw) = match_mul_by_const(func, a, inner_c, bits)?;
            Some((x, nuw && inner_nuw))
        }
        Opcode::Add if target_c >= 3 => {
            let check = |cand_x: ValueId, cand_shl: ValueId| -> Option<(ValueId, bool)> {
                let sdef = defining_inst(func, cand_shl)?;
                if sdef.op != Opcode::Shl {
                    return None;
                }
                let sops = func.inst_raw_operands(&sdef);
                if sops.len() < 2 || ValueId::new(sops[0]) != cand_x {
                    return None;
                }
                let (s, _) = const_int_of(func, ValueId::new(sops[1]))?;
                if s >= 1 && s < u128::from(bits) && 1u128.checked_add(1u128 << s) == Some(target_c)
                {
                    Some((cand_x, nuw && sdef.flags.contains(InstFlags::NUW)))
                } else {
                    None
                }
            };
            check(a, b).or_else(|| check(b, a))
        }
        Opcode::Sub if target_c >= 3 => {
            let sdef = defining_inst(func, a)?;
            if sdef.op != Opcode::Shl {
                return None;
            }
            let sops = func.inst_raw_operands(&sdef);
            if sops.len() < 2 || ValueId::new(sops[0]) != b {
                return None;
            }
            let (s, _) = const_int_of(func, ValueId::new(sops[1]))?;
            if s >= 2 && s < u128::from(bits) && ((1u128 << s) - 1) == target_c {
                Some((b, nuw && sdef.flags.contains(InstFlags::NUW)))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Folds `UDiv.exact(x * C, C)` for any constant `C = 2^t * odd >= 2` (`bits <= 64`):
/// because `EXACT` guarantees `q * C == (x * C) mod 2^W` with `0 <= q < 2^(W - t)` and
/// `gcd(odd, 2^(W - t)) == 1`, we have `q == x mod 2^(W - t)` unconditionally!
/// Returns `Some((x, None))` when `q == x` directly (`t == 0`, `NUW`, or `value_ranges` proves
/// `x <= keep_mask`), else `Some((x, Some(keep_mask)))` for `And(x, keep_mask)`.
pub(super) fn fold_exact_udiv_mul(
    func: &Function,
    udiv_flags: InstFlags,
    lhs: ValueId,
    divisor: u128,
    bits: u8,
) -> Option<(ValueId, Option<u128>)> {
    if !udiv_flags.contains(InstFlags::EXACT)
        || bits == 0
        || bits > 64
        || divisor < 2
        || divisor.is_power_of_two()
    {
        return None;
    }
    let full_mask = if bits == 64 {
        u128::from(u64::MAX)
    } else {
        (1u128 << bits) - 1
    };
    if divisor > full_mask {
        return None;
    }
    let (x, mul_nuw) = match_mul_by_const(func, lhs, divisor, bits)?;
    let tz = divisor.trailing_zeros();
    if tz == 0 || mul_nuw {
        return Some((x, None));
    }
    let keep_bits = u32::from(bits).checked_sub(tz)?;
    if keep_bits == 0 {
        return None;
    }
    let keep_mask = (1u128 << keep_bits) - 1;
    if func
        .value_range(x)
        .is_some_and(|r| r.hi <= keep_mask)
    {
        return Some((x, None));
    }
    Some((x, Some(keep_mask)))
}

/// Returns a bitmask of provably zero low address bits for pointer `v` derived from
/// aligned stack slots (`AddrOfSlot` + constant `PtrOffset` / `Bitcast`).
pub(super) fn ptr_known_zero_low_bits(func: &Function, mut v: ValueId) -> u128 {
    let mut off_tz_mask = u128::MAX;
    for _ in 0..8 {
        let Some(def) = defining_inst(func, v) else {
            return 0;
        };
        let ops = func.inst_raw_operands(&def);
        match def.op {
            Opcode::AddrOfSlot if !ops.is_empty() => {
                let Some(slot) = func.slots.get(ops[0] as usize) else {
                    return 0;
                };
                if slot.align > 1 && slot.align.is_power_of_two() {
                    return (u128::from(slot.align) - 1) & off_tz_mask;
                }
                return 0;
            }
            Opcode::Bitcast if !ops.is_empty() => {
                v = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let Some((c, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    return 0;
                };
                if c != 0 {
                    let tz = c.trailing_zeros().min(63);
                    off_tz_mask &= (1u128 << tz) - 1;
                    if off_tz_mask == 0 {
                        return 0;
                    }
                }
                v = ValueId::new(ops[0]);
            }
            _ => return 0,
        }
    }
    0
}

/// Returns `true` if `v` is provably non-zero (for integer or pointer values),
/// handling coinductive `Phi` cycles without heap allocation.
pub(super) fn is_definitely_non_zero(
    func: &Function,
    module: Option<&Module>,
    v: ValueId,
    ptr_bits: u8,
    depth: u8,
) -> bool {
    let mut visiting = [ValueId::INVALID; 8];
    let mut visiting_len = 0usize;
    let mut found_base = false;
    is_definitely_non_zero_rec(
        func,
        module,
        v,
        ptr_bits,
        depth,
        &mut visiting,
        &mut visiting_len,
        &mut found_base,
    ) && found_base
}

#[allow(clippy::too_many_arguments)]
fn is_definitely_non_zero_rec(
    func: &Function,
    module: Option<&Module>,
    v: ValueId,
    ptr_bits: u8,
    depth: u8,
    visiting: &mut [ValueId; 8],
    visiting_len: &mut usize,
    found_base: &mut bool,
) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.ty == TypeId::PTR && meta.flags.contains(ValueFlags::NON_NULL) {
        *found_base = true;
        return true;
    }
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(def) = defining_inst(func, v) else {
        return false;
    };
    match def.op {
        Opcode::ConstInt => {
            if const_int_of(func, v).is_some_and(|(c, _)| c != 0) {
                *found_base = true;
                true
            } else {
                false
            }
        }
        Opcode::AddrOfSlot => {
            *found_base = true;
            true
        }
        Opcode::PtrToInt => {
            if meta.ty.int_bits().is_none_or(|w| w < ptr_bits) {
                return false;
            }
            let ops = func.inst_raw_operands(&def);
            ops.first().is_some_and(|&p| {
                is_definitely_non_zero_rec(
                    func,
                    module,
                    ValueId::new(p),
                    ptr_bits,
                    depth - 1,
                    visiting,
                    visiting_len,
                    found_base,
                )
            })
        }
        Opcode::Bitcast => {
            let ops = func.inst_raw_operands(&def);
            let Some(&raw_src) = ops.first() else {
                return false;
            };
            let src = ValueId::new(raw_src);
            if func.value_type(src) != Some(TypeId::PTR) {
                return false;
            }
            if meta.ty != TypeId::PTR && meta.ty.int_bits().is_none_or(|w| w < ptr_bits) {
                return false;
            }
            is_definitely_non_zero_rec(
                func,
                module,
                src,
                ptr_bits,
                depth - 1,
                visiting,
                visiting_len,
                found_base,
            )
        }
        Opcode::PtrOffset => {
            // Only prove non-null when rooted at a local stack slot with a constant byte
            // offset strictly within `[0, slot.size)` (never assume an arbitrary
            // `PtrOffset(nonnull_param, off)` without `ValueFlags::NON_NULL` cannot wrap).
            let ops = func.inst_raw_operands(&def);
            if ops.len() < 2 {
                return false;
            }
            let Some(base_def) = defining_inst(func, ValueId::new(ops[0])) else {
                return false;
            };
            if base_def.op != Opcode::AddrOfSlot {
                return false;
            }
            let Some(&slot_raw) = func.inst_raw_operands(&base_def).first() else {
                return false;
            };
            let Some(slot) = func.slots.get(slot_raw as usize) else {
                return false;
            };
            let Some((off_bits, off_w)) = const_int_of(func, ValueId::new(ops[1])) else {
                return false;
            };
            let off_s = sign_extend_bits(off_bits, off_w);
            if off_s >= 0 && off_s < i128::from(slot.size) {
                *found_base = true;
                true
            } else {
                false
            }
        }
        Opcode::AddrOfGlobal => {
            // Weak external symbols (`extern_weak` / `Linkage::Weak*` / `LinkOnce*`) can resolve
            // to NULL at link/load time, so only treat defined symbols or strong non-weak externs
            // as provably non-null.
            let Some(m) = module else {
                return false;
            };
            let Some(&raw) = func.inst_raw_operands(&def).first() else {
                return false;
            };
            let ok = if def.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                let fid = FuncId::new(raw);
                m.defined_func(fid).is_some()
                    || m.extern_func(fid).is_some_and(|e| {
                        matches!(
                            e.linkage,
                            Linkage::External | Linkage::Internal | Linkage::Private
                        )
                    })
            } else {
                let did = DataId::new(raw);
                m.data_objects.get(did.index()).is_some_and(|d| {
                    !d.bytes.is_empty()
                        || matches!(
                            d.linkage,
                            Linkage::External | Linkage::Internal | Linkage::Private
                        )
                })
            };
            if ok {
                *found_base = true;
            }
            ok
        }
        Opcode::Select => {
            let ops = func.inst_raw_operands(&def);
            if ops.len() < 3 {
                return false;
            }
            is_definitely_non_zero_rec(
                func,
                module,
                ValueId::new(ops[1]),
                ptr_bits,
                depth - 1,
                visiting,
                visiting_len,
                found_base,
            ) && is_definitely_non_zero_rec(
                func,
                module,
                ValueId::new(ops[2]),
                ptr_bits,
                depth - 1,
                visiting,
                visiting_len,
                found_base,
            )
        }
        Opcode::Phi => {
            if visiting[..*visiting_len].contains(&v) {
                return true;
            }
            if *visiting_len >= visiting.len() {
                return false;
            }
            let saved_len = *visiting_len;
            visiting[saved_len] = v;
            *visiting_len = saved_len + 1;
            let mut has_incoming = false;
            let mut all_nz = true;
            func.for_each_phi_incoming(&def, |_, inc_v| {
                if !all_nz {
                    return;
                }
                has_incoming = true;
                if inc_v == v || visiting[..*visiting_len].contains(&inc_v) {
                    return;
                }
                if !is_definitely_non_zero_rec(
                    func,
                    module,
                    inc_v,
                    ptr_bits,
                    depth - 1,
                    visiting,
                    visiting_len,
                    found_base,
                ) {
                    all_nz = false;
                }
            });
            *visiting_len = saved_len;
            has_incoming && all_nz
        }
        _ => false,
    }
}

/// Folds non-volatile `Load(PTR)` from a non-interposable immutable `.rodata` slot with an
/// exact `AbsPtr` relocation to another data object into `AddrOfGlobal` (+ `PtrOffset`),
/// marking non-weak targets `NONNULL` so subsequent null checks and constant byte loads fold.
pub(super) fn fold_rodata_ptr_loads(func: &mut Function, module: &Module) -> bool {
    let mut has_data_global = false;
    let mut ptr_loads = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = wz_ir::BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfGlobal && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                has_data_global = true;
            } else if inst.op == Opcode::Load
                && !inst.flags.contains(InstFlags::VOLATILE)
                && inst.result.is_valid()
                && func.value_type(inst.result) == Some(TypeId::PTR)
            {
                ptr_loads.push(iid);
            }
        }
    }
    if !has_data_global || ptr_loads.is_empty() {
        return false;
    }
    let mut changed = false;
    for iid in ptr_loads {
        let inst = func.insts[iid.index()];
        let Some(&raw_ptr) = func.inst_raw_operands(&inst).first() else {
            continue;
        };
        let Some((target_id, addend)) =
            crate::passes::util::resolve_rodata_ptr_reloc(func, module, ValueId::new(raw_ptr))
        else {
            continue;
        };
        let nonnull = module.data_object(target_id).is_some_and(|d| {
            !matches!(d.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
        });
        let res = inst.result;
        if addend == 0 {
            let (os, ol) = func.push_operands(&[target_id.raw()]);
            let slot = &mut func.insts[iid.index()];
            slot.op = Opcode::AddrOfGlobal;
            slot.flags = InstFlags::NONE;
            slot.ops_start = os;
            slot.ops_len = ol;
            slot.aux = 0;
            if nonnull {
                func.values[res.index()].flags =
                    func.values[res.index()].flags.union(ValueFlags::NON_NULL);
            }
            changed = true;
        } else {
            let add_u = u128::from(addend as u64);
            let gflags = if nonnull { ValueFlags::NON_NULL } else { ValueFlags::NONE };
            let gv = func.alloc_value(0, TypeId::PTR, gflags);
            let (gos, gol) = func.push_operands(&[target_id.raw()]);
            let giid = func.insert_inst_before(
                iid,
                Inst {
                    op: Opcode::AddrOfGlobal,
                    flags: InstFlags::NONE,
                    result: gv,
                    ops_start: gos,
                    ops_len: gol,
                    aux: 0,
                },
            );
            func.values[gv.index()].def = giid.raw();
            let cv = crate::passes::util::insert_const_int_before(func, iid, TypeId::I64, add_u);
            let (pos, pol) = func.push_operands(&[gv.raw(), cv.raw()]);
            let slot = &mut func.insts[iid.index()];
            slot.op = Opcode::PtrOffset;
            slot.flags = InstFlags::NONE;
            slot.ops_start = pos;
            slot.ops_len = pol;
            slot.aux = 0;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::const_int_of;
    use wz_ir::{
        BlockId, CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, ValueFlags,
        ValueId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::InstCombinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn folds_direct_nonnull_phi_null_check_and_keeps_nullable_phi() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "iter_nonnull_phi",
            vec![TypeId::I1, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let cond = fb.param(0);
            let p1 = fb.param(1);
            let p2 = fb.param(2);
            let b0 = fb.create_block();
            let b_loop = fb.create_block();
            let b_exit = fb.create_block();
            fb.switch_to_block(b0);
            fb.jump(b_loop);

            fb.switch_to_block(b_loop);
            let (phi_a_inst, phi_a) = fb.phi(TypeId::PTR, &[]);
            let (phi_b_inst, phi_b) = fb.phi(TypeId::PTR, &[]);
            let null_p = fb.const_zero(TypeId::PTR);
            let is_null = fb.icmp(ICmpPred::Eq, phi_a, null_p);
            fb.branch(cond, b_loop, b_exit);

            fb.switch_to_block(b_exit);
            fb.ret(&[is_null]);

            // Wire mutual phi cycle: phi_a = phi(p1 [NON_NULL], phi_b), phi_b = phi(p2 [NON_NULL], phi_a).
            fb.add_phi_incoming(phi_a_inst, b0, p1);
            fb.add_phi_incoming(phi_a_inst, b_loop, phi_b);
            fb.add_phi_incoming(phi_b_inst, b0, p2);
            fb.add_phi_incoming(phi_b_inst, b_loop, phi_a);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().values[1].flags =
            ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);
        m.defined_func_mut(fid).unwrap().values[2].flags =
            ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(1))
                .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
            "direct ICmp(Eq, nonnull_phi, null) must fold to false"
        );
    }

    #[test]
    fn folds_aligned_slot_ptrtoint_low_bit_tag_check() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "fmt_args_tag_fold",
            vec![],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            let slot = fb.create_slot(32, 8);
            fb.switch_to_block(b0);
            let p = fb.addr_of_slot(slot);
            let pi = fb.cast(Opcode::PtrToInt, p, TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, pi, one);
            let is_tagged = fb.icmp(ICmpPred::Eq, bit, one);
            fb.ret(&[is_tagged]);
            fb.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let ret_inst = f.insts[f.blocks[0].last_inst.index()];
        let ret_val = ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
        assert_eq!(
            const_int_of(f, ret_val),
            Some((0, 1)),
            "aligned stack slot ptrtoint & 1 == 1 must fold to false"
        );
    }

    #[test]
    fn folds_exact_udiv_of_mul_const_and_preserves_modular_parity() {
        use wz_ir::{InterpConfig, InterpValue};
        use crate::fuzz::diff_check_module;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // 1. Even divisor 72 = 8 * 9 without range/NUW -> `x & ((1 << 61) - 1)` (no UDiv!).
        let f_wrap = mb.declare_function(
            "udiv_exact_mul72_wrap",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_wrap);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c72 = fb.const_int(TypeId::I64, 72);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, x, c72);
            let q = fb.binop(Opcode::UDiv, InstFlags::EXACT, prod, c72);
            fb.ret(&[q]);
            fb.finish();
        }
        // 2. Even divisor 72 with `value_ranges` `[0, isize::MAX / 72]` -> direct `x` (no UDiv, no And!).
        let f_bounded = mb.declare_function(
            "udiv_exact_mul72_bounded",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_bounded);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c72 = fb.const_int(TypeId::I64, 72);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, x, c72);
            let q = fb.binop(Opcode::UDiv, InstFlags::EXACT, prod, c72);
            fb.ret(&[q]);
            fb.finish();
        }
        // 3. Odd divisor 3 without NUW -> direct `x` unconditionally!
        let f_odd = mb.declare_function(
            "udiv_exact_mul3_odd",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_odd);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c3 = fb.const_int(TypeId::I64, 3);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, x, c3);
            let q = fb.binop(Opcode::UDiv, InstFlags::EXACT, prod, c3);
            fb.ret(&[q]);
            fb.finish();
        }
        let mut before = mb.finish();
        before
            .defined_func_mut(f_bounded)
            .unwrap()
            .set_value_range(ValueId::new(0), wz_ir::ValueRange::new(0, u128::from((i64::MAX as u64) / 72)));
        verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        for fid in [f_wrap, f_bounded, f_odd] {
            let f = after.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::UDiv),
                "UDiv.exact(x * C, C) must fold away in {}",
                f.name
            );
        }
        // Verify `f_bounded` and `f_odd` return param 0 directly (no And mask!).
        for fid in [f_bounded, f_odd] {
            let f = after.defined_func(fid).unwrap();
            let ret = f.insts[f.blocks[0].last_inst.index()];
            assert_eq!(ValueId::new(f.inst_raw_operands(&ret)[0]), ValueId::new(0));
        }

        // Verify exact semantic parity including wrapped exact multiples like `(1 << 61) + 5`.
        let wrap_vals: [u64; 5] = [0, 1, 42, (1u64 << 61) + 5, (3u64 << 61) + 12345];
        for &v in &wrap_vals {
            diff_check_module(
                &before,
                &after,
                f_wrap,
                &[InterpValue::i64(v as i64)],
                InterpConfig::default(),
            )
            .unwrap();
        }
        for &v in &[0u64, 1, 7, 1_000_000, (i64::MAX as u64) / 72] {
            diff_check_module(
                &before,
                &after,
                f_bounded,
                &[InterpValue::i64(v as i64)],
                InterpConfig::default(),
            )
            .unwrap();
            diff_check_module(
                &before,
                &after,
                f_odd,
                &[InterpValue::i64(v as i64)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
