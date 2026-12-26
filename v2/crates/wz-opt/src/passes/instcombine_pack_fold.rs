//! Packed-integer shift and truncation folds for `InstCombinePass`.
//!
//! Eliminates redundant high/low half packing/unpacking sequences emitted when
//! Rust lowers `(i32, i32)` / `[i32; 2]` scalar pairs into a single `i64`:
//! - `LShr(x, C) -> 0` (and `AShr`/`Shl`) whenever all surviving bits are known constant
//!   (in particular `LShr(ZExt(lo: i32 -> i64), 32) -> 0`),
//! - `LShr(Or|Xor(l, r), C) -> LShr(other, C)` when one operand has all bits `>= C` known zero,
//! - `LShr(And(x, M), C) -> LShr(x, C)` when `M` preserves all bits `>= C`,
//! - `LShr((v << k) +| low, k) -> v` (or `v & (mask >> k)`),
//! - `Trunc(x -> T_dst) -> ConstInt` when all low `dst_w` bits are known constant,
//! - `Trunc(Or|Xor|Add|Sub(a, b) -> T_dst) -> Trunc(a -> T_dst)` when `b`'s low `dst_w` bits
//!   are all known zero (folding `Trunc(ZExt(lo) | (hi << 32)) -> lo`), and
//! - `Trunc(And(a, b) -> T_dst) -> Trunc(a -> T_dst)` when `b`'s low `dst_w` bits are all one.

use wz_ir::{Function, InstFlags, Opcode, TypeId, ValueId};

use super::{Action, LazyKnownBits, defining_inst};
use crate::passes::util::{const_int_of, mask_bits};

/// Folds constant-amount `Shl`/`LShr`/`AShr` (`0 < sh < bits`) using `KnownBits`
/// and packed-integer shift patterns.
pub(super) fn try_fold_shift_pack(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    op: Opcode,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    sh: u32,
) -> Option<Action> {
    if sh == 0 || sh >= u32::from(bits) {
        return None;
    }
    let mask = mask_bits(u128::MAX, bits);
    let low_sh_mask = (1u128 << sh) - 1;
    let hi_mask = mask & !low_sh_mask;

    match op {
        Opcode::LShr => {
            // Fast path + general KnownBits: if all bits >= `sh` of `a` are known 0,
            // `LShr(a, sh)` is identically 0 (covers `LShr(ZExt(x: T_src -> T_dst), C)` for `C >= T_src`).
            let (az, _) = kb.get(func, a, mask);
            if (az & hi_mask) == hi_mask {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            // Shift-pack collapse: `(((v << sh) +| c) >>u sh) -> v & (mask >> sh)` (or `v`).
            if let Some(act) = try_fold_lshr_shl_pack(func, kb, res_ty, bits, a, sh, mask, hi_mask)
            {
                return Some(act);
            }
            // Strip irrelevant low-bit operands beneath `LShr(_, sh)`:
            // - `LShr(Or|Xor(l, r), sh) -> LShr(l, sh)` when all bits >= `sh` of `r` are known 0.
            // - `LShr(And(x, M), sh) -> LShr(x, sh)` when `M` keeps all bits >= `sh`.
            if let Some(def) = defining_inst(func, a) {
                let dops = func.inst_raw_operands(&def);
                if dops.len() >= 2 {
                    let (l, r) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
                    match def.op {
                        Opcode::Or | Opcode::Xor => {
                            let (rz, _) = kb.get(func, r, mask);
                            if (rz & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: l,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                            let (lz, _) = kb.get(func, l, mask);
                            if (lz & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: r,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                        }
                        Opcode::And => {
                            let (_, ro) = kb.get(func, r, mask);
                            if (ro & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: l,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                            let (_, lo) = kb.get(func, l, mask);
                            if (lo & hi_mask) == hi_mask {
                                return Some(Action::RewriteBinary {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    lhs: r,
                                    rhs_const: u128::from(sh),
                                    ty: res_ty,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            None
        }
        Opcode::AShr => {
            // Since `sh < bits`, `hi_mask` includes the sign bit `bits - 1`.
            let (az, ao) = kb.get(func, a, mask);
            if (az & hi_mask) == hi_mask {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            if (ao & hi_mask) == hi_mask {
                return Some(Action::ReplaceWithConst(res_ty, mask));
            }
            None
        }
        Opcode::Shl => {
            let lo_mask = mask >> sh;
            let (az, _) = kb.get(func, a, mask);
            if (az & lo_mask) == lo_mask {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            None
        }
        _ => None,
    }
}

/// Collapses `(((v << k) +| c) >>u k)` (and `(v << k) >>u k`) to `v & (mask >> k)` (or `v` when
/// its upper `k` bits are already known zero) whenever `0 <= c < (1 << k)` cannot carry into bit `k`.
#[allow(clippy::too_many_arguments)]
fn try_fold_lshr_shl_pack(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    res_ty: TypeId,
    _bits: u8,
    a: ValueId,
    k: u32,
    mask: u128,
    hi_mask: u128,
) -> Option<Action> {
    let rem_mask = mask >> k;

    let match_shl_k = |val: ValueId| -> Option<ValueId> {
        let sdef = defining_inst(func, val)?;
        if sdef.op != Opcode::Shl {
            return None;
        }
        let sops = func.inst_raw_operands(&sdef);
        if sops.len() < 2 {
            return None;
        }
        let (sk, _) = const_int_of(func, ValueId::new(sops[1]))?;
        (sk == u128::from(k)).then_some(ValueId::new(sops[0]))
    };

    let def = defining_inst(func, a)?;
    let v = match def.op {
        Opcode::Shl => match_shl_k(a)?,
        Opcode::Add | Opcode::Or | Opcode::Xor => {
            let dops = func.inst_raw_operands(&def);
            if dops.len() < 2 {
                return None;
            }
            let (l, r) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
            let (sh_cand, other) = if let Some(v) = match_shl_k(l) {
                (v, r)
            } else {
                (match_shl_k(r)?, l)
            };
            let fits_low_k = if let Some((c, _)) = const_int_of(func, other) {
                ((c & mask) & hi_mask) == 0
            } else {
                let (oz, _) = kb.get(func, other, mask);
                (oz & hi_mask) == hi_mask
            };
            if !fits_low_k {
                return None;
            }
            sh_cand
        }
        _ => return None,
    };

    let v_hi_mask = mask & !rem_mask;
    let (vz, _) = kb.get(func, v, mask);
    if v_hi_mask == 0 || (vz & v_hi_mask) == v_hi_mask {
        Some(Action::ReplaceWithValue(v))
    } else {
        Some(Action::RewriteBinary {
            op: Opcode::And,
            flags: InstFlags::NONE,
            lhs: v,
            rhs_const: rem_mask,
            ty: res_ty,
        })
    }
}

/// Immediately folds `Trunc(target -> res_ty)` through `ConstInt`/`ZExt`/`SExt`/`Trunc` when
/// possible so packed-int extraction collapses in a single round.
fn simplify_trunc_target(func: &Function, target: ValueId, res_ty: TypeId, dst_w: u8) -> Action {
    if let Some((c, _)) = const_int_of(func, target) {
        return Action::ReplaceWithConst(res_ty, mask_bits(c, dst_w));
    }
    if let Some(tdef) = defining_inst(func, target) {
        match tdef.op {
            Opcode::ZExt | Opcode::SExt => {
                if let Some(&inner_raw) = func.inst_raw_operands(&tdef).first() {
                    let inner = ValueId::new(inner_raw);
                    if let Some(inner_w) = func.value_type(inner).and_then(TypeId::int_bits) {
                        if inner_w == dst_w {
                            return Action::ReplaceWithValue(inner);
                        } else if dst_w < inner_w {
                            return Action::RewriteUnary {
                                op: Opcode::Trunc,
                                src: inner,
                            };
                        } else {
                            return Action::RewriteUnary {
                                op: tdef.op,
                                src: inner,
                            };
                        }
                    }
                }
            }
            Opcode::Trunc => {
                if let Some(&inner_raw) = func.inst_raw_operands(&tdef).first() {
                    return Action::RewriteUnary {
                        op: Opcode::Trunc,
                        src: ValueId::new(inner_raw),
                    };
                }
            }
            _ => {}
        }
    }
    Action::RewriteUnary {
        op: Opcode::Trunc,
        src: target,
    }
}

/// Folds `Trunc(src -> res_ty)` using `KnownBits` on the low `dst_w` bits:
/// - Constant-folds when all low `dst_w` bits are known,
/// - Strips zero-low-bit operands of `Or`/`Xor`/`Add`/`Sub`,
/// - Strips all-ones-low-bit operands of `And`.
pub(super) fn try_fold_trunc_pack(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    res_ty: TypeId,
    dst_w: u8,
    src: ValueId,
) -> Option<Action> {
    let dst_mask = mask_bits(u128::MAX, dst_w);
    let (sz, so) = kb.get(func, src, dst_mask);
    if ((sz | so) & dst_mask) == dst_mask {
        return Some(Action::ReplaceWithConst(res_ty, so & dst_mask));
    }

    let src_inst = defining_inst(func, src)?;
    let sops = func.inst_raw_operands(&src_inst);
    if sops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));

    match src_inst.op {
        Opcode::Or | Opcode::Xor | Opcode::Add => {
            let (bz, _) = kb.get(func, b, dst_mask);
            if (bz & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, a, res_ty, dst_w));
            }
            let (az, _) = kb.get(func, a, dst_mask);
            if (az & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, b, res_ty, dst_w));
            }
        }
        Opcode::Sub => {
            let (bz, _) = kb.get(func, b, dst_mask);
            if (bz & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, a, res_ty, dst_w));
            }
        }
        Opcode::And => {
            let (_, bo) = kb.get(func, b, dst_mask);
            if (bo & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, a, res_ty, dst_w));
            }
            let (_, ao) = kb.get(func, a, dst_mask);
            if (ao & dst_mask) == dst_mask {
                return Some(simplify_trunc_target(func, b, res_ty, dst_w));
            }
        }
        _ => {}
    }
    None
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, InstFlags, InterpConfig, InterpValue, Interpreter, ModuleBuilder, Opcode,
        TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use crate::passes::{DseAdcePass, InstCombinePass};
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

    fn run_ic_and_dce(func: &mut wz_ir::Function, target: TargetSpec) {
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let p1 = InstCombinePass.run(func, None, &cfg, &mut cache).unwrap();
        cache.invalidate(p1);
        let p2 = DseAdcePass.run(func, None, &cfg, &mut cache).unwrap();
        cache.invalidate(p2);
    }

    /// Exact packed `(i32, i32)`-in-`i64` extraction pattern from 2-output remainder loops:
    /// `zext(lo) -> lshr 32 -> trunc -> or(_, hi) -> zext -> shl 32 -> or(zext(lo), _) -> trunc`
    /// must simplify directly to `(lo, hi)` with zero shift/or/zext/trunc instructions left.
    #[test]
    fn packed_i32_pair_in_i64_folds_completely_to_direct_lo_and_hi() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "unpack_pair",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (lo, hi) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c32 = fb.const_int(TypeId::I64, 32);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let shifted0 = fb.binop(Opcode::LShr, InstFlags::NONE, lo64, c32);
            let zero32 = fb.cast(Opcode::Trunc, shifted0, TypeId::I32);
            let hi_or = fb.binop(Opcode::Or, InstFlags::NONE, zero32, hi);
            let hi64 = fb.cast(Opcode::ZExt, hi_or, TypeId::I64);
            let hi_shl = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c32);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_shl);
            let lo_out = fb.cast(Opcode::Trunc, packed, TypeId::I32);
            let lo_sext = fb.cast(Opcode::SExt, lo_out, TypeId::I64);
            let hi_sext = fb.cast(Opcode::SExt, hi_or, TypeId::I64);
            fb.ret(&[lo_sext, hi_sext]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let live_ops: Vec<Opcode> = f
            .block_insts(wz_ir::BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(
            !live_ops.contains(&Opcode::LShr)
                && !live_ops.contains(&Opcode::Shl)
                && !live_ops.contains(&Opcode::Or)
                && !live_ops.contains(&Opcode::ZExt)
                && !live_ops.contains(&Opcode::Trunc),
            "expected all packing ops eliminated, got {live_ops:?}"
        );

        for (a, b) in [
            (0u32, 0u32),
            (1, 2),
            (u32::MAX, 0x8000_0000),
            (0x7fff_ffff, 0x1234_5678),
            (0xdead_beef, 0xcafe_babe),
        ] {
            let args = vec![
                InterpValue::int(u128::from(a), 32),
                InterpValue::int(u128::from(b), 32),
            ];
            let s_orig = Interpreter::new(&orig, InterpConfig::default())
                .run(fid, &args)
                .unwrap()
                .status;
            let s_opt = Interpreter::new(&opt, InterpConfig::default())
                .run(fid, &args)
                .unwrap()
                .status;
            assert_eq!(s_opt, s_orig, "mismatch for ({a:#x}, {b:#x})");
        }
    }

    /// Tests `LShr(ZExt)` boundary (folds when `C >= src_bits`, keeps when `C < src_bits`),
    /// `Trunc(LShr(Or(ZExt(lo), Shl(ZExt(hi), 32)), 32)) -> hi`,
    /// `LShr(Or(And(packed, HI_MASK), ZExt(lo)), 32) -> LShr(packed, 32)`,
    /// and negative cases where low bits are NOT known zero.
    #[test]
    fn shift_and_trunc_pack_folds_positive_and_negative_boundaries() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // 1. `lshr(zext(x: i16 -> i64), 16) -> 0`, while `lshr(zext(x: i16 -> i64), 15)` must NOT fold to 0.
        let f_zext_lshr = mb.declare_function(
            "zext_lshr_boundary",
            vec![TypeId::I16],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_zext_lshr);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let zx = fb.cast(Opcode::ZExt, x, TypeId::I64);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c15 = fb.const_int(TypeId::I64, 15);
            let r_zero = fb.binop(Opcode::LShr, InstFlags::NONE, zx, c16);
            let r_keep = fb.binop(Opcode::LShr, InstFlags::NONE, zx, c15);
            fb.ret(&[r_zero, r_keep]);
            fb.finish();
        }

        // 2. `trunc(lshr(or(zext(lo), shl(zext(hi), 32)), 32)) -> hi`
        let f_hi_extract = mb.declare_function(
            "pack_unpack_hi",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_hi_extract);
            let (lo, hi) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c32 = fb.const_int(TypeId::I64, 32);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let hi64 = fb.cast(Opcode::ZExt, hi, TypeId::I64);
            let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c32);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_sh);
            let unsh = fb.binop(Opcode::LShr, InstFlags::NONE, packed, c32);
            let out = fb.cast(Opcode::Trunc, unsh, TypeId::I32);
            fb.ret(&[out]);
            fb.finish();
        }

        // 3. `lshr(or(and(packed, 0xffff_ffff_0000_0000), zext(lo)), 32) -> lshr(packed, 32)`
        let f_mid_lshr = mb.declare_function(
            "mid_lshr_strip",
            vec![TypeId::I64, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_mid_lshr);
            let (packed, lo) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let hi_mask = fb.const_int(TypeId::I64, 0xFFFF_FFFF_0000_0000);
            let c32 = fb.const_int(TypeId::I64, 32);
            let keep_hi = fb.binop(Opcode::And, InstFlags::NONE, packed, hi_mask);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let mid = fb.binop(Opcode::Or, InstFlags::NONE, keep_hi, lo64);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mid, c32);
            let out = fb.cast(Opcode::Trunc, shr, TypeId::I32);
            fb.ret(&[out]);
            fb.finish();
        }

        // 4. Negative test: `trunc(or(zext(lo), shl(zext(hi), 31)) -> i32)` must NOT drop `shl`!
        let f_neg_sh31 = mb.declare_function(
            "neg_trunc_shl31",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_neg_sh31);
            let (lo, hi) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c31 = fb.const_int(TypeId::I64, 31);
            let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
            let hi64 = fb.cast(Opcode::ZExt, hi, TypeId::I64);
            let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c31);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_sh);
            let out = fb.cast(Opcode::Trunc, packed, TypeId::I32);
            fb.ret(&[out]);
            fb.finish();
        }

        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        for fid in [f_zext_lshr, f_hi_extract, f_mid_lshr, f_neg_sh31] {
            run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
        }
        verify_module(&opt).unwrap();

        let ops_of = |fid| -> Vec<Opcode> {
            let f = opt.defined_func(fid).unwrap();
            f.block_insts(wz_ir::BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect()
        };
        assert_eq!(
            ops_of(f_zext_lshr).iter().filter(|&&o| o == Opcode::LShr).count(),
            1,
            "shift by 16 must fold to 0, shift by 15 must remain"
        );
        assert_eq!(
            ops_of(f_hi_extract),
            vec![Opcode::Return],
            "pack + unpack hi must collapse straight to param hi"
        );
        assert!(
            !ops_of(f_mid_lshr).contains(&Opcode::Or) && !ops_of(f_mid_lshr).contains(&Opcode::And),
            "mid_lshr_strip must eliminate Or and And, got {:?}",
            ops_of(f_mid_lshr)
        );
        assert!(
            ops_of(f_neg_sh31).contains(&Opcode::Or),
            "shift by 31 overlaps bit 31 of i32 and must NOT fold away"
        );

        // Bit-exact interpreter check across all 4 functions.
        for x in [0u16, 1, 0x7fff, 0x8000, 0xffff] {
            let a = vec![InterpValue::int(u128::from(x), 16)];
            assert_eq!(
                Interpreter::new(&opt, InterpConfig::default()).run(f_zext_lshr, &a).unwrap().status,
                Interpreter::new(&orig, InterpConfig::default()).run(f_zext_lshr, &a).unwrap().status,
            );
        }
        for (a, b) in [(0u32, 1u32), (0x1234_5678, 0x8000_0001), (u32::MAX, 0)] {
            let args = vec![
                InterpValue::int(u128::from(a), 32),
                InterpValue::int(u128::from(b), 32),
            ];
            for fid in [f_hi_extract, f_neg_sh31] {
                assert_eq!(
                    Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
                    Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                );
            }
            let args64 = vec![
                InterpValue::int((u128::from(b) << 32) | u128::from(a), 64),
                InterpValue::int(u128::from(a ^ 0x5555_aaaa), 32),
            ];
            assert_eq!(
                Interpreter::new(&opt, InterpConfig::default()).run(f_mid_lshr, &args64).unwrap().status,
                Interpreter::new(&orig, InterpConfig::default()).run(f_mid_lshr, &args64).unwrap().status,
            );
        }
    }
}
