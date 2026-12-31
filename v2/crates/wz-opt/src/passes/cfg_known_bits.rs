//! Known-bits symbolic evaluation along incoming edges `pred -> m` for
//! [`CfgSimplifyPass`](super::cfg_simplify::CfgSimplifyPass) jump-threading.

use wz_ir::{BlockId, Function, ICmpPred, InstId, Opcode, ValueFlags, ValueId};

use super::util::const_int_of;

const MAX_KNOWN_BITS_DEPTH: u8 = 8;
const MAX_PHI_INTERSECT_INCOMINGS: usize = 8;

/// Computes `(known_zeros, known_ones, width)` for an integer SSA value `v` along incoming
/// edge `pred -> m`, propagating known bits through `Phi` nodes in `m`, acyclic `Phi` nodes
/// outside `m` (by intersecting all incoming edges, e.g. Tokio `SimplexStream`/`coop` two-hop
/// `Poll` discriminant merges), `Select`, shifts, masks, and casts.
///
/// What a `Phi` of `m` takes from `pred` was computed before `m` is entered again, so on a
/// loop's back edge a `Phi` of `m` found inside it (`in_pred`) still holds the previous
/// iteration's value.
#[allow(clippy::too_many_arguments)]
fn known_bits_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    in_pred: bool,
    depth: u8,
    visited: &mut [ValueId; 12],
    vis_len: usize,
) -> Option<(u128, u128, u8)> {
    let bits = func.value_type(v)?.int_bits()?;
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    if let Some((c, _)) = const_int_of(func, v) {
        let cv = c & mask;
        return Some(((!cv) & mask, cv, bits));
    }
    if depth >= MAX_KNOWN_BITS_DEPTH {
        return Some((0, 0, bits));
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return Some((0, 0, bits));
    }
    let def_iid = InstId::new(meta.def);
    let def_bb = func.inst_links.get(def_iid.index())?.block;
    let inst = func.insts[def_iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Phi if def_bb == m && !in_pred => {
            let mut inc_v = None;
            func.for_each_phi_incoming(&inst, |p, val| {
                if inc_v.is_none() && p == pred {
                    inc_v = Some(val);
                }
            });
            known_bits_along_pred(func, m, pred, inc_v?, true, depth + 1, visited, vis_len)
        }
        Opcode::Phi if def_bb != m => {
            // Intersect known bits across all incomings of a non-`m` Phi (e.g. a predecessor
            // merge `phi [bb46: 1], [bb49: (a<<8)|(b<<16)]` whose bit 1 is known 0 on every arm).
            if vis_len >= visited.len() || visited[..vis_len].contains(&v) {
                return Some((0, 0, bits));
            }
            let mut incs: [ValueId; MAX_PHI_INTERSECT_INCOMINGS] =
                [ValueId::INVALID; MAX_PHI_INTERSECT_INCOMINGS];
            let mut n = 0usize;
            let mut overflow = false;
            func.for_each_phi_incoming(&inst, |_, val| {
                if n < MAX_PHI_INTERSECT_INCOMINGS {
                    incs[n] = val;
                    n += 1;
                } else {
                    overflow = true;
                }
            });
            if overflow || n == 0 {
                return Some((0, 0, bits));
            }
            visited[vis_len] = v;
            let mut acc_z = mask;
            let mut acc_o = mask;
            for &inc_v in &incs[..n] {
                if let Some((iz, io, _)) = known_bits_along_pred(
                    func,
                    m,
                    pred,
                    inc_v,
                    true,
                    depth + 1,
                    visited,
                    vis_len + 1,
                ) {
                    acc_z &= iz;
                    acc_o &= io;
                    if acc_z == 0 && acc_o == 0 {
                        return Some((0, 0, bits));
                    }
                } else {
                    return Some((0, 0, bits));
                }
            }
            Some((acc_z & mask, acc_o & mask, bits))
        }
        Opcode::Select if ops.len() >= 3 => {
            let (tz, to, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[1]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            let (fz, fo, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[2]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            Some(((tz & fz) & mask, (to & fo) & mask, bits))
        }
        Opcode::Shl if ops.len() >= 2 => {
            if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                && sh < u128::from(bits)
            {
                let sh32 = sh as u32;
                let (az, ao, _) = known_bits_along_pred(
                    func,
                    m,
                    pred,
                    ValueId::new(ops[0]),
                    in_pred,
                    depth + 1,
                    visited,
                    vis_len,
                )?;
                let lo = if sh32 == 0 { 0 } else { (1u128 << sh32) - 1 };
                return Some((((az << sh32) | lo) & mask, (ao << sh32) & mask, bits));
            }
            Some((0, 0, bits))
        }
        Opcode::LShr if ops.len() >= 2 => {
            if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                && sh < u128::from(bits)
            {
                let sh32 = sh as u32;
                let (az, ao, _) = known_bits_along_pred(
                    func,
                    m,
                    pred,
                    ValueId::new(ops[0]),
                    in_pred,
                    depth + 1,
                    visited,
                    vis_len,
                )?;
                let hi = if sh32 == 0 {
                    0
                } else {
                    mask & !(mask >> sh32)
                };
                return Some((((az >> sh32) | hi) & mask, (ao >> sh32) & mask, bits));
            }
            Some((0, 0, bits))
        }
        Opcode::And if ops.len() >= 2 => {
            let (az, ao, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[0]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            let (bz, bo, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[1]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            Some(((az | bz) & mask, (ao & bo) & mask, bits))
        }
        Opcode::Or if ops.len() >= 2 => {
            let (az, ao, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[0]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            let (bz, bo, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[1]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            Some(((az & bz) & mask, (ao | bo) & mask, bits))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (az, ao, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[0]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            let (bz, bo, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[1]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            Some((((az & bz) | (ao & bo)) & mask, ((az & bo) | (ao & bz)) & mask, bits))
        }
        Opcode::Not if !ops.is_empty() => {
            let (az, ao, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[0]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            Some((ao & mask, az & mask, bits))
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (az, ao, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[0]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            Some((az & mask, ao & mask, bits))
        }
        Opcode::ZExt if !ops.is_empty() => {
            let (az, ao, sw) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[0]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            let smask = if sw >= 128 { u128::MAX } else { (1u128 << sw) - 1 };
            Some(((az | (mask & !smask)) & mask, ao & smask, bits))
        }
        Opcode::ICmp if ops.len() >= 2 && def_bb == m => {
            let pred_cmp = ICmpPred::from_u16(inst.aux)?;
            let (lz, lo, lw) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[0]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            let (rz, ro, _) = known_bits_along_pred(
                func,
                m,
                pred,
                ValueId::new(ops[1]),
                in_pred,
                depth + 1,
                visited,
                vis_len,
            )?;
            let lmask = if lw >= 128 { u128::MAX } else { (1u128 << lw) - 1 };
            let must_ne = ((lo & rz) | (lz & ro)) != 0;
            let must_eq = (lz | lo) == lmask && (rz | ro) == lmask && lo == ro;
            let min_l = lo;
            let max_l = lmask & !lz;
            let min_r = ro;
            let max_r = lmask & !rz;
            Some(match pred_cmp {
                ICmpPred::Eq if must_eq => (0, 1, 1),
                ICmpPred::Eq if must_ne => (1, 0, 1),
                ICmpPred::Ne if must_ne => (0, 1, 1),
                ICmpPred::Ne if must_eq => (1, 0, 1),
                ICmpPred::Ult if max_l < min_r => (0, 1, 1),
                ICmpPred::Ult if min_l >= max_r => (1, 0, 1),
                ICmpPred::Ule if max_l <= min_r => (0, 1, 1),
                ICmpPred::Ule if min_l > max_r => (1, 0, 1),
                ICmpPred::Ugt if min_l > max_r => (0, 1, 1),
                ICmpPred::Ugt if max_l <= min_r => (1, 0, 1),
                ICmpPred::Uge if min_l >= max_r => (0, 1, 1),
                ICmpPred::Uge if max_l < min_r => (1, 0, 1),
                _ => (0, 0, 1),
            })
        }
        _ => Some((0, 0, bits)),
    }
}

/// Evaluates an `i1` branch condition `cond` in `m` along `pred -> m` using known bits.
pub(super) fn eval_known_bits_cond_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    cond: ValueId,
) -> Option<bool> {
    let mut visited = [ValueId::INVALID; 12];
    let (kz, ko, _) = known_bits_along_pred(func, m, pred, cond, false, 0, &mut visited, 0)?;
    if (ko & 1) != 0 {
        Some(true)
    } else if (kz & 1) != 0 {
        Some(false)
    } else {
        None
    }
}

/// Evaluates an integer SSA value `v` in `m` along `pred -> m` to a full compile-time constant
/// whenever known-bits analysis determines every bit of `v`.
pub(super) fn known_bits_const_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
) -> Option<(u128, u8)> {
    let mut visited = [ValueId::INVALID; 12];
    let (kz, ko, bits) = known_bits_along_pred(func, m, pred, v, false, 0, &mut visited, 0)?;
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    ((kz | ko) == mask).then_some((ko, bits))
}

#[cfg(test)]
mod tests {
    use super::super::cfg_simplify::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    /// Exact Tokio `SimplexStream` / `coop::poll_proceed` two-hop discriminant merge:
    /// `bb48 = phi [bb46: 1], [bb49: (zext(a) << 8) | (zext(b) << 16)]` feeds
    /// `bb43 = phi [bb48: v398], [bb42: 2]`, which tests `trunc.i8(phi) == 2` and then
    /// `trunc.i1(phi)`. Intersecting known bits of `bb48`'s Phi proves bit 1 is 0 on every
    /// arm, threading both `bb43` and the downstream `trunc.i1` branch completely.
    #[test]
    fn threads_two_hop_phi_known_bits_packed_poll_discriminant() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "simplex_poll_proceed_shape",
            vec![TypeId::I1, TypeId::I1, TypeId::I8, TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (err_c, pend_c, a, b) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let entry = fb.create_block();
            let bb_ok = fb.create_block();
            let bb42 = fb.create_block();
            let bb46 = fb.create_block();
            let bb49 = fb.create_block();
            let bb48 = fb.create_block();
            let bb43 = fb.create_block();
            let bb60 = fb.create_block();
            let bb61 = fb.create_block();
            let bb_pend = fb.create_block();
            let bb_ready = fb.create_block();

            fb.switch_to_block(entry);
            fb.branch(err_c, bb42, bb_ok);

            fb.switch_to_block(bb42);
            let c2 = fb.const_int(TypeId::I32, 2);
            fb.jump(bb43);

            fb.switch_to_block(bb_ok);
            fb.branch(pend_c, bb46, bb49);

            fb.switch_to_block(bb46);
            let c1 = fb.const_int(TypeId::I32, 1);
            fb.jump(bb48);

            fb.switch_to_block(bb49);
            let az = fb.cast(Opcode::ZExt, a, TypeId::I32);
            let c8 = fb.const_int(TypeId::I32, 8);
            let ash = fb.binop(Opcode::Shl, InstFlags::NONE, az, c8);
            let bz = fb.cast(Opcode::ZExt, b, TypeId::I32);
            let c16 = fb.const_int(TypeId::I32, 16);
            let bsh = fb.binop(Opcode::Shl, InstFlags::NONE, bz, c16);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, ash, bsh);
            fb.jump(bb48);

            fb.switch_to_block(bb48);
            let (_, v398) = fb.phi(TypeId::I32, &[(bb46, c1), (bb49, packed)]);
            fb.jump(bb43);

            fb.switch_to_block(bb43);
            let (_, v395) = fb.phi(TypeId::I32, &[(bb48, v398), (bb42, c2)]);
            let tag8 = fb.cast(Opcode::Trunc, v395, TypeId::I8);
            let c2_8 = fb.const_int(TypeId::I8, 2);
            let is_err = fb.icmp(ICmpPred::Eq, tag8, c2_8);
            fb.branch(is_err, bb60, bb61);

            fb.switch_to_block(bb60);
            let r_err = fb.const_int(TypeId::I32, 999);
            fb.ret(&[r_err]);

            fb.switch_to_block(bb61);
            let is_pend = fb.cast(Opcode::Trunc, v395, TypeId::I1);
            fb.branch(is_pend, bb_pend, bb_ready);

            fb.switch_to_block(bb_pend);
            let r_pend = fb.const_int(TypeId::I32, 777);
            fb.ret(&[r_pend]);

            fb.switch_to_block(bb_ready);
            let c8r = fb.const_int(TypeId::I32, 8);
            let out = fb.binop(Opcode::LShr, InstFlags::NONE, v395, c8r);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        for err_c in [false, true] {
            for pend_c in [false, true] {
                let after = crate::fuzz::diff_check_pipeline(
                    &m,
                    &pipe,
                    fid,
                    &[
                        wz_ir::InterpValue::bool_val(err_c),
                        wz_ir::InterpValue::bool_val(pend_c),
                        wz_ir::InterpValue::int(42, 8),
                        wz_ir::InterpValue::int(7, 8),
                    ],
                    wz_ir::InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                let has_icmp = (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp);
                assert!(
                    !has_icmp,
                    "both trunc.i8 == 2 and trunc.i1 branches must thread away completely"
                );
            }
        }
    }
}
