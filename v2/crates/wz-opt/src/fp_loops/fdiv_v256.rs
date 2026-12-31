//! Pairs independent `V128_F64` constant-denominator `FDiv` instructions sharing the same
//! numerator into 4-wide AVX2 `V256_F64` `FDiv` instructions (`x86-64-v3`).
//!
//! On AVX2 CPUs (`vdivpd ymm` executes at full 256-bit width with the same throughput as
//! `vdivpd xmm`), pairing two `V128_F64` divisions cuts hardware divider pressure in half while
//! preserving 100% bit-exact IEEE-754 results per lane.

use super::*;
use crate::passes::util::{batch_unlink_insts_clean, value_use_counts};
use Opcode::*;

const F: TypeId = TypeId::F64;
const V128: TypeId = TypeId::V128_F64;
const V256: TypeId = TypeId::V256_F64;

/// Extracts a `[u8; 16]` constant vector payload from a `ConstVec` or `VecSplat(ConstFloat)`.
fn const_v128_f64_bytes(f: &Function, v: ValueId) -> Option<[u8; 16]> {
    let i = def(f, v)?;
    match i.op {
        ConstVec => {
            let wz_ir::ConstData::Vec { bytes, len } = *f.aux_consts.get(i.ops_start as usize)?
            else {
                return None;
            };
            if len < 16 {
                return None;
            }
            let mut out = [0u8; 16];
            out.copy_from_slice(&bytes[..16]);
            Some(out)
        }
        VecSplat => {
            let s = ValueId::new(*f.inst_raw_operands(&i).first()?);
            let sd = def(f, s)?;
            let bits = match sd.op {
                ConstFloat => match *f.aux_consts.get(sd.ops_start as usize)? {
                    wz_ir::ConstData::Float(b) => b as u64,
                    _ => return None,
                },
                ConstZero => 0u64,
                _ => return None,
            };
            let lb = bits.to_le_bytes();
            let mut out = [0u8; 16];
            out[..8].copy_from_slice(&lb);
            out[8..16].copy_from_slice(&lb);
            Some(out)
        }
        _ => None,
    }
}

/// Inserts a `V256_F64` `ConstVec` right before `at`.
fn emit_const_v256(f: &mut Function, at: InstId, lo: [u8; 16], hi: [u8; 16]) -> ValueId {
    let mut bytes = [0u8; 64];
    bytes[..16].copy_from_slice(&lo);
    bytes[16..32].copy_from_slice(&hi);
    let idx = f.aux_consts.len() as u32;
    f.aux_consts.push(wz_ir::ConstData::Vec { bytes, len: 32 });
    let val = f.alloc_value(f.insts.len() as u32, V256, ValueFlags::NONE);
    let id = f.insert_inst_before(
        at,
        Inst {
            op: ConstVec,
            flags: InstFlags::NONE,
            result: val,
            ops_start: idx,
            ops_len: 0,
            aux: 0,
        },
    );
    let _ = id;
    val
}

/// Returns the scalar source if `v` is `VecSplat(scalar_f64)`.
fn splat_scalar_f64(f: &Function, v: ValueId) -> Option<ValueId> {
    let i = def(f, v)?;
    if i.op != VecSplat {
        return None;
    }
    let s = ValueId::new(*f.inst_raw_operands(&i).first()?);
    (f.value_type(s) == Some(F)).then_some(s)
}

/// Emits a `V256_F64` vector repeating the two lanes of `lhs: V128_F64` (`[lhs0, lhs1, lhs0, lhs1]`).
/// When `lhs` is `VecSplat(x)`, emits a single `VecSplat(x) : V256_F64`; otherwise emits the
/// `ConcatHalves` lane-insert pattern recognized by `wz-x86_64` as a single `vinserti128`.
fn widen_lhs_v256(f: &mut Function, at: InstId, lhs: ValueId) -> ValueId {
    if let Some(scalar) = splat_scalar_f64(f, lhs) {
        return before(f, at, VecSplat, V256, &[scalar.raw()], 0);
    }
    let e0 = before(f, at, VecExtractLane, F, &[lhs.raw()], 0);
    let e1 = before(f, at, VecExtractLane, F, &[lhs.raw()], 1);
    let z = before(f, at, ConstZero, V256, &[], 0);
    let v0 = before(f, at, VecInsertLane, V256, &[z.raw(), e0.raw()], 0);
    let v1 = before(f, at, VecInsertLane, V256, &[v0.raw(), e1.raw()], 1);
    let v2 = before(f, at, VecInsertLane, V256, &[v1.raw(), e0.raw()], 2);
    before(f, at, VecInsertLane, V256, &[v2.raw(), e1.raw()], 3)
}

/// Emits the `ExtractLo128`/`ExtractHi128` pattern for a `V128_F64` half of `v256`.
fn extract_half_v128(f: &mut Function, at: InstId, v256: ValueId, hi: bool) -> ValueId {
    let base_lane = if hi { 2u16 } else { 0u16 };
    let e0 = before(f, at, VecExtractLane, F, &[v256.raw()], base_lane);
    let e1 = before(f, at, VecExtractLane, F, &[v256.raw()], base_lane + 1);
    let sp = before(f, at, VecSplat, V128, &[e0.raw()], 0);
    before(f, at, VecInsertLane, V128, &[sp.raw(), e1.raw()], 1)
}

struct FdivCand {
    inst: InstId,
    res: ValueId,
    lhs: ValueId,
    den_bytes: [u8; 16],
}

/// Pairs `V128_F64` constant-denominator `FDiv`s sharing a numerator into `V256_F64` `FDiv`s.
pub(crate) fn run(f: &mut Function) -> bool {
    let mut changed = false;
    let nblocks = f.blocks.len();
    for bi in 0..nblocks {
        let bb = BlockId::from_usize(bi);
        if f.blocks[bi].cold || f.blocks[bi].region.is_valid() {
            continue;
        }
        // Group candidates by canonical numerator key (scalar if splat, else V128 value).
        let mut groups: Vec<(ValueId, Vec<FdivCand>)> = Vec::new();
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            if inst.op != FDiv || inst.flags != InstFlags::NONE || !inst.result.is_valid() {
                continue;
            }
            if f.value_type(inst.result) != Some(V128) {
                continue;
            }
            let &[lhs_raw, rhs_raw] = f.inst_raw_operands(&inst) else {
                continue;
            };
            let lhs = ValueId::new(lhs_raw);
            let rhs = ValueId::new(rhs_raw);
            let Some(den_bytes) = const_v128_f64_bytes(f, rhs) else {
                continue;
            };
            let key = splat_scalar_f64(f, lhs).unwrap_or(lhs);
            let cand = FdivCand {
                inst: iid,
                res: inst.result,
                lhs,
                den_bytes,
            };
            if let Some((_, list)) = groups.iter_mut().find(|(k, _)| *k == key) {
                list.push(cand);
            } else {
                groups.push((key, vec![cand]));
            }
        }
        if !groups.iter().any(|(_, g)| g.len() >= 6) {
            continue;
        }
        let uses = value_use_counts(f);
        // Pre-scan `VecExtractLane` users in the same block so direct lane extracts can be
        // retargeted straight onto `q256` without materializing intermediate V128 halves.
        let mut extract_users: FxHashMap<ValueId, Vec<InstId>> = FxHashMap::default();
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            if inst.op == VecExtractLane
                && let Some(&src_raw) = f.inst_raw_operands(&inst).first()
            {
                extract_users.entry(ValueId::new(src_raw)).or_default().push(iid);
            }
        }
        let mut replace_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead: Vec<InstId> = Vec::new();
        for (_, list) in groups {
            // Require >= 6 divisions sharing the same numerator so divider throughput dominates
            // over cross-lane `vextractf128` latency (e.g. paired sin+cos Taylor chains).
            if list.len() < 6 {
                continue;
            }
            let first_at = list[0].inst;
            let lhs256 = widen_lhs_v256(f, first_at, list[0].lhs);
            for pair in list.as_chunks::<2>().0 {
                let (c0, c1) = (&pair[0], &pair[1]);
                let den256 = emit_const_v256(f, c0.inst, c0.den_bytes, c1.den_bytes);
                let q256 = before(f, c0.inst, FDiv, V256, &[lhs256.raw(), den256.raw()], 0);

                // Retarget `c0` uses: direct `VecExtractLane` if all uses are in-block extracts,
                // otherwise extract low 128-bit half.
                let c0_extracts = extract_users.get(&c0.res);
                if let Some(exts) = c0_extracts
                    && exts.len() == uses[c0.res.index()] as usize
                {
                    for &eid in exts {
                        let lane = f.insts[eid.index()].aux;
                        let (ops_start, ops_len) = f.push_operands(&[q256.raw()]);
                        f.insts[eid.index()].ops_start = ops_start;
                        f.insts[eid.index()].ops_len = ops_len;
                        f.insts[eid.index()].aux = lane;
                    }
                } else {
                    let lo = extract_half_v128(f, c0.inst, q256, false);
                    replace_map.insert(c0.res, lo);
                }

                // Retarget `c1` uses: shift `VecExtractLane` indices by +2, or extract high half.
                let c1_extracts = extract_users.get(&c1.res);
                if let Some(exts) = c1_extracts
                    && exts.len() == uses[c1.res.index()] as usize
                {
                    for &eid in exts {
                        let lane = f.insts[eid.index()].aux + 2;
                        let (ops_start, ops_len) = f.push_operands(&[q256.raw()]);
                        f.insts[eid.index()].ops_start = ops_start;
                        f.insts[eid.index()].ops_len = ops_len;
                        f.insts[eid.index()].aux = lane;
                    }
                } else {
                    let hi = extract_half_v128(f, c1.inst, q256, true);
                    replace_map.insert(c1.res, hi);
                }

                dead.push(c0.inst);
                dead.push(c1.inst);
                changed = true;
            }
        }
        if !replace_map.is_empty() {
            batch_replace_uses(f, &replace_map);
        }
        if !dead.is_empty() {
            batch_unlink_insts_clean(f, &dead);
        }
    }
    changed |= pack_shared_denom_fdiv(f);
    changed
}

struct SharedDenEntry {
    pos: usize,
    inst: InstId,
    res: ValueId,
    lhs: ValueId,
    is_v128: bool,
}

/// Concatenates two `V128_F64` halves (`lo`, `hi`) into a `V256_F64` using the `ConcatHalves`
/// lane-insert pattern lowered by `wz-x86_64` to a single `vinserti128` / `vinsertf128`.
fn concat_v128_halves_f64(f: &mut Function, at: InstId, lo: ValueId, hi: ValueId) -> ValueId {
    let l0 = before(f, at, VecExtractLane, F, &[lo.raw()], 0);
    let l1 = before(f, at, VecExtractLane, F, &[lo.raw()], 1);
    let h0 = before(f, at, VecExtractLane, F, &[hi.raw()], 0);
    let h1 = before(f, at, VecExtractLane, F, &[hi.raw()], 1);
    let z = before(f, at, ConstZero, V256, &[], 0);
    let v0 = before(f, at, VecInsertLane, V256, &[z.raw(), l0.raw()], 0);
    let v1 = before(f, at, VecInsertLane, V256, &[v0.raw(), l1.raw()], 1);
    let v2 = before(f, at, VecInsertLane, V256, &[v1.raw(), h0.raw()], 2);
    before(f, at, VecInsertLane, V256, &[v2.raw(), h1.raw()], 3)
}

/// Packs 3 or 4 independent `f64` divisions sharing the same denominator (e.g., 3D vector
/// normalization `V128(x, y)/splat(len)` + `z/len`, or 3–4 scalar `a/d, b/d, c/d[, e/d]`)
/// into a single AVX2 `V256_F64` `FDiv` (`vdivpd ymm`).
fn pack_shared_denom_fdiv(f: &mut Function) -> bool {
    let mut changed = false;
    let nblocks = f.blocks.len();
    for bi in 0..nblocks {
        let bb = BlockId::from_usize(bi);
        if f.blocks[bi].cold || f.blocks[bi].region.is_valid() {
            continue;
        }
        let block_insts: Vec<InstId> = f.block_insts(bb).collect();
        let mut groups: Vec<(ValueId, Vec<SharedDenEntry>)> = Vec::new();
        for (pos, &iid) in block_insts.iter().enumerate() {
            let inst = f.insts[iid.index()];
            if inst.op != FDiv || inst.flags != InstFlags::NONE || !inst.result.is_valid() {
                continue;
            }
            let &[lhs_raw, rhs_raw] = f.inst_raw_operands(&inst) else {
                continue;
            };
            let lhs = ValueId::new(lhs_raw);
            let rhs = ValueId::new(rhs_raw);
            let (den, is_v128) = match f.value_type(inst.result) {
                Some(F) => (rhs, false),
                Some(V128) => {
                    let Some(s) = splat_scalar_f64(f, rhs) else {
                        continue;
                    };
                    (s, true)
                }
                _ => continue,
            };
            let entry = SharedDenEntry {
                pos,
                inst: iid,
                res: inst.result,
                lhs,
                is_v128,
            };
            if let Some((_, list)) = groups.iter_mut().find(|(k, _)| *k == den) {
                list.push(entry);
            } else {
                groups.push((den, vec![entry]));
            }
        }
        if !groups.iter().any(|(_, g)| {
            g.len() >= 2 && g.iter().map(|e| if e.is_v128 { 2 } else { 1 }).sum::<usize>() >= 3
        }) {
            continue;
        }
        let uses = value_use_counts(f);
        let mut extract_users: FxHashMap<ValueId, Vec<InstId>> = FxHashMap::default();
        for &iid in &block_insts {
            let inst = f.insts[iid.index()];
            if inst.op == VecExtractLane
                && let Some(&src_raw) = f.inst_raw_operands(&inst).first()
            {
                extract_users.entry(ValueId::new(src_raw)).or_default().push(iid);
            }
        }
        let mut replace_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead: Vec<InstId> = Vec::new();
        for (den, list) in groups {
            // Take up to 4 lanes from consecutive entries in the group.
            let mut batch: Vec<&SharedDenEntry> = Vec::new();
            let mut total_lanes = 0usize;
            for e in &list {
                let w = if e.is_v128 { 2 } else { 1 };
                if total_lanes + w > 4 {
                    break;
                }
                batch.push(e);
                total_lanes += w;
            }
            if batch.len() < 2 || total_lanes < 3 {
                continue;
            }
            let first_pos = batch.first().unwrap().pos;
            let last_pos = batch.last().unwrap().pos;
            let last_inst = batch.last().unwrap().inst;
            // Verify no earlier entry's result is used before `last_pos` (except pure
            // `VecExtractLane`s on `V128` entries whose extracted lanes are themselves unused
            // before `last_pos`, which we re-materialize directly off `q256` at `last_inst`).
            let earlier_res: FxHashSet<ValueId> = batch[..batch.len() - 1]
                .iter()
                .map(|e| e.res)
                .collect();
            let mut deferred_extracts: FxHashSet<ValueId> = FxHashSet::default();
            let mut deferred_extract_ids: Vec<(InstId, ValueId, ValueId, u16)> = Vec::new();
            let mut safe = true;
            for &iid in &block_insts[(first_pos + 1)..=last_pos] {
                let ins = f.insts[iid.index()];
                if ins.op == VecExtractLane
                    && ins.result.is_valid()
                    && let Some(&src_raw) = f.inst_raw_operands(&ins).first()
                    && earlier_res.contains(&ValueId::new(src_raw))
                {
                    deferred_extracts.insert(ins.result);
                    deferred_extract_ids.push((iid, ins.result, ValueId::new(src_raw), ins.aux));
                    continue;
                }
                for_each_inst_value_use(f, &ins, |v| {
                    if earlier_res.contains(&v) || deferred_extracts.contains(&v) {
                        safe = false;
                    }
                });
                if !safe {
                    break;
                }
            }
            if !safe {
                continue;
            }
            // Build the 4-lane numerator vector right before `last_inst`:
            // Support `[V128, scalar]` (3 lanes), `[V128, scalar, scalar]` (4 lanes),
            // `[V128, V128]` (4 lanes), `[scalar, V128]` (3 lanes), `[scalar, scalar, scalar(, scalar)]`.
            let mut scalars_lo: Vec<ValueId> = Vec::new();
            let mut lo_v128: Option<ValueId> = None;
            let mut hi_v128: Option<ValueId> = None;
            let mut scalars_hi: Vec<ValueId> = Vec::new();
            let mut lane_map: Vec<(&SharedDenEntry, u16)> = Vec::new();
            // Arrange V128 entries onto aligned 2-lane halves so `ConcatHalves` fires cleanly.
            let mut v128_entries: Vec<&SharedDenEntry> = Vec::new();
            let mut scalar_entries: Vec<&SharedDenEntry> = Vec::new();
            for &e in &batch {
                if e.is_v128 {
                    v128_entries.push(e);
                } else {
                    scalar_entries.push(e);
                }
            }
            for e in v128_entries {
                if lo_v128.is_none() {
                    lo_v128 = Some(e.lhs);
                    lane_map.push((e, 0));
                } else {
                    hi_v128 = Some(e.lhs);
                    lane_map.push((e, 2));
                }
            }
            for e in scalar_entries {
                if lo_v128.is_none() && scalars_lo.len() < 2 {
                    let lane = scalars_lo.len() as u16;
                    scalars_lo.push(e.lhs);
                    lane_map.push((e, lane));
                } else if hi_v128.is_none() && scalars_hi.len() < 2 {
                    let lane = 2 + scalars_hi.len() as u16;
                    scalars_hi.push(e.lhs);
                    lane_map.push((e, lane));
                }
            }
            let lo_vec = match lo_v128 {
                Some(v) => v,
                None => {
                    let sp = before(f, last_inst, VecSplat, V128, &[scalars_lo[0].raw()], 0);
                    if scalars_lo.len() == 2 {
                        before(f, last_inst, VecInsertLane, V128, &[sp.raw(), scalars_lo[1].raw()], 1)
                    } else {
                        sp
                    }
                }
            };
            let hi_vec = match hi_v128 {
                Some(v) => v,
                None => {
                    let sp = before(f, last_inst, VecSplat, V128, &[scalars_hi[0].raw()], 0);
                    if scalars_hi.len() == 2 {
                        before(f, last_inst, VecInsertLane, V128, &[sp.raw(), scalars_hi[1].raw()], 1)
                    } else {
                        sp
                    }
                }
            };
            let num256 = concat_v128_halves_f64(f, last_inst, lo_vec, hi_vec);
            let den256 = before(f, last_inst, VecSplat, V256, &[den.raw()], 0);
            let q256 = before(f, last_inst, FDiv, V256, &[num256.raw(), den256.raw()], 0);

            let deferred_id_set: FxHashSet<InstId> =
                deferred_extract_ids.iter().map(|&(iid, _, _, _)| iid).collect();
            for (e, base_lane) in lane_map {
                if e.is_v128 {
                    let in_block_exts = extract_users.get(&e.res);
                    let mut rewritten_exts = 0usize;
                    if let Some(exts) = in_block_exts {
                        for &eid in exts {
                            let lane = f.insts[eid.index()].aux + base_lane;
                            if deferred_id_set.contains(&eid) {
                                let old_res = f.insts[eid.index()].result;
                                let new_ex =
                                    before(f, last_inst, VecExtractLane, F, &[q256.raw()], lane);
                                replace_map.insert(old_res, new_ex);
                                dead.push(eid);
                            } else {
                                let (ops_start, ops_len) = f.push_operands(&[q256.raw()]);
                                f.insts[eid.index()].ops_start = ops_start;
                                f.insts[eid.index()].ops_len = ops_len;
                                f.insts[eid.index()].aux = lane;
                            }
                            rewritten_exts += 1;
                        }
                    }
                    if rewritten_exts != uses[e.res.index()] as usize {
                        let half = extract_half_v128(f, last_inst, q256, base_lane >= 2);
                        replace_map.insert(e.res, half);
                    }
                } else {
                    let ex = before(f, last_inst, VecExtractLane, F, &[q256.raw()], base_lane);
                    replace_map.insert(e.res, ex);
                }
                dead.push(e.inst);
            }
            changed = true;
        }
        if !replace_map.is_empty() {
            batch_replace_uses(f, &replace_map);
        }
        if !dead.is_empty() {
            batch_unlink_insts_clean(f, &dead);
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn pairs_v128_fdiv_into_v256_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "taylor_div",
            vec![TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let vx = fb.vec_splat(x, TypeId::V128_F64);
            let mut b0 = [0u8; 16];
            b0[..8].copy_from_slice(&6.0f64.to_le_bytes());
            b0[8..16].copy_from_slice(&20.0f64.to_le_bytes());
            let mut b1 = [0u8; 16];
            b1[..8].copy_from_slice(&42.0f64.to_le_bytes());
            b1[8..16].copy_from_slice(&72.0f64.to_le_bytes());
            let mut b2 = [0u8; 16];
            b2[..8].copy_from_slice(&110.0f64.to_le_bytes());
            b2[8..16].copy_from_slice(&156.0f64.to_le_bytes());
            let mut b3 = [0u8; 16];
            b3[..8].copy_from_slice(&210.0f64.to_le_bytes());
            b3[8..16].copy_from_slice(&272.0f64.to_le_bytes());
            let mut b4 = [0u8; 16];
            b4[..8].copy_from_slice(&342.0f64.to_le_bytes());
            b4[8..16].copy_from_slice(&420.0f64.to_le_bytes());
            let mut b5 = [0u8; 16];
            b5[..8].copy_from_slice(&506.0f64.to_le_bytes());
            b5[8..16].copy_from_slice(&600.0f64.to_le_bytes());
            let c0 = fb.const_vec(TypeId::V128_F64, &b0);
            let c1 = fb.const_vec(TypeId::V128_F64, &b1);
            let c2 = fb.const_vec(TypeId::V128_F64, &b2);
            let c3 = fb.const_vec(TypeId::V128_F64, &b3);
            let c4 = fb.const_vec(TypeId::V128_F64, &b4);
            let c5 = fb.const_vec(TypeId::V128_F64, &b5);
            let mut total = fb.const_f64(0.0);
            for c in [c0, c1, c2, c3, c4, c5] {
                let q = fb.binop(FDiv, InstFlags::NONE, vx, c);
                let e0 = fb.vec_extract_lane(q, 0);
                let e1 = fb.vec_extract_lane(q, 1);
                total = fb.binop(FAdd, InstFlags::NONE, total, e0);
                total = fb.binop(FAdd, InstFlags::NONE, total, e1);
            }
            fb.ret(&[total]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        assert!(run(&mut after.functions[0]));
        verify_module(&after).unwrap();
        let v256_divs = after.functions[0]
            .insts
            .iter()
            .filter(|i| {
                i.op == Opcode::FDiv
                    && i.result.is_valid()
                    && after.functions[0].value_type(i.result) == Some(TypeId::V256_F64)
            })
            .count();
        assert_eq!(v256_divs, 3);
        diff_check_module(
            &before,
            &after,
            fid,
            &[InterpValue::f64(0.75)],
            InterpConfig::default(),
        )
        .unwrap();
    }

    #[test]
    fn pack_shared_denom_relocates_deferred_extracts_when_v128_also_has_other_uses() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "norm_with_mixed_uses",
            vec![TypeId::V128_F64, TypeId::F64, TypeId::F64, TypeId::PTR],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (xy, z, den, out_ptr) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let vden = fb.vec_splat(den, TypeId::V128_F64);
            // Earlier V128_F64 FDiv followed immediately by in-block VecExtractLanes
            // BEFORE the later scalar FDiv, plus a non-extract Store use of `q_xy` AFTER.
            let q_xy = fb.binop(FDiv, InstFlags::NONE, xy, vden);
            let ex0 = fb.vec_extract_lane(q_xy, 0);
            let ex1 = fb.vec_extract_lane(q_xy, 1);
            let q_z = fb.binop(FDiv, InstFlags::NONE, z, den);
            fb.store(out_ptr, q_xy, 8);
            let s0 = fb.binop(FAdd, InstFlags::NONE, ex0, ex1);
            let sum = fb.binop(FAdd, InstFlags::NONE, s0, q_z);
            fb.ret(&[sum]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        assert!(run(&mut after.functions[0]));
        verify_module(&after).unwrap();
        let v256_divs = after.functions[0]
            .insts
            .iter()
            .filter(|i| {
                i.op == Opcode::FDiv
                    && i.result.is_valid()
                    && after.functions[0].value_type(i.result) == Some(TypeId::V256_F64)
            })
            .count();
        assert_eq!(v256_divs, 1);
    }
}
