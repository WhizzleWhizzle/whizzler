//! General 16-byte AArch64 NEON byte-class scan loop vectorizer (`byte_class_simd`).
//!
//! Recognizes innermost side-effect-free byte-scanning loops (both bottom-tested and
//! top-tested, with either pointer IV or index IV plus optional parallel `±1`/invariant
//! induction variables) whose per-byte keep-going predicate is a pure function of the
//! loaded byte (including reads from immutable `Rodata` lookup tables and bitsets).
//!
//! Exhaustively evaluates the loop's decision DAG across all 256 byte values `0..=255`
//! at compile time to obtain the exact acceptance truth table `accept: [bool; 256]`, then
//! prepends a 16-byte NEON pre-loop (guarded by `rem >= 16` or `rem > 16`) that uses:
//! - Direct NEON `cmeq`/`cmhi`/`sub` comparisons for tiny reject sets (1–3 bytes or 1
//!   contiguous range + 0–2 bytes) or 1 contiguous accept range, or
//! - Exact 128-ASCII nibble-matrix `VecSwizzle` (`tbl.16b`) lookups for any arbitrary
//!   pure-ASCII accept set (`S ⊆ 0..=127`, e.g. `form_urlencoded::append_encoded`) or
//!   pure-ASCII reject set (`T ⊆ 0..=127`, e.g. UTF-8 / CSV / TOML / XML / URL scans).
//!
//! On the first mismatching byte (found via `VecMovemask` -> `shrn.8b #4; fmov` + `Ctz`)
//! or when fewer than 16 bytes remain, control transfers cleanly to the scalar loop header
//! with updated IVs so multi-exit behavior, exit Phis, and short inputs remain bit-exact.

#[path = "byte_class_simd_short.rs"]
mod byte_class_simd_short;
#[path = "byte_lut_simd.rs"]
mod byte_lut_simd;
#[path = "byte_class_simd_rodata.rs"]
mod rodata;
#[path = "byte_class_simd_utf8.rs"]
mod utf8;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::{CfgInfo, DomTree, LoopInfo, Tier};
use crate::passes::util::{
    const_int_of, mask_bits, replace_terminator_target, resolve_rodata_ptr, sign_extend_bits,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

const MAX_CLASS_LOOPS_PER_FN: usize = 6;
const MAX_LOOP_BLOCKS: usize = 14;
const MAX_LOOP_INSTS: usize = 64;
const MAX_EVAL_STEPS: usize = 64;
const MAX_NON_COLD_INSTS: usize = 2400;
const MAX_BITSET_INSTS: usize = 4096;
const MAX_SCAN_BLOCKS: usize = 512;
const PEEL_BYTES: u128 = 4;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum AuxIvKind {
    AddOne,
    SubOne,
    PtrAddOne,
    Invariant,
    CondInvariant,
}

pub(super) enum CursorIv {
    Ptr {
        ptr_phi_iid: InstId,
        ptr_phi: ValueId,
        ptr_next: ValueId,
        end_ptr: ValueId,
    },
    Idx {
        base_ptr: ValueId,
        idx_phi_iid: InstId,
        idx_phi: ValueId,
        idx_next: ValueId,
        len_val: ValueId,
    },
}

#[derive(Clone, Copy)]
pub(super) enum SimdPredPlan {
    /// Reject bytes are exact constants `{c0..c_{n-1}}` (`1 <= n <= 3`).
    BadBytes([u8; 3], u8),
    /// Reject bytes are `[lo..=hi]` plus `0..=2` extra constants.
    BadRangePlus { lo: u8, hi: u8, extra: [u8; 2], n_extra: u8 },
    /// Accept bytes are a single contiguous range `[lo..=hi]`.
    GoodRange { lo: u8, hi: u8 },
    /// Pure ASCII accept set (`128..=255` all rejected): `bad = ((lo_tbl[b&15] & hi_tbl[b>>4]) == 0)`.
    AsciiAcceptLut { lo_tbl: [u8; 16], hi_tbl: [u8; 16] },
    /// Pure ASCII reject set (or inverted accept set): `bad = ((lo_tbl[b&15] & hi_tbl[b>>4]) != 0)`.
    AsciiRejectLut { lo_tbl: [u8; 16], hi_tbl: [u8; 16] },
}

pub(super) struct ByteClassLoop {
    pub(super) hdr: BlockId,
    pub(super) latch: BlockId,
    pub(super) is_top_tested: bool,
    short_eof: Option<byte_class_simd_short::ShortEof>,
    short_hit: Option<byte_class_simd_short::ShortHit>,
    byte_val: ValueId,
    pub(super) outside_preds: Vec<BlockId>,
    pub(super) cursor: CursorIv,
    pub(super) aux_ivs: Vec<(InstId, ValueId, ValueId, AuxIvKind)>,
    pub(super) plan: SimdPredPlan,
    pub(super) scalar_insts: usize,
}

fn is_pure_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::PtrOffset
            | Opcode::PtrToInt
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Neg
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Bitcast
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    )
}

fn invert_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

fn is_loop_inv(func: &Function, dom: &DomTree, hdr: BlockId, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_iid = meta.def as usize;
    if def_iid >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_iid].block;
    def_bb != hdr && dom.dominates(def_bb, hdr)
}

fn def_inst(func: &Function, v: ValueId) -> Option<Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

fn match_step_int(func: &Function, next: ValueId, phi: ValueId, delta: i64) -> bool {
    let Some(inst) = def_inst(func, next) else {
        return false;
    };
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let w = func.value_type(phi).and_then(|t| t.int_bits()).unwrap_or(0);
    if w < 32 {
        return false;
    }
    let pos_c = delta.unsigned_abs() as u128;
    let neg_c = mask_bits(0u128.wrapping_sub(pos_c), w);
    match inst.op {
        Opcode::Add => {
            let want = if delta > 0 { pos_c } else { neg_c };
            (a == phi && const_int_of(func, b).is_some_and(|(c, _)| mask_bits(c, w) == want))
                || (b == phi
                    && const_int_of(func, a).is_some_and(|(c, _)| mask_bits(c, w) == want))
        }
        Opcode::Sub => {
            let want = if delta > 0 { neg_c } else { pos_c };
            a == phi && const_int_of(func, b).is_some_and(|(c, _)| mask_bits(c, w) == want)
        }
        _ => false,
    }
}

fn match_step_ptr_1(func: &Function, next: ValueId, phi: ValueId) -> bool {
    let Some(inst) = def_inst(func, next) else {
        return false;
    };
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    ops.len() >= 2
        && ValueId::new(ops[0]) == phi
        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1)
}

/// Checks `Branch(cond, t, f)` testing `iv != bound` / `iv <u bound` (continue to `cont_bb`,
/// exit to `eof_exit`). Returns `Some((bound, eof_exit))`.
#[allow(clippy::too_many_arguments)]
fn match_bound_branch(
    func: &Function,
    dom: &DomTree,
    hdr: BlockId,
    bb: BlockId,
    iv: ValueId,
    want_ty: TypeId,
    loop_blocks: &FxHashSet<BlockId>,
    want_cont_target: Option<BlockId>,
) -> Option<(ValueId, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let (bt, bf) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
    let (cont_bb, eof_exit, cont_on_true) =
        if loop_blocks.contains(&bt) && !loop_blocks.contains(&bf) {
            (bt, bf, true)
        } else if loop_blocks.contains(&bf) && !loop_blocks.contains(&bt) {
            (bf, bt, false)
        } else {
            return None;
        };
    if want_cont_target.is_some_and(|w| w != cont_bb) {
        return None;
    }

    let cinst = def_inst(func, cond)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let mut pred = ICmpPred::from_u16(cinst.aux)?;
    if !cont_on_true {
        pred = invert_pred(pred);
    }
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return None;
    }
    let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let bound = if lhs == iv && matches!(pred, ICmpPred::Ne | ICmpPred::Ult) {
        rhs
    } else if rhs == iv && matches!(pred, ICmpPred::Ne | ICmpPred::Ugt) {
        lhs
    } else {
        return None;
    };
    if func.value_type(bound) != Some(want_ty) || !is_loop_inv(func, dom, hdr, bound) {
        return None;
    }
    Some((bound, cont_bb, eof_exit))
}

fn eval_scalar(
    func: &Function,
    module: Option<&Module>,
    v: ValueId,
    byte_val: ValueId,
    b: u8,
    memo: &mut FxHashMap<ValueId, (u128, u8)>,
    depth: u8,
) -> Option<(u128, u8)> {
    if depth > 24 {
        return None;
    }
    if v == byte_val {
        return Some((u128::from(b), 8));
    }
    if let Some(&cached) = memo.get(&v) {
        return Some(cached);
    }
    if let Some((c, w)) = const_int_of(func, v) {
        let res = (mask_bits(c, w), w);
        memo.insert(v, res);
        return Some(res);
    }
    let inst = def_inst(func, v)?;
    let out_w = func.value_type(v)?.int_bits()?;
    let ops = func.inst_raw_operands(&inst);
    let mut ev = |raw: u32| eval_scalar(func, module, ValueId::new(raw), byte_val, b, memo, depth + 1);
    let res: (u128, u8) = match inst.op {
        Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
            rodata::eval_rodata_int(func, module, ValueId::new(*ops.first()?), out_w, |idx| {
                eval_scalar(func, module, idx, byte_val, b, memo, depth + 2)
            })?
        }
        Opcode::ZExt if ops.len() == 1 => {
            let (x, xw) = ev(ops[0])?;
            (mask_bits(x, xw), out_w)
        }
        Opcode::SExt if ops.len() == 1 => {
            let (x, xw) = ev(ops[0])?;
            let sx = sign_extend_bits(x, xw) as u128;
            (mask_bits(sx, out_w), out_w)
        }
        Opcode::Trunc if ops.len() == 1 => {
            let (x, _) = ev(ops[0])?;
            (mask_bits(x, out_w), out_w)
        }
        Opcode::Not if ops.len() == 1 => {
            let (x, _) = ev(ops[0])?;
            (mask_bits(!x, out_w), out_w)
        }
        Opcode::Neg if ops.len() == 1 => {
            let (x, _) = ev(ops[0])?;
            (mask_bits(0u128.wrapping_sub(x), out_w), out_w)
        }
        Opcode::Add if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            (mask_bits(x.wrapping_add(y), out_w), out_w)
        }
        Opcode::Sub if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            (mask_bits(x.wrapping_sub(y), out_w), out_w)
        }
        Opcode::Mul if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            (mask_bits(x.wrapping_mul(y), out_w), out_w)
        }
        Opcode::And if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            (mask_bits(x & y, out_w), out_w)
        }
        Opcode::Or if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            (mask_bits(x | y, out_w), out_w)
        }
        Opcode::Xor if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            (mask_bits(x ^ y, out_w), out_w)
        }
        Opcode::Shl if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            // Match AArch64 / WZIR shift semantics: reject out-of-range shift unless masked.
            let sh = (y & u128::from(out_w.max(32) - 1)) as u32;
            if y >= u128::from(out_w) {
                // Only safe when shift amount is proven in-range; bail on poison shift.
                return None;
            }
            (mask_bits(x.wrapping_shl(sh), out_w), out_w)
        }
        Opcode::LShr if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            // Note: SwitchBitTestPass may emit `LShr(mask64, shift)` before branching on
            // `shift < 64` (speculated `lsr x, x, x_sh` with mod-64 hardware semantics);
            // since `Select`/`And` guards out-of-range shifts via `shift < width`, match
            // AArch64 hardware `(y & (width - 1))` ONLY when `out_w` is 32 or 64.
            let sh = if y < u128::from(out_w) {
                y as u32
            } else if out_w == 64 || out_w == 32 {
                (y as u32) & (u32::from(out_w) - 1)
            } else {
                return None;
            };
            (mask_bits(mask_bits(x, out_w) >> sh, out_w), out_w)
        }
        Opcode::AShr if ops.len() >= 2 => {
            let ((x, _), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            if y >= u128::from(out_w) {
                return None;
            }
            let sx = sign_extend_bits(x, out_w);
            (mask_bits((sx >> (y as u32)) as u128, out_w), out_w)
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let ((x, xw), (y, _)) = (ev(ops[0])?, ev(ops[1])?);
            let ux = mask_bits(x, xw);
            let uy = mask_bits(y, xw);
            let sx = sign_extend_bits(ux, xw);
            let sy = sign_extend_bits(uy, xw);
            let hit = match pred {
                ICmpPred::Eq => ux == uy,
                ICmpPred::Ne => ux != uy,
                ICmpPred::Ult => ux < uy,
                ICmpPred::Ule => ux <= uy,
                ICmpPred::Ugt => ux > uy,
                ICmpPred::Uge => ux >= uy,
                ICmpPred::Slt => sx < sy,
                ICmpPred::Sle => sx <= sy,
                ICmpPred::Sgt => sx > sy,
                ICmpPred::Sge => sx >= sy,
            };
            (u128::from(hit), 1)
        }
        Opcode::Select if ops.len() >= 3 => {
            let (c, _) = ev(ops[0])?;
            let branch = if (c & 1) != 0 { ops[1] } else { ops[2] };
            let (val, _) = ev(branch)?;
            (mask_bits(val, out_w), out_w)
        }
        _ => return None,
    };
    memo.insert(v, res);
    Some(res)
}

/// Evaluates the loop's decision DAG starting at `load_bb` for every byte `0..=255`.
/// Returns `Some([bool; 256])` where `accept[b] == true` iff byte `b` reaches `latch`.
#[allow(clippy::too_many_arguments)]
fn eval_byte_predicate(
    func: &Function,
    module: Option<&Module>,
    hdr: BlockId,
    load_bb: BlockId,
    latch: BlockId,
    byte_val: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    cond_invs: &[(ValueId, ValueId)],
) -> Option<[bool; 256]> {
    let mut accept = [false; 256];
    let mut memo: FxHashMap<ValueId, (u128, u8)> = FxHashMap::default();
    let mut visited: Vec<BlockId> = Vec::with_capacity(MAX_LOOP_BLOCKS);

    for b in 0u8..=255 {
        memo.clear();
        visited.clear();
        let mut prev = BlockId::INVALID;
        let mut cur = load_bb;
        let mut decided = None;
        for _step in 0..MAX_EVAL_STEPS {
            if cur == latch {
                let ok = cond_invs.iter().all(|&(phi, from_latch)| {
                    rodata::cond_inv_preserved(
                        func, module, phi, from_latch, latch, prev, &visited, byte_val, b, &mut memo,
                    )
                });
                decided = Some(ok);
                break;
            }
            if !loop_blocks.contains(&cur) {
                decided = Some(false);
                break;
            }
            if cur != load_bb && (cur == hdr || visited.contains(&cur)) {
                return None;
            }
            // Evaluate leading `Phi`s inside the decision DAG (e.g. short-circuit ASCII
            // predicate merges such as `toml_parser::decode_unquoted_key`) using `prev`.
            if cur != load_bb {
                let mut phi_vals: Vec<(ValueId, (u128, u8))> = Vec::new();
                for iid in func.block_insts(cur) {
                    let pinst = func.insts[iid.index()];
                    if pinst.op != Opcode::Phi {
                        break;
                    }
                    if !pinst.result.is_valid() {
                        return None;
                    }
                    let inc_v = func
                        .phi_incomings(&pinst)
                        .into_iter()
                        .find_map(|(p, v)| (p == prev).then_some(v))?;
                    if let Some(ev) = eval_scalar(func, module, inc_v, byte_val, b, &mut memo, 0) {
                        phi_vals.push((pinst.result, ev));
                    }
                }
                for (res, ev) in phi_vals {
                    memo.insert(res, ev);
                }
            }
            visited.push(cur);
            let last = func.blocks[cur.index()].last_inst;
            if last.is_invalid() {
                return None;
            }
            let term = func.insts[last.index()];
            let tops = func.inst_raw_operands(&term);
            let next = match term.op {
                Opcode::Jump if !tops.is_empty() => BlockId::new(tops[0]),
                Opcode::Branch if tops.len() >= 3 => {
                    let (cv, _) =
                        eval_scalar(func, module, ValueId::new(tops[0]), byte_val, b, &mut memo, 0)?;
                    if (cv & 1) != 0 {
                        BlockId::new(tops[1])
                    } else {
                        BlockId::new(tops[2])
                    }
                }
                Opcode::Switch if tops.len() >= 2 => {
                    let (sv, sw) =
                        eval_scalar(func, module, ValueId::new(tops[0]), byte_val, b, &mut memo, 0)?;
                    let default_bb = BlockId::new(tops[1]);
                    let sd = func.aux_switches.get(term.aux as usize)?;
                    let key = mask_bits(sv, sw);
                    sd.cases
                        .iter()
                        .find(|&&(cv, _)| mask_bits(cv, sw) == key)
                        .map_or(default_bb, |&(_, tgt)| tgt)
                }
                _ => return None,
            };
            prev = cur;
            cur = next;
        }
        accept[usize::from(b)] = decided?;
    }
    Some(accept)
}

fn build_simd_plan(accept: &[bool; 256]) -> Option<SimdPredPlan> {
    let accept_cnt = accept.iter().filter(|&&x| x).count();
    if accept_cnt == 0 || accept_cnt == 256 {
        return None;
    }

    let bad: Vec<u8> = (0u8..=255).filter(|&b| !accept[usize::from(b)]).collect();
    if bad.len() <= 3 {
        let mut arr = [0u8; 3];
        for (i, &b) in bad.iter().enumerate() {
            arr[i] = b;
        }
        return Some(SimdPredPlan::BadBytes(arr, bad.len() as u8));
    }

    // Check single contiguous accept range `[lo..=hi]`.
    let good: Vec<u8> = (0u8..=255).filter(|&b| accept[usize::from(b)]).collect();
    let (glo, ghi) = (*good.first()?, *good.last()?);
    if usize::from(ghi) - usize::from(glo) + 1 == good.len() {
        return Some(SimdPredPlan::GoodRange { lo: glo, hi: ghi });
    }

    // Check 1 contiguous reject range + 0..=2 extra reject bytes (e.g. JSON `< 0x20 | '"' | '\\'`).
    let mut bad_runs: Vec<(u8, u8)> = Vec::new();
    let mut i = 0usize;
    while i < bad.len() {
        let start = bad[i];
        let mut end = start;
        while i + 1 < bad.len() && bad[i + 1] == end + 1 {
            i += 1;
            end = bad[i];
        }
        bad_runs.push((start, end));
        i += 1;
    }
    if bad_runs.len() <= 3 {
        let mut main_run: Option<(u8, u8)> = None;
        let mut extra = [0u8; 2];
        let mut n_extra = 0u8;
        let mut ok = true;
        for &(rlo, rhi) in &bad_runs {
            if rlo == rhi && n_extra < 2 && main_run.is_some() {
                extra[usize::from(n_extra)] = rlo;
                n_extra += 1;
            } else if main_run.is_none() {
                main_run = Some((rlo, rhi));
            } else if rlo == rhi && n_extra < 2 {
                extra[usize::from(n_extra)] = rlo;
                n_extra += 1;
            } else {
                ok = false;
                break;
            }
        }
        if ok && let Some((lo, hi)) = main_run {
            return Some(SimdPredPlan::BadRangePlus { lo, hi, extra, n_extra });
        }
    }

    build_ascii_plan(accept)
}

fn build_ascii_plan(accept: &[bool; 256]) -> Option<SimdPredPlan> {
    let hi_accept = (128u8..=255).filter(|&b| accept[usize::from(b)]).count();
    let mut hi_tbl = [0u8; 16];
    for (h, slot) in hi_tbl.iter_mut().enumerate().take(8) {
        *slot = 1u8 << h;
    }
    if hi_accept == 0 {
        let mut lo_tbl = [0u8; 16];
        for b in 0u8..128 {
            if accept[usize::from(b)] {
                lo_tbl[usize::from(b & 0x0f)] |= 1u8 << (b >> 4);
            }
        }
        // Prefer `cmtst.16b` without `mvn.16b` by negating `lo_tbl` and setting `hi_tbl[8..16]=0xff`
        // whenever every low-nibble column has at least one rejected ASCII byte (so `b >= 128`
        // yields `neg_lo[b&15] & 0xff != 0`, always rejected).
        let mut neg_lo = [0u8; 16];
        for k in 0..16 {
            neg_lo[k] = !lo_tbl[k];
        }
        if neg_lo.iter().all(|&m| m != 0) {
            for entry in &mut hi_tbl[8..16] {
                *entry = 0xff;
            }
            return Some(SimdPredPlan::AsciiRejectLut { lo_tbl: neg_lo, hi_tbl });
        }
        return Some(SimdPredPlan::AsciiAcceptLut { lo_tbl, hi_tbl });
    }
    if hi_accept == 128 {
        let mut lo_tbl = [0u8; 16];
        for b in 0u8..128 {
            if !accept[usize::from(b)] {
                lo_tbl[usize::from(b & 0x0f)] |= 1u8 << (b >> 4);
            }
        }
        return Some(SimdPredPlan::AsciiRejectLut { lo_tbl, hi_tbl });
    }
    None
}

fn match_byte_class_loop(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<ByteClassLoop> {
    if !lp.children.is_empty() || lp.blocks.len() < 2 || lp.blocks.len() > MAX_LOOP_BLOCKS {
        return None;
    }
    let [latch] = *lp.latches.as_slice() else {
        return None;
    };
    let hdr = lp.header;
    if latch == hdr
        || hdr.index() == 0
        || func.blocks[hdr.index()].cold
        || func.blocks.len() > MAX_SCAN_BLOCKS
    {
        return None;
    }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() < 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    let outside_preds: Vec<BlockId> = hdr_preds
        .iter()
        .copied()
        .filter(|&p| p != latch)
        .collect();
    if outside_preds.is_empty() || outside_preds.iter().any(|p| loop_blocks.contains(p)) {
        return None;
    }
    // Require outside preds to end in Jump or Branch (clean edge redirection).
    for &op in &outside_preds {
        let last = func.blocks[op.index()].last_inst;
        if last.is_invalid()
            || !matches!(
                func.insts[last.index()].op,
                Opcode::Jump | Opcode::Branch | Opcode::Switch
            )
        {
            return None;
        }
    }

    // Reject any loop exceeding the per-loop instruction cap or containing side effects,
    // calls, stores, or existing vector ops.
    let mut scalar_insts = 0usize;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid()
                && func.value_type(inst.result).is_some_and(|t| t.is_vec())
            {
                return None;
            }
            match inst.op {
                Opcode::Phi | Opcode::Branch | Opcode::Jump | Opcode::Switch => {}
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
                    if func.value_type(inst.result) != Some(TypeId::I8)
                        && !rodata::is_rodata_const_int_load(func, module, &inst)
                    {
                        return None;
                    }
                }
                op if is_pure_op(op) => {}
                _ => return None,
            }
            if !matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                scalar_insts += 1;
                if scalar_insts > MAX_LOOP_INSTS {
                    return None;
                }
            }
        }
    }

    // Collect all `hdr` Phis and verify each has a latch incoming and exact outside preds.
    let mut hdr_phis: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        if incs.len() != outside_preds.len() + 1 {
            return None;
        }
        let (_, from_latch) = incs.iter().copied().find(|&(p, _)| p == latch)?;
        for &op in &outside_preds {
            if !incs.iter().any(|&(p, _)| p == op) {
                return None;
            }
        }
        hdr_phis.push((iid, inst.result, from_latch));
    }
    if hdr_phis.is_empty() {
        return None;
    }

    // Determine whether bottom-tested (`hdr` has the cursor load) or top-tested (`hdr` checks bound).
    let find_cursor_load = |bb: BlockId| -> Option<(ValueId, ValueId)> {
        let mut found: Option<(ValueId, ValueId)> = None;
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Load || func.value_type(inst.result) != Some(TypeId::I8) {
                continue;
            }
            let ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
            // Skip rodata LUT loads; keep cursor load.
            if let Some(pinst) = def_inst(func, ptr)
                && pinst.op == Opcode::PtrOffset
                && resolve_rodata_ptr(func, ValueId::new(func.inst_raw_operands(&pinst)[0])).is_some()
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some((inst.result, ptr));
        }
        found
    };

    let (is_top_tested, load_bb, byte_val, load_ptr, cursor_iv) =
        if let Some((bval, lptr)) = find_cursor_load(hdr) {
            // Bottom-tested: match cursor IV from `lptr`, bound in `latch`.
            let cursor = if let Some(&(piid, pphi, pnext)) =
                hdr_phis.iter().find(|&&(_, r, _)| r == lptr)
                && func.value_type(pphi) == Some(TypeId::PTR)
                && match_step_ptr_1(func, pnext, pphi)
            {
                let (end_ptr, _, _) =
                    match_bound_branch(func, dom, hdr, latch, pnext, TypeId::PTR, &loop_blocks, Some(hdr))?;
                CursorIv::Ptr {
                    ptr_phi_iid: piid,
                    ptr_phi: pphi,
                    ptr_next: pnext,
                    end_ptr,
                }
            } else if let Some(pinst) = def_inst(func, lptr)
                && pinst.op == Opcode::PtrOffset
                && func.inst_raw_operands(&pinst).len() >= 2
            {
                let pops = func.inst_raw_operands(&pinst);
                let (base_ptr, idx_v) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
                if !is_loop_inv(func, dom, hdr, base_ptr)
                    || func.value_type(idx_v) != Some(TypeId::I64)
                {
                    return None;
                }
                let &(iiid, iphi, inext) = hdr_phis.iter().find(|&&(_, r, _)| r == idx_v)?;
                if !match_step_int(func, inext, iphi, 1) {
                    return None;
                }
                let (len_val, _, _) =
                    match_bound_branch(func, dom, hdr, latch, inext, TypeId::I64, &loop_blocks, Some(hdr))?;
                CursorIv::Idx {
                    base_ptr,
                    idx_phi_iid: iiid,
                    idx_phi: iphi,
                    idx_next: inext,
                    len_val,
                }
            } else {
                return None;
            };
            (false, hdr, bval, lptr, cursor)
        } else {
            // Top-tested: `hdr` checks `iv < bound`, `latch` unconditionally jumps to `hdr`.
            let lterm = func.blocks[latch.index()].last_inst;
            if lterm.is_invalid()
                || func.insts[lterm.index()].op != Opcode::Jump
                || func.inst_raw_operands(&func.insts[lterm.index()]).first().copied()
                    != Some(hdr.raw())
            {
                return None;
            }
            let mut matched_top = None;
            for &(piid, phi, next) in &hdr_phis {
                if func.value_type(phi) == Some(TypeId::PTR)
                    && match_step_ptr_1(func, next, phi)
                    && let Some((end_ptr, lbb, _)) =
                        match_bound_branch(func, dom, hdr, hdr, phi, TypeId::PTR, &loop_blocks, None)
                    && cfg_info.preds(lbb) == [hdr]
                    && let Some((bval, lptr)) = find_cursor_load(lbb)
                    && lptr == phi
                {
                    matched_top = Some((
                        lbb,
                        bval,
                        lptr,
                        CursorIv::Ptr {
                            ptr_phi_iid: piid,
                            ptr_phi: phi,
                            ptr_next: next,
                            end_ptr,
                        },
                    ));
                    break;
                }
                if func.value_type(phi) == Some(TypeId::I64)
                    && match_step_int(func, next, phi, 1)
                    && let Some((len_val, lbb, _)) =
                        match_bound_branch(func, dom, hdr, hdr, phi, TypeId::I64, &loop_blocks, None)
                    && cfg_info.preds(lbb) == [hdr]
                    && let Some((bval, lptr)) = find_cursor_load(lbb)
                    && let Some(pinst) = def_inst(func, lptr)
                    && pinst.op == Opcode::PtrOffset
                    && func.inst_raw_operands(&pinst).len() >= 2
                {
                    let pops = func.inst_raw_operands(&pinst);
                    let base_ptr = ValueId::new(pops[0]);
                    if ValueId::new(pops[1]) == phi && is_loop_inv(func, dom, hdr, base_ptr) {
                        matched_top = Some((
                            lbb,
                            bval,
                            lptr,
                            CursorIv::Idx {
                                base_ptr,
                                idx_phi_iid: piid,
                                idx_phi: phi,
                                idx_next: next,
                                len_val,
                            },
                        ));
                        break;
                    }
                }
            }
            let (lbb, bval, lptr, cursor) = matched_top?;
            (true, lbb, bval, lptr, cursor)
        };
    let _ = load_ptr;

    let cursor_phi = match cursor_iv {
        CursorIv::Ptr { ptr_phi, .. } => ptr_phi,
        CursorIv::Idx { idx_phi, .. } => idx_phi,
    };

    // Classify all auxiliary `hdr` Phis.
    let mut aux_ivs: Vec<(InstId, ValueId, ValueId, AuxIvKind)> = Vec::new();
    let mut cond_invs: Vec<(ValueId, ValueId)> = Vec::new();
    for &(piid, phi, from_latch) in &hdr_phis {
        if phi == cursor_phi {
            continue;
        }
        let kind = if from_latch == phi {
            AuxIvKind::Invariant
        } else if func.value_type(phi) == Some(TypeId::PTR) && match_step_ptr_1(func, from_latch, phi)
        {
            AuxIvKind::PtrAddOne
        } else if match_step_int(func, from_latch, phi, 1) {
            AuxIvKind::AddOne
        } else if match_step_int(func, from_latch, phi, -1) {
            AuxIvKind::SubOne
        } else if rodata::is_cond_invariant_latch_val(func, phi, from_latch, &loop_blocks) {
            cond_invs.push((phi, from_latch));
            AuxIvKind::CondInvariant
        } else {
            return None;
        };
        aux_ivs.push((piid, phi, from_latch, kind));
    }

    // Exhaustively evaluate the byte predicate across all 256 byte values.
    let accept =
        eval_byte_predicate(func, module, hdr, load_bb, latch, byte_val, &loop_blocks, &cond_invs)?;
    let plan = build_simd_plan(&accept)?;
    let has_cond_inv = !cond_invs.is_empty();
    let mut matched = ByteClassLoop {
        short_eof: None,
        short_hit: None,
        byte_val,
        hdr,
        latch,
        is_top_tested,
        outside_preds,
        cursor: cursor_iv,
        aux_ivs,
        plan,
        scalar_insts,
    };
    if !is_top_tested {
        matched.short_eof = byte_class_simd_short::clean_eof(func, cfg_info, dom, &loop_blocks, &matched);
    }
    if !has_cond_inv {
        matched.short_hit = byte_class_simd_short::clean_hit(func, cfg_info, dom, &loop_blocks, &matched);
    }
    Some(matched)
}

fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    vflags: ValueFlags,
) -> (InstId, ValueId) {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, vflags);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = iid.raw();
    (iid, vid)
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_const_vec16(func: &mut Function, bb: BlockId, b16: [u8; 16]) -> ValueId {
    let mut bytes = [0u8; 64];
    bytes[..16].copy_from_slice(&b16);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len: 16 });
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, TypeId::V128_I8, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_term(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn add_phi_inc(func: &mut Function, phi_iid: InstId, pred: BlockId, val: ValueId) {
    let mut incs = func.phi_incomings(&func.insts[phi_iid.index()]);
    incs.push((pred, val));
    let mut words = Vec::with_capacity(incs.len() * 2);
    for (p, v) in incs {
        words.push(p.raw());
        words.push(v.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_iid.index()].ops_start = ops_start;
    func.insts[phi_iid.index()].ops_len = ops_len;
}

fn apply_byte_class_simd(func: &mut Function, m: &ByteClassLoop) {
    let hdr = m.hdr;
    if let Some(ref sh) = m.short_hit {
        byte_class_simd_short::materialize_short_hit_lcssa(func, sh);
    }

    // 1. Create a single preheader merging all outside predecessors of `hdr`, and peel
    //    `PEEL_BYTES` scalar iteration(s) on `m.latch -> simd_trip4` for cheap predicates.
    //    Skip the 4-byte scalar peel when `full` covers EOF and the predicate is an ASCII LUT
    //    (`>= 5` insts/byte) or `BadRangePlus` (`>= 6` insts/byte), or expensive `!full` LUTs.
    let full = m.is_top_tested || m.short_eof.is_some();
    let zero_peel = match m.plan {
        SimdPredPlan::AsciiAcceptLut { .. } | SimdPredPlan::AsciiRejectLut { .. } => {
            m.scalar_insts >= if full { 5 } else { 10 }
        }
        SimdPredPlan::BadRangePlus { .. } => full && m.scalar_insts >= 6,
        _ => false,
    };
    let pre_bb = func.create_block();
    let simd_trip4 = if zero_peel {
        BlockId::INVALID
    } else {
        func.create_block()
    };
    let simd_guard = func.create_block();
    let simd_guard_len = func.create_block();
    let simd_setup = func.create_block();
    let simd_loop = func.create_block();
    let simd_step = func.create_block();
    let simd_hit = func.create_block();
    let simd_tail = func.create_block();

    let hdr_phi_iids: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
        .collect();

    let mut init_val_of: FxHashMap<InstId, ValueId> = FxHashMap::default();
    let mut latch_val_of: FxHashMap<InstId, ValueId> = FxHashMap::default();
    for &piid in &hdr_phi_iids {
        let inst = func.insts[piid.index()];
        let ty = func.value_type(inst.result).unwrap();
        let incs = func.phi_incomings(&inst);
        let out_incs: Vec<(BlockId, ValueId)> = incs
            .iter()
            .copied()
            .filter(|&(p, _)| p != m.latch)
            .collect();
        let latch_val = incs.iter().find(|&&(p, _)| p == m.latch).unwrap().1;
        let init_v = if out_incs.len() == 1 {
            out_incs[0].1
        } else {
            let mut words = Vec::with_capacity(out_incs.len() * 2);
            for (p, v) in &out_incs {
                words.push(p.raw());
                words.push(v.raw());
            }
            append_val(func, pre_bb, Opcode::Phi, ty, &words, 0, ValueFlags::NONE).1
        };
        init_val_of.insert(piid, init_v);
        latch_val_of.insert(piid, latch_val);
        let (ops_start, ops_len) = if zero_peel {
            func.push_operands(&[m.latch.raw(), latch_val.raw()])
        } else {
            func.push_operands(&[
                pre_bb.raw(),
                init_v.raw(),
                simd_trip4.raw(),
                latch_val.raw(),
            ])
        };
        func.insts[piid.index()].ops_start = ops_start;
        func.insts[piid.index()].ops_len = ops_len;
    }
    for &op in &m.outside_preds {
        replace_terminator_target(func, op, hdr, pre_bb);
    }
    if zero_peel {
        append_term(func, pre_bb, Opcode::Jump, &[simd_guard.raw()]);
    } else {
        replace_terminator_target(func, m.latch, hdr, simd_trip4);
        let c_peel = append_const_int(func, pre_bb, TypeId::I64, PEEL_BYTES);
        let (trip4, cursor_next) = match m.cursor {
            CursorIv::Ptr { ptr_phi_iid, ptr_next, .. } => {
                let init_p = init_val_of[&ptr_phi_iid];
                let t4 = append_val(
                    func,
                    pre_bb,
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[init_p.raw(), c_peel.raw()],
                    0,
                    ValueFlags::NONE,
                )
                .1;
                (t4, ptr_next)
            }
            CursorIv::Idx { idx_phi_iid, idx_next, .. } => {
                let init_i = init_val_of[&idx_phi_iid];
                let t4 = append_val(
                    func,
                    pre_bb,
                    Opcode::Add,
                    TypeId::I64,
                    &[init_i.raw(), c_peel.raw()],
                    0,
                    ValueFlags::NONE,
                )
                .1;
                (t4, idx_next)
            }
        };
        append_term(func, pre_bb, Opcode::Jump, &[hdr.raw()]);

        // 2. `simd_trip4` on the `latch -> hdr` backedge: triggers SIMD AT MOST ONCE on byte 4.
        let is_trip4 = append_val(
            func,
            simd_trip4,
            Opcode::ICmp,
            TypeId::I1,
            &[cursor_next.raw(), trip4.raw()],
            ICmpPred::Eq as u16,
            ValueFlags::NONE,
        )
        .1;
        append_term(
            func,
            simd_trip4,
            Opcode::Branch,
            &[is_trip4.raw(), simd_guard.raw(), hdr.raw()],
        );
    }

    let entry_val_of = if zero_peel {
        &init_val_of
    } else {
        &latch_val_of
    };

    // When `full`, overlapping 4..=16B paths and the >=17B overlapping tail cover
    // the full range without falling back to the scalar loop on EOF.
    let threshold: u128 = 17;

    // 3. `simd_guard`: wrap-safe `cur_start < end` -> `simd_guard_len` else `hdr`.
    let (start_ptr, end_ptr_opt, idx_start_opt) = match m.cursor {
        CursorIv::Ptr { ptr_phi_iid, end_ptr, .. } => (entry_val_of[&ptr_phi_iid], Some(end_ptr), None),
        CursorIv::Idx { base_ptr, idx_phi_iid, len_val, .. } => {
            let idx_entry = entry_val_of[&idx_phi_iid];
            let sp = append_val(
                func,
                simd_guard,
                Opcode::PtrOffset,
                TypeId::PTR,
                &[base_ptr.raw(), idx_entry.raw()],
                0,
                ValueFlags::NONE,
            )
            .1;
            (sp, None, Some((idx_entry, len_val)))
        }
    };
    let ordered = match idx_start_opt {
        Some((idx_st, len_val)) => append_val(
            func,
            simd_guard,
            Opcode::ICmp,
            TypeId::I1,
            &[idx_st.raw(), len_val.raw()],
            ICmpPred::Ult as u16,
            ValueFlags::NONE,
        )
        .1,
        None => append_val(
            func,
            simd_guard,
            Opcode::ICmp,
            TypeId::I1,
            &[start_ptr.raw(), end_ptr_opt.unwrap().raw()],
            ICmpPred::Ult as u16,
            ValueFlags::NONE,
        )
        .1,
    };
    append_term(
        func,
        simd_guard,
        Opcode::Branch,
        &[ordered.raw(), simd_guard_len.raw(), hdr.raw()],
    );

    // 4. `simd_guard_len`: `rem >= threshold` -> `simd_setup` else `hdr`.
    let start_int = append_val(
        func,
        simd_guard_len,
        Opcode::PtrToInt,
        TypeId::I64,
        &[start_ptr.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let rem = match idx_start_opt {
        Some((idx_st, len_val)) => append_val(
            func,
            simd_guard_len,
            Opcode::Sub,
            TypeId::I64,
            &[len_val.raw(), idx_st.raw()],
            0,
            ValueFlags::NONE,
        )
        .1,
        None => {
            let end_int = append_val(
                func,
                simd_guard_len,
                Opcode::PtrToInt,
                TypeId::I64,
                &[end_ptr_opt.unwrap().raw()],
                0,
                ValueFlags::NONE,
            )
            .1;
            append_val(
                func,
                simd_guard_len,
                Opcode::Sub,
                TypeId::I64,
                &[end_int.raw(), start_int.raw()],
                0,
                ValueFlags::NONE,
            )
            .1
        }
    };
    byte_class_simd_short::emit_short_neon_paths(
        func, m, simd_guard_len, simd_setup, threshold, zero_peel,
        start_ptr, rem, &hdr_phi_iids, entry_val_of,
    );
    for &piid in &hdr_phi_iids {
        add_phi_inc(func, piid, simd_guard, entry_val_of[&piid]);
    }

    // 5. `simd_setup`: materialize vector constants & `vec_limit = start_ptr + (rem - span_sub)`.
    let c_16 = append_const_int(func, simd_setup, TypeId::I64, 16);
    let span_sub = if full { c_16 } else { append_const_int(func, simd_setup, TypeId::I64, threshold) };
    let span = append_val(
        func,
        simd_setup,
        Opcode::Sub,
        TypeId::I64,
        &[rem.raw(), span_sub.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let vec_limit = append_val(
        func,
        simd_setup,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[start_ptr.raw(), span.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let c_zero16 = append_const_int(func, simd_setup, TypeId::I16, 0);
    let consts = byte_class_simd_short::emit_plan_consts(func, simd_setup, m.plan);
    append_term(func, simd_setup, Opcode::Jump, &[simd_loop.raw()]);

    // 4. `simd_loop`: load 16B, test byte class, `VecMovemask` -> `shrn.8b #4; fmov; cbnz`.
    let (cur_phi_iid, cur_ptr) = append_val(
        func,
        simd_loop,
        Opcode::Phi,
        TypeId::PTR,
        &[simd_setup.raw(), start_ptr.raw()],
        0,
        ValueFlags::NONE,
    );
    let vec_v = append_val(
        func,
        simd_loop,
        Opcode::Load,
        TypeId::V128_I8,
        &[cur_ptr.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let bad_vec = byte_class_simd_short::emit_bad_mask_vec(func, simd_loop, vec_v, &consts);
    let mask = append_val(
        func,
        simd_loop,
        Opcode::VecMovemask,
        TypeId::I16,
        &[bad_vec.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let has_hit = append_val(
        func,
        simd_loop,
        Opcode::ICmp,
        TypeId::I1,
        &[mask.raw(), c_zero16.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;
    let simd_loop_hit = if full { func.create_block() } else { simd_hit };
    append_term(
        func,
        simd_loop,
        Opcode::Branch,
        &[has_hit.raw(), simd_loop_hit.raw(), simd_step.raw()],
    );

    // 5. `simd_step`: advance by 16 and loop while `next_ptr <= vec_limit`.
    let next_ptr = append_val(
        func,
        simd_step,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[cur_ptr.raw(), c_16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    add_phi_inc(func, cur_phi_iid, simd_step, next_ptr);
    let cont = append_val(
        func,
        simd_step,
        Opcode::ICmp,
        TypeId::I1,
        &[next_ptr.raw(), vec_limit.raw()],
        (if full { ICmpPred::Ult } else { ICmpPred::Ule }) as u16,
        ValueFlags::NONE,
    )
    .1;
    append_term(
        func,
        simd_step,
        Opcode::Branch,
        &[cont.raw(), simd_loop.raw(), simd_tail.raw()],
    );

    // Helper: materialize updated `(cursor_val, aux_vals)` at `bb` given byte count `advanced`
    // relative to the SIMD entry state (`entry_val_of`).
    let emit_updated_ivs = |func: &mut Function,
                            bb: BlockId,
                            final_ptr: ValueId,
                            advanced: ValueId|
     -> (ValueId, Vec<(InstId, ValueId)>) {
        let cursor_val = match m.cursor {
            CursorIv::Ptr { .. } => final_ptr,
            CursorIv::Idx { idx_phi_iid, .. } => append_val(
                func,
                bb,
                Opcode::Add,
                TypeId::I64,
                &[entry_val_of[&idx_phi_iid].raw(), advanced.raw()],
                0,
                ValueFlags::NONE,
            )
            .1,
        };
        let mut aux_out = Vec::with_capacity(m.aux_ivs.len());
        for &(piid, phi, _, kind) in &m.aux_ivs {
            let base_v = entry_val_of[&piid];
            let ty = func.value_type(phi).unwrap();
            let updated = match kind {
                AuxIvKind::Invariant | AuxIvKind::CondInvariant => base_v,
                AuxIvKind::PtrAddOne => append_val(
                    func,
                    bb,
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[base_v.raw(), advanced.raw()],
                    0,
                    ValueFlags::NONE,
                )
                .1,
                AuxIvKind::AddOne | AuxIvKind::SubOne => {
                    let delta = if ty == TypeId::I64 {
                        advanced
                    } else {
                        append_val(
                            func,
                            bb,
                            Opcode::Trunc,
                            ty,
                            &[advanced.raw()],
                            0,
                            ValueFlags::NONE,
                        )
                        .1
                    };
                    let op = if matches!(kind, AuxIvKind::AddOne) {
                        Opcode::Add
                    } else {
                        Opcode::Sub
                    };
                    append_val(func, bb, op, ty, &[base_v.raw(), delta.raw()], 0, ValueFlags::NONE).1
                }
            };
            aux_out.push((piid, updated));
        }
        (cursor_val, aux_out)
    };

    // 6. `simd_hit`: `hit_ptr` (with per-predecessor `Ctz` when `full` so `VecMovemask`
    // stays off any `Phi` and lowers to 2-inst `shrn.8b; fmov` on AArch64), jump to `hdr`.
    let hit_ptr = if full {
        byte_class_simd_short::emit_full_simd_tail(
            func, m, simd_loop_hit, simd_tail, simd_hit, cur_ptr, mask, rem, vec_limit, c_zero16,
            &consts, entry_val_of,
        )
    } else {
        let lane16 = append_val(
            func, simd_hit, Opcode::Ctz, TypeId::I16, &[mask.raw()], 0, ValueFlags::NONE,
        ).1;
        let lane_off = append_val(
            func, simd_hit, Opcode::ZExt, TypeId::I64, &[lane16.raw()], 0, ValueFlags::NONE,
        ).1;
        append_val(
            func, simd_hit, Opcode::PtrOffset, TypeId::PTR, &[cur_ptr.raw(), lane_off.raw()], 0,
            ValueFlags::NONE,
        ).1
    };
    let hit_int = append_val(
        func,
        simd_hit,
        Opcode::PtrToInt,
        TypeId::I64,
        &[hit_ptr.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hit_adv = append_val(
        func,
        simd_hit,
        Opcode::Sub,
        TypeId::I64,
        &[hit_int.raw(), start_int.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let (hit_cursor, hit_aux) = emit_updated_ivs(func, simd_hit, hit_ptr, hit_adv);
    let cursor_phi_iid = match m.cursor {
        CursorIv::Ptr { ptr_phi_iid, .. } => ptr_phi_iid,
        CursorIv::Idx { idx_phi_iid, .. } => idx_phi_iid,
    };
    if let Some(ref sh) = m.short_hit {
        byte_class_simd_short::wire_short_hit(func, m, simd_hit, sh, hit_ptr, hit_cursor, &hit_aux);
    } else {
        append_term(func, simd_hit, Opcode::Jump, &[hdr.raw()]);
        add_phi_inc(func, cursor_phi_iid, simd_hit, hit_cursor);
        for (piid, val) in hit_aux {
            add_phi_inc(func, piid, simd_hit, val);
        }
    }

    if full {
        return;
    }
    // 7. `simd_tail`: advance by `next_ptr - start_ptr` and transfer to `hdr` for the scalar tail.
    let tail_int = append_val(
        func,
        simd_tail,
        Opcode::PtrToInt,
        TypeId::I64,
        &[next_ptr.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let tail_adv = append_val(
        func,
        simd_tail,
        Opcode::Sub,
        TypeId::I64,
        &[tail_int.raw(), start_int.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let (tail_cursor, tail_aux) = emit_updated_ivs(func, simd_tail, next_ptr, tail_adv);
    append_term(func, simd_tail, Opcode::Jump, &[hdr.raw()]);
    add_phi_inc(func, cursor_phi_iid, simd_tail, tail_cursor);
    for (piid, val) in tail_aux {
        add_phi_inc(func, piid, simd_tail, val);
    }
}

/// Runs general 16-byte AArch64 NEON byte-class scan loop vectorization on `func`.
pub(crate) fn run_byte_class_simd(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || func.meta.cold
        || func.blocks.len() < 3
    {
        return false;
    }
    let mut changed = false;
    if byte_lut_simd::run_byte_lut_simd(func, module, cfg, analyses) {
        func.recompute_cfg();
        analyses.invalidate(crate::pipeline::PreservedAnalyses::NONE);
        changed = true;
    }
    if func.blocks.len() > MAX_SCAN_BLOCKS {
        return changed;
    }
    // Fast O(I) reject: must have at least one non-volatile `i8` Load and stay within budget.
    let mut byte_loads = 0;
    let mut has_global = false;
    let mut has_bitset = false;
    let mut non_cold_insts = 0usize;
    for bi in 0..func.blocks.len() {
        let is_cold = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load
                && !inst.flags.contains(InstFlags::VOLATILE)
                && inst.result.is_valid()
                && func.value_type(inst.result) == Some(TypeId::I8)
            {
                byte_loads += 1;
            }
            has_global |= inst.op == Opcode::AddrOfGlobal;
            if inst.op == Opcode::LShr
                && func.value_type(inst.result) == Some(TypeId::I64)
                && let Some(&word) = func.inst_raw_operands(&inst).first()
                && def_inst(func, ValueId::new(word)).is_some_and(|i| i.op == Opcode::Select)
            {
                has_bitset = true;
            }
            if !is_cold
                && !matches!(
                    inst.op,
                    Opcode::Phi
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                        | Opcode::ConstFloat
                        | Opcode::ConstUndef
                        | Opcode::ConstPoison
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                )
            {
                non_cold_insts += 1;
                if non_cold_insts > MAX_BITSET_INSTS {
                    return changed;
                }
            }
        }
    }
    if byte_loads == 0 {
        return changed;
    }
    // ByteMembership normally runs later. Expose its two-word predicate now
    // when an inner slice search may be hiding an outer byte scan.
    if byte_loads >= 2 && has_global && module.is_some() && cfg.level == OptLevel::Aggressive
        && analyses.loop_forest(func).loops.iter().any(|lp| {
            !lp.children.is_empty() && lp.blocks.len() <= MAX_LOOP_BLOCKS
        })
        && super::byte_membership::ByteMembershipPass
            .run(func, module, cfg, analyses)
            .is_ok_and(|p| p != PreservedAnalyses::ALL)
    {
        analyses.invalidate(PreservedAnalyses::NONE);
        // Remove the now-dead descriptor and membership loads before matching.
        let cleanup = super::DseAdcePass.run(func, module, cfg, analyses);
        analyses.invalidate(PreservedAnalyses::NONE);
        if cleanup.is_err() {
            return true;
        }
        has_bitset = true;
        changed = true;
    }
    if !has_bitset && non_cold_insts > MAX_NON_COLD_INSTS {
        return changed;
    }

    let allow_swizzle = crate::passes::multiversion_post_fp::x86_can_use_v3_simd(func, cfg);
    let mut transformed_hdrs: FxHashSet<BlockId> = FxHashSet::default();
    let max_loops = if func.blocks.len() > 64 { 2 } else { MAX_CLASS_LOOPS_PER_FN };
    for _ in 0..max_loops {
        let next_match = {
            let (cfg_info, dom, loops, cold_tiers) =
                analyses.cfg_dom_loops_cold_tiers(func, module);
            let mut found = None;
            for lp in &loops.loops {
                if lp.blocks.len() > utf8::MAX_BLOCKS
                    || transformed_hdrs.contains(&lp.header)
                    || func.blocks[lp.header.index()].cold
                    || cold_tiers.tier(lp.header) == Tier::Cold
                    || lp.blocks.iter().any(|&bb| {
                        func.block_insts(bb).any(|iid| {
                            matches!(
                                func.insts[iid.index()].op,
                                Opcode::VecMovemask | Opcode::VecSwizzle
                            )
                        })
                    })
                {
                    continue;
                }
                if let Some(m) = match_byte_class_loop(func, module, cfg_info, dom, lp)
                    .or_else(|| utf8::match_loop(func, module, cfg_info, dom, lp))
                    .filter(|m| {
                        allow_swizzle
                            || !matches!(
                                m.plan,
                                SimdPredPlan::AsciiAcceptLut { .. }
                                    | SimdPredPlan::AsciiRejectLut { .. }
                            )
                    })
                {
                    found = Some(m);
                    break;
                }
            }
            found
        };
        let Some(m) = next_match else {
            break;
        };
        transformed_hdrs.insert(m.hdr);
        apply_byte_class_simd(func, &m);
        func.recompute_cfg();
        analyses.invalidate(crate::pipeline::PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, OptLevel, TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    use crate::passes::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn form_urlencoded_ascii_byte_class_vectorizes_to_neon_tbl_and_matches_scalar() {
        check_scan(false);
        check_scan(true);
    }

    fn check_scan(top: bool) {
        // Mirrors `form_urlencoded::append_encoded`: skips bytes in
        // `{'*', '-', '.', '_', '0'..='9', 'A'..='Z', 'a'..='z'}` with parallel `idx` IV.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "scan_form_unencoded",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let eof;
        {
            let mut b = mb.build_function(f_id);
            let (base, len) = (b.param(0), b.param(1));
            let [entry, hdr, check_alpha, latch, exit_hit, exit_eof] =
                std::array::from_fn(|_| b.create_block());
            eof = exit_eof;

            b.switch_to_block(entry);
            let z = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let end = b.ptr_offset(base, len);
            let empty = b.icmp(ICmpPred::Eq, len, z);
            b.branch(empty, exit_eof, hdr);

            b.switch_to_block(hdr);
            let (p_phi, ptr) = b.phi(TypeId::PTR, &[(entry, base)]);
            let (i_phi, idx) = b.phi(TypeId::I64, &[(entry, z)]);
            if top {
                let body = b.create_block();
                let more = b.icmp(ICmpPred::Ne, ptr, end);
                b.branch(more, body, exit_eof);
                b.switch_to_block(body);
            }
            let ch = b.load(ptr, TypeId::I8, 1);
            // Digit check `'0'..='9'` OR `'*'` / `'-'` / `'.'` / `'_'`.
            let c30 = b.const_int(TypeId::I8, 0x30);
            let c9 = b.const_int(TypeId::I8, 9);
            let d_dig = b.binop(Opcode::Sub, InstFlags::NONE, ch, c30);
            let is_dig = b.icmp(ICmpPred::Ule, d_dig, c9);
            let c_us = b.const_int(TypeId::I8, b'_' as u128);
            let is_us = b.icmp(ICmpPred::Eq, ch, c_us);
            let is_fast = b.binop(Opcode::Or, InstFlags::NONE, is_dig, is_us);
            b.branch(is_fast, latch, check_alpha);

            b.switch_to_block(check_alpha);
            let c20 = b.const_int(TypeId::I8, 0x20);
            let c61 = b.const_int(TypeId::I8, 0x61);
            let c25 = b.const_int(TypeId::I8, 25);
            let low = b.binop(Opcode::Or, InstFlags::NONE, ch, c20);
            let da = b.binop(Opcode::Sub, InstFlags::NONE, low, c61);
            let is_alpha = b.icmp(ICmpPred::Ule, da, c25);
            b.branch(is_alpha, latch, exit_hit);

            b.switch_to_block(latch);
            let next_p = b.ptr_offset(ptr, one);
            let next_i = b.binop(Opcode::Add, InstFlags::NONE, idx, one);
            b.add_phi_incoming(p_phi, latch, next_p);
            b.add_phi_incoming(i_phi, latch, next_i);
            if top {
                b.jump(hdr);
            } else {
                let more = b.icmp(ICmpPred::Ne, next_p, end);
                b.branch(more, hdr, exit_eof);
            }

            b.switch_to_block(exit_hit);
            b.ret(&[idx]);

            b.switch_to_block(exit_eof);
            let last = if top { (hdr, idx) } else { (latch, next_i) };
            let (_, eof_i) = b.phi(TypeId::I64, &[(entry, z), last]);
            b.ret(&[eof_i]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let orig = m.clone();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_swizzle = f.insts.iter().any(|i| i.op == Opcode::VecSwizzle);
        assert!(has_swizzle, "expected ASCII byte-class loop to emit NEON VecSwizzle tbl LUT");
        let exits = f.phi_incomings(&f.insts[f.blocks[eof.index()].first_inst.index()]);
        assert_eq!(exits.len(), if top { 2 } else { 5 });
        for (pred, _) in exits.into_iter().skip(2) {
            let mut lut = false;
            for iid in f.block_insts(pred) {
                let op = f.insts[iid.index()].op;
                lut |= op == Opcode::VecSwizzle;
                assert_ne!(op, Opcode::Ctz);
            }
            assert!(lut);
        }

        // Verify bit-exact parity against scalar IR across lengths 0..=45 and every stop position
        // including Peel-4 boundaries (3, 4, 5, 20, 21, 22, 36, 37) and non-ASCII bytes.
        let samples: &[&[u8]] = &[
            b"",
            b"a",
            b" ",
            b"abc",
            b"abcd",
            b"abcde",
            b"abcd!trailing_long_string_over_twenty_bytes",
            b"abc!trailing_long_string_over_twenty_bytes",
            b"hello_world_1234567",
            b"hello_world_12345678",
            b"hello_world_123456789",
            b"hello_world_1234567890",
            b"hello_world_1234567890abcdefXYZ!",
            b"0123456789abcdef0123456789abcdef",
            b"0123456789abcde/0123456789abcdef",
            b"0123456789abcdef\x80trailing_more_bytes",
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ];
        for s in samples {
            let pad = if s.is_empty() { vec![0u8] } else { s.to_vec() };
            let mut vm_ref = Interpreter::new(&orig, InterpConfig::default());
            let mut vm_opt = Interpreter::new(&m, InterpConfig::default());
            let p_r = vm_ref.memory_mut().alloc_external(&pad, 1, false);
            let p_o = vm_opt.memory_mut().alloc_external(&pad, 1, false);
            let n = InterpValue::i64(s.len() as i64);
            let InterpStatus::Returned(r1) =
                vm_ref.run(f_id, &[InterpValue::Ptr(p_r), n.clone()]).unwrap().status
            else {
                panic!("ref failed");
            };
            let InterpStatus::Returned(r2) =
                vm_opt.run(f_id, &[InterpValue::Ptr(p_o), n]).unwrap().status
            else {
                panic!("opt failed");
            };
            assert_eq!(r1[0].as_u64(), r2[0].as_u64(), "mismatch on {:?}", String::from_utf8_lossy(s));
        }
        // Include both overlapping widths, exact multiples and every mismatch position.
        for len in 0..=25usize {
            for stop in 0..=len {
                let mut buf = vec![b'a'; len];
                if stop < len {
                    buf[stop] = b'!';
                }
                let pad = if buf.is_empty() { vec![0u8] } else { buf.clone() };
                let mut vm_ref = Interpreter::new(&orig, InterpConfig::default());
                let mut vm_opt = Interpreter::new(&m, InterpConfig::default());
                let p_r = vm_ref.memory_mut().alloc_external(&pad, 1, false);
                let p_o = vm_opt.memory_mut().alloc_external(&pad, 1, false);
                let n = InterpValue::i64(len as i64);
                let InterpStatus::Returned(r1) =
                    vm_ref.run(f_id, &[InterpValue::Ptr(p_r), n.clone()]).unwrap().status
                else {
                    panic!("ref failed");
                };
                let InterpStatus::Returned(r2) =
                    vm_opt.run(f_id, &[InterpValue::Ptr(p_o), n]).unwrap().status
                else {
                    panic!("opt failed");
                };
                assert_eq!(r1[0].as_u64(), r2[0].as_u64(), "len={len} stop={stop}");
            }
        }
    }

    fn build_large_parser_fn(
        extra_fn_insts: usize,
        extra_loop_insts: usize,
    ) -> (wz_ir::Module, wz_ir::FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "large_parser_scan",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (base, len, rounds) = (b.param(0), b.param(1), b.param(2));
            let entry = b.create_block();
            let [outer_hdr, inner_hdr, inner_latch, inner_exit, outer_latch, ret_bb] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let z = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let end = b.ptr_offset(base, len);
            let mut pad = z;
            for _ in 0..extra_fn_insts {
                pad = b.binop(Opcode::Xor, InstFlags::NONE, pad, one);
            }
            // Add > 36 non-cold blocks to mirror large parser CFGs (parse_url / IterState::next).
            let mut cur_bb = entry;
            for _ in 0..38 {
                let next_bb = b.create_block();
                b.jump(next_bb);
                b.switch_to_block(next_bb);
                cur_bb = next_bb;
            }
            let has_rounds = b.icmp(ICmpPred::Ugt, rounds, z);
            b.branch(has_rounds, outer_hdr, ret_bb);

            b.switch_to_block(outer_hdr);
            let (r_phi, r) = b.phi(TypeId::I64, &[(cur_bb, z)]);
            let (s_phi, sum) = b.phi(TypeId::I64, &[(cur_bb, pad)]);
            let empty = b.icmp(ICmpPred::Eq, len, z);
            b.branch(empty, inner_exit, inner_hdr);

            b.switch_to_block(inner_hdr);
            let (p_phi, ptr) = b.phi(TypeId::PTR, &[(outer_hdr, base)]);
            let (i_phi, idx) = b.phi(TypeId::I64, &[(outer_hdr, z)]);
            let ch = b.load(ptr, TypeId::I8, 1);
            let mut extra = z;
            for _ in 0..extra_loop_insts {
                extra = b.binop(Opcode::Xor, InstFlags::NONE, extra, one);
            }
            let _ = extra;
            let c_lt = b.const_int(TypeId::I8, u128::from(b'<'));
            let c_amp = b.const_int(TypeId::I8, u128::from(b'&'));
            let c_qt = b.const_int(TypeId::I8, u128::from(b'"'));
            let b0 = b.icmp(ICmpPred::Eq, ch, c_lt);
            let b1 = b.icmp(ICmpPred::Eq, ch, c_amp);
            let b2 = b.icmp(ICmpPred::Eq, ch, c_qt);
            let b01 = b.binop(Opcode::Or, InstFlags::NONE, b0, b1);
            let is_bad = b.binop(Opcode::Or, InstFlags::NONE, b01, b2);
            b.branch(is_bad, inner_exit, inner_latch);

            b.switch_to_block(inner_latch);
            let next_p = b.ptr_offset(ptr, one);
            let next_i = b.add(idx, one);
            b.add_phi_incoming(p_phi, inner_latch, next_p);
            b.add_phi_incoming(i_phi, inner_latch, next_i);
            let more = b.icmp(ICmpPred::Ne, next_p, end);
            b.branch(more, inner_hdr, inner_exit);

            b.switch_to_block(inner_exit);
            let (_, scanned) =
                b.phi(TypeId::I64, &[(outer_hdr, z), (inner_hdr, idx), (inner_latch, next_i)]);
            let next_sum = b.add(sum, scanned);
            b.jump(outer_latch);

            b.switch_to_block(outer_latch);
            let next_r = b.add(r, one);
            b.add_phi_incoming(r_phi, outer_latch, next_r);
            b.add_phi_incoming(s_phi, outer_latch, next_sum);
            let more_r = b.icmp(ICmpPred::Ult, next_r, rounds);
            b.branch(more_r, outer_hdr, ret_bb);

            b.switch_to_block(ret_bb);
            let (_, out) = b.phi(TypeId::I64, &[(cur_bb, pad), (outer_latch, next_sum)]);
            b.ret(&[out]);
            b.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, f_id)
    }

    #[test]
    fn large_parser_fn_vectorizes_small_inner_byte_class_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (orig, f_id) = build_large_parser_fn(700, 0);
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        assert!(
            opt.defined_func(f_id)
                .unwrap()
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecMovemask),
            "expected >650-inst parser fn with small inner loop to emit NEON VecMovemask"
        );
        for len in [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 45] {
            for stop in [0, len / 2, len] {
                let mut buf = vec![b'x'; len];
                if stop < len {
                    buf[stop] = b'<';
                }
                let pad = if buf.is_empty() { vec![0u8] } else { buf.clone() };
                let mut vm_ref = Interpreter::new(&orig, InterpConfig::default());
                let mut vm_opt = Interpreter::new(&opt, InterpConfig::default());
                let pr = vm_ref.memory_mut().alloc_external(&pad, 1, false);
                let po = vm_opt.memory_mut().alloc_external(&pad, 1, false);
                let ar = [InterpValue::Ptr(pr), InterpValue::i64(len as i64), InterpValue::i64(3)];
                let ao = [InterpValue::Ptr(po), InterpValue::i64(len as i64), InterpValue::i64(3)];
                assert_eq!(vm_ref.run(f_id, &ar).unwrap().status, vm_opt.run(f_id, &ao).unwrap().status);
            }
        }
        for (fn_insts, loop_insts) in [(700, 70), (2450, 0)] {
            let (mut m, fid) = build_large_parser_fn(fn_insts, loop_insts);
            let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            pipe.add_function_pass(SwarToSimdPass);
            pipe.run_module(&mut m, None).unwrap();
            assert!(!m.defined_func(fid).unwrap().insts.iter().any(|i| i.op == Opcode::VecMovemask));
        }
    }
}
