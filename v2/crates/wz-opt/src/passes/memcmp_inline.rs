//! Inline short dynamic/ordering `memcmp` / `bcmp` fast-path expansion (`MemcmpInlinePass`).
//!
//! Expands hot non-cold calls to `memcmp(a, b, n)` / `bcmp(a, b, n)` with `n <= 16`
//! into an inline fast path:
//! 1. `n == 0` -> `0`
//! 2. 1st-byte fast reject: `a[0] != b[0]` -> `zext(a[0]) - zext(b[0])` (~80%+ of
//!    lexicographical B-tree string comparisons exit in 4 instructions!)
//! 3. `n == 1` -> `0`
//! 4. `n in 2..=3`: inline byte compares for bytes 1 and 2
//! 5. `n in 4..=8`: two overlapping `i32` unaligned loads (`0` and `n - 4`) with `Bswap`
//!    (or branchless `xor|xor` when only tested against `0` / `bcmp`)
//! 6. `n in 9..=16`: two overlapping `i64` unaligned loads (`0` and `n - 8`) with `Bswap`
//!    (or branchless `xor|xor` when only tested against `0` / `bcmp`)
//! 7. `n > 16`: fallback `Call(@memcmp, a, b, n)`
//!
//! Also inlines core's forward and reverse byte searches (O3 AArch64), UTF-8 ASCII
//! validation (`from_utf8` / defined `run_utf8_validation`), and decimal integer parsing
//! (`from_str_radix(_, 10)` / `FromStr::from_str`) via a shared zero-allocation pre-scan.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, ConstData, FuncEntry, FuncId, Function, FunctionBuilder, ICmpPred, Inst,
    InstFlags, InstId, Module, Opcode, RegionId, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::Tier;
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, mask_bits, operand_pool_span,
    rename_phi_pred, replace_all_uses_with, sign_extend_bits, split_block_before,
    unlink_inst_clean,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

#[path = "memchr_inline.rs"]
mod memchr_inline;
#[path = "parse_dec_inline.rs"]
mod parse_dec_inline;
#[path = "utf8_ascii_inline.rs"]
mod utf8_ascii_inline;

const MAX_MEMCMP_INLINE_SITES: usize = 12;
const MAX_CONST_INLINE_LEN: u128 = 16;

/// Expands hot short `memcmp`/`bcmp` calls inline on little-endian AArch64/x86-64.
pub struct MemcmpInlinePass;

impl FunctionPass for MemcmpInlinePass {
    fn name(&self) -> &'static str {
        "memcmp-inline"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || crate::optimize_for_size(cfg.level)
            || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
            || func.meta.cold
            || func.aux_calls.is_empty()
            || func.blocks.is_empty()
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(m) = module else {
            return Ok(PreservedAnalyses::ALL);
        };

        // TargetSpec only accepts little-endian aarch64 (no aarch64_be).
        let scan_bytes = cfg.level == OptLevel::Aggressive
            && matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64);
        let mut has_memcmp_aux = false;
        let mut has_memchr_aux = false;
        let mut has_utf8_aux = false;
        let mut has_parse_dec_aux = false;
        for cd in &func.aux_calls {
            if let CallTarget::Direct(id) = cd.target {
                has_memcmp_aux |= classify_memcmp_callee(m, id).is_some();
                if scan_bytes && !has_memchr_aux {
                    has_memchr_aux = memchr_inline::matches_callee(m, id);
                }
                if !has_utf8_aux {
                    has_utf8_aux = utf8_ascii_inline::matches_callee(m, id);
                }
                if !has_parse_dec_aux {
                    has_parse_dec_aux = parse_dec_inline::matches_callee(m, id);
                }
                if has_memcmp_aux
                    && (!scan_bytes || has_memchr_aux)
                    && has_utf8_aux
                    && has_parse_dec_aux
                {
                    break;
                }
            }
        }
        let mut preserved = PreservedAnalyses::ALL;
        if has_memchr_aux && memchr_inline::run(func, m) {
            preserved = PreservedAnalyses::NONE;
            analyses.invalidate(preserved);
        }
        if has_utf8_aux && utf8_ascii_inline::run(func, m, cfg.target.target.arch, analyses) {
            preserved = PreservedAnalyses::NONE;
            analyses.invalidate(preserved);
        }
        if has_parse_dec_aux && parse_dec_inline::run(func, m, analyses) {
            preserved = PreservedAnalyses::NONE;
            analyses.invalidate(preserved);
        }
        if !has_memcmp_aux {
            return Ok(preserved);
        }

        // Collect eligible call sites lazily after confirming at least one exists.
        let cold_tiers = analyses.cold_tiers(func, module);
        let mut sites: Vec<MemcmpSite> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if func.blocks[bi].cold || cold_tiers.tier(bb) == Tier::Cold {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Call || inst.result.is_invalid() {
                    continue;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    continue;
                };
                let Some(is_bcmp) = classify_memcmp_callee(m, callee_id) else {
                    continue;
                };
                let Some(res_ty) = func.value_type(inst.result) else {
                    continue;
                };
                if !matches!(res_ty, TypeId::I32 | TypeId::I64) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() != 3 {
                    continue;
                }
                let p1 = ValueId::new(ops[0]);
                let p2 = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                if func.value_type(p1) != Some(TypeId::PTR)
                    || func.value_type(p2) != Some(TypeId::PTR)
                {
                    continue;
                }
                let Some(len_ty) = func.value_type(len_v) else {
                    continue;
                };
                if !matches!(len_ty, TypeId::I32 | TypeId::I64) {
                    continue;
                }
                let const_len = const_int_of(func, len_v).map(|(c, _)| c);
                let eq_only = is_bcmp || all_uses_are_eq_ne_zero(func, inst.result);
                if let Some(c) = const_len
                    && (c > MAX_CONST_INLINE_LEN || (c == 0 && !eq_only))
                {
                    continue;
                }
                sites.push(MemcmpSite {
                    bb,
                    call_iid: iid,
                    p1,
                    p2,
                    len_v,
                    len_ty,
                    res_v: inst.result,
                    res_ty,
                    call_aux: inst.aux,
                    eq_only,
                    const_len,
                });
                if sites.len() >= MAX_MEMCMP_INLINE_SITES {
                    break;
                }
            }
            if sites.len() >= MAX_MEMCMP_INLINE_SITES {
                break;
            }
        }
        if sites.is_empty() {
            return Ok(preserved);
        }

        sites.reverse();
        for site in sites {
            if site.eq_only
                && let Some(clen) = site.const_len
            {
                expand_const_eq_memcmp_site(func, site, clen);
            } else {
                expand_memcmp_site(func, site);
            }
        }

        Ok(PreservedAnalyses::NONE)
    }
}

struct MemcmpSite {
    bb: BlockId,
    call_iid: InstId,
    p1: ValueId,
    p2: ValueId,
    len_v: ValueId,
    len_ty: TypeId,
    res_v: ValueId,
    res_ty: TypeId,
    call_aux: u16,
    eq_only: bool,
    const_len: Option<u128>,
}

fn insert_val_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(words);
    let vid = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let iid = func.insert_inst_before(
        before,
        Inst { op, flags: InstFlags::NONE, result: vid, ops_start, ops_len, aux },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn expand_const_eq_memcmp_site(func: &mut Function, s: MemcmpSite, clen: u128) {
    let before = s.call_iid;
    let load_xor = |func: &mut Function, off: u128, ty: TypeId| {
        let (a_ptr, b_ptr) = if off == 0 {
            (s.p1, s.p2)
        } else {
            let co = insert_const_int_before(func, before, TypeId::I64, off);
            (
                insert_val_before(func, before, Opcode::PtrOffset, TypeId::PTR, &[s.p1.raw(), co.raw()], 0),
                insert_val_before(func, before, Opcode::PtrOffset, TypeId::PTR, &[s.p2.raw(), co.raw()], 0),
            )
        };
        let a = insert_val_before(func, before, Opcode::Load, ty, &[a_ptr.raw(), 1], 0);
        let b = insert_val_before(func, before, Opcode::Load, ty, &[b_ptr.raw(), 1], 0);
        insert_val_before(func, before, Opcode::Xor, ty, &[a.raw(), b.raw()], 0)
    };
    let to_res = |func: &mut Function, diff: ValueId, dty: TypeId| {
        if dty == s.res_ty {
            diff
        } else if dty.int_bits().unwrap_or(64) < s.res_ty.int_bits().unwrap_or(32) {
            insert_val_before(func, before, Opcode::ZExt, s.res_ty, &[diff.raw()], 0)
        } else {
            let wz = insert_const_int_before(func, before, dty, 0);
            let eq = insert_val_before(func, before, Opcode::ICmp, TypeId::I1, &[diff.raw(), wz.raw()], ICmpPred::Eq as u16);
            let r0 = insert_const_int_before(func, before, s.res_ty, 0);
            let r1 = insert_const_int_before(func, before, s.res_ty, 1);
            insert_val_before(func, before, Opcode::Select, s.res_ty, &[eq.raw(), r0.raw(), r1.raw()], 0)
        }
    };
    let res = match clen {
        0 => insert_const_int_before(func, before, s.res_ty, 0),
        1 => { let d = load_xor(func, 0, TypeId::I8); to_res(func, d, TypeId::I8) }
        2 => { let d = load_xor(func, 0, TypeId::I16); to_res(func, d, TypeId::I16) }
        3 => {
            let d0 = load_xor(func, 0, TypeId::I16);
            let d1 = load_xor(func, 2, TypeId::I8);
            let z0 = to_res(func, d0, TypeId::I16);
            let z1 = to_res(func, d1, TypeId::I8);
            insert_val_before(func, before, Opcode::Or, s.res_ty, &[z0.raw(), z1.raw()], 0)
        }
        4 => { let d = load_xor(func, 0, TypeId::I32); to_res(func, d, TypeId::I32) }
        5..=7 => {
            let d0 = load_xor(func, 0, TypeId::I32);
            let d1 = load_xor(func, clen - 4, TypeId::I32);
            let d = insert_val_before(func, before, Opcode::Or, TypeId::I32, &[d0.raw(), d1.raw()], 0);
            to_res(func, d, TypeId::I32)
        }
        8 => { let d = load_xor(func, 0, TypeId::I64); to_res(func, d, TypeId::I64) }
        9..=16 => {
            let d0 = load_xor(func, 0, TypeId::I64);
            let d1 = load_xor(func, clen - 8, TypeId::I64);
            let d = insert_val_before(func, before, Opcode::Or, TypeId::I64, &[d0.raw(), d1.raw()], 0);
            to_res(func, d, TypeId::I64)
        }
        _ => unreachable!(),
    };
    replace_all_uses_with(func, s.res_v, res);
    unlink_inst_clean(func, before);
}

/// Returns `Some(is_bcmp)` if `callee_id` is a direct extern `memcmp` or `bcmp`
/// with the standard `(ptr, ptr, i32|i64) -> i32|i64` signature.
fn classify_memcmp_callee(module: &Module, callee_id: FuncId) -> Option<bool> {
    let &FuncEntry::Extern(ext_idx) = module.func_index.get(callee_id.index())? else {
        return None;
    };
    let ext = module.extern_funcs.get(ext_idx as usize)?;
    let canon = ext.name.strip_prefix('_').unwrap_or(ext.name.as_str());
    let is_bcmp = match canon {
        "memcmp" => false,
        "bcmp" => true,
        _ => return None,
    };
    if ext.sig.variadic
        || ext.sig.params.len() != 3
        || ext.sig.params[0] != TypeId::PTR
        || ext.sig.params[1] != TypeId::PTR
        || !matches!(ext.sig.params[2], TypeId::I32 | TypeId::I64)
        || ext.sig.returns.len() != 1
        || !matches!(ext.sig.returns[0], TypeId::I32 | TypeId::I64)
    {
        return None;
    }
    Some(is_bcmp)
}

fn all_uses_are_eq_ne_zero(func: &Function, target: ValueId) -> bool {
    let mut saw_use = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let mut uses_target = false;
            for_each_inst_value_use(func, &inst, |u| {
                if u == target {
                    uses_target = true;
                }
            });
            if !uses_target {
                continue;
            }
            saw_use = true;
            if inst.op != Opcode::ICmp {
                return false;
            }
            let pred = ICmpPred::from_u16(inst.aux);
            if !matches!(pred, Some(ICmpPred::Eq | ICmpPred::Ne)) {
                return false;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return false;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let other = if a == target { b } else { a };
            if const_int_of(func, other).map(|(c, _)| c) != Some(0) {
                return false;
            }
        }
    }
    saw_use
}

fn append_val_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    flags: ValueFlags,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, flags);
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
    vid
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

fn append_jump(func: &mut Function, bb: BlockId, dst: BlockId) {
    let (ops_start, ops_len) = func.push_operands(&[dst.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn append_branch(
    func: &mut Function,
    bb: BlockId,
    cond: ValueId,
    then_bb: BlockId,
    else_bb: BlockId,
) {
    let (ops_start, ops_len) = func.push_operands(&[cond.raw(), then_bb.raw(), else_bb.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn append_icmp(
    func: &mut Function,
    bb: BlockId,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    append_val_inst(
        func,
        bb,
        Opcode::ICmp,
        TypeId::I1,
        &[a.raw(), b.raw()],
        pred as u16,
        ValueFlags::NONE,
    )
}

fn append_byte_diff(
    func: &mut Function,
    bb: BlockId,
    p1: ValueId,
    p2: ValueId,
    off: u64,
    res_ty: TypeId,
) -> ValueId {
    let (q1, q2) = if off == 0 {
        (p1, p2)
    } else {
        let co = append_const_int(func, bb, TypeId::I64, u128::from(off));
        let a = append_val_inst(
            func,
            bb,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[p1.raw(), co.raw()],
            0,
            ValueFlags::NONE,
        );
        let b = append_val_inst(
            func,
            bb,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[p2.raw(), co.raw()],
            0,
            ValueFlags::NONE,
        );
        (a, b)
    };
    let b1 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        TypeId::I8,
        &[q1.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let b2 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        TypeId::I8,
        &[q2.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let z1 = append_val_inst(
        func,
        bb,
        Opcode::ZExt,
        res_ty,
        &[b1.raw()],
        0,
        ValueFlags::NONE,
    );
    let z2 = append_val_inst(
        func,
        bb,
        Opcode::ZExt,
        res_ty,
        &[b2.raw()],
        0,
        ValueFlags::NONE,
    );
    append_val_inst(
        func,
        bb,
        Opcode::Sub,
        res_ty,
        &[z1.raw(), z2.raw()],
        0,
        ValueFlags::NONE,
    )
}

fn emit_word_cmp_result(
    func: &mut Function,
    bb: BlockId,
    aw: ValueId,
    bw: ValueId,
    res_ty: TypeId,
    allow_zero: bool,
) -> ValueId {
    let neg1 = append_const_int(
        func,
        bb,
        res_ty,
        if res_ty == TypeId::I32 {
            u128::from(u32::MAX)
        } else {
            u128::from(u64::MAX)
        },
    );
    let pos1 = append_const_int(func, bb, res_ty, 1);
    let lt = append_icmp(func, bb, ICmpPred::Ult, aw, bw);
    let sign = append_val_inst(
        func,
        bb,
        Opcode::Select,
        res_ty,
        &[lt.raw(), neg1.raw(), pos1.raw()],
        0,
        ValueFlags::NONE,
    );
    if !allow_zero {
        return sign;
    }
    let zero = append_const_int(func, bb, res_ty, 0);
    let eq = append_icmp(func, bb, ICmpPred::Eq, aw, bw);
    append_val_inst(
        func,
        bb,
        Opcode::Select,
        res_ty,
        &[eq.raw(), zero.raw(), sign.raw()],
        0,
        ValueFlags::NONE,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_overlap_chunk_blocks(
    func: &mut Function,
    bb: BlockId,
    cont_bb: BlockId,
    _region: RegionId,
    p1: ValueId,
    p2: ValueId,
    len_v: ValueId,
    len_ty: TypeId,
    word_ty: TypeId,
    word_bytes: u64,
    res_ty: TypeId,
    eq_only: bool,
    incomings: &mut Vec<(BlockId, ValueId)>,
) {
    let wb_c = append_const_int(func, bb, len_ty, u128::from(word_bytes));
    let off_raw = append_val_inst(
        func,
        bb,
        Opcode::Sub,
        len_ty,
        &[len_v.raw(), wb_c.raw()],
        0,
        ValueFlags::NONE,
    );
    let off64 = if len_ty == TypeId::I64 {
        off_raw
    } else {
        append_val_inst(
            func,
            bb,
            Opcode::ZExt,
            TypeId::I64,
            &[off_raw.raw()],
            0,
            ValueFlags::NONE,
        )
    };
    let a0 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p1.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let b0 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p2.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let p1_hi = append_val_inst(
        func,
        bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[p1.raw(), off64.raw()],
        0,
        ValueFlags::NONE,
    );
    let p2_hi = append_val_inst(
        func,
        bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[p2.raw(), off64.raw()],
        0,
        ValueFlags::NONE,
    );
    let a1 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p1_hi.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let b1 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p2_hi.raw(), 1],
        0,
        ValueFlags::NONE,
    );

    if eq_only {
        let x0 = append_val_inst(
            func,
            bb,
            Opcode::Xor,
            word_ty,
            &[a0.raw(), b0.raw()],
            0,
            ValueFlags::NONE,
        );
        let x1 = append_val_inst(
            func,
            bb,
            Opcode::Xor,
            word_ty,
            &[a1.raw(), b1.raw()],
            0,
            ValueFlags::NONE,
        );
        let diff = append_val_inst(
            func,
            bb,
            Opcode::Or,
            word_ty,
            &[x0.raw(), x1.raw()],
            0,
            ValueFlags::NONE,
        );
        let wzero = append_const_int(func, bb, word_ty, 0);
        let is_eq = append_icmp(func, bb, ICmpPred::Eq, diff, wzero);
        let r0 = append_const_int(func, bb, res_ty, 0);
        let r1 = append_const_int(func, bb, res_ty, 1);
        let res = append_val_inst(
            func,
            bb,
            Opcode::Select,
            res_ty,
            &[is_eq.raw(), r0.raw(), r1.raw()],
            0,
            ValueFlags::NONE,
        );
        append_jump(func, bb, cont_bb);
        incomings.push((bb, res));
        return;
    }

    // The first word wins on any mismatch. Otherwise any overlap in the
    // last word is equal, so only the selected pair needs byte reversal.
    let ne0 = append_icmp(func, bb, ICmpPred::Ne, a0, b0);
    let mut select_word = |head: ValueId, tail: ValueId| {
        append_val_inst(
            func,
            bb,
            Opcode::Select,
            word_ty,
            &[ne0.raw(), head.raw(), tail.raw()],
            0,
            ValueFlags::NONE,
        )
    };
    let a = select_word(a0, a1);
    let b = select_word(b0, b1);
    let mut swap = |word: ValueId| {
        append_val_inst(func, bb, Opcode::Bswap, word_ty, &[word.raw()], 0, ValueFlags::NONE)
    };
    let fa = swap(a);
    let fb = swap(b);
    let res = emit_word_cmp_result(func, bb, fa, fb, res_ty, true);
    append_jump(func, bb, cont_bb);
    incomings.push((bb, res));
}

fn expand_memcmp_site(func: &mut Function, s: MemcmpSite) {
    let region = func.blocks[s.bb.index()].region;

    let cont_bb = func.create_block();
    func.blocks[cont_bb.index()].region = region;
    func.blocks[cont_bb.index()].cold = func.blocks[s.bb.index()].cold;

    let first_after = func.inst_links[s.call_iid.index()].next;
    let old_last = func.blocks[s.bb.index()].last_inst;
    let old_succs: Vec<BlockId> = if old_last.is_valid() {
        func.terminator_succs(&func.insts[old_last.index()])
    } else {
        Vec::new()
    };

    let prev_of_call = func.inst_links[s.call_iid.index()].prev;
    if prev_of_call.is_valid() {
        func.inst_links[prev_of_call.index()].next = InstId::INVALID;
    } else {
        func.blocks[s.bb.index()].first_inst = InstId::INVALID;
    }
    func.blocks[s.bb.index()].last_inst = prev_of_call;
    func.inst_links[s.call_iid.index()].prev = InstId::INVALID;
    func.inst_links[s.call_iid.index()].next = InstId::INVALID;
    func.inst_links[s.call_iid.index()].block = BlockId::INVALID;

    if first_after.is_valid() {
        func.inst_links[first_after.index()].prev = InstId::INVALID;
        func.blocks[cont_bb.index()].first_inst = first_after;
        func.blocks[cont_bb.index()].last_inst = old_last;
        let mut cur = first_after;
        while cur.is_valid() {
            func.inst_links[cur.index()].block = cont_bb;
            cur = func.inst_links[cur.index()].next;
        }
    }
    for succ in old_succs {
        rename_phi_pred(func, succ, s.bb, cont_bb);
    }

    let bb_b0 = func.create_block();
    let bb_gt1 = func.create_block();
    let bb_lt4 = func.create_block();
    let bb_2_3 = func.create_block();
    let bb_len2 = func.create_block();
    let bb_b2 = func.create_block();
    let bb_le8 = func.create_block();
    let bb_4_8 = func.create_block();
    let bb_le16 = func.create_block();
    let bb_9_16 = func.create_block();
    let bb_fallback = func.create_block();
    for b in [
        bb_b0,
        bb_gt1,
        bb_lt4,
        bb_2_3,
        bb_len2,
        bb_b2,
        bb_le8,
        bb_4_8,
        bb_le16,
        bb_9_16,
        bb_fallback,
    ] {
        func.blocks[b.index()].region = region;
    }

    let mut incomings: Vec<(BlockId, ValueId)> = Vec::with_capacity(12);

    let c0_len = append_const_int(func, s.bb, s.len_ty, 0);
    let c0_res = append_const_int(func, s.bb, s.res_ty, 0);
    let is_zero = append_icmp(func, s.bb, ICmpPred::Eq, s.len_v, c0_len);
    append_branch(func, s.bb, is_zero, cont_bb, bb_b0);
    incomings.push((s.bb, c0_res));

    let d0 = append_byte_diff(func, bb_b0, s.p1, s.p2, 0, s.res_ty);
    let b0_ne = append_icmp(func, bb_b0, ICmpPred::Ne, d0, c0_res);
    append_branch(func, bb_b0, b0_ne, cont_bb, bb_gt1);
    incomings.push((bb_b0, d0));

    let c1_len = append_const_int(func, bb_gt1, s.len_ty, 1);
    let is_one = append_icmp(func, bb_gt1, ICmpPred::Eq, s.len_v, c1_len);
    append_branch(func, bb_gt1, is_one, cont_bb, bb_lt4);
    incomings.push((bb_gt1, c0_res));

    let c4_len = append_const_int(func, bb_lt4, s.len_ty, 4);
    let lt4 = append_icmp(func, bb_lt4, ICmpPred::Ult, s.len_v, c4_len);
    append_branch(func, bb_lt4, lt4, bb_2_3, bb_le8);

    let d1 = append_byte_diff(func, bb_2_3, s.p1, s.p2, 1, s.res_ty);
    let b1_ne = append_icmp(func, bb_2_3, ICmpPred::Ne, d1, c0_res);
    append_branch(func, bb_2_3, b1_ne, cont_bb, bb_len2);
    incomings.push((bb_2_3, d1));

    let c2_len = append_const_int(func, bb_len2, s.len_ty, 2);
    let is_two = append_icmp(func, bb_len2, ICmpPred::Eq, s.len_v, c2_len);
    append_branch(func, bb_len2, is_two, cont_bb, bb_b2);
    incomings.push((bb_len2, c0_res));

    let d2 = append_byte_diff(func, bb_b2, s.p1, s.p2, 2, s.res_ty);
    append_jump(func, bb_b2, cont_bb);
    incomings.push((bb_b2, d2));

    let c8_len = append_const_int(func, bb_le8, s.len_ty, 8);
    let le8 = append_icmp(func, bb_le8, ICmpPred::Ule, s.len_v, c8_len);
    append_branch(func, bb_le8, le8, bb_4_8, bb_le16);

    emit_overlap_chunk_blocks(
        func,
        bb_4_8,
        cont_bb,
        region,
        s.p1,
        s.p2,
        s.len_v,
        s.len_ty,
        TypeId::I32,
        4,
        s.res_ty,
        s.eq_only,
        &mut incomings,
    );

    let c16_len = append_const_int(func, bb_le16, s.len_ty, 16);
    let le16 = append_icmp(func, bb_le16, ICmpPred::Ule, s.len_v, c16_len);
    append_branch(func, bb_le16, le16, bb_9_16, bb_fallback);

    emit_overlap_chunk_blocks(
        func,
        bb_9_16,
        cont_bb,
        region,
        s.p1,
        s.p2,
        s.len_v,
        s.len_ty,
        TypeId::I64,
        8,
        s.res_ty,
        s.eq_only,
        &mut incomings,
    );

    let fb_res = append_val_inst(
        func,
        bb_fallback,
        Opcode::Call,
        s.res_ty,
        &[s.p1.raw(), s.p2.raw(), s.len_v.raw()],
        s.call_aux,
        ValueFlags::NONE,
    );
    append_jump(func, bb_fallback, cont_bb);
    incomings.push((bb_fallback, fb_res));

    let mut phi_words = Vec::with_capacity(incomings.len() * 2);
    for (pred, val) in incomings {
        phi_words.push(pred.raw());
        phi_words.push(val.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&phi_words);
    let phi_inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: s.res_v,
        ops_start,
        ops_len,
        aux: 0,
    };
    let cont_first = func.blocks[cont_bb.index()].first_inst;
    let phi_iid = if cont_first.is_valid() {
        func.insert_inst_before(cont_first, phi_inst)
    } else {
        func.append_inst(cont_bb, phi_inst)
    };
    func.values[s.res_v.index()].def = phi_iid.raw();
}

pub(super) fn strip_wzm_suffix(name: &str) -> &str {
    let Some((prefix, rest)) = name.rsplit_once("__wzm") else {
        return name;
    };
    let Some((m_digits, tail)) = rest.split_once('_') else {
        return name;
    };
    if m_digits.is_empty() || !m_digits.bytes().all(|b| b.is_ascii_digit()) {
        return name;
    }
    let Some(after_tag) = tail.strip_prefix('f') else {
        return name;
    };
    let ok = match after_tag.split_once('_') {
        Some((a, b)) => {
            !a.is_empty()
                && !b.is_empty()
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit())
        }
        None => !after_tag.is_empty() && after_tag.bytes().all(|c| c.is_ascii_digit()),
    };
    if ok { prefix } else { name }
}

pub(super) fn strip_opt_v0_disamb(s: &str) -> Option<&str> {
    let Some(rest) = s.strip_prefix('s') else {
        return Some(s);
    };
    let (hash, tail) = rest.split_once('_')?;
    (hash.len() <= 11 && hash.bytes().all(|b| b.is_ascii_alphanumeric())).then_some(tail)
}

pub(super) fn is_legacy_hash_end(s: &str) -> bool {
    let Some(hash) = s.strip_suffix('E') else {
        return false;
    };
    hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
}

fn split_block_before_all_terms(
    func: &mut Function,
    bb: BlockId,
    split_iid: InstId,
) -> BlockId {
    let cont = split_block_before(func, bb, split_iid);
    let last = func.blocks[cont.index()].last_inst;
    if last.is_valid() {
        let term = func.insts[last.index()];
        if matches!(
            term.op,
            Opcode::CatchRet | Opcode::CleanupRet | Opcode::InlineAsmBr
        ) {
            for succ in func.terminator_succs(&term) {
                rename_phi_pred(func, succ, bb, cont);
            }
        }
    }
    cont
}

fn set_invoke_normal_bb(func: &mut Function, invoke_iid: InstId, new_normal: BlockId) {
    let inst = func.insts[invoke_iid.index()];
    let (start, len) = operand_pool_span(func, &inst);
    debug_assert!(len >= 2);
    func.operand_pool[start] = new_normal.raw();
}

fn insert_phi_at_head(
    func: &mut Function,
    bb: BlockId,
    res_v: ValueId,
    incomings: &[(BlockId, ValueId)],
) {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(pred, val) in incomings {
        words.push(pred.raw());
        words.push(val.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    let phi_inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: res_v,
        ops_start,
        ops_len,
        aux: 0,
    };
    let first = func.blocks[bb.index()].first_inst;
    let phi_iid = if first.is_valid() {
        func.insert_inst_before(first, phi_inst)
    } else {
        func.append_inst(bb, phi_inst)
    };
    func.values[res_v.index()].def = phi_iid.raw();
}

pub(super) fn remap_moved_pgo(func: &mut Function, moved: &FxHashMap<BlockId, BlockId>) {
    if moved.is_empty() {
        return;
    }
    for (bb, _, _) in &mut func.branch_weights {
        if let Some(&new_bb) = moved.get(bb) {
            *bb = new_bb;
        }
    }
    for (src, _, _) in &mut func.pgo_edge_counts {
        if let Some(&new_bb) = moved.get(src) {
            *src = new_bb;
        }
    }
}

pub(super) enum FastPathResultKind {
    Void,
    Scalar(TypeId),
    Pair([TypeId; 2]),
}

pub(super) enum FastPathOkVals {
    Void,
    Scalar(ValueId),
    Pair([ValueId; 2]),
}

pub(super) struct FastPathSplice {
    pub(super) fallback_bb: BlockId,
    pub(super) ok_bb: BlockId,
    pub(super) merge_bb: BlockId,
    fb_done_bb: BlockId,
    invoke_dest: Option<BlockId>,
    old_res: ValueId,
    fb_res: ValueId,
    fb_pair: [ValueId; 2],
    pair_tys: Option<[TypeId; 2]>,
}

pub(super) fn begin_fast_path_splice(
    func: &mut Function,
    orig_bb: BlockId,
    call_iid: InstId,
    invoke_normal: Option<BlockId>,
    kind: FastPathResultKind,
    moved: &mut FxHashMap<BlockId, BlockId>,
) -> FastPathSplice {
    let region = func.blocks[orig_bb.index()].region;
    let is_cold = func.blocks[orig_bb.index()].cold;
    let fallback_bb = split_block_before_all_terms(func, orig_bb, call_iid);
    let ok_bb = func.create_block();
    func.blocks[ok_bb.index()].region = region;
    func.blocks[ok_bb.index()].cold = is_cold;
    let (merge_bb, invoke_dest) = if let Some(normal_bb) = invoke_normal {
        let m = func.create_block();
        func.blocks[m.index()].region = region;
        func.blocks[m.index()].cold = is_cold;
        rename_phi_pred(func, normal_bb, fallback_bb, m);
        (m, Some(normal_bb))
    } else {
        let next = func.inst_links[call_iid.index()].next;
        let cont = split_block_before_all_terms(func, fallback_bb, next);
        moved.entry(orig_bb).or_insert(cont);
        (cont, None)
    };
    let old_res = func.insts[call_iid.index()].result;
    let mut fb_res = ValueId::INVALID;
    let mut fb_pair = [ValueId::INVALID; 2];
    let mut fb_done_bb = fallback_bb;
    let mut pair_tys = None;
    match kind {
        FastPathResultKind::Void => {
            if invoke_dest.is_some() {
                set_invoke_normal_bb(func, call_iid, merge_bb);
            } else {
                append_jump(func, fallback_bb, merge_bb);
            }
        }
        FastPathResultKind::Scalar(ty) => {
            fb_res = func.alloc_value(call_iid.raw(), ty, ValueFlags::NONE);
            func.insts[call_iid.index()].result = fb_res;
            if invoke_dest.is_some() {
                set_invoke_normal_bb(func, call_iid, merge_bb);
            } else {
                append_jump(func, fallback_bb, merge_bb);
            }
        }
        FastPathResultKind::Pair(tys) => {
            pair_tys = Some(tys);
            if invoke_dest.is_some() {
                let ext_bb = func.create_block();
                func.blocks[ext_bb.index()].region = region;
                func.blocks[ext_bb.index()].cold = is_cold;
                set_invoke_normal_bb(func, call_iid, ext_bb);
                fb_done_bb = ext_bb;
            }
            let mut b = FunctionBuilder::new(func);
            b.switch_to_block(fb_done_bb);
            fb_pair = [b.extract_result(old_res, 0), b.extract_result(old_res, 1)];
            b.jump(merge_bb);
        }
    }
    FastPathSplice {
        fallback_bb,
        ok_bb,
        merge_bb,
        fb_done_bb,
        invoke_dest,
        old_res,
        fb_res,
        fb_pair,
        pair_tys,
    }
}

pub(super) fn finish_fast_path_splice(
    func: &mut Function,
    sp: &FastPathSplice,
    ok_vals: FastPathOkVals,
    extracts: Option<Vec<InstId>>,
    replacements: &mut FxHashMap<ValueId, ValueId>,
    dead: &mut Vec<InstId>,
) {
    match ok_vals {
        FastPathOkVals::Void => {}
        FastPathOkVals::Scalar(ok_v) => {
            insert_phi_at_head(
                func,
                sp.merge_bb,
                sp.old_res,
                &[(sp.ok_bb, ok_v), (sp.fb_done_bb, sp.fb_res)],
            );
        }
        FastPathOkVals::Pair([ok0, ok1]) => {
            let tys = sp.pair_tys.unwrap();
            let m0 = func.alloc_value(0, tys[0], ValueFlags::NONE);
            let m1 = func.alloc_value(0, tys[1], ValueFlags::NONE);
            insert_phi_at_head(
                func,
                sp.merge_bb,
                m1,
                &[(sp.ok_bb, ok1), (sp.fb_done_bb, sp.fb_pair[1])],
            );
            insert_phi_at_head(
                func,
                sp.merge_bb,
                m0,
                &[(sp.ok_bb, ok0), (sp.fb_done_bb, sp.fb_pair[0])],
            );
            if let Some(exts) = extracts {
                for ext_iid in exts {
                    let ext = func.insts[ext_iid.index()];
                    replacements.insert(ext.result, if ext.aux == 0 { m0 } else { m1 });
                    dead.push(ext_iid);
                }
            }
        }
    }
    if let Some(normal_bb) = sp.invoke_dest {
        append_jump(func, sp.merge_bb, normal_bb);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EvalVal {
    Int(u128, u8),
    Undef(u8),
    Pair(u128, u8, bool),
    BufPtr(i64),
    SretPtr(i64),
    SlotPtr(u32, i64),
}

pub(super) struct EvalOutcome {
    pub(super) returns: Vec<EvalVal>,
    pub(super) sret_stores: Vec<(u64, TypeId, u32, EvalVal)>,
}

fn eval_int_icmp(pred: ICmpPred, x: u128, y: u128, w: u8) -> bool {
    let ux = mask_bits(x, w);
    let uy = mask_bits(y, w);
    let sx = sign_extend_bits(ux, w);
    let sy = sign_extend_bits(uy, w);
    match pred {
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
    }
}

struct EvalState<'a> {
    buf: &'a [u8],
    vals: FxHashMap<ValueId, EvalVal>,
    slot_mem: FxHashMap<(u32, i64), u8>,
    sret_mem: FxHashMap<i64, u8>,
    sret_stores: Vec<(u64, TypeId, u32, EvalVal)>,
}

impl EvalState<'_> {
    fn int_op(&self, raw: u32) -> Option<(u128, u8)> {
        match self.vals.get(&ValueId::new(raw))? {
            EvalVal::Int(v, w) => Some((*v, *w)),
            _ => None,
        }
    }

    fn eval_inst(&mut self, callee: &Function, inst: &Inst) -> Option<Option<EvalVal>> {
        let ops = callee.inst_raw_operands(inst);
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            return Some(None);
        }
        if inst.op == Opcode::Store {
            if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                return None;
            }
            let ptr_v = *self.vals.get(&ValueId::new(ops[0]))?;
            let val_vid = ValueId::new(ops[1]);
            let val_ty = callee.value_type(val_vid)?;
            let val = *self.vals.get(&val_vid)?;
            let align = ops[2];
            let EvalVal::Int(bits, w) = val else {
                return None;
            };
            let n = match w {
                1 | 8 => 1usize,
                16 => 2,
                32 => 4,
                64 => 8,
                _ => return None,
            };
            match ptr_v {
                EvalVal::SlotPtr(sid, off) => {
                    for i in 0..n {
                        let byte = ((bits >> (8 * i)) & 0xff) as u8;
                        self.slot_mem.insert((sid, off.checked_add(i as i64)?), byte);
                    }
                }
                EvalVal::SretPtr(off) if (0..=64).contains(&off) && self.sret_stores.len() < 16 => {
                    for i in 0..n {
                        let byte = ((bits >> (8 * i)) & 0xff) as u8;
                        self.sret_mem.insert(off.checked_add(i as i64)?, byte);
                    }
                    self.sret_stores.push((off as u64, val_ty, align, val));
                }
                _ => return None,
            }
            return Some(None);
        }
        let res_ty = callee.value_type(inst.result)?;
        let out = match inst.op {
            Opcode::ConstInt => {
                let w = res_ty.int_bits()?;
                let ConstData::Int(c) = *callee.aux_consts.get(inst.ops_start as usize)? else {
                    return None;
                };
                EvalVal::Int(mask_bits(c, w), w)
            }
            Opcode::ConstZero => EvalVal::Int(0, res_ty.int_bits()?),
            Opcode::ConstUndef => EvalVal::Undef(res_ty.int_bits()?),
            Opcode::AddrOfSlot => EvalVal::SlotPtr(*ops.first()?, 0),
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (off, ow) = self.int_op(ops[1])?;
                let delta = i64::try_from(sign_extend_bits(off, ow)).ok()?;
                match *self.vals.get(&ValueId::new(ops[0]))? {
                    EvalVal::BufPtr(o) => EvalVal::BufPtr(o.checked_add(delta)?),
                    EvalVal::SretPtr(o) => EvalVal::SretPtr(o.checked_add(delta)?),
                    EvalVal::SlotPtr(s, o) => EvalVal::SlotPtr(s, o.checked_add(delta)?),
                    _ => return None,
                }
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                let w = res_ty.int_bits()?;
                let n = match w {
                    1 | 8 => 1usize,
                    16 => 2,
                    32 => 4,
                    64 => 8,
                    _ => return None,
                };
                let mut acc = 0u128;
                match *self.vals.get(&ValueId::new(ops[0]))? {
                    EvalVal::BufPtr(off) => {
                        let start = usize::try_from(off).ok()?;
                        let slice = self.buf.get(start..start.checked_add(n)?)?;
                        for (i, &b) in slice.iter().enumerate() {
                            acc |= u128::from(b) << (8 * i);
                        }
                    }
                    EvalVal::SlotPtr(sid, off) => {
                        for i in 0..n {
                            let b = *self.slot_mem.get(&(sid, off.checked_add(i as i64)?))?;
                            acc |= u128::from(b) << (8 * i);
                        }
                    }
                    EvalVal::SretPtr(off) => {
                        for i in 0..n {
                            let b = *self.sret_mem.get(&off.checked_add(i as i64)?)?;
                            acc |= u128::from(b) << (8 * i);
                        }
                    }
                    _ => return None,
                }
                EvalVal::Int(mask_bits(acc, w), w)
            }
            Opcode::ZExt if ops.len() == 1 => {
                let (x, sw) = self.int_op(ops[0])?;
                let dw = res_ty.int_bits()?;
                EvalVal::Int(mask_bits(mask_bits(x, sw), dw), dw)
            }
            Opcode::SExt if ops.len() == 1 => {
                let (x, sw) = self.int_op(ops[0])?;
                let dw = res_ty.int_bits()?;
                EvalVal::Int(mask_bits(sign_extend_bits(x, sw) as u128, dw), dw)
            }
            Opcode::Trunc if ops.len() == 1 => {
                let (x, _) = self.int_op(ops[0])?;
                let dw = res_ty.int_bits()?;
                EvalVal::Int(mask_bits(x, dw), dw)
            }
            Opcode::Bitcast if ops.len() == 1 => {
                let v = *self.vals.get(&ValueId::new(ops[0]))?;
                match (res_ty, v) {
                    (TypeId::PTR, EvalVal::BufPtr(_) | EvalVal::SretPtr(_) | EvalVal::SlotPtr(..)) => v,
                    (_, EvalVal::Int(x, w)) if res_ty.int_bits() == Some(w) => EvalVal::Int(x, w),
                    _ => return None,
                }
            }
            Opcode::Not if ops.len() == 1 => {
                let (x, w) = self.int_op(ops[0])?;
                EvalVal::Int(mask_bits(!x, w), w)
            }
            Opcode::Neg if ops.len() == 1 => {
                let (x, w) = self.int_op(ops[0])?;
                EvalVal::Int(mask_bits(0u128.wrapping_sub(x), w), w)
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
                if ops.len() >= 2 =>
            {
                let ((x, w), (y, wy)) = (self.int_op(ops[0])?, self.int_op(ops[1])?);
                if w != wy {
                    return None;
                }
                let v = match inst.op {
                    Opcode::Add => x.wrapping_add(y),
                    Opcode::Sub => x.wrapping_sub(y),
                    Opcode::Mul => x.wrapping_mul(y),
                    Opcode::And => x & y,
                    Opcode::Or => x | y,
                    Opcode::Xor => x ^ y,
                    _ => unreachable!(),
                };
                EvalVal::Int(mask_bits(v, w), w)
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr if ops.len() >= 2 => {
                let ((x, w), (y, wy)) = (self.int_op(ops[0])?, self.int_op(ops[1])?);
                if w != wy || y >= u128::from(w) {
                    return None;
                }
                let sh = y as u32;
                let v = match inst.op {
                    Opcode::Shl => x.wrapping_shl(sh),
                    Opcode::LShr => mask_bits(x, w) >> sh,
                    Opcode::AShr => (sign_extend_bits(x, w) >> sh) as u128,
                    _ => unreachable!(),
                };
                EvalVal::Int(mask_bits(v, w), w)
            }
            Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow if ops.len() >= 2 => {
                let (int_ty, flag_ty) = res_ty.pair_elements()?;
                if flag_ty != TypeId::I1 {
                    return None;
                }
                let w = int_ty.int_bits()?;
                let ((x, wx), (y, wy)) = (self.int_op(ops[0])?, self.int_op(ops[1])?);
                if wx != w || wy != w {
                    return None;
                }
                if inst.flags.contains(InstFlags::SIGNED) {
                    if !(2..=64).contains(&w) {
                        return None;
                    }
                    let (sx, sy) = (sign_extend_bits(x, w), sign_extend_bits(y, w));
                    let min_s = -(1i128 << (w - 1));
                    let max_s = (1i128 << (w - 1)) - 1;
                    let exact = match inst.op {
                        Opcode::AddOverflow => sx + sy,
                        Opcode::SubOverflow => sx - sy,
                        Opcode::MulOverflow => sx * sy,
                        _ => unreachable!(),
                    };
                    EvalVal::Pair(mask_bits(exact as u128, w), w, exact < min_s || exact > max_s)
                } else {
                    let max_u = mask_bits(u128::MAX, w);
                    let (val, ov) = match inst.op {
                        Opcode::AddOverflow => {
                            let (s, c) = x.overflowing_add(y);
                            (s, c || s > max_u)
                        }
                        Opcode::SubOverflow => (x.wrapping_sub(y), x < y),
                        Opcode::MulOverflow => {
                            let (p, hi) = x.overflowing_mul(y);
                            (p, hi || p > max_u)
                        }
                        _ => unreachable!(),
                    };
                    EvalVal::Pair(mask_bits(val, w), w, ov)
                }
            }
            Opcode::ExtractResult if ops.len() == 1 => {
                let EvalVal::Pair(bits, w, ov) = *self.vals.get(&ValueId::new(ops[0]))? else {
                    return None;
                };
                match inst.aux {
                    0 => EvalVal::Int(bits, w),
                    1 => EvalVal::Int(u128::from(ov), 1),
                    _ => return None,
                }
            }
            Opcode::ICmp if ops.len() >= 2 => {
                let pred = ICmpPred::from_u16(inst.aux)?;
                let a = *self.vals.get(&ValueId::new(ops[0]))?;
                let b = *self.vals.get(&ValueId::new(ops[1]))?;
                let hit = match (a, b) {
                    (EvalVal::Int(x, wx), EvalVal::Int(y, wy)) if wx == wy => {
                        eval_int_icmp(pred, x, y, wx)
                    }
                    (EvalVal::BufPtr(x), EvalVal::BufPtr(y)) if x >= 0 && y >= 0 => match pred {
                        ICmpPred::Eq => x == y,
                        ICmpPred::Ne => x != y,
                        ICmpPred::Ult | ICmpPred::Slt => x < y,
                        ICmpPred::Ule | ICmpPred::Sle => x <= y,
                        ICmpPred::Ugt | ICmpPred::Sgt => x > y,
                        ICmpPred::Uge | ICmpPred::Sge => x >= y,
                    },
                    _ => return None,
                };
                EvalVal::Int(u128::from(hit), 1)
            }
            Opcode::Select if ops.len() >= 3 => {
                let (c, _) = self.int_op(ops[0])?;
                let chosen = if (c & 1) != 0 { ops[1] } else { ops[2] };
                *self.vals.get(&ValueId::new(chosen))?
            }
            _ => return None,
        };
        Some(Some(out))
    }
}

pub(super) fn eval_pure_callee(
    callee: &Function,
    init_params: &[EvalVal],
    buf: &[u8],
) -> Option<EvalOutcome> {
    const MAX_EVAL_STEPS: usize = 256;
    if callee.blocks.is_empty() || init_params.len() != callee.params.len() {
        return None;
    }
    let mut st = EvalState {
        buf,
        vals: FxHashMap::default(),
        slot_mem: FxHashMap::default(),
        sret_mem: FxHashMap::default(),
        sret_stores: Vec::new(),
    };
    for (&pid, &val) in callee.params.iter().zip(init_params) {
        st.vals.insert(pid, val);
    }
    let mut cur_bb = BlockId::new(0);
    let mut prev_bb = BlockId::INVALID;
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > MAX_EVAL_STEPS || cur_bb.index() >= callee.blocks.len() {
            return None;
        }
        let mut phi_updates: Vec<(ValueId, EvalVal)> = Vec::new();
        let mut cur_iid = InstId::INVALID;
        for iid in callee.block_insts(cur_bb) {
            let inst = callee.insts[iid.index()];
            if inst.op != Opcode::Phi {
                cur_iid = iid;
                break;
            }
            if prev_bb.is_invalid() || !inst.result.is_valid() {
                return None;
            }
            let inc_v = callee
                .phi_incomings(&inst)
                .into_iter()
                .find_map(|(p, v)| (p == prev_bb).then_some(v))?;
            phi_updates.push((inst.result, *st.vals.get(&inc_v)?));
        }
        for (vid, ev) in phi_updates {
            st.vals.insert(vid, ev);
        }
        let mut jumped = false;
        while cur_iid.is_valid() {
            steps += 1;
            if steps > MAX_EVAL_STEPS {
                return None;
            }
            let inst = callee.insts[cur_iid.index()];
            let ops = callee.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Jump => {
                    prev_bb = cur_bb;
                    cur_bb = BlockId::new(*ops.first()?);
                    jumped = true;
                    break;
                }
                Opcode::Branch if ops.len() >= 3 => {
                    let (c, _) = st.int_op(ops[0])?;
                    prev_bb = cur_bb;
                    cur_bb = BlockId::new(if (c & 1) != 0 { ops[1] } else { ops[2] });
                    jumped = true;
                    break;
                }
                Opcode::Switch if ops.len() >= 2 => {
                    let (c, w) = st.int_op(ops[0])?;
                    let def_bb = BlockId::new(ops[1]);
                    let sd = callee.aux_switches.get(inst.aux as usize)?;
                    let key = mask_bits(c, w);
                    prev_bb = cur_bb;
                    cur_bb = sd
                        .cases
                        .iter()
                        .find(|&&(cv, _)| mask_bits(cv, w) == key)
                        .map_or(def_bb, |&(_, b)| b);
                    jumped = true;
                    break;
                }
                Opcode::Return => {
                    let mut returns = Vec::with_capacity(ops.len());
                    for &raw in ops {
                        returns.push(*st.vals.get(&ValueId::new(raw))?);
                    }
                    return Some(EvalOutcome {
                        returns,
                        sret_stores: st.sret_stores,
                    });
                }
                _ => {
                    if let Some(ev) = st.eval_inst(callee, &inst)? {
                        st.vals.insert(inst.result, ev);
                    }
                }
            }
            cur_iid = callee.inst_links[cur_iid.index()].next;
        }
        if !jumped {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        ExternAction, InterpConfig, InterpError, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, ShadowMemory, Signature, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    fn memcmp_host(
        mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let InterpValue::Ptr(p1) = args[0] else {
            panic!("expected ptr arg0");
        };
        let InterpValue::Ptr(p2) = args[1] else {
            panic!("expected ptr arg1");
        };
        let InterpValue::Int { bits, .. } = args[2] else {
            panic!("expected int len");
        };
        let n = bits as usize;
        if n == 0 {
            return Ok(ExternAction::Return(vec![InterpValue::i32(0)]));
        }
        let b1 = mem.read_alloc_bytes(p1.alloc.unwrap()).unwrap();
        let b2 = mem.read_alloc_bytes(p2.alloc.unwrap()).unwrap();
        let o1 = p1.offset as usize;
        let o2 = p2.offset as usize;
        let r = match b1[o1..o1 + n].cmp(&b2[o2..o2 + n]) {
            std::cmp::Ordering::Less => -1i32,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
        Ok(ExternAction::Return(vec![InterpValue::i32(r)]))
    }

    #[test]
    fn memcmp_inline_matches_libc_sign_across_all_lengths_and_positions() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "cmp_dyn",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            // Seed a non-zero constant at aux_consts[0] so ConstInt must index
            // aux_consts via ops_start (not aux=0 -> aux_consts[0]).
            let _seed = fb.const_int(TypeId::I64, 16);
            let (a, b, n) = (fb.param(0), fb.param(1), fb.param(2));
            // Pre-populate aux_consts[0] = 1 so any ConstInt with wrong ops_start=0 fails immediately.
            let c1_pre = fb.const_int(TypeId::I64, 1);
            let n_eff = fb.binop(Opcode::Add, InstFlags::NONE, n, c1_pre);
            let n_orig = fb.binop(Opcode::Sub, InstFlags::NONE, n_eff, c1_pre);
            let r = fb
                .call(memcmp_fn, &[a, b, n_orig], TypeId::I32, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut f = opt.functions[0].clone();
        let pres = MemcmpInlinePass
            .run(&mut f, Some(&opt), &cfg, &mut cache)
            .unwrap();
        assert_eq!(pres, PreservedAnalyses::NONE);
        for ty in [TypeId::I32, TypeId::I64] {
            let swaps = f
                .insts
                .iter()
                .filter(|i| i.op == Opcode::Bswap && f.value_type(i.result) == Some(ty))
                .count();
            assert_eq!(swaps, 2, "expected one reversal per selected {ty:?} word");
        }
        opt.functions[0] = f;
        verify_module(&opt).unwrap();

        let sign = |v: i32| v.signum();
        for len in 0..=24usize {
            let mut cases: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            let base: Vec<u8> = (0..len).map(|i| (0x41 + (i as u8 * 7)) ^ 0x10).collect();
            cases.push((base.clone(), base.clone()));
            for pos in 0..len {
                let mut hi = base.clone();
                hi[pos] = hi[pos].wrapping_add(1);
                cases.push((base.clone(), hi.clone()));
                cases.push((hi, base.clone()));
                let mut a_sig = base.clone();
                let mut b_sig = base.clone();
                a_sig[pos] = 0x7f;
                b_sig[pos] = 0x80;
                cases.push((a_sig.clone(), b_sig.clone()));
                cases.push((b_sig, a_sig));
                let mut a_ext = base.clone();
                let mut b_ext = base.clone();
                a_ext[pos] = 0x00;
                b_ext[pos] = 0xff;
                cases.push((a_ext.clone(), b_ext.clone()));
                cases.push((b_ext, a_ext));
            }
            // Keep byte zero equal and give the final byte the opposite order.
            // Exercise both sides of the head/tail boundary in both directions.
            for pos in 1..len.saturating_sub(1) {
                let mut other = base.clone();
                other[pos] = 0;
                other[len - 1] = 0xff;
                cases.push((base.clone(), other.clone()));
                cases.push((other, base.clone()));
            }
            for (buf1, buf2) in cases {
                let run_one = |m: &Module, is_opt: bool| -> i32 {
                    let mut interp = Interpreter::new(m, InterpConfig::default());
                    if is_opt {
                        interp.register_extern("memcmp", |mem, args| {
                            if let InterpValue::Int { bits, .. } = args[2] {
                                assert!(
                                    bits > 16,
                                    "inline memcmp path must handle len={bits} without extern call"
                                );
                            }
                            memcmp_host(mem, args)
                        });
                    } else {
                        interp.register_extern("memcmp", memcmp_host);
                    }
                    let (p1, p2) = if buf1.is_empty() {
                        // Dangling non-null address (0x1): len == 0 must not dereference.
                        (
                            wz_ir::Pointer { alloc: None, offset: 1 },
                            wz_ir::Pointer { alloc: None, offset: 1 },
                        )
                    } else {
                        (
                            interp.memory_mut().alloc_external(&buf1, 1, false),
                            interp.memory_mut().alloc_external(&buf2, 1, false),
                        )
                    };
                    let out = interp
                        .run(
                            fid,
                            &[
                                InterpValue::Ptr(p1),
                                InterpValue::Ptr(p2),
                                InterpValue::i64(len as i64),
                            ],
                        )
                        .unwrap();
                    match out.status {
                        InterpStatus::Returned(vals) => match vals[0] {
                            InterpValue::Int { bits, .. } => bits as i32,
                            _ => panic!("expected int return"),
                        },
                        other => panic!("unexpected status: {other:?}"),
                    }
                };
                let r_orig = run_one(&orig, false);
                let r_opt = run_one(&opt, true);
                assert_eq!(
                    sign(r_orig),
                    sign(r_opt),
                    "mismatch for len={len} buf1={buf1:?} buf2={buf2:?}: orig={r_orig} opt={r_opt}"
                );
            }
        }
    }

    #[test]
    fn memcmp_inline_handles_bcmp_without_bswap() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let bcmp_fn = mb.declare_extern(
            "bcmp",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "eq_dyn",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (a, b, n) = (fb.param(0), fb.param(1), fb.param(2));
            let r = fb
                .call(bcmp_fn, &[a, b, n], TypeId::I32, None, None)
                .unwrap();
            let z = fb.const_int(TypeId::I32, 0);
            let eq = fb.icmp(ICmpPred::Eq, r, z);
            fb.ret(&[eq]);
            fb.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut f = m.functions[0].clone();
        let pres = MemcmpInlinePass
            .run(&mut f, Some(&m), &cfg, &mut cache)
            .unwrap();
        assert_eq!(pres, PreservedAnalyses::NONE);
        assert!(
            !f.insts.iter().any(|i| i.op == Opcode::Bswap),
            "bcmp/eq-only memcmp inline must omit Bswap"
        );
        m.functions[0] = f;
        verify_module(&m).unwrap();
    }

    #[test]
    fn memcmp_inline_const_len_le16_eq_only_branch_free_and_bit_exact() {
        use wz_ir::{InterpConfig, InterpStatus, InterpValue, Interpreter};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for len in [1usize, 2, 3, 4, 5, 7, 8, 9, 13, 16] {
            let mut mb = ModuleBuilder::new(target);
            let bcmp_fn = mb.declare_extern(
                "bcmp",
                Signature::new(vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![TypeId::I32], CallingConv::C),
            );
            let fid = mb.declare_function("eq_c", vec![TypeId::PTR, TypeId::PTR], vec![TypeId::I1], CallingConv::Rust);
            {
                let mut fb = mb.build_function(fid);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let (a, b) = (fb.param(0), fb.param(1));
                let n = fb.const_int(TypeId::I64, len as u128);
                let r = fb.call(bcmp_fn, &[a, b, n], TypeId::I32, None, None).unwrap();
                let z = fb.const_int(TypeId::I32, 0);
                let eq = fb.icmp(ICmpPred::Eq, r, z);
                fb.ret(&[eq]);
                fb.finish();
            }
            let mut m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut cache = FunctionAnalysisCache::new();
            let mut f = m.functions[0].clone();
            assert_eq!(MemcmpInlinePass.run(&mut f, Some(&m), &cfg, &mut cache).unwrap(), PreservedAnalyses::NONE);
            assert_eq!(f.blocks.len(), 1, "len={len} must be branch-free");
            assert!(f.block_insts(BlockId::new(0)).all(|iid| f.insts[iid.index()].op != Opcode::Call));
            m.functions[0] = f;
            verify_module(&m).unwrap();
            let base: Vec<u8> = (0..len as u8).map(|i| i.wrapping_mul(7).wrapping_add(1)).collect();
            for diff_at in std::iter::once(None).chain((0..len).map(Some)) {
                let mut rhs = base.clone();
                if let Some(pos) = diff_at { rhs[pos] ^= 0x80; }
                let mut vm = Interpreter::new(&m, InterpConfig::default());
                let pa = vm.memory_mut().alloc_external(&base, 1, false);
                let pb = vm.memory_mut().alloc_external(&rhs, 1, false);
                let InterpStatus::Returned(vs) = vm.run(fid, &[InterpValue::Ptr(pa), InterpValue::Ptr(pb)]).unwrap().status else { panic!() };
                assert_eq!(vs[0].as_u64().unwrap() != 0, diff_at.is_none(), "len={len} diff_at={diff_at:?}");
            }
        }
    }
}
