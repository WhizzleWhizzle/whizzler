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
//! Also inlines core's forward byte searches at O3 on AArch64. A shared
//! zero-allocation pre-scan skips functions without eligible direct callees.

use wz_ir::{
    BlockId, CallTarget, ConstData, FuncEntry, FuncId, Function, ICmpPred, Inst, InstFlags, InstId,
    Module, Opcode, RegionId, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::Tier;
use crate::passes::util::{const_int_of, for_each_inst_value_use, rename_phi_pred};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

#[path = "memchr_inline.rs"]
mod memchr_inline;

const MAX_MEMCMP_INLINE_SITES: usize = 6;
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
            || crate::analysis::callgraph::has_cold_body(func)
            || func.aux_calls.is_empty()
            || func.blocks.is_empty()
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(m) = module else {
            return Ok(PreservedAnalyses::ALL);
        };

        // TargetSpec only accepts little-endian aarch64 (no aarch64_be).
        let scan_bytes =
            cfg.level == OptLevel::Aggressive && cfg.target.target.arch == Arch::AArch64;
        let mut has_memcmp_aux = false;
        let mut has_memchr_aux = false;
        for cd in &func.aux_calls {
            if let CallTarget::Direct(id) = cd.target {
                has_memcmp_aux |= classify_memcmp_callee(m, id).is_some();
                if scan_bytes && !has_memchr_aux {
                    has_memchr_aux = memchr_inline::matches_callee(m, id);
                }
                if has_memcmp_aux && (!scan_bytes || has_memchr_aux) {
                    break;
                }
            }
        }
        let mut preserved = PreservedAnalyses::ALL;
        if has_memchr_aux && memchr_inline::run(func, m) {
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
                if let Some((c, _)) = const_int_of(func, len_v)
                    && (c == 0 || c > MAX_CONST_INLINE_LEN)
                {
                    continue;
                }
                let eq_only = is_bcmp || all_uses_are_eq_ne_zero(func, inst.result);
                if eq_only && const_int_of(func, len_v).is_some() {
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
            expand_memcmp_site(func, site);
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

    let aw0 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[a0.raw()],
        0,
        ValueFlags::NONE,
    );
    let bw0 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[b0.raw()],
        0,
        ValueFlags::NONE,
    );
    let aw1 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[a1.raw()],
        0,
        ValueFlags::NONE,
    );
    let bw1 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[b1.raw()],
        0,
        ValueFlags::NONE,
    );
    let ne0 = append_icmp(func, bb, ICmpPred::Ne, a0, b0);
    let fa = append_val_inst(
        func,
        bb,
        Opcode::Select,
        word_ty,
        &[ne0.raw(), aw0.raw(), aw1.raw()],
        0,
        ValueFlags::NONE,
    );
    let fb = append_val_inst(
        func,
        bb,
        Opcode::Select,
        word_ty,
        &[ne0.raw(), bw0.raw(), bw1.raw()],
        0,
        ValueFlags::NONE,
    );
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
}
