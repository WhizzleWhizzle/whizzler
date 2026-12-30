//! Length-guarded string comparison chain clustering (`StrLenSwitchPass`).
//!
//! Converts cascading `if len == K1 && bytes_eq(...) { ... } else if len == K2 && ...`
//! chains (such as `serde_derive` `FieldVisitor::visit_str` for large structs like
//! Twitter's 40-field `User` and 25-field `Status`) into a single `Opcode::Switch`
//! on `len` that groups same-length candidates in exact first-match order.
//! Downstream AArch64 / x86-64 switch lowering emits an O(1) jump table on `len`
//! instead of an O(N) linear branch chain.
//! Also rewrites same-length byte-slice compare cascades (`>= 3` arms, length `1..=16`)
//! on little-endian targets into 1-level (`L in {1, 2, 4, 8}`) or 2-level (`L in 3..=16`)
//! packed-word `Opcode::Switch` dispatch.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncEntry, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    SwitchData, TypeId, ValueFlags, ValueId,
};
use wz_target::Arch;

use crate::analysis::{CfgInfo, DomTree};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

use super::util::{
    batch_unlink_insts_clean, const_int_of, for_each_inst_value_use, insert_const_int_at_block_top,
    mask_bits, read_immutable_rodata_le, replace_terminator_target, resolve_immutable_rodata_slice,
    sign_extend_bits,
};

const MIN_CHAIN_ARMS: usize = 6;
const MIN_DISTINCT_LENS: usize = 5;
const MAX_CHAIN_ARMS: usize = 128;
const MIN_PACKED_BUCKET_ARMS: usize = 3;
const MAX_PACKED_LEN: usize = 16;

#[derive(Copy, Clone, Debug, Default)]
pub struct StrLenSwitchPass;

impl FunctionPass for StrLenSwitchPass {
    fn name(&self) -> &'static str {
        "str-len-switch"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg_opt.level.is_optimized() || func.blocks.len() < 4 {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut clustered = false;
        if func.blocks.len() >= MIN_CHAIN_ARMS * 2 && has_len_chain_prescan(func) {
            let cfg = analyses.cfg(func).clone();
            let dom = analyses.dom_tree(func).clone();
            if cluster_len_chains(func, &cfg, &dom) {
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                clustered = true;
            }
        }
        let mut packed = false;
        if let Some(m) = module
            && matches!(m.target.arch, Arch::AArch64 | Arch::X86_64 | Arch::Wasm32)
            && has_packed_cmp_prescan(func)
        {
            let cfg = analyses.cfg(func).clone();
            let dom = analyses.dom_tree(func).clone();
            if pack_word_switch_chains(func, m, &cfg, &dom) {
                func.recompute_cfg();
                packed = true;
            }
        }
        if packed {
            Ok(PreservedAnalyses::NONE)
        } else if clustered {
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn has_len_chain_prescan(func: &Function) -> bool {
    if (0..func.blocks.len())
        .filter(|&bi| match_len_eq_branch(func, BlockId::from_usize(bi), None).is_some())
        .take(MIN_CHAIN_ARMS).count() < MIN_CHAIN_ARMS { return false; }
    let mut by_key: FxHashMap<ValueId, (usize, FxHashSet<u128>)> = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        if let Some((key, cval, _, _)) = match_len_eq_branch(func, BlockId::from_usize(bi), None) {
            let e = by_key.entry(key).or_default();
            e.0 += 1;
            e.1.insert(cval);
            if e.0 >= MIN_CHAIN_ARMS && e.1.len() >= MIN_DISTINCT_LENS { return true; }
        }
    }
    false
}

fn has_packed_cmp_prescan(func: &Function) -> bool {
    let (mut br_count, mut has_mem) = (0usize, !func.aux_calls.is_empty());
    for bi in 0..func.blocks.len() {
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() || func.insts[last.index()].op != Opcode::Branch { continue; }
        let ops = func.inst_raw_operands(&func.insts[last.index()]);
        if ops.len() < 3 || ops[1] == ops[2] { continue; }
        br_count += 1;
        if !has_mem {
            has_mem = func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let i = &func.insts[iid.index()];
                i.op == Opcode::Load && !i.flags.contains(InstFlags::VOLATILE)
                    && func.value_type(i.result).and_then(load_byte_width).is_some()
            });
        }
        if br_count >= MIN_PACKED_BUCKET_ARMS && has_mem { return true; }
    }
    false
}

struct ChainArm {
    test_bb: BlockId,
    len_const: u128,
    cmp_bb: BlockId,
    next_bb: BlockId,
    mismatch_srcs: Vec<BlockId>,
}

fn match_len_eq_branch(
    func: &Function,
    bb: BlockId,
    expected_key: Option<ValueId>,
) -> Option<(ValueId, u128, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let t_bb = BlockId::new(ops[1]);
    let f_bb = BlockId::new(ops[2]);
    let cmeta = func.value_meta(cond)?;
    if cmeta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let cinst = func.insts.get(cmeta.def as usize)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let (eq_bb, ne_bb) = match pred {
        ICmpPred::Eq => (t_bb, f_bb),
        ICmpPred::Ne => (f_bb, t_bb),
        _ => return None,
    };
    let cops = func.inst_raw_operands(cinst);
    if cops.len() < 2 {
        return None;
    }
    let va = ValueId::new(cops[0]);
    let vb = ValueId::new(cops[1]);
    let (key, cval, bits) = if let Some((c, b)) = const_int_of(func, vb) {
        (va, c, b)
    } else if let Some((c, b)) = const_int_of(func, va) {
        (vb, c, b)
    } else {
        return None;
    };
    if bits == 0 || bits > 64 {
        return None;
    }
    if let Some(ek) = expected_key
        && ek != key
    {
        return None;
    }
    Some((key, mask_bits(cval, bits), eq_bb, ne_bb))
}

fn is_pure_len_test_block(func: &Function, bb: BlockId) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    for iid in func.block_insts(bb) {
        if iid == last {
            break;
        }
        let op = func.insts[iid.index()].op;
        if !matches!(
            op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ICmp
                | Opcode::Not
                | Opcode::ZExt
                | Opcode::Trunc
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
        ) {
            return false;
        }
    }
    true
}

/// Collects blocks dominated by `cmp_bb` that can reach `next_bb` directly and
/// verifies every block along any mismatch path from `cmp_bb` to `next_bb` is
/// side-effect-free (pure / non-volatile loads / pure calls like `memcmp` are
/// NOT even required to be re-run — we only skip `len == L_other` tests that are
/// provably false when `len == L`).
fn collect_arm_mismatch_srcs(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    cmp_bb: BlockId,
    next_bb: BlockId,
) -> Option<Vec<BlockId>> {
    // All predecessors of `next_bb` other than `test_bb` must come from within
    // `cmp_bb`'s dominated region (verified by caller). Here we collect those
    // dominated blocks with a direct edge to `next_bb` (and verify no multi-edge
    // or EH/Invoke terminators).
    let mut srcs: Vec<BlockId> = Vec::new();
    for &p in cfg.preds(next_bb) {
        if !cfg.is_reachable(p) {
            continue;
        }
        if dom.dominates(cmp_bb, p) {
            let last = func.blocks[p.index()].last_inst;
            if last.is_invalid() {
                return None;
            }
            let term = func.insts[last.index()];
            if !matches!(term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
                return None;
            }
            srcs.push(p);
        }
    }
    Some(srcs)
}

fn cluster_len_chains(func: &mut Function, cfg: &CfgInfo, dom: &DomTree) -> bool {
    let n = func.blocks.len();
    let mut visited_heads: FxHashSet<BlockId> = FxHashSet::default();
    let mut any_changed = false;

    for bi in 0..n {
        let head = BlockId::from_usize(bi);
        if visited_heads.contains(&head) || !cfg.is_reachable(head) {
            continue;
        }
        let Some((len_key, first_len, first_cmp, first_next)) =
            match_len_eq_branch(func, head, None)
        else {
            continue;
        };
        if first_cmp == head || first_next == head || first_cmp == first_next {
            continue;
        }
        if cfg.preds(first_cmp) != [head] {
            continue;
        }
        let first_cmp_first = func.blocks[first_cmp.index()].first_inst;
        if first_cmp_first.is_valid()
            && matches!(
                func.insts[first_cmp_first.index()].op,
                Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
            )
        {
            continue;
        }
        let Some(first_mismatches) =
            collect_arm_mismatch_srcs(func, cfg, dom, first_cmp, first_next)
        else {
            continue;
        };

        let mut arms: Vec<ChainArm> = vec![ChainArm {
            test_bb: head,
            len_const: first_len,
            cmp_bb: first_cmp,
            next_bb: first_next,
            mismatch_srcs: first_mismatches,
        }];
        let mut chain_test_set: FxHashSet<BlockId> = FxHashSet::default();
        chain_test_set.insert(head);

        while arms.len() < MAX_CHAIN_ARMS {
            let prev = arms.last().unwrap();
            let cur = prev.next_bb;
            if cur == BlockId::new(0)
                || chain_test_set.contains(&cur)
                || visited_heads.contains(&cur)
                || !cfg.is_reachable(cur)
                || !dom.dominates(head, cur)
            {
                break;
            }
            // Every reachable pred of `cur` must be `prev.test_bb` or in `prev.mismatch_srcs`.
            let preds_ok = cfg.preds(cur).iter().all(|&p| {
                !cfg.is_reachable(p) || p == prev.test_bb || prev.mismatch_srcs.contains(&p)
            });
            if !preds_ok {
                break;
            }
            // `cur` must have no Phis and only pure length-test instructions.
            let cfirst = func.blocks[cur.index()].first_inst;
            if cfirst.is_valid() && func.insts[cfirst.index()].op == Opcode::Phi {
                break;
            }
            if !is_pure_len_test_block(func, cur) {
                break;
            }
            let Some((_, len_c, cmp_bb, next_bb)) = match_len_eq_branch(func, cur, Some(len_key))
            else {
                break;
            };
            if cmp_bb == cur
                || next_bb == cur
                || cmp_bb == next_bb
                || chain_test_set.contains(&cmp_bb)
                || chain_test_set.contains(&next_bb)
                || cfg.preds(cmp_bb) != [cur]
            {
                break;
            }
            let cmp_first = func.blocks[cmp_bb.index()].first_inst;
            if cmp_first.is_valid()
                && matches!(
                    func.insts[cmp_first.index()].op,
                    Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
                )
            {
                break;
            }
            let Some(mismatches) = collect_arm_mismatch_srcs(func, cfg, dom, cmp_bb, next_bb)
            else {
                break;
            };
            chain_test_set.insert(cur);
            arms.push(ChainArm {
                test_bb: cur,
                len_const: len_c,
                cmp_bb,
                next_bb,
                mismatch_srcs: mismatches,
            });
        }

        if arms.len() < MIN_CHAIN_ARMS {
            continue;
        }
        let fallback_bb = arms.last().unwrap().next_bb;
        let fb_first = func.blocks[fallback_bb.index()].first_inst;
        if fb_first.is_valid()
            && matches!(
                func.insts[fb_first.index()].op,
                Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
            )
        {
            continue;
        }
        // Check that every distinct length has >= MIN_DISTINCT_LENS buckets.
        let mut buckets: FxHashMap<u128, Vec<usize>> = FxHashMap::default();
        let mut bucket_order: Vec<u128> = Vec::new();
        for (i, arm) in arms.iter().enumerate() {
            buckets
                .entry(arm.len_const)
                .or_insert_with(|| {
                    bucket_order.push(arm.len_const);
                    Vec::new()
                })
                .push(i);
        }
        if bucket_order.len() < MIN_DISTINCT_LENS {
            continue;
        }

        // Verify no value defined inside removed test blocks `arms[1..]` is used outside `arms[1..]`.
        let mut removed_defs: FxHashSet<ValueId> = FxHashSet::default();
        for arm in &arms[1..] {
            for iid in func.block_insts(arm.test_bb) {
                let res = func.insts[iid.index()].result;
                if res.is_valid() {
                    removed_defs.insert(res);
                }
            }
        }
        if !removed_defs.is_empty() {
            let mut ext_use = false;
            'check_uses: for bi2 in 0..func.blocks.len() {
                let b2 = BlockId::from_usize(bi2);
                if b2 != head && chain_test_set.contains(&b2) {
                    continue;
                }
                for iid in func.block_insts(b2) {
                    let inst = func.insts[iid.index()];
                    for_each_inst_value_use(func, &inst, |u| {
                        if removed_defs.contains(&u) {
                            ext_use = true;
                        }
                    });
                    if ext_use {
                        break 'check_uses;
                    }
                }
            }
            if ext_use {
                continue;
            }
        }

        if func.aux_switches.len() >= u16::MAX as usize {
            continue;
        }

        // Apply rewrite:
        // 1. Within each length bucket `[i0, i1, ..., ik]`, redirect arm `ij`'s mismatch
        //    exits (which pointed to `arms[ij].next_bb`) to `arms[i_{j+1}].cmp_bb`, and
        //    arm `ik`'s mismatch exits to `fallback_bb`.
        for &len_c in &bucket_order {
            let idxs = &buckets[&len_c];
            for pos in 0..idxs.len() {
                let ai = idxs[pos];
                let new_miss_tgt = if pos + 1 < idxs.len() {
                    arms[idxs[pos + 1]].cmp_bb
                } else {
                    fallback_bb
                };
                let old_miss_tgt = arms[ai].next_bb;
                if new_miss_tgt != old_miss_tgt {
                    for &msrc in &arms[ai].mismatch_srcs {
                        replace_terminator_target(func, msrc, old_miss_tgt, new_miss_tgt);
                    }
                }
            }
        }

        // 2. Replace `head`'s terminator with `Switch(len_key, fallback_bb, cases)`.
        let cases: Vec<(u128, BlockId)> = bucket_order
            .iter()
            .map(|&len_c| (len_c, arms[buckets[&len_c][0]].cmp_bb))
            .collect();
        let sw_aux = func.aux_switches.len() as u16;
        func.aux_switches.push(SwitchData { cases });
        let (ops_start, ops_len) = func.push_operands(&[len_key.raw(), fallback_bb.raw()]);
        let head_last = func.blocks[head.index()].last_inst;
        func.insts[head_last.index()] = Inst {
            op: Opcode::Switch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: sw_aux,
        };
        func.branch_weights.retain(|&(b, _, _)| b != head);

        for arm in &arms {
            visited_heads.insert(arm.test_bb);
        }
        any_changed = true;
    }

    any_changed
}

fn load_byte_width(ty: TypeId) -> Option<usize> {
    match ty {
        TypeId::I8 => Some(1), TypeId::I16 => Some(2), TypeId::I32 => Some(4), TypeId::I64 => Some(8),
        _ => None,
    }
}

fn word_ty(w: usize) -> TypeId {
    match w { 1 => TypeId::I8, 2 => TypeId::I16, 4 => TypeId::I32, 8 => TypeId::I64, _ => unreachable!() }
}

fn pack_le_bytes(bytes: &[u8]) -> u128 {
    bytes.iter().enumerate().fold(0u128, |a, (i, &b)| a | (u128::from(b) << (i * 8)))
}

fn single_reachable_pred(cfg: &CfgInfo, bb: BlockId) -> Option<BlockId> {
    let mut it = cfg.preds(bb).iter().copied().filter(|&p| cfg.is_reachable(p));
    let first = it.next()?;
    it.next().is_none().then_some(first)
}

fn block_is_eh_pad(func: &Function, bb: BlockId) -> bool {
    func.block_insts(bb).find(|&i| func.insts[i.index()].op != Opcode::Phi).is_some_and(|i| matches!(
        func.insts[i.index()].op,
        Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
    ))
}

fn decompose_const_ptr(func: &Function, mut p: ValueId) -> Option<(ValueId, i64)> {
    let mut off = 0i64;
    for _ in 0..8 {
        let m = func.value_meta(p)?;
        if m.flags.contains(ValueFlags::IS_PARAM) { return Some((p, off)); }
        let inst = func.insts.get(m.def as usize)?;
        match inst.op {
            Opcode::Bitcast => p = ValueId::new(*func.inst_raw_operands(inst).first()?),
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(inst);
                let Some((c, b)) = ops.get(1).and_then(|&w| const_int_of(func, ValueId::new(w))) else { return Some((p, off)); };
                if b != 32 && b != 64 { return Some((p, off)); }
                off = off.checked_add(i64::try_from(sign_extend_bits(c, b)).ok()?)?;
                p = ValueId::new(ops[0]);
            }
            _ => return Some((p, off)),
        }
    }
    Some((p, off))
}

#[derive(Clone, Copy)]
struct ByteChunk {
    base: ValueId, off: i64, len: usize, bytes: [u8; MAX_PACKED_LEN], load_bb: BlockId, mem_inst: InstId,
}

struct ByteCmpArm {
    cmp_bb: BlockId, base: ValueId, min_off: i64, len: usize,
    bytes: [u8; MAX_PACKED_LEN], hit_bb: BlockId, miss_bb: BlockId, load_bbs: Vec<BlockId>,
}

struct ChunkExtractCtx<'a> {
    func: &'a Function, module: &'a Module, cmp_bb: BlockId,
    known_len: Option<(ValueId, usize)>, chunks: Vec<ByteChunk>, ro_loads: Vec<InstId>,
}

impl<'a> ChunkExtractCtx<'a> {
    fn def_inst(&self, v: ValueId) -> Option<(InstId, Inst, TypeId)> {
        let m = self.func.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) { return None; }
        let iid = InstId::new(m.def);
        Some((iid, *self.func.insts.get(iid.index())?, m.ty))
    }

    fn extract_const_or_rodata(&self, v: ValueId) -> Option<(u128, Option<InstId>)> {
        if let Some((c, _)) = const_int_of(self.func, v) { return Some((c, None)); }
        let (iid, inst, ty) = self.def_inst(v)?;
        if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) { return None; }
        let ptr = ValueId::new(*self.func.inst_raw_operands(&inst).first()?);
        Some((read_immutable_rodata_le(self.func, self.module, ptr, load_byte_width(ty)?)?, Some(iid)))
    }

    fn extract_runtime_load(&self, mut v: ValueId, cval: u128) -> Option<ByteChunk> {
        let mut zext_seen = false;
        loop {
            let (iid, inst, ty) = self.def_inst(v)?;
            match inst.op {
                Opcode::ZExt if !zext_seen => { zext_seen = true; v = ValueId::new(*self.func.inst_raw_operands(&inst).first()?); }
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
                    let w = load_byte_width(ty)?;
                    if cval > (u128::MAX >> (128 - w * 8)) { return None; }
                    let lp = ValueId::new(*self.func.inst_raw_operands(&inst).first()?);
                    if resolve_immutable_rodata_slice(self.func, self.module, lp, 0, w).is_some() { return None; }
                    let (base, off) = decompose_const_ptr(self.func, lp)?;
                    let load_bb = self.func.inst_links[iid.index()].block;
                    if load_bb.is_invalid() { return None; }
                    let mut bytes = [0u8; MAX_PACKED_LEN];
                    bytes[..w].copy_from_slice(&cval.to_le_bytes()[..w]);
                    return Some(ByteChunk { base, off, len: w, bytes, load_bb, mem_inst: iid });
                }
                _ => return None,
            }
        }
    }

    fn extract_memcmp(&self, mut v: ValueId) -> Option<ByteChunk> {
        for _ in 0..2 {
            let (iid, inst, _) = self.def_inst(v)?;
            match inst.op {
                Opcode::SExt | Opcode::ZExt => v = ValueId::new(*self.func.inst_raw_operands(&inst).first()?),
                Opcode::Call if self.func.inst_links[iid.index()].block == self.cmp_bb => {
                    let CallTarget::Direct(cid) = self.func.aux_calls.get(inst.aux as usize)?.target else { return None };
                    let &FuncEntry::Extern(ei) = self.module.func_index.get(cid.index())? else { return None };
                    let ext = self.module.extern_funcs.get(ei as usize)?;
                    let canon = ext.name.strip_prefix('_').unwrap_or(ext.name.as_str());
                    if !matches!(canon, "memcmp" | "bcmp") || ext.sig.variadic || ext.sig.params.len() != 3
                        || ext.sig.params[0] != TypeId::PTR || ext.sig.params[1] != TypeId::PTR
                        || ext.sig.params[2].int_bits().is_none() || ext.sig.returns.len() != 1
                        || ext.sig.returns[0].int_bits().is_none() { return None; }
                    let ops = self.func.inst_raw_operands(&inst);
                    if ops.len() != 3 { return None; }
                    let (p1, p2, lv) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
                    let len = if let Some((c, _)) = const_int_of(self.func, lv) { usize::try_from(c).ok()? }
                    else if let Some((kv, kl)) = self.known_len && kv == lv { kl } else { return None };
                    if !(1..=MAX_PACKED_LEN).contains(&len) { return None; }
                    let (rt, ro) = match (
                        resolve_immutable_rodata_slice(self.func, self.module, p1, 0, len),
                        resolve_immutable_rodata_slice(self.func, self.module, p2, 0, len),
                    ) { (None, Some(s)) => (p1, s), (Some(s), None) => (p2, s), _ => return None };
                    let (base, off) = decompose_const_ptr(self.func, rt)?;
                    let mut bytes = [0u8; MAX_PACKED_LEN];
                    bytes[..len].copy_from_slice(ro);
                    return Some(ByteChunk { base, off, len, bytes, load_bb: self.cmp_bb, mem_inst: iid });
                }
                _ => return None,
            }
        }
        None
    }

    fn extract_pair_eq(&mut self, va: ValueId, vb: ValueId) -> bool {
        for (lhs, rhs) in [(va, vb), (vb, va)] {
            if let Some((c, ro_ld)) = self.extract_const_or_rodata(rhs) && let Some(ch) = self.extract_runtime_load(lhs, c) {
                self.chunks.push(ch);
                if let Some(iid) = ro_ld { self.ro_loads.push(iid); }
                return true;
            }
        }
        false
    }

    fn extract_zero_diff(&mut self, mut v: ValueId, depth: u8) -> bool {
        if depth > 8 || self.chunks.len() >= 16 { return false; }
        for _ in 0..2 {
            let Some((_, inst, _)) = self.def_inst(v) else { return false };
            if !matches!(inst.op, Opcode::ZExt | Opcode::SExt) { break; }
            let Some(&inner) = self.func.inst_raw_operands(&inst).first() else { return false };
            let iv = ValueId::new(inner);
            if self.func.value_type(iv) == Some(TypeId::I1) { return false; }
            v = iv;
        }
        if let Some(mc) = self.extract_memcmp(v) { self.chunks.push(mc); return true; }
        let Some((_, inst, _)) = self.def_inst(v) else { return false };
        let pair = { let o = self.func.inst_raw_operands(&inst); (o.len() >= 2).then(|| (ValueId::new(o[0]), ValueId::new(o[1]))) };
        match inst.op {
            Opcode::Or => {
                let Some((a, b)) = pair else { return false };
                let (sc, sr) = (self.chunks.len(), self.ro_loads.len());
                if self.extract_zero_diff(a, depth + 1) && self.extract_zero_diff(b, depth + 1) { return true; }
                self.chunks.truncate(sc); self.ro_loads.truncate(sr); false
            }
            Opcode::Xor | Opcode::Sub => pair.is_some_and(|(a, b)| self.extract_pair_eq(a, b)),
            Opcode::Load => self.extract_runtime_load(v, 0).is_some_and(|ch| { self.chunks.push(ch); true }),
            _ => false,
        }
    }

    fn extract_eq(&mut self, cond: ValueId, want_true: bool, depth: u8) -> bool {
        if depth > 8 || self.chunks.len() >= 16 { return false; }
        let Some((_, inst, _)) = self.def_inst(cond) else { return false };
        let (o0, o1) = { let o = self.func.inst_raw_operands(&inst); (o.first().copied().map(ValueId::new), o.get(1).copied().map(ValueId::new)) };
        match inst.op {
            Opcode::Not => o0.is_some_and(|a| self.extract_eq(a, !want_true, depth + 1)),
            Opcode::And | Opcode::Or if (inst.op == Opcode::And) == want_true => {
                let (Some(a), Some(b)) = (o0, o1) else { return false };
                let (sc, sr) = (self.chunks.len(), self.ro_loads.len());
                if self.extract_eq(a, want_true, depth + 1) && self.extract_eq(b, want_true, depth + 1) { return true; }
                self.chunks.truncate(sc); self.ro_loads.truncate(sr); false
            }
            Opcode::ICmp => {
                let (Some(va), Some(vb), Some(rp)) = (o0, o1, ICmpPred::from_u16(inst.aux)) else { return false };
                let eff_eq = match (rp, want_true) {
                    (ICmpPred::Eq, true) | (ICmpPred::Ne, false) => true,
                    (ICmpPred::Ne, true) | (ICmpPred::Eq, false) => false,
                    _ => return false,
                };
                let co = const_int_of(self.func, vb).map(|(c, _)| (c, va)).or_else(|| const_int_of(self.func, va).map(|(c, _)| (c, vb)));
                if let Some((c, other)) = co && let Some((_, oi, _)) = self.def_inst(other)
                    && let Some(&ir) = self.func.inst_raw_operands(&oi).first()
                    && self.func.value_type(ValueId::new(ir)) == Some(TypeId::I1)
                {
                    let iw = match (oi.op, eff_eq, c) {
                        (Opcode::ZExt | Opcode::SExt, true, 0) | (Opcode::ZExt, false, 1) => Some(false),
                        (Opcode::ZExt | Opcode::SExt, false, 0) | (Opcode::ZExt, true, 1) => Some(true),
                        _ => None,
                    };
                    if let Some(w) = iw { return self.extract_eq(ValueId::new(ir), w, depth + 1); }
                }
                if !eff_eq { return false; }
                let (sc, sr) = (self.chunks.len(), self.ro_loads.len());
                for (lhs, rhs) in [(va, vb), (vb, va)] {
                    if const_int_of(self.func, rhs).is_some_and(|(c, _)| c == 0) && self.extract_zero_diff(lhs, depth + 1) { return true; }
                    self.chunks.truncate(sc); self.ro_loads.truncate(sr);
                }
                self.extract_pair_eq(va, vb)
            }
            _ => false,
        }
    }
}

fn match_byte_cmp_block(func: &Function, module: &Module, cmp_bb: BlockId, known_len: Option<(ValueId, usize)>) -> Option<ByteCmpArm> {
    let (first, last) = (func.blocks[cmp_bb.index()].first_inst, func.blocks[cmp_bb.index()].last_inst);
    if first.is_invalid() || last.is_invalid() || matches!(
        func.insts[first.index()].op,
        Opcode::Phi | Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch
    ) { return None; }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch { return None; }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] { return None; }
    let (cond, t_bb, f_bb) = (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2]));
    let mut ctx = ChunkExtractCtx { func, module, cmp_bb, known_len, chunks: Vec::new(), ro_loads: Vec::new() };
    let (hit_bb, miss_bb) = if ctx.extract_eq(cond, true, 0) && !ctx.chunks.is_empty() { (t_bb, f_bb) } else {
        ctx.chunks.clear(); ctx.ro_loads.clear();
        if ctx.extract_eq(cond, false, 0) && !ctx.chunks.is_empty() { (f_bb, t_bb) } else { return None; }
    };
    let mut matched_mem: FxHashSet<InstId> = ctx.chunks.iter().map(|c| c.mem_inst).collect();
    matched_mem.extend(ctx.ro_loads.iter().copied());
    for iid in func.block_insts(cmp_bb) {
        if iid == last { break; }
        let ok = match func.insts[iid.index()].op {
            Opcode::ConstInt | Opcode::ConstZero | Opcode::AddrOfGlobal | Opcode::PtrOffset
            | Opcode::Bitcast | Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::And
            | Opcode::Or | Opcode::Xor | Opcode::Not | Opcode::Sub | Opcode::ICmp
            | Opcode::LifetimeStart | Opcode::LifetimeEnd => true,
            Opcode::Load | Opcode::Call => matched_mem.contains(&iid),
            _ => false,
        };
        if !ok { return None; }
    }
    let (base, mut min_off) = (ctx.chunks[0].base, ctx.chunks[0].off);
    let mut max_end = min_off.checked_add(ctx.chunks[0].len as i64)?;
    for ch in &ctx.chunks[1..] {
        if ch.base != base { return None; }
        min_off = min_off.min(ch.off);
        max_end = max_end.max(ch.off.checked_add(ch.len as i64)?);
    }
    let total_len = usize::try_from(max_end.checked_sub(min_off)?).ok()?;
    if !(1..=MAX_PACKED_LEN).contains(&total_len) { return None; }
    let (mut expected, mut load_bbs) = ([None::<u8>; MAX_PACKED_LEN], Vec::with_capacity(ctx.chunks.len()));
    for ch in &ctx.chunks {
        let rel = usize::try_from(ch.off.checked_sub(min_off)?).ok()?;
        for (slot, &b) in expected[rel..rel + ch.len].iter_mut().zip(&ch.bytes[..ch.len]) {
            match *slot { None => *slot = Some(b), Some(p) if p == b => {} Some(_) => return None }
        }
        if !load_bbs.contains(&ch.load_bb) { load_bbs.push(ch.load_bb); }
    }
    let mut bytes = [0u8; MAX_PACKED_LEN];
    for (dst, &src) in bytes[..total_len].iter_mut().zip(&expected[..total_len]) { *dst = src?; }
    Some(ByteCmpArm { cmp_bb, base, min_off, len: total_len, bytes, hit_bb, miss_bb, load_bbs })
}

fn collect_known_len_heads(func: &Function, cfg: &CfgInfo) -> FxHashMap<BlockId, (ValueId, usize)> {
    let mut map = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        let (bb, last) = (BlockId::from_usize(bi), func.blocks[bi].last_inst);
        if !cfg.is_reachable(bb) || last.is_invalid() { continue; }
        let term = func.insts[last.index()];
        if term.op == Opcode::Switch {
            let ops = func.inst_raw_operands(&term);
            let (Some(&s), Some(&d), Some(sw)) = (ops.first(), ops.get(1), func.aux_switches.get(term.aux as usize)) else { continue };
            let scrut = ValueId::new(s);
            let (lv, bias) = func.value_meta(scrut).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                .and_then(|m| func.insts.get(m.def as usize)).filter(|i| i.op == Opcode::Sub)
                .and_then(|i| {
                    let so = func.inst_raw_operands(i);
                    let (c, b) = const_int_of(func, ValueId::new(*so.get(1)?))?;
                    ((b == 32 || b == 64) && c <= 4096).then(|| (ValueId::new(so[0]), c as u64))
                }).unwrap_or((scrut, 0));
            let mut counts: FxHashMap<BlockId, usize> = FxHashMap::default();
            for &(_, t) in &sw.cases { *counts.entry(t).or_default() += 1; }
            for &(k, t) in &sw.cases {
                if t != BlockId::new(d) && counts.get(&t) == Some(&1) && single_reachable_pred(cfg, t) == Some(bb)
                    && let Some(l) = k.checked_add(u128::from(bias)).and_then(|v| usize::try_from(v).ok())
                    && (1..=MAX_PACKED_LEN).contains(&l) { map.insert(t, (lv, l)); }
            }
        } else if let Some((lv, c, eq_bb, _)) = match_len_eq_branch(func, bb, None)
            && single_reachable_pred(cfg, eq_bb) == Some(bb)
            && let Ok(l) = usize::try_from(c) && (1..=MAX_PACKED_LEN).contains(&l) { map.insert(eq_bb, (lv, l)); }
    }
    map
}

fn append_val(func: &mut Function, bb: BlockId, op: Opcode, ty: TypeId, ops: &[u32], aux: u16) -> ValueId {
    let val = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(ops);
    let iid = func.append_inst(bb, Inst { op, flags: InstFlags::NONE, result: val, ops_start, ops_len, aux });
    func.values[val.index()].def = iid.raw();
    val
}

fn append_term(func: &mut Function, bb: BlockId, op: Opcode, ops: &[u32], aux: u16) {
    let (ops_start, ops_len) = if ops.is_empty() { (0, 0) } else { func.push_operands(ops) };
    func.append_inst(bb, Inst { op, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start, ops_len, aux });
}

fn append_switch(func: &mut Function, bb: BlockId, scrut: ValueId, def: BlockId, cases: Vec<(u128, BlockId)>) {
    let aux = func.aux_switches.len() as u16;
    func.aux_switches.push(SwitchData { cases });
    append_term(func, bb, Opcode::Switch, &[scrut.raw(), def.raw()], aux);
}

fn new_block_like(func: &mut Function, like: BlockId) -> BlockId {
    let b = func.create_block();
    func.blocks[b.index()].cold = func.blocks[like.index()].cold;
    func.blocks[b.index()].region = func.blocks[like.index()].region;
    b
}

fn block_phi_vals_for_pred(func: &Function, bb: BlockId, pred: BlockId) -> Option<Vec<ValueId>> {
    let mut vals = Vec::new();
    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi { break; }
        let mut found = None;
        func.for_each_phi_incoming(&inst, |p, v| if p == pred { found = Some(v); });
        vals.push(found?);
    }
    Some(vals)
}

fn rewrite_block_phis(func: &mut Function, bb: BlockId, remove: &FxHashSet<BlockId>, add: &[(BlockId, Vec<ValueId>)]) {
    let (mut cur, mut idx, mut words) = (func.blocks[bb.index()].first_inst, 0usize, Vec::new());
    while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
        let (next, inst) = (func.inst_links[cur.index()].next, func.insts[cur.index()]);
        words.clear();
        func.for_each_phi_incoming(&inst, |p, v| if !remove.contains(&p) { words.push(p.raw()); words.push(v.raw()); });
        for (np, vals) in add { words.push(np.raw()); words.push(vals[idx].raw()); }
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[cur.index()].ops_start = ops_start;
        func.insts[cur.index()].ops_len = ops_len;
        idx += 1; cur = next;
    }
}

fn pack_word_switch_chains(func: &mut Function, module: &Module, cfg: &CfgInfo, dom: &DomTree) -> bool {
    let known_len_heads = collect_known_len_heads(func, cfg);
    let (orig_blocks, mut visited, mut changed) = (func.blocks.len(), FxHashSet::default(), false);
    for bi in 0..orig_blocks {
        let head = BlockId::from_usize(bi);
        if visited.contains(&head) || !cfg.is_reachable(head) { continue; }
        let known_len = known_len_heads.get(&head).copied();
        let Some(first) = match_byte_cmp_block(func, module, head, known_len) else { continue };
        if !first.load_bbs.iter().all(|&b| b == head) { continue; }
        if let Some(prev) = single_reachable_pred(cfg, head) && !visited.contains(&prev)
            && let Some(pa) = match_byte_cmp_block(func, module, prev, known_len_heads.get(&prev).copied())
            && pa.miss_bb == head && pa.base == first.base && pa.min_off == first.min_off && pa.len == first.len { continue; }
        let (mut chain_set, mut arms) = (FxHashSet::default(), vec![first]);
        chain_set.insert(head);
        while arms.len() < MAX_CHAIN_ARMS {
            let (prev_bb, next_bb) = (arms.last().unwrap().cmp_bb, arms.last().unwrap().miss_bb);
            if next_bb == BlockId::new(0) || chain_set.contains(&next_bb) || visited.contains(&next_bb)
                || !cfg.is_reachable(next_bb) || single_reachable_pred(cfg, next_bb) != Some(prev_bb) { break; }
            let Some(arm) = match_byte_cmp_block(func, module, next_bb, known_len) else { break };
            if arm.base != arms[0].base || arm.min_off != arms[0].min_off || arm.len != arms[0].len
                || !arm.load_bbs.iter().all(|&b| b == next_bb || chain_set.contains(&b)) { break; }
            chain_set.insert(next_bb); arms.push(arm);
        }
        if arms.len() < MIN_PACKED_BUCKET_ARMS { continue; }
        let base_ok = func.value_meta(arms[0].base).is_some_and(|m| m.flags.contains(ValueFlags::IS_PARAM) || {
            let db = func.inst_links[m.def as usize].block;
            db.is_valid() && !chain_set.contains(&db) && dom.dominates(db, head)
        });
        if base_ok && rewrite_packed_word_chain(func, module, &arms, &chain_set) {
            visited.extend(chain_set); changed = true;
        }
    }
    changed
}

fn rewrite_packed_word_chain(
    func: &mut Function, module: &Module, arms: &[ByteCmpArm], chain_set: &FxHashSet<BlockId>,
) -> bool {
    let (dispatch_bb, fallback_bb) = (arms[0].cmp_bb, arms.last().unwrap().miss_bb);
    if chain_set.contains(&fallback_bb) || block_is_eh_pad(func, fallback_bb)
        || arms.iter().any(|a| chain_set.contains(&a.hit_bb) || a.hit_bb == fallback_bb || block_is_eh_pad(func, a.hit_bb))
    { return false; }
    let (mut seen_bytes, mut kept_arms) = (FxHashSet::default(), Vec::new());
    for (idx, arm) in arms.iter().enumerate() { if seen_bytes.insert(arm.bytes) { kept_arms.push(idx); } }
    if kept_arms.len() < 2 { return false; }
    let (len, is_case_a) = (arms[0].len, matches!(arms[0].len, 1 | 2 | 4 | 8));
    let (prefix_w, groups): (usize, Vec<(u128, Vec<usize>)>) = if is_case_a { (len, Vec::new()) } else {
        let w = if len >= 8 { 8 } else if len >= 4 { 4 } else { 2 };
        #[allow(clippy::type_complexity)]
        let (mut gidx, mut gs): (FxHashMap<u128, usize>, Vec<(u128, Vec<usize>)>) = (FxHashMap::default(), Vec::new());
        for &ai in &kept_arms {
            let p = pack_le_bytes(&arms[ai].bytes[..w]);
            if let Some(&gi) = gidx.get(&p) { gs[gi].1.push(ai); }
            else { gidx.insert(p, gs.len()); gs.push((p, vec![ai])); }
        }
        if gs.len() < 2 { return false; }
        (w, gs)
    };
    let need_sw = if is_case_a { 1 } else { 1 + groups.iter().filter(|(_, g)| g.len() >= 2).count() };
    if func.aux_switches.len() + need_sw >= u16::MAX as usize { return false; }
    let Some(fb_phi_vals) = block_phi_vals_for_pred(func, fallback_bb, arms.last().unwrap().cmp_bb) else { return false };
    let mut arm_hit_phis = vec![Vec::new(); arms.len()];
    for &ai in &kept_arms {
        let Some(pv) = block_phi_vals_for_pred(func, arms[ai].hit_bb, arms[ai].cmp_bb) else { return false };
        arm_hit_phis[ai] = pv;
    }
    let mut chain_defs: FxHashSet<ValueId> = FxHashSet::default();
    for arm in arms {
        for iid in func.block_insts(arm.cmp_bb) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() { chain_defs.insert(r); }
        }
    }
    if !chain_defs.is_empty() {
        for bi in 0..func.blocks.len() {
            if chain_set.contains(&BlockId::from_usize(bi)) { continue; }
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let mut ext = false;
                for_each_inst_value_use(func, &func.insts[iid.index()], |u| if chain_defs.contains(&u) { ext = true; });
                if ext { return false; }
            }
        }
    }
    func.branch_weights.retain(|&(b, _, _)| !chain_set.contains(&b));
    let dead_insts: Vec<InstId> = arms.iter().flat_map(|a| func.block_insts(a.cmp_bb)).collect();
    batch_unlink_insts_clean(func, &dead_insts);
    let ptr_int_ty = if module.target.pointer_bytes() == 4 { TypeId::I32 } else { TypeId::I64 };
    let eff_ptr = if arms[0].min_off == 0 { arms[0].base } else {
        let ov = insert_const_int_at_block_top(func, dispatch_bb, ptr_int_ty, arms[0].min_off as u64 as u128);
        append_val(func, dispatch_bb, Opcode::PtrOffset, TypeId::PTR, &[arms[0].base.raw(), ov.raw()], 0)
    };
    #[allow(clippy::type_complexity)]
    let (mut hit_edges, mut hit_seen): (FxHashMap<BlockId, Vec<(BlockId, Vec<ValueId>)>>, FxHashMap<(BlockId, BlockId), Vec<ValueId>>) = (FxHashMap::default(), FxHashMap::default());
    let mut resolve_hit = |func: &mut Function, src_bb: BlockId, ai: usize| -> BlockId {
        let (hit_bb, pv) = (arms[ai].hit_bb, &arm_hit_phis[ai]);
        if pv.is_empty() { return hit_bb; }
        if let Some(ex) = hit_seen.get(&(src_bb, hit_bb)) {
            if ex == pv { return hit_bb; }
            let tramp = new_block_like(func, dispatch_bb);
            append_term(func, tramp, Opcode::Jump, &[hit_bb.raw()], 0);
            hit_seen.insert((tramp, hit_bb), pv.clone());
            hit_edges.entry(hit_bb).or_default().push((tramp, pv.clone()));
            tramp
        } else {
            hit_seen.insert((src_bb, hit_bb), pv.clone());
            hit_edges.entry(hit_bb).or_default().push((src_bb, pv.clone()));
            hit_bb
        }
    };
    let new_fb_preds = if is_case_a {
        let word = append_val(func, dispatch_bb, Opcode::Load, word_ty(len), &[eff_ptr.raw(), 1], 0);
        let cases = kept_arms.iter().map(|&ai| (pack_le_bytes(&arms[ai].bytes[..len]), resolve_hit(func, dispatch_bb, ai))).collect();
        append_switch(func, dispatch_bb, word, fallback_bb, cases);
        vec![dispatch_bb]
    } else {
        let (ty, tail_off) = (word_ty(prefix_w), len - prefix_w);
        let pword = append_val(func, dispatch_bb, Opcode::Load, ty, &[eff_ptr.raw(), 1], 0);
        let (mut outer_cases, mut fb_preds) = (Vec::with_capacity(groups.len()), vec![dispatch_bb]);
        for (pkey, g_arms) in groups {
            let gbb = new_block_like(func, dispatch_bb);
            outer_cases.push((pkey, gbb)); fb_preds.push(gbb);
            let ov = insert_const_int_at_block_top(func, gbb, ptr_int_ty, tail_off as u128);
            let tptr = append_val(func, gbb, Opcode::PtrOffset, TypeId::PTR, &[eff_ptr.raw(), ov.raw()], 0);
            let tword = append_val(func, gbb, Opcode::Load, ty, &[tptr.raw(), 1], 0);
            if g_arms.len() == 1 {
                let ai = g_arms[0];
                let exp = insert_const_int_at_block_top(func, gbb, ty, pack_le_bytes(&arms[ai].bytes[tail_off..len]));
                let eq = append_val(func, gbb, Opcode::ICmp, TypeId::I1, &[tword.raw(), exp.raw()], ICmpPred::Eq as u16);
                let tgt = resolve_hit(func, gbb, ai);
                append_term(func, gbb, Opcode::Branch, &[eq.raw(), tgt.raw(), fallback_bb.raw()], 0);
            } else {
                let cases = g_arms.iter().map(|&ai| (pack_le_bytes(&arms[ai].bytes[tail_off..len]), resolve_hit(func, gbb, ai))).collect();
                append_switch(func, gbb, tword, fallback_bb, cases);
            }
        }
        append_switch(func, dispatch_bb, pword, fallback_bb, outer_cases);
        fb_preds
    };
    for arm in &arms[1..] { append_term(func, arm.cmp_bb, Opcode::Unreachable, &[], 0); }
    let mut touched_hits: Vec<BlockId> = Vec::new();
    for arm in arms { if !touched_hits.contains(&arm.hit_bb) { touched_hits.push(arm.hit_bb); } }
    for hit_bb in touched_hits {
        let add = hit_edges.remove(&hit_bb).unwrap_or_default();
        rewrite_block_phis(func, hit_bb, chain_set, &add);
    }
    if !fb_phi_vals.is_empty() {
        let mut fb_rem = FxHashSet::default();
        fb_rem.insert(arms.last().unwrap().cmp_bb);
        let fb_add: Vec<_> = new_fb_preds.into_iter().map(|p| (p, fb_phi_vals.clone())).collect();
        rewrite_block_phis(func, fallback_bb, &fb_rem, &fb_add);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        DataSection, ExternAction, FuncId, InterpConfig, InterpError, InterpStatus, InterpValue,
        Interpreter, ModuleBuilder, ShadowMemory, Signature, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn clusters_string_length_chain_into_switch_preserving_same_length_order() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "visit_str_chain",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        // 7 arms with lengths [2, 6, 4, 6, 9, 11, 3] (6 distinct lengths, two of length 6).
        let lens = [2u128, 6, 4, 6, 9, 11, 3];
        {
            let mut fb = mb.build_function(fid);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let test_bbs: Vec<_> = (0..lens.len()).map(|_| fb.create_block()).collect();
            let cmp_bbs: Vec<_> = (0..lens.len()).map(|_| fb.create_block()).collect();
            let hit_bbs: Vec<_> = (0..lens.len()).map(|_| fb.create_block()).collect();
            let fallback = fb.create_block();

            for i in 0..lens.len() {
                let next_bb = if i + 1 < lens.len() {
                    test_bbs[i + 1]
                } else {
                    fallback
                };
                fb.switch_to_block(test_bbs[i]);
                let lc = fb.const_int(TypeId::I64, lens[i]);
                let eq_len = fb.icmp(ICmpPred::Eq, len, lc);
                fb.branch(eq_len, cmp_bbs[i], next_bb);

                fb.switch_to_block(cmp_bbs[i]);
                let b0 = fb.load(ptr, TypeId::I8, 1);
                let expect = fb.const_int(TypeId::I8, (b'a' as u128) + i as u128);
                let eq_b = fb.icmp(ICmpPred::Eq, b0, expect);
                fb.branch(eq_b, hit_bbs[i], next_bb);

                fb.switch_to_block(hit_bbs[i]);
                let rv = fb.const_int(TypeId::I64, i as u128);
                fb.ret(&[rv]);
            }

            fb.switch_to_block(fallback);
            let nf = fb.const_int(TypeId::I64, 99);
            fb.ret(&[nf]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        StrLenSwitchPass
            .run(&mut func, Some(&m), &cfg, &mut cache)
            .unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let bb0_last = f.blocks[0].last_inst;
        assert_eq!(f.insts[bb0_last.index()].op, Opcode::Switch);
        let sw = &f.aux_switches[f.insts[bb0_last.index()].aux as usize];
        assert_eq!(sw.cases.len(), 6, "must emit 6 distinct length cases");
        // Both length-6 arms must be chained directly: cmp_1 mismatch -> cmp_3.
        let cmp1 = sw.cases.iter().find(|&&(k, _)| k == 6).unwrap().1;
        let cmp1_last = f.blocks[cmp1.index()].last_inst;
        let cmp1_false = BlockId::new(f.inst_raw_operands(&f.insts[cmp1_last.index()])[2]);
        assert_eq!(
            f.insts[f.blocks[cmp1_false.index()].first_inst.index()].op,
            Opcode::Load,
            "first length-6 mismatch must chain directly to second length-6 compare block"
        );
    }

    fn memcmp_host(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
        let (InterpValue::Ptr(p1), InterpValue::Ptr(p2), InterpValue::Int { bits, .. }) =
            (&args[0], &args[1], &args[2])
        else {
            panic!("unexpected memcmp args");
        };
        let n = *bits as usize;
        let b1 = mem.read_alloc_bytes(p1.alloc.unwrap()).unwrap();
        let b2 = mem.read_alloc_bytes(p2.alloc.unwrap()).unwrap();
        let (o1, o2) = (p1.offset as usize, p2.offset as usize);
        let r = match b1[o1..o1 + n].cmp(&b2[o2..o2 + n]) {
            std::cmp::Ordering::Less => -1i32,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
        Ok(ExternAction::Return(vec![InterpValue::i32(r)]))
    }

    fn run_bytes(m: &Module, fid: FuncId, input: &[u8]) -> u64 {
        let mut vm = Interpreter::new(m, InterpConfig::default());
        vm.register_extern("memcmp", memcmp_host);
        let p = vm.memory_mut().alloc_external(input, 1, false);
        let out = vm.run(fid, &[InterpValue::Ptr(p), InterpValue::i64(input.len() as i64)]).unwrap();
        let InterpStatus::Returned(vs) = out.status else { panic!("unexpected status: {:?}", out.status) };
        let InterpValue::Int { bits, .. } = vs[0] else { panic!("expected int return") };
        bits as u64
    }

    #[test]
    fn packs_len4_bucket_into_single_i32_word_switch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            Signature::new(vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![TypeId::I32], CallingConv::C),
        );
        let arms: &[(&[u8], u128)] = &[
            (b"te", 1), (b"date", 10), (b"age", 2), (b"etag", 20),
            (b"allow", 3), (b"host", 30), (b"accept", 4), (b"vary", 40),
        ];
        let ro_ids: Vec<_> = arms.iter().enumerate()
            .map(|(i, &(s, _))| mb.add_data(format!("HDR4_{i}"), 1, DataSection::Rodata, s.to_vec()))
            .collect();
        let fid = mb.declare_function("hdr_len4", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let (ptr, len) = (fb.param(0), fb.param(1));
            let test_bbs: Vec<_> = (0..arms.len()).map(|_| fb.create_block()).collect();
            let cmp_bbs: Vec<_> = (0..arms.len()).map(|_| fb.create_block()).collect();
            let hit_bbs: Vec<_> = (0..arms.len()).map(|_| fb.create_block()).collect();
            let fallback = fb.create_block();
            for (i, &(s, rv)) in arms.iter().enumerate() {
                let next = if i + 1 < arms.len() { test_bbs[i + 1] } else { fallback };
                fb.switch_to_block(test_bbs[i]);
                let lc = fb.const_int(TypeId::I64, s.len() as u128);
                let eq_len = fb.icmp(ICmpPred::Eq, len, lc);
                fb.branch(eq_len, cmp_bbs[i], next);
                fb.switch_to_block(cmp_bbs[i]);
                let ro = fb.addr_of_data(ro_ids[i]);
                let n_arg = if i % 2 == 0 { fb.const_int(TypeId::I64, s.len() as u128) } else { len };
                let c = fb.call(memcmp_fn, &[ptr, ro, n_arg], TypeId::I32, None, None).unwrap();
                let z = fb.const_zero(TypeId::I32);
                let eq = fb.icmp(ICmpPred::Eq, c, z);
                fb.branch(eq, hit_bbs[i], next);
                fb.switch_to_block(hit_bbs[i]);
                let ret_v = fb.const_int(TypeId::I64, rv);
                fb.ret(&[ret_v]);
            }
            fb.switch_to_block(fallback);
            let nf = fb.const_int(TypeId::I64, 99);
            fb.ret(&[nf]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).expect("before IR must verify");
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = after.defined_func(fid).unwrap().clone();
        StrLenSwitchPass.run(&mut func, Some(&after), &cfg, &mut cache).unwrap();
        *after.defined_func_mut(fid).unwrap() = func;
        verify_module(&after).expect("after IR must verify");

        let f = after.defined_func(fid).unwrap();
        let outer_sw = &f.aux_switches[f.insts[f.blocks[0].last_inst.index()].aux as usize];
        let len4_bb = outer_sw.cases.iter().find(|&&(k, _)| k == 4).unwrap().1;
        assert!(!f.block_insts(len4_bb).any(|i| f.insts[i.index()].op == Opcode::Call));
        let sw_inst = f.insts[f.blocks[len4_bb.index()].last_inst.index()];
        assert_eq!(sw_inst.op, Opcode::Switch);
        let scrut = ValueId::new(f.inst_raw_operands(&sw_inst)[0]);
        assert_eq!(f.value_type(scrut), Some(TypeId::I32));
        assert_eq!(f.insts[f.value_meta(scrut).unwrap().def as usize].op, Opcode::Load);
        let keys: Vec<u128> = f.aux_switches[sw_inst.aux as usize].cases.iter().map(|&(k, _)| k).collect();
        assert_eq!(keys, vec![pack_le_bytes(b"date"), pack_le_bytes(b"etag"), pack_le_bytes(b"host"), pack_le_bytes(b"vary")]);
        for inp in [
            b"date".as_slice(), b"etag", b"host", b"vary", b"from", b"datx", b"DATE", b"xxxx",
            b"te", b"age", b"allow", b"accept", b"", b"content-length",
        ] {
            assert_eq!(run_bytes(&after, fid, inp), run_bytes(&before, fid, inp), "mismatch on {inp:?}");
        }
    }

    #[test]
    fn packs_len14_bucket_into_two_level_i64_prefix_and_suffix_switches() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let hdrs: &[(&[u8], u128)] = &[
            (b"accept-charset", 101), (b"content-length", 102),
            (b"content-origin", 103), (b"x-custom-thing", 104),
        ];
        let fid = mb.declare_function("hdr_len14", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let cmp0_bb;
        {
            let mut fb = mb.build_function(fid);
            let (ptr, len) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let cmp_bbs: Vec<_> = (0..hdrs.len()).map(|_| fb.create_block()).collect();
            cmp0_bb = cmp_bbs[0];
            let ret_bb = fb.create_block();
            let fallback = fb.create_block();
            fb.switch_to_block(entry);
            let v_hits: Vec<_> = hdrs.iter().map(|&(_, v)| fb.const_int(TypeId::I64, v)).collect();
            let v_miss_len = fb.const_int(TypeId::I64, 900);
            let v_miss_bytes = fb.const_int(TypeId::I64, 999);
            fb.switch(len, fallback, vec![(14, cmp_bbs[0])]);
            let (mut cse_lo, mut cse_hi) = (ValueId::INVALID, ValueId::INVALID);
            for (i, &(h, _)) in hdrs.iter().enumerate() {
                fb.switch_to_block(cmp_bbs[i]);
                let (lo, hi) = if i == 1 { (cse_lo, cse_hi) } else {
                    let l0 = fb.load(ptr, TypeId::I64, 1);
                    let c6 = fb.const_int(TypeId::I64, 6);
                    let p6 = fb.ptr_offset(ptr, c6);
                    let l1 = fb.load(p6, TypeId::I64, 1);
                    if i == 0 { cse_lo = l0; cse_hi = l1; }
                    (l0, l1)
                };
                let klo = fb.const_int(TypeId::I64, pack_le_bytes(&h[0..8]));
                let khi = fb.const_int(TypeId::I64, pack_le_bytes(&h[6..14]));
                let d0 = fb.binop(Opcode::Xor, InstFlags::NONE, lo, klo);
                let d1 = fb.binop(Opcode::Xor, InstFlags::NONE, hi, khi);
                let acc = fb.binop(Opcode::Or, InstFlags::NONE, d0, d1);
                let z = fb.const_zero(TypeId::I64);
                let eq = fb.icmp(ICmpPred::Eq, acc, z);
                let next = if i + 1 < hdrs.len() { cmp_bbs[i + 1] } else { fallback };
                fb.branch(eq, ret_bb, next);
            }
            fb.switch_to_block(ret_bb);
            let mut phi_in = Vec::new();
            for (i, &v) in v_hits.iter().enumerate() {
                phi_in.push((cmp_bbs[i], v));
            }
            let (_, rv) = fb.phi(TypeId::I64, &phi_in);
            fb.ret(&[rv]);
            fb.switch_to_block(fallback);
            let (_, fbv) = fb.phi(TypeId::I64, &[(entry, v_miss_len), (cmp_bbs[hdrs.len() - 1], v_miss_bytes)]);
            fb.ret(&[fbv]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).expect("before IR must verify");
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = after.defined_func(fid).unwrap().clone();
        StrLenSwitchPass.run(&mut func, Some(&after), &cfg, &mut cache).unwrap();
        *after.defined_func_mut(fid).unwrap() = func;
        verify_module(&after).expect("after IR must verify");
        let f = after.defined_func(fid).unwrap();
        let sw0 = f.insts[f.blocks[cmp0_bb.index()].last_inst.index()];
        assert_eq!(sw0.op, Opcode::Switch);
        for inp in [
            b"accept-charset".as_slice(), b"content-length", b"content-origin", b"x-custom-thing",
            b"content-type!!", b"accept-encodin", b"zzzzzzzzzzzzzz", b"short",
        ] {
            assert_eq!(run_bytes(&after, fid, inp), run_bytes(&before, fid, inp), "mismatch on {inp:?}");
        }
    }
}
