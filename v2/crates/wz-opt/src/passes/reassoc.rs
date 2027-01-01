//! In-Place Huffman Expression-Tree Reassociation & Disjoint-OR-to-Add
//! (`06-wz-opt.md` §5.6A & §5.6B).
//!
//! - **Part B — Disjoint-OR-to-Add (`a | b -> a + b`)**:
//!   Runs forward Known-Bits dataflow (`KnownBits { zero, one }`) across scalar
//!   integer constants, bitwise ops, shifts, casts, `Add`, `Select`, `Phi`, and
//!   `func.value_ranges`. Whenever `(!kb[a].zero & !kb[b].zero & mask) == 0`,
//!   rewrites `Or(a, b)` in-place to `Add` with `InstFlags::NUW` (and
//!   `InstFlags::NSW` when the sign bit is provably zero in at least one
//!   operand), unlocking address-offset folding and subsequent `Add`
//!   reassociation.
//! - **Part A — In-Place Huffman Expression-Tree Reassociation**:
//!   Reassociates single-use intra-block associative trees of `>= 3` leaves for
//!   integer `Add`, `Mul`, `And`, `Or`, `Xor`, and for `FAdd`/`FMul` ONLY when
//!   `InstFlags::FM_REASSOC` is explicitly set on every merged node. Uses a
//!   min-heap ordered by `(def_rank, canonical_value_id)` to achieve minimum
//!   critical-path depth, immediate constant folding (`rank = 0`), and
//!   loop-invariant clustering (`rank = 1`), reusing existing internal
//!   instruction slots in-place in valid SSA topological order while dropping
//!   `NSW | NUW` on regrouped integer `Add`/`Mul` and clearing stale
//!   `func.value_ranges`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, ConstData, Function, Inst, InstFlags, InstId, InstLink, Module, Opcode, OptLevel,
    TypeId, ValueFlags, ValueId, ValueRange,
};

use crate::analysis::{CfgInfo, LoopForest};
use crate::passes::util::{
    const_int_of, insert_const_int_before, inst_value_uses, mask_bits, unlink_inst_clean,
    value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Combined In-Place Huffman Reassociation and Disjoint-OR-to-Add pass (`06-wz-opt.md` §5.6).
#[derive(Copy, Clone, Debug, Default)]
pub struct ReassocPass;

impl FunctionPass for ReassocPass {
    fn name(&self) -> &'static str {
        "reassoc"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level == OptLevel::None || func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast structural pre-scan: 98%+ of functions have neither a scalar integer `Or`
        // nor any 2-deep same-block associative chain; avoid computing/cloning CfgInfo & LoopForest.
        let mut has_or = false;
        let mut has_assoc_chain = false;
        let mut has_mul = false;
        let mut masked = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                let op = inst.op;
                has_mul |= op == Opcode::Mul;
                if op == Opcode::And
                    && inst.flags == InstFlags::NONE
                    && func.value_type(inst.result) == Some(TypeId::I64)
                    && let &[a, b] = func.inst_raw_operands(inst)
                {
                    for (v, mask) in [(a, b), (b, a)] {
                        if const_int_of(func, ValueId::new(mask))
                            .is_some_and(|(c, _)| c <= LOW_16)
                        {
                            masked.push(ValueId::new(v));
                        }
                    }
                }
                if op == Opcode::Or
                    && inst.result.is_valid()
                    && func
                        .value_type(inst.result)
                        .is_some_and(|t| t.int_bits().is_some())
                {
                    has_or = true;
                }
                if !has_assoc_chain
                    && (matches!(
                        op,
                        Opcode::Add | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
                    ) || (matches!(op, Opcode::FAdd | Opcode::FMul)
                        && inst.flags.contains(InstFlags::FM_REASSOC)))
                {
                    let ops = func.inst_raw_operands(inst);
                    if ops.len() >= 2 {
                        for &raw in &ops[..2] {
                            let v = ValueId::new(raw);
                            if let Some(meta) = func.value_meta(v)
                                && !meta.flags.contains(ValueFlags::IS_PARAM)
                                && (meta.def as usize) < func.insts.len()
                                && func.inst_links[meta.def as usize].block == bb
                            {
                                let child = &func.insts[meta.def as usize];
                                if child.op == op
                                    && (!matches!(op, Opcode::FAdd | Opcode::FMul)
                                        || child.flags.contains(InstFlags::FM_REASSOC))
                                {
                                    has_assoc_chain = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut changed = has_mul && !masked.is_empty() && narrow_masked_constants(func, masked);
        if !has_or && !has_assoc_chain {
            return Ok(if changed { PreservedAnalyses::CFG_ONLY } else { PreservedAnalyses::ALL });
        }
        let cfg_info = analyses.cfg(func).clone();

        // Run Disjoint-OR-to-Add first so newly created `Add` ops feed into Huffman reassociation.
        let or_changed = has_or && run_disjoint_or_to_add(func, &cfg_info);
        if or_changed {
            changed = true;
        }

        if has_assoc_chain || or_changed {
            let loops = analyses.loop_forest(func).clone();
            if run_huffman_reassociation(func, &cfg_info, &loops) {
                changed = true;
            }
        }

        if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::ALIAS_INFO)
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS)
                .union(PreservedAnalyses::COLD_TIER))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// A single 16-bit immediate suffices even for sparse masks. Keep the entire
// low halfword because carries can feed any bit below the highest set bit.
const LOW_16: u128 = u16::MAX as u128;

fn narrow_masked_constants(func: &mut Function, mut work: Vec<ValueId>) -> bool {
    use crate::passes::util::for_each_inst_value_use;

    // Count edges from masks and modular operations, expanding each def only
    // once. A phi backedge still counts even when its def was already visited.
    let mut local = rustc_hash::FxHashMap::default();
    let mut constants = Vec::new();
    while let Some(v) = work.pop() {
        let Some(meta) = func.value_meta(v) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) || meta.flags.contains(ValueFlags::NON_NULL) {
            continue;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            continue;
        };
        if inst.flags != InstFlags::NONE
            || !matches!(
                inst.op,
                Opcode::Phi | Opcode::Xor | Opcode::Mul | Opcode::ConstInt
            )
        {
            continue;
        }
        let count = local.entry(v).or_insert(0u32);
        *count += 1;
        if *count != 1 {
            continue;
        }
        if inst.op == Opcode::ConstInt {
            let Some((c, _)) = const_int_of(func, v) else {
                continue;
            };
            // Avoid turning an encodable XOR into a register operation.
            // Logical immediates repeat a pattern or have one circular run.
            let word = c as u64;
            if c > LOW_16
                && c < u128::from(u64::MAX) - LOW_16
                && word.rotate_left(32) != word
                && (word ^ word.rotate_left(1)).count_ones() > 2
            {
                constants.push((v, c & LOW_16));
            }
        } else {
            for_each_inst_value_use(func, inst, |u| work.push(u));
        }
    }
    if constants.is_empty() {
        return false;
    }

    // An outside user may observe high bits. Propagate that demand backwards
    // through the entire cycle before changing any shared constant.
    let uses = value_use_counts(func);
    for (&v, &count) in &local {
        if count != uses[v.index()] {
            work.push(v);
        }
    }
    while let Some(v) = work.pop() {
        if local.remove(&v).is_some() {
            let inst = &func.insts[func.values[v.index()].def as usize];
            for_each_inst_value_use(func, inst, |u| work.push(u));
        }
    }

    for (v, bits) in constants {
        if local.contains_key(&v) {
            let id = InstId::new(func.values[v.index()].def);
            rewrite_inst_to_const(func, id, FoldConst::Int { bits, width: 64 });
            work.push(v);
        }
    }
    if work.is_empty() {
        return false;
    }
    if func.value_ranges.iter().any(|(v, _)| local.contains_key(v)) {
        // Independent masked inputs can still supply known bits to later rewrites.
        let mut users = rustc_hash::FxHashMap::<_, Vec<_>>::default();
        for &v in local.keys() {
            let inst = &func.insts[func.values[v.index()].def as usize];
            for_each_inst_value_use(func, inst, |u| users.entry(u).or_default().push(v));
        }
        let mut affected = FxHashSet::default();
        while let Some(v) = work.pop() {
            if affected.insert(v) && let Some(next) = users.remove(&v) {
                work.extend(next);
            }
        }
        func.value_ranges.retain(|(v, _)| !affected.contains(v));
    }
    true
}

// ---------------------------------------------------------------------------
// Part B: Forward Known-Bits Dataflow & Disjoint-OR-to-Add (`06-wz-opt.md` §5.6B)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct KnownBits {
    zero: u128,
    one: u128,
}

impl KnownBits {
    #[inline]
    fn sanitized(zero: u128, one: u128, mask: u128) -> Self {
        let z = zero & mask;
        let o = one & mask;
        if (z & o) != 0 {
            Self::default()
        } else {
            Self { zero: z, one: o }
        }
    }

    #[inline]
    fn from_const(val: u128, mask: u128) -> Self {
        let v = val & mask;
        Self {
            zero: (!v) & mask,
            one: v,
        }
    }

    #[inline]
    fn intersect(self, other: Self, mask: u128) -> Self {
        Self::sanitized(self.zero & other.zero, self.one & other.one, mask)
    }

    #[inline]
    fn refine_with_range(self, range: ValueRange, mask: u128) -> Self {
        if range.lo > range.hi {
            return self;
        }
        let lo = range.lo & mask;
        let hi = range.hi & mask;
        if lo > hi {
            return self;
        }
        let diff = lo ^ hi;
        let prefix_mask = if diff == 0 {
            mask
        } else {
            let varying_bits = 128 - diff.leading_zeros();
            if varying_bits >= 128 {
                0
            } else {
                mask & !((1u128 << varying_bits) - 1)
            }
        };
        let range_one = lo & prefix_mask;
        let range_zero = (!lo) & prefix_mask;
        let new_zero = (self.zero | range_zero) & mask;
        let new_one = (self.one | range_one) & mask;
        if (new_zero & new_one) != 0 {
            self
        } else {
            Self {
                zero: new_zero,
                one: new_one,
            }
        }
    }
}

fn run_disjoint_or_to_add(func: &mut Function, cfg: &CfgInfo) -> bool {
    let num_vals = func.values.len();
    let mut kb = vec![KnownBits::default(); num_vals];
    let mut visited = vec![false; num_vals];

    // Seed parameter known bits from `func.value_ranges`.
    for &p in &func.params {
        if p.is_valid() && p.index() < num_vals {
            visited[p.index()] = true;
            if let Some(bits) = func.value_type(p).and_then(TypeId::int_bits)
                && let Some(range) = func.value_range(p)
            {
                let mask = mask_bits(u128::MAX, bits);
                kb[p.index()] = kb[p.index()].refine_with_range(range, mask);
            }
        }
    }

    // Build fast lookup for value_ranges indexed by ValueId.
    let mut ranges: Vec<Option<ValueRange>> = vec![None; num_vals];
    for &(vid, vr) in &func.value_ranges {
        if vid.is_valid() && vid.index() < num_vals {
            ranges[vid.index()] = Some(vr);
        }
    }

    let mut rewrites: Vec<(InstId, InstFlags)> = Vec::new();

    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let res = inst.result;
            if res.is_invalid() || res.index() >= num_vals {
                continue;
            }
            let Some(bits) = func.value_type(res).and_then(TypeId::int_bits) else {
                visited[res.index()] = true;
                continue;
            };
            let mask = mask_bits(u128::MAX, bits);
            let ops = func.inst_raw_operands(&inst);

            let mut out = match inst.op {
                Opcode::ConstZero => KnownBits::from_const(0, mask),
                Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize) {
                    Some(ConstData::Int(c)) => KnownBits::from_const(*c, mask),
                    _ => KnownBits::default(),
                },
                Opcode::And if ops.len() >= 2 => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    let b = kb_of(&kb, ValueId::new(ops[1]));
                    KnownBits::sanitized(a.zero | b.zero, a.one & b.one, mask)
                }
                Opcode::Or if ops.len() >= 2 => {
                    let va = ValueId::new(ops[0]);
                    let vb = ValueId::new(ops[1]);
                    let a = kb_of(&kb, va);
                    let b = kb_of(&kb, vb);

                    let possible_ones_a = (!a.zero) & mask;
                    let possible_ones_b = (!b.zero) & mask;
                    if (possible_ones_a & possible_ones_b) == 0 {
                        let sign_bit = 1u128 << (bits - 1);
                        let sign_bit_safe = ((a.zero | b.zero) & sign_bit) != 0;
                        let flags = if sign_bit_safe {
                            InstFlags::NUW.union(InstFlags::NSW)
                        } else {
                            InstFlags::NUW
                        };
                        rewrites.push((iid, flags));
                    }

                    KnownBits::sanitized(a.zero & b.zero, a.one | b.one, mask)
                }
                Opcode::Xor if ops.len() >= 2 => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    let b = kb_of(&kb, ValueId::new(ops[1]));
                    KnownBits::sanitized(
                        (a.zero & b.zero) | (a.one & b.one),
                        (a.zero & b.one) | (a.one & b.zero),
                        mask,
                    )
                }
                Opcode::Not if !ops.is_empty() => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    KnownBits::sanitized(a.one, a.zero, mask)
                }
                Opcode::Shl if ops.len() >= 2 => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                        && sh < u128::from(bits)
                    {
                        let s = sh as u32;
                        let low_zeros = if s == 0 { 0 } else { (1u128 << s) - 1 };
                        KnownBits::sanitized((a.zero << s) | low_zeros, a.one << s, mask)
                    } else {
                        KnownBits::default()
                    }
                }
                Opcode::LShr if ops.len() >= 2 => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                        && sh < u128::from(bits)
                    {
                        let s = sh as u32;
                        let high_zeros = if s == 0 {
                            0
                        } else {
                            mask & !mask_bits(u128::MAX, bits - s as u8)
                        };
                        KnownBits::sanitized((a.zero >> s) | high_zeros, a.one >> s, mask)
                    } else {
                        KnownBits::default()
                    }
                }
                Opcode::AShr if ops.len() >= 2 => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                        && sh < u128::from(bits)
                    {
                        let s = sh as u32;
                        let sign_bit = 1u128 << (bits - 1);
                        let high_mask = if s == 0 {
                            0
                        } else {
                            mask & !mask_bits(u128::MAX, bits - s as u8)
                        };
                        let hi_z = if (a.zero & sign_bit) != 0 {
                            high_mask
                        } else {
                            0
                        };
                        let hi_o = if (a.one & sign_bit) != 0 {
                            high_mask
                        } else {
                            0
                        };
                        KnownBits::sanitized((a.zero >> s) | hi_z, (a.one >> s) | hi_o, mask)
                    } else {
                        KnownBits::default()
                    }
                }
                Opcode::ZExt if !ops.is_empty() => {
                    let src_v = ValueId::new(ops[0]);
                    let a = kb_of(&kb, src_v);
                    if let Some(src_bits) = func.value_type(src_v).and_then(TypeId::int_bits) {
                        let upper_zeros = mask & !mask_bits(u128::MAX, src_bits);
                        KnownBits::sanitized(a.zero | upper_zeros, a.one, mask)
                    } else {
                        KnownBits::default()
                    }
                }
                Opcode::SExt if !ops.is_empty() => {
                    let src_v = ValueId::new(ops[0]);
                    let a = kb_of(&kb, src_v);
                    if let Some(src_bits) = func.value_type(src_v).and_then(TypeId::int_bits) {
                        let sign_bit = 1u128 << (src_bits - 1);
                        let upper = mask & !mask_bits(u128::MAX, src_bits);
                        let hi_z = if (a.zero & sign_bit) != 0 { upper } else { 0 };
                        let hi_o = if (a.one & sign_bit) != 0 { upper } else { 0 };
                        KnownBits::sanitized(a.zero | hi_z, a.one | hi_o, mask)
                    } else {
                        KnownBits::default()
                    }
                }
                Opcode::Trunc if !ops.is_empty() => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    KnownBits::sanitized(a.zero, a.one, mask)
                }
                Opcode::Add if ops.len() >= 2 => {
                    let a = kb_of(&kb, ValueId::new(ops[0]));
                    let b = kb_of(&kb, ValueId::new(ops[1]));
                    known_bits_add(a, b, mask)
                }
                Opcode::Select if ops.len() >= 3 => {
                    let t = kb_of(&kb, ValueId::new(ops[1]));
                    let f = kb_of(&kb, ValueId::new(ops[2]));
                    t.intersect(f, mask)
                }
                Opcode::Phi => {
                    let incs = func.phi_incomings(&inst);
                    let mut acc: Option<KnownBits> = None;
                    let mut all_visited = true;
                    for (pred_bb, inc_v) in incs {
                        if !cfg.is_reachable(pred_bb) {
                            continue;
                        }
                        if inc_v.is_invalid()
                            || inc_v.index() >= num_vals
                            || !visited[inc_v.index()]
                        {
                            all_visited = false;
                            break;
                        }
                        let inc_kb = kb[inc_v.index()];
                        acc = Some(match acc {
                            None => inc_kb,
                            Some(cur) => cur.intersect(inc_kb, mask),
                        });
                    }
                    if all_visited {
                        acc.unwrap_or_default()
                    } else {
                        KnownBits::default()
                    }
                }
                _ => KnownBits::default(),
            };

            if let Some(vr) = ranges[res.index()] {
                out = out.refine_with_range(vr, mask);
            }
            kb[res.index()] = out;
            visited[res.index()] = true;
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    for (iid, flags) in rewrites {
        let inst = &mut func.insts[iid.index()];
        inst.op = Opcode::Add;
        inst.flags = flags;
    }
    true
}

#[inline]
fn kb_of(kb: &[KnownBits], v: ValueId) -> KnownBits {
    if v.is_valid() {
        kb.get(v.index()).copied().unwrap_or_default()
    } else {
        KnownBits::default()
    }
}

/// Exact known-bits transfer function for wrapping integer addition `a + b` modulo `2^W`.
#[inline]
fn known_bits_add(a: KnownBits, b: KnownBits, mask: u128) -> KnownBits {
    let lhs_min = a.one & mask;
    let lhs_max = (!a.zero) & mask;
    let rhs_min = b.one & mask;
    let rhs_max = (!b.zero) & mask;

    let min_sum = lhs_min.wrapping_add(rhs_min);
    let max_sum = lhs_max.wrapping_add(rhs_max);

    let carry_min = min_sum ^ lhs_min ^ rhs_min;
    let carry_max = max_sum ^ lhs_max ^ rhs_max;
    let known_carry = !(carry_min ^ carry_max);

    let known_a = a.zero | a.one;
    let known_b = b.zero | b.one;
    let known = known_a & known_b & known_carry & mask;

    KnownBits::sanitized(known & !min_sum, known & min_sum, mask)
}

// ---------------------------------------------------------------------------
// Part A: In-Place Huffman Expression-Tree Reassociation (`06-wz-opt.md` §5.6A)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FoldConst {
    Int { bits: u128, width: u8 },
    F32(u32),
    F64(u64),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PlanOperand {
    Value(ValueId),
    Const(FoldConst),
    Node(usize),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct HeapEntry {
    rank: u32,
    canon_id: u32,
    kind: HeapKind,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum HeapKind {
    Const(u32),
    Value(u32),
    Node(u32),
}

fn is_reassoc_eligible(func: &Function, inst: &Inst) -> bool {
    if inst.result.is_invalid() {
        return false;
    }
    let Some(ty) = func.value_type(inst.result) else {
        return false;
    };
    match inst.op {
        Opcode::Add | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor => ty.is_int(),
        Opcode::FAdd | Opcode::FMul => ty.is_float() && inst.flags.contains(InstFlags::FM_REASSOC),
        _ => false,
    }
}

fn run_huffman_reassociation(func: &mut Function, cfg: &CfgInfo, loops: &LoopForest) -> bool {
    let num_vals = func.values.len();
    let use_counts = value_use_counts(func);
    let mut def_rank = vec![2u32; num_vals];

    // Pre-mark constants with rank 0.
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid()
                && inst.result.index() < num_vals
                && matches!(
                    inst.op,
                    Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat
                )
            {
                def_rank[inst.result.index()] = 0;
            }
        }
    }

    let mut changed = false;

    for &bb in cfg.rpo() {
        let cur_loop = loops.loop_of(bb);
        let block_insts: Vec<InstId> = func.block_insts(bb).collect();

        // Step 1: Forward walk computing intra-block `def_rank`.
        for &iid in &block_insts {
            let inst = func.insts[iid.index()];
            let res = inst.result;
            if res.is_invalid() || res.index() >= def_rank.len() {
                continue;
            }
            let rank = match inst.op {
                Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat => 0,
                Opcode::Phi
                | Opcode::Load
                | Opcode::AtomicLoad
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Call
                | Opcode::IndirectCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::LandingPad
                | Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal => 2,
                _ => {
                    let uses = inst_value_uses(func, &inst);
                    if uses.is_empty() {
                        2
                    } else {
                        let max_op = uses
                            .iter()
                            .map(|&v| operand_rank(func, loops, bb, cur_loop, &def_rank, v))
                            .max()
                            .unwrap_or(2);
                        max_op.saturating_add(1)
                    }
                }
            };
            def_rank[res.index()] = rank;
        }

        // Step 2: Identify internal single-use children so we only start from tree roots.
        let mut is_internal_child: FxHashSet<InstId> = FxHashSet::default();
        for &iid in &block_insts {
            let inst = func.insts[iid.index()];
            if !is_reassoc_eligible(func, &inst) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            for &raw in ops.iter().take(2) {
                let v = ValueId::new(raw);
                if let Some(child_iid) =
                    same_block_single_use_child(func, bb, inst.op, v, &use_counts)
                {
                    is_internal_child.insert(child_iid);
                }
            }
        }

        // Step 3: Reassociate each associative tree root in forward block order.
        for &root_iid in &block_insts {
            if is_internal_child.contains(&root_iid) {
                continue;
            }
            let root_inst = func.insts[root_iid.index()];
            if !is_reassoc_eligible(func, &root_inst) {
                continue;
            }
            if root_inst.result.index() < use_counts.len() && use_counts[root_inst.result.index()] == 0
            {
                continue;
            }

            if let Some(new_root_rank) = reassociate_tree(
                func,
                loops,
                bb,
                cur_loop,
                root_iid,
                &use_counts,
                &def_rank,
            ) {
                changed = true;
                if root_inst.result.index() < def_rank.len() {
                    def_rank[root_inst.result.index()] = new_root_rank;
                }
            }
        }
    }

    changed
}

fn operand_rank(
    func: &Function,
    loops: &LoopForest,
    cur_bb: BlockId,
    cur_loop: Option<crate::analysis::LoopId>,
    def_rank: &[u32],
    v: ValueId,
) -> u32 {
    if v.is_invalid() || v.index() >= func.values.len() {
        return 2;
    }
    let meta = func.values[v.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return if cur_loop.is_some() { 1 } else { 2 };
    }
    let def_iid = InstId::new(meta.def);
    let Some(def_inst) = func.insts.get(def_iid.index()) else {
        return 2;
    };
    if matches!(
        def_inst.op,
        Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat
    ) {
        return 0;
    }
    let def_bb = func.inst_links[def_iid.index()].block;
    if let Some(lid) = cur_loop
        && def_bb.is_valid()
        && !loops.contains(lid, def_bb)
    {
        return 1;
    }
    if def_bb != cur_bb {
        return 2;
    }
    def_rank.get(v.index()).copied().unwrap_or(2)
}

fn same_block_single_use_child(
    func: &Function,
    bb: BlockId,
    op: Opcode,
    v: ValueId,
    use_counts: &[u32],
) -> Option<InstId> {
    if v.is_invalid() || v.index() >= func.values.len() || v.index() >= use_counts.len() {
        return None;
    }
    if use_counts[v.index()] != 1 {
        return None;
    }
    let meta = func.values[v.index()];
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    let link = func.inst_links.get(iid.index())?;
    if link.block != bb {
        return None;
    }
    let inst = func.insts.get(iid.index())?;
    if inst.op != op {
        return None;
    }
    if matches!(op, Opcode::FAdd | Opcode::FMul) && !inst.flags.contains(InstFlags::FM_REASSOC) {
        return None;
    }
    Some(iid)
}

fn extract_fold_const(func: &Function, v: ValueId, ty: TypeId) -> Option<FoldConst> {
    if let Some((bits, width)) = const_int_of(func, v) {
        return Some(FoldConst::Int { bits, width });
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    match (ty, inst.op) {
        (TypeId::F32, Opcode::ConstZero) => Some(FoldConst::F32(0)),
        (TypeId::F64, Opcode::ConstZero) => Some(FoldConst::F64(0)),
        (TypeId::F32, Opcode::ConstFloat) => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Float(b)) => Some(FoldConst::F32(*b as u32)),
            _ => None,
        },
        (TypeId::F64, Opcode::ConstFloat) => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Float(b)) => Some(FoldConst::F64(*b as u64)),
            _ => None,
        },
        _ => None,
    }
}

fn fold_const_pair(op: Opcode, a: FoldConst, b: FoldConst) -> Option<FoldConst> {
    match (op, a, b) {
        (
            Opcode::Add,
            FoldConst::Int { bits: x, width },
            FoldConst::Int { bits: y, .. },
        ) => Some(FoldConst::Int {
            bits: mask_bits(x.wrapping_add(y), width),
            width,
        }),
        (
            Opcode::Mul,
            FoldConst::Int { bits: x, width },
            FoldConst::Int { bits: y, .. },
        ) => Some(FoldConst::Int {
            bits: mask_bits(x.wrapping_mul(y), width),
            width,
        }),
        (
            Opcode::And,
            FoldConst::Int { bits: x, width },
            FoldConst::Int { bits: y, .. },
        ) => Some(FoldConst::Int {
            bits: mask_bits(x & y, width),
            width,
        }),
        (
            Opcode::Or,
            FoldConst::Int { bits: x, width },
            FoldConst::Int { bits: y, .. },
        ) => Some(FoldConst::Int {
            bits: mask_bits(x | y, width),
            width,
        }),
        (
            Opcode::Xor,
            FoldConst::Int { bits: x, width },
            FoldConst::Int { bits: y, .. },
        ) => Some(FoldConst::Int {
            bits: mask_bits(x ^ y, width),
            width,
        }),
        (Opcode::FAdd, FoldConst::F32(x), FoldConst::F32(y)) => {
            Some(FoldConst::F32((f32::from_bits(x) + f32::from_bits(y)).to_bits()))
        }
        (Opcode::FMul, FoldConst::F32(x), FoldConst::F32(y)) => {
            Some(FoldConst::F32((f32::from_bits(x) * f32::from_bits(y)).to_bits()))
        }
        (Opcode::FAdd, FoldConst::F64(x), FoldConst::F64(y)) => {
            Some(FoldConst::F64((f64::from_bits(x) + f64::from_bits(y)).to_bits()))
        }
        (Opcode::FMul, FoldConst::F64(x), FoldConst::F64(y)) => {
            Some(FoldConst::F64((f64::from_bits(x) * f64::from_bits(y)).to_bits()))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn reassociate_tree(
    func: &mut Function,
    loops: &LoopForest,
    bb: BlockId,
    cur_loop: Option<crate::analysis::LoopId>,
    root_iid: InstId,
    use_counts: &[u32],
    def_rank: &[u32],
) -> Option<u32> {
    let root_inst = func.insts[root_iid.index()];
    let op = root_inst.op;
    let res_ty = func.value_type(root_inst.result)?;

    // Collect all leaves and reusable internal instruction slots in the associative tree.
    let mut leaves: Vec<ValueId> = Vec::new();
    let mut reusable_insts: Vec<InstId> = Vec::new();
    let mut orig_pairs: Vec<(ValueId, ValueId)> = Vec::new();
    let mut worklist: Vec<(InstId, usize)> = vec![(root_iid, 1)];
    let mut orig_height: usize = 1;
    let mut combined_fp_flags = root_inst.flags;

    while let Some((cur_iid, depth)) = worklist.pop() {
        orig_height = orig_height.max(depth);
        let cur_inst = func.insts[cur_iid.index()];
        combined_fp_flags = InstFlags(combined_fp_flags.raw() & cur_inst.flags.raw());
        let ops = func.inst_raw_operands(&cur_inst);
        if ops.len() < 2 {
            return None;
        }
        let va = ValueId::new(ops[0]);
        let vb = ValueId::new(ops[1]);
        orig_pairs.push((va, vb));

        for v in [va, vb] {
            if let Some(child_iid) = same_block_single_use_child(func, bb, op, v, use_counts) {
                reusable_insts.push(child_iid);
                worklist.push((child_iid, depth + 1));
            } else {
                leaves.push(v);
            }
        }
    }

    if leaves.len() < 3 {
        return None;
    }

    // Build Huffman min-heap ordered by `(rank, canonical_value_id)`.
    let mut const_pool: Vec<FoldConst> = Vec::new();
    let mut const_orig_val: Vec<Option<ValueId>> = Vec::new();
    let mut heap: BinaryHeap<Reverse<HeapEntry>> = BinaryHeap::new();

    for &leaf in &leaves {
        if let Some(fc) = extract_fold_const(func, leaf, res_ty) {
            let cid = const_pool.len() as u32;
            const_pool.push(fc);
            const_orig_val.push(Some(leaf));
            heap.push(Reverse(HeapEntry {
                rank: 0,
                canon_id: 0,
                kind: HeapKind::Const(cid),
            }));
        } else {
            let r = operand_rank(func, loops, bb, cur_loop, def_rank, leaf);
            heap.push(Reverse(HeapEntry {
                rank: r,
                canon_id: leaf.raw(),
                kind: HeapKind::Value(leaf.raw()),
            }));
        }
    }

    let mut planned_ops: Vec<(PlanOperand, PlanOperand, u32)> = Vec::new();

    while heap.len() > 1 {
        let Reverse(a) = heap.pop()?;
        let Reverse(b) = heap.pop()?;

        if let (HeapKind::Const(ca), HeapKind::Const(cb)) = (a.kind, b.kind)
            && let Some(folded) = fold_const_pair(op, const_pool[ca as usize], const_pool[cb as usize])
        {
            let cid = const_pool.len() as u32;
            const_pool.push(folded);
            const_orig_val.push(None);
            heap.push(Reverse(HeapEntry {
                rank: 0,
                canon_id: 0,
                kind: HeapKind::Const(cid),
            }));
            continue;
        }

        let op_a = heap_kind_to_plan_operand(a.kind, &const_pool, &const_orig_val);
        let op_b = heap_kind_to_plan_operand(b.kind, &const_pool, &const_orig_val);
        let new_rank = a.rank.max(b.rank).saturating_add(1);
        let node_idx = planned_ops.len();
        planned_ops.push((op_a, op_b, new_rank));

        heap.push(Reverse(HeapEntry {
            rank: new_rank,
            canon_id: u32::MAX - (node_idx as u32),
            kind: HeapKind::Node(node_idx as u32),
        }));
    }

    let Reverse(final_item) = heap.pop()?;

    // Check if the tree is completely folded to a single constant.
    if planned_ops.is_empty() {
        let HeapKind::Const(cid) = final_item.kind else {
            return None;
        };
        let fc = const_pool[cid as usize];
        rewrite_inst_to_const(func, root_iid, fc);
        clear_value_range(func, root_inst.result);
        for iid in reusable_insts {
            unlink_inst_clean(func, iid);
        }
        return Some(0);
    }

    // Check if the reassociated tree actually improves/changes the original tree.
    let new_flags = if matches!(op, Opcode::FAdd | Opcode::FMul) {
        combined_fp_flags
    } else {
        // Safety rule: ALWAYS drop `NSW | NUW` on regrouped integer `Add`/`Mul`.
        InstFlags::NONE
    };

    let m = planned_ops.len();
    if m == reusable_insts.len() + 1 && tree_is_unchanged(&planned_ops, &orig_pairs, orig_height) {
        return None;
    }

    // Materialize any newly folded constants immediately before `root_iid`.
    let mut node_results: Vec<ValueId> = Vec::with_capacity(m);
    for (idx, &(pa, pb, _)) in planned_ops.iter().enumerate() {
        let va = resolve_plan_operand(func, root_iid, res_ty, pa, &node_results);
        let vb = resolve_plan_operand(func, root_iid, res_ty, pb, &node_results);

        let target_iid = if idx + 1 == m {
            root_iid
        } else {
            let slot_iid = reusable_insts[idx];
            relink_inst_before(func, slot_iid, root_iid);
            slot_iid
        };

        let (ops_start, ops_len) = func.push_operands(&[va.raw(), vb.raw()]);
        let target_inst = &mut func.insts[target_iid.index()];
        target_inst.op = op;
        target_inst.flags = new_flags;
        target_inst.ops_start = ops_start;
        target_inst.ops_len = ops_len;
        target_inst.aux = 0;

        let target_res = target_inst.result;
        clear_value_range(func, target_res);
        node_results.push(target_res);
    }

    // Unlink any internal slots freed by constant folding.
    for &dead_iid in &reusable_insts[m - 1..] {
        unlink_inst_clean(func, dead_iid);
    }

    Some(final_item.rank)
}

fn heap_kind_to_plan_operand(
    kind: HeapKind,
    const_pool: &[FoldConst],
    const_orig_val: &[Option<ValueId>],
) -> PlanOperand {
    match kind {
        HeapKind::Const(cid) => {
            if let Some(v) = const_orig_val[cid as usize] {
                PlanOperand::Value(v)
            } else {
                PlanOperand::Const(const_pool[cid as usize])
            }
        }
        HeapKind::Value(raw) => PlanOperand::Value(ValueId::new(raw)),
        HeapKind::Node(idx) => PlanOperand::Node(idx as usize),
    }
}

/// Checks if the planned tree has the exact same leaf pairing structure and height as the original.
fn tree_is_unchanged(
    planned_ops: &[(PlanOperand, PlanOperand, u32)],
    orig_pairs: &[(ValueId, ValueId)],
    orig_height: usize,
) -> bool {
    let mut orig_leaf_pairs: Vec<(ValueId, ValueId)> = Vec::with_capacity(orig_pairs.len());
    for &(a, b) in orig_pairs {
        let pair = if a.raw() <= b.raw() { (a, b) } else { (b, a) };
        orig_leaf_pairs.push(pair);
    }

    for &(pa, pb, _) in planned_ops {
        if let (PlanOperand::Value(a), PlanOperand::Value(b)) = (pa, pb) {
            let pair = if a.raw() <= b.raw() { (a, b) } else { (b, a) };
            if !orig_leaf_pairs.contains(&pair) {
                return false;
            }
        }
    }

    let mut node_heights: Vec<usize> = Vec::with_capacity(planned_ops.len());
    for &(pa, pb, _) in planned_ops {
        let ha = match pa {
            PlanOperand::Node(i) => node_heights[i],
            _ => 0,
        };
        let hb = match pb {
            PlanOperand::Node(i) => node_heights[i],
            _ => 0,
        };
        node_heights.push(ha.max(hb) + 1);
    }
    let new_height = node_heights.last().copied().unwrap_or(0);
    new_height >= orig_height
}

fn resolve_plan_operand(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    op: PlanOperand,
    node_results: &[ValueId],
) -> ValueId {
    match op {
        PlanOperand::Value(v) => v,
        PlanOperand::Node(idx) => node_results[idx],
        PlanOperand::Const(fc) => match fc {
            FoldConst::Int { bits, .. } => insert_const_int_before(func, before, ty, bits),
            FoldConst::F32(b) => insert_const_float_before(func, before, TypeId::F32, u128::from(b)),
            FoldConst::F64(b) => insert_const_float_before(func, before, TypeId::F64, u128::from(b)),
        },
    }
}

fn insert_const_float_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    raw_bits: u128,
) -> ValueId {
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, ty, ValueFlags::CONST);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Float(raw_bits));
    let inst = Inst {
        op: Opcode::ConstFloat,
        flags: InstFlags::NONE,
        result: val,
        ops_start: cidx,
        ops_len: 0,
        aux: 0,
    };
    func.insert_inst_before(before, inst);
    val
}

fn rewrite_inst_to_const(func: &mut Function, iid: InstId, fc: FoldConst) {
    let res = func.insts[iid.index()].result;
    match fc {
        FoldConst::Int { bits: 0, .. } => {
            let inst = &mut func.insts[iid.index()];
            inst.op = Opcode::ConstZero;
            inst.flags = InstFlags::NONE;
            inst.ops_start = 0;
            inst.ops_len = 0;
            inst.aux = 0;
        }
        FoldConst::Int { bits, .. } => {
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Int(bits));
            let inst = &mut func.insts[iid.index()];
            inst.op = Opcode::ConstInt;
            inst.flags = InstFlags::NONE;
            inst.ops_start = cidx;
            inst.ops_len = 0;
            inst.aux = 0;
        }
        FoldConst::F32(b) => {
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Float(u128::from(b)));
            let inst = &mut func.insts[iid.index()];
            inst.op = Opcode::ConstFloat;
            inst.flags = InstFlags::NONE;
            inst.ops_start = cidx;
            inst.ops_len = 0;
            inst.aux = 0;
        }
        FoldConst::F64(b) => {
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Float(u128::from(b)));
            let inst = &mut func.insts[iid.index()];
            inst.op = Opcode::ConstFloat;
            inst.flags = InstFlags::NONE;
            inst.ops_start = cidx;
            inst.ops_len = 0;
            inst.aux = 0;
        }
    }
    if res.is_valid() && res.index() < func.values.len() {
        func.values[res.index()].flags = func.values[res.index()].flags.union(ValueFlags::CONST);
    }
}

/// Unlinks `id` from its current position and re-links it immediately before `before`.
fn relink_inst_before(func: &mut Function, id: InstId, before: InstId) {
    if id == before {
        return;
    }
    func.unlink_inst(id);
    let bb = func.inst_links[before.index()].block;
    let prev = func.inst_links[before.index()].prev;
    func.inst_links[id.index()] = InstLink {
        prev,
        next: before,
        block: bb,
    };
    func.inst_links[before.index()].prev = id;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = id;
    } else {
        func.blocks[bb.index()].first_inst = id;
    }
}

fn clear_value_range(func: &mut Function, v: ValueId) {
    if v.is_valid() {
        func.value_ranges.retain(|&(vid, _)| vid != v);
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec};

    use super::*;
    use crate::fuzz::diff_check_pass;

    #[test]
    fn narrowing_preserves_independent_masked_range() {
        let t = TypeId::I64;
        let wrap = InstFlags::NONE;
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let id = mb.declare_function("ranges", vec![t], vec![t, t], CallingConv::Rust);
        let (u, factor, tagged);
        {
            let mut fb = mb.build_function(id);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let high = fb.const_int(t, u128::from(!15u64));
            let y = fb.binop(Opcode::And, wrap, x, high);
            u = fb.binop(Opcode::Xor, wrap, x, y);
            fb.set_value_range(u, ValueRange { lo: 0, hi: 15 });
            let mask = fb.const_int(t, 255);
            let low = fb.binop(Opcode::And, wrap, u, mask);
            let bit = fb.const_int(t, 16);
            tagged = fb.binop(Opcode::Or, wrap, low, bit);
            factor = fb.const_int(t, 0x1000_0003);
            let product = fb.binop(Opcode::Mul, wrap, x, factor);
            let out = fb.binop(Opcode::And, wrap, product, mask);
            fb.ret(&[tagged, out]);
            fb.finish();
        }
        let after = diff_check_pass(
            &mb.finish(),
            &ReassocPass,
            id,
            &[InterpValue::i64(17)],
            default_cfg(),
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(id).unwrap();
        assert_eq!(const_int_of(f, factor), Some((3, 64)));
        assert!(f.value_range(u).is_some());
        assert_eq!(f.insts[f.value_meta(tagged).unwrap().def as usize].op, Opcode::Add);
    }

    #[test]
    fn masked_product_cycle_requires_all_uses_and_modular_ops() {
        let t = TypeId::I64;
        let wrap = InstFlags::NONE;
        let seed = 0x1234_5678u128;
        let factor = 0x1000_0003u128;
        for (flags, escape, mask, fold) in [
            (wrap, false, 0x8011, true),
            (wrap, true, 0x8011, false),
            (InstFlags::NUW, false, 0x8011, false),
            (wrap, false, 0x1_0001, false),
        ] {
            let mut mb = ModuleBuilder::new(TargetSpec::host());
            let results = if escape { vec![t, t] } else { vec![t] };
            let id = mb.declare_function("cycle", vec![t], results, CallingConv::Rust);
            let (a, b);
            {
                let mut fb = mb.build_function(id);
                let entry = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(entry);
                let x = fb.param(0);
                a = fb.const_int(t, seed);
                b = fb.const_int(t, factor);
                fb.set_value_range(a, ValueRange { lo: seed, hi: seed });
                let bits = fb.const_int(t, mask);
                let zero = fb.const_int(t, 0);
                let one = fb.const_int(t, 1);
                let start = fb.binop(Opcode::Xor, wrap, a, x);
                let init = fb.binop(Opcode::Mul, flags, start, b);
                fb.jump(body);
                fb.switch_to_block(body);
                let (iv, i) = fb.phi(t, &[(entry, zero)]);
                let (phi, state) = fb.phi(t, &[(entry, init)]);
                let mixed = fb.binop(Opcode::Xor, wrap, state, x);
                let step = fb.binop(Opcode::Mul, wrap, mixed, b);
                let next = fb.add(i, one);
                fb.add_phi_incoming(iv, body, next);
                fb.add_phi_incoming(phi, body, step);
                let again = fb.icmp(ICmpPred::Ult, next, x);
                fb.branch(again, body, exit);
                fb.switch_to_block(exit);
                let out = fb.binop(Opcode::And, wrap, bits, state);
                if escape {
                    fb.ret(&[out, mixed]);
                } else {
                    fb.ret(&[out]);
                }
                fb.finish();
            }
            let after = diff_check_pass(
                &mb.finish(),
                &ReassocPass,
                id,
                &[InterpValue::i64(4)],
                default_cfg(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            for (v, c) in [(a, seed), (b, factor)] {
                let expected = if fold { c & 0xffff } else { c };
                assert_eq!(const_int_of(f, v), Some((expected, 64)));
            }
            assert_eq!(f.value_range(a).is_none(), fold);
        }
    }

    fn default_cfg() -> OptPipelineConfig {
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        cfg.verify_each = true;
        cfg
    }

    fn expr_depth(func: &Function, v: ValueId) -> usize {
        let Some(meta) = func.value_meta(v) else {
            return 0;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return 0;
        }
        let inst = func.insts[meta.def as usize];
        if !matches!(inst.op, Opcode::Add | Opcode::Mul | Opcode::FAdd | Opcode::FMul) {
            return 0;
        }
        let ops = func.inst_raw_operands(&inst);
        let d0 = expr_depth(func, ValueId::new(ops[0]));
        let d1 = expr_depth(func, ValueId::new(ops[1]));
        d0.max(d1) + 1
    }

    #[test]
    fn deep_add_chain_reduces_height_folds_constants_and_drops_wrap_flags() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "deep_add",
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);
            let c = fb.param(2);
            let d = fb.param(3);
            let k1 = fb.const_int(TypeId::I64, 10);
            let k2 = fb.const_int(TypeId::I64, 32);

            // Deep serialized chain: (((((a + k1) + b) + k2) + c) + d) with NSW|NUW flags.
            let t1 = fb.binop(Opcode::Add, InstFlags::NSW.union(InstFlags::NUW), a, k1);
            let t2 = fb.binop(Opcode::Add, InstFlags::NSW.union(InstFlags::NUW), t1, b);
            let t3 = fb.binop(Opcode::Add, InstFlags::NSW.union(InstFlags::NUW), t2, k2);
            let t4 = fb.binop(Opcode::Add, InstFlags::NSW.union(InstFlags::NUW), t3, c);
            let t5 = fb.binop(Opcode::Add, InstFlags::NSW.union(InstFlags::NUW), t4, d);
            fb.ret(&[t5]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &ReassocPass,
            fid,
            &[
                InterpValue::i64(1),
                InterpValue::i64(2),
                InterpValue::i64(3),
                InterpValue::i64(4),
            ],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("reassociated add chain must pass diff_check_pass");

        let f = after.defined_func(fid).unwrap();
        let ret_inst = f.insts[f.blocks[0].last_inst.index()];
        let ret_val = ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
        let depth = expr_depth(f, ret_val);
        assert!(
            depth <= 3,
            "expected balanced Huffman tree depth <= 3 (was 5), got {depth}"
        );

        // Verify constant folding happened (42 materialized) and NSW/NUW were dropped on all Adds.
        let mut saw_42 = false;
        let mut add_count = 0usize;
        for iid in f.block_insts(BlockId::new(0)) {
            let inst = f.insts[iid.index()];
            if inst.op == Opcode::Add {
                add_count += 1;
                assert_eq!(
                    inst.flags,
                    InstFlags::NONE,
                    "reassociated integer Add must drop NSW|NUW"
                );
            }
            if inst.op == Opcode::ConstInt
                && let Some(ConstData::Int(42)) = f.aux_consts.get(inst.ops_start as usize)
            {
                saw_42 = true;
            }
        }
        assert!(saw_42, "expected constants 10 + 32 to fold to 42");
        assert_eq!(add_count, 4, "6 leaves with 2 constants folded -> 4 adds");
    }

    #[test]
    fn fp_reassoc_gated_by_fm_reassoc_flag() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let strict_fid = mb.declare_function(
            "strict_fp",
            vec![TypeId::F64, TypeId::F64, TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(strict_fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let (a, b, c, d) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let t1 = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
            let t2 = fb.binop(Opcode::FAdd, InstFlags::NONE, t1, c);
            let t3 = fb.binop(Opcode::FAdd, InstFlags::NONE, t2, d);
            fb.ret(&[t3]);
            fb.finish();
        }
        let fast_fid = mb.declare_function(
            "fast_fp",
            vec![TypeId::F64, TypeId::F64, TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fast_fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let (a, b, c, d) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let t1 = fb.binop(Opcode::FAdd, InstFlags::FM_REASSOC, a, b);
            let t2 = fb.binop(Opcode::FAdd, InstFlags::FM_REASSOC, t1, c);
            let t3 = fb.binop(Opcode::FAdd, InstFlags::FM_REASSOC, t2, d);
            fb.ret(&[t3]);
            fb.finish();
        }
        let module = mb.finish();

        let args = [
            InterpValue::f64(1.0),
            InterpValue::f64(2.0),
            InterpValue::f64(4.0),
            InterpValue::f64(8.0),
        ];
        let after = diff_check_pass(
            &module,
            &ReassocPass,
            fast_fid,
            &args,
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("FP reassoc must pass diff_check_pass on exact binary floats");

        // Strict FP chain must remain depth 3 untouched.
        let strict_f = after.defined_func(strict_fid).unwrap();
        let strict_ret =
            ValueId::new(strict_f.inst_raw_operands(&strict_f.insts[strict_f.blocks[0].last_inst.index()])[0]);
        assert_eq!(
            expr_depth(strict_f, strict_ret),
            3,
            "strict IEEE-754 FAdd without FM_REASSOC must stay untouched"
        );

        // FM_REASSOC chain balances to depth 2: (a + b) + (c + d).
        let fast_f = after.defined_func(fast_fid).unwrap();
        let fast_ret =
            ValueId::new(fast_f.inst_raw_operands(&fast_f.insts[fast_f.blocks[0].last_inst.index()])[0]);
        assert_eq!(
            expr_depth(fast_f, fast_ret),
            2,
            "FM_REASSOC FAdd chain should balance to depth 2"
        );
    }

    #[test]
    fn loop_invariant_operands_cluster_together() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "loop_cluster",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let inv1 = fb.param(0);
            let inv2 = fb.param(1);
            let n = fb.param(2);

            fb.switch_to_block(bb0);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(bb1);

            fb.switch_to_block(bb1);
            let (i_phi, i_val) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            let (acc_phi, acc_val) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            // ((acc + inv1) + i) + inv2  --> should cluster (inv1 + inv2) together!
            let s1 = fb.add(acc_val, inv1);
            let s2 = fb.add(s1, i_val);
            let next_acc = fb.add(s2, inv2);
            let next_i = fb.add(i_val, one);
            fb.add_phi_incoming(i_phi, bb1, next_i);
            fb.add_phi_incoming(acc_phi, bb1, next_acc);
            let cond = fb.icmp(ICmpPred::Slt, next_i, n);
            fb.branch(cond, bb1, bb2);

            fb.switch_to_block(bb2);
            fb.ret(&[next_acc]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &ReassocPass,
            fid,
            &[InterpValue::i64(5), InterpValue::i64(7), InterpValue::i64(4)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("loop-invariant clustering must pass diff_check_pass");

        let f = after.defined_func(fid).unwrap();
        let inv1 = f.params[0];
        let inv2 = f.params[1];
        let found_inv_pair = f.block_insts(BlockId::new(1)).any(|iid| {
            let inst = f.insts[iid.index()];
            if inst.op != Opcode::Add {
                return false;
            }
            let ops = f.inst_raw_operands(&inst);
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            (a == inv1 && b == inv2) || (a == inv2 && b == inv1)
        });
        assert!(
            found_inv_pair,
            "expected loop-invariant operands inv1 and inv2 to be clustered into `add inv1, inv2`"
        );
    }

    #[test]
    fn disjoint_or_rewrites_to_add_nuw_and_non_disjoint_stays_or() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let disjoint_fid = mb.declare_function(
            "disjoint_or",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(disjoint_fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let y = fb.param(1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c7 = fb.const_int(TypeId::I64, 7);
            let hi = fb.binop(Opcode::Shl, InstFlags::NONE, x, c3);
            let lo = fb.binop(Opcode::And, InstFlags::NONE, y, c7);
            let res = fb.binop(Opcode::Or, InstFlags::NONE, hi, lo);
            fb.ret(&[res]);
            fb.finish();
        }
        let overlap_fid = mb.declare_function(
            "overlap_or",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(overlap_fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let y = fb.param(1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c15 = fb.const_int(TypeId::I64, 15);
            let hi = fb.binop(Opcode::Shl, InstFlags::NONE, x, c3);
            let lo = fb.binop(Opcode::And, InstFlags::NONE, y, c15); // bit 3 may overlap!
            let res = fb.binop(Opcode::Or, InstFlags::NONE, hi, lo);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &ReassocPass,
            disjoint_fid,
            &[InterpValue::i64(0x1234), InterpValue::i64(0xFF)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("disjoint OR -> Add must pass diff_check_pass");

        let df = after.defined_func(disjoint_fid).unwrap();
        let ret_v = ValueId::new(
            df.inst_raw_operands(&df.insts[df.blocks[0].last_inst.index()])[0],
        );
        let def_inst = df.insts[df.value_meta(ret_v).unwrap().def as usize];
        assert_eq!(def_inst.op, Opcode::Add, "(x << 3) | (y & 7) must rewrite to Add");
        assert!(
            def_inst.flags.contains(InstFlags::NUW),
            "disjoint OR -> Add must carry NUW"
        );
        assert!(
            def_inst.flags.contains(InstFlags::NSW),
            "lo has sign bit provably 0 so Add must also carry NSW"
        );

        // Non-disjoint OR must remain Opcode::Or.
        let of = after.defined_func(overlap_fid).unwrap();
        let oret_v = ValueId::new(
            of.inst_raw_operands(&of.insts[of.blocks[0].last_inst.index()])[0],
        );
        let odef_inst = of.insts[of.value_meta(oret_v).unwrap().def as usize];
        assert_eq!(
            odef_inst.op,
            Opcode::Or,
            "overlapping (x << 3) | (y & 15) must remain Or"
        );
    }
}
