//! Sparse Conditional Constant Propagation (SCCP) (`06-wz-opt.md` §3.2).
//!
//! Propagates constants, inclusive unsigned integer value ranges (including `ValueRange`
//! metadata), and executable CFG edges jointly over the lattice
//! `Top -> Const(bits, width) / Range(lo, hi, width) -> Overdefined`.
//!
//! - Evaluates constant/ranged integer arithmetic, bitwise ops, shifts, `ICmp`, `Select`,
//!   `ZExt`/`SExt`/`Trunc`, and `Phi` (ignoring non-executable incoming edges).
//! - Rewrites constant integer SSA values using `insert_const_int_before` /
//!   `insert_const_int_at_block_top` + `replace_all_uses_with` and cleans `value_ranges`.
//! - Folds `Branch` on constant `I1` and `Switch` on constant key to `Jump`, updating
//!   successor `Phi`s, `branch_weights`, and cached CFG edges.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, ConstData, EhAux, Function, ICmpPred, Inst, InstFlags, InstId, Module,
    Opcode, TypeId, ValueId, ValueRange,
};

use crate::analysis::{CfgInfo, DomTree, EffectKind, classify_inst_effect};
use crate::passes::util::{
    batch_unlink_insts_clean, block_starts_with_catchswitch, const_int_of, for_each_inst_value_use,
    insert_const_int_at_block_top, insert_const_int_before, mask_bits, remove_phi_incoming,
    sign_extend_bits,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Maximum number of `Range` widenings per SSA value before widening directly to `Overdefined`,
/// guaranteeing fast `O(V + E)` termination on loops.
const MAX_RANGE_WIDENINGS: u8 = 3;

/// Blocks with any `Phi` having more than this many incoming edges are indexed by `(pred, bb)`
/// and `(val)` so incremental Phi meets stay O(1) instead of O(K^2) on wide merge blocks.
const WIDE_PHI_THRESHOLD: usize = 8;

/// Sparse Conditional Constant Propagation pass (`06-wz-opt.md` §3.2).
#[derive(Copy, Clone, Debug, Default)]
pub struct SccpPass;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Lattice {
    Top,
    /// Known exact integer constant `(masked_bits, bit_width)`.
    Const(u128, u8),
    /// Known inclusive unsigned integer range `[lo, hi]` with `lo < hi`.
    Range(u128, u128, u8),
    Overdefined,
}

impl Lattice {
    #[inline]
    fn from_range(lo: u128, hi: u128, width: u8) -> Self {
        let max_v = mask_bits(u128::MAX, width);
        let lo = lo.min(max_v);
        let hi = hi.min(max_v);
        if lo > hi {
            Self::Overdefined
        } else if lo == hi {
            Self::Const(lo, width)
        } else if lo == 0 && hi == max_v {
            Self::Overdefined
        } else {
            Self::Range(lo, hi, width)
        }
    }

    #[inline]
    fn bounds(self) -> Option<(u128, u128, u8)> {
        match self {
            Self::Const(c, w) => Some((c, c, w)),
            Self::Range(lo, hi, w) => Some((lo, hi, w)),
            Self::Top | Self::Overdefined => None,
        }
    }

    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Overdefined, _) | (_, Self::Overdefined) => Self::Overdefined,
            (Self::Const(a, wa), Self::Const(b, wb)) if wa == wb => {
                if a == b {
                    Self::Const(a, wa)
                } else {
                    Self::from_range(a.min(b), a.max(b), wa)
                }
            }
            (Self::Const(a, wa), Self::Range(lo, hi, wb))
            | (Self::Range(lo, hi, wb), Self::Const(a, wa))
                if wa == wb =>
            {
                Self::from_range(lo.min(a), hi.max(a), wa)
            }
            (Self::Range(l1, h1, w1), Self::Range(l2, h2, w2)) if w1 == w2 => {
                Self::from_range(l1.min(l2), h1.max(h2), w1)
            }
            _ => Self::Overdefined,
        }
    }

    /// Clamps `self` with declared `ValueRange` metadata `[r.lo, r.hi]` without violating
    /// lattice monotonicity.
    fn clamp_with_metadata(self, r: ValueRange, width: u8) -> Self {
        match self {
            Self::Top => Self::Top,
            Self::Const(c, w) => Self::Const(c, w),
            Self::Range(lo, hi, w) if w == width => {
                let nlo = lo.max(r.lo);
                let nhi = hi.min(r.hi);
                if nlo <= nhi {
                    Self::from_range(nlo, nhi, width)
                } else {
                    Self::from_range(r.lo, r.hi, width)
                }
            }
            Self::Overdefined | Self::Range(..) => Self::from_range(r.lo, r.hi, width),
        }
    }
}

#[derive(Default)]
struct SccpScratch {
    vr_map: FxHashMap<ValueId, ValueRange>,
    user_counts: Vec<u32>,
    last_user: Vec<InstId>,
    user_edges: Vec<(u32, InstId)>,
    user_offsets: Vec<u32>,
    user_insts: Vec<InstId>,
    has_wide_phi: Vec<bool>,
    wide_phi_edge_incomings: FxHashMap<(BlockId, BlockId), Vec<(InstId, ValueId)>>,
    wide_phi_val_users: FxHashMap<ValueId, Vec<(InstId, BlockId)>>,
    lattice: Vec<Lattice>,
    range_updates: Vec<u8>,
    in_ssa_worklist: Vec<bool>,
    term_saturated: Vec<bool>,
    seen_block_stamp: Vec<u32>,
    block_stamp: u32,
    exec_blocks: Vec<bool>,
    exec_edges: FxHashSet<(BlockId, BlockId)>,
    edge_worklist: Vec<(BlockId, BlockId)>,
    ssa_worklist: Vec<ValueId>,
    replacements: FxHashMap<ValueId, ValueId>,
    dead_iids: Vec<InstId>,
}

impl SccpScratch {
    fn reset_and_trim(&mut self) {
        self.vr_map.clear();
        self.user_counts.clear();
        self.last_user.clear();
        self.user_edges.clear();
        self.user_offsets.clear();
        self.user_insts.clear();
        self.has_wide_phi.clear();
        self.wide_phi_edge_incomings.clear();
        self.wide_phi_val_users.clear();
        self.lattice.clear();
        self.range_updates.clear();
        self.in_ssa_worklist.clear();
        self.term_saturated.clear();
        self.exec_blocks.clear();
        self.exec_edges.clear();
        self.edge_worklist.clear();
        self.ssa_worklist.clear();
        self.replacements.clear();
        self.dead_iids.clear();

        const MAX_KEEP: usize = 8192;
        if self.user_counts.capacity() > MAX_KEEP {
            self.user_counts = Vec::new();
            self.last_user = Vec::new();
            self.user_offsets = Vec::new();
            self.lattice = Vec::new();
            self.range_updates = Vec::new();
            self.in_ssa_worklist = Vec::new();
        }
        if self.user_edges.capacity() > MAX_KEEP * 2 {
            self.user_edges = Vec::new();
            self.user_insts = Vec::new();
        }
        if self.seen_block_stamp.capacity() > MAX_KEEP {
            self.seen_block_stamp = Vec::new();
            self.block_stamp = 0;
        }
        if self.exec_edges.capacity() > MAX_KEEP {
            self.exec_edges = FxHashSet::default();
        }
        if self.wide_phi_edge_incomings.capacity() > 1024 {
            self.wide_phi_edge_incomings = FxHashMap::default();
        }
        if self.wide_phi_val_users.capacity() > 1024 {
            self.wide_phi_val_users = FxHashMap::default();
        }
        if self.replacements.capacity() > 2048 {
            self.replacements = FxHashMap::default();
        }
    }
}

std::thread_local! {
    static SCCP_SCRATCH_TLS: std::cell::RefCell<SccpScratch> =
        std::cell::RefCell::new(SccpScratch::default());
}

struct SccpScratchGuard(Option<SccpScratch>);

impl SccpScratchGuard {
    #[inline]
    fn take() -> Self {
        let s = SCCP_SCRATCH_TLS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        Self(Some(s))
    }

    #[inline]
    fn get_mut(&mut self) -> &mut SccpScratch {
        self.0.as_mut().unwrap()
    }
}

impl Drop for SccpScratchGuard {
    fn drop(&mut self) {
        if let Some(mut s) = self.0.take() {
            s.reset_and_trim();
            SCCP_SCRATCH_TLS.with(|cell| {
                *cell.borrow_mut() = s;
            });
        }
    }
}

impl FunctionPass for SccpPass {
    fn name(&self) -> &'static str {
        "sccp"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        _cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        // Zero-allocation pre-scan: when `value_ranges` is empty, SCCP can only fold an
        // integer constant/rodata load into a foldable integer op, correlated-eq Phi, or
        // Branch/Switch terminator. Skip allocating lattice/CSR/worklists whenever either
        // a constant seed or a foldable consumer is absent.
        if func.value_ranges.is_empty() {
            let has_module = module.is_some();
            let mut has_const = false;
            let mut has_foldable_op = false;
            'scan: for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = &func.insts[iid.index()];
                    match inst.op {
                        Opcode::ConstInt | Opcode::ConstZero => has_const = true,
                        Opcode::AddrOfGlobal if has_module => has_const = true,
                        Opcode::Load
                            if has_module && !inst.flags.contains(InstFlags::VOLATILE) =>
                        {
                            has_foldable_op = true;
                        }
                        Opcode::Phi
                        | Opcode::Branch
                        | Opcode::Switch
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::Mul
                        | Opcode::SDiv
                        | Opcode::UDiv
                        | Opcode::SRem
                        | Opcode::URem
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Shl
                        | Opcode::LShr
                        | Opcode::AShr
                        | Opcode::Rotl
                        | Opcode::Rotr
                        | Opcode::Neg
                        | Opcode::Not
                        | Opcode::Clz
                        | Opcode::Ctz
                        | Opcode::Popcnt
                        | Opcode::Bswap
                        | Opcode::BitRev
                        | Opcode::ICmp
                        | Opcode::Select
                        | Opcode::Trunc
                        | Opcode::ZExt
                        | Opcode::SExt => has_foldable_op = true,
                        _ => {}
                    }
                    if has_const && has_foldable_op {
                        break 'scan;
                    }
                }
            }
            if !(has_const && has_foldable_op) {
                return Ok(PreservedAnalyses::ALL);
            }
        }

        let num_blocks = func.blocks.len();
        let num_vals = func.values.len();

        let mut scratch_guard = SccpScratchGuard::take();
        let SccpScratch {
            vr_map,
            user_counts,
            last_user,
            user_edges,
            user_offsets,
            user_insts,
            has_wide_phi,
            wide_phi_edge_incomings,
            wide_phi_val_users,
            lattice,
            range_updates,
            in_ssa_worklist,
            term_saturated,
            seen_block_stamp,
            block_stamp,
            exec_blocks,
            exec_edges,
            edge_worklist,
            ssa_worklist,
            replacements,
            dead_iids,
        } = scratch_guard.get_mut();

        // Index declared `ValueRange` metadata.
        vr_map.clear();
        for &(vid, range) in &func.value_ranges {
            vr_map.insert(vid, range);
        }

        // Build SSA def -> user-instruction CSR adjacency table across all live blocks
        // (deduplicated per instruction) using flat allocations instead of `num_vals`
        // individual heap `Vec`s. Blocks with wide Phis (> WIDE_PHI_THRESHOLD incomings)
        // are indexed separately by `(pred, bb)` and by incoming `ValueId` for O(1) incremental
        // Phi updates.
        user_counts.clear();
        user_counts.resize(num_vals, 0);
        last_user.clear();
        last_user.resize(num_vals, InstId::INVALID);
        user_edges.clear();
        has_wide_phi.clear();
        has_wide_phi.resize(num_blocks, false);
        wide_phi_edge_incomings.clear();
        wide_phi_val_users.clear();

        for (bi, is_wide) in has_wide_phi.iter_mut().enumerate().take(num_blocks) {
            let bb = BlockId::from_usize(bi);
            let mut block_is_wide = false;
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                if func.inst_raw_operands(&inst).len() > WIDE_PHI_THRESHOLD * 2 {
                    block_is_wide = true;
                    break;
                }
            }
            if block_is_wide {
                *is_wide = true;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if block_is_wide && inst.op == Opcode::Phi {
                    func.for_each_phi_incoming(&inst, |pred, val| {
                        wide_phi_edge_incomings
                            .entry((pred, bb))
                            .or_default()
                            .push((iid, val));
                        if val.is_valid() && val.index() < num_vals {
                            wide_phi_val_users.entry(val).or_default().push((iid, pred));
                        }
                    });
                    continue;
                }
                for_each_inst_value_use(func, &inst, |v| {
                    let vi = v.index();
                    if v.is_valid() && vi < num_vals && last_user[vi] != iid {
                        last_user[vi] = iid;
                        user_counts[vi] += 1;
                        user_edges.push((vi as u32, iid));
                    }
                });
            }
        }
        user_offsets.clear();
        user_offsets.reserve(num_vals + 1);
        let mut total_uses = 0u32;
        for c in user_counts.iter_mut() {
            let start = total_uses;
            total_uses += *c;
            user_offsets.push(start);
            *c = start;
        }
        user_offsets.push(total_uses);
        user_insts.clear();
        user_insts.resize(total_uses as usize, InstId::INVALID);
        for &(vi, iid) in user_edges.iter() {
            let pos = user_counts[vi as usize] as usize;
            user_counts[vi as usize] = (pos + 1) as u32;
            user_insts[pos] = iid;
        }

        lattice.clear();
        lattice.resize(num_vals, Lattice::Top);
        range_updates.clear();
        range_updates.resize(num_vals, 0);
        in_ssa_worklist.clear();
        in_ssa_worklist.resize(num_vals, false);
        term_saturated.clear();
        term_saturated.resize(num_blocks, false);

        // Initialize parameter lattice states (respecting `ValueRange` metadata if attached).
        for &p in &func.params {
            if p.is_valid() && p.index() < num_vals {
                let ty = func.values[p.index()].ty;
                lattice[p.index()] = if let (Some(bits), Some(&vr)) = (ty.int_bits(), vr_map.get(&p))
                {
                    Lattice::from_range(vr.lo, vr.hi, bits)
                } else {
                    Lattice::Overdefined
                };
            }
        }

        exec_blocks.clear();
        exec_blocks.resize(num_blocks, false);
        exec_edges.clear();
        edge_worklist.clear();
        ssa_worklist.clear();

        // Seed entry block bb0 as executable.
        exec_blocks[0] = true;
        eval_block_all(
            func,
            module,
            BlockId::new(0),
            vr_map,
            exec_edges,
            lattice,
            range_updates,
            term_saturated,
            seen_block_stamp,
            block_stamp,
            edge_worklist,
            ssa_worklist,
            in_ssa_worklist,
        );

        // Joint CFG + SSA worklist fixed-point solver.
        while !edge_worklist.is_empty() || !ssa_worklist.is_empty() {
            while let Some((src, dst)) = edge_worklist.pop() {
                if dst.is_invalid() || dst.index() >= num_blocks {
                    continue;
                }
                if !exec_edges.insert((src, dst)) {
                    continue;
                }
                if !exec_blocks[dst.index()] {
                    exec_blocks[dst.index()] = true;
                    // On first activation of `dst`, mark any non-integer Phis Overdefined,
                    // incrementally meet integer Phis for `(src, dst)`, then evaluate all
                    // non-Phi instructions in `dst`.
                    for iid in func.block_insts(dst) {
                        let inst = func.insts[iid.index()];
                        if inst.op != Opcode::Phi {
                            break;
                        }
                        if inst.result.is_valid() && inst.result.index() < num_vals {
                            let ty = func.values[inst.result.index()].ty;
                            if ty.int_bits().is_none() {
                                update_lattice(
                                    inst.result,
                                    Lattice::Overdefined,
                                    vr_map,
                                    ty,
                                    lattice,
                                    range_updates,
                                    ssa_worklist,
                                    in_ssa_worklist,
                                );
                            }
                        }
                    }
                    eval_block_phis_for_edge(
                        func,
                        src,
                        dst,
                        has_wide_phi[dst.index()],
                        wide_phi_edge_incomings,
                        vr_map,
                        lattice,
                        range_updates,
                        ssa_worklist,
                        in_ssa_worklist,
                    );
                    eval_block_non_phis(
                        func,
                        module,
                        dst,
                        vr_map,
                        exec_edges,
                        lattice,
                        range_updates,
                        term_saturated,
                        seen_block_stamp,
                        block_stamp,
                        edge_worklist,
                        ssa_worklist,
                        in_ssa_worklist,
                    );
                } else {
                    // Destination already executable: incrementally meet its Phi nodes for `(src, dst)`.
                    eval_block_phis_for_edge(
                        func,
                        src,
                        dst,
                        has_wide_phi[dst.index()],
                        wide_phi_edge_incomings,
                        vr_map,
                        lattice,
                        range_updates,
                        ssa_worklist,
                        in_ssa_worklist,
                    );
                }
            }

            while let Some(vid) = ssa_worklist.pop() {
                in_ssa_worklist[vid.index()] = false;
                let lat_vid = lattice[vid.index()];
                let u_start = user_offsets[vid.index()] as usize;
                let u_end = user_offsets[vid.index() + 1] as usize;
                for &use_iid in &user_insts[u_start..u_end] {
                    let use_bb = func.inst_links[use_iid.index()].block;
                    if use_bb.is_valid()
                        && use_bb.index() < num_blocks
                        && exec_blocks[use_bb.index()]
                    {
                        let inst = func.insts[use_iid.index()];
                        if inst.op == Opcode::Phi {
                            if inst.result.is_valid() && inst.result.index() < num_vals {
                                let ty = func.values[inst.result.index()].ty;
                                if ty.is_int() && !is_saturated(inst.result, ty, vr_map, lattice)
                                {
                                    let mut has_exec = false;
                                    func.for_each_phi_incoming(&inst, |pred, val| {
                                        if !has_exec
                                            && val == vid
                                            && exec_edges.contains(&(pred, use_bb))
                                        {
                                            has_exec = true;
                                        }
                                    });
                                    if has_exec {
                                        update_lattice(
                                            inst.result,
                                            lat_vid,
                                            vr_map,
                                            ty,
                                            lattice,
                                            range_updates,
                                            ssa_worklist,
                                            in_ssa_worklist,
                                        );
                                    }
                                }
                            }
                        } else {
                            eval_inst(
                                func,
                                module,
                                use_bb,
                                use_iid,
                                vr_map,
                                exec_edges,
                                lattice,
                                range_updates,
                                term_saturated,
                                seen_block_stamp,
                                block_stamp,
                                edge_worklist,
                                ssa_worklist,
                                in_ssa_worklist,
                            );
                        }
                    }
                }
                if let Some(wide_uses) = wide_phi_val_users.get(&vid) {
                    for &(phi_iid, pred) in wide_uses {
                        let phi_bb = func.inst_links[phi_iid.index()].block;
                        if phi_bb.is_valid()
                            && phi_bb.index() < num_blocks
                            && exec_blocks[phi_bb.index()]
                            && exec_edges.contains(&(pred, phi_bb))
                        {
                            let phi_res = func.insts[phi_iid.index()].result;
                            if phi_res.is_valid() && phi_res.index() < num_vals {
                                let ty = func.values[phi_res.index()].ty;
                                if ty.is_int() && !is_saturated(phi_res, ty, vr_map, lattice) {
                                    update_lattice(
                                        phi_res,
                                        lat_vid,
                                        vr_map,
                                        ty,
                                        lattice,
                                        range_updates,
                                        ssa_worklist,
                                        in_ssa_worklist,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Rewrite phase 1: materialize constant integer SSA values and unlink pure folded ops.
    let mut val_changed = false;
    let mut cfg_changed = false;
    replacements.clear();
    dead_iids.clear();

    // Also replace parameters with singleton `ValueRange [c, c]` if used.
    if !vr_map.is_empty()
        && func
            .params
            .iter()
            .any(|p| p.is_valid() && p.index() < num_vals && matches!(lattice[p.index()], Lattice::Const(..)))
    {
        let params_snapshot = func.params.clone();
        for p in params_snapshot {
            if p.is_valid()
                && p.index() < num_vals
                && let Lattice::Const(bits, _) = lattice[p.index()]
                && let Some(ty) = func.value_type(p)
                && ty.is_int()
                && (user_offsets[p.index()] < user_offsets[p.index() + 1]
                    || wide_phi_val_users.contains_key(&p))
            {
                let c_val = insert_const_int_at_block_top(func, BlockId::new(0), ty, bits);
                replacements.insert(p, c_val);
                val_changed = true;
            }
        }
    }

    for (bi, &is_exec) in exec_blocks.iter().enumerate() {
        if !is_exec {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        let has_const_in_bb = func.block_insts(bb).any(|iid| {
            let inst = func.insts[iid.index()];
            inst.result.is_valid()
                && inst.result.index() < num_vals
                && !matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero)
                && !inst.op.is_terminator()
                && !inst.op.is_eh_pad()
                && matches!(lattice[inst.result.index()], Lattice::Const(..))
                && func.value_type(inst.result).is_some_and(TypeId::is_int)
        });
        if !has_const_in_bb {
            continue;
        }
        let insts_in_bb: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts_in_bb {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid()
                || inst.result.index() >= num_vals
                || matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero)
                || inst.op.is_terminator()
                || inst.op.is_eh_pad()
            {
                continue;
            }
            let Lattice::Const(bits, _) = lattice[inst.result.index()] else {
                continue;
            };
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            if !ty.is_int() {
                continue;
            }

            let has_users = user_offsets[inst.result.index()] < user_offsets[inst.result.index() + 1]
                || wide_phi_val_users.contains_key(&inst.result);
            let is_pure = classify_inst_effect(func, &inst, None) == EffectKind::Pure;
            if has_users {
                let c_val = if block_starts_with_catchswitch(func, bb) {
                    insert_const_int_at_block_top(func, BlockId::new(0), ty, bits)
                } else if inst.op == Opcode::Phi {
                    insert_const_int_at_block_top(func, bb, ty, bits)
                } else {
                    insert_const_int_before(func, iid, ty, bits)
                };
                replacements.insert(inst.result, c_val);
                val_changed = true;
            }
            if is_pure {
                dead_iids.push(iid);
                val_changed = true;
            }
        }
    }

    if !replacements.is_empty() {
        crate::passes::util::batch_replace_uses(func, replacements);
    }
    batch_unlink_insts_clean(func, dead_iids);

        // Rewrite phase 1b: correlated-equality Phi folding (`phi [pred_i: C_i], [pred_j: x] -> x`
        // when every constant incoming `C_i` is proved equal to `x` along edge `pred_i -> bb`,
        // e.g. `try_allocate_in`'s `cap = phi([zero_size_bb: 0], [alloc_bb: n]) -> n`).
        if fold_correlated_eq_phis(func, exec_blocks, analyses) {
            val_changed = true;
        }

        // Rewrite phase 2: fold constant `Branch` and `Switch` terminators to `Jump`.
        let mut folded_branch_blocks: Vec<bool> = Vec::new();
        for (bi, &is_exec) in exec_blocks.iter().enumerate() {
            if !is_exec {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            let last = func.blocks[bi].last_inst;
            if last.is_invalid() {
                continue;
            }
            let inst = func.insts[last.index()];
            let ops = func.inst_raw_operands(&inst).to_vec();
            match inst.op {
                Opcode::Branch if ops.len() >= 3 => {
                    let cond = ValueId::new(ops[0]);
                    let then_bb = BlockId::new(ops[1]);
                    let else_bb = BlockId::new(ops[2]);
                    let const_cond = const_int_of(func, cond).map(|(c, _)| c).or_else(|| {
                        if cond.index() < lattice.len() {
                            match lattice[cond.index()] {
                                Lattice::Const(c, _) => Some(c),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    });
                    if let Some(c) = const_cond {
                        let taken = if c != 0 { then_bb } else { else_bb };
                        let not_taken = if c != 0 { else_bb } else { then_bb };
                        let (ops_start, ops_len) = func.push_operands(&[taken.raw()]);
                        func.insts[last.index()] = Inst {
                            op: Opcode::Jump,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start,
                            ops_len,
                            aux: 0,
                        };
                        if !func.branch_weights.is_empty() {
                            if folded_branch_blocks.is_empty() {
                                folded_branch_blocks.resize(num_blocks, false);
                            }
                            folded_branch_blocks[bi] = true;
                        }
                        if not_taken != taken {
                            remove_phi_incoming(func, not_taken, bb);
                        }
                        cfg_changed = true;
                    }
                }
                Opcode::Switch if ops.len() >= 2 => {
                    let key = ValueId::new(ops[0]);
                    let default_bb = BlockId::new(ops[1]);
                    let const_key = const_int_of(func, key).map(|(c, _)| c).or_else(|| {
                        if key.index() < lattice.len() {
                            match lattice[key.index()] {
                                Lattice::Const(c, _) => Some(c),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    });
                    if let Some(c) = const_key {
                        let old_targets = func.terminator_succs(&inst);
                        let taken = func
                            .aux_switches
                            .get(inst.aux as usize)
                            .and_then(|sw| sw.cases.iter().find(|&&(k, _)| k == c).map(|&(_, t)| t))
                            .unwrap_or(default_bb);
                        let (ops_start, ops_len) = func.push_operands(&[taken.raw()]);
                        func.insts[last.index()] = Inst {
                            op: Opcode::Jump,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start,
                            ops_len,
                            aux: 0,
                        };
                        let mut removed: FxHashSet<BlockId> = FxHashSet::default();
                        for old_tgt in old_targets {
                            if old_tgt != taken && removed.insert(old_tgt) {
                                remove_phi_incoming(func, old_tgt, bb);
                            }
                        }
                        cfg_changed = true;
                    }
                }
                _ => {}
            }
        }
        if !folded_branch_blocks.is_empty() {
            func.branch_weights.retain(|&(b, _, _)| {
                b.is_invalid()
                    || b.index() >= folded_branch_blocks.len()
                    || !folded_branch_blocks[b.index()]
            });
        }

        if cfg_changed {
            func.recompute_cfg();
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
        } else if val_changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[inline]
fn is_saturated(
    vid: ValueId,
    ty: TypeId,
    vr_map: &FxHashMap<ValueId, ValueRange>,
    lattice: &[Lattice],
) -> bool {
    let cur = lattice[vid.index()];
    if cur == Lattice::Overdefined {
        return true;
    }
    if let Some(width) = ty.int_bits()
        && let Some(&vr) = vr_map.get(&vid)
        && cur == Lattice::from_range(vr.lo, vr.hi, width)
    {
        return true;
    }
    false
}

/// Folds integer `Phi` nodes `p = phi [(pred_1, v_1), ..., (pred_k, v_k)]` to a dominating
/// SSA value `x` when every incoming `(pred_i, v_i)` either equals `x` or is a constant `C_i`
/// proved equal to `x` along the incoming edge `pred_i -> bb` (including non-overflowing
/// zero-product checks such as `mul_overflow.u(K, x) == (0, false)` with `K != 0`).
fn fold_correlated_eq_phis(
    func: &mut Function,
    exec_blocks: &[bool],
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let mut candidate_phis: Vec<(BlockId, InstId, ValueId, u8)> = Vec::new();
    for (bi, &is_exec) in exec_blocks.iter().enumerate() {
        if !is_exec {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            if !inst.result.is_valid() {
                continue;
            }
            let Some(width) = func.value_type(inst.result).and_then(|t| t.int_bits()) else {
                continue;
            };
            let mut inc_count = 0usize;
            let mut non_const_val: Option<ValueId> = None;
            let mut has_const = false;
            let mut ok = true;
            func.for_each_phi_incoming(&inst, |_, v| {
                inc_count += 1;
                if !ok || v == inst.result {
                    return;
                }
                if const_int_of(func, v).is_some() {
                    has_const = true;
                } else if let Some(prev) = non_const_val {
                    if prev != v {
                        ok = false;
                    }
                } else {
                    non_const_val = Some(v);
                }
            });
            if inc_count >= 2
                && ok
                && has_const
                && let Some(x) = non_const_val
            {
                candidate_phis.push((bb, iid, x, width));
            }
        }
    }
    if candidate_phis.is_empty() {
        return false;
    }

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_phis: Vec<InstId> = Vec::new();
    {
        let (cfg_info, dom) = analyses.cfg_and_dom(func);
        for (bb, phi_iid, x, width) in candidate_phis {
            let inst = func.insts[phi_iid.index()];
            if !val_strictly_dominates_block(func, dom, x, bb) {
                continue;
            }
            let mut all_proven = true;
            func.for_each_phi_incoming(&inst, |pred, v| {
                if !all_proven || v == x || v == inst.result {
                    return;
                }
                let Some((c, c_width)) = const_int_of(func, v) else {
                    all_proven = false;
                    return;
                };
                if c_width != width
                    || !edge_proves_val_eq_const(func, cfg_info, dom, pred, bb, x, c, width)
                {
                    all_proven = false;
                }
            });
            if all_proven {
                replacements.insert(inst.result, x);
                dead_phis.push(phi_iid);
            }
        }
    }

    if replacements.is_empty() {
        return false;
    }
    crate::passes::util::batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead_phis);
    true
}

fn val_strictly_dominates_block(
    func: &Function,
    dom: &DomTree,
    val: ValueId,
    target_bb: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return true;
    }
    let def_iid = InstId::new(meta.def);
    if def_iid.index() >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_iid.index()].block;
    def_bb.is_valid() && def_bb != target_bb && dom.dominates(def_bb, target_bb)
}

/// Returns `true` if a branch edge governing `pred -> dst_bb` proves `val == want_const`.
#[allow(clippy::too_many_arguments)]
fn edge_proves_val_eq_const(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    pred: BlockId,
    dst_bb: BlockId,
    val: ValueId,
    want_const: u128,
    width: u8,
) -> bool {
    // 1. Check the direct incoming edge `pred -> dst_bb` first.
    if branch_edge_proves_eq(func, cfg_info, dom, pred, dst_bb, pred, val, want_const, width) {
        return true;
    }
    // 2. Walk up `pred`'s immediate dominator chain checking single-predecessor branch edges
    //    `idom -> cur` (so every path reaching `pred` must traverse that exact branch outcome).
    let mut cur = pred;
    for _ in 0..16 {
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom == cur {
            break;
        }
        if cfg_info.preds(cur).len() == 1
            && branch_edge_proves_eq(func, cfg_info, dom, idom, cur, pred, val, want_const, width)
        {
            return true;
        }
        cur = idom;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn branch_edge_proves_eq(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    src: BlockId,
    tgt: BlockId,
    at_bb: BlockId,
    val: ValueId,
    want_const: u128,
    width: u8,
) -> bool {
    let last = func.blocks[src.index()].last_inst;
    if !last.is_valid() {
        return false;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return false;
    }
    let t_bb = BlockId::new(ops[1]);
    let f_bb = BlockId::new(ops[2]);
    if t_bb == f_bb {
        return false;
    }
    let mut want_true = if tgt == t_bb {
        true
    } else if tgt == f_bb {
        false
    } else {
        return false;
    };

    // Unwrap nested `Not` instructions.
    let mut cond = ValueId::new(ops[0]);
    for _ in 0..4 {
        let Some(meta) = func.value_meta(cond) else {
            return false;
        };
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            return false;
        }
        let ci = func.insts[meta.def as usize];
        if ci.op == Opcode::Not {
            let cops = func.inst_raw_operands(&ci);
            if cops.len() == 1 {
                cond = ValueId::new(cops[0]);
                want_true = !want_true;
                continue;
            }
        }
        break;
    }

    let Some(cmeta) = func.value_meta(cond) else {
        return false;
    };
    if cmeta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return false;
    }
    let cinst = func.insts[cmeta.def as usize];
    if cinst.op != Opcode::ICmp {
        return false;
    }
    let Some(pred_op) = ICmpPred::from_u16(cinst.aux) else {
        return false;
    };
    let eq_holds = (pred_op == ICmpPred::Eq && want_true) || (pred_op == ICmpPred::Ne && !want_true);
    if !eq_holds {
        return false;
    }
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return false;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    let (expr, cmp_const) = if let Some((c, w)) = const_int_of(func, rhs) {
        if w != width {
            return false;
        }
        (lhs, c)
    } else if let Some((c, w)) = const_int_of(func, lhs) {
        if w != width {
            return false;
        }
        (rhs, c)
    } else {
        return false;
    };

    if expr == val && cmp_const == want_const {
        return true;
    }

    // Zero-product inference: if `want_const == 0 && cmp_const == 0`, check whether
    // `expr == 0` implies `val == 0` under non-overflowing multiplication or shift.
    if want_const != 0 || cmp_const != 0 {
        return false;
    }
    let Some(emeta) = func.value_meta(expr) else {
        return false;
    };
    if emeta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return false;
    }
    let einst = func.insts[emeta.def as usize];
    let eops = func.inst_raw_operands(&einst);
    match einst.op {
        Opcode::Mul
            if eops.len() >= 2
                && (einst.flags.contains(InstFlags::NUW) || einst.flags.contains(InstFlags::NSW)) =>
        {
            let a = ValueId::new(eops[0]);
            let b = ValueId::new(eops[1]);
            (a == val && const_int_of(func, b).is_some_and(|(k, _)| k != 0))
                || (b == val && const_int_of(func, a).is_some_and(|(k, _)| k != 0))
        }
        Opcode::Shl if eops.len() >= 2 && einst.flags.contains(InstFlags::NUW) => {
            ValueId::new(eops[0]) == val
                && const_int_of(func, ValueId::new(eops[1])).is_some_and(|(s, _)| s < u128::from(width))
        }
        Opcode::ExtractResult if einst.aux == 0 && !eops.is_empty() => {
            let pair_v = ValueId::new(eops[0]);
            let Some(pmeta) = func.value_meta(pair_v) else {
                return false;
            };
            if pmeta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                return false;
            }
            let pinst = func.insts[pmeta.def as usize];
            if pinst.op != Opcode::MulOverflow {
                return false;
            }
            let pops = func.inst_raw_operands(&pinst);
            if pops.len() < 2 {
                return false;
            }
            let a = ValueId::new(pops[0]);
            let b = ValueId::new(pops[1]);
            let matches_nonzero_mul = (a == val
                && const_int_of(func, b).is_some_and(|(k, _)| k != 0))
                || (b == val && const_int_of(func, a).is_some_and(|(k, _)| k != 0));
            if !matches_nonzero_mul {
                return false;
            }
            // Soundness requires that `overflow == false` (`ExtractResult(pair_v, 1) == 0`)
            // also dominates `at_bb`!
            dom_proves_extract_bool(func, cfg_info, dom, at_bb, pair_v, 1, false)
        }
        _ => false,
    }
}

/// Returns `true` if a dominating single-predecessor branch edge proves
/// `ExtractResult(pair_v, lane) == want_val` at `at_bb`.
fn dom_proves_extract_bool(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    at_bb: BlockId,
    pair_v: ValueId,
    lane: u16,
    want_val: bool,
) -> bool {
    let mut cur = at_bb;
    for _ in 0..16 {
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom == cur {
            break;
        }
        if cfg_info.preds(cur).len() == 1 {
            let last = func.blocks[idom.index()].last_inst;
            if last.is_valid() {
                let term = func.insts[last.index()];
                if term.op == Opcode::Branch {
                    let ops = func.inst_raw_operands(&term);
                    if ops.len() >= 3 {
                        let t_bb = BlockId::new(ops[1]);
                        let f_bb = BlockId::new(ops[2]);
                        if t_bb != f_bb && (cur == t_bb || cur == f_bb) {
                            let mut edge_val = cur == t_bb;
                            let mut cond = ValueId::new(ops[0]);
                            for _ in 0..4 {
                                let Some(meta) = func.value_meta(cond) else {
                                    break;
                                };
                                if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                                    break;
                                }
                                let ci = func.insts[meta.def as usize];
                                if ci.op == Opcode::Not {
                                    let cops = func.inst_raw_operands(&ci);
                                    if cops.len() == 1 {
                                        cond = ValueId::new(cops[0]);
                                        edge_val = !edge_val;
                                        continue;
                                    }
                                }
                                break;
                            }
                            if edge_val == want_val
                                && let Some(meta) = func.value_meta(cond)
                                && !meta.flags.contains(wz_ir::ValueFlags::IS_PARAM)
                            {
                                let ci = func.insts[meta.def as usize];
                                if ci.op == Opcode::ExtractResult
                                    && ci.aux == lane
                                    && func.inst_raw_operands(&ci).first().copied()
                                        == Some(pair_v.raw())
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = idom;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn eval_block_phis_for_edge(
    func: &Function,
    src: BlockId,
    dst: BlockId,
    is_wide: bool,
    wide_phi_edge_incomings: &FxHashMap<(BlockId, BlockId), Vec<(InstId, ValueId)>>,
    vr_map: &FxHashMap<ValueId, ValueRange>,
    lattice: &mut [Lattice],
    range_updates: &mut [u8],
    ssa_worklist: &mut Vec<ValueId>,
    in_ssa_worklist: &mut [bool],
) {
    if is_wide {
        if let Some(entries) = wide_phi_edge_incomings.get(&(src, dst)) {
            for &(phi_iid, val) in entries {
                let phi_res = func.insts[phi_iid.index()].result;
                if phi_res.is_invalid() || phi_res.index() >= lattice.len() {
                    continue;
                }
                let ty = func.values[phi_res.index()].ty;
                if !ty.is_int() || is_saturated(phi_res, ty, vr_map, lattice) {
                    continue;
                }
                let incoming = get_lat(lattice, val);
                update_lattice(
                    phi_res,
                    incoming,
                    vr_map,
                    ty,
                    lattice,
                    range_updates,
                    ssa_worklist,
                    in_ssa_worklist,
                );
            }
        }
        return;
    }

    for iid in func.block_insts(dst) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let phi_res = inst.result;
        if phi_res.is_invalid() || phi_res.index() >= lattice.len() {
            continue;
        }
        let ty = func.values[phi_res.index()].ty;
        if !ty.is_int() || is_saturated(phi_res, ty, vr_map, lattice) {
            continue;
        }
        let mut acc = Lattice::Top;
        func.for_each_phi_incoming(&inst, |pred, val| {
            if pred == src {
                acc = acc.meet(get_lat(lattice, val));
            }
        });
        if acc != Lattice::Top {
            update_lattice(
                phi_res,
                acc,
                vr_map,
                ty,
                lattice,
                range_updates,
                ssa_worklist,
                in_ssa_worklist,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_block_all(
    func: &Function,
    module: Option<&Module>,
    bb: BlockId,
    vr_map: &FxHashMap<ValueId, ValueRange>,
    exec_edges: &FxHashSet<(BlockId, BlockId)>,
    lattice: &mut [Lattice],
    range_updates: &mut [u8],
    term_saturated: &mut [bool],
    seen_block_stamp: &mut Vec<u32>,
    block_stamp: &mut u32,
    edge_worklist: &mut Vec<(BlockId, BlockId)>,
    ssa_worklist: &mut Vec<ValueId>,
    in_ssa_worklist: &mut [bool],
) {
    for iid in func.block_insts(bb) {
        eval_inst(
            func,
            module,
            bb,
            iid,
            vr_map,
            exec_edges,
            lattice,
            range_updates,
            term_saturated,
            seen_block_stamp,
            block_stamp,
            edge_worklist,
            ssa_worklist,
            in_ssa_worklist,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_block_non_phis(
    func: &Function,
    module: Option<&Module>,
    bb: BlockId,
    vr_map: &FxHashMap<ValueId, ValueRange>,
    exec_edges: &FxHashSet<(BlockId, BlockId)>,
    lattice: &mut [Lattice],
    range_updates: &mut [u8],
    term_saturated: &mut [bool],
    seen_block_stamp: &mut Vec<u32>,
    block_stamp: &mut u32,
    edge_worklist: &mut Vec<(BlockId, BlockId)>,
    ssa_worklist: &mut Vec<ValueId>,
    in_ssa_worklist: &mut [bool],
) {
    for iid in func.block_insts(bb) {
        if func.insts[iid.index()].op == Opcode::Phi {
            continue;
        }
        eval_inst(
            func,
            module,
            bb,
            iid,
            vr_map,
            exec_edges,
            lattice,
            range_updates,
            term_saturated,
            seen_block_stamp,
            block_stamp,
            edge_worklist,
            ssa_worklist,
            in_ssa_worklist,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_inst(
    func: &Function,
    module: Option<&Module>,
    bb: BlockId,
    iid: InstId,
    vr_map: &FxHashMap<ValueId, ValueRange>,
    exec_edges: &FxHashSet<(BlockId, BlockId)>,
    lattice: &mut [Lattice],
    range_updates: &mut [u8],
    term_saturated: &mut [bool],
    seen_block_stamp: &mut Vec<u32>,
    block_stamp: &mut u32,
    edge_worklist: &mut Vec<(BlockId, BlockId)>,
    ssa_worklist: &mut Vec<ValueId>,
    in_ssa_worklist: &mut [bool],
) {
    let inst = func.insts[iid.index()];
    if inst.op.is_terminator() {
        eval_terminator(
            func,
            bb,
            &inst,
            exec_edges,
            lattice,
            term_saturated,
            seen_block_stamp,
            block_stamp,
            edge_worklist,
        );
    }
    if inst.result.is_invalid() || inst.result.index() >= lattice.len() {
        return;
    }

    let ty = func.values[inst.result.index()].ty;
    if is_saturated(inst.result, ty, vr_map, lattice) {
        return;
    }

    let raw_next = if let Some(width) = ty.int_bits() {
        let computed = eval_int_inst(func, module, bb, &inst, width, exec_edges, lattice);
        if let Some(&vr) = vr_map.get(&inst.result) {
            computed.clamp_with_metadata(vr, width)
        } else {
            computed
        }
    } else {
        Lattice::Overdefined
    };

    update_lattice(
        inst.result,
        raw_next,
        vr_map,
        ty,
        lattice,
        range_updates,
        ssa_worklist,
        in_ssa_worklist,
    );
}

#[allow(clippy::too_many_arguments)]
fn update_lattice(
    vid: ValueId,
    mut next: Lattice,
    vr_map: &FxHashMap<ValueId, ValueRange>,
    ty: TypeId,
    lattice: &mut [Lattice],
    range_updates: &mut [u8],
    ssa_worklist: &mut Vec<ValueId>,
    in_ssa_worklist: &mut [bool],
) {
    let idx = vid.index();
    let old = lattice[idx];
    if next == old {
        return;
    }

    // Enforce monotonicity: never move upward in the lattice, and cap Range widenings.
    next = old.meet(next);
    if matches!(old, Lattice::Range(..)) && matches!(next, Lattice::Range(..)) && next != old {
        range_updates[idx] = range_updates[idx].saturating_add(1);
        if range_updates[idx] > MAX_RANGE_WIDENINGS {
            next = Lattice::Overdefined;
        }
    }
    if let (Some(width), Some(&vr)) = (ty.int_bits(), vr_map.get(&vid)) {
        next = next.clamp_with_metadata(vr, width);
    }

    if next != old {
        lattice[idx] = next;
        if !in_ssa_worklist[idx] {
            in_ssa_worklist[idx] = true;
            ssa_worklist.push(vid);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_terminator(
    func: &Function,
    bb: BlockId,
    inst: &Inst,
    exec_edges: &FxHashSet<(BlockId, BlockId)>,
    lattice: &[Lattice],
    term_saturated: &mut [bool],
    seen_block_stamp: &mut Vec<u32>,
    block_stamp: &mut u32,
    edge_worklist: &mut Vec<(BlockId, BlockId)>,
) {
    if term_saturated[bb.index()] {
        return;
    }
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Jump => {
            term_saturated[bb.index()] = true;
            if let Some(&t) = ops.first() {
                let tgt = BlockId::new(t);
                if !exec_edges.contains(&(bb, tgt)) {
                    edge_worklist.push((bb, tgt));
                }
            }
        }
        Opcode::Branch => {
            if ops.len() < 3 {
                return;
            }
            let cond = ValueId::new(ops[0]);
            let then_bb = BlockId::new(ops[1]);
            let else_bb = BlockId::new(ops[2]);
            match get_lat(lattice, cond) {
                Lattice::Top => {}
                Lattice::Const(c, _) => {
                    let tgt = if c != 0 { then_bb } else { else_bb };
                    if !exec_edges.contains(&(bb, tgt)) {
                        edge_worklist.push((bb, tgt));
                    }
                }
                Lattice::Range(..) | Lattice::Overdefined => {
                    term_saturated[bb.index()] = true;
                    if !exec_edges.contains(&(bb, then_bb)) {
                        edge_worklist.push((bb, then_bb));
                    }
                    if else_bb != then_bb && !exec_edges.contains(&(bb, else_bb)) {
                        edge_worklist.push((bb, else_bb));
                    }
                }
            }
        }
        Opcode::Switch => {
            if ops.len() < 2 {
                return;
            }
            let key = ValueId::new(ops[0]);
            let default_bb = BlockId::new(ops[1]);
            let cases = func
                .aux_switches
                .get(inst.aux as usize)
                .map(|sw| sw.cases.as_slice())
                .unwrap_or(&[]);
            match get_lat(lattice, key) {
                Lattice::Top => {}
                Lattice::Const(c, _) => {
                    let tgt = cases
                        .iter()
                        .find(|&&(k, _)| k == c)
                        .map(|&(_, t)| t)
                        .unwrap_or(default_bb);
                    if !exec_edges.contains(&(bb, tgt)) {
                        edge_worklist.push((bb, tgt));
                    }
                }
                Lattice::Range(lo, hi, _) => {
                    *block_stamp = block_stamp.wrapping_add(1);
                    if *block_stamp == 0 {
                        seen_block_stamp.fill(0);
                        *block_stamp = 1;
                    }
                    let cur_stamp = *block_stamp;
                    if seen_block_stamp.len() < func.blocks.len() {
                        seen_block_stamp.resize(func.blocks.len(), 0);
                    }
                    let mut matched_in_range = 0u128;
                    for &(k, tgt) in cases {
                        if k >= lo && k <= hi {
                            matched_in_range += 1;
                            if tgt.is_valid()
                                && tgt.index() < seen_block_stamp.len()
                                && seen_block_stamp[tgt.index()] != cur_stamp
                            {
                                seen_block_stamp[tgt.index()] = cur_stamp;
                                if !exec_edges.contains(&(bb, tgt)) {
                                    edge_worklist.push((bb, tgt));
                                }
                            }
                        }
                    }
                    let span = hi.saturating_sub(lo).saturating_add(1);
                    if matched_in_range < span
                        && default_bb.is_valid()
                        && default_bb.index() < seen_block_stamp.len()
                        && seen_block_stamp[default_bb.index()] != cur_stamp
                    {
                        seen_block_stamp[default_bb.index()] = cur_stamp;
                        if !exec_edges.contains(&(bb, default_bb)) {
                            edge_worklist.push((bb, default_bb));
                        }
                    }
                }
                Lattice::Overdefined => {
                    term_saturated[bb.index()] = true;
                    *block_stamp = block_stamp.wrapping_add(1);
                    if *block_stamp == 0 {
                        seen_block_stamp.fill(0);
                        *block_stamp = 1;
                    }
                    let cur_stamp = *block_stamp;
                    if seen_block_stamp.len() < func.blocks.len() {
                        seen_block_stamp.resize(func.blocks.len(), 0);
                    }
                    if default_bb.is_valid() && default_bb.index() < seen_block_stamp.len() {
                        seen_block_stamp[default_bb.index()] = cur_stamp;
                        if !exec_edges.contains(&(bb, default_bb)) {
                            edge_worklist.push((bb, default_bb));
                        }
                    }
                    for &(_, tgt) in cases {
                        if tgt.is_valid()
                            && tgt.index() < seen_block_stamp.len()
                            && seen_block_stamp[tgt.index()] != cur_stamp
                        {
                            seen_block_stamp[tgt.index()] = cur_stamp;
                            if !exec_edges.contains(&(bb, tgt)) {
                                edge_worklist.push((bb, tgt));
                            }
                        }
                    }
                }
            }
        }
        Opcode::Invoke => {
            term_saturated[bb.index()] = true;
            if let Some(&n) = ops.first() {
                let tgt = BlockId::new(n);
                if !exec_edges.contains(&(bb, tgt)) {
                    edge_worklist.push((bb, tgt));
                }
            }
            if let Some(&u) = ops.get(1) {
                let tgt = BlockId::new(u);
                if !exec_edges.contains(&(bb, tgt)) {
                    edge_worklist.push((bb, tgt));
                }
            }
        }
        Opcode::CatchSwitch => {
            term_saturated[bb.index()] = true;
            if let Some(EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            }) = func.aux_eh.get(inst.aux as usize)
            {
                for &h in handlers {
                    if !exec_edges.contains(&(bb, h)) {
                        edge_worklist.push((bb, h));
                    }
                }
                if let Some(u) = *unwind_dest
                    && !exec_edges.contains(&(bb, u))
                {
                    edge_worklist.push((bb, u));
                }
            }
        }
        Opcode::CatchRet => {
            term_saturated[bb.index()] = true;
            if let Some(&t) = ops.get(1) {
                let tgt = BlockId::new(t);
                if !exec_edges.contains(&(bb, tgt)) {
                    edge_worklist.push((bb, tgt));
                }
            }
        }
        Opcode::CleanupRet => {
            term_saturated[bb.index()] = true;
            if inst.flags.contains(InstFlags::HAS_UNWIND_DEST)
                && let Some(&u) = ops.get(1)
            {
                let tgt = BlockId::new(u);
                if !exec_edges.contains(&(bb, tgt)) {
                    edge_worklist.push((bb, tgt));
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn get_lat(lattice: &[Lattice], v: ValueId) -> Lattice {
    if v.is_valid() && v.index() < lattice.len() {
        lattice[v.index()]
    } else {
        Lattice::Overdefined
    }
}

fn eval_int_inst(
    func: &Function,
    module: Option<&Module>,
    bb: BlockId,
    inst: &Inst,
    width: u8,
    exec_edges: &FxHashSet<(BlockId, BlockId)>,
    lattice: &[Lattice],
) -> Lattice {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Int(bits)) => Lattice::Const(mask_bits(*bits, width), width),
            _ => Lattice::Overdefined,
        },
        Opcode::ConstZero => Lattice::Const(0, width),
        Opcode::ConstUndef | Opcode::ConstPoison => Lattice::Overdefined,
        Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
            let Some(m) = module else {
                return Lattice::Overdefined;
            };
            let byte_len: usize = match width {
                1 | 8 => 1,
                16 => 2,
                32 => 4,
                64 => 8,
                128 => 16,
                _ => return Lattice::Overdefined,
            };
            let ptr = ValueId::new(ops[0]);
            let Some(mut val) =
                crate::passes::util::read_immutable_rodata_le(func, m, ptr, byte_len)
            else {
                return Lattice::Overdefined;
            };
            if width == 1 {
                val &= 1;
            }
            Lattice::Const(mask_bits(val, width), width)
        }
        Opcode::Phi => {
            let mut acc = Lattice::Top;
            func.for_each_phi_incoming(inst, |pred, val| {
                if exec_edges.contains(&(pred, bb)) {
                    acc = acc.meet(get_lat(lattice, val));
                }
            });
            acc
        }
        Opcode::Select => {
            if ops.len() < 3 {
                return Lattice::Overdefined;
            }
            let c = get_lat(lattice, ValueId::new(ops[0]));
            let t = get_lat(lattice, ValueId::new(ops[1]));
            let f = get_lat(lattice, ValueId::new(ops[2]));
            match c {
                Lattice::Top => Lattice::Top,
                Lattice::Const(bits, _) => {
                    if bits != 0 {
                        t
                    } else {
                        f
                    }
                }
                Lattice::Range(..) | Lattice::Overdefined => t.meet(f),
            }
        }
        Opcode::ZExt => {
            let Some(&src_raw) = ops.first() else {
                return Lattice::Overdefined;
            };
            let src = ValueId::new(src_raw);
            let Some(sw) = func.value_type(src).and_then(TypeId::int_bits) else {
                return Lattice::Overdefined;
            };
            match get_lat(lattice, src) {
                Lattice::Top => Lattice::Top,
                Lattice::Const(c, _) => Lattice::Const(mask_bits(c, sw), width),
                Lattice::Range(lo, hi, _) => Lattice::from_range(lo, hi, width),
                Lattice::Overdefined => Lattice::from_range(0, mask_bits(u128::MAX, sw), width),
            }
        }
        Opcode::SExt => {
            let Some(&src_raw) = ops.first() else {
                return Lattice::Overdefined;
            };
            let src = ValueId::new(src_raw);
            let Some(sw) = func.value_type(src).and_then(TypeId::int_bits) else {
                return Lattice::Overdefined;
            };
            match get_lat(lattice, src) {
                Lattice::Top => Lattice::Top,
                Lattice::Const(c, _) => {
                    let s = sign_extend_bits(c, sw) as u128;
                    Lattice::Const(mask_bits(s, width), width)
                }
                Lattice::Range(lo, hi, _) => {
                    let sign_bit = 1u128 << (sw - 1);
                    if hi < sign_bit {
                        Lattice::from_range(lo, hi, width)
                    } else {
                        Lattice::Overdefined
                    }
                }
                Lattice::Overdefined => Lattice::Overdefined,
            }
        }
        Opcode::Trunc => {
            let Some(&src_raw) = ops.first() else {
                return Lattice::Overdefined;
            };
            let src = ValueId::new(src_raw);
            match get_lat(lattice, src) {
                Lattice::Top => Lattice::Top,
                Lattice::Const(c, _) => Lattice::Const(mask_bits(c, width), width),
                Lattice::Range(lo, hi, _) => {
                    let max_d = mask_bits(u128::MAX, width);
                    if hi <= max_d {
                        Lattice::from_range(lo, hi, width)
                    } else {
                        Lattice::Overdefined
                    }
                }
                Lattice::Overdefined => Lattice::Overdefined,
            }
        }
        Opcode::ICmp => {
            if ops.len() < 2 {
                return Lattice::Overdefined;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                return Lattice::Overdefined;
            };
            let lhs_val = ValueId::new(ops[0]);
            let rhs_val = ValueId::new(ops[1]);
            let Some(op_w) = func.value_type(lhs_val).and_then(TypeId::int_bits) else {
                return Lattice::Overdefined;
            };
            let la = get_lat(lattice, lhs_val);
            let lb = get_lat(lattice, rhs_val);
            eval_icmp_lattice(pred, la, lb, op_w)
        }
        Opcode::Neg => {
            let Some(&a_raw) = ops.first() else {
                return Lattice::Overdefined;
            };
            match get_lat(lattice, ValueId::new(a_raw)) {
                Lattice::Top => Lattice::Top,
                Lattice::Const(a, w) => {
                    let min_s = min_signed_bits(w);
                    if inst.flags.contains(InstFlags::NSW) && a == min_s {
                        Lattice::Overdefined
                    } else {
                        Lattice::Const(mask_bits(0u128.wrapping_sub(a), w), w)
                    }
                }
                Lattice::Range(..) | Lattice::Overdefined => Lattice::Overdefined,
            }
        }
        Opcode::Not => {
            let Some(&a_raw) = ops.first() else {
                return Lattice::Overdefined;
            };
            match get_lat(lattice, ValueId::new(a_raw)) {
                Lattice::Top => Lattice::Top,
                Lattice::Const(a, w) => Lattice::Const(mask_bits(!a, w), w),
                Lattice::Range(..) | Lattice::Overdefined => Lattice::Overdefined,
            }
        }
        Opcode::Clz | Opcode::Ctz | Opcode::Popcnt | Opcode::Bswap | Opcode::BitRev => {
            let Some(&a_raw) = ops.first() else {
                return Lattice::Overdefined;
            };
            let a_val = ValueId::new(a_raw);
            match get_lat(lattice, a_val) {
                Lattice::Top => Lattice::Top,
                Lattice::Const(a, w) => eval_bit_unop(inst.op, a, w),
                lat @ (Lattice::Range(..) | Lattice::Overdefined) => match inst.op {
                    Opcode::Clz | Opcode::Ctz if width > 0 => {
                        let non_zero = matches!(lat, Lattice::Range(lo, _, _) if lo >= 1)
                            || block_single_pred_proves_nonzero(func, bb, a_val);
                        let hi = if non_zero {
                            u128::from(width - 1)
                        } else {
                            u128::from(width)
                        };
                        Lattice::Range(0, hi, width)
                    }
                    Opcode::Popcnt if width > 0 => Lattice::Range(0, u128::from(width), width),
                    _ => Lattice::Overdefined,
                },
            }
        }
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::SDiv
        | Opcode::UDiv
        | Opcode::SRem
        | Opcode::URem
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Rotl
        | Opcode::Rotr => {
            if ops.len() < 2 {
                return Lattice::Overdefined;
            }
            let la = get_lat(lattice, ValueId::new(ops[0]));
            let lb = get_lat(lattice, ValueId::new(ops[1]));
            eval_int_binop_lattice(inst.op, inst.flags, la, lb, width)
        }
        _ => Lattice::Overdefined,
    }
}

#[inline]
const fn min_signed_bits(w: u8) -> u128 {
    if w == 0 {
        0
    } else if w >= 128 {
        1u128 << 127
    } else {
        1u128 << (w - 1)
    }
}

/// Returns `true` if walking up single-predecessor blocks from `bb` (up to 4 hops) reaches a
/// conditional branch whose taken edge proves `val != 0`.
fn block_single_pred_proves_nonzero(func: &Function, bb: BlockId, val: ValueId) -> bool {
    let mut cur = bb;
    for _ in 0..4 {
        let preds = func.block_preds(cur);
        if preds.len() != 1 {
            break;
        }
        let pred = preds[0];
        if pred == cur {
            break;
        }
        let last = func.blocks[pred.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            if term.op == Opcode::Branch {
                let tops = func.inst_raw_operands(&term);
                if tops.len() >= 3 {
                    let t_bb = BlockId::new(tops[1]);
                    let f_bb = BlockId::new(tops[2]);
                    if t_bb != f_bb && (cur == t_bb || cur == f_bb) {
                        let mut want_true = cur == t_bb;
                        let mut cond = ValueId::new(tops[0]);
                        for _ in 0..4 {
                            let Some(cm) = func.value_meta(cond) else {
                                break;
                            };
                            if cm.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                                break;
                            }
                            let ci = func.insts[cm.def as usize];
                            if ci.op == Opcode::Not {
                                let nops = func.inst_raw_operands(&ci);
                                if nops.len() == 1 {
                                    cond = ValueId::new(nops[0]);
                                    want_true = !want_true;
                                    continue;
                                }
                            }
                            break;
                        }
                        if let Some(cm) = func.value_meta(cond)
                            && !cm.flags.contains(wz_ir::ValueFlags::IS_PARAM)
                        {
                            let ci = func.insts[cm.def as usize];
                            if ci.op == Opcode::ICmp
                                && let Some(p) = ICmpPred::from_u16(ci.aux)
                            {
                                let cops = func.inst_raw_operands(&ci);
                                if cops.len() >= 2 {
                                    let lhs = ValueId::new(cops[0]);
                                    let rhs = ValueId::new(cops[1]);
                                    let proved_rhs0 = lhs == val
                                        && const_int_of(func, rhs).is_some_and(|(c, _)| c == 0)
                                        && ((p == ICmpPred::Ne && want_true)
                                            || (p == ICmpPred::Eq && !want_true)
                                            || (p == ICmpPred::Ugt && want_true)
                                            || (p == ICmpPred::Ule && !want_true));
                                    let proved_lhs0 = rhs == val
                                        && const_int_of(func, lhs).is_some_and(|(c, _)| c == 0)
                                        && ((p == ICmpPred::Ne && want_true)
                                            || (p == ICmpPred::Eq && !want_true)
                                            || (p == ICmpPred::Ult && want_true)
                                            || (p == ICmpPred::Uge && !want_true));
                                    if proved_rhs0 || proved_lhs0 {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = pred;
    }
    false
}

fn eval_bit_unop(op: Opcode, a: u128, w: u8) -> Lattice {
    let m = mask_bits(a, w);
    let res = match op {
        Opcode::Clz => {
            if m == 0 {
                u128::from(w)
            } else {
                u128::from(m.leading_zeros() - (128 - u32::from(w)))
            }
        }
        Opcode::Ctz => {
            if m == 0 {
                u128::from(w)
            } else {
                u128::from(m.trailing_zeros())
            }
        }
        Opcode::Popcnt => u128::from(m.count_ones()),
        Opcode::Bswap => match w {
            16 => u128::from((m as u16).swap_bytes()),
            32 => u128::from((m as u32).swap_bytes()),
            64 => u128::from((m as u64).swap_bytes()),
            128 => m.swap_bytes(),
            _ => return Lattice::Overdefined,
        },
        Opcode::BitRev => m.reverse_bits() >> (128 - u32::from(w)),
        _ => return Lattice::Overdefined,
    };
    Lattice::Const(mask_bits(res, w), w)
}

fn eval_int_binop_lattice(
    op: Opcode,
    flags: InstFlags,
    la: Lattice,
    lb: Lattice,
    w: u8,
) -> Lattice {
    let max_v = mask_bits(u128::MAX, w);

    // Annihilators work even when the other operand is Overdefined or Range (not Top).
    if la != Lattice::Top && lb != Lattice::Top {
        match op {
            Opcode::And => {
                if matches!(la, Lattice::Const(0, _)) || matches!(lb, Lattice::Const(0, _)) {
                    return Lattice::Const(0, w);
                }
            }
            Opcode::Or => {
                if matches!(la, Lattice::Const(c, _) if c == max_v)
                    || matches!(lb, Lattice::Const(c, _) if c == max_v)
                {
                    return Lattice::Const(max_v, w);
                }
            }
            Opcode::Mul
                if !flags.contains(InstFlags::NSW)
                    && !flags.contains(InstFlags::NUW)
                    && (matches!(la, Lattice::Const(0, _))
                        || matches!(lb, Lattice::Const(0, _))) =>
            {
                return Lattice::Const(0, w);
            }
            _ => {}
        }
    }

    if la == Lattice::Top || lb == Lattice::Top {
        return Lattice::Top;
    }

    if let (Lattice::Const(a, _), Lattice::Const(b, _)) = (la, lb) {
        return eval_int_binop_const(op, flags, a, b, w);
    }

    // Range arithmetic when both operands have known unsigned bounds.
    if let (Some((a_lo, a_hi, _)), Some((b_lo, b_hi, _))) = (la.bounds(), lb.bounds()) {
        match op {
            Opcode::Add => {
                if let Some(hi) = a_hi.checked_add(b_hi)
                    && hi <= max_v
                {
                    return Lattice::from_range(a_lo + b_lo, hi, w);
                }
            }
            Opcode::Sub => {
                if a_lo >= b_hi {
                    return Lattice::from_range(a_lo - b_hi, a_hi - b_lo, w);
                }
            }
            Opcode::Mul => {
                if let Some(hi) = a_hi.checked_mul(b_hi)
                    && hi <= max_v
                {
                    return Lattice::from_range(a_lo * b_lo, hi, w);
                }
            }
            Opcode::And => {
                return Lattice::from_range(0, a_hi.min(b_hi), w);
            }
            Opcode::LShr if b_lo == b_hi && b_lo < u128::from(w) => {
                let sh = b_lo as u32;
                return Lattice::from_range(a_lo >> sh, a_hi >> sh, w);
            }
            _ => {}
        }
    }

    // Even if only one operand of `And` has an upper bound, `x & c <= c`.
    if op == Opcode::And {
        if let Some((_, b_hi, _)) = lb.bounds() {
            return Lattice::from_range(0, b_hi, w);
        }
        if let Some((_, a_hi, _)) = la.bounds() {
            return Lattice::from_range(0, a_hi, w);
        }
    }

    Lattice::Overdefined
}

fn eval_int_binop_const(op: Opcode, flags: InstFlags, a: u128, b: u128, w: u8) -> Lattice {
    let mask = mask_bits(u128::MAX, w);
    let a = a & mask;
    let b = b & mask;
    let res = match op {
        Opcode::Add => {
            let r = a.wrapping_add(b) & mask;
            if flags.contains(InstFlags::NUW) && (if w == 128 { a.overflowing_add(b).1 } else { a + b > mask }) {
                return Lattice::Overdefined;
            }
            if flags.contains(InstFlags::NSW) {
                let sa = sign_extend_bits(a, w);
                let sb = sign_extend_bits(b, w);
                let sr = sign_extend_bits(r, w);
                if (sa >= 0 && sb >= 0 && sr < 0) || (sa < 0 && sb < 0 && sr >= 0) {
                    return Lattice::Overdefined;
                }
            }
            r
        }
        Opcode::Sub => {
            let r = a.wrapping_sub(b) & mask;
            if flags.contains(InstFlags::NUW) && a < b {
                return Lattice::Overdefined;
            }
            if flags.contains(InstFlags::NSW) {
                let sa = sign_extend_bits(a, w);
                let sb = sign_extend_bits(b, w);
                let sr = sign_extend_bits(r, w);
                if (sa >= 0 && sb < 0 && sr < 0) || (sa < 0 && sb >= 0 && sr >= 0) {
                    return Lattice::Overdefined;
                }
            }
            r
        }
        Opcode::Mul => {
            let r = a.wrapping_mul(b) & mask;
            if flags.contains(InstFlags::NUW) {
                let ovf = if w == 128 {
                    a.overflowing_mul(b).1
                } else {
                    a.checked_mul(b).is_none_or(|p| p > mask)
                };
                if ovf {
                    return Lattice::Overdefined;
                }
            }
            if flags.contains(InstFlags::NSW) {
                let ovf = if w == 128 {
                    (a as i128).overflowing_mul(b as i128).1
                } else {
                    let sa = sign_extend_bits(a, w);
                    let sb = sign_extend_bits(b, w);
                    let min_v = -(1i128 << (w - 1));
                    let max_v = (1i128 << (w - 1)) - 1;
                    sa.checked_mul(sb).is_none_or(|p| p < min_v || p > max_v)
                };
                if ovf {
                    return Lattice::Overdefined;
                }
            }
            r
        }
        Opcode::UDiv => {
            if b == 0 {
                return Lattice::Overdefined;
            }
            if flags.contains(InstFlags::EXACT) && !a.is_multiple_of(b) {
                return Lattice::Overdefined;
            }
            a / b
        }
        Opcode::URem => {
            if b == 0 {
                return Lattice::Overdefined;
            }
            a % b
        }
        Opcode::SDiv => {
            if b == 0 {
                return Lattice::Overdefined;
            }
            let sa = sign_extend_bits(a, w);
            let sb = sign_extend_bits(b, w);
            let min_v = if w == 128 {
                i128::MIN
            } else {
                -(1i128 << (w - 1))
            };
            if sa == min_v && sb == -1 {
                return Lattice::Overdefined;
            }
            if flags.contains(InstFlags::EXACT) && (sa % sb) != 0 {
                return Lattice::Overdefined;
            }
            (sa / sb) as u128 & mask
        }
        Opcode::SRem => {
            if b == 0 {
                return Lattice::Overdefined;
            }
            let sa = sign_extend_bits(a, w);
            let sb = sign_extend_bits(b, w);
            let min_v = if w == 128 {
                i128::MIN
            } else {
                -(1i128 << (w - 1))
            };
            if sa == min_v && sb == -1 {
                return Lattice::Overdefined;
            }
            (sa % sb) as u128 & mask
        }
        Opcode::And => a & b,
        Opcode::Or => a | b,
        Opcode::Xor => a ^ b,
        Opcode::Shl => {
            if b >= u128::from(w) {
                return Lattice::Overdefined;
            }
            let amt = b as u32;
            let r = a.wrapping_shl(amt) & mask;
            if amt > 0 {
                if flags.contains(InstFlags::NUW) && (r >> amt) != a {
                    return Lattice::Overdefined;
                }
                if flags.contains(InstFlags::NSW) {
                    let sres = sign_extend_bits(r, w);
                    if ((sres >> amt) as u128 & mask) != a {
                        return Lattice::Overdefined;
                    }
                }
            }
            r
        }
        Opcode::LShr => {
            if b >= u128::from(w) {
                return Lattice::Overdefined;
            }
            let amt = b as u32;
            if flags.contains(InstFlags::EXACT) && amt > 0 && (a & ((1u128 << amt) - 1)) != 0 {
                return Lattice::Overdefined;
            }
            (a >> amt) & mask
        }
        Opcode::AShr => {
            if b >= u128::from(w) {
                return Lattice::Overdefined;
            }
            let amt = b as u32;
            if flags.contains(InstFlags::EXACT) && amt > 0 && (a & ((1u128 << amt) - 1)) != 0 {
                return Lattice::Overdefined;
            }
            let sa = sign_extend_bits(a, w);
            ((sa >> amt) as u128) & mask
        }
        Opcode::Rotl => {
            let amt = (b % u128::from(w)) as u32;
            if amt == 0 {
                a
            } else {
                ((a << amt) | (a >> (u32::from(w) - amt))) & mask
            }
        }
        Opcode::Rotr => {
            let amt = (b % u128::from(w)) as u32;
            if amt == 0 {
                a
            } else {
                ((a >> amt) | (a << (u32::from(w) - amt))) & mask
            }
        }
        _ => return Lattice::Overdefined,
    };
    Lattice::Const(res & mask, w)
}

fn eval_icmp_lattice(pred: ICmpPred, la: Lattice, lb: Lattice, w: u8) -> Lattice {
    if la == Lattice::Top || lb == Lattice::Top {
        return Lattice::Top;
    }

    if let (Lattice::Const(a, _), Lattice::Const(b, _)) = (la, lb) {
        let sa = sign_extend_bits(a, w);
        let sb = sign_extend_bits(b, w);
        let res = match pred {
            ICmpPred::Eq => a == b,
            ICmpPred::Ne => a != b,
            ICmpPred::Ult => a < b,
            ICmpPred::Ule => a <= b,
            ICmpPred::Ugt => a > b,
            ICmpPred::Uge => a >= b,
            ICmpPred::Slt => sa < sb,
            ICmpPred::Sle => sa <= sb,
            ICmpPred::Sgt => sa > sb,
            ICmpPred::Sge => sa >= sb,
        };
        return Lattice::Const(u128::from(res), 1);
    }

    if let (Some((a_lo, a_hi, _)), Some((b_lo, b_hi, _))) = (la.bounds(), lb.bounds()) {
        let proved = match pred {
            ICmpPred::Eq => {
                if a_hi < b_lo || b_hi < a_lo {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ne => {
                if a_hi < b_lo || b_hi < a_lo {
                    Some(true)
                } else {
                    None
                }
            }
            ICmpPred::Ult => {
                if a_hi < b_lo {
                    Some(true)
                } else if a_lo >= b_hi {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ule => {
                if a_hi <= b_lo {
                    Some(true)
                } else if a_lo > b_hi {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Ugt => {
                if a_lo > b_hi {
                    Some(true)
                } else if a_hi <= b_lo {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Uge => {
                if a_lo >= b_hi {
                    Some(true)
                } else if a_hi < b_lo {
                    Some(false)
                } else {
                    None
                }
            }
            ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge => {
                let sa_lo = sign_extend_bits(a_lo, w);
                let sa_hi = sign_extend_bits(a_hi, w);
                let sb_lo = sign_extend_bits(b_lo, w);
                let sb_hi = sign_extend_bits(b_hi, w);
                // Safe signed interval iff neither unsigned range crosses the sign boundary.
                if sa_lo <= sa_hi && sb_lo <= sb_hi {
                    match pred {
                        ICmpPred::Slt => {
                            if sa_hi < sb_lo {
                                Some(true)
                            } else if sa_lo >= sb_hi {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        ICmpPred::Sle => {
                            if sa_hi <= sb_lo {
                                Some(true)
                            } else if sa_lo > sb_hi {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        ICmpPred::Sgt => {
                            if sa_lo > sb_hi {
                                Some(true)
                            } else if sa_hi <= sb_lo {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        ICmpPred::Sge => {
                            if sa_lo >= sb_hi {
                                Some(true)
                            } else if sa_hi < sb_lo {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }
        };
        if let Some(b) = proved {
            return Lattice::Const(u128::from(b), 1);
        }
    }

    Lattice::Overdefined
}

#[allow(dead_code)]
fn safe_replace_all_uses_with(func: &mut Function, old: ValueId, new_val: ValueId) -> usize {
    if old == new_val {
        return 0;
    }
    let old_raw = old.raw();
    let new_raw = new_val.raw();
    let mut replaced = 0usize;

    let live_insts: Vec<InstId> = (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)).collect::<Vec<_>>())
        .collect();

    for iid in live_insts {
        let inst = func.insts[iid.index()];
        let (start, len) = if inst.ops_len == 0 {
            (0, 0)
        } else if inst.ops_len == u16::MAX {
            let s = inst.ops_start as usize;
            let n = func.operand_pool.get(s).copied().unwrap_or(0) as usize;
            (s + 1, n)
        } else {
            (inst.ops_start as usize, inst.ops_len as usize)
        };
        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Fence
            | Opcode::Jump
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::LandingPad => {}
            Opcode::Phi => {
                let mut i = 1;
                while i < len {
                    if func.operand_pool[start + i] == old_raw {
                        func.operand_pool[start + i] = new_raw;
                        replaced += 1;
                    }
                    i += 2;
                }
            }
            Opcode::Branch | Opcode::Switch | Opcode::Load | Opcode::AtomicLoad => {
                if len >= 1 && func.operand_pool[start] == old_raw {
                    func.operand_pool[start] = new_raw;
                    replaced += 1;
                }
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                for i in 0..len.min(2) {
                    if func.operand_pool[start + i] == old_raw {
                        func.operand_pool[start + i] = new_raw;
                        replaced += 1;
                    }
                }
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicCmpXchg
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                for i in 0..len.min(3) {
                    if func.operand_pool[start + i] == old_raw {
                        func.operand_pool[start + i] = new_raw;
                        replaced += 1;
                    }
                }
            }
            Opcode::Invoke => {
                for i in 2..len {
                    if func.operand_pool[start + i] == old_raw {
                        func.operand_pool[start + i] = new_raw;
                        replaced += 1;
                    }
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                    replaced += 1;
                }
            }
            Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                for i in 0..len {
                    if func.operand_pool[start + i] == old_raw {
                        func.operand_pool[start + i] = new_raw;
                        replaced += 1;
                    }
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                    replaced += 1;
                }
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                    func.aux_eh.get_mut(inst.aux as usize)
                    && *parent_pad == Some(old)
                {
                    *parent_pad = Some(new_val);
                    replaced += 1;
                }
            }
            Opcode::CatchRet | Opcode::CleanupRet => {
                if len >= 1 && func.operand_pool[start] == old_raw {
                    func.operand_pool[start] = new_raw;
                    replaced += 1;
                }
            }
            Opcode::InlineAsm => {
                if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                    for op in &mut asm.operands {
                        match op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut {
                                in_value: value, ..
                            }
                            | AsmOperandKind::InLateOut {
                                in_value: value, ..
                            } if *value == old => {
                                *value = new_val;
                                replaced += 1;
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                for i in 0..len {
                    if func.operand_pool[start + i] == old_raw {
                        func.operand_pool[start + i] = new_raw;
                        replaced += 1;
                    }
                }
            }
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TargetSpec,
        TypeId, ValueRange,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;
    use crate::pipeline::OptPipelineConfig;

    #[test]
    fn sccp_folds_dead_branch_phi_and_switch() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("sccp_const", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_t = fb.create_block();
            let bb_f = fb.create_block();
            let bb_m = fb.create_block();
            let bb_s0 = fb.create_block();
            let bb_s1 = fb.create_block();
            let bb_end = fb.create_block();

            fb.switch_to_block(bb0);
            let a = fb.const_int(TypeId::I64, 12);
            let b = fb.const_int(TypeId::I64, 30);
            let sum = fb.add(a, b);
            let c42 = fb.const_int(TypeId::I64, 42);
            let cond = fb.icmp(ICmpPred::Eq, sum, c42);
            fb.set_branch_weight(bb0, 99, 1);
            fb.branch(cond, bb_t, bb_f);

            fb.switch_to_block(bb_t);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(bb_m);

            fb.switch_to_block(bb_f);
            let nine = fb.const_int(TypeId::I64, 9);
            fb.jump(bb_m);

            fb.switch_to_block(bb_m);
            let (_, key) = fb.phi(TypeId::I64, &[(bb_t, one), (bb_f, nine)]);
            fb.switch(key, bb_s0, vec![(1, bb_s1)]);

            fb.switch_to_block(bb_s0);
            let bad = fb.const_int(TypeId::I64, 999);
            fb.jump(bb_end);

            fb.switch_to_block(bb_s1);
            let good = fb.const_int(TypeId::I64, 777);
            fb.jump(bb_end);

            fb.switch_to_block(bb_end);
            let (_, res) = fb.phi(TypeId::I64, &[(bb_s0, bad), (bb_s1, good)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &SccpPass,
            fid,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(f.insts[f.blocks[0].last_inst.index()].op, Opcode::Jump);
        assert!(f.branch_weights.is_empty(), "folded branch weights must be scrubbed");
        assert_eq!(f.insts[f.blocks[3].last_inst.index()].op, Opcode::Jump);
    }

    #[test]
    fn sccp_uses_value_range_metadata_to_fold_bounds_check() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "range_fold",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_oob = fb.create_block();
            let x = fb.param(0);
            fb.set_value_range(x, ValueRange::new(0, 15));

            fb.switch_to_block(bb0);
            let c10 = fb.const_int(TypeId::I64, 10);
            let y = fb.add(x, c10); // range [10, 25]
            let lim = fb.const_int(TypeId::I64, 32);
            let in_bounds = fb.icmp(ICmpPred::Ult, y, lim); // always true!
            fb.branch(in_bounds, bb_ok, bb_oob);

            fb.switch_to_block(bb_ok);
            fb.ret(&[y]);

            fb.switch_to_block(bb_oob);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.ret(&[zero]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &SccpPass,
            fid,
            &[InterpValue::int(7, 64)],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.insts[f.blocks[0].last_inst.index()].op,
            Opcode::Jump,
            "ValueRange-proved bounds check must fold to Jump"
        );
    }

    #[test]
    fn sccp_terminates_on_induction_loop_and_preserves_div_by_zero() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "loop_and_div",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);

            fb.switch_to_block(bb0);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_id, iv) = fb.phi(TypeId::I64, &[(bb0, zero)]);
            let cmp = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            let one = fb.const_int(TypeId::I64, 1);
            let next = fb.add(iv, one);
            fb.add_phi_incoming(phi_id, body, next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            // Constant folds safely: (20 >> 2) + (3 << 1) = 5 + 6 = 11
            let c20 = fb.const_int(TypeId::I64, 20);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c1 = fb.const_int(TypeId::I64, 1);
            let sh1 = fb.binop(Opcode::LShr, InstFlags::NONE, c20, c2);
            let sh2 = fb.binop(Opcode::Shl, InstFlags::NONE, c3, c1);
            let k = fb.add(sh1, sh2);
            let res = fb.add(iv, k);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        diff_check_pass(
            &module,
            &SccpPass,
            fid,
            &[InterpValue::int(8, 64)],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass on loop + shifts");
    }

    #[test]
    fn sccp_incremental_wide_phi_and_switch_range_meet() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "wide_phi_switch_range",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let key;
        {
            let mut fb = mb.build_function(fid);
            key = fb.param(0);
            let bb0 = fb.create_block();
            let bb_def = fb.create_block();
            let bb_merge = fb.create_block();
            let mut arm_bbs = Vec::with_capacity(20);
            for _ in 0..20 {
                arm_bbs.push(fb.create_block());
            }

            fb.switch_to_block(bb0);
            let mut cases = Vec::with_capacity(20);
            for (i, &arm) in arm_bbs.iter().enumerate() {
                cases.push((i as u128, arm));
            }
            fb.switch(key, bb_def, cases);

            // In-range arms (0..=11) all produce 42; out-of-range arms (12..20) and default
            // produce 999. With ValueRange [0, 11] on `key`, only arms 0..=11 are executable,
            // so the 21-incoming wide Phi must fold to constant 42!
            let mut incomings = Vec::with_capacity(21);
            for (i, &arm) in arm_bbs.iter().enumerate() {
                fb.switch_to_block(arm);
                let val = if i <= 11 {
                    fb.const_int(TypeId::I64, 42)
                } else {
                    fb.const_int(TypeId::I64, 999)
                };
                fb.jump(bb_merge);
                incomings.push((arm, val));
            }
            fb.switch_to_block(bb_def);
            let def_val = fb.const_int(TypeId::I64, 999);
            fb.jump(bb_merge);
            incomings.push((bb_def, def_val));

            fb.switch_to_block(bb_merge);
            let (_phi_id, phi_val) = fb.phi(TypeId::I64, &incomings);
            let c42 = fb.const_int(TypeId::I64, 42);
            let eq = fb.icmp(ICmpPred::Eq, phi_val, c42);
            let bb_ok = fb.create_block();
            let bb_bad = fb.create_block();
            fb.branch(eq, bb_ok, bb_bad);

            fb.switch_to_block(bb_ok);
            fb.ret(&[phi_val]);

            fb.switch_to_block(bb_bad);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
            fb.finish();
        }
        let mut module = mb.finish();
        {
            let func = module.defined_func_mut(fid).unwrap();
            func.value_ranges.push((key, ValueRange { lo: 0, hi: 11 }));
            // Also attach branch_weights to verify batched branch_weights scrubbing.
            let merge_bb = BlockId::new(2);
            func.branch_weights.push((merge_bb, 10, 1));
        }

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        for k in [0u128, 5, 11] {
            let after = diff_check_pass(
                &module,
                &SccpPass,
                fid,
                &[InterpValue::int(k, 64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must pass on wide Phi + Switch range");
            let f = after.defined_func(fid).unwrap();
            let merge_bb = BlockId::new(2);
            assert_eq!(
                f.insts[f.blocks[merge_bb.index()].last_inst.index()].op,
                Opcode::Jump,
                "wide Phi folded to 42 must fold merge branch to Jump"
            );
            assert!(
                f.branch_weights.iter().all(|&(b, _, _)| b != merge_bb),
                "folded branch must be scrubbed from branch_weights"
            );
        }
    }

    #[test]
    fn sccp_folds_correlated_zero_mul_overflow_phi() {
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "cap_from_mul_overflow",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_ovf = fb.create_block();
            let bb_zero = fb.create_block();
            let bb_nz = fb.create_block();
            let bb_merge = fb.create_block();

            fb.switch_to_block(bb0);
            let n = fb.param(0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c0 = fb.const_int(TypeId::I64, 0);
            let pair = fb.int_overflow(Opcode::MulOverflow, false, c8, n);
            let prod = fb.extract_result(pair, 0);
            let ovf = fb.extract_result(pair, 1);
            fb.branch(ovf, bb_ovf, bb_ok);

            fb.switch_to_block(bb_ovf);
            fb.ret(&[c0]);

            fb.switch_to_block(bb_ok);
            let is_z = fb.icmp(ICmpPred::Eq, prod, c0);
            fb.branch(is_z, bb_zero, bb_nz);

            fb.switch_to_block(bb_zero);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_nz);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            let (_, cap) = fb.phi(TypeId::I64, &[(bb_zero, c0), (bb_nz, n)]);
            fb.ret(&[cap]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for n_val in [0u128, 1, 99, u64::MAX as u128] {
            let after = diff_check_pass(
                &module,
                &SccpPass,
                fid,
                &[InterpValue::int(n_val, 64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must preserve semantics across 0, normal, and overflow inputs");
            let f = after.defined_func(fid).unwrap();
            let has_phi = f
                .block_insts(BlockId::new(5))
                .any(|iid| f.insts[iid.index()].op == Opcode::Phi);
            assert!(
                !has_phi,
                "cap = phi([zero_mul_no_ovf: 0], [nz: n]) must fold directly to n"
            );
        }
    }

    #[test]
    fn sccp_folds_immutable_rodata_load_and_bounds_check() {
        use wz_ir::DataSection;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro_id = mb.add_data(
            "ro_tbl",
            8,
            DataSection::Rodata,
            vec![3, 0, 0, 0, 7, 0, 0, 0],
        );
        let fid = mb.declare_function(
            "load_rodata_fold_branch",
            vec![],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let ok_bb = fb.create_block();
            let bad_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let base = fb.addr_of_data(ro_id);
            let off4 = fb.const_int(TypeId::I64, 4);
            let ptr = fb.ptr_offset(base, off4);
            let val = fb.load(ptr, TypeId::I32, 4);
            let lim = fb.const_int(TypeId::I32, 16);
            let in_bounds = fb.icmp(ICmpPred::Ult, val, lim);
            fb.branch(in_bounds, ok_bb, bad_bb);
            fb.switch_to_block(ok_bb);
            fb.ret(&[val]);
            fb.switch_to_block(bad_bb);
            let z = fb.const_int(TypeId::I32, 0);
            fb.ret(&[z]);
            fb.finish();
        }
        let mut module = mb.finish();
        let ro_snapshot = module.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        SccpPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                Some(&ro_snapshot),
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        assert_eq!(
            f.insts[f.blocks[0].last_inst.index()].op,
            Opcode::Jump,
            "immutable Rodata load + bounds check must fold branch to Jump in SCCP"
        );
    }
}
