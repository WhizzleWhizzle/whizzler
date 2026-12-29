//! The input contract implemented by each backend (`MachineFunc`, spec 05 §1.4).

use crate::env::MachineEnv;
use crate::error::RegallocError;
use crate::types::{Block, Constraint, Inst, InstRange, Operand, RegClass, RematKind, VReg};

/// A machine function in CFG-SSA form, as seen by the register allocator.
///
/// # Preconditions (checked by [`crate::allocate`])
/// - Blocks are numbered in reverse post-order; block 0 is the entry and has no
///   predecessors or phis; every other block has a predecessor with a smaller index.
/// - Instructions are numbered densely in block order: `block_insts(b)` are contiguous,
///   non-empty, and `block_insts(b + 1).start == block_insts(b).end`.
/// - Critical edges are split: if a block has more than one successor, each successor
///   has exactly one predecessor.
/// - The last instruction of every block is its terminator. A single-successor
///   terminator has no operands at all (a plain jump: edge moves are inserted right
///   before it). Only multi-successor terminators (`succs.len() > 1`, e.g. `asm goto`)
///   may carry `Def` / `EarlyClobber` / `Tied` outputs; their post-definition copies
///   and spills are materialized on each successor's `EdgeIn`.
/// - SSA: every `VReg` is defined exactly once (by an instruction operand or a phi) and
///   every use is dominated by its definition (in particular the entry has no live-ins).
/// - `Tied(k)` appears only on `Def` operands and `k` indexes a `Use` operand of the same
///   instruction; `Fixed(p)` names an allocatable register of the vreg's class.
pub trait MachineFunc {
    /// Number of blocks.
    fn num_blocks(&self) -> usize;
    /// Number of instructions (all blocks).
    fn num_insts(&self) -> usize;
    /// Number of virtual registers; every `VReg` index is `< num_vregs()`.
    fn num_vregs(&self) -> usize;
    /// The contiguous instruction range of `block`.
    fn block_insts(&self, block: Block) -> InstRange;
    /// Successors of `block`.
    fn succs(&self, block: Block) -> &[Block];
    /// Predecessors of `block`. The position of a predecessor in this slice is its
    /// `pred_index` for [`MachineFunc::phi_inputs`].
    fn preds(&self, block: Block) -> &[Block];
    /// Phi destinations defined at the head of `block`.
    fn phis(&self, block: Block) -> &[VReg];
    /// Incoming phi values along the edge from `preds(block)[pred_index]`; parallel to
    /// `phis(block)` (same length, same order).
    fn phi_inputs(&self, block: Block, pred_index: usize) -> &[VReg];
    /// Operands of `inst`.
    fn operands(&self, inst: Inst) -> &[Operand];
    /// Returns `true` if `inst` is a call (used for call-crossing heuristics).
    fn is_call(&self, inst: Inst) -> bool;
    /// If `inst` is a register-to-register copy `dst <- src`, returns `(dst, src)`
    /// (a coalescing hint only; the instruction is still allocated normally).
    fn is_move(&self, inst: Inst) -> Option<(VReg, VReg)>;
    /// If `inst` is a zero-extending copy `dst <- zext(src)` where sharing a physical
    /// register avoids a cross-register move (e.g. `mov r32, r32` in-place), returns
    /// `(dst, src)` as a lower-priority coalescing/affinity hint.
    fn is_zext_move(&self, inst: Inst) -> Option<(VReg, VReg)> {
        let _ = inst;
        None
    }
    /// Loop nesting depth of `block` (0 = not in a loop).
    fn loop_depth(&self, block: Block) -> u32;
    /// Returns `true` if `block` is expected to run rarely or never.
    fn is_cold(&self, block: Block) -> bool {
        let _ = block;
        false
    }
    /// Returns `true` if a value may be stored to its spill slot in several rarely run places
    /// instead of once at its definition, trading code size for fewer executed stores.
    fn may_sink_spills(&self) -> bool {
        false
    }
    /// Register class of `vreg`.
    fn vreg_class(&self, vreg: VReg) -> RegClass;
    /// How `vreg` can be rematerialized, if at all.
    fn remat(&self, vreg: VReg) -> Option<RematKind> {
        let _ = vreg;
        None
    }
    /// Returns `true` if `vreg` is cheaply recomputable post-allocation (e.g. an x86-64
    /// index-shift `lea`), lowering its spill weight relative to general loop values.
    fn is_cheap_recompute(&self, vreg: VReg) -> bool {
        let _ = vreg;
        false
    }
}

/// Checks the [`MachineFunc`] preconditions that are cheap to check structurally.
/// (Dominance of uses is checked by liveness: the entry block must have no live-ins.)
pub(crate) fn validate<F: MachineFunc>(f: &F, env: &MachineEnv) -> Result<(), RegallocError> {
    let nb = f.num_blocks();
    let nv = f.num_vregs();
    if nb == 0 {
        return Err(RegallocError::input(None, None, "function has no blocks"));
    }
    if f.num_insts() >= (u32::MAX / 4) as usize || nv >= u32::MAX as usize - 1 {
        return Err(RegallocError::input(None, None, "function too large"));
    }
    let mut next = 0u32;
    let mut defined = vec![false; nv];
    let mut define = |v: VReg, b: Block, i: Option<Inst>| -> Result<(), RegallocError> {
        if v.index() >= nv {
            return Err(RegallocError::input(Some(b), i, format!("{v} out of range")));
        }
        if std::mem::replace(&mut defined[v.index()], true) {
            return Err(RegallocError::input(Some(b), i, format!("{v} defined more than once")));
        }
        Ok(())
    };
    for bi in 0..nb {
        let b = Block(bi as u32);
        let r = f.block_insts(b);
        if r.start.0 != next || r.is_empty() {
            return Err(RegallocError::input(Some(b), None, "block instructions must be contiguous and non-empty"));
        }
        next = r.end.0;
        let preds = f.preds(b);
        let succs = f.succs(b);
        if bi == 0 {
            if !preds.is_empty() || !f.phis(b).is_empty() {
                return Err(RegallocError::input(Some(b), None, "entry block must have no predecessors or phis"));
            }
        } else if !preds.iter().any(|p| p.0 < b.0) {
            return Err(RegallocError::input(Some(b), None, "blocks must be in RPO (no earlier predecessor)"));
        }
        for &s in succs {
            if s.index() >= nb {
                return Err(RegallocError::input(Some(b), None, "successor out of range"));
            }
            let sp = f.preds(s);
            if sp.iter().filter(|&&p| p == b).count() != 1 {
                return Err(RegallocError::input(Some(b), None, "succ/pred lists inconsistent (or duplicate edge)"));
            }
            if succs.len() > 1 && sp.len() != 1 {
                return Err(RegallocError::input(Some(b), None, "critical edge not split"));
            }
        }
        for &p in preds {
            if p.index() >= nb || f.succs(p).iter().filter(|&&s| s == b).count() != 1 {
                return Err(RegallocError::input(Some(b), None, "pred/succ lists inconsistent"));
            }
        }
        let phis = f.phis(b);
        for &v in phis {
            define(v, b, None)?;
        }
        for k in 0..preds.len() {
            let ins = f.phi_inputs(b, k);
            if ins.len() != phis.len() {
                return Err(RegallocError::input(Some(b), None, "phi_inputs length mismatch"));
            }
            for (&d, &u) in phis.iter().zip(ins) {
                if u.index() >= nv || f.vreg_class(u) != f.vreg_class(d) {
                    return Err(RegallocError::input(Some(b), None, format!("bad phi input {u} for {d}")));
                }
            }
        }
        for inst in r.iter() {
            let ops = f.operands(inst);
            let is_term = inst == r.last();
            if ops.len() > u16::MAX as usize {
                return Err(RegallocError::input(Some(b), Some(inst), "too many operands"));
            }
            for (k, op) in ops.iter().enumerate() {
                let (v, c) = match *op {
                    Operand::CallClobberSet(_) => {
                        if is_term && succs.len() == 1 {
                            return Err(RegallocError::input(Some(b), Some(inst), "single-successor terminator must have no operands"));
                        }
                        continue;
                    }
                    Operand::Use(v, c) | Operand::Def(v, c) | Operand::EarlyClobber(v, c) => (v, c),
                };
                if v.index() >= nv {
                    return Err(RegallocError::input(Some(b), Some(inst), format!("{v} out of range")));
                }
                if is_term && (succs.len() == 1 || (op.is_def() && succs.len() <= 1)) {
                    return Err(RegallocError::input(
                        Some(b),
                        Some(inst),
                        "single-successor terminator must have no operands, and only multi-successor terminators may define values",
                    ));
                }
                let class = f.vreg_class(v);
                match c {
                    Constraint::AnyReg => {}
                    Constraint::Fixed(p) => {
                        if !env.allocatable(class).contains(p) {
                            return Err(RegallocError::input(
                                Some(b),
                                Some(inst),
                                format!("Fixed({p}) is not an allocatable {class:?} register"),
                            ));
                        }
                    }
                    Constraint::Tied(t) => {
                        let ok = matches!(op, Operand::Def(..))
                            && t != k
                            && matches!(ops.get(t), Some(Operand::Use(u, _)) if f.vreg_class(*u) == class);
                        if !ok {
                            return Err(RegallocError::input(Some(b), Some(inst), "Tied(k) must be on a Def and name a Use of the same class"));
                        }
                        let dup = ops
                            .iter()
                            .enumerate()
                            .any(|(j, o)| j != k && matches!(o, Operand::Def(_, Constraint::Tied(t2)) if *t2 == t));
                        if dup {
                            return Err(RegallocError::input(Some(b), Some(inst), "two defs tied to the same use"));
                        }
                    }
                }
                if op.is_def() {
                    define(v, b, Some(inst))?;
                }
            }
            // A vreg may not be both used and defined by one instruction (SSA).
            for op in ops.iter().filter(|o| o.is_def()) {
                let d = op.vreg();
                if ops.iter().any(|o| o.is_use() && o.vreg() == d) {
                    return Err(RegallocError::input(Some(b), Some(inst), "vreg used and defined by the same instruction"));
                }
            }
            if let Some((d, s)) = f.is_move(inst)
                && (d.index() >= nv || s.index() >= nv || f.vreg_class(d) != f.vreg_class(s))
            {
                return Err(RegallocError::input(Some(b), Some(inst), "is_move classes differ"));
            }
        }
    }
    if next as usize != f.num_insts() {
        return Err(RegallocError::input(None, None, "num_insts does not match block ranges"));
    }
    Ok(())
}
