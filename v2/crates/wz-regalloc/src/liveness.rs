//! Block-level liveness via backward bitset dataflow (spec 05 §3.1 step 1).
//!
//! Iterates to a fixed point, so it is correct for arbitrary (including irreducible)
//! control flow.

use crate::func::MachineFunc;
use crate::types::{Block, Operand, VReg};

/// A dense bitset over vreg indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    pub fn new(n: usize) -> Self {
        Self {
            words: vec![0; n.div_ceil(64)],
        }
    }

    pub fn insert(&mut self, i: usize) {
        self.words[i >> 6] |= 1 << (i & 63);
    }

    pub fn remove(&mut self, i: usize) {
        self.words[i >> 6] &= !(1 << (i & 63));
    }

    pub fn contains(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 == 1
    }

    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    pub fn union_with(&mut self, other: &BitSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a |= *b;
        }
    }

    pub fn copy_from(&mut self, other: &BitSet) {
        self.words.copy_from_slice(&other.words);
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut w = w;
            core::iter::from_fn(move || {
                if w == 0 {
                    None
                } else {
                    let b = w.trailing_zeros() as usize;
                    w &= w - 1;
                    Some(wi * 64 + b)
                }
            })
        })
    }
}

/// Liveness sets per block.
#[derive(Clone, Debug)]
pub(crate) struct Liveness {
    /// Values live on entry to the block, *excluding* the block's own phi destinations.
    pub live_in: Vec<BitSet>,
    /// Values live at the block head *after* its phis (`live_in` plus live phi dests).
    pub live_head: Vec<BitSet>,
    /// Values live on exit (including phi inputs consumed on outgoing edges).
    pub live_out: Vec<BitSet>,
}

/// Computes liveness for `f`.
pub(crate) fn compute<F: MachineFunc>(f: &F) -> Liveness {
    let nb = f.num_blocks();
    let nv = f.num_vregs();
    // Upward-exposed uses and defs of the instruction bodies (phis excluded).
    let mut uses = Vec::with_capacity(nb);
    let mut defs = Vec::with_capacity(nb);
    let mut phi_out = vec![BitSet::new(nv); nb];
    for bi in 0..nb {
        let b = Block(bi as u32);
        let mut u = BitSet::new(nv);
        let mut d = BitSet::new(nv);
        for inst in f.block_insts(b).iter().rev() {
            for op in f.operands(inst) {
                if let Operand::Def(v, _) | Operand::EarlyClobber(v, _) = *op {
                    d.insert(v.index());
                    u.remove(v.index());
                }
            }
            for op in f.operands(inst) {
                if let Operand::Use(v, _) = *op {
                    u.insert(v.index());
                }
            }
        }
        uses.push(u);
        defs.push(d);
        for (k, &p) in f.preds(b).iter().enumerate() {
            for &v in f.phi_inputs(b, k) {
                phi_out[p.index()].insert(v.index());
            }
        }
    }
    let mut live_in = vec![BitSet::new(nv); nb];
    let mut live_head = vec![BitSet::new(nv); nb];
    let mut live_out = vec![BitSet::new(nv); nb];
    let mut scratch_out = BitSet::new(nv);
    let mut scratch_head = BitSet::new(nv);
    let mut scratch_in = BitSet::new(nv);
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..nb).rev() {
            let b = Block(bi as u32);
            scratch_out.copy_from(&phi_out[bi]);
            for &s in f.succs(b) {
                scratch_out.union_with(&live_in[s.index()]);
            }
            scratch_head.copy_from(&scratch_out);
            for (h, d) in scratch_head.words.iter_mut().zip(&defs[bi].words) {
                *h &= !*d;
            }
            scratch_head.union_with(&uses[bi]);
            scratch_in.copy_from(&scratch_head);
            for &v in f.phis(b) {
                scratch_in.remove(v.index());
            }
            if scratch_in != live_in[bi]
                || scratch_out != live_out[bi]
                || scratch_head != live_head[bi]
            {
                changed = true;
                live_in[bi].copy_from(&scratch_in);
                live_out[bi].copy_from(&scratch_out);
                live_head[bi].copy_from(&scratch_head);
            }
        }
    }
    Liveness {
        live_in,
        live_head,
        live_out,
    }
}

impl Liveness {
    /// Live-in vregs of `b` (excluding its phis), ascending.
    pub fn live_in_vregs(&self, b: Block) -> impl Iterator<Item = VReg> + '_ {
        self.live_in[b.index()].iter().map(|i| VReg(i as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TFunc;
    use crate::types::Constraint::AnyReg;
    use crate::types::Operand::{Def, Use};
    use crate::types::RegClass::Gpr64;

    fn set(l: &BitSet) -> Vec<usize> {
        l.iter().collect()
    }

    #[test]
    fn straight_line_and_loop() {
        // b0: v0 = ; jump b1
        // b1: v1 = phi(v0 from b0, v2 from b2); use v1 ; br b2/b3
        // b2: v2 = def(v1); jump b1
        // b3: use v0; ret
        let mut f = TFunc::new();
        let v0 = f.vreg(Gpr64);
        let v1 = f.vreg(Gpr64);
        let v2 = f.vreg(Gpr64);
        let b0 = f.block(0);
        let b1 = f.block(1);
        let b2 = f.block(1);
        let b3 = f.block(0);
        f.inst(b0, vec![Def(v0, AnyReg)]);
        f.inst(b0, vec![]);
        f.inst(b1, vec![Use(v1, AnyReg)]);
        f.inst(b1, vec![Use(v1, AnyReg)]);
        f.inst(b2, vec![Use(v1, AnyReg), Def(v2, AnyReg)]);
        f.inst(b2, vec![]);
        f.inst(b3, vec![Use(v0, AnyReg)]);
        f.edge(b0, b1);
        f.edge(b1, b2);
        f.edge(b1, b3);
        f.edge(b2, b1);
        f.phi(b1, v1, &[v0, v2]);
        let f = f.finish();
        let l = compute(&f);
        assert!(l.live_in[0].is_empty());
        assert_eq!(set(&l.live_in[1]), vec![0]);
        assert_eq!(set(&l.live_head[1]), vec![0, 1]);
        assert_eq!(set(&l.live_out[0]), vec![0]);
        assert_eq!(set(&l.live_out[2]), vec![0, 2]);
        assert_eq!(set(&l.live_in[2]), vec![0, 1]);
        assert_eq!(set(&l.live_in[3]), vec![0]);
    }

    #[test]
    fn irreducible_cfg_reaches_fixed_point() {
        // b0 -> b1, b0 -> b2 (via split blocks), b1 <-> b2 cycle with two entries.
        // b0: def v0, v1 ; br s1/s2
        // s1 -> b1 ; s2 -> b2
        // b1: use v0 ; br t12 / exit_1   (b1 -> b2 through t12)
        // b2: use v1 ; jump b1 (b2 -> b1)
        let mut f = TFunc::new();
        let v0 = f.vreg(Gpr64);
        let v1 = f.vreg(Gpr64);
        let b0 = f.block(0);
        let s1 = f.block(0);
        let s2 = f.block(0);
        let b1 = f.block(1);
        let t12 = f.block(1);
        let b2 = f.block(1);
        let ex = f.block(0);
        f.inst(b0, vec![Def(v0, AnyReg)]);
        f.inst(b0, vec![Def(v1, AnyReg)]);
        f.inst(b0, vec![Use(v0, AnyReg)]);
        f.inst(s1, vec![]);
        f.inst(s2, vec![]);
        f.inst(b1, vec![Use(v0, AnyReg)]);
        f.inst(t12, vec![]);
        f.inst(b2, vec![Use(v1, AnyReg)]);
        f.inst(b2, vec![]);
        f.inst(ex, vec![]);
        f.edge(b0, s1);
        f.edge(b0, s2);
        f.edge(s1, b1);
        f.edge(s2, b2);
        f.edge(b1, t12);
        f.edge(b1, ex);
        f.edge(t12, b2);
        f.edge(b2, b1);
        let f = f.finish();
        let l = compute(&f);
        // Both v0 and v1 are live around the irreducible cycle.
        for b in [b1, t12, b2] {
            assert_eq!(set(&l.live_in[b.index()]), vec![0, 1], "block {b:?}");
        }
        assert!(l.live_in[ex.index()].is_empty());
        assert!(l.live_in[0].is_empty());
    }
}
