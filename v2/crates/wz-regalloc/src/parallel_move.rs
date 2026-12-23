//! Parallel-move sequentialization with cycle breaking (spec 05 §3.4).
//!
//! A parallel move set `{src_k -> dst_k}` reads every source before writing any
//! destination. It is lowered to a sequence of `Move` / `Spill` / `Reload` / `Remat`
//! edits:
//! 1. self-moves are dropped;
//! 2. any move whose destination is not read by another pending move is emitted;
//! 3. when only cycles remain, one blocked source is saved into a free register of its
//!    class (a target scratch register or any register free at this point) or, if none
//!    exists, into a per-function emergency spill slot, and readers are redirected;
//! 4. memory-to-memory moves go through a free register, or — when every register is
//!    live — through a victim register saved to a second emergency slot around the copy;
//! 5. rematerializations are emitted last (their destinations are never sources).

use crate::output::Edit;
use crate::types::{PReg, PRegSet, RegClass, RematKind, SpillSlot, VReg};

/// A move location.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MLoc {
    Reg(PReg),
    Slot(SpillSlot),
}

/// A move source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MSrc {
    Loc(MLoc),
    Remat(RematKind, VReg),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PMove {
    pub src: MSrc,
    pub dst: MLoc,
    pub class: RegClass,
}

/// Environment queries needed while sequentializing one parallel move.
pub(crate) trait MoveCtx {
    /// A register of `class` holding no live value here, not overlapping `exclude`.
    fn free_reg(&mut self, class: RegClass, exclude: &PRegSet) -> Option<PReg>;
    /// Emergency spill slot `idx` (`0` = cycle save, `1` = victim save) for `class`.
    fn emergency_slot(&mut self, class: RegClass, idx: usize) -> SpillSlot;
    /// Some register of `class` to borrow (save/restore) when nothing is free.
    fn victim_reg(&self, class: RegClass) -> PReg;
    /// `alias_mask(p)`.
    fn alias_mask(&self, p: PReg) -> PRegSet;
}

fn overlaps<C: MoveCtx>(ctx: &C, a: MLoc, b: MLoc) -> bool {
    match (a, b) {
        (MLoc::Reg(x), MLoc::Reg(y)) => x == y || ctx.alias_mask(x).contains(y),
        (MLoc::Slot(x), MLoc::Slot(y)) => x == y,
        _ => false,
    }
}

fn reads<C: MoveCtx>(ctx: &C, m: &PMove, loc: MLoc) -> bool {
    matches!(m.src, MSrc::Loc(s) if overlaps(ctx, s, loc))
}

/// Sequentializes `moves` (destinations must be pairwise distinct) into `out`.
pub(crate) fn resolve<C: MoveCtx>(moves: &[PMove], ctx: &mut C, out: &mut Vec<Edit>) {
    let mut busy = PRegSet::empty();
    for m in moves {
        if let MSrc::Loc(MLoc::Reg(r)) = m.src {
            busy = busy.union(ctx.alias_mask(r));
        }
        if let MLoc::Reg(r) = m.dst {
            busy = busy.union(ctx.alias_mask(r));
        }
    }
    let mut pending: Vec<PMove> = moves
        .iter()
        .filter(|m| m.src != MSrc::Loc(m.dst) && matches!(m.src, MSrc::Loc(_)))
        .copied()
        .collect();
    let remats: Vec<PMove> = moves.iter().filter(|m| matches!(m.src, MSrc::Remat(..))).copied().collect();

    while !pending.is_empty() {
        let ready = (0..pending.len()).find(|&i| {
            let d = pending[i].dst;
            !pending.iter().enumerate().any(|(j, m)| j != i && reads(ctx, m, d))
        });
        if let Some(i) = ready {
            let m = pending.remove(i);
            emit(m.src, m.dst, m.class, &mut busy, ctx, out);
            continue;
        }
        // Only cycles remain: save one blocked source and redirect its readers.
        let d = pending[0].dst;
        let j = pending
            .iter()
            .position(|m| reads(ctx, m, d))
            .expect("stuck parallel move must have a reader of a pending destination");
        let MSrc::Loc(blocked) = pending[j].src else { unreachable!() };
        let class = pending[j].class;
        let tmp = match ctx.free_reg(class, &busy) {
            Some(t) => {
                busy = busy.union(ctx.alias_mask(t));
                MLoc::Reg(t)
            }
            None => {
                let s = MLoc::Slot(ctx.emergency_slot(class, 0));
                debug_assert!(!pending.iter().any(|m| m.src == MSrc::Loc(s)));
                s
            }
        };
        emit(MSrc::Loc(blocked), tmp, class, &mut busy, ctx, out);
        for m in pending.iter_mut() {
            if m.src == MSrc::Loc(blocked) {
                m.src = MSrc::Loc(tmp);
            }
        }
    }
    for m in remats {
        emit(m.src, m.dst, m.class, &mut busy, ctx, out);
    }
}

fn load<C: MoveCtx>(src: MSrc, dst: PReg, class: RegClass, out: &mut Vec<Edit>, _ctx: &C) {
    out.push(match src {
        MSrc::Loc(MLoc::Reg(from)) => Edit::Move { from, to: dst, class },
        MSrc::Loc(MLoc::Slot(slot)) => Edit::Reload { slot, dst, class },
        MSrc::Remat(kind, vreg) => Edit::Remat { kind, dst, class, vreg },
    });
}

fn emit<C: MoveCtx>(src: MSrc, dst: MLoc, class: RegClass, busy: &mut PRegSet, ctx: &mut C, out: &mut Vec<Edit>) {
    match (src, dst) {
        (_, MLoc::Reg(d)) => load(src, d, class, out, ctx),
        (MSrc::Loc(MLoc::Reg(s)), MLoc::Slot(slot)) => out.push(Edit::Spill { src: s, slot, class }),
        (_, MLoc::Slot(slot)) => {
            // Memory (or remat) to memory: through a register.
            if let Some(t) = ctx.free_reg(class, busy) {
                load(src, t, class, out, ctx);
                out.push(Edit::Spill { src: t, slot, class });
            } else {
                let v = ctx.victim_reg(class);
                let save = ctx.emergency_slot(class, 1);
                out.push(Edit::Spill { src: v, slot: save, class });
                load(src, v, class, out, ctx);
                out.push(Edit::Spill { src: v, slot, class });
                out.push(Edit::Reload { slot: save, dst: v, class });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Tiny context: registers `0..n` are the class; `free` lists free registers.
    struct Ctx {
        free: Vec<PReg>,
        emerg: Vec<SpillSlot>,
    }

    impl MoveCtx for Ctx {
        fn free_reg(&mut self, _: RegClass, exclude: &PRegSet) -> Option<PReg> {
            self.free.iter().copied().find(|r| !exclude.contains(*r))
        }
        fn emergency_slot(&mut self, _: RegClass, idx: usize) -> SpillSlot {
            self.emerg[idx]
        }
        fn victim_reg(&self, _: RegClass) -> PReg {
            PReg(0)
        }
        fn alias_mask(&self, p: PReg) -> PRegSet {
            PRegSet::empty().with(p)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    enum K {
        R(u8),
        S(u32),
    }

    /// Executes `edits` on a symbolic machine and checks the parallel semantics.
    fn check(moves: &[PMove], edits: &[Edit]) {
        let key = |l: MLoc| match l {
            MLoc::Reg(r) => K::R(r.0),
            MLoc::Slot(s) => K::S(s.0),
        };
        let mut st: HashMap<K, String> = HashMap::new();
        for r in 0..32u8 {
            st.insert(K::R(r), format!("r{r}"));
        }
        for s in 0..16u32 {
            st.insert(K::S(s), format!("s{s}"));
        }
        let init = st.clone();
        for e in edits {
            match *e {
                Edit::Move { from, to, .. } => {
                    let v = st[&K::R(from.0)].clone();
                    st.insert(K::R(to.0), v);
                }
                Edit::Spill { src, slot, .. } => {
                    let v = st[&K::R(src.0)].clone();
                    st.insert(K::S(slot.0), v);
                }
                Edit::Reload { slot, dst, .. } => {
                    let v = st[&K::S(slot.0)].clone();
                    st.insert(K::R(dst.0), v);
                }
                Edit::Remat { vreg, dst, .. } => {
                    st.insert(K::R(dst.0), format!("remat{}", vreg.0));
                }
            }
        }
        for m in moves {
            let want = match m.src {
                MSrc::Loc(l) => init[&key(l)].clone(),
                MSrc::Remat(_, v) => format!("remat{}", v.0),
            };
            assert_eq!(st[&key(m.dst)], want, "dst {:?} in {edits:?}", m.dst);
        }
    }

    fn r(n: u8) -> MLoc {
        MLoc::Reg(PReg(n))
    }
    fn s(n: u32) -> MLoc {
        MLoc::Slot(SpillSlot(n))
    }
    fn mv(a: MLoc, b: MLoc) -> PMove {
        PMove {
            src: MSrc::Loc(a),
            dst: b,
            class: RegClass::Gpr64,
        }
    }

    fn run(moves: &[PMove], free: &[u8]) -> Vec<Edit> {
        let mut ctx = Ctx {
            free: free.iter().map(|&x| PReg(x)).collect(),
            emerg: vec![SpillSlot(14), SpillSlot(15)],
        };
        let mut out = Vec::new();
        resolve(moves, &mut ctx, &mut out);
        check(moves, &out);
        out
    }

    #[test]
    fn acyclic_chain_orders_correctly() {
        let e = run(&[mv(r(1), r(2)), mv(r(0), r(1)), mv(r(2), r(3))], &[]);
        assert_eq!(e.len(), 3);
    }

    #[test]
    fn self_moves_dropped() {
        assert!(run(&[mv(r(1), r(1)), mv(s(2), s(2))], &[]).is_empty());
    }

    #[test]
    fn swap_with_scratch() {
        let e = run(&[mv(r(0), r(1)), mv(r(1), r(0))], &[9]);
        assert_eq!(e.len(), 3);
        assert!(e.iter().any(|e| matches!(e, Edit::Move { to: PReg(9), .. })));
    }

    #[test]
    fn swap_without_free_register_uses_emergency_slot() {
        let e = run(&[mv(r(0), r(1)), mv(r(1), r(0))], &[]);
        assert!(e.iter().any(|e| matches!(e, Edit::Spill { slot: SpillSlot(14), .. })));
    }

    #[test]
    fn three_cycle_and_fanout() {
        run(&[mv(r(0), r(1)), mv(r(1), r(2)), mv(r(2), r(0)), mv(r(0), r(5))], &[9]);
        run(&[mv(r(0), r(1)), mv(r(1), r(2)), mv(r(2), r(0)), mv(r(1), r(6))], &[]);
    }

    #[test]
    fn two_disjoint_cycles_share_emergency_slot() {
        run(
            &[mv(r(0), r(1)), mv(r(1), r(0)), mv(r(2), r(3)), mv(r(3), r(4)), mv(r(4), r(2))],
            &[],
        );
    }

    #[test]
    fn mixed_register_and_stack_cycles() {
        // r0 -> s1, s1 -> r0 (reg/stack swap)
        run(&[mv(r(0), s(1)), mv(s(1), r(0))], &[9]);
        run(&[mv(r(0), s(1)), mv(s(1), r(0))], &[]);
        // stack-to-stack swap: needs a register for each memory-to-memory copy
        run(&[mv(s(1), s(2)), mv(s(2), s(1))], &[9, 10]);
        run(&[mv(s(1), s(2)), mv(s(2), s(1))], &[9]);
        run(&[mv(s(1), s(2)), mv(s(2), s(1))], &[]);
        // 3-cycle through a slot
        run(&[mv(r(0), s(1)), mv(s(1), r(2)), mv(r(2), r(0))], &[]);
    }

    #[test]
    fn remat_emitted_after_reads() {
        let m = [
            PMove {
                src: MSrc::Remat(RematKind::ConstInt(7), VReg(3)),
                dst: r(0),
                class: RegClass::Gpr64,
            },
            mv(r(0), r(1)),
            PMove {
                src: MSrc::Remat(RematKind::ConstInt(9), VReg(4)),
                dst: s(3),
                class: RegClass::Gpr64,
            },
        ];
        run(&m, &[]);
        run(&m, &[7]);
    }

    #[test]
    fn random_permutations() {
        // Deterministic exhaustive-ish check over random permutations with mixed locations.
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let n = 2 + (next() % 7) as usize;
            let locs: Vec<MLoc> = (0..n)
                .map(|i| if next() % 3 == 0 { s(i as u32) } else { r(i as u8) })
                .collect();
            let mut perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                perm.swap(i, (next() as usize) % (i + 1));
            }
            let moves: Vec<PMove> = (0..n).map(|i| mv(locs[i], locs[perm[i]])).collect();
            let free: Vec<u8> = if next() % 2 == 0 { vec![20] } else { vec![] };
            run(&moves, &free);
        }
    }
}
