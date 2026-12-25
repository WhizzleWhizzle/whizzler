//! Bundle formation (coalescing, spec 05 §3.2) and the priority-ordered allocation
//! loop with eviction, live-range splitting and spilling (spec 05 §3.3).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::analysis::{Analysis, NONE, depth_weight};
use crate::env::EnvInfo;
use crate::error::RegallocError;
use crate::output::AllocStats;
use crate::types::{Inst, PReg, PRegSet, RegClass, RematKind, VReg};

/// Spill weight of non-evictable minimal bundles.
pub(crate) const INF: u64 = u64::MAX;

/// A live range tagged with its vreg.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct VRange {
    pub from: u32,
    pub to: u32,
    pub vreg: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BState {
    Unassigned,
    Reg(PReg),
    Spilled,
    /// Replaced by split fragments.
    Dead,
}

#[derive(Clone, Debug)]
pub(crate) struct Bundle {
    /// Sorted, disjoint.
    pub ranges: Vec<VRange>,
    pub class: RegClass,
    /// Spill group (all fragments of one coalesced bundle share one spill slot).
    pub group: u32,
    pub hint: Option<PReg>,
    pub weight: u64,
    pub len: u32,
    pub minimal: bool,
    pub state: BState,
}

/// Per-register interval map: sorted, pairwise-disjoint `(from, to, payload)` entries.
/// Flat `Vec` storage eliminates per-node `BTreeMap` heap allocations across register maps.
#[derive(Clone, Default)]
struct RegMap(Vec<(u32, u32, u32)>);

impl RegMap {
    #[inline]
    fn insert(&mut self, from: u32, to: u32, payload: u32) {
        let idx = self.0.partition_point(|e| e.0 < from);
        if idx < self.0.len() && self.0[idx].0 == from {
            self.0[idx] = (from, to, payload);
        } else {
            self.0.insert(idx, (from, to, payload));
        }
    }

    #[inline]
    fn remove(&mut self, from: u32) {
        if let Ok(idx) = self.0.binary_search_by_key(&from, |e| e.0) {
            self.0.remove(idx);
        }
    }

    #[inline]
    fn has_overlap(&self, from: u32, to: u32) -> bool {
        let idx = self.0.partition_point(|e| e.1 <= from);
        idx < self.0.len() && self.0[idx].0 < to
    }
}

/// Entries of `m` overlapping `[from, to)`, as `(from, to, payload)`, ascending.
#[inline]
fn overlapping(m: &RegMap, from: u32, to: u32) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
    let start = m.0.partition_point(|e| e.1 <= from);
    m.0[start..].iter().copied().take_while(move |&(f, _, _)| f < to)
}

enum Probe {
    Free,
    Evictable(u64),
    Blocked,
}

type HeapKey = (bool, u64, bool, u32, Reverse<u32>);

fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

pub(crate) struct Allocator<'a> {
    a: &'a Analysis,
    info: &'a EnvInfo,
    pub bundles: Vec<Bundle>,
    /// Fixed reservations per register (payload = owner vreg or `NONE`).
    res: Vec<RegMap>,
    /// Bundle assignments per register (payload = bundle id).
    bmap: Vec<RegMap>,
    heap: BinaryHeap<(HeapKey, u32)>,
    dirty_callee: PRegSet,
    group_reg: Vec<Option<PReg>>,
    /// Soft register affinity between non-coalesced phi/move groups: `(partner_group, weight)`.
    affinity: Vec<Vec<(u32, u64)>>,
    fast_o0: bool,
    pub num_groups: u32,
    pub stats: AllocStats,
}

fn overlap_sorted(a: &[VRange], b: &[VRange]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].to <= b[j].from {
            i += 1;
        } else if b[j].to <= a[i].from {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

fn merge_sorted(a: &[VRange], b: &[VRange]) -> Vec<VRange> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if j >= b.len() || (i < a.len() && a[i].from < b[j].from) {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

impl<'a> Allocator<'a> {
    #[allow(dead_code)]
    pub fn new(a: &'a Analysis, info: &'a EnvInfo) -> Result<Self, RegallocError> {
        Self::new_with_options(a, info, false)
    }

    pub fn new_with_options(
        a: &'a Analysis,
        info: &'a EnvInfo,
        fast_o0: bool,
    ) -> Result<Self, RegallocError> {
        let mut s = Self {
            a,
            info,
            bundles: Vec::new(),
            res: vec![RegMap::default(); PReg::NUM],
            bmap: vec![RegMap::default(); PReg::NUM],
            heap: BinaryHeap::new(),
            dirty_callee: PRegSet::empty(),
            group_reg: Vec::new(),
            affinity: Vec::new(),
            fast_o0,
            num_groups: 0,
            stats: AllocStats::default(),
        };
        s.reserve_fixed()?;
        s.build_bundles()?;
        Ok(s)
    }

    fn reserve_fixed(&mut self) -> Result<(), RegallocError> {
        for r in &self.a.reservations {
            let mut dup = false;
            for &q in &self.info.aliases[r.reg.index()] {
                for (from, to, owner) in overlapping(&self.res[q.index()], r.range.from, r.range.to) {
                    if q == r.reg && from == r.range.from && to == r.range.to && owner == r.owner {
                        dup = true;
                    } else if !(owner == NONE && r.owner == NONE && q != r.reg) {
                        // Two clobbers of aliased registers may overlap; anything else
                        // is a genuine conflict between fixed requirements.
                        return Err(RegallocError::input(
                            None,
                            Some(Inst(r.range.from / 2)),
                            format!("conflicting fixed-register requirements on {}", r.reg),
                        ));
                    }
                }
            }
            if !dup {
                self.res[r.reg.index()].insert(r.range.from, r.range.to, r.owner);
            }
        }
        Ok(())
    }

    fn build_bundles(&mut self) -> Result<(), RegallocError> {
        let a = self.a;
        let nv = a.vregs.len();
        let mut parent: Vec<u32> = (0..nv as u32).collect();
        let mut rr: Vec<Vec<VRange>> = a
            .vregs
            .iter()
            .enumerate()
            .map(|(v, vi)| {
                vi.ranges
                    .iter()
                    .map(|r| VRange {
                        from: r.from,
                        to: r.to,
                        vreg: v as u32,
                    })
                    .collect()
            })
            .collect();
        let mut hint: Vec<Option<PReg>> = a.vregs.iter().map(|v| v.hint).collect();
        let mut hint_w: Vec<u64> = a.vregs.iter().map(|v| v.hint_weight).collect();
        let mut const_remat: Vec<bool> = a
            .vregs
            .iter()
            .map(|v| {
                matches!(
                    v.remat,
                    Some(
                        RematKind::ConstInt(_)
                            | RematKind::ConstF32(_)
                            | RematKind::ConstF64(_)
                            | RematKind::ConstVecByte(_)
                    )
                )
            })
            .collect();
        let mut const_01: Vec<bool> = a
            .vregs
            .iter()
            .map(|v| matches!(v.remat, Some(RematKind::ConstInt(0 | 1))))
            .collect();
        let range_non_loop_call_free = |rs: &[VRange]| -> bool {
            rs.iter().all(|r| {
                let b_lo = a.block_of_point(r.from);
                let b_hi = a.block_of_point(r.to.saturating_sub(1).max(r.from));
                if b_lo > b_hi || !(b_lo..=b_hi).all(|bi| a.depth[bi] == 0) {
                    return false;
                }
                let k = a.calls.partition_point(|&c| 2 * c < r.from);
                !(k < a.calls.len() && 2 * a.calls[k] + 2 <= r.to)
            })
        };
        let is_single_block = |rs: &[VRange]| -> bool {
            rs.len() == 1
                && a.block_of_point(rs[0].from)
                    == a.block_of_point(rs[0].to.saturating_sub(1).max(rs[0].from))
        };

        let mut merge = |x: VReg, y: VReg, force: bool, edge_w: u64, parent: &mut Vec<u32>| -> bool {
            let rx = find(parent, x.0);
            let ry = find(parent, y.0);
            if rx == ry {
                return true;
            }
            let (ix, iy) = (rx as usize, ry as usize);
            if rr[ix].is_empty() || rr[iy].is_empty() || a.vregs[x.index()].class != a.vregs[y.index()].class {
                return false;
            }
            // Never destroy a cheap constant's rematerializability by coalescing it into a
            // non-remat phi/copy bundle (which would pin a callee-saved register across loops).
            // Conservatively allow single-block, non-loop, call-free `ConstInt(0 | 1)` to
            // coalesce into a non-loop, call-free copy/phi bundle outside loops (`edge_w == 1`).
            if !force && const_remat[ix] != const_remat[iy] {
                let (c_root, v_root) = if const_remat[ix] { (ix, iy) } else { (iy, ix) };
                let allow_const01 = edge_w == 1
                    && const_01[c_root]
                    && is_single_block(&rr[c_root])
                    && range_non_loop_call_free(&rr[c_root])
                    && range_non_loop_call_free(&rr[v_root]);
                if !allow_const01 {
                    return false;
                }
            }
            if !force && matches!((hint[ix], hint[iy]), (Some(p), Some(q)) if p != q) {
                // Allow a strictly hotter loop edge to override a colder fixed hint,
                // while preserving equal-depth conflict rejection.
                let min_hw = hint_w[ix].min(hint_w[iy]);
                if hint_w[ix] == hint_w[iy] || edge_w <= min_hw {
                    return false;
                }
            }
            if overlap_sorted(&rr[ix], &rr[iy]) {
                return false;
            }
            let merged = merge_sorted(&rr[ix], &rr[iy]);
            rr[ix] = merged;
            rr[iy] = Vec::new();
            const_remat[ix] = const_remat[ix] && const_remat[iy];
            const_01[ix] = const_01[ix] && const_01[iy];
            match (hint[ix], hint[iy]) {
                (Some(_), Some(_)) => {
                    if hint_w[iy] > hint_w[ix] {
                        hint[ix] = hint[iy];
                        hint_w[ix] = hint_w[iy];
                    }
                }
                (None, Some(_)) => {
                    hint[ix] = hint[iy];
                    hint_w[ix] = hint_w[iy];
                }
                _ => {}
            }
            parent[iy] = rx;
            true
        };

        // 1. Tied pairs (mandatory).
        for &(u, v, i) in &a.tied_pairs {
            if !merge(u, v, true, u64::MAX, &mut parent) {
                return Err(RegallocError::Internal(format!("tied pair {u}/{v} at inst {i} not coalescable")));
            }
        }
        // 2. Phi edges, then 3. copies; each by descending frequency.
        let mut cands: Vec<(u8, Reverse<u64>, u32, VReg, VReg)> = Vec::new();
        let mut seq = 0u32;
        for bi in 0..a.block_insts.len() {
            for (k, ins) in a.phi_edges[bi].iter().enumerate() {
                let p = a.preds[bi][k];
                let w = depth_weight(a.depth[p as usize]);
                for &(d, u) in ins {
                    cands.push((0, Reverse(w), seq, u, d));
                    seq += 1;
                }
            }
        }
        for &(d, s, i) in &a.moves {
            let w = depth_weight(a.depth[a.block_of_inst[i as usize] as usize]);
            cands.push((1, Reverse(w), seq, d, s));
            seq += 1;
        }
        cands.sort_unstable();
        for &(_, Reverse(w), _, x, y) in &cands {
            merge(x, y, false, w, &mut parent);
        }

        let mut root_to_group = vec![NONE; nv];
        for v in 0..nv {
            if parent[v] as usize == v && !rr[v].is_empty() {
                let ranges = std::mem::take(&mut rr[v]);
                let class = a.vregs[v].class.unwrap_or(RegClass::Gpr64);
                let id = self.bundles.len() as u32;
                root_to_group[v] = id;
                self.bundles.push(Bundle {
                    ranges,
                    class,
                    group: id,
                    hint: hint[v],
                    weight: 0,
                    len: 0,
                    minimal: false,
                    state: BState::Unassigned,
                });
                self.refresh(id);
            }
        }
        self.num_groups = self.bundles.len() as u32;
        self.group_reg = vec![None; self.bundles.len()];
        if !self.fast_o0 {
            self.affinity = vec![Vec::new(); self.bundles.len()];
            // Record soft register affinities for non-coalesced phi edges and moves.
            for &(_, Reverse(w), _, x, y) in &cands {
                let rx = find(&mut parent, x.0) as usize;
                let ry = find(&mut parent, y.0) as usize;
                let gx = root_to_group[rx];
                let gy = root_to_group[ry];
                if gx != NONE && gy != NONE && gx != gy {
                    for (src, dst) in [(gx as usize, gy), (gy as usize, gx)] {
                        if let Some(entry) = self.affinity[src].iter_mut().find(|e| e.0 == dst) {
                            entry.1 = entry.1.saturating_add(w);
                        } else {
                            self.affinity[src].push((dst, w));
                        }
                    }
                }
            }
            for aff in &mut self.affinity {
                aff.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            }
        }
        self.stats.bundles = self.bundles.len() as u32;
        for id in 0..self.bundles.len() as u32 {
            self.push(id);
        }
        Ok(())
    }

    /// Recomputes `len`, `minimal`, `weight`.
    fn refresh(&mut self, id: u32) {
        let a = self.a;
        let b = &mut self.bundles[id as usize];
        b.len = b.ranges.iter().map(|r| r.to - r.from).sum();
        let lo = b.ranges.first().map_or(0, |r| r.from);
        let hi = b.ranges.last().map_or(0, |r| r.to);
        b.minimal = b.minimal || (lo / 2 == (hi - 1) / 2 && all_required(a, &b.ranges));
        if b.minimal {
            b.weight = INF;
            return;
        }
        let mut sum = 0u64;
        let mut all_remat = true;
        let mut remat_scale = 16u64;
        for r in &b.ranges {
            let vi = &a.vregs[r.vreg as usize];
            let s = vi.occ.partition_point(|o| o.0 < r.from);
            let e = vi.occ.partition_point(|o| o.0 < r.to);
            let mut has_loop_occ = false;
            sum = sum.saturating_add(
                vi.occ[s..e]
                    .iter()
                    .map(|o| {
                        let d = a.depth[a.block_of_point(o.0)].min(6);
                        if d > 0 {
                            has_loop_occ = true;
                        }
                        o.1.saturating_mul(3u64.pow(d))
                    })
                    .fold(0u64, u64::saturating_add),
            );
            match vi.remat {
                Some(
                    RematKind::ConstInt(_)
                    | RematKind::ConstF32(_)
                    | RematKind::ConstF64(_)
                    | RematKind::ConstVecByte(_),
                ) => {
                    remat_scale = remat_scale.max(16);
                }
                Some(RematKind::StackSlotAddr(_)) => {
                    remat_scale = remat_scale.max(64);
                }
                Some(RematKind::GlobalAddr(_)) => {
                    let g_scale = if has_loop_occ { 896 } else { 128 };
                    remat_scale = remat_scale.max(g_scale);
                }
                None => {
                    all_remat = false;
                }
            }
        }
        let scale = if all_remat { remat_scale } else { 1024 };
        // Sublinear length denominator prevents long outer-loop carried values from
        // being starved orders of magnitude below 1-instruction temporaries.
        let denom = isqrt_u64(u64::from(b.len.max(1))).max(1);
        b.weight = (sum.saturating_mul(scale) / denom).min(INF - 1);
    }

    fn push(&mut self, id: u32) {
        let b = &self.bundles[id as usize];
        let key = (b.minimal, b.weight, b.hint.is_some(), b.len, Reverse(id));
        self.heap.push((key, id));
    }

    fn probe(&self, id: u32, p: PReg, out: &mut Vec<u32>) -> Probe {
        out.clear();
        let b = &self.bundles[id as usize];
        for &q in &self.info.aliases[p.index()] {
            for r in &b.ranges {
                if overlapping(&self.res[q.index()], r.from, r.to).any(|(_, _, owner)| owner != r.vreg) {
                    return Probe::Blocked;
                }
                for (_, _, o) in overlapping(&self.bmap[q.index()], r.from, r.to) {
                    if self.bundles[o as usize].minimal {
                        return Probe::Blocked;
                    }
                    out.push(o);
                }
            }
        }
        if out.is_empty() {
            return Probe::Free;
        }
        out.sort_unstable();
        out.dedup();
        Probe::Evictable(out.iter().map(|&o| self.bundles[o as usize].weight).max().unwrap_or(0))
    }

    fn is_free(&self, id: u32, p: PReg) -> bool {
        let b = &self.bundles[id as usize];
        self.info.aliases[p.index()].iter().all(|&q| {
            let bm = &self.bmap[q.index()];
            let rm = &self.res[q.index()];
            b.ranges.iter().all(|r| {
                !bm.has_overlap(r.from, r.to)
                    && overlapping(rm, r.from, r.to).all(|(_, _, owner)| owner == r.vreg)
            })
        })
    }

    fn first_conflict(&self, id: u32, p: PReg) -> Option<u32> {
        let b = &self.bundles[id as usize];
        let mut best: Option<u32> = None;
        for &q in &self.info.aliases[p.index()] {
            for r in &b.ranges {
                if best.is_some_and(|x| r.from >= x) {
                    break;
                }
                let res = overlapping(&self.res[q.index()], r.from, r.to).filter(|&(_, _, o)| o != r.vreg);
                for (from, _, _) in res.chain(overlapping(&self.bmap[q.index()], r.from, r.to)) {
                    let pt = from.max(r.from);
                    best = Some(best.map_or(pt, |x| x.min(pt)));
                }
            }
        }
        best
    }

    fn crosses_call(&self, id: u32) -> bool {
        let calls = &self.a.calls;
        self.bundles[id as usize].ranges.iter().any(|r| {
            let k = calls.partition_point(|&c| 2 * c < r.from);
            k < calls.len() && 2 * calls[k] + 2 <= r.to
        })
    }

    fn candidates_into(&self, id: u32, out: &mut Vec<PReg>) {
        out.clear();
        let b = &self.bundles[id as usize];
        let c = b.class.index();
        let alloc = self.info.allocatable[c];
        let add = |p: PReg, out: &mut Vec<PReg>| {
            if alloc.contains(p) && !out.contains(&p) {
                out.push(p);
            }
        };
        if let Some(h) = b.hint {
            add(h, out);
        }
        if let Some(g) = self.group_reg[b.group as usize] {
            add(g, out);
        }
        if let Some(affs) = self.affinity.get(b.group as usize) {
            for &(partner_group, _) in affs {
                if let Some(p) = self.group_reg.get(partner_group as usize).and_then(|&x| x) {
                    add(p, out);
                }
            }
        }
        let callee = &self.info.callee[c];
        let dirty = callee.iter().copied().filter(|p| self.dirty_callee.contains(*p));
        let fresh = callee.iter().copied().filter(|p| !self.dirty_callee.contains(*p));
        if self.crosses_call(id) {
            dirty.chain(fresh).chain(self.info.caller[c].iter().copied()).for_each(|p| add(p, out));
        } else {
            self.info.caller[c].iter().copied().chain(dirty).chain(fresh).for_each(|p| add(p, out));
        }
    }

    fn is_trivial_remat_no_loop_uses(&self, id: u32) -> bool {
        let a = self.a;
        let b = &self.bundles[id as usize];
        !b.ranges.is_empty()
            && b.ranges.iter().all(|r| {
                let vi = &a.vregs[r.vreg as usize];
                let cheap = match vi.remat {
                    Some(RematKind::ConstInt(v)) => v <= 0xffff || (!v) <= 0xffff,
                    Some(RematKind::ConstF32(0) | RematKind::ConstF64(0)) => true,
                    Some(RematKind::ConstVecByte(_)) => true,
                    _ => false,
                };
                if !cheap {
                    return false;
                }
                let s = vi.occ.partition_point(|o| o.0 < r.from);
                let e = vi.occ.partition_point(|o| o.0 < r.to);
                vi.occ[s..e]
                    .iter()
                    .all(|o| a.depth[a.block_of_point(o.0)] == 0)
            })
    }

    fn assign(&mut self, id: u32, p: PReg) {
        let b = &mut self.bundles[id as usize];
        b.state = BState::Reg(p);
        for r in &b.ranges {
            self.bmap[p.index()].insert(r.from, r.to, id);
        }
        if self.info.callee_saved.contains(p) {
            self.dirty_callee.insert(p);
        }
        let g = b.group as usize;
        self.group_reg[g] = Some(p);
    }

    fn unassign(&mut self, id: u32) {
        let b = &mut self.bundles[id as usize];
        let g = b.group as usize;
        if let BState::Reg(p) = b.state {
            for r in &b.ranges {
                self.bmap[p.index()].remove(r.from);
            }
            // Clear sticky dirty mark once no bundle occupies this CSR so evicted
            // high CSRs (e.g. x27/x28) do not stay preferred over lower CSRs (x19..x26).
            if self.info.callee_saved.contains(p) && self.bmap[p.index()].0.is_empty() {
                self.dirty_callee.remove(p);
            }
            if self.group_reg[g] == Some(p) {
                self.group_reg[g] = None;
            }
        }
        b.state = BState::Unassigned;
    }

    /// Required-register instructions within bundle `id`, ascending.
    fn required_insts(&self, id: u32) -> Vec<u32> {
        let mut out = Vec::new();
        for r in &self.bundles[id as usize].ranges {
            let req = &self.a.vregs[r.vreg as usize].req;
            let s = req.partition_point(|q| q.to <= r.from);
            for q in &req[s..] {
                if q.from >= r.to {
                    break;
                }
                out.push(q.from.max(r.from) / 2);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn run(&mut self) -> Result<(), RegallocError> {
        let budget = 16 * (self.bundles.len() as u64 + self.a.block_of_inst.len() as u64) + 4096;
        let mut steps = 0u64;
        let mut conf = Vec::new();
        let mut cands: Vec<PReg> = Vec::with_capacity(32);
        while let Some((_, id)) = self.heap.pop() {
            if self.bundles[id as usize].state != BState::Unassigned {
                continue;
            }
            steps += 1;
            self.candidates_into(id, &mut cands);
            // A split-created live-through hole with zero register-requiring uses should only stay
            // in its group's existing register if free; otherwise leave it on the stack so we never
            // reload dead-in-loop values on every loop iteration or steal regs from hot loop values.
            if id >= self.num_groups && !self.bundles[id as usize].minimal {
                let has_req = self.bundles[id as usize].ranges.iter().any(|r| {
                    let req = &self.a.vregs[r.vreg as usize].req;
                    let s = req.partition_point(|q| q.to <= r.from);
                    req.get(s).is_some_and(|q| q.from < r.to)
                });
                if !has_req {
                    let group = self.bundles[id as usize].group as usize;
                    if let Some(p) = self.group_reg[group]
                        && cands.contains(&p)
                        && self.is_free(id, p)
                    {
                        self.assign(id, p);
                    } else {
                        self.bundles[id as usize].state = BState::Spilled;
                    }
                    continue;
                }
            }
            // Avoid burning callee-saved registers on single-instruction constants
            // (e.g. small imm16 / 0.0 / byte-splat) that cross a call outside loops.
            if !self.fast_o0
                && !self.bundles[id as usize].minimal
                && self.crosses_call(id)
                && self.is_trivial_remat_no_loop_uses(id)
            {
                self.spill(id);
                continue;
            }
            if let Some(&p) = cands.iter().find(|&&p| self.is_free(id, p)) {
                self.assign(id, p);
                continue;
            }
            let minimal = self.bundles[id as usize].minimal;
            if !minimal && (self.fast_o0 || steps > budget) {
                self.spill(id);
                continue;
            }
            // Eviction: cheapest candidate whose conflicts are all lighter than us.
            let weight = self.bundles[id as usize].weight;
            let mut best: Option<(u64, PReg)> = None;
            for &p in &cands {
                if let Probe::Evictable(w) = self.probe(id, p, &mut conf)
                    && w < weight
                    && best.is_none_or(|(bw, _)| w < bw)
                {
                    best = Some((w, p));
                }
            }
            if let Some((_, p)) = best {
                self.probe(id, p, &mut conf);
                let victims = std::mem::take(&mut conf);
                for &v in &victims {
                    self.unassign(v);
                    self.stats.evictions += 1;
                }
                self.assign(id, p);
                for &v in &victims {
                    self.push(v);
                }
                conf = victims;
                continue;
            }
            if minimal {
                let b = &self.bundles[id as usize];
                return Err(RegallocError::OutOfRegisters {
                    inst: Inst(b.ranges[0].from / 2),
                    class: b.class,
                });
            }
            if !self.try_split(id, &cands) {
                self.spill(id);
            }
        }
        for b in &self.bundles {
            if b.state == BState::Unassigned {
                return Err(RegallocError::Internal("bundle left unassigned".into()));
            }
        }
        Ok(())
    }

    fn try_split(&mut self, id: u32, cands: &[PReg]) -> bool {
        // Cheap constant rematerializations should spill/remat at their uses directly
        // instead of fragmenting into pieces that emit backedge remat edits.
        let (all_const_remat, all_remat) = {
            let b = &self.bundles[id as usize];
            let mut c_remat = !b.ranges.is_empty();
            let mut any_remat = !b.ranges.is_empty();
            for r in &b.ranges {
                match self.a.vregs[r.vreg as usize].remat {
                    Some(
                        RematKind::ConstInt(_)
                        | RematKind::ConstF32(_)
                        | RematKind::ConstF64(_)
                        | RematKind::ConstVecByte(_),
                    ) => {}
                    Some(_) => c_remat = false,
                    None => {
                        c_remat = false;
                        any_remat = false;
                    }
                }
            }
            (c_remat, any_remat)
        };
        if all_const_remat {
            return false;
        }
        let req = self.required_insts(id);
        if req.is_empty() {
            return false;
        }
        let (start, end) = {
            let b = &self.bundles[id as usize];
            (b.ranges[0].from, b.ranges[b.ranges.len() - 1].to)
        };
        let inside = |x: u32| start < x && x < end;
        // (0) Avoid fragmenting a failed bundle inside a loop deeper than any of its uses.
        // - If all uses are in non-loop/cold blocks (`max_req_depth == 0`) while the bundle
        //   spans hot loops, spill/remat at uses directly so hot loops see uniform stack/remat
        //   locations with zero backedge reloads.
        // - If the bundle passes through a strictly deeper inner loop with zero uses there,
        //   split at that inner loop's boundaries instead of around a cold call inside it.
        let max_req_depth = req
            .iter()
            .map(|&i| self.a.depth[self.a.block_of_inst[i as usize] as usize])
            .max()
            .unwrap_or(0);
        let mut max_span_depth = 0u32;
        let mut min_span_depth = u32::MAX;
        let mut last_hot_end_pt = 0u32;
        let mut first_deep_b: Option<usize> = None;
        for r in &self.bundles[id as usize].ranges {
            let mut b = self.a.block_of_point(r.from);
            let end_b = self.a.block_of_point(r.to.saturating_sub(1));
            while b <= end_b {
                let d = self.a.depth[b];
                if d > 0 {
                    last_hot_end_pt = last_hot_end_pt.max(self.a.block_end_pt(b));
                }
                if d > max_span_depth {
                    max_span_depth = d;
                }
                if d < min_span_depth {
                    min_span_depth = d;
                }
                if d > max_req_depth && first_deep_b.is_none() {
                    first_deep_b = Some(b);
                }
                b += 1;
            }
        }
        if max_req_depth == 0 && max_span_depth > 0 {
            return false;
        }
        // If all crossed calls live in sunk cold blocks after the bundle's hot loops,
        // split off the cold-call tail first so the entire call-free hot region can stay
        // in one caller-saved register across both outer and inner loops.
        if self.crosses_call(id) && last_hot_end_pt > 0 {
            let calls: Vec<u32> = self
                .a
                .calls
                .iter()
                .copied()
                .filter(|&c| {
                    self.bundles[id as usize]
                        .ranges
                        .iter()
                        .any(|r| r.from <= 2 * c && 2 * c + 2 <= r.to)
                })
                .collect();
            if let (Some(&cf), Some(&cl)) = (calls.first(), calls.last())
                && 2 * cf >= last_hot_end_pt
                && inside(2 * cf)
            {
                let mut pts = vec![2 * cf];
                if req.iter().any(|&r| r > cl) && inside(2 * cl + 2) {
                    pts.push(2 * cl + 2);
                }
                return self.split_at(id, &pts);
            }
        }
        // If this bundle has uses inside a hotter loop than parts of its live range (e.g. a
        // depth-1 value also used in depth 2/3), peel off the coldest layer first (`target_depth
        // = min_span_depth + 1`) so enclosing hot loops keep the value in a register across both
        // outer and inner loops; if pressure persists, a subsequent split peels further inward.
        if max_req_depth > 0 && min_span_depth < max_req_depth {
            let target_depth = min_span_depth + 1;
            if let Some(hot_inst) = req.iter().copied().find(|&i| {
                self.a.depth[self.a.block_of_inst[i as usize] as usize] >= target_depth
            }) {
                let nb = self.a.block_insts.len();
                let mut hb_lo = self.a.block_of_inst[hot_inst as usize] as usize;
                let mut hb_hi = hb_lo;
                while hb_lo > 0 && self.a.depth[hb_lo - 1] >= target_depth {
                    hb_lo -= 1;
                }
                while hb_hi + 1 < nb && self.a.depth[hb_hi + 1] >= target_depth {
                    hb_hi += 1;
                }
                let mut pts = Vec::new();
                let lo = self.a.block_start_pt(hb_lo);
                let hi = self.a.block_end_pt(hb_hi);
                if inside(lo) {
                    pts.push(lo);
                }
                if inside(hi) {
                    pts.push(hi);
                }
                if !pts.is_empty() {
                    return self.split_at(id, &pts);
                }
            }
        }
        if let Some(b_start) = first_deep_b {
            let deep_start_pt = self.a.block_start_pt(b_start);
            let next_hot_req_pt = req
                .iter()
                .copied()
                .find(|&i| {
                    2 * i >= deep_start_pt
                        && self.a.depth[self.a.block_of_inst[i as usize] as usize] > 0
                })
                .map(|i| 2 * i)
                .unwrap_or(end);
            let mut b_end = b_start;
            let last_b = self.a.block_of_point(end.saturating_sub(1));
            for b in b_start..=last_b {
                if self.a.block_start_pt(b) >= next_hot_req_pt {
                    break;
                }
                if self.a.depth[b] > max_req_depth {
                    b_end = b;
                }
            }
            let mut pts = Vec::new();
            let lo = deep_start_pt;
            let hi = self.a.block_end_pt(b_end);
            if inside(lo) {
                pts.push(lo);
            }
            if inside(hi) {
                pts.push(hi);
            }
            if !pts.is_empty() {
                return self.split_at(id, &pts);
            }
        }
        // (a) Around calls.
        if self.crosses_call(id) {
            let calls: Vec<u32> = self
                .a
                .calls
                .iter()
                .copied()
                .filter(|&c| {
                    self.bundles[id as usize]
                        .ranges
                        .iter()
                        .any(|r| r.from <= 2 * c && 2 * c + 2 <= r.to)
                })
                .collect();
            if let (Some(&cf), Some(&cl)) = (calls.first(), calls.last()) {
                let mut pts = Vec::new();
                if req.iter().any(|&r| r < cf) && inside(2 * cf) {
                    pts.push(2 * cf);
                }
                if req.iter().any(|&r| r > cl) && inside(2 * cl + 2) {
                    pts.push(2 * cl + 2);
                }
                if !pts.is_empty() {
                    return self.split_at(id, &pts);
                }
            }
        }
        // (b) At loop-depth boundaries between consecutive register uses.
        // Avoid splitting an outer-loop live range right across a deeper inner loop when
        // both ends live at the same outer loop depth, as that shatters backedge coherence.
        let start_depth = self.a.depth[self.a.block_of_point(start)];
        let end_depth = self.a.depth[self.a.block_of_point(end.saturating_sub(1))];
        for w in req.windows(2) {
            let (ba, bc) = (
                self.a.block_of_inst[w[0] as usize] as usize,
                self.a.block_of_inst[w[1] as usize] as usize,
            );
            if ba != bc && self.a.depth[ba] != self.a.depth[bc] {
                if start_depth > 0
                    && start_depth == end_depth
                    && self.a.depth[ba].min(self.a.depth[bc]) >= start_depth
                {
                    continue;
                }
                let x = self.a.block_start_pt(bc);
                if inside(x) && x > 2 * w[0] {
                    return self.split_at(id, &[x]);
                }
            }
        }
        // (c) Before the first conflict on the register that stays free longest.
        let mut best: Option<u32> = None;
        for &p in cands {
            if let Some(c) = self.first_conflict(id, p) {
                best = Some(best.map_or(c, |b| b.max(c)));
            }
        }
        if let Some(c) = best {
            let x = c & !1;
            if inside(x) {
                // Skip shaving off a 1-instruction loop-header prefix for remat bundles.
                if !(all_remat && start_depth > 0 && x <= start + 2) {
                    return self.split_at(id, &[x]);
                }
            }
        }
        // (d) Isolate the first register use (skip for remat bundles inside loops to avoid
        // peeling single-use header fragments that force backedge remats).
        if all_remat && start_depth > 0 {
            return false;
        }
        let x = 2 * req[0] + 2;
        if inside(x) {
            return self.split_at(id, &[x]);
        }
        false
    }

    fn split_at(&mut self, id: u32, pts: &[u32]) -> bool {
        let ranges = std::mem::take(&mut self.bundles[id as usize].ranges);
        let mut frags: Vec<Vec<VRange>> = vec![Vec::new(); pts.len() + 1];
        for r in ranges {
            let mut from = r.from;
            while from < r.to {
                let k = pts.partition_point(|&x| x <= from);
                let to = if k < pts.len() { pts[k].min(r.to) } else { r.to };
                frags[k].push(VRange { from, to, vreg: r.vreg });
                from = to;
            }
        }
        let (class, group, hint) = {
            let b = &mut self.bundles[id as usize];
            b.state = BState::Dead;
            (b.class, b.group, b.hint)
        };
        for f in frags.into_iter().filter(|f| !f.is_empty()) {
            let nid = self.bundles.len() as u32;
            self.bundles.push(Bundle {
                ranges: f,
                class,
                group,
                hint,
                weight: 0,
                len: 0,
                minimal: false,
                state: BState::Unassigned,
            });
            self.refresh(nid);
            self.push(nid);
        }
        self.stats.splits += 1;
        true
    }

    /// Spills bundle `id`: its register-requiring points become minimal `+INF` bundles,
    /// everything else lives in the group's spill slot (or is rematerialized).
    fn spill(&mut self, id: u32) {
        self.stats.spills += 1;
        let a = self.a;
        let (class, group) = {
            let b = &self.bundles[id as usize];
            (b.class, b.group)
        };
        let mut pieces: Vec<VRange> = Vec::new();
        for r in &self.bundles[id as usize].ranges {
            let req = &a.vregs[r.vreg as usize].req;
            let s = req.partition_point(|q| q.to <= r.from);
            for q in &req[s..] {
                if q.from >= r.to {
                    break;
                }
                pieces.push(VRange {
                    from: q.from.max(r.from),
                    to: q.to.min(r.to),
                    vreg: r.vreg,
                });
            }
        }
        // Remaining (stack) ranges = bundle ranges minus pieces.
        let mut rest = Vec::new();
        let mut pi = 0;
        for r in &self.bundles[id as usize].ranges {
            let mut from = r.from;
            while pi < pieces.len() && pieces[pi].to <= r.to && pieces[pi].vreg == r.vreg && pieces[pi].from >= r.from {
                if pieces[pi].from > from {
                    rest.push(VRange { from, to: pieces[pi].from, vreg: r.vreg });
                }
                from = pieces[pi].to;
                pi += 1;
            }
            if from < r.to {
                rest.push(VRange { from, to: r.to, vreg: r.vreg });
            }
        }
        {
            let b = &mut self.bundles[id as usize];
            b.ranges = rest;
            b.state = BState::Spilled;
        }
        // Group pieces per instruction into minimal bundles.
        let mut i = 0;
        while i < pieces.len() {
            let inst = pieces[i].from / 2;
            let mut j = i;
            while j < pieces.len() && pieces[j].from / 2 == inst {
                j += 1;
            }
            let ranges: Vec<VRange> = pieces[i..j].to_vec();
            let hint = ranges
                .iter()
                .find_map(|r| a.vregs[r.vreg as usize].hint)
                .or(self.group_reg[group as usize]);
            let nid = self.bundles.len() as u32;
            self.bundles.push(Bundle {
                ranges,
                class,
                group,
                hint,
                weight: INF,
                len: 0,
                minimal: true,
                state: BState::Unassigned,
            });
            self.refresh(nid);
            self.push(nid);
            i = j;
        }
    }

    /// Registers of `class` free over the whole point range `[from, to)` (allocatable,
    /// caller-saved first), excluding `exclude`. Scratch registers are listed first.
    pub fn free_regs(&self, class: RegClass, from: u32, to: u32, exclude: &PRegSet) -> Vec<PReg> {
        let c = class.index();
        let mut out = Vec::new();
        for &p in self.info.scratch[c]
            .iter()
            .chain(&self.info.caller[c])
            .chain(&self.info.callee[c])
        {
            if self.info.alias_masks[p.index()].intersects(exclude) {
                continue;
            }
            let busy = self.info.aliases[p.index()].iter().any(|q| {
                self.res[q.index()].has_overlap(from, to)
                    || self.bmap[q.index()].has_overlap(from, to)
            });
            if !busy {
                out.push(p);
            }
        }
        out
    }
}

fn all_required(a: &Analysis, ranges: &[VRange]) -> bool {
    ranges.iter().all(|r| {
        a.vregs[r.vreg as usize]
            .req
            .iter()
            .any(|q| q.from <= r.from && r.to <= q.to)
    })
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::analyze;
    use crate::testing::{TFunc, test_env};
    use crate::types::Constraint::{AnyReg, Fixed};
    use crate::types::Operand::{Def, Use};
    use crate::types::RegClass::Gpr64;

    fn bundles_of(f: &crate::testing::TestFunc) -> Vec<Vec<u32>> {
        let env = test_env();
        let info = EnvInfo::new(&env);
        let a = analyze(f, &info).unwrap();
        let al = Allocator::new(&a, &info).unwrap();
        let mut out: Vec<Vec<u32>> = al
            .bundles
            .iter()
            .map(|b| {
                let mut v: Vec<u32> = b.ranges.iter().map(|r| r.vreg).collect();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn phi_and_copy_coalescing() {
        // b0: x0 = ; jump b1 ; b1: x = phi(x0, x1) ; use x ; br b2/b3
        // b2: x1 = copy(x) ; jump b1 ; b3: y = copy(x) ; use x, y (overlap: not coalesced)
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(1);
        let b2 = t.block(1);
        let b3 = t.block(0);
        let x0 = t.vreg(Gpr64);
        let x = t.vreg(Gpr64);
        let x1 = t.vreg(Gpr64);
        let y = t.vreg(Gpr64);
        t.inst(b0, vec![Def(x0, AnyReg)]);
        t.inst(b0, vec![]);
        t.inst(b1, vec![Use(x, AnyReg)]);
        t.mov(b2, x1, x);
        t.inst(b2, vec![]);
        t.mov(b3, y, x);
        t.inst(b3, vec![Use(x, AnyReg), Use(y, AnyReg)]);
        t.edge(b0, b1);
        t.edge(b1, b2);
        t.edge(b1, b3);
        t.edge(b2, b1);
        t.phi(b1, x, &[x0, x1]);
        let bs = bundles_of(&t.finish());
        assert!(bs.contains(&vec![x0.0, x.0, x1.0]), "phi input, phi and back-edge copy coalesce: {bs:?}");
        assert!(bs.contains(&vec![y.0]), "overlapping copy must not coalesce: {bs:?}");
    }

    #[test]
    fn conflicting_fixed_hints_block_copy_coalescing() {
        let mut t = TFunc::new();
        let b = t.block(0);
        let a = t.vreg(Gpr64);
        let c = t.vreg(Gpr64);
        t.inst(b, vec![Def(a, Fixed(PReg(1)))]);
        t.mov(b, c, a);
        t.inst(b, vec![Use(c, Fixed(PReg(2)))]);
        let bs = bundles_of(&t.finish());
        assert_eq!(bs, vec![vec![a.0], vec![c.0]]);
        // Without conflicting hints they merge.
        let mut t = TFunc::new();
        let b = t.block(0);
        let a = t.vreg(Gpr64);
        let c = t.vreg(Gpr64);
        t.inst(b, vec![Def(a, AnyReg)]);
        t.mov(b, c, a);
        t.inst(b, vec![Use(c, Fixed(PReg(2)))]);
        assert_eq!(bundles_of(&t.finish()), vec![vec![a.0, c.0]]);
    }

    #[test]
    fn spill_weights_follow_loop_depth_and_remat() {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(2);
        let cold = t.vreg(Gpr64);
        let hot = t.vreg(Gpr64);
        let k = t.remat_vreg(Gpr64, crate::types::RematKind::ConstInt(1));
        t.inst(b0, vec![Def(cold, AnyReg), Def(hot, AnyReg), Def(k, AnyReg)]);
        t.inst(b0, vec![]);
        t.edge(b0, b1);
        t.inst(b1, vec![Use(hot, AnyReg), Use(k, AnyReg)]);
        t.inst(b1, vec![Use(cold, AnyReg), Use(hot, AnyReg), Use(k, AnyReg)]);
        let f = t.finish();
        let env = test_env();
        let info = EnvInfo::new(&env);
        let a = analyze(&f, &info).unwrap();
        let al = Allocator::new(&a, &info).unwrap();
        let w = |v: VReg| al.bundles.iter().find(|b| b.ranges[0].vreg == v.0).unwrap().weight;
        assert!(w(hot) > w(cold), "hot loop uses weigh more");
        assert!(w(k) < w(hot), "remat factor 0.25 makes constants cheaper to spill");
    }

    #[test]
    fn remat_kind_weights_and_depth_weighted_fixed_hints() {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(2);
        let k_int = t.remat_vreg(Gpr64, RematKind::ConstInt(7));
        let k_slot = t.remat_vreg(Gpr64, RematKind::StackSlotAddr(0));
        let k_glob = t.remat_vreg(Gpr64, RematKind::GlobalAddr(1));
        let non_remat = t.vreg(Gpr64);
        let hinted = t.vreg(Gpr64);
        t.inst(
            b0,
            vec![
                Def(k_int, AnyReg),
                Def(k_slot, AnyReg),
                Def(k_glob, AnyReg),
                Def(non_remat, AnyReg),
                Def(hinted, Fixed(PReg(1))),
            ],
        );
        t.inst(b0, vec![]);
        t.edge(b0, b1);
        t.inst(
            b1,
            vec![
                Use(k_int, AnyReg),
                Use(k_slot, AnyReg),
                Use(k_glob, AnyReg),
                Use(non_remat, AnyReg),
                Use(hinted, Fixed(PReg(2))),
            ],
        );
        let f = t.finish();
        let env = test_env();
        let info = EnvInfo::new(&env);
        let a = analyze(&f, &info).unwrap();
        assert_eq!(a.vregs[hinted.index()].hint, Some(PReg(2)));
        let al = Allocator::new(&a, &info).unwrap();
        let w = |v: VReg| al.bundles.iter().find(|b| b.ranges[0].vreg == v.0).unwrap().weight;
        assert!(w(k_int) < w(k_slot), "const int cheaper than stack slot addr");
        assert!(w(k_slot) < w(k_glob), "stack slot addr cheaper than global addr");
        assert!(w(k_glob) < w(non_remat), "global addr cheaper than non-remat");
    }

    #[test]
    fn hot_loop_phi_coalesces_despite_cold_exit_hint_and_verifies() {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(1);
        let b2 = t.block(1);
        let b3 = t.block(0);
        let x0 = t.vreg(Gpr64);
        let x = t.vreg(Gpr64);
        let x1 = t.vreg(Gpr64);
        t.inst(b0, vec![Def(x0, AnyReg)]);
        t.inst(b0, vec![]);
        t.inst(b1, vec![Use(x, AnyReg)]);
        // Hot backedge input has a loop-depth-1 fixed hint, while `x` only has a cold depth-0 exit hint.
        t.inst(b2, vec![Def(x1, Fixed(PReg(2)))]);
        t.inst(b2, vec![]);
        t.inst(b3, vec![Use(x, Fixed(PReg(0)))]);
        t.edge(b0, b1);
        t.edge(b1, b2);
        t.edge(b1, b3);
        t.edge(b2, b1);
        t.phi(b1, x, &[x0, x1]);
        let f = t.finish();
        let bs = bundles_of(&f);
        assert!(
            bs.contains(&vec![x0.0, x.0, x1.0]),
            "hot loop backedge should override colder exit hint: {bs:?}"
        );
        let env = test_env();
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();
    }

    #[test]
    fn const_remat_under_loop_pressure_does_not_shatter_backedge() {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(1);
        let b2 = t.block(1);
        let b3 = t.block(0);
        // Occupy all allocatable regs with hot loop-carried values while a const remat
        // is also live across the loop.
        let k = t.remat_vreg(Gpr64, RematKind::ConstInt(42));
        let mut init_vs = Vec::new();
        let mut phi_vs = Vec::new();
        for _ in 0..8 {
            init_vs.push(t.vreg(Gpr64));
            phi_vs.push(t.vreg(Gpr64));
        }
        t.inst(b0, vec![Def(k, AnyReg)]);
        for &v in &init_vs {
            t.inst(b0, vec![Def(v, AnyReg)]);
        }
        t.inst(b0, vec![]);
        // Use the 8 loop-carried phis and `k` across separate instructions so no single
        // instruction demands more simultaneous registers than `test_env()` has.
        t.inst(
            b1,
            vec![
                Use(k, AnyReg),
                Use(phi_vs[0], AnyReg),
                Use(phi_vs[1], AnyReg),
                Use(phi_vs[2], AnyReg),
            ],
        );
        t.inst(
            b1,
            vec![
                Use(phi_vs[3], AnyReg),
                Use(phi_vs[4], AnyReg),
                Use(phi_vs[5], AnyReg),
                Use(phi_vs[6], AnyReg),
            ],
        );
        t.inst(b1, vec![Use(k, AnyReg), Use(phi_vs[7], AnyReg)]);
        t.inst(b2, vec![]);
        t.inst(b3, vec![Use(phi_vs[0], AnyReg)]);
        t.edge(b0, b1);
        t.edge(b1, b2);
        t.edge(b1, b3);
        t.edge(b2, b1);
        for (&iv, &pv) in init_vs.iter().zip(&phi_vs) {
            t.phi(b1, pv, &[iv, pv]);
        }
        let f = t.finish();
        let env = test_env();
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();
    }

    #[test]
    fn outer_loop_vreg_passes_through_deeper_loop_without_inner_backedge_reloads() {
        let mut t = TFunc::new();
        let [b0, b1, b2, b2_skip, b3, b3_back, b4, b4_back, b5, b6] =
            [0, 1, 2, 2, 2, 2, 1, 1, 0, 0].map(|depth| t.block(depth));

        let outer = t.vreg(Gpr64);
        // Saturate all 4 callee-saved regs in test_env() inside the depth-2 loop.
        let inner_pairs: [(VReg, VReg); 4] = std::array::from_fn(|_| (t.vreg(Gpr64), t.vreg(Gpr64)));
        t.inst(b0, vec![Def(outer, AnyReg)]);
        for &(iv, _) in &inner_pairs {
            t.inst(b0, vec![Def(iv, AnyReg)]);
        }
        t.inst(b0, vec![]);
        // Outer loop uses `outer`, then enters depth-2 inner loop.
        t.inst(b1, vec![Use(outer, AnyReg)]);
        t.inst(b1, vec![]);
        // Depth-2 inner loop uses all 4 hot inner_phis, never touches `outer`.
        t.inst(
            b2,
            inner_pairs.iter().map(|&(_, pv)| Use(pv, AnyReg)).collect(),
        );
        for bb in [b2, b2_skip, b3, b3_back] {
            t.inst(bb, vec![]);
        }
        // Outer latch uses `outer`.
        t.inst(b4, vec![Use(outer, AnyReg)]);
        for bb in [b4, b4_back] {
            t.inst(bb, vec![]);
        }
        // Sunk cold block calls (clobbers caller-saved regs) and jumps back to b3.
        t.call(b5, vec![]);
        t.inst(b5, vec![]);
        t.inst(b6, vec![Use(outer, AnyReg)]);

        for (src, dst) in [
            (b0, b1),
            (b1, b2),
            (b2, b2_skip),
            (b2_skip, b3),
            (b2, b5),
            (b5, b3),
            (b3, b3_back),
            (b3_back, b2),
            (b3, b4),
            (b4, b4_back),
            (b4_back, b1),
            (b4, b6),
        ] {
            t.edge(src, dst);
        }
        for &(iv, pv) in &inner_pairs {
            t.phi(b2, pv, &[iv, pv]);
        }

        let f = t.finish();
        let env = test_env();
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();
        // No reload should be emitted inside the depth-2 inner loop (`b2` or `b3`).
        use crate::func::MachineFunc;
        let b2_range = f.block_insts(b2);
        let b3_range = f.block_insts(b3);
        let inner_reloads = out
            .edits
            .iter()
            .filter(|e| {
                let inst = e.point.0 / 2;
                matches!(e.edit, crate::Edit::Reload { .. })
                    && ((inst >= b2_range.start.0 && inst < b2_range.end.0)
                        || (inst >= b3_range.start.0 && inst < b3_range.end.0))
            })
            .count();
        assert_eq!(
            inner_reloads, 0,
            "outer-loop vreg must not reload inside deeper loop: {:?}",
            out.edits
        );
    }

    #[test]
    fn lazy_cold_spill_keeps_hot_loop_free_of_spills_and_verifies() {
        let mut t = TFunc::new();
        let b_entry = t.block(0);
        let b_hdr = t.block(1);
        let b_back = t.block(1);
        let b_cold = t.block(0);
        let b_exit = t.block(0);

        // Pressure all GPRs across a loop whose outer exit has a call clobbering caller-saved regs.
        let vals: [VReg; 6] = std::array::from_fn(|_| t.vreg(Gpr64));
        for &v in &vals {
            t.inst(b_entry, vec![Def(v, AnyReg)]);
        }
        t.inst(b_entry, vec![]);
        t.inst(b_hdr, vals.iter().map(|&v| Use(v, AnyReg)).collect());
        t.inst(b_hdr, vec![]);
        t.inst(b_back, vec![]);
        // Cold block calls and uses all values afterward.
        t.call(b_cold, vec![]);
        t.inst(b_cold, vals.iter().map(|&v| Use(v, AnyReg)).collect());
        t.inst(b_cold, vec![]);
        t.inst(b_exit, vec![Use(vals[0], AnyReg)]);

        t.edge(b_entry, b_hdr);
        t.edge(b_hdr, b_back);
        t.edge(b_back, b_hdr);
        t.edge(b_hdr, b_cold);
        t.edge(b_cold, b_exit);

        let f = t.finish();
        let env = test_env();
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();

        use crate::func::MachineFunc;
        let hdr_range = f.block_insts(b_hdr);
        let loop_spills_or_reloads = out
            .edits
            .iter()
            .filter(|e| {
                let inst = e.point.0 / 2;
                matches!(e.edit, crate::Edit::Spill { .. } | crate::Edit::Reload { .. })
                    && inst >= hdr_range.start.0
                    && inst < hdr_range.end.0
            })
            .count();
        assert_eq!(
            loop_spills_or_reloads, 0,
            "hot loop must have zero spills/reloads when only cold exit clobbers caller-saved regs: {:?}",
            out.edits
        );
    }

    #[test]
    fn global_addr_loop_weight_keeps_table_ptr_in_register_across_loop() {
        let mut t = TFunc::new();
        let b_entry = t.block(0);
        let b_loop = t.block(1);
        let b_back = t.block(1);
        let b_exit = t.block(0);

        // `g_loop` is a rematerializable GlobalAddr used inside `b_loop` (depth 1).
        // `c_loop` is a rematerializable ConstInt also used inside `b_loop` (depth 1).
        // Plus 5 ordinary vregs live across the loop to create tight register pressure
        // (test_env has 6 GPRs: r0..r5). `g_loop` (scale 896) must outrank `c_loop` (scale 16)
        // and stay in a register across `b_loop` without inner-loop rematerialization.
        let g_loop = t.remat_vreg(Gpr64, RematKind::GlobalAddr(42));
        let c_loop = t.remat_vreg(Gpr64, RematKind::ConstInt(0x1234));
        let live: [VReg; 5] = std::array::from_fn(|_| t.vreg(Gpr64));

        t.inst(b_entry, vec![Def(g_loop, AnyReg)]);
        t.inst(b_entry, vec![Def(c_loop, AnyReg)]);
        for &v in &live {
            t.inst(b_entry, vec![Def(v, AnyReg)]);
        }
        t.inst(b_entry, vec![]);

        // Loop body uses `g_loop`, `c_loop`, and all 5 ordinary vregs (total 7 > 6 GPRs).
        t.inst(b_loop, vec![Use(g_loop, AnyReg)]);
        t.inst(b_loop, vec![Use(c_loop, AnyReg)]);
        for &v in &live {
            t.inst(b_loop, vec![Use(v, AnyReg)]);
        }
        t.inst(b_loop, vec![]);
        t.inst(b_back, vec![]);

        t.inst(b_exit, vec![Use(live[0], AnyReg)]);

        t.edge(b_entry, b_loop);
        t.edge(b_loop, b_back);
        t.edge(b_back, b_loop);
        t.edge(b_loop, b_exit);

        let f = t.finish();
        let env = test_env();
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();

        use crate::func::MachineFunc;
        let loop_range = f.block_insts(b_loop);
        let loop_global_remats = out
            .edits
            .iter()
            .filter(|e| {
                let inst = e.point.0 / 2;
                matches!(e.edit, crate::Edit::Remat { kind: RematKind::GlobalAddr(42), .. })
                    && inst >= loop_range.start.0
                    && inst < loop_range.end.0
            })
            .count();
        assert_eq!(
            loop_global_remats, 0,
            "loop-used GlobalAddr must not be evicted/rematerialized inside loop: {:?}",
            out.edits
        );
    }

    #[test]
    fn const_zero_one_coalescing_allows_non_loop_call_free_and_blocks_loop_or_call() {
        // 1. Positive: non-loop, call-free `ConstInt(0)` coalesces into copy target.
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let c0 = t.remat_vreg(Gpr64, RematKind::ConstInt(0));
        let v = t.vreg(Gpr64);
        t.inst(b0, vec![Def(c0, AnyReg)]);
        t.mov(b0, v, c0);
        t.inst(b0, vec![Use(v, Fixed(PReg(0)))]);
        let f = t.finish();
        let bs = bundles_of(&f);
        assert!(bs.contains(&vec![c0.0, v.0]), "non-loop call-free ConstInt(0) should coalesce: {bs:?}");
        let env = test_env();
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();

        // 2. Positive: non-loop, call-free `ConstInt(1)` coalesces into merge phi.
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(0);
        let b2 = t.block(0);
        let b3 = t.block(0);
        let c1 = t.remat_vreg(Gpr64, RematKind::ConstInt(1));
        let y = t.vreg(Gpr64);
        let p = t.vreg(Gpr64);
        t.inst(b0, vec![]);
        t.inst(b1, vec![Def(c1, AnyReg)]);
        t.inst(b1, vec![]);
        t.inst(b2, vec![Def(y, AnyReg)]);
        t.inst(b2, vec![]);
        t.inst(b3, vec![Use(p, Fixed(PReg(0)))]);
        t.inst(b3, vec![]);
        t.edge(b0, b1);
        t.edge(b0, b2);
        t.edge(b1, b3);
        t.edge(b2, b3);
        t.phi(b3, p, &[c1, y]);
        let f = t.finish();
        let bs = bundles_of(&f);
        assert!(
            bs.iter().any(|b| b.contains(&c1.0) && b.contains(&p.0)),
            "non-loop call-free ConstInt(1) phi should coalesce: {bs:?}"
        );
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();

        // 3. Negative: `ConstInt(0)` must NOT coalesce into a loop-carried phi.
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(1);
        let b2 = t.block(1);
        let b3 = t.block(0);
        let c0 = t.remat_vreg(Gpr64, RematKind::ConstInt(0));
        let p = t.vreg(Gpr64);
        let p_next = t.vreg(Gpr64);
        t.inst(b0, vec![Def(c0, AnyReg)]);
        t.inst(b0, vec![]);
        t.inst(b1, vec![Use(p, AnyReg)]);
        t.inst(b1, vec![]);
        t.inst(b2, vec![Def(p_next, AnyReg)]);
        t.inst(b2, vec![]);
        t.inst(b3, vec![Use(p, AnyReg)]);
        t.inst(b3, vec![]);
        t.edge(b0, b1);
        t.edge(b1, b2);
        t.edge(b1, b3);
        t.edge(b2, b1);
        t.phi(b1, p, &[c0, p_next]);
        let bs = bundles_of(&t.finish());
        assert!(bs.contains(&vec![c0.0]), "ConstInt(0) must not coalesce into loop phi: {bs:?}");

        // 4. Negative: `ConstInt(0)` crossing a call must NOT coalesce.
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let c0 = t.remat_vreg(Gpr64, RematKind::ConstInt(0));
        let v = t.vreg(Gpr64);
        t.inst(b0, vec![Def(c0, AnyReg)]);
        t.call(b0, vec![]);
        t.mov(b0, v, c0);
        t.inst(b0, vec![Use(v, AnyReg)]);
        let bs = bundles_of(&t.finish());
        assert_eq!(bs, vec![vec![c0.0], vec![v.0]], "ConstInt(0) crossing call must not coalesce: {bs:?}");

        // 5. Negative: non-0/1 constant must NOT coalesce into non-remat copy target.
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let c42 = t.remat_vreg(Gpr64, RematKind::ConstInt(42));
        let v = t.vreg(Gpr64);
        t.inst(b0, vec![Def(c42, AnyReg)]);
        t.mov(b0, v, c42);
        t.inst(b0, vec![Use(v, AnyReg)]);
        let bs = bundles_of(&t.finish());
        assert_eq!(bs, vec![vec![c42.0], vec![v.0]], "ConstInt(42) must not coalesce: {bs:?}");
    }

    #[test]
    fn non_loop_trivial_const_crossing_call_avoids_csr_and_unassign_clears_dirty_csr() {
        // 1. Non-loop `ConstInt(5)` live across a call must rematerialize without dirtying a CSR.
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let c5 = t.remat_vreg(Gpr64, RematKind::ConstInt(5));
        t.inst(b0, vec![Def(c5, AnyReg)]);
        t.call(b0, vec![]);
        t.inst(b0, vec![Use(c5, Fixed(PReg(0)))]);
        t.call(b0, vec![]);
        t.inst(b0, vec![Use(c5, Fixed(PReg(0)))]);
        let f = t.finish();
        let env = test_env();
        let out = crate::allocate(&f, &env).unwrap();
        crate::verify::verify(&f, &env, &out).unwrap();
        assert!(
            out.clobbered_callee_saved.is_empty(),
            "non-loop trivial const crossing call must not allocate a CSR: {:?}",
            out.clobbered_callee_saved
        );

        // 2. Unassigning the sole bundle on a high CSR clears `dirty_callee` so later
        //    call-crossing bundles pack compactly from `callee[0]`.
        let info = EnvInfo::new(&env);
        let mut t2 = TFunc::new();
        let b = t2.block(0);
        let v = t2.vreg(Gpr64);
        t2.inst(b, vec![Def(v, AnyReg)]);
        t2.call(b, vec![]);
        t2.inst(b, vec![Use(v, AnyReg)]);
        let f2 = t2.finish();
        let a2 = analyze(&f2, &info).unwrap();
        let mut al = Allocator::new(&a2, &info).unwrap();
        let high_csr = *info.callee[RegClass::Gpr64.index()].last().unwrap();
        let low_csr = info.callee[RegClass::Gpr64.index()][0];
        assert_ne!(high_csr, low_csr);
        al.assign(0, high_csr);
        assert!(al.dirty_callee.contains(high_csr));
        al.unassign(0);
        assert!(
            !al.dirty_callee.contains(high_csr),
            "evicting sole bundle on high CSR must clear dirty_callee"
        );
        let mut cands = Vec::new();
        al.candidates_into(0, &mut cands);
        assert_eq!(cands[0], low_csr, "call-crossing bundle must prefer lowest CSR: {cands:?}");
    }
}
