//! Bundle formation (coalescing, spec 05 §3.2) and the priority-ordered allocation
//! loop with eviction, live-range splitting and spilling (spec 05 §3.3).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::analysis::{Analysis, NONE, block_weight};
use crate::env::EnvInfo;
use crate::error::RegallocError;
use crate::output::AllocStats;
use crate::types::{Inst, PReg, PRegSet, RegClass, RematKind, VReg};

/// Spill weight of non-evictable minimal bundles.
pub(crate) const INF: u64 = u64::MAX;

/// Registers with more hinted bundles than this take whoever comes first.
const MAX_HINTED: usize = 64;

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
    /// The bundles hinted to each register.
    hinted: Vec<Vec<u32>>,
    dirty_callee: PRegSet,
    group_reg: Vec<Option<PReg>>,
    group_reg_count: Vec<u32>,
    group_spilled: Vec<bool>,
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
            hinted: vec![Vec::new(); PReg::NUM],
            dirty_callee: PRegSet::empty(),
            group_reg: Vec::new(),
            group_reg_count: Vec::new(),
            group_spilled: Vec::new(),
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
                    } else if !(q != r.reg && (owner == NONE || r.owner == NONE)) {
                        // Exact `CallClobberSet` reservations (`owner == NONE`) only clobber
                        // their own register `r.reg`, never narrower preserved aliases (e.g.
                        // Win64 calls clobbering `ymm6..15` while preserving `xmm6..15`).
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
            // coalesce into a non-loop, call-free copy/phi bundle outside loops (`edge_w <= 1`).
            if !force && const_remat[ix] != const_remat[iy] {
                let (c_root, v_root) = if const_remat[ix] { (ix, iy) } else { (iy, ix) };
                let allow_const01 = edge_w <= 1
                    && const_01[c_root]
                    && is_single_block(&rr[c_root])
                    && range_non_loop_call_free(&rr[c_root])
                    && range_non_loop_call_free(&rr[v_root]);
                if !allow_const01 {
                    return false;
                }
            }
            if !force && matches!((hint[ix], hint[iy]), (Some(p), Some(q)) if p != q) {
                // Only a strictly hotter edge can override the lower-priority hint.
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
        // 2. Phi edges (prioritizing loop-carried backedges), 3. pure copies,
        // 4. zero-extending copies; each by descending frequency.
        let mut cands: Vec<(u8, Reverse<u64>, u32, VReg, VReg)> = Vec::new();
        let mut seq = 0u32;
        for bi in 0..a.block_insts.len() {
            let b_depth = a.depth[bi];
            for (k, ins) in a.phi_edges[bi].iter().enumerate() {
                let p = a.preds[bi][k] as usize;
                let base_w = block_weight(a.depth[p], a.cold[p] || a.cold[bi]);
                // Boost loop-carried backedge phi edges so inner loops coalesce first
                // and receive strongest soft register affinity when non-coalescable.
                let w = if b_depth > 0 && a.depth[p] >= b_depth && p >= bi {
                    base_w.saturating_mul(4)
                } else {
                    base_w
                };
                for &(d, u) in ins {
                    cands.push((0, Reverse(w), seq, u, d));
                    seq += 1;
                }
            }
        }
        for &(d, s, i) in &a.moves {
            let bi = a.block_of_inst[i as usize] as usize;
            let w = block_weight(a.depth[bi], a.cold[bi]);
            cands.push((1, Reverse(w), seq, d, s));
            seq += 1;
        }
        for &(d, s, i) in &a.zext_moves {
            let bi = a.block_of_inst[i as usize] as usize;
            let w = block_weight(a.depth[bi], a.cold[bi]);
            cands.push((2, Reverse(w), seq, d, s));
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
        self.group_reg_count = vec![0; self.bundles.len()];
        self.group_spilled = vec![false; self.bundles.len()];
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
        let mut cold_sum = 0u64;
        let mut all_remat = true;
        let mut all_cheap_recompute = !b.ranges.is_empty();
        let mut remat_scale = 16u64;
        for r in &b.ranges {
            let vi = &a.vregs[r.vreg as usize];
            if !vi.cheap_recompute {
                all_cheap_recompute = false;
            }
            let s = vi.occ.partition_point(|o| o.0 < r.from);
            let e = vi.occ.partition_point(|o| o.0 < r.to);
            let mut has_loop_occ = false;
            sum = sum.saturating_add(
                vi.occ[s..e]
                    .iter()
                    .map(|o| {
                        let bi = a.block_of_point(o.0);
                        if a.cold[bi] {
                            cold_sum = cold_sum.saturating_add(o.1);
                            return 0;
                        }
                        let d = a.depth[bi].min(5);
                        if d > 0 {
                            has_loop_occ = true;
                        }
                        let mut w = o.1.saturating_mul(10u64.pow(d));
                        // In wide switch/dispatch loops, down-weight single-arm occurrences
                        // and boost dispatch-header occurrences so live-through loop state
                        // stays in registers across arms.
                        let arm_div = a.dispatch_arm_div[bi];
                        if arm_div > 1 {
                            w = (w / arm_div).max(1);
                        } else if a.is_dispatch_header[bi] {
                            w = w.saturating_mul(2);
                        }
                        w
                    })
                    .fold(0u64, u64::saturating_add),
            );
            match vi.remat {
                Some(RematKind::ConstInt(c))
                    if has_loop_occ && c > u64::from(u32::MAX) && i32::try_from(c as i64).is_err() =>
                {
                    let crosses = a.calls.partition_point(|&ci| 2 * ci < r.from);
                    let r_crosses_call =
                        crosses < a.calls.len() && 2 * a.calls[crosses] + 2 <= r.to;
                    remat_scale = remat_scale.max(if !r_crosses_call { 512 } else { 256 });
                }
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
                    let crosses = a.calls.partition_point(|&c| 2 * c < r.from);
                    let r_crosses_call =
                        crosses < a.calls.len() && 2 * a.calls[crosses] + 2 <= r.to;
                    let g_scale = if has_loop_occ && !r_crosses_call { 896 } else { 128 };
                    remat_scale = remat_scale.max(g_scale);
                }
                None => {
                    all_remat = false;
                }
            }
        }
        let scale = if all_remat {
            remat_scale
        } else if all_cheap_recompute {
            384
        } else {
            1024
        };
        // Sublinear length denominator prevents long outer-loop carried values from
        // being starved orders of magnitude below 1-instruction temporaries.
        let denom = isqrt_u64(u64::from(b.len.max(1))).max(1);
        let mut weight = sum.saturating_mul(scale) / denom;
        if cold_sum != 0 {
            // Discount each cold occurrence, including those in mixed bundles.
            // All scales are multiples of 16. Round up to keep cold uses positive.
            weight = weight.saturating_add(cold_sum.saturating_mul(scale / 16).div_ceil(denom));
        }
        b.weight = weight.min(INF - 1);
    }

    fn push(&mut self, id: u32) {
        let b = &self.bundles[id as usize];
        if let Some(p) = b.hint
            && !b.minimal
            && self.hinted[p.index()].len() <= MAX_HINTED
            && !self.hinted[p.index()].contains(&id)
        {
            self.hinted[p.index()].push(id);
        }
        let key = (b.minimal, b.weight, b.hint.is_some(), b.len, Reverse(id));
        self.heap.push((key, id));
    }

    fn probe(&self, id: u32, p: PReg, out: &mut Vec<u32>) -> Probe {
        out.clear();
        let b = &self.bundles[id as usize];
        for &q in &self.info.aliases[p.index()] {
            for r in &b.ranges {
                if overlapping(&self.res[q.index()], r.from, r.to)
                    .any(|(_, _, owner)| owner != r.vreg && (q == p || owner != NONE))
                {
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
        self.is_free_over(&self.bundles[id as usize].ranges, p)
    }

    fn is_free_over(&self, ranges: &[VRange], p: PReg) -> bool {
        self.info.aliases[p.index()].iter().all(|&q| {
            let bm = &self.bmap[q.index()];
            let rm = &self.res[q.index()];
            ranges.iter().all(|r| {
                !bm.has_overlap(r.from, r.to)
                    && overlapping(rm, r.from, r.to)
                        .all(|(_, _, owner)| owner == r.vreg || (q != p && owner == NONE))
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
                let res = overlapping(&self.res[q.index()], r.from, r.to)
                    .filter(|&(_, _, o)| o != r.vreg && (q == p || o != NONE));
                for (from, _, _) in res.chain(overlapping(&self.bmap[q.index()], r.from, r.to)) {
                    let pt = from.max(r.from);
                    best = Some(best.map_or(pt, |x| x.min(pt)));
                }
            }
        }
        best
    }

    fn is_remat_bundle(&self, id: u32) -> bool {
        let r = &self.bundles[id as usize].ranges;
        !r.is_empty() && r.iter().all(|x| self.a.vregs[x.vreg as usize].remat.is_some())
    }

    fn crosses_call(&self, id: u32) -> bool {
        self.first_crossed_call(id).is_some()
    }

    fn first_crossed_call(&self, id: u32) -> Option<u32> {
        let calls = self.a.full_calls(self.bundles[id as usize].class);
        self.bundles[id as usize].ranges.iter().find_map(|r| {
            let k = calls.partition_point(|&c| 2 * c < r.from);
            calls.get(k).copied().filter(|&c| 2 * c + 2 <= r.to)
        })
    }

    // Search from both ends of the sorted ranges, skipping calls in lifetime holes.
    // Splitting only needs the two endpoints, even for a long tail of calls.
    fn crossed_call_bounds(&self, id: u32) -> Option<(u32, u32)> {
        let first = self.first_crossed_call(id)?;
        let calls = self.a.full_calls(self.bundles[id as usize].class);
        let last = self.bundles[id as usize].ranges.iter().rev().find_map(|r| {
            let k = calls.partition_point(|&c| 2 * c + 2 <= r.to);
            calls[..k].last().copied().filter(|&c| r.from <= 2 * c)
        })?;
        Some((first, last))
    }

    fn max_req_depth(&self, id: u32) -> u32 {
        let mut max_d = 0u32;
        for r in &self.bundles[id as usize].ranges {
            let req = &self.a.vregs[r.vreg as usize].req;
            let s = req.partition_point(|q| q.to <= r.from);
            for q in &req[s..] {
                if q.from >= r.to {
                    break;
                }
                let d = self.a.depth[self.a.block_of_point(q.from.max(r.from))];
                if d > max_d {
                    max_d = d;
                }
            }
        }
        max_d
    }

    fn max_crossed_call_depth(&self, id: u32) -> Option<u32> {
        let calls = self.a.full_calls(self.bundles[id as usize].class);
        let mut max_d: Option<u32> = None;
        for r in &self.bundles[id as usize].ranges {
            let mut k = calls.partition_point(|&c| 2 * c < r.from);
            while k < calls.len() && 2 * calls[k] + 2 <= r.to {
                let d = self.a.depth[self.a.block_of_inst[calls[k] as usize] as usize];
                max_d = Some(max_d.map_or(d, |cur| cur.max(d)));
                k += 1;
            }
        }
        max_d
    }

    /// Split points isolating every call-free inner-loop (`depth >= min_hot_depth`)
    /// region where bundle `id` has register-requiring uses.
    fn inner_loop_call_free_split_pts(&self, id: u32, min_hot_depth: u32) -> Vec<u32> {
        let ranges = &self.bundles[id as usize].ranges;
        if ranges.is_empty() {
            return Vec::new();
        }
        let start = ranges[0].from;
        let end = ranges[ranges.len() - 1].to;
        let nb = self.a.block_insts.len();
        let mut pts = Vec::new();
        for r in ranges {
            let req = &self.a.vregs[r.vreg as usize].req;
            let s = req.partition_point(|q| q.to <= r.from);
            for q in &req[s..] {
                if q.from >= r.to {
                    break;
                }
                let b = self.a.block_of_point(q.from.max(r.from));
                if self.a.depth[b] < min_hot_depth {
                    continue;
                }
                let mut lo = b;
                while lo > 0 && self.a.depth[lo - 1] >= min_hot_depth {
                    lo -= 1;
                }
                let mut hi = b;
                while hi + 1 < nb && self.a.depth[hi + 1] >= min_hot_depth {
                    hi += 1;
                }
                let lo_pt = self.a.block_start_pt(lo);
                let hi_pt = self.a.block_end_pt(hi);
                if start < lo_pt && lo_pt < end {
                    pts.push(lo_pt);
                }
                if start < hi_pt && hi_pt < end {
                    pts.push(hi_pt);
                }
            }
        }
        pts.sort_unstable();
        pts.dedup();
        pts
    }

    /// Returns whether the bundle crosses a full call for its register class.
    fn candidates_into(&self, id: u32, out: &mut Vec<PReg>) -> bool {
        out.clear();
        let b = &self.bundles[id as usize];
        let c = b.class.index();
        let alloc = self.info.allocatable[c];
        let add = |p: PReg, out: &mut Vec<PReg>| {
            if alloc.contains(p) && !out.contains(&p) {
                out.push(p);
            }
        };
        let crosses = self.crosses_call(id);
        if let Some(h) = b.hint {
            add(h, out);
        }
        if let Some(g) = self.group_reg[b.group as usize] {
            add(g, out);
        }
        if let Some(affs) = self.affinity.get(b.group as usize) {
            for &(partner_group, _) in affs {
                if let Some(p) = self.group_reg.get(partner_group as usize).and_then(|&x| x)
                    && (crosses || !self.info.callee_saved.contains(p))
                {
                    add(p, out);
                }
            }
        }
        let callee = &self.info.callee[c];
        let dirty = callee.iter().copied().filter(|p| self.dirty_callee.contains(*p));
        let fresh = callee.iter().copied().filter(|p| !self.dirty_callee.contains(*p));
        if crosses {
            dirty.chain(fresh).chain(self.info.caller[c].iter().copied()).for_each(|p| add(p, out));
        } else {
            self.info.caller[c].iter().copied().chain(dirty).chain(fresh).for_each(|p| add(p, out));
        }
        crosses
    }

    fn is_trivial_remat_no_loop_uses(&self, id: u32) -> bool {
        let a = self.a;
        let b = &self.bundles[id as usize];
        !b.ranges.is_empty()
            && b.ranges.iter().all(|r| {
                let vi = &a.vregs[r.vreg as usize];
                let s = vi.occ.partition_point(|o| o.0 < r.from);
                let e = vi.occ.partition_point(|o| o.0 < r.to);
                let occs = &vi.occ[s..e];
                let cheap = match vi.remat {
                    Some(RematKind::ConstInt(v)) => v <= 0xffff || (!v) <= 0xffff,
                    Some(RematKind::ConstF32(0) | RematKind::ConstF64(0)) => true,
                    // Outside loops, rematerializing a 1-2 use FP constant from the RIP
                    // pool is strictly cheaper than saving+restoring a callee-saved XMM/FPR.
                    Some(RematKind::ConstF32(_) | RematKind::ConstF64(_)) => occs.len() <= 3,
                    Some(RematKind::ConstVecByte(_)) => true,
                    _ => false,
                };
                cheap && occs.iter().all(|o| a.depth[a.block_of_point(o.0)] == 0)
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
        if !b.minimal {
            let g = b.group as usize;
            if self.group_reg[g] == Some(p) {
                self.group_reg_count[g] = self.group_reg_count[g].saturating_add(1);
            } else {
                self.group_reg[g] = Some(p);
                self.group_reg_count[g] = 1;
            }
        }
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
            if !b.minimal && self.group_reg[g] == Some(p) {
                self.group_reg_count[g] = self.group_reg_count[g].saturating_sub(1);
                if self.group_reg_count[g] == 0 {
                    self.group_reg[g] = None;
                }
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

    fn needs_register(&self, r: &VRange) -> bool {
        let req = &self.a.vregs[r.vreg as usize].req;
        let first = req.partition_point(|q| q.to <= r.from);
        req.get(first).is_some_and(|q| q.from < r.to)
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
            let id_crosses = self.candidates_into(id, &mut cands);
            // A split-created live-through hole with zero register-requiring uses should only stay
            // in its group's existing register if free; otherwise leave it on the stack so we never
            // reload dead-in-loop values on every loop iteration or steal regs from hot loop values.
            if id >= self.num_groups && !self.bundles[id as usize].minimal {
                let has_req = self.bundles[id as usize].ranges.iter().any(|r| self.needs_register(r));
                if !has_req {
                    let group = self.bundles[id as usize].group as usize;
                    let hint = self.bundles[id as usize].hint;
                    // Prefer the group's existing register (or fixed hint / affinity partner
                    // register) whenever free over the hole so split fragments avoid spurious
                    // reloads across live-through dispatch-loop holes.
                    let mut chosen = None;
                    if !self.group_spilled[group]
                        && let Some(p) = self.group_reg[group]
                        && cands.contains(&p)
                        && self.is_free(id, p)
                    {
                        chosen = Some(p);
                    }
                    if chosen.is_none()
                        && let Some(h) = hint
                        && cands.contains(&h)
                        && self.is_free(id, h)
                    {
                        chosen = Some(h);
                    }
                    if chosen.is_none()
                        && let Some(affs) = self.affinity.get(group)
                    {
                        for &(partner, _) in affs {
                            if let Some(p) = self.group_reg.get(partner as usize).and_then(|&x| x)
                                && cands.contains(&p)
                                && self.is_free(id, p)
                            {
                                chosen = Some(p);
                                break;
                            }
                        }
                    }
                    if let Some(p) = chosen {
                        self.assign(id, p);
                    } else {
                        self.group_spilled[group] = true;
                        self.bundles[id as usize].state = BState::Spilled;
                    }
                    continue;
                }
            }
            // Avoid burning callee-saved registers on single-instruction constants
            // (e.g. small imm16 / 0.0 / byte-splat) that cross a call outside loops.
            if !self.fast_o0
                && !self.bundles[id as usize].minimal
                && id_crosses
                && self.is_trivial_remat_no_loop_uses(id)
            {
                self.spill(id);
                continue;
            }
            let mut free = cands.iter().copied().find(|&p| self.is_free(id, p));
            if let Some(first) = free
                && !self.fast_o0
                && !self.bundles[id as usize].minimal
                && let Some(waiting) = self.waiting_for(id, first)
            {
                let is_unclaimed = |p: PReg| self.is_free(id, p) && self.waiting_for(id, p).is_none();
                if let Some(other) = cands.iter().copied().find(|&p| is_unclaimed(p)) {
                    free = Some(other);
                } else {
                    let start = self.bundles[waiting as usize].ranges[0].from;
                    let move_cost = self.a.runs[self.a.block_of_point(start)];
                    if !self.is_remat_bundle(id) && self.split_around_calls_below(id, move_cost) {
                        continue;
                    }
                }
            }
            if let Some(p) = free {
                if !self.fast_o0
                    && !self.bundles[id as usize].minimal
                    && self.info.callee_saved.contains(p)
                    && !self.dirty_callee.contains(p)
                {
                    if self.is_trivial_remat_no_loop_uses(id) {
                        self.spill(id);
                        continue;
                    }
                    if id_crosses
                        && steps <= budget
                        && id < self.num_groups
                        && self.try_avoid_fresh_callee(id, &cands)
                    {
                        continue;
                    }
                }
                self.assign(id, p);
                continue;
            }
            let minimal = self.bundles[id as usize].minimal;
            if !minimal && (self.fast_o0 || steps > budget) {
                self.spill(id);
                continue;
            }
            // Eviction: cheapest candidate whose conflicts are all lighter than us.
            // Call-free bundles prefer evicting a caller-saved register before disturbing any CSR.
            let weight = self.bundles[id as usize].weight;
            let mut best_caller: Option<(u64, PReg)> = None;
            let mut best_any: Option<(u64, PReg)> = None;
            for &p in &cands {
                if let Probe::Evictable(w) = self.probe(id, p, &mut conf)
                    && w < weight
                {
                    if !id_crosses
                        && !self.info.callee_saved.contains(p)
                        && best_caller.is_none_or(|(bw, _)| w < bw)
                    {
                        best_caller = Some((w, p));
                    }
                    if best_any.is_none_or(|(bw, _)| w < bw) {
                        best_any = Some((w, p));
                    }
                }
            }
            let best = if !id_crosses { best_caller.or(best_any) } else { best_any };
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
            // Callee-saved reclamation: when a bundle crossing calls at its own hot depth
            // cannot obtain a CSR via free/weight-eviction, reclaim a CSR from a call-free
            // inner-loop temporary whose crossed call(s) sit strictly outside its hottest
            // loop, immediately splitting the victim at its inner-loop boundary so its hot
            // fragment moves to a caller-saved register instead of starving outer-loop CSRs.
            if !self.fast_o0
                && steps <= budget
                && let Some(id_call_d) = self.max_crossed_call_depth(id)
                && self.max_req_depth(id) <= id_call_d
            {
                let id_is_remat = self.is_remat_bundle(id);
                let mut reclaim: Option<((usize, u32, u64), PReg)> = None;
                for &p in &cands {
                    if !self.info.callee_saved.contains(p) {
                        continue;
                    }
                    if !matches!(self.probe(id, p, &mut conf), Probe::Evictable(_)) {
                        continue;
                    }
                    let mut any_reclaimable = false;
                    let mut max_v_cd = 0u32;
                    let mut sum_w = 0u64;
                    let ok = conf.iter().all(|&v| {
                        let vb = &self.bundles[v as usize];
                        sum_w = sum_w.saturating_add(vb.weight);
                        if vb.weight < weight {
                            return true;
                        }
                        if vb.minimal {
                            return false;
                        }
                        // 100%-call-free victim with a free caller-saved slot relocates immediately
                        // on its next pop (zero ping-pong, zero splits, zero spills).
                        if !self.crosses_call(v) {
                            if self.info.caller[vb.class.index()]
                                .iter()
                                .any(|&cp| self.is_free(v, cp))
                            {
                                any_reclaimable = true;
                                return true;
                            }
                            return false;
                        }
                        if let Some(v_cd) = self.max_crossed_call_depth(v)
                            && (v_cd < id_call_d || (!id_is_remat && self.is_remat_bundle(v) && v_cd == id_call_d))
                            && self.max_req_depth(v) > v_cd
                            && !self.inner_loop_call_free_split_pts(v, v_cd + 1).is_empty()
                        {
                            any_reclaimable = true;
                            max_v_cd = max_v_cd.max(v_cd);
                            true
                        } else {
                            false
                        }
                    });
                    if ok && any_reclaimable {
                        let key = (conf.len(), max_v_cd, sum_w);
                        if reclaim.is_none_or(|(bk, _)| key < bk) {
                            reclaim = Some((key, p));
                        }
                    }
                }
                if let Some((_, p)) = reclaim {
                    self.probe(id, p, &mut conf);
                    let victims = std::mem::take(&mut conf);
                    for &v in &victims {
                        self.unassign(v);
                        self.stats.evictions += 1;
                    }
                    self.assign(id, p);
                    for &v in &victims {
                        if let Some(v_cd) = self.max_crossed_call_depth(v)
                            && (v_cd < id_call_d || (!id_is_remat && self.is_remat_bundle(v) && v_cd == id_call_d))
                            && self.max_req_depth(v) > v_cd
                        {
                            let pts = self.inner_loop_call_free_split_pts(v, v_cd + 1);
                            if !pts.is_empty() {
                                self.split_at(v, &pts);
                                continue;
                            }
                        }
                        self.push(v);
                    }
                    conf = victims;
                    continue;
                }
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

    /// Trade a fresh save/restore for cold stack traffic only if one caller register
    /// can hold the entire remainder, including across every partial clobber.
    fn try_avoid_fresh_callee(&mut self, id: u32, cands: &[PReg]) -> bool {
        let b = &self.bundles[id as usize];
        if self.info.caller[b.class.index()].is_empty()
            || b.hint.is_some_and(|p| self.info.callee_saved.contains(p))
            || self.is_remat_bundle(id)
        {
            return false;
        }
        // Leave headroom for paired saves and the cost of growing the frame.
        let limit = 0.5 * self.a.runs[0].min(1.0);
        let Some((kept, spilled)) = self.call_fragments(id, limit, limit) else {
            return false;
        };
        // Only pure live-through holes can go straight to the stack. In particular
        // an AnyReg use at the call itself would need a register at UsePt.
        if spilled.iter().flatten().any(|r| self.needs_register(r)) {
            return false;
        }
        let Some(p) = cands.iter().copied().find(|&p| {
            !self.info.callee_saved.contains(p)
                && self.is_free_over(&kept, p)
                && self.waiting_for(id, p).is_none()
        }) else {
            return false;
        };

        // Commit both pieces without queueing the holes. The original id retains
        // no full call, even if it is later evicted and queued again.
        self.group_spilled[b.group as usize] = true;
        self.bundles.push(Bundle {
            ranges: spilled.into_iter().flatten().collect(),
            class: b.class,
            group: b.group,
            hint: None,
            weight: 0,
            len: 0,
            minimal: false,
            state: BState::Spilled,
        });
        self.bundles[id as usize].ranges = kept;
        self.refresh(id);
        self.assign(id, p);
        self.stats.splits += 1;
        true
    }

    /// A bundle defined or read in `p` that still waits for a register and is live together with
    /// bundle `id`, unless `id` itself is tied to `p`.
    fn waiting_for(&self, id: u32, p: PReg) -> Option<u32> {
        let ranges = &self.bundles[id as usize].ranges;
        if self.bundles[id as usize].hint == Some(p) || self.hinted[p.index()].len() > MAX_HINTED {
            return None;
        }
        self.hinted[p.index()].iter().copied().find(|&other| {
            let waiting = &self.bundles[other as usize];
            other != id && waiting.state == BState::Unassigned && overlap_sorted(&waiting.ranges, ranges)
        })
    }

    pub(crate) fn analysis(&self) -> &Analysis {
        self.a
    }

    fn try_split(&mut self, id: u32, cands: &[PReg]) -> bool {
        let calls = self.crossed_call_bounds(id);
        // Cheap constant rematerializations should spill/remat at their uses directly
        // instead of fragmenting into pieces that emit backedge remat edits.
        let (all_const_remat, all_remat) = {
            let b = &self.bundles[id as usize];
            let mut c_remat = !b.ranges.is_empty();
            let mut any_remat = !b.ranges.is_empty();
            for r in &b.ranges {
                match self.a.vregs[r.vreg as usize].remat {
                    Some(RematKind::ConstInt(c))
                        if c > u64::from(u32::MAX) && i32::try_from(c as i64).is_err() =>
                    {
                        c_remat = false;
                    }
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
        if !all_remat && self.split_around_rare_calls(id) {
            return true;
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
        let mut any_non_cold_req = false;
        let mut max_req_depth = 0;
        for &i in &req {
            let bi = self.a.block_of_inst[i as usize] as usize;
            any_non_cold_req |= !self.a.cold[bi];
            max_req_depth = max_req_depth.max(self.a.depth[bi]);
        }
        let mut last_non_cold_end_pt = 0;
        let mut max_span_depth = 0u32;
        let mut min_span_depth = u32::MAX;
        let mut last_hot_end_pt = 0u32;
        let mut first_deep_b: Option<usize> = None;
        for r in &self.bundles[id as usize].ranges {
            let mut b = self.a.block_of_point(r.from);
            let end_b = self.a.block_of_point(r.to.saturating_sub(1));
            while b <= end_b {
                let d = self.a.depth[b];
                if !self.a.cold[b] {
                    last_non_cold_end_pt = self.a.block_end_pt(b);
                }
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
        let any_non_cold_span = last_non_cold_end_pt != 0;
        if !any_non_cold_req && any_non_cold_span {
            return false;
        }
        if max_req_depth == 0 && max_span_depth > 0 {
            // If a straight-line value has >= 2 call-free non-cold uses before entering the
            // first spanned loop (e.g. function parameters in `url::Parser::parse_host`),
            // peel the pre-loop prefix so it stays in a caller-saved register instead of
            // spilling and reloading repeatedly inside its own entry block.
            if let Some(b_start) = first_deep_b {
                let deep_start_pt = self.a.block_start_pt(b_start);
                if inside(deep_start_pt)
                    && calls.is_none_or(|(cf, _)| 2 * cf >= deep_start_pt)
                {
                    let pre_hot_uses = req
                        .iter()
                        .filter(|&&i| {
                            2 * i < deep_start_pt
                                && !self.a.cold[self.a.block_of_inst[i as usize] as usize]
                        })
                        .count();
                    if pre_hot_uses >= 2 {
                        return self.split_at(id, &[deep_start_pt]);
                    }
                }
            }
            return false;
        }
        // Keep the call-free prefix together under pressure by peeling off sunk
        // cold calls (or ordinary depth-zero calls after a hot loop) first.
        if let Some((cf, cl)) = calls
            && inside(2 * cf)
            && ((any_non_cold_span && any_non_cold_req && 2 * cf >= last_non_cold_end_pt)
                || (last_hot_end_pt > 0 && 2 * cf >= last_hot_end_pt))
        {
            let pts = [2 * cf, 2 * cl + 2];
            let after = req.last().is_some_and(|&r| r > cl) && inside(pts[1]);
            return self.split_at(id, &pts[..1 + usize::from(after)]);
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
        if let Some((cf, cl)) = calls {
            let mut pts = Vec::new();
            if req[0] < cf && inside(2 * cf) {
                pts.push(2 * cf);
            }
            if req.last().is_some_and(|&r| r > cl) && inside(2 * cl + 2) {
                pts.push(2 * cl + 2);
            }
            if !pts.is_empty() {
                return self.split_at(id, &pts);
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
        frags.retain(|f| !f.is_empty());
        self.replace_by_fragments(id, frags);
        true
    }

    /// Returns the highest-weight fixed-register hint whose reservation is actually owned by
    /// one of `ranges` (prevents stale caller-saved entry-param hints from migrating onto
    /// split loop fragments and overriding `self.group_reg[b.group]`).
    fn fragment_hint(&self, ranges: &[VRange], fallback: Option<PReg>) -> Option<PReg> {
        let mut best: Option<(u64, PReg)> = None;
        for r in ranges {
            let vi = &self.a.vregs[r.vreg as usize];
            if let Some(h) = vi.hint
                && overlapping(&self.res[h.index()], r.from, r.to)
                    .any(|(_, _, owner)| owner == r.vreg)
                && best.is_none_or(|(bw, _)| vi.hint_weight > bw)
            {
                best = Some((vi.hint_weight, h));
            }
        }
        if let Some((_, h)) = best {
            return Some(h);
        }
        fallback.filter(|&h| {
            ranges.iter().any(|r| {
                overlapping(&self.res[h.index()], r.from, r.to)
                    .any(|(_, _, owner)| owner == r.vreg)
            })
        })
    }

    /// Retires bundle `id` and queues `frags`, which cover the same ranges, in its place.
    pub(crate) fn replace_by_fragments(&mut self, id: u32, frags: Vec<Vec<VRange>>) {
        let (class, group, hint) = {
            let b = &mut self.bundles[id as usize];
            b.state = BState::Dead;
            (b.class, b.group, b.hint)
        };
        for f in frags {
            let frag_hint = self.fragment_hint(&f, hint);
            let nid = self.bundles.len() as u32;
            self.bundles.push(Bundle {
                ranges: f,
                class,
                group,
                hint: frag_hint,
                weight: 0,
                len: 0,
                minimal: false,
                state: BState::Unassigned,
            });
            self.refresh(nid);
            self.push(nid);
        }
        self.stats.splits += 1;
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
        self.group_spilled[group as usize] = true;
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
                .map(|r| &a.vregs[r.vreg as usize])
                .filter(|vi| vi.hint.is_some())
                .min_by_key(|vi| vi.hint_weight == 0)
                .and_then(|vi| vi.hint)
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
            let busy = self.info.aliases[p.index()].iter().any(|&q| {
                overlapping(&self.res[q.index()], from, to).any(|(_, _, o)| q == p || o != NONE)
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
#[path = "alloc_tests.rs"]
mod tests;
