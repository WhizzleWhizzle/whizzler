//! Splitting a live range around the calls it crosses.
//!
//! A value that lives across a call and finds no register that survives the call would otherwise
//! sit in its stack slot for good, reloaded before every use. When the calls lie on paths that run
//! less often than the uses, the value keeps a register everywhere else and visits the slot only
//! from each call to the next use after it.

use crate::alloc::{Allocator, VRange};
use crate::analysis::Analysis;

/// The part of one block in which a value stays on the stack: `[from, to)`.
#[derive(Clone, Copy)]
struct Hole {
    from: u32,
    to: u32,
    /// The value is in the slot already at the head of the block.
    enters_spilled: bool,
}

impl Allocator<'_> {
    /// Splits bundle `id` around full calls it crosses if that costs less than using the slot at
    /// every use.
    pub(crate) fn split_around_rare_calls(&mut self, id: u32) -> bool {
        let most = slot_cost(self.analysis(), &self.bundles[id as usize].ranges);
        self.split_around_calls_below(id, most)
    }

    /// Splits bundle `id` around full calls it crosses if that costs less than `limit` runs of a
    /// store or load.
    pub(crate) fn split_around_calls_below(&mut self, id: u32, limit: f64) -> bool {
        let Some((kept, spilled)) = self.call_fragments(id, limit, f64::INFINITY) else {
            return false;
        };
        let fragments = std::iter::once(kept).chain(spilled).filter(|ranges| !ranges.is_empty());
        self.replace_by_fragments(id, fragments.collect());
        true
    }

    /// Partition without changing the allocator so a speculative split can be rejected.
    pub(crate) fn call_fragments(
        &self,
        id: u32,
        limit: f64,
        max_runs: f64,
    ) -> Option<(Vec<VRange>, Vec<Vec<VRange>>)> {
        let a = self.analysis();
        let b = &self.bundles[id as usize];
        let (holes, cost) = call_holes(a, &b.ranges, a.full_calls(b.class), max_runs)?;
        if cost >= limit {
            return None;
        }
        let mut kept: Vec<VRange> = Vec::new();
        let mut spilled: Vec<Vec<VRange>> = vec![Vec::new(); holes.len()];
        for range in &b.ranges {
            let mut from = range.from;
            let mut next = holes.partition_point(|hole| hole.1 <= from);
            while from < range.to {
                let hole = holes.get(next).filter(|hole| hole.0 < range.to);
                let start = hole.map_or(range.to, |hole| hole.0.max(from));
                if from < start {
                    kept.push(VRange { from, to: start, vreg: range.vreg });
                }
                let Some(hole) = hole else {
                    break;
                };
                let end = hole.1.min(range.to);
                spilled[next].push(VRange { from: start, to: end, vreg: range.vreg });
                from = end;
                next += 1;
            }
        }
        (!kept.is_empty()).then_some((kept, spilled))
    }
}

/// What it costs to load the value from its slot at every use and to store it at every definition.
fn slot_cost(a: &Analysis, ranges: &[VRange]) -> f64 {
    let accesses = |range: &VRange| {
        let needed = &a.vregs[range.vreg as usize].req;
        let first = needed.partition_point(|need| need.to <= range.from);
        needed[first..]
            .iter()
            .take_while(|need| need.from < range.to)
            .map(|need| a.runs[a.block_of_point(need.from.max(range.from))])
            .sum::<f64>()
    };
    ranges.iter().map(accesses).sum()
}

/// Count stores and reloads around full calls. A finite per-call bound lets
/// speculative splits stop at the first common call, before building all holes.
fn call_holes(
    a: &Analysis,
    ranges: &[VRange],
    calls: &[u32],
    max_runs: f64,
) -> Option<(Vec<(u32, u32)>, f64)> {
    let mut holes: Vec<Hole> = Vec::new();
    for range in ranges {
        let first = calls.partition_point(|&call| 2 * call < range.from);
        for &call in calls[first..].iter().take_while(|&&call| 2 * call + 2 <= range.to) {
            if a.runs[a.block_of_inst[call as usize] as usize] >= max_runs {
                return None;
            }
            add_call(a, range, call, &mut holes);
        }
    }
    if holes.is_empty() {
        return None;
    }
    let blocks_ending_spilled = |holes: &[Hole]| -> Vec<u32> {
        let ends_block = |hole: &&Hole| {
            let block = a.block_of_point(hole.from);
            hole.to == a.block_end_pt(block)
        };
        holes.iter().filter(ends_block).map(|hole| a.block_of_point(hole.from) as u32).collect()
    };
    let spilled_at_end = blocks_ending_spilled(&holes);
    for hole in &mut holes {
        extend_to_block_head(a, ranges, hole, &spilled_at_end);
    }
    let cost = holes
        .iter()
        .map(|hole| {
            let block = a.block_of_point(hole.from);
            let store = if hole.enters_spilled { 0.0 } else { a.runs[block] };
            let reload = if is_reloaded(a, ranges, hole, &holes) { a.runs[block] } else { 0.0 };
            store + reload
        })
        .sum();
    Some((holes.iter().map(|hole| (hole.from, hole.to)).collect(), cost))
}

/// Adds the hole of one call: from the call to the next use in the block, or to the block's end.
fn add_call(a: &Analysis, range: &VRange, call: u32, holes: &mut Vec<Hole>) {
    let block_end = a.block_end_pt(a.block_of_inst[call as usize] as usize);
    let needed = &a.vregs[range.vreg as usize].req;
    let next = needed.partition_point(|need| need.from < 2 * call + 2);
    let next_use = needed.get(next).map_or(u32::MAX, |need| need.from & !1);
    let to = next_use.min(block_end).min(range.to);
    match holes.last_mut() {
        Some(last) if last.to > 2 * call => last.to = last.to.max(to),
        _ => holes.push(Hole { from: 2 * call, to, enters_spilled: false }),
    }
}

/// The range that covers `point`. A bundle's ranges ascend and never overlap.
fn range_at(ranges: &[VRange], point: u32) -> Option<&VRange> {
    let next = ranges.partition_point(|range| range.to <= point);
    ranges.get(next).filter(|range| range.from <= point)
}

/// Starts the hole at the head of its block when the value arrives in its slot from everywhere
/// and nothing before the call wants it in a register.
fn extend_to_block_head(a: &Analysis, ranges: &[VRange], hole: &mut Hole, spilled_at_end: &[u32]) {
    let block = a.block_of_point(hole.from);
    let head = a.block_start_pt(block);
    let Some(range) = range_at(ranges, hole.from) else {
        return;
    };
    let value = &a.vregs[range.vreg as usize];
    let first_need = value.req.partition_point(|need| need.to <= head);
    let is_used_before = value.req.get(first_need).is_some_and(|need| need.from < hole.from);
    let arrives_spilled = !a.preds[block].is_empty()
        && a.preds[block].iter().all(|pred| spilled_at_end.binary_search(pred).is_ok());
    if range.from <= head
        && !is_used_before
        && arrives_spilled
        && a.liveness.live_in[block].contains(range.vreg as usize)
    {
        hole.from = head;
        hole.enters_spilled = true;
    }
}

/// Whether the value goes back into a register after the hole.
fn is_reloaded(a: &Analysis, ranges: &[VRange], hole: &Hole, holes: &[Hole]) -> bool {
    let block = a.block_of_point(hole.from);
    if hole.to < a.block_end_pt(block) {
        return range_at(ranges, hole.to).is_some();
    }
    a.succs[block].iter().any(|&succ| {
        let head = a.block_start_pt(succ as usize);
        range_at(ranges, head).is_some()
            && !holes
                .binary_search_by_key(&head, |other| other.from)
                .is_ok_and(|other| holes[other].enters_spilled)
    })
}

#[cfg(test)]
#[path = "call_holes_tests.rs"]
mod tests;
