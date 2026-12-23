//! Dual-hole spill-slot bin-packer (spec 05 §3.5).
//!
//! Items are processed in ascending lifetime start (ties: larger alignment, then larger
//! size first). Two free-hole pools cooperate:
//! - **temporal reuse** (`expired`): byte ranges of slots whose lifetime ended at or
//!   before the current item's start;
//! - **alignment padding** (`padding`): gaps skipped when bumping the high-water mark to
//!   a larger alignment, plus leftovers from partially reused holes.
//!
//! Every hole is free from the current processing time onward (items arrive in start
//! order), so any fitting hole may be reused. Exact `(size, align)` matches in the
//! temporal pool are preferred, then smallest-fit temporal holes, then smallest-fit
//! padding holes, then bumping the frame. Adjacent holes are coalesced.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

/// One spill slot to place. Lifetime is the half-open point range `[first, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackItem {
    pub size: u32,
    pub align: u32,
    pub first: u32,
    pub end: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hole {
    off: u32,
    size: u32,
}

/// Dual-indexed free-hole pool maintaining disjoint coalesced byte intervals:
/// - `by_off`: `off -> size` for O(log H) neighbor lookup and coalescing
/// - `by_size`: `(size, off)` for O(log H) exact and smallest-fit lookup with
///   deterministic lowest-offset tie-breaking.
#[derive(Default)]
struct HolePool {
    by_off: BTreeMap<u32, u32>,
    by_size: BTreeSet<(u32, u32)>,
}

impl HolePool {
    fn insert_raw(&mut self, off: u32, size: u32) {
        self.by_off.insert(off, size);
        self.by_size.insert((size, off));
    }

    fn remove_raw(&mut self, off: u32, size: u32) {
        self.by_off.remove(&off);
        self.by_size.remove(&(size, off));
    }
}

const fn align_up(x: u32, a: u32) -> u32 {
    (x + a - 1) & !(a - 1)
}

/// Inserts a hole into a pool, coalescing with adjacent neighbours in O(log H).
fn add_hole(pool: &mut HolePool, mut h: Hole) {
    if h.size == 0 {
        return;
    }
    if let Some((&prev_off, &prev_size)) = pool.by_off.range(..h.off).next_back()
        && prev_off + prev_size == h.off
    {
        pool.remove_raw(prev_off, prev_size);
        h = Hole {
            off: prev_off,
            size: prev_size + h.size,
        };
    }
    if let Some((&next_off, &next_size)) = pool.by_off.range(h.off..).next()
        && h.off + h.size == next_off
    {
        pool.remove_raw(next_off, next_size);
        h.size += next_size;
    }
    pool.insert_raw(h.off, h.size);
}

/// Removes from `other` any hole adjacent to `h` and merges it into `h` (cross-pool
/// coalescing), returning the merged hole in O(log H).
fn absorb(other: &mut HolePool, mut h: Hole) -> Hole {
    loop {
        if let Some((&prev_off, &prev_size)) = other.by_off.range(..h.off).next_back()
            && prev_off + prev_size == h.off
        {
            other.remove_raw(prev_off, prev_size);
            h = Hole {
                off: prev_off,
                size: prev_size + h.size,
            };
        } else if let Some((&next_off, &next_size)) = other.by_off.range(h.off..).next()
            && h.off + h.size == next_off
        {
            other.remove_raw(next_off, next_size);
            h.size += next_size;
        } else {
            return h;
        }
    }
}

/// Best fit: smallest hole that can hold an `align`-aligned `size` (exact
/// `(size, align)` matches first when `prefer_exact`, breaking ties by lowest offset).
/// Returns the offset and the leftover head/tail pieces of the hole.
fn take_fit(pool: &mut HolePool, size: u32, align: u32, prefer_exact: bool) -> Option<(u32, [Hole; 2])> {
    if prefer_exact
        && let Some(&(h_size, h_off)) = pool
            .by_size
            .range((size, 0)..=(size, u32::MAX))
            .find(|&&(_, off)| off % align == 0)
    {
        pool.remove_raw(h_off, h_size);
        return Some((h_off, [Hole { off: 0, size: 0 }; 2]));
    }
    let &(h_size, h_off) = pool.by_size.range((size, 0)..).find(|&&(hs, ho)| {
        let a = align_up(ho, align);
        a + size <= ho + hs
    })?;
    pool.remove_raw(h_off, h_size);
    let a = align_up(h_off, align);
    let head = Hole {
        off: h_off,
        size: a - h_off,
    };
    let tail = Hole {
        off: a + size,
        size: h_off + h_size - (a + size),
    };
    Some((a, [head, tail]))
}

/// Packs `items`; returns per-item offsets, the frame size (rounded to `stack_align`)
/// and the maximum alignment.
pub(crate) fn pack(items: &[PackItem], stack_align: u32) -> (Vec<u32>, u32, u32) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| (items[i].first, Reverse(items[i].align), Reverse(items[i].size), i));
    let mut offs = vec![0u32; items.len()];
    let mut active: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    let mut expired = HolePool::default();
    let mut padding = HolePool::default();
    let mut top = 0u32;
    let mut max_align = 1u32;
    for &i in &order {
        let it = items[i];
        max_align = max_align.max(it.align);
        while let Some(&Reverse((end, j))) = active.peek() {
            if end > it.first {
                break;
            }
            active.pop();
            let h = absorb(
                &mut padding,
                Hole {
                    off: offs[j],
                    size: items[j].size,
                },
            );
            add_hole(&mut expired, h);
        }
        let fit = take_fit(&mut expired, it.size, it.align, true)
            .or_else(|| take_fit(&mut padding, it.size, it.align, false));
        let off = if let Some((o, leftovers)) = fit {
            // Leftover pieces (alignment head, unused tail) are free from now on.
            for h in leftovers {
                add_hole(&mut padding, h);
            }
            o
        } else {
            let a = align_up(top, it.align);
            add_hole(&mut padding, Hole { off: top, size: a - top });
            top = a + it.size;
            a
        };
        offs[i] = off;
        active.push(Reverse((it.end, i)));
    }
    (offs, align_up(top, stack_align.max(1)), max_align)
}

/// Linear bump spill-slot layout for `-O0` compilation (zero B-tree/heap allocations).
pub(crate) fn pack_bump(items: &[PackItem], stack_align: u32) -> (Vec<u32>, u32, u32) {
    let mut offs = Vec::with_capacity(items.len());
    let mut top = 0u32;
    let mut max_align = 1u32;
    for it in items {
        let align = it.align.max(1);
        max_align = max_align.max(align);
        let a = align_up(top, align);
        offs.push(a);
        top = a + it.size;
    }
    (offs, align_up(top, stack_align.max(1)), max_align)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn it(size: u32, first: u32, end: u32) -> PackItem {
        PackItem {
            size,
            align: size,
            first,
            end,
        }
    }

    fn check(items: &[PackItem], offs: &[u32], frame: u32) {
        for (i, a) in items.iter().enumerate() {
            assert_eq!(offs[i] % a.align, 0);
            assert!(offs[i] + a.size <= frame);
            for (j, b) in items.iter().enumerate().skip(i + 1) {
                let live_overlap = a.first < b.end && b.first < a.end;
                let byte_overlap = offs[i] < offs[j] + b.size && offs[j] < offs[i] + a.size;
                assert!(!(live_overlap && byte_overlap), "items {i} and {j} collide: {a:?}@{} {b:?}@{}", offs[i], offs[j]);
            }
        }
    }

    #[test]
    fn temporal_reuse() {
        let items = [it(8, 0, 10), it(8, 10, 20), it(8, 20, 30)];
        let (offs, frame, _) = pack(&items, 16);
        assert_eq!(offs, vec![0, 0, 0]);
        assert_eq!(frame, 16);
    }

    #[test]
    fn padding_hole_reuse() {
        // 8B slot at 0, then a 16B slot bumps to 16 leaving padding [8, 16) which the
        // next 8B slot fills.
        let items = [it(8, 0, 100), it(16, 1, 100), it(8, 2, 100)];
        let (offs, frame, max_align) = pack(&items, 16);
        assert_eq!(offs, vec![0, 16, 8]);
        assert_eq!(frame, 32);
        assert_eq!(max_align, 16);
        check(&items, &offs, frame);
    }

    #[test]
    fn coalesced_expired_holes_host_larger_slot() {
        let items = [it(8, 0, 5), it(8, 0, 5), it(16, 6, 9)];
        let (offs, frame, _) = pack(&items, 16);
        check(&items, &offs, frame);
        assert_eq!(frame, 16);
    }

    #[test]
    fn random_never_collides() {
        let mut seed = 42u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for _ in 0..300 {
            let n = 1 + next() % 40;
            let items: Vec<PackItem> = (0..n)
                .map(|_| {
                    let size = [8, 16, 32, 64][(next() % 4) as usize];
                    let first = next() % 200;
                    it(size, first, first + 1 + next() % 60)
                })
                .collect();
            let (offs, frame, _) = pack(&items, 16);
            check(&items, &offs, frame);
            assert_eq!(frame % 16, 0);
        }
    }
}
