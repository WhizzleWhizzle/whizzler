//! Post-emission x86-64 branch peephole & `O(log R)` relaxation offset tracker.
//!
//! Runs inside [`crate::enc::Assembler`] right before `rel8` branch relaxation to:
//! 1. Thread jump-to-jump trampolines (`jcc/jmp -> jmp L_final` => `jcc/jmp L_final`).
//! 2. Eliminate provably no-op zero-displacement jumps (`jmp +0` / `jcc +0` to the
//!    immediately following live instruction, collapsing consecutive empty-block chains
//!    such as `eb 04; eb 02; eb 00` to zero bytes).
//! 3. Invert conditional branches that jump over an unconditional jump to the next
//!    live instruction (`jcc .Lnext; jmp .Lfar; .Lnext:` => `j!cc .Lfar`).
//!
//! All transformations are bit-exact (branches never modify registers, flags, or memory)
//! and preserve every bound label, marker label (debug lines, CFI, EH spans), and
//! `code_align` invariant.

use crate::enc::regs::{Cc, LabelId};

/// One relaxable `LabelJmp` or `LabelJcc` tracked by [`crate::enc::Assembler`].
pub(super) struct RelaxableJump {
    pub(super) fixup_idx: usize,
    pub(super) orig_off: u32,
    pub(super) orig_len: u32,
    pub(super) shrink_bytes: u32,
    pub(super) target: LabelId,
    pub(super) cc: Option<Cc>,
    pub(super) is_short: bool,
    pub(super) eliminated: bool,
}

/// 1-indexed Fenwick tree tracking cumulative bytes saved by eliminated or shortened
/// [`RelaxableJump`] entries in `O(log R)` per query/update.
pub(super) struct SavedFenwick {
    tree: Vec<u32>,
}

impl SavedFenwick {
    pub(super) fn new(len: usize) -> Self {
        Self {
            tree: vec![0u32; len + 1],
        }
    }

    #[inline]
    pub(super) fn add(&mut self, idx: usize, delta: u32) {
        if delta == 0 {
            return;
        }
        let mut i = idx + 1;
        while i < self.tree.len() {
            self.tree[i] += delta;
            i += i.isolate_lowest_one();
        }
    }

    #[inline]
    fn prefix_sum(&self, count: usize) -> u32 {
        let mut sum = 0u32;
        let mut i = count;
        while i > 0 {
            sum += self.tree[i];
            i &= i - 1;
        }
        sum
    }

    /// Returns the post-shrink/post-elimination offset corresponding to `orig_off`.
    #[inline]
    pub(super) fn remap(&self, orig_off: u32, relaxables: &[RelaxableJump]) -> u32 {
        let count = relaxables.partition_point(|r| r.orig_off < orig_off);
        orig_off - self.prefix_sum(count)
    }
}

/// Runs jump-to-jump threading, zero-displacement jump elimination, and `jcc`-over-`jmp`
/// inversion to a bounded fixed point before `rel8` branch relaxation.
pub(super) fn run_branch_peephole(
    relaxables: &mut [RelaxableJump],
    saved: &mut SavedFenwick,
    labels: &[Option<u32>],
    code_aligns: &[(u32, u32)],
) {
    if relaxables.is_empty() {
        return;
    }

    // Sorted offsets of every bound label (both branch labels and marker labels) and
    // every `code_align` site so intervening-label checks take O(log L).
    let mut barrier_offs: Vec<u32> = Vec::with_capacity(labels.len() + code_aligns.len());
    for off in labels.iter().flatten() {
        barrier_offs.push(*off);
    }
    for &(off, _) in code_aligns {
        barrier_offs.push(off);
    }
    barrier_offs.sort_unstable();
    barrier_offs.dedup();

    let has_barrier_in_half_open = |lo_excl: u32, hi_incl: u32| -> bool {
        let pos = barrier_offs.partition_point(|&o| o <= lo_excl);
        pos < barrier_offs.len() && barrier_offs[pos] <= hi_incl
    };

    let label_off = |lbl: LabelId| -> Option<u32> {
        labels.get(lbl.0 as usize).copied().flatten()
    };

    let n = relaxables.len();
    for _pass in 0..16 {
        let mut changed = false;

        // 1. Thread jump-to-jump trampolines (`jmp/jcc -> L_tramp`, where `L_tramp` sits
        //    with zero live bytes before an unconditional `LabelJmp { target: L_final }`).
        for i in 0..n {
            if relaxables[i].eliminated {
                continue;
            }
            let start_lbl = relaxables[i].target;
            let mut cur_lbl = start_lbl;
            let mut visited = [LabelId(u32::MAX); 8];
            let mut vlen = 0usize;
            for _hop in 0..8 {
                let Some(cur_off) = label_off(cur_lbl) else {
                    break;
                };
                let cur_remapped = saved.remap(cur_off, relaxables);
                let idx = relaxables.partition_point(|r| r.orig_off < cur_off);
                let mut found_next = None;
                let mut k = idx;
                while k < n {
                    if !relaxables[k].eliminated {
                        if saved.remap(relaxables[k].orig_off, relaxables) == cur_remapped
                            && relaxables[k].cc.is_none()
                        {
                            found_next = Some(relaxables[k].target);
                        }
                        break;
                    }
                    k += 1;
                }
                let Some(next_lbl) = found_next else {
                    break;
                };
                if next_lbl == cur_lbl || visited[..vlen].contains(&next_lbl) {
                    break;
                }
                if vlen < visited.len() {
                    visited[vlen] = cur_lbl;
                    vlen += 1;
                }
                cur_lbl = next_lbl;
            }
            if cur_lbl != start_lbl {
                relaxables[i].target = cur_lbl;
                changed = true;
            }
        }

        // 2. Eliminate zero-displacement jumps (`jmp +0` / `jcc +0` to the immediately
        //    following live byte). Iterating backward collapses chains like
        //    `eb 04; eb 02; eb 00` in a single pass!
        for i in (0..n).rev() {
            if relaxables[i].eliminated {
                continue;
            }
            let end_orig = relaxables[i].orig_off + relaxables[i].orig_len;
            let Some(target_orig) = label_off(relaxables[i].target) else {
                continue;
            };
            if target_orig >= end_orig
                && saved.remap(target_orig, relaxables) == saved.remap(end_orig, relaxables)
            {
                let orig_len = relaxables[i].orig_len;
                relaxables[i].eliminated = true;
                relaxables[i].shrink_bytes = orig_len;
                saved.add(i, orig_len);
                changed = true;
            }
        }

        // 3. Invert `jcc .Lnext; jmp .Lfar; .Lnext:` into `j!cc .Lfar` whenever no
        //    label, marker, or alignment sits between the `jcc` and `jmp`.
        for i in 0..n {
            let Some(cc) = relaxables[i].cc else {
                continue;
            };
            if relaxables[i].eliminated {
                continue;
            }
            let mut j = i + 1;
            while j < n && relaxables[j].eliminated {
                j += 1;
            }
            if j >= n || relaxables[j].cc.is_some() {
                continue;
            }
            let jcc_end = relaxables[i].orig_off + relaxables[i].orig_len;
            let jmp_off = relaxables[j].orig_off;
            if saved.remap(jmp_off, relaxables) != saved.remap(jcc_end, relaxables) {
                continue;
            }
            if has_barrier_in_half_open(relaxables[i].orig_off, jmp_off) {
                continue;
            }
            let Some(jcc_target_orig) = label_off(relaxables[i].target) else {
                continue;
            };
            let jmp_target_orig = label_off(relaxables[j].target);
            // Redundant `jcc L; jmp L`: both arms go to the exact same destination, so drop `jcc`.
            if jmp_target_orig.is_some_and(|jo| {
                saved.remap(jo, relaxables) == saved.remap(jcc_target_orig, relaxables)
            }) {
                let jcc_len = relaxables[i].orig_len;
                relaxables[i].eliminated = true;
                relaxables[i].shrink_bytes = jcc_len;
                saved.add(i, jcc_len);
                changed = true;
                continue;
            }
            let jmp_end = jmp_off + relaxables[j].orig_len;
            if jcc_target_orig >= jmp_end
                && saved.remap(jcc_target_orig, relaxables) == saved.remap(jmp_end, relaxables)
            {
                let far_target = relaxables[j].target;
                let jmp_len = relaxables[j].orig_len;
                relaxables[i].cc = Some(cc.invert());
                relaxables[i].target = far_target;
                relaxables[j].eliminated = true;
                relaxables[j].shrink_bytes = jmp_len;
                saved.add(j, jmp_len);
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_target::ObjectFormat;

    use crate::enc::asm::Assembler;
    use crate::enc::encode::AluOp;
    use crate::enc::regs::{Cc, Gpr, GprSize};

    #[test]
    fn eliminates_chained_zero_displacement_jumps_and_remaps_labels() {
        let mut asm = Assembler::new();
        let l_mid1 = asm.create_label();
        let l_mid2 = asm.create_label();
        let l_target = asm.create_label();

        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)
            .unwrap();
        asm.jmp_label(l_target);
        asm.bind_label(l_mid1);
        asm.jmp_label(l_target);
        asm.bind_label(l_mid2);
        asm.jmp_label(l_target);
        asm.bind_label(l_target);
        asm.ret();

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(out.bytes, &[0x31, 0xC0, 0xC3]);
        assert_eq!(out.label_offsets[l_mid1.0 as usize], 2);
        assert_eq!(out.label_offsets[l_mid2.0 as usize], 2);
        assert_eq!(out.label_offsets[l_target.0 as usize], 2);
    }

    #[test]
    fn inverts_jcc_over_jmp_for_short_and_near_targets() {
        // Short target (`je .next; jmp .far; .next: xor; ret; .far: mov; ret`)
        let mut asm = Assembler::new();
        let l_next = asm.create_label();
        let l_far = asm.create_label();

        asm.alu_rr(AluOp::Cmp, GprSize::B64, Gpr::Rax, Gpr::Rcx)
            .unwrap(); // 3 bytes
        asm.jcc_label(Cc::E, l_next);
        asm.jmp_label(l_far);
        asm.bind_label(l_next);
        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)
            .unwrap(); // 2 bytes
        asm.ret(); // 1 byte
        asm.bind_label(l_far);
        asm.mov_ri32(GprSize::B32, Gpr::Rax, 1);
        asm.ret();

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        // Expect `cmp rax, rcx; jne +3 (.far); xor eax, eax; ret; mov eax, 1; ret`
        assert_eq!(&out.bytes[0..3], &[0x48, 0x39, 0xC8]);
        assert_eq!(&out.bytes[3..5], &[0x75, 0x03]); // jne +3 -> offset 8 == l_far
        assert_eq!(out.label_offsets[l_next.0 as usize], 5);
        assert_eq!(out.label_offsets[l_far.0 as usize], 8);

        // Near (>127B) target: must emit inverted near `0F 85 rel32` (`jne`), NOT old `0F 84` (`je`)!
        let mut asm = Assembler::new();
        let l_next = asm.create_label();
        let l_far = asm.create_label();

        asm.jcc_label(Cc::E, l_next);
        asm.jmp_label(l_far);
        asm.bind_label(l_next);
        asm.nop_len(140);
        asm.ret();
        asm.bind_label(l_far);
        asm.ret();

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(&out.bytes[0..2], &[0x0F, 0x85]); // inverted jne rel32
        let disp = i32::from_le_bytes(out.bytes[2..6].try_into().unwrap());
        assert_eq!(disp, 141);
        assert_eq!(out.label_offsets[l_next.0 as usize], 6);
        assert_eq!(out.label_offsets[l_far.0 as usize], 147);
    }

    #[test]
    fn threads_trampoline_and_respects_intervening_label_and_self_loops() {
        // Intervening label between `jcc` and `jmp` MUST prevent inversion.
        let mut asm = Assembler::new();
        let l_mid = asm.create_label();
        let l_next = asm.create_label();
        let l_far = asm.create_label();

        asm.jcc_label(Cc::E, l_next);
        asm.bind_label(l_mid);
        asm.jmp_label(l_far);
        asm.bind_label(l_next);
        asm.ret();
        asm.bind_label(l_far);
        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)
            .unwrap();
        asm.jmp_label(l_mid); // jumps directly to l_mid (threaded to l_far!)

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        // `je l_next` stays `74 02` because `l_mid` sits between `je` and `jmp`.
        assert_eq!(&out.bytes[0..4], &[0x74, 0x02, 0xEB, 0x01]);
        assert_eq!(out.label_offsets[l_mid.0 as usize], 2);
        assert_eq!(out.label_offsets[l_next.0 as usize], 4);
        assert_eq!(out.label_offsets[l_far.0 as usize], 5);

        // Self-loop `L: jmp L` must never be eliminated.
        let mut asm = Assembler::new();
        let l_spin = asm.create_label();
        asm.bind_label(l_spin);
        asm.jmp_label(l_spin);
        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(out.bytes, &[0xEB, 0xFE]);
    }

    #[test]
    fn collapses_redundant_jcc_and_jmp_to_same_target() {
        let mut asm = Assembler::new();
        let l_dst = asm.create_label();
        asm.jcc_label(Cc::B, l_dst);
        asm.jmp_label(l_dst);
        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)
            .unwrap();
        asm.bind_label(l_dst);
        asm.ret();

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(&out.bytes[0..2], &[0xEB, 0x02]);
        assert_eq!(out.label_offsets[l_dst.0 as usize], 4);
    }
}
