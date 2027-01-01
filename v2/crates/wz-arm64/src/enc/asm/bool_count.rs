//! Fold a materialized boolean into an adjacent counter update.
use super::{A64Inst, BranchKind, Cond, Gpr, Item, RegEffect, Size, encode, word_gpr_effect};

pub(super) fn decode_cset(w: u32) -> Option<(usize, Cond)> {
    // CSINC Wd/Xd, ZR, ZR, !cond
    if w & 0x7fff_0fe0 != 0x1a9f_07e0 {
        return None;
    }
    let rd = (w & 31) as usize;
    let inv = ((w >> 12) & 15) as u8;
    (rd < 31 && inv < 14).then(|| (rd, Cond::from_bits(inv ^ 1)))
}

/// The ADD determines the result width. Either width of CSET defines all 64 bits
/// as zero or one. CINC reads the same flags and leaves them intact.
pub(super) fn combine(
    items: &[Item],
    targets: &[Option<usize>],
    at: usize,
    tmp: usize,
    cond: Cond,
) -> Option<u32> {
    let Item::Word(w) = *items.get(at)? else {
        return None;
    };
    // Only ADD (shifted register), LSL #0. Exclude ADDS, SUB and extended forms.
    if w & 0x7fe0_fc00 != 0x0b00_0000 {
        return None;
    }
    let dst = (w & 31) as usize;
    let rn = ((w >> 5) & 31) as usize;
    let rm = ((w >> 16) & 31) as usize;
    let base = if rn == tmp {
        rm
    } else if rm == tmp {
        rn
    } else {
        return None;
    };
    if dst == 31 || base == 31 || base == tmp {
        return None;
    }
    let mut budget = 32;
    if dst != tmp && !dead(items, targets, at + 1, tmp, &mut budget) {
        return None;
    }
    let size = if w >> 31 == 0 { Size::W } else { Size::X };
    Some(encode(&A64Inst::cinc(
        size,
        Gpr::new(dst as u8),
        Gpr::new(base as u8),
        cond,
    )))
}

// A loop can overwrite the temporary at its header and clobber it on exit.
// Share one budget across successors, including cycles and reconverging edges.
pub(super) fn dead(
    items: &[Item],
    targets: &[Option<usize>],
    mut i: usize,
    r: usize,
    left: &mut usize,
) -> bool {
    while *left > 0 && i < items.len() {
        *left -= 1;
        match items[i] {
            Item::Bind(_) => {}
            Item::Word(w) => match word_gpr_effect(w, r) {
                RegEffect::Kill => return true,
                RegEffect::None => {}
                _ => return false,
            },
            Item::Branch { kind, target } => {
                let Some(dest) = targets.get(target.index() as usize).copied().flatten() else {
                    return false;
                };
                match kind {
                    BranchKind::B => {
                        i = dest;
                        continue;
                    }
                    BranchKind::BCond(_) => {}
                    BranchKind::Cbz { rt, .. } | BranchKind::Tbz { rt, .. }
                        if rt.index() as usize != r => {}
                    _ => return false,
                }
                if !dead(items, targets, dest, r, left) {
                    return false;
                }
            }
            // Call26 carries no calling convention. Even X9 may be preserved.
            _ => return false,
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::asm::{AddSubOp, Assembler, SymRef};

    const T: Gpr = Gpr::new(9);
    const N: Gpr = Gpr::new(13);

    #[test]
    fn counter_width_comes_from_add_and_flags_survive() {
        for (set, add, cc) in [(Size::W, Size::X, Cond::Hi), (Size::X, Size::W, Cond::Hs)] {
            let mut a = Assembler::new();
            a.emit(A64Inst::cmp_imm(Size::W, T, 400));
            a.emit(A64Inst::cset(set, T, cc));
            a.mark_debug_inst(17);
            a.emit(A64Inst::add_reg(AddSubOp::Add, add, T, T, N));
            a.emit(A64Inst::cset(Size::W, N, Cond::Ne));
            a.peephole_misc_cleanup();
            let out = a.finish().unwrap();
            assert_eq!(out.debug_offsets, [(17, 4)]);
            let words = out
                .code
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect::<Vec<_>>();
            assert_eq!(
                words,
                [
                    encode(&A64Inst::cmp_imm(Size::W, T, 400)),
                    encode(&A64Inst::cinc(add, T, N, cc)),
                    encode(&A64Inst::cset(Size::W, N, Cond::Ne)),
                ]
            );
        }
    }

    #[test]
    fn keeps_x9_live_across_a_preserving_call() {
        let mut a = Assembler::new();
        a.emit(A64Inst::cset(Size::W, T, Cond::Eq));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, N, N, T));
        a.bl_sym(SymRef(7), 0);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::new(0), T, 1));
        let expected = a.clone().finish().unwrap().code;
        a.peephole_misc_cleanup();
        assert_eq!(a.finish().unwrap().code, expected);
    }

    #[test]
    fn repeated_counter_only_folds_on_the_copied_edge_when_both_paths_kill() {
        for live in [None, Some(false), Some(true)] {
            let mut a = Assembler::new();
            let [head, latch, done] = std::array::from_fn(|_| a.new_label());
            let add = A64Inst::add_reg(AddSubOp::Add, Size::X, N, N, T);
            let kill = A64Inst::add_imm(AddSubOp::Add, Size::X, T, N, 1);
            let read = A64Inst::cmp_imm(Size::X, T, 0);
            a.bind(latch);
            a.emit(add);
            a.emit(A64Inst::cmp_imm(Size::X, N, 10));
            a.b_cond(Cond::Eq, done);
            a.bind(head);
            a.emit(if live == Some(false) { read } else { kill });
            a.emit(read);
            a.emit(A64Inst::cset(Size::W, T, Cond::Eq));
            a.b(latch);
            a.bind(done);
            a.emit(if live == Some(true) { read } else { kill });
            a.repeat_short_tests([]);
            let count = |inst| {
                a.items
                    .iter()
                    .filter(|i| matches!(i, Item::Word(w) if *w == encode(&inst)))
                    .count()
            };
            assert_eq!(count(add), if live.is_none() { 1 } else { 2 });
            assert_eq!(
                count(A64Inst::cinc(Size::X, N, N, Cond::Eq)),
                usize::from(live.is_none())
            );
        }
    }

    #[test]
    fn keeps_a_separate_entry_pinned_word_or_live_branch_operand() {
        for mode in 0..3 {
            let mut a = Assembler::new();
            let target = a.new_label();
            a.emit(A64Inst::cset(Size::W, T, Cond::Eq));
            if mode == 0 {
                a.bind(target);
            }
            let add = A64Inst::add_reg(AddSubOp::Add, Size::X, N, N, T);
            if mode == 1 {
                a.emit_pinned(add);
            } else {
                a.emit(add);
            }
            if mode == 2 {
                a.cbz(Size::W, T, target);
            }
            if mode != 0 {
                a.bind(target);
            }
            a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, T, N, 1));
            let expected = a.clone().finish().unwrap().code;
            a.peephole_misc_cleanup();
            assert_eq!(a.finish().unwrap().code, expected);
        }
    }

    #[test]
    fn pointer_authentication_reads_the_old_destination() {
        let mut a = Assembler::new();
        a.emit(A64Inst::cset(Size::W, T, Cond::Eq));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, N, N, T));
        a.emit_word(0xdac1_43e9); // XPACI X9
        a.emit(A64Inst::cmp_imm(Size::X, T, 1));
        let expected = a.clone().finish().unwrap().code;
        a.peephole_misc_cleanup();
        assert_eq!(a.finish().unwrap().code, expected);
    }

    #[test]
    fn rejects_shifted_flag_setting_subtract_and_double_use() {
        let add = encode(&A64Inst::add_reg(AddSubOp::Add, Size::X, T, N, T));
        for word in [
            add | (1 << 10),
            add | (1 << 29),
            add | (1 << 30),
            encode(&A64Inst::add_reg(AddSubOp::Add, Size::X, T, T, T)),
        ] {
            assert_eq!(combine(&[Item::Word(word)], &[], 0, 9, Cond::Eq), None);
        }
    }
}
