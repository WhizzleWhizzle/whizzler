//! Drops `mov wD, wS` when nobody looks at the upper half of the register.
//!
//! Selection keeps narrow integers zero-extended to 64 bits, and clears the unspecified upper
//! half of every 32-bit argument on entry. Most readers are 32-bit instructions, which ignore
//! that half anyway, so they can read the argument register itself.

use wz_regalloc::{Constraint, Operand, PReg, VReg};

use crate::enc::{A64Inst, AddrMode, CcmpRhs, Extend, Gpr, LdStOp, LogicOp, RegExtend, Shift, Size};
use crate::vcode::{MKind, MemOp, VCode};

/// Lets the readers of a cleared word read its source, for every copy whose readers all allow it.
///
/// `word_args` lists the registers in which a call or jump passes a 32-bit argument, by the
/// index of the instruction: the upper half of those is unspecified. The copies in `kept` stay.
pub(super) fn forward_word_copies(code: &mut VCode, word_args: &[(u32, PReg)], kept: &[VReg]) {
    let mut source: Vec<Option<VReg>> = vec![None; code.classes.len()];
    let mut has_copies = false;
    for index in 0..code.insts.len() {
        if let Some((cleared, word)) = word_copy(code, index) {
            if !kept.contains(&cleared) {
                source[cleared.index()] = Some(word);
                has_copies = true;
            }
        }
    }
    if !has_copies {
        return;
    }
    reject_redefined(code, &mut source);
    let mut word_args = word_args.to_vec();
    word_args.sort_unstable();
    let mut readers: Vec<(usize, VReg)> = Vec::new();
    for index in 0..code.insts.len() {
        let start = code.insts[index].ops_start as usize;
        for (position, operand) in code.inst_ops(index).iter().enumerate() {
            let &Operand::Use(value, constraint) = operand else {
                continue;
            };
            if source[value.index()].is_none() {
                continue;
            }
            let ignores_upper = match constraint {
                Constraint::AnyReg => reads_word(&code.insts[index].kind, position),
                Constraint::Fixed(reg) => word_args.binary_search(&(index as u32, reg)).is_ok(),
                Constraint::Tied(_) => false,
            };
            if ignores_upper {
                readers.push((start + position, value));
            } else {
                source[value.index()] = None;
            }
        }
    }
    for inputs in code.blocks.iter().flat_map(|block| &block.phi_inputs) {
        for value in inputs {
            source[value.index()] = None;
        }
    }
    for (at, value) in readers {
        if let (Some(word), Operand::Use(_, constraint)) =
            (final_source(&source, value), code.ops[at])
        {
            code.ops[at] = Operand::Use(word, constraint);
        }
    }
}

fn final_source(source: &[Option<VReg>], value: VReg) -> Option<VReg> {
    let mut word = source[value.index()]?;
    while let Some(next) = source[word.index()] {
        word = next;
    }
    Some(word)
}

/// The two registers of a plain `mov wD, wS`.
fn word_copy(code: &VCode, index: usize) -> Option<(VReg, VReg)> {
    let MKind::Real(A64Inst::LogicalShifted {
        op: LogicOp::Orr,
        size: Size::W,
        rn: Gpr::ZR,
        shift: Shift::Lsl,
        amount: 0,
        ..
    }) = code.insts[index].kind
    else {
        return None;
    };
    match *code.inst_ops(index) {
        [Operand::Def(cleared, Constraint::AnyReg), Operand::Use(word, Constraint::AnyReg)]
            if cleared != word =>
        {
            Some((cleared, word))
        }
        _ => None,
    }
}

/// Keeps only the copies between registers that are each written once.
fn reject_redefined(code: &VCode, source: &mut [Option<VReg>]) {
    let mut writes = vec![0u8; source.len()];
    let defs = code.ops.iter().filter_map(|operand| match *operand {
        Operand::Def(value, _) | Operand::EarlyClobber(value, _) => Some(value),
        _ => None,
    });
    let phis = code.blocks.iter().flat_map(|block| block.phis.iter().copied());
    for value in defs.chain(phis) {
        writes[value.index()] = writes[value.index()].saturating_add(1);
    }
    for (cleared, word) in source.iter_mut().enumerate() {
        if word.is_some_and(|word| writes[cleared] != 1 || writes[word.index()] != 1) {
            *word = None;
        }
    }
}

/// Whether the instruction ignores bits 63:32 of its operand at `position`.
fn reads_word(kind: &MKind, position: usize) -> bool {
    let is_here = |reg: Gpr| !reg.is_sp() && !reg.is_zr() && usize::from(reg.index()) == position;
    match kind {
        MKind::BrZero { size: Size::W, .. } => true,
        MKind::BrBit { bit, .. } => *bit < 32,
        MKind::Mem { load: false, op: MemOp::Int(op), zero: false, .. } => {
            position == 0 && stores_at_most_a_word(*op)
        }
        MKind::Real(inst) => match *inst {
            A64Inst::AddSubImm { size: Size::W, rd, .. }
            | A64Inst::AddSubShifted { size: Size::W, rd, .. }
            | A64Inst::AddSubExtended { size: Size::W, rd, .. }
            | A64Inst::LogicalShifted { size: Size::W, rd, .. }
            | A64Inst::LogicalImm { size: Size::W, rd, .. }
            | A64Inst::DataProc1 { size: Size::W, rd, .. }
            | A64Inst::Bitfield { size: Size::W, rd, .. }
            | A64Inst::Extr { size: Size::W, rd, .. }
            | A64Inst::CondSelect { size: Size::W, rd, .. } => !is_here(rd),
            A64Inst::CondCompare { size: Size::W, rn, rhs, .. } => {
                is_here(rn) || matches!(rhs, CcmpRhs::Reg(rm) if is_here(rm))
            }
            A64Inst::AddSubExtended { extend, rn, rm, .. } => {
                is_here(rm) && !is_here(rn) && !matches!(extend, Extend::Uxtx | Extend::Sxtx)
            }
            A64Inst::LoadStore { op, rt, rn, mode } => {
                let is_word_index = matches!(
                    mode,
                    AddrMode::Reg { rm, extend: RegExtend::Uxtw | RegExtend::Sxtw, .. }
                        if is_here(rm)
                );
                let is_word_data = is_here(rt) && stores_at_most_a_word(op);
                !is_here(rn) && (is_word_index || is_word_data)
            }
            _ => false,
        },
        _ => false,
    }
}

fn stores_at_most_a_word(op: LdStOp) -> bool {
    matches!(op, LdStOp::Strb | LdStOp::Strh | LdStOp::StrW)
}

#[cfg(test)]
#[path = "word_copies_tests.rs"]
mod tests;
