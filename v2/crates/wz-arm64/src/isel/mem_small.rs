//! Leaf lowering for non-overlapping dynamic `memcpy` from bounded local `StackSlot`s (`<= 64` B).

use wz_ir::{Opcode, SlotId, ValueId};
use wz_regalloc::{Constraint, Operand};

use crate::CodegenError;
use crate::vcode::{MKind, OpList};

use super::Lower;

const INLINE_COPY_SMALL_MAX: u32 = 64;

impl<'a> Lower<'a> {
    /// Soundly upper-bounds `src`'s backing object size when every reaching base pointer
    /// (tracing `PtrOffset`, `Bitcast`, `Select`, and `Phi` up to 4 hops) is a local
    /// `StackSlot` of `1..=64` bytes. Any non-volatile `memcpy` reading more bytes than the
    /// backing stack slot is UB, so `len <= max_len` holds on all defined executions.
    fn bounded_src_stack_slot_max(&self, root: ValueId) -> Option<u8> {
        let mut work: Vec<(ValueId, u8)> = vec![(root, 0)];
        let mut seen: Vec<ValueId> = vec![root];
        let mut max_size: u32 = 0;

        while let Some((cur, depth)) = work.pop() {
            if depth > 4 {
                return None;
            }
            let di = self.def_inst(cur)?;
            match di.op {
                Opcode::AddrOfSlot => {
                    let slot = SlotId::new(*self.f.inst_raw_operands(di).first()?);
                    let slot = self.f.slots.get(slot.index())?;
                    // A scalable slot's size is a minimum multiplied by vscale.
                    if slot.scalable || slot.size == 0 || slot.size > INLINE_COPY_SMALL_MAX {
                        return None;
                    }
                    max_size = max_size.max(slot.size);
                }
                Opcode::PtrOffset | Opcode::Bitcast => {
                    let next = ValueId::new(*self.f.inst_raw_operands(di).first()?);
                    if !seen.contains(&next) {
                        seen.push(next);
                        work.push((next, depth + 1));
                    }
                }
                Opcode::Select => {
                    let ops = self.f.inst_raw_operands(di);
                    if ops.len() < 3 {
                        return None;
                    }
                    for &w in &ops[1..3] {
                        let next = ValueId::new(w);
                        if !seen.contains(&next) {
                            seen.push(next);
                            work.push((next, depth + 1));
                        }
                    }
                }
                Opcode::Phi => {
                    let ops = self.f.inst_raw_operands(di);
                    if ops.len() < 2 {
                        return None;
                    }
                    for pair in ops.as_chunks::<2>().0 {
                        let next = ValueId::new(pair[1]);
                        if !seen.contains(&next) {
                            seen.push(next);
                            work.push((next, depth + 1));
                        }
                    }
                }
                _ => return None,
            }
        }
        (max_size > 0 && max_size <= INLINE_COPY_SMALL_MAX).then_some(max_size as u8)
    }

    /// Upper-bounds `len` directly when every reaching value (tracing `Select` and `Phi` up
    /// to 3 hops) is a small integer constant `<= 64` (e.g. `Select(b, 4, 5)` for `"true"`/`"false"`).
    fn bounded_len_max(&self, root: ValueId) -> Option<u8> {
        let mut work: Vec<(ValueId, u8)> = vec![(root, 0)];
        let mut seen: Vec<ValueId> = vec![root];
        let mut max_len: u128 = 0;

        while let Some((cur, depth)) = work.pop() {
            if depth > 3 {
                return None;
            }
            if let Some(c) = self.const_int(cur) {
                if c > u128::from(INLINE_COPY_SMALL_MAX) {
                    return None;
                }
                max_len = max_len.max(c);
                continue;
            }
            let di = self.def_inst(cur)?;
            match di.op {
                Opcode::Select => {
                    let ops = self.f.inst_raw_operands(di);
                    if ops.len() < 3 {
                        return None;
                    }
                    for &w in &ops[1..3] {
                        let next = ValueId::new(w);
                        if !seen.contains(&next) {
                            seen.push(next);
                            work.push((next, depth + 1));
                        }
                    }
                }
                Opcode::Phi => {
                    let ops = self.f.inst_raw_operands(di);
                    if ops.len() < 2 {
                        return None;
                    }
                    for pair in ops.as_chunks::<2>().0 {
                        let next = ValueId::new(pair[1]);
                        if !seen.contains(&next) {
                            seen.push(next);
                            work.push((next, depth + 1));
                        }
                    }
                }
                _ => return None,
            }
        }
        (max_len > 0 && max_len <= u128::from(INLINE_COPY_SMALL_MAX)).then_some(max_len as u8)
    }

    /// Lowers a non-volatile, non-overlapping dynamic `memcpy` from a small local stack
    /// buffer (`<= 64` B, e.g. `zmij::Buffer` or `itoa::Buffer`) or with a statically
    /// bounded length `<= 64` B into leaf `MKind::InlineCopySmall` (no `bl _memcpy`,
    /// no `CallClobberSet`, arbitrary GPRs).
    pub(super) fn try_lower_copy_small(
        &mut self,
        dst: ValueId,
        src: ValueId,
        len: ValueId,
    ) -> Result<bool, CodegenError> {
        let Some(max_len) = self
            .bounded_src_stack_slot_max(src)
            .or_else(|| self.bounded_len_max(len))
        else {
            return Ok(false);
        };
        let d = self.reg(dst)?;
        let s = self.reg(src)?;
        let l = self.reg(len)?;
        let t0 = self.new_g();
        let q0 = self.new_f();
        let q1 = self.new_f();
        let mut o = OpList::default();
        o.raw(Operand::Use(d, Constraint::AnyReg));
        o.raw(Operand::Use(s, Constraint::AnyReg));
        o.raw(Operand::Use(l, Constraint::AnyReg));
        o.raw(Operand::EarlyClobber(t0, Constraint::AnyReg));
        o.raw(Operand::EarlyClobber(q0, Constraint::AnyReg));
        o.raw(Operand::EarlyClobber(q1, Constraint::AnyReg));
        self.emit(MKind::InlineCopySmall { max_len }, o);
        Ok(true)
    }
}
