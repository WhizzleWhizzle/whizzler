//! Switch lowering (`Opcode::Switch`) with unsigned zero-extended scrutinee elision,
//! loop-aware jump-table threshold, and peeled-outlier PIC jump-table selection.

use wz_ir::{BlockId, Function, Inst, Opcode, TypeId, ValueFlags, ValueId};
use wz_regalloc::{Operand, RegClass};

use super::LowerCtx;
use crate::CodegenError;
use crate::enc::regs::{Gpr, GprSize};
use crate::regs::preg_gpr;
use crate::vcode::{
    AluOp, MBlock, MKind, Switch128Data, SwitchJumpTableData, def_any, def_tied, use_any,
};

/// Returns `true` when `v` (of type `I8`/`I16`/`I32`) is guaranteed to already have bits
/// `width..64` zeroed in its `Gpr64` register (`movzx r32, byte/word [mem]` or `mov r32, [mem]`).
fn is_already_zext_64(func: &Function, v: ValueId, ty: TypeId) -> bool {
    if !matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32) {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    matches!(inst.op, Opcode::Load | Opcode::AtomicLoad)
}

impl LowerCtx<'_> {
    /// Lowers `Opcode::Switch` with peeled-outlier PIC jump-table detection (`07-wz-x86_64.md` §3.4).
    pub(super) fn lower_switch(&mut self, inst: Inst) -> Result<(), CodegenError> {
        self.flush_carry_before_clobber();
        let ops = self.func.inst_raw_operands(&inst);
        let scrutinee = ValueId::new(ops[0]);
        let def_ir = BlockId::new(ops[1]);
        let def_m = self.edge_target(def_ir)?;

        // Single-successor terminator MUST have zero operands under `wz-regalloc` rules.
        if self.cfg.blocks[self.cur_mblock as usize].succs.len() <= 1 {
            self.vcode.push_inst(MKind::Jmp { target: def_m }, &[]);
            return Ok(());
        }

        let sw = self
            .func
            .aux_switches
            .get(inst.aux as usize)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-x86_64: invalid SwitchData index".to_owned()))?;

        let ty = self.val_ty(scrutinee);
        if ty == TypeId::I128 {
            let (lo, hi) = self.val_pair(scrutinee)?;
            let mut cases128: Vec<(u128, MBlock)> = Vec::with_capacity(sw.cases.len());
            for &(raw_key, target_ir) in &sw.cases {
                let target_m = self.edge_target(target_ir)?;
                if target_m == def_m {
                    continue;
                }
                cases128.push((raw_key, target_m));
            }
            cases128.sort_unstable_by_key(|&(k, _)| k);
            cases128.dedup_by_key(|e| e.0);
            self.vcode.push_inst(
                MKind::Switch128(Box::new(Switch128Data {
                    cases: cases128,
                    default: def_m,
                })),
                &[use_any(lo), use_any(hi)],
            );
            return Ok(());
        }

        // Collect live (non-default) cases and choose unsigned vs signed extension for narrow
        // scrutinees (`I8`/`I16`/`I32`): prefer unsigned whenever the unsigned span is no worse
        // than the signed span, eliminating `movsx` completely on `Load(I8/I16/I32)` scrutinees.
        let mut raw_cases: Vec<(u128, MBlock)> = Vec::with_capacity(sw.cases.len());
        for &(raw_key, target_ir) in &sw.cases {
            let target_m = self.edge_target(target_ir)?;
            if target_m == def_m {
                continue;
            }
            raw_cases.push((raw_key, target_m));
        }

        let use_unsigned = match ty {
            TypeId::I8 | TypeId::I16 | TypeId::I32 if !raw_cases.is_empty() => {
                let (mut u_lo, mut u_hi) = (i64::MAX, i64::MIN);
                let (mut s_lo, mut s_hi) = (i64::MAX, i64::MIN);
                for &(rk, _) in &raw_cases {
                    let (uk, sk) = match ty {
                        TypeId::I8 => (i64::from(rk as u8), i64::from(rk as u8 as i8)),
                        TypeId::I16 => (i64::from(rk as u16), i64::from(rk as u16 as i16)),
                        _ => (i64::from(rk as u32), i64::from(rk as u32 as i32)),
                    };
                    u_lo = u_lo.min(uk);
                    u_hi = u_hi.max(uk);
                    s_lo = s_lo.min(sk);
                    s_hi = s_hi.max(sk);
                }
                i128::from(u_hi) - i128::from(u_lo) <= i128::from(s_hi) - i128::from(s_lo)
            }
            _ => false,
        };

        let mut key_reg = self.val_reg(scrutinee)?;
        match ty {
            TypeId::I1 => {
                let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                self.vcode.push_inst(
                    MKind::AluRI {
                        op: AluOp::And,
                        size: GprSize::B32,
                        imm: 1,
                    },
                    &[use_any(key_reg), def_tied(tmp, 0)],
                );
                key_reg = tmp;
            }
            TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                if !(use_unsigned && is_already_zext_64(self.func, scrutinee, ty)) {
                    let src_size = match ty {
                        TypeId::I8 => GprSize::B8,
                        TypeId::I16 => GprSize::B16,
                        _ => GprSize::B32,
                    };
                    let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                    self.vcode.push_inst(
                        MKind::MovExtend {
                            src_size,
                            dst_size: GprSize::B64,
                            signed: !use_unsigned,
                        },
                        &[use_any(key_reg), def_any(tmp)],
                    );
                    key_reg = tmp;
                }
            }
            TypeId::I64 => {}
            other => {
                return Err(CodegenError::unsupported(&format!(
                    "switch on type {other}"
                )));
            }
        }

        let mut cases: Vec<(i64, MBlock)> = Vec::with_capacity(raw_cases.len());
        for (raw_key, target_m) in raw_cases {
            let key = match ty {
                TypeId::I1 => (raw_key & 1) as i64,
                TypeId::I8 => {
                    if use_unsigned {
                        i64::from(raw_key as u8)
                    } else {
                        i64::from(raw_key as u8 as i8)
                    }
                }
                TypeId::I16 => {
                    if use_unsigned {
                        i64::from(raw_key as u16)
                    } else {
                        i64::from(raw_key as u16 as i16)
                    }
                }
                TypeId::I32 => {
                    if use_unsigned {
                        i64::from(raw_key as u32)
                    } else {
                        i64::from(raw_key as u32 as i32)
                    }
                }
                _ => raw_key as u64 as i64,
            };
            cases.push((key, target_m));
        }
        cases.sort_unstable_by_key(|&(k, _)| k);
        cases.dedup_by_key(|e| e.0);

        let skip_peeling = self.func.meta.opt_level == wz_target::OptLevel::MinSize;
        // Inside loops, 4-case switches (e.g. `PathAndQuery::from_shared`'s `{0, 1, 2, 3}`
        // byte classifier) are much faster as direct `test`/`cmp`+`je` chains than an indirect
        // jump table (`cmp 3; ja; lea; movsxd; add; jmp r10`).
        let min_core_cases = if self.cfg.blocks[self.cur_mblock as usize].loop_depth > 0 {
            5
        } else {
            4
        };
        let data = build_switch_table_data(cases, def_m, skip_peeling, min_core_cases);
        let clobbers = wz_regalloc::PRegSet::empty().with(preg_gpr(Gpr::R10));
        self.vcode.push_inst(
            MKind::SwitchJumpTable(Box::new(data)),
            &[use_any(key_reg), Operand::CallClobberSet(clobbers)],
        );
        Ok(())
    }
}

/// Selects a compact PIC jump table with `0..=3` peeled sparse outliers per `07-wz-x86_64.md` §3.4,
/// or falls back to a pure compare-and-branch list (`targets.is_empty()`) for sparse switches.
fn build_switch_table_data(
    cases: Vec<(i64, MBlock)>,
    default: MBlock,
    skip_peeling: bool,
    min_core_cases: usize,
) -> SwitchJumpTableData {
    const MAX_TABLE_ENTRIES: i128 = 4096;

    let n = cases.len();
    if n < min_core_cases {
        return SwitchJumpTableData {
            core_lo: 0,
            core_hi: -1,
            outliers: cases,
            targets: Vec::new(),
            default,
        };
    }

    let full_span = i128::from(cases[n - 1].0) - i128::from(cases[0].0) + 1;
    let mut best: Option<(usize, usize, i128)> = None;
    let max_peel = if skip_peeling { 0usize } else { 3usize };

    for peel in 0..=max_peel {
        if n < min_core_cases + peel {
            break;
        }
        for left in 0..=peel {
            let right = peel - left;
            let core = &cases[left..n - right];
            let lo = core[0].0;
            let hi = core[core.len() - 1].0;
            let span = i128::from(hi) - i128::from(lo) + 1;
            if span <= 0 || span > MAX_TABLE_ENTRIES {
                continue;
            }
            // Core density >= 40%.
            if (core.len() as i128) * 100 < span * 40 {
                continue;
            }
            // Peeled outliers must shrink span by >= 2x (`07-wz-x86_64.md` §3.4).
            if peel > 0 && full_span < span * 2 {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, _, best_span)) => span < best_span,
            };
            if replace {
                best = Some((left, right, span));
            }
        }
    }

    if let Some((left, right, span)) = best {
        let core = &cases[left..n - right];
        let core_lo = core[0].0;
        let core_hi = core[core.len() - 1].0;
        let mut outliers = Vec::with_capacity(left + right);
        outliers.extend_from_slice(&cases[..left]);
        outliers.extend_from_slice(&cases[n - right..]);
        let mut targets = vec![default; span as usize];
        for &(k, tgt) in core {
            let idx = (i128::from(k) - i128::from(core_lo)) as usize;
            targets[idx] = tgt;
        }
        SwitchJumpTableData {
            core_lo,
            core_hi,
            outliers,
            targets,
            default,
        }
    } else {
        SwitchJumpTableData {
            core_lo: 0,
            core_hi: -1,
            outliers: cases,
            targets: Vec::new(),
            default,
        }
    }
}
