//! A short scan partitions two integers at successively wider bit boundaries.
//! Keep its two early continuations shared and specialize only the pure loop.
use super::*;

// Bound failed whole-function use checks per pass as well as successful scans.
pub(super) const MAX_ATTEMPTS: usize = 4;

pub(super) fn candidate(lp: &LoopInfo) -> bool {
    lp.children.is_empty()
        && lp.blocks.len() <= 8
        && lp.exiting_blocks.len() == 3
        && lp.exit_blocks.len() == 3
}

pub(super) struct Masks {
    bit: ValueId,
    low: ValueId,
    high: ValueId,
    width: u8,
    scale: u128,
}

fn args<const N: usize>(f: &Function, v: ValueId, op: Opcode) -> Option<[ValueId; N]> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i = f.insts.get(meta.def as usize)?;
    if i.op != op || i.flags != InstFlags::NONE {
        return None;
    }
    let raw: [u32; N] = f.inst_raw_operands(i).try_into().ok()?;
    Some(raw.map(ValueId::new))
}

fn with_constant(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, u128)> {
    let [a, b] = args(f, v, op)?;
    if let Some((k, _)) = const_int_of(f, b) {
        Some((a, k))
    } else {
        Some((b, const_int_of(f, a)?.0))
    }
}

impl Masks {
    pub(super) fn find(f: &Function, lp: &LoopInfo, iv: ValueId) -> Option<Self> {
        for &bb in &lp.blocks {
            for id in f.block_insts(bb) {
                match f.insts[id.index()].op {
                    Opcode::Phi if bb == lp.header => {}
                    Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::And
                    | Opcode::Not
                    | Opcode::Trunc
                    | Opcode::Shl
                    | Opcode::ICmp
                    | Opcode::Branch
                    | Opcode::Jump => {}
                    _ => return None,
                }
            }
        }
        f.block_insts(lp.header).find_map(|id| {
            let i = &f.insts[id.index()];
            if i.op != Opcode::Not {
                return None;
            }
            let high = i.result;
            let [low] = args(f, high, Opcode::Not)?;
            let [bit, one] = args(f, low, Opcode::Sub)?;
            let [base, count] = args(f, bit, Opcode::Shl)?;
            let (1, width @ (32 | 64)) = const_int_of(f, base)? else {
                return None;
            };
            if const_int_of(f, one)? != (1, width) || f.value_type(count)?.int_bits()? != width {
                return None;
            }
            // The count can be narrowed *after* masking the wider IV product.
            let masked = if f.value_type(count)? == f.value_type(iv)? {
                count
            } else {
                let [wide] = args(f, count, Opcode::Trunc)?;
                wide
            };
            let (product, limit) = with_constant(f, masked, Opcode::And)?;
            let (index, scale) = with_constant(f, product, Opcode::Mul)?;
            if index != iv || limit != u128::from(width - 1) || !(1..=limit).contains(&scale) {
                return None;
            }
            Some(Self {
                bit,
                low,
                high,
                width,
                scale,
            })
        })
    }

    // Late unroll after loop rotation has no guaranteed SCCP cleanup. The
    // low log2(width) bits survive both wrapping multiplication and truncation.
    pub(super) fn constant(&self, value: ValueId, iv: u128) -> Option<u128> {
        if value != self.bit && value != self.low && value != self.high {
            return None;
        }
        let bit = 1u128 << (iv.wrapping_mul(self.scale) & u128::from(self.width - 1));
        Some(if value == self.bit {
            bit
        } else if value == self.low {
            bit - 1
        } else {
            mask_bits(self.width) ^ (bit - 1)
        })
    }
}

// Preserve dispatch priority. Rotation can expose the bottom test after
// the main unroll pass, so retry just these small scans at the late hook.
pub(crate) fn late_unroll(
    f: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if dispatch::late_unroll(f, module, analyses) {
        return true;
    }
    let arch = match f.meta.target_features {
        wz_target::CpuFeatures::AArch64(_) => wz_target::Arch::AArch64,
        wz_target::CpuFeatures::X86_64(_) => wz_target::Arch::X86_64,
        _ => return false,
    };
    let (g, d, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
    let candidates = loops.loops.iter().filter(|lp| {
        tiers.tier(lp.header) == Tier::Hot
            && candidate(lp)
            && f.block_insts(lp.header)
                .take(32)
                .any(|id| f.insts[id.index()].op == Opcode::Shl)
    });
    for lp in candidates.take(MAX_ATTEMPTS) {
        if let Some(plan) = analyze_loop(
            f,
            g,
            d,
            lp,
            tiers,
            arch,
            true,
            MaskSearch::LateOnly,
        ) {
            emit_unrolled_small_loop(f, &plan);
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests;
