//! Per-loop integer and vector constant hoisting helpers for AArch64 isel.

use wz_regalloc::VReg;

use super::Lower;
use crate::FxHashMap;
use crate::cfg::MachCfg;
use crate::vcode::MBlock;

/// Pre-materialized hoisted integer constants `u64 -> [(def_mblock, VReg)]`.
pub(super) type HoistedImms = FxHashMap<u64, Vec<(MBlock, VReg)>>;

impl Lower<'_> {
    pub(super) fn signed_magic(&mut self, bits: u64) -> VReg {
        if !self.is_o0
            && let Some((k, r)) = self.last_magic
            && k == bits
        {
            return r;
        }
        let r = self.iconst(bits);
        self.last_magic = Some((bits, r));
        r
    }

    /// Looks up the most specific dominating preheader-hoisted GPR constant for `bits`.
    pub(super) fn lookup_hoisted_imm(&self, bits: u64) -> Option<VReg> {
        let entries = self.hoisted_imms.get(&bits)?;
        let mut best: Option<(MBlock, VReg)> = None;
        for &(def_mb, r) in entries {
            if !self.cfg.dominates(def_mb, self.cur) {
                continue;
            }
            if best.is_none_or(|(prev_mb, _)| self.cfg.dominates(prev_mb, def_mb)) {
                best = Some((def_mb, r));
            }
        }
        best.map(|(_, r)| r)
    }
}

/// Places hoisted loop integer constants into `hoisted_imms_plan`. When a constant
/// spans multiple disjoint loops whose common dominator would lift into a branching `bb0`
/// even though every individual loop has its own non-entry preheader (e.g. `PosInt` and
/// `NegInt` `itoa` loops in `Number::serialize`), hoists separately into each loop's own
/// preheader so non-looping arms (floats, small integers) pay zero materialization cost.
pub(super) fn place_hoisted_imm_candidates(
    cfg: &MachCfg,
    hoisted_imms_plan: &mut FxHashMap<MBlock, Vec<u64>>,
    candidates: Vec<(u32, u32, u64, Vec<MBlock>, bool)>,
    block_has_call: &[bool],
    mut path_has_flag: impl FnMut(&[bool], MBlock, &[MBlock]) -> bool,
    dom_outside_loops: &dyn Fn(&[MBlock]) -> Option<MBlock>,
) {
    let entry_branches = cfg.blocks[0].succs.len() > 1;
    let mut placed_per_dom: FxHashMap<MBlock, usize> = FxHashMap::default();
    let mut total_placed = 0usize;

    for (cost, _uses, val, use_blocks, reg_only_alu) in candidates {
        if total_placed >= 32 || use_blocks.is_empty() {
            continue;
        }
        let Some(mut dom) = dom_outside_loops(&use_blocks) else {
            continue;
        };
        // Split disjoint loops that each have their own non-entry preheader instead of
        // lifting loop constants all the way into a branching `bb0`.
        if dom == 0 && entry_branches && use_blocks.len() >= 2 {
            let mut by_dom: Vec<(MBlock, Vec<MBlock>)> = Vec::new();
            let mut all_non_entry = true;
            for &ub in &use_blocks {
                match dom_outside_loops(&[ub]) {
                    Some(ldom) if ldom != 0 => {
                        if let Some((_, g)) = by_dom.iter_mut().find(|(d, _)| *d == ldom) {
                            g.push(ub);
                        } else {
                            by_dom.push((ldom, vec![ub]));
                        }
                    }
                    _ => {
                        all_non_entry = false;
                        break;
                    }
                }
            }
            if all_non_entry
                && by_dom.len() >= 2
                && by_dom.iter().any(|&(d, _)| cfg.idom[d as usize] != 0)
            {
                by_dom.sort_by_key(|(d, _)| *d);
                for (ldom, group) in by_dom {
                    if total_placed >= 32 {
                        break;
                    }
                    let has_call =
                        block_has_call[ldom as usize] || path_has_flag(block_has_call, ldom, &group);
                    if cost <= 1 && (has_call || (!reg_only_alu && val <= u64::from(u32::MAX))) {
                        continue;
                    }
                    let cap = if has_call { 4 } else { 6 };
                    let used = placed_per_dom.get(&ldom).copied().unwrap_or(0);
                    if used >= cap {
                        continue;
                    }
                    hoisted_imms_plan.entry(ldom).or_default().push(val);
                    *placed_per_dom.entry(ldom).or_insert(0) += 1;
                    total_placed += 1;
                }
                continue;
            }
        }

        let mut has_call_in_loop =
            block_has_call[dom as usize] || path_has_flag(block_has_call, dom, &use_blocks);
        // When a loop-invariant constant spans multiple inner loops separated by outer-loop
        // calls (e.g. parser whitespace bitmask `0x100002600` across inner scan loops inside
        // a call-containing outer loop), hoist separately into each call-free inner preheader
        // so inner loops use free caller-saved regs with zero callee-saved pressure.
        if has_call_in_loop && (cost >= 2 || reg_only_alu || val > u64::from(u32::MAX)) {
            let mut by_dom: Vec<(MBlock, Vec<MBlock>)> = Vec::new();
            for &ub in &use_blocks {
                if let Some(ldom) = dom_outside_loops(&[ub]) {
                    if let Some((_, g)) = by_dom.iter_mut().find(|(d, _)| *d == ldom) {
                        g.push(ub);
                    } else {
                        by_dom.push((ldom, vec![ub]));
                    }
                }
            }
            by_dom.sort_by_key(|(d, _)| *d);
            let mut call_free_placed = 0usize;
            let mut remaining_has_call = false;
            for (ldom, group) in by_dom {
                let l_has_call =
                    block_has_call[ldom as usize] || path_has_flag(block_has_call, ldom, &group);
                if l_has_call {
                    remaining_has_call = true;
                    continue;
                }
                if ldom == 0 && entry_branches && cost < 2 && val <= u64::from(u32::MAX) {
                    continue;
                }
                if total_placed >= 32 {
                    break;
                }
                let used = placed_per_dom.get(&ldom).copied().unwrap_or(0);
                if used >= 6 {
                    continue;
                }
                hoisted_imms_plan.entry(ldom).or_default().push(val);
                *placed_per_dom.entry(ldom).or_insert(0) += 1;
                total_placed += 1;
                call_free_placed += 1;
            }
            if call_free_placed > 0 && !remaining_has_call {
                continue;
            }
        }
        if has_call_in_loop {
            let max_depth = use_blocks
                .iter()
                .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                .max()
                .unwrap_or(0);
            let min_depth = use_blocks
                .iter()
                .map(|&ub| cfg.blocks[ub as usize].loop_depth)
                .min()
                .unwrap_or(0);
            if max_depth > min_depth {
                let deepest: Vec<MBlock> = use_blocks
                    .iter()
                    .copied()
                    .filter(|&ub| cfg.blocks[ub as usize].loop_depth == max_depth)
                    .collect();
                if let Some(deep_dom) = dom_outside_loops(&deepest)
                    && !block_has_call[deep_dom as usize]
                    && !path_has_flag(block_has_call, deep_dom, &deepest)
                    && cost <= 1
                {
                    dom = deep_dom;
                    has_call_in_loop = false;
                }
            }
        }
        if cost <= 1 && (has_call_in_loop || (!reg_only_alu && val <= u64::from(u32::MAX))) {
            continue;
        }
        let dom_cap = if has_call_in_loop { 4 } else { 6 };
        let dom_used = placed_per_dom.get(&dom).copied().unwrap_or(0);
        if dom_used >= dom_cap {
            continue;
        }
        if dom == 0 && entry_branches {
            let arms_with_use = cfg.blocks[0]
                .succs
                .iter()
                .filter(|&&s| use_blocks.iter().any(|&ub| cfg.dominates(s, ub)))
                .count();
            let allow_call_free_loop =
                !has_call_in_loop && (cost >= 2 || val > u64::from(u32::MAX));
            if !allow_call_free_loop && ((cost < 3 && arms_with_use < 2) || arms_with_use == 1) {
                continue;
            }
        }
        hoisted_imms_plan.entry(dom).or_default().push(val);
        *placed_per_dom.entry(dom).or_insert(0) += 1;
        total_placed += 1;
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Module, Opcode, Signature,
        TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use super::super::{Lowered, ModuleInfo, lower_function_with_opt};
    use crate::ModuleCtx;
    use crate::enc::SymRef;
    use crate::vcode::MKind;

    fn lower_aggressive(m: &Module, fid: wz_ir::FuncId) -> Lowered {
        verify_module(m).expect("test IR must verify");
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> =
            ((m.func_index.len() as u32)..((m.func_index.len() + m.data_objects.len()) as u32))
                .map(SymRef)
                .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[],
            first_free_sym: (m.func_index.len() + m.data_objects.len()) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(m, &ctx);
        lower_function_with_opt(&mi, m.defined_func(fid).unwrap(), OptLevel::Aggressive).unwrap()
    }

    #[test]
    fn hoisted_imms_splits_guarded_sibling_loops_out_of_branching_entry() {
        const MAGIC: u64 = 0x346d_c5d6_3886_594b;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function(
            "number_serialize_like_two_guarded_loops",
            sig,
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let [entry, arm_a, pre_a, loop_a, arm_b, pre_b, loop_b, ret_bb] = [
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
            ];
            let (tag, n) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c10k = fb.const_int(TypeId::I64, 10_000);
            let is_neg = fb.icmp(ICmpPred::Eq, tag, c1);
            fb.branch(is_neg, arm_a, arm_b);

            let mut acc_outs = Vec::new();
            for (arm, pre, hdr) in [(arm_a, pre_a, loop_a), (arm_b, pre_b, loop_b)] {
                fb.switch_to_block(arm);
                let big = fb.icmp(ICmpPred::Uge, n, c10k);
                fb.branch(big, pre, ret_bb);

                fb.switch_to_block(pre);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (p_i, i) = fb.phi(TypeId::I64, &[(pre, n)]);
                let (p_acc, acc) = fb.phi(TypeId::I64, &[(pre, n)]);
                let cm = fb.const_int(TypeId::I64, u128::from(MAGIC));
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, acc, cm);
                let i_next = fb.sub(i, c1);
                let again = fb.icmp(ICmpPred::Ne, i_next, z);
                fb.add_phi_incoming(p_i, hdr, i_next);
                fb.add_phi_incoming(p_acc, hdr, prod);
                fb.branch(again, hdr, ret_bb);
                acc_outs.push((arm, hdr, prod));
            }
            fb.switch_to_block(ret_bb);
            let (_, res) = fb.phi(
                TypeId::I64,
                &[
                    (acc_outs[0].0, n),
                    (acc_outs[0].1, acc_outs[0].2),
                    (acc_outs[1].0, n),
                    (acc_outs[1].1, acc_outs[1].2),
                ],
            );
            fb.ret(&[res]);
        }
        let lowered = lower_aggressive(&m, fid);
        let b0 = &lowered.vcode.blocks[0];
        let entry_has_magic = lowered.vcode.insts[b0.start as usize..b0.end as usize]
            .iter()
            .any(|vi| matches!(vi.kind, MKind::Const { bits } if bits == MAGIC));
        assert!(
            !entry_has_magic,
            "cost-4 constant used in two guarded sibling loops must hoist to each loop preheader, not bb0"
        );
        let magic_blocks = lowered
            .vcode
            .blocks
            .iter()
            .filter(|b| {
                lowered.vcode.insts[b.start as usize..b.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Const { bits } if bits == MAGIC))
            })
            .count();
        assert_eq!(magic_blocks, 2, "expected MAGIC hoisted separately into both preheaders");
    }

    #[test]
    fn hoisted_vconsts_rewrites_gvn_entry_const_vec_in_call_free_inner_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let ext = m.declare_extern_func(
            "ext_sink",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Aapcs64),
        );
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function(
            "gvn_entry_const_vec_used_in_inner_loop",
            sig,
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let [entry, pre, hdr, exit] = [
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
            ];
            let (ptr, n) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            // GVN-hoisted ConstVec in bb0, followed by a call that clobbers vector regs.
            let cv22 = fb.const_vec(TypeId::V128_I8, &[0x22u8; 16]);
            fb.call(ext, &[n], TypeId::VOID, None, None);
            fb.jump(pre);

            fb.switch_to_block(pre);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_i, i) = fb.phi(TypeId::I64, &[(pre, n)]);
            let (p_ptr, cur_p) = fb.phi(TypeId::PTR, &[(pre, ptr)]);
            let v = fb.load(cur_p, TypeId::V128_I8, 1);
            let cmp = fb.icmp(ICmpPred::Eq, v, cv22);
            let mm = fb.vec_movemask(cmp, TypeId::I16);
            let z16 = fb.const_int(TypeId::I16, 0);
            let hit = fb.icmp(ICmpPred::Ne, mm, z16);
            let next_p = fb.ptr_offset(cur_p, c16);
            let i_next = fb.sub(i, c1);
            let cont = fb.icmp(ICmpPred::Ne, i_next, z);
            let no_hit = fb.unop(Opcode::Not, InstFlags::NONE, hit);
            let keep = fb.binop(Opcode::And, InstFlags::NONE, cont, no_hit);
            fb.add_phi_incoming(p_i, hdr, i_next);
            fb.add_phi_incoming(p_ptr, hdr, next_p);
            fb.branch(keep, hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[i_next]);
        }
        let lowered = lower_aggressive(&m, fid);
        let pre_vreg = lowered.vcode.blocks[1..]
            .iter()
            .find_map(|blk| {
                lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .find_map(|vi| match vi.kind {
                        MKind::VConst { idx }
                            if lowered.vcode.vconsts[idx as usize] == [0x22u8; 16] =>
                        {
                            lowered.vcode.ops[vi.ops_start as usize].vreg()
                        }
                        _ => None,
                    })
            })
            .expect("expected pinned 0x22 VConst hoisted into call-free loop preheader");
        assert!(
            lowered.vcode.remat[pre_vreg.index()].is_none(),
            "hoisted preheader VConst must stay pinned (remat = None)"
        );
        let used_in_loop = lowered.vcode.blocks[1..].iter().any(|blk| {
            lowered.vcode.insts[blk.start as usize..blk.end as usize]
                .iter()
                .any(|vi| {
                    !matches!(vi.kind, MKind::VConst { .. })
                        && lowered.vcode.ops
                            [vi.ops_start as usize..(vi.ops_start + u32::from(vi.ops_len)) as usize]
                            .iter()
                            .any(|op| op.vreg() == Some(pre_vreg))
                })
        });
        assert!(
            used_in_loop,
            "inner loop must consume pinned preheader VConst VReg instead of bb0 remat VReg"
        );
    }
}
