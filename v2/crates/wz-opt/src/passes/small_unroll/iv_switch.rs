//! Constant-IV `Opcode::Switch` folding for [`SmallConstLoopUnrollPass`].
//!
//! Small constant-trip loops such as `regex_syntax::utf8::Utf8Sequences::next`
//! (`for i in 1..4 { let max = match i { 1 => 0x7f, 2 => 0x7ff, 3 => 0xffff, 4 => 0x10ffff, _ => unreachable!() }; ... }`)
//! dispatch on the loop induction variable `iv`. When unrolled, `iv` becomes a
//! compile-time constant in each iteration so every `Switch` folds directly into
//! a single unconditional `Jump` to its matching case target (never emitting
//! dead arms or the unreachable default panic).

use super::*;

#[inline]
fn resolve_scrutinee(
    func: &Function,
    scrut: ValueId,
    iv: ValueId,
    cur_iv: u128,
) -> Option<u128> {
    if scrut == iv {
        return Some(cur_iv);
    }
    let meta = func.value_meta(scrut)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() != 1 || ValueId::new(ops[0]) != iv {
        return None;
    }
    let dst_bits = func.value_type(scrut)?.int_bits()?;
    match inst.op {
        Opcode::ZExt | Opcode::Trunc => Some(cur_iv & mask_bits(dst_bits)),
        _ => None,
    }
}

pub(super) fn resolve_target(
    func: &Function,
    inst: &Inst,
    iv: ValueId,
    cur_iv: u128,
) -> BlockId {
    let ops = func.inst_raw_operands(inst);
    let scrut = ValueId::new(ops[0]);
    let default_bb = BlockId::new(ops[1]);
    let sw = &func.aux_switches[inst.aux as usize];
    let key = resolve_scrutinee(func, scrut, iv, cur_iv)
        .expect("validated iv-switch must resolve scrutinee");
    sw.cases
        .iter()
        .find(|&&(k, _)| k == key)
        .map(|&(_, tb)| tb)
        .unwrap_or(default_bb)
}

pub(super) fn emit_folded_switch(
    func: &mut Function,
    dst_bb: BlockId,
    inst: &Inst,
    iv: ValueId,
    cur_iv: u128,
    bmap: &FxHashMap<BlockId, BlockId>,
    clonable_side_exits: &FxHashSet<BlockId>,
    cloned_side_exits: &mut FxHashMap<BlockId, BlockId>,
    vmap: &FxHashMap<ValueId, ValueId>,
) {
    let target_orig = resolve_target(func, inst, iv, cur_iv);
    let mapped_t = map_target(func, target_orig, bmap, clonable_side_exits, cloned_side_exits, vmap);
    let (ops_start, ops_len) = func.push_operands(&[mapped_t.raw()]);
    func.append_inst(
        dst_bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

pub(super) fn collect_taken_targets(
    func: &Function,
    lp: &LoopInfo,
    iv: ValueId,
    iv_ty: TypeId,
    iv_init: u128,
    iv_step: i64,
    trip: usize,
) -> Option<FxHashMap<BlockId, FxHashSet<BlockId>>> {
    if !(1..=4).contains(&trip) || !lp.children.is_empty() {
        return None;
    }
    let width = iv_ty.int_bits()?;
    let mask = mask_bits(width);
    let step_u = if iv_step > 0 { 1u128 } else { mask };
    let mut taken: FxHashMap<BlockId, FxHashSet<BlockId>> = FxHashMap::default();
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let inst = func.insts[last.index()];
        if inst.op != Opcode::Switch {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 || func.aux_switches.get(inst.aux as usize).is_none() {
            return None;
        }
        if resolve_scrutinee(func, ValueId::new(ops[0]), iv, iv_init).is_none() {
            return None;
        }
        let mut cur = iv_init & mask;
        let mut tgts: FxHashSet<BlockId> = FxHashSet::default();
        for _ in 0..trip {
            tgts.insert(resolve_target(func, &inst, iv, cur));
            cur = cur.wrapping_add(step_u) & mask;
        }
        taken.insert(bb, tgts);
    }
    (!taken.is_empty()).then_some(taken)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn unrolls_iv_switch_loop_with_outer_phi_side_exit() {
        // Mirrors `regex_syntax::utf8::Utf8Sequences::next`:
        // outer loop over `(start, end)` containing `for i in 1..4` with a 4-arm
        // `Switch(i)` + unreachable default panic and early break feeding `max`
        // back into the outer loop header Phi.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "utf8_seq_split_like",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let start0 = b.param(0);
            let end0 = b.param(1);
            let [
                entry,
                outer_hdr,
                inner_hdr,
                arm1,
                arm2,
                arm3,
                arm4,
                panic_bb,
                join,
                check_hi,
                latch,
                break_bb,
                done,
            ] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(entry);
            let c1_64 = b.const_int(TypeId::I64, 1);
            let c4_64 = b.const_int(TypeId::I64, 4);
            let c0_32 = b.const_int(TypeId::I32, 0);
            let c1_32 = b.const_int(TypeId::I32, 1);
            let m1 = b.const_int(TypeId::I32, 0x7f);
            let m2 = b.const_int(TypeId::I32, 0x7ff);
            let m3 = b.const_int(TypeId::I32, 0xffff);
            let m4 = b.const_int(TypeId::I32, 0x10ffff);
            b.jump(outer_hdr);

            b.switch_to_block(outer_hdr);
            let (end_phi_id, cur_end) = b.phi(TypeId::I32, &[(entry, end0)]);
            let (splits_phi_id, splits) = b.phi(TypeId::I32, &[(entry, c0_32)]);
            b.jump(inner_hdr);

            b.switch_to_block(inner_hdr);
            let (iv_phi_id, iv) = b.phi(TypeId::I64, &[(outer_hdr, c1_64)]);
            let next_iv = b.add(iv, c1_64);
            b.switch(
                iv,
                panic_bb,
                vec![(1, arm1), (2, arm2), (3, arm3), (4, arm4)],
            );

            for (arm, val) in [(arm1, m1), (arm2, m2), (arm3, m3), (arm4, m4)] {
                b.switch_to_block(arm);
                let _ = val;
                b.jump(join);
            }

            b.switch_to_block(panic_bb);
            b.unreachable();

            b.switch_to_block(join);
            let (_, max_v) = b.phi(
                TypeId::I32,
                &[(arm1, m1), (arm2, m2), (arm3, m3), (arm4, m4)],
            );
            let le_max = b.icmp(ICmpPred::Ule, start0, max_v);
            b.branch(le_max, check_hi, latch);

            b.switch_to_block(check_hi);
            let lt_end = b.icmp(ICmpPred::Ult, max_v, cur_end);
            b.branch(lt_end, break_bb, latch);

            b.switch_to_block(latch);
            b.add_phi_incoming(iv_phi_id, latch, next_iv);
            let cont = b.icmp(ICmpPred::Ult, next_iv, c4_64);
            b.branch(cont, inner_hdr, done);

            b.switch_to_block(break_bb);
            let next_splits = b.add(splits, c1_32);
            b.add_phi_incoming(end_phi_id, break_bb, max_v);
            b.add_phi_incoming(splits_phi_id, break_bb, next_splits);
            b.jump(outer_hdr);

            b.switch_to_block(done);
            let ans = b.add(cur_end, splits);
            b.ret(&[ans]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();

        let cases = [
            (0u32, 0x7fu32),
            (0, 0x100),
            (0x80, 0x1000),
            (0x100, 0x20000),
            (0x10000, 0x10ffff),
        ];
        for (s, e) in cases {
            let after = diff_check_pass(
                &before,
                &SmallConstLoopUnrollPass,
                fid,
                &[InterpValue::i32(s as i32), InterpValue::i32(e as i32)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            let reachable_switches = CfgInfo::compute(f)
                .rpo()
                .iter()
                .filter(|&&bb| {
                    let last = f.blocks[bb.index()].last_inst;
                    last.is_valid() && f.insts[last.index()].op == Opcode::Switch
                })
                .count();
            assert_eq!(
                reachable_switches, 0,
                "iv-switch loop must unroll and fold Switch directly to Jump"
            );
        }
    }
}
