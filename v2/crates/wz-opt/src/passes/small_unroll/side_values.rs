//! Keep a dedicated side exit shared when specializing a short dispatch.
//! Instead of duplicating its continuation or unwind machinery, merge
//! the loop values on the precise iteration that took the side edge.
use super::*;

/// Returns `true` when an innermost hot pure-read early-exit compare loop (`<= 3` blocks,
/// `<= 26` insts, `>= 2` scalar loads, 2 exits) may be checked up to `trip = 32` for full
/// unrolling with a shared side exit.
pub(super) fn allow_trip32(
    func: &Function,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    total_insts: usize,
) -> bool {
    if !(lp.children.is_empty()
        && lp.blocks.len() <= 3
        && total_insts <= 26
        && cold_tiers.tier(lp.header) == Tier::Hot
        && lp.exit_blocks.len() == 2
        && !lp
            .blocks
            .iter()
            .any(|b| func.blocks[b.index()].region.is_valid()))
    {
        return false;
    }
    let mut scalar_loads = 0usize;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || func.value_type(inst.result).is_some_and(TypeId::is_vec)
                    {
                        return false;
                    }
                    scalar_loads += 1;
                }
                Opcode::Phi
                | Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::Add
                | Opcode::Sub
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Trunc
                | Opcode::Bitcast
                | Opcode::PtrOffset
                | Opcode::PtrToInt
                | Opcode::ICmp
                | Opcode::Select
                | Opcode::Branch
                | Opcode::Jump
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                _ => return false,
            }
        }
    }
    scalar_loads >= 2
}

/// Allows full unrolling (`9..=32` iterations) with shared side-exit Phi merging on hot
/// pure-read early-exit comparison loops (e.g. deflate's 32×8-byte ring-buffer match loop),
/// collapsing induction counters, backedges, and loop-carried address updates into direct
/// `base + const` loads with a single shared mismatch exit.
pub(super) fn wants_early_exit_unroll(
    func: &Function,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    arch: wz_target::Arch,
    total_insts: usize,
    trip: usize,
) -> bool {
    matches!(arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
        && (9..=32).contains(&trip)
        && total_insts.saturating_mul(trip) <= 864
        && allow_trip32(func, lp, cold_tiers, total_insts)
}

/// Allows shared side-exit Phi merging on small fixed-trip pointer-IV loops
/// (e.g. `httparse`'s 8-byte `TOKEN_MAP` SWAR tail loop over `[u8; 8]` on the stack,
/// whose early-break block stores the updated pointer before jumping to the merge).
pub(super) fn can_share_ptr_iv(
    func: &Function,
    arch: wz_target::Arch,
    lp: &LoopInfo,
    is_ptr_iv: bool,
    trip: usize,
    total_insts: usize,
    shape: UnrollShape,
) -> bool {
    matches!(arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
        && is_ptr_iv
        && lp.children.is_empty()
        && (2..=NORMAL_TRIP).contains(&trip)
        && total_insts.saturating_mul(trip) <= 256
        && matches!(
            shape,
            UnrollShape::BottomTested | UnrollShape::TopTested { .. }
        )
        && !lp
            .blocks
            .iter()
            .any(|b| func.blocks[b.index()].region.is_valid())
}

#[derive(Default)]
pub(super) struct Exits {
    edges: Vec<(BlockId, BlockId)>,
    values: Vec<LiveOut>,
}

struct LiveOut {
    source: BlockId,
    dest: BlockId,
    value: ValueId,
    uses: Vec<InstId>,
}

impl Exits {
    pub(super) fn add(&mut self, f: &Function, cfg: &CfgInfo, from: BlockId, to: BlockId) -> bool {
        let block = &f.blocks[to.index()];
        if self.edges.len() >= 8
            || cfg.preds(to) != [from]
            || block.region.is_valid()
            || !block.first_inst.is_valid()
            || !matches!(
                f.insts[f.blocks[from.index()].last_inst.index()].op,
                Opcode::Branch
            )
        {
            return false;
        }
        let first = f.insts[block.first_inst.index()].op;
        if first == Opcode::Phi || first.is_eh_pad() {
            return false;
        }
        self.edges.push((from, to));
        true
    }

    pub(super) fn record(&mut self, dom: &DomTree, bb: BlockId, id: InstId, v: ValueId) -> bool {
        let Some(&(from, to)) = self.edges.iter().find(|&&(_, to)| dom.dominates(to, bb)) else {
            return false;
        };
        if let Some(entry) = self
            .values
            .iter_mut()
            .find(|e| e.dest == to && e.value == v)
        {
            if !entry.uses.contains(&id) {
                entry.uses.push(id);
            }
        } else {
            if self.values.len() >= 16 {
                return false;
            }
            self.values.push(LiveOut {
                source: from,
                dest: to,
                value: v,
                uses: vec![id],
            });
        }
        true
    }

    /// Records a `Phi` incoming use `(pred_bb, v)` routed through a shared side exit `to`
    /// when every incoming occurrence of `v` in `phi_id` is dominated by `to`.
    pub(super) fn record_phi(
        &mut self,
        f: &Function,
        dom: &DomTree,
        phi_id: InstId,
        pred_bb: BlockId,
        v: ValueId,
    ) -> bool {
        let Some(&(_, to)) = self.edges.iter().find(|&&(_, to)| dom.dominates(to, pred_bb)) else {
            return false;
        };
        let phi = &f.insts[phi_id.index()];
        let all_dom = f
            .inst_raw_operands(phi)
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&[p_raw, v_raw]| {
                ValueId::new(v_raw) != v || dom.dominates(to, BlockId::new(p_raw))
            });
        all_dom && self.record(dom, pred_bb, phi_id, v)
    }

    pub(super) fn destination(&self, b: BlockId) -> bool {
        self.edges.iter().any(|&(_, dest)| dest == b)
    }

    pub(super) fn prepare(&self, f: &mut Function) -> Vec<InstId> {
        self.values
            .iter()
            .map(|entry| {
                let first = f.blocks[entry.dest.index()].first_inst;
                let ty = f.value_type(entry.value).unwrap();
                let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
                // The original unreachable loop is removed by CFG cleanup.
                let (ops_start, ops_len) =
                    f.push_operands(&[entry.source.raw(), entry.value.raw()]);
                let id = f.insert_inst_before(
                    first,
                    Inst {
                        op: Opcode::Phi,
                        flags: InstFlags::NONE,
                        result,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                for &user in &entry.uses {
                    replace_use_in_inst(f, user, entry.value, result);
                }
                id
            })
            .collect()
    }

    pub(super) fn extend(
        &self,
        f: &mut Function,
        phis: &[InstId],
        blocks: &FxHashMap<BlockId, BlockId>,
        values: &FxHashMap<ValueId, ValueId>,
    ) {
        for (entry, id) in self.values.iter().zip(phis) {
            let mut ops = f.inst_raw_operands(&f.insts[id.index()]).to_vec();
            ops.extend([blocks[&entry.source].raw(), values[&entry.value].raw()]);
            let args = f.push_operands(&ops);
            let phi = &mut f.insts[id.index()];
            (phi.ops_start, phi.ops_len) = args;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn early_return_gets_the_value_of_the_taken_iteration() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let ty = TypeId::I64;
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("dispatch", vec![ty], vec![ty], CallingConv::C);
        let mut b = m.build_function(id);
        let [pre, h, left, right, test, back, found, end] =
            std::array::from_fn(|_| b.create_block());
        let path: [_; 13] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let z = b.const_int(ty, 0);
        let one = b.const_int(ty, 1);
        let limit = b.const_int(ty, 4);
        b.jump(h);
        b.switch_to_block(h);
        let (p, i) = b.phi(ty, &[(pre, z)]);
        let first = b.icmp(ICmpPred::Eq, i, z);
        b.branch(first, left, right);
        for a in [left, right] {
            b.switch_to_block(a);
            b.jump(test);
        }
        b.switch_to_block(test);
        let (_, bias) = b.phi(ty, &[(left, one), (right, limit)]);
        let val = b.add(i, bias);
        let stop = b.icmp(ICmpPred::Eq, i, b.param(0));
        b.branch(stop, found, path[0]);
        for (k, a) in path.iter().enumerate() {
            b.switch_to_block(*a);
            b.jump(path.get(k + 1).copied().unwrap_or(back));
        }
        b.switch_to_block(back);
        let next = b.add(i, one);
        b.add_phi_incoming(p, back, next);
        let more = b.icmp(ICmpPred::Slt, next, limit);
        b.branch(more, h, end);
        b.switch_to_block(found);
        let r = b.mul(val, bias);
        b.ret(&[r]);
        b.switch_to_block(end);
        b.ret(&[next]);
        b.finish();
        let before = m.finish();
        for n in -1..=4 {
            let after = diff_check_pass(
                &before,
                &SmallConstLoopUnrollPass,
                id,
                &[InterpValue::i64(n)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(CfgInfo::compute(f).preds(found).len() >= 4);
        }
    }

    #[test]
    fn unrolls_8byte_ptr_iv_loop_with_shared_store_side_exit_and_eliminates_slot() {
        use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass, SroaMem2RegPass};
        use crate::pipeline::OptPipeline;
        use wz_ir::Interpreter;

        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "swar_8b_scan",
            vec![TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut b = mb.build_function(fid);
            let (word, out_p) = (b.param(0), b.param(1));
            let slot = b.create_slot(8, 8);
            let pre = b.create_block();
            let hdr = b.create_block();
            let latch = b.create_block();
            let side = b.create_block();
            let done = b.create_block();

            b.switch_to_block(pre);
            let sp = b.addr_of_slot(slot);
            b.store(sp, word, 8);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c8 = b.const_int(TypeId::I64, 8);
            let sp1 = b.ptr_offset(sp, c1);
            let sp8 = b.ptr_offset(sp, c8);
            let bad_byte = b.const_int(TypeId::I8, 0x3A);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (p_next_id, p_next) = b.phi(TypeId::PTR, &[(pre, sp1)]);
            let (idx_id, idx) = b.phi(TypeId::I64, &[(pre, c0)]);
            let (p_cur_id, p_cur) = b.phi(TypeId::PTR, &[(pre, sp)]);
            let ch = b.load(p_cur, TypeId::I8, 1);
            let ok = b.icmp(ICmpPred::Ne, ch, bad_byte);
            b.branch(ok, latch, side);

            b.switch_to_block(latch);
            let is_end = b.icmp(ICmpPred::Eq, p_next, sp8);
            let p_adv = b.ptr_offset(p_next, c1);
            let idx_adv = b.add(idx, c1);
            b.add_phi_incoming(p_next_id, latch, p_adv);
            b.add_phi_incoming(idx_id, latch, idx_adv);
            b.add_phi_incoming(p_cur_id, latch, p_next);
            b.branch(is_end, done, hdr);

            b.switch_to_block(side);
            b.store(out_p, idx, 8);
            b.ret(&[idx]);

            b.switch_to_block(done);
            b.store(out_p, c8, 8);
            b.ret(&[c8]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SmallConstLoopUnrollPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(f);
        assert!(
            !crate::pipeline::cfg_has_rpo_back_edge(&cfg),
            "8-byte PtrIv loop with store side exit must fully unroll"
        );
        let has_slot_addr = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::AddrOfSlot);
        assert!(
            !has_slot_addr,
            "SROA must eliminate the 8-byte stack slot once unrolled"
        );

        let words: [u64; 5] = [
            0x4142_4344_4546_4748, // no ':' -> 8
            0x4142_4344_4546_473A, // ':' at 0 -> 0
            0x4142_4344_3A46_4748, // ':' at 3 -> 3
            0x3A42_4344_4546_4748, // ':' at 7 -> 7
            0x3A3A_3A3A_3A3A_3A3A, // ':' at 0 -> 0
        ];
        for w in words {
            let mut i1 = Interpreter::new(&orig, InterpConfig::default());
            let mut i2 = Interpreter::new(&opt, InterpConfig::default());
            let p1 = InterpValue::Ptr(i1.memory_mut().alloc_external(&[0u8; 8], 8, true));
            let p2 = InterpValue::Ptr(i2.memory_mut().alloc_external(&[0u8; 8], 8, true));
            let r1 = i1.run(fid, &[InterpValue::i64(w as i64), p1]).unwrap().status;
            let r2 = i2.run(fid, &[InterpValue::i64(w as i64), p2]).unwrap().status;
            assert_eq!(r1, r2, "return mismatch for word {w:#018x}");
        }
    }

    #[test]
    fn unrolls_32iter_ring_buffer_match_loop_with_shared_mismatch_exit() {
        use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass};
        use crate::pipeline::OptPipeline;
        use wz_ir::Interpreter;

        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "match_len_32x8",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut b = mb.build_function(fid);
            let (dict, a0, b0) = (b.param(0), b.param(1), b.param(2));
            let pre = b.create_block();
            let hdr = b.create_block();
            let latch = b.create_block();
            let mis = b.create_block();
            let done = b.create_block();
            b.switch_to_block(pre);
            let c0 = b.const_int(TypeId::I32, 0);
            let c1 = b.const_int(TypeId::I32, 1);
            let c32 = b.const_int(TypeId::I32, 32);
            let c8 = b.const_int(TypeId::I64, 8);
            let mask = b.const_int(TypeId::I64, 0xFF);
            let c256 = b.const_int(TypeId::I64, 256);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (i_id, i) = b.phi(TypeId::I32, &[(pre, c0)]);
            let (pa_id, pa) = b.phi(TypeId::I64, &[(pre, a0)]);
            let (pb_id, pb) = b.phi(TypeId::I64, &[(pre, b0)]);
            let ma = b.binop(Opcode::And, InstFlags::NONE, pa, mask);
            let mb_v = b.binop(Opcode::And, InstFlags::NONE, pb, mask);
            let p1 = b.ptr_offset(dict, ma);
            let p2 = b.ptr_offset(dict, mb_v);
            let w1 = b.load(p1, TypeId::I64, 1);
            let w2 = b.load(p2, TypeId::I64, 1);
            let eq = b.icmp(ICmpPred::Eq, w1, w2);
            b.branch(eq, latch, mis);

            b.switch_to_block(latch);
            let na = b.add(pa, c8);
            let nb = b.add(pb, c8);
            let ni = b.add(i, c1);
            b.add_phi_incoming(i_id, latch, ni);
            b.add_phi_incoming(pa_id, latch, na);
            b.add_phi_incoming(pb_id, latch, nb);
            let cont = b.icmp(ICmpPred::Slt, ni, c32);
            b.branch(cont, hdr, done);

            b.switch_to_block(mis);
            let diff = b.binop(Opcode::Xor, InstFlags::NONE, w1, w2);
            let tz = b.unop(Opcode::Ctz, InstFlags::NONE, diff);
            let c3 = b.const_int(TypeId::I64, 3);
            let bytes = b.binop(Opcode::LShr, InstFlags::NONE, tz, c3);
            let off = b.sub(pa, a0);
            let res = b.add(off, bytes);
            b.ret(&[res]);

            b.switch_to_block(done);
            b.ret(&[c256]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SmallConstLoopUnrollPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(f);
        assert!(
            !crate::pipeline::cfg_has_rpo_back_edge(&cfg),
            "32-iter pure-read early-exit loop must fully unroll"
        );
        let mut buf = [0x5Au8; 264];
        for mismatch_at in [0usize, 3, 7, 8, 19, 100, 255, 260] {
            buf.fill(0x5A);
            if mismatch_at < 256 {
                buf[mismatch_at] = 0xA5;
            }
            let mut i1 = Interpreter::new(&orig, InterpConfig::default());
            let mut i2 = Interpreter::new(&opt, InterpConfig::default());
            let p1 = InterpValue::Ptr(i1.memory_mut().alloc_external(&buf, 8, false));
            let p2 = InterpValue::Ptr(i2.memory_mut().alloc_external(&buf, 8, false));
            let r1 = i1.run(fid, &[p1, InterpValue::i64(0), InterpValue::i64(8)]).unwrap().status;
            let r2 = i2.run(fid, &[p2, InterpValue::i64(0), InterpValue::i64(8)]).unwrap().status;
            assert_eq!(r1, r2, "mismatch_at={mismatch_at}");
        }
    }
}
