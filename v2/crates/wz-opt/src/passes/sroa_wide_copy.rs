//! Use NEON registers for large copies through otherwise untyped stack slots.
//! Supply field hints only. The scalarizer still decides which bytes to copy
//! and inserts loads and stores at the original memcpy sites.
use super::*;

type Slices = Option<Vec<(u32, u32, TypeId)>>;

pub(super) fn hint_slots(
    cfg: &OptPipelineConfig,
    func: &Function,
    live: &[InstId],
    ptrs: &FxHashMap<ValueId, SlotPtrInfo>,
    dq: &[bool],
    writes: &[u128],
    slices: &mut [Slices],
) {
    if !cfg.allow_uninit_memcpy_scalarize
        || !matches!(cfg.target.target.features, wz_target::CpuFeatures::AArch64(cpu) if cpu.neon)
        || !matches!(func.meta.target_features, wz_target::CpuFeatures::AArch64(cpu) if cpu.neon)
    {
        return;
    }

    // At least eight X registers would otherwise be live for a snapshot.
    let candidate = |s: usize| {
        let size = func.slots[s].size;
        !dq[s]
            && writes[s] != 0
            && (64..=MAX_SCALARIZE_MEMCPY_BYTES).contains(&size)
            && size.is_multiple_of(16)
            && slices[s].as_ref().is_some_and(Vec::is_empty)
    };
    if !(0..slices.len()).any(candidate) {
        return;
    }
    let mut wide: Vec<_> = (0..slices.len()).map(candidate).collect();
    let mut peers = vec![Vec::new(); wide.len()];
    for &iid in live {
        let inst = &func.insts[iid.index()];
        if !matches!(inst.op, Opcode::Memcpy | Opcode::Memset) {
            continue;
        }
        let ops = func.inst_raw_operands(inst);
        if ops.len() < 4 {
            continue;
        }
        let dst = ptrs.get(&ValueId::new(ops[0]));
        let src = if inst.op == Opcode::Memcpy {
            ptrs.get(&ValueId::new(ops[1]))
        } else {
            None
        };
        let len = const_int_of(func, ValueId::new(ops[2])).map(|(bits, _)| bits);
        for (this, other, incoming) in [(dst, src, true), (src, dst, false)] {
            let Some(info) = this else { continue };
            let s = info.slot.index();
            if dq[s] {
                continue;
            }
            let size = func.slots[s].size;
            wide[s] &= inst.op == Opcode::Memcpy && info.offset == 0 && len == Some(size.into());
            let Some(peer) = other else { continue };
            let p = peer.slot.index();
            if !dq[p] {
                peers[s].push(p);
            } else if incoming && func.slots[p].size > size {
                // Vector loads from a wrapper subrange can keep its staging copy alive.
                wide[s] = false;
            } else if let Some(fields) = &slices[p] {
                // A larger wrapper may have typed fields outside the copied range.
                let end = peer.offset.saturating_add(i128::from(size));
                let i = fields
                    .partition_point(|&(off, n, _)| i128::from(off) + i128::from(n) <= peer.offset);
                wide[s] &= fields
                    .get(i)
                    .is_none_or(|&(off, _, _)| i128::from(off) >= end);
            }
        }
    }

    // Overlapping scalar and vector partitions can block promotion. Propagate
    // any fixed layout through the entire chain, including cycles, in O(V+E).
    let mut work: Vec<_> = (0..wide.len())
        .filter(|&s| !wide[s] && !peers[s].is_empty())
        .collect();
    while let Some(s) = work.pop() {
        for &p in &peers[s] {
            if wide[p] {
                wide[p] = false;
                work.push(p);
            }
        }
    }
    for (s, enabled) in wide.into_iter().enumerate() {
        if enabled {
            let fields = slices[s].as_mut().unwrap();
            fields.extend(
                (0..func.slots[s].size)
                    .step_by(16)
                    .map(|off| (off, 16, TypeId::V128_I8)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{AtomicOrder, AtomicRmwOp, CallingConv, ModuleBuilder, TargetSpec};
    use wz_target::OptLevel;

    #[test]
    fn snapshot_across_atomic() {
        for (triple, bytes, copied, typed, vector) in [
            ("aarch64-apple-darwin", 128, 128usize, false, true),
            ("aarch64-apple-darwin", 96, 96, false, true),
            ("aarch64-apple-darwin", 64, 64, false, false),
            ("aarch64-apple-darwin", 80, 80, false, false),
            ("aarch64-apple-darwin", 112, 112, false, false),
            ("aarch64-apple-darwin", 128, 64, false, false),
            ("aarch64-apple-darwin", 128, 128, true, false),
            ("x86_64-unknown-linux-gnu", 128, 128, false, false),
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fid =
                mb.declare_function("snapshot", vec![TypeId::PTR; 3], vec![], CallingConv::Rust);
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let exit = fb.create_block();
            let (src, dst, state) = (fb.param(0), fb.param(1), fb.param(2));
            let slot = fb.create_slot(bytes, 8);
            fb.switch_to_block(entry);
            let tmp = fb.addr_of_slot(slot);
            let len = fb.const_int(TypeId::I64, bytes.into());
            let out = fb.const_int(TypeId::I64, copied as u128);
            let one = fb.const_int(TypeId::I64, 1);
            // A full copy above the scalarization limit disqualifies the wrapper.
            let wrapped = bytes == 64;
            let input = if wrapped {
                let wrapper = fb.create_slot(144, 8);
                let base = fb.addr_of_slot(wrapper);
                let full = fb.const_int(TypeId::I64, 144);
                let offset = fb.const_int(TypeId::I64, 16);
                fb.memcpy(base, src, full, 8, false);
                fb.ptr_offset(base, offset)
            } else {
                src
            };
            fb.memcpy(tmp, input, len, 8, false);
            fb.atomic_rmw(AtomicRmwOp::Xchg, state, one, 8, AtomicOrder::AcqRel);
            fb.jump(exit);
            fb.switch_to_block(exit);
            if typed {
                fb.store(tmp, one, 8);
            }
            fb.memcpy(dst, tmp, out, 8, false);
            fb.ret(&[]);
            fb.finish();

            let mut module = mb.finish();
            let f = module.defined_func_mut(fid).unwrap();
            if bytes == 80 {
                f.meta.target_features =
                    wz_target::CpuFeatures::AArch64(wz_target::Arm64Features::default());
            }
            let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            cfg.allow_uninit_memcpy_scalarize = bytes != 112;
            SroaMem2RegPass
                .run(f, None, &cfg, &mut FunctionAnalysisCache::default())
                .unwrap();
            let mut loads = Vec::new();
            let mut stores = Vec::new();
            let mut atomic = false;
            for bb in [entry, exit] {
                for iid in f.block_insts(bb) {
                    let inst = &f.insts[iid.index()];
                    match inst.op {
                        Opcode::Load => {
                            assert!(bb == entry && !atomic);
                            let ty = if vector { TypeId::V128_I8 } else { TypeId::I64 };
                            assert_eq!(f.value_type(inst.result), Some(ty));
                            loads.push(inst.result);
                        }
                        Opcode::AtomicRmw => atomic = true,
                        Opcode::Store => {
                            assert!(bb == exit && atomic);
                            stores.push(ValueId::new(f.inst_raw_operands(inst)[1]));
                        }
                        Opcode::Memcpy => {
                            assert!(wrapped, "snapshot slot was not promoted");
                            assert_eq!(ValueId::new(f.inst_raw_operands(inst)[1]), src);
                        }
                        _ => {}
                    }
                }
            }
            assert!(atomic);
            assert_eq!(stores.len(), copied / if vector { 16 } else { 8 });
            if vector || wrapped {
                assert_eq!(loads, stores);
            }
        }
    }
}
