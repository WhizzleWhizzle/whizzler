//! Win64 SEH `EhScope` region cloning and tests for [`FramelessFastPathSplitPass`].

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, InstId, Region, RegionId, RegionKind};

/// Clones every `RegionKind::EhScope` whose `pad_inst` was moved into `helper`,
/// resolving parent chains and assigning each cloned block's `region` handle.
pub(super) fn clone_seh_regions(
    caller: &Function,
    helper: &mut Function,
    reach: &[BlockId],
    block_map: &FxHashMap<BlockId, BlockId>,
    pad_inst_map: &FxHashMap<InstId, InstId>,
) {
    if caller.regions.is_empty() || pad_inst_map.is_empty() {
        return;
    }
    let old_n = caller.regions.len();
    let mut reg_remap = vec![RegionId::INVALID; old_n];
    let mut kept_entries: Vec<(usize, InstId, bool)> = Vec::new();
    for (ri, reg) in caller.regions.iter().enumerate() {
        if let RegionKind::EhScope {
            pad_inst,
            is_funclet,
        } = reg.kind
            && let Some(&new_pad) = pad_inst_map.get(&pad_inst)
        {
            reg_remap[ri] = RegionId::from_usize(kept_entries.len());
            kept_entries.push((ri, new_pad, is_funclet));
        }
    }
    if kept_entries.is_empty() {
        return;
    }
    let resolve = |mut cur: RegionId| -> RegionId {
        let mut fuel = old_n;
        while cur.is_valid() && cur.index() < old_n && fuel > 0 {
            if reg_remap[cur.index()].is_valid() {
                return reg_remap[cur.index()];
            }
            cur = caller.regions[cur.index()].parent;
            fuel -= 1;
        }
        RegionId::INVALID
    };
    helper.regions.reserve(kept_entries.len());
    for (ri, new_pad, is_funclet) in kept_entries {
        let new_id = reg_remap[ri];
        let new_parent = resolve(caller.regions[ri].parent);
        helper.regions.push(Region {
            id: new_id,
            parent: new_parent,
            kind: RegionKind::EhScope {
                pad_inst: new_pad,
                is_funclet,
            },
        });
    }
    for &old_bb in reach {
        let old_reg = caller.blocks[old_bb.index()].region;
        if old_reg.is_valid() {
            helper.blocks[block_map[&old_bb].index()].region = resolve(old_reg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::passes::hot_split::verify_cold_fragment_invariants;
    use wz_ir::{
        AtomicOrder, AtomicRmwOp, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Region, RegionId, RegionKind, Signature, TargetSpec, decode_module,
        encode_module, verify_module,
    };

    #[test]
    fn frameless_split_extracts_win64_seh_cleanup_pad_slow_path() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let personality = mb.declare_extern(
            "__CxxFrameHandler3",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let slow_fn = mb.declare_extern(
            "slow_register",
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let drop_fn = mb.declare_extern(
            "drop_guard",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let sig = Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
        let fid = mb.declare_function_sig("win64_atomic_fast", sig);
        let (pad_iid, pad_bb_id);
        {
            let mut fb = mb.build_function(fid);
            let [entry, fast_ok, slow, cont, cleanup] = std::array::from_fn(|_| fb.create_block());
            pad_bb_id = cleanup;
            let (state_ptr, waker_ptr) = (fb.param(0), fb.param(1));

            fb.switch_to_block(entry);
            let slot = fb.create_slot(8, 8);
            fb.lifetime_start(slot);
            let slot_addr = fb.addr_of_slot(slot);
            // Sunk store to local guard slot: only read on slow/cleanup paths.
            fb.store(slot_addr, state_ptr, 8);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let prev = fb.atomic_rmw(AtomicRmwOp::Xchg, state_ptr, one, 8, AtomicOrder::AcqRel);
            let is_fast = fb.icmp(ICmpPred::Eq, prev, zero);
            fb.branch(is_fast, fast_ok, slow);

            fb.switch_to_block(fast_ok);
            fb.lifetime_end(slot);
            fb.ret(&[zero]);

            fb.switch_to_block(slow);
            fb.invoke(slow_fn, &[slot_addr, waker_ptr], TypeId::VOID, cont, cleanup, None, None);

            fb.switch_to_block(cont);
            fb.call(drop_fn, &[slot_addr], TypeId::VOID, None, None);
            fb.lifetime_end(slot);
            fb.ret(&[one]);

            fb.switch_to_block(cleanup);
            let (piid, tok) = fb.cleanup_pad(None, &[]);
            pad_iid = piid;
            fb.call(drop_fn, &[slot_addr], TypeId::VOID, None, Some(tok));
            fb.cleanup_ret(tok, None);
        }
        // Attach Win64 SEH EhScope region matching MIR lowering.
        {
            let f = mb.module_mut().defined_func_mut(fid).unwrap();
            f.meta.personality = Some(personality);
            let reg_id = RegionId::new(0);
            f.regions.push(Region {
                id: reg_id,
                parent: RegionId::INVALID,
                kind: RegionKind::EhScope {
                    pad_inst: pad_iid,
                    is_funclet: true,
                },
            });
            f.blocks[pad_bb_id.index()].region = reg_id;
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let mut opt = module.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        FramelessFastPathSplitPass
            .run(&mut opt, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&opt).unwrap();
        verify_cold_fragment_invariants(&opt).unwrap();

        let decoded = decode_module(&encode_module(&opt)).unwrap();
        verify_module(&decoded).unwrap();
        verify_cold_fragment_invariants(&decoded).unwrap();

        let caller = decoded.defined_func(fid).unwrap();
        assert!(caller.slots.is_empty(), "caller must become 100% frameless");
        assert!(caller.meta.personality.is_none(), "caller personality must be cleared");
        assert!(caller.regions.is_empty(), "caller SEH EhScope must be pruned");
        assert_eq!(
            (0..caller.blocks.len())
                .flat_map(|bi| caller.block_insts(BlockId::from_usize(bi)))
                .filter(|iid| caller.insts[iid.index()].op == Opcode::TailCall)
                .count(),
            1,
            "caller must tail-call the outlined SEH helper"
        );

        let helper = decoded
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .expect("expected outlined Win64 SEH helper");
        assert_eq!(helper.meta.personality, Some(personality));
        assert_eq!(helper.regions.len(), 1, "helper must preserve SEH EhScope region");
        assert!(
            matches!(helper.regions[0].kind, RegionKind::EhScope { is_funclet: true, .. }),
            "helper region must remain EhScope funclet"
        );

        // Interpreter fast-path parity check (state == 0 takes frameless fast path).
        let mut interp = Interpreter::new(&decoded, InterpConfig::default());
        let state_mem = interp.memory_mut().alloc_external(&0u64.to_le_bytes(), 8, true);
        let dummy_waker = interp.memory_mut().alloc_external(&0u64.to_le_bytes(), 8, true);
        let out = interp
            .run(fid, &[InterpValue::Ptr(state_mem), InterpValue::Ptr(dummy_waker)])
            .unwrap();
        assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(0)]));
    }
}
