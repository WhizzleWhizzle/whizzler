//! Hot-edge-weighted call-graph affinity for LTO module splitting and partition packing.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, CallTarget, FuncEntry, FuncId, Function, Linkage, Module, Opcode, RegionKind};

use crate::lto::LtoInputModule;

pub(in crate::lto) const WEIGHT_COLD: u8 = 1;
pub(in crate::lto) const WEIGHT_NORMAL: u8 = 4;
pub(in crate::lto) const WEIGHT_LOOP: u8 = 16;

/// Inverse-in-degree affinity weighting: co-locates dedicated sole-caller and small-fan-in
/// pairs (`parse_hdr`, `toml` parsers, `from_iter`, `DelayedFormat`) while preventing
/// high-fan-in shared utility hubs (`caller_cnt >= 8`) from pulling callers apart.
#[inline]
fn edge_weight(block_weight: u8, callee_cold: bool, caller_cnt: usize) -> usize {
    if callee_cold || block_weight <= WEIGHT_COLD || caller_cnt >= 8 {
        usize::from(WEIGHT_COLD)
    } else if caller_cnt <= 1 {
        usize::from(block_weight) * 8
    } else if caller_cnt <= 3 {
        usize::from(block_weight) * 4
    } else {
        usize::from(block_weight)
    }
}

#[inline]
fn add_sym_edge(raw: &mut [FxHashMap<usize, usize>], a: usize, b: usize, w: usize) {
    let e1 = raw[a].entry(b).or_insert(0);
    *e1 = e1.saturating_add(w);
    let e2 = raw[b].entry(a).or_insert(0);
    *e2 = e2.saturating_add(w);
}

fn block_is_cold_or_eh(func: &Function, bi: usize) -> bool {
    let blk = &func.blocks[bi];
    if blk.cold { return true; }
    if blk.last_inst.is_valid() && blk.last_inst.index() < func.insts.len() && matches!(
        func.insts[blk.last_inst.index()].op,
        Opcode::Unreachable | Opcode::Trap | Opcode::Resume | Opcode::CatchSwitch | Opcode::CatchRet | Opcode::CleanupRet
    ) { return true; }
    for iid in func.block_insts(BlockId::from_usize(bi)) {
        let op = func.insts[iid.index()].op;
        if op == Opcode::Phi { continue; }
        if matches!(op, Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch) { return true; }
        break;
    }
    let (mut reg, mut guard) = (blk.region, func.regions.len());
    while reg.is_valid() && guard > 0 {
        guard -= 1;
        let Some(r) = func.regions.get(reg.index()) else { break };
        if matches!(r.kind, RegionKind::Cold | RegionKind::EhScope { .. }) { return true; }
        reg = r.parent;
    }
    false
}

/// Marks blocks inside natural loops (header, body, latch) in O(B + E) without a DominatorTree.
fn compute_loop_blocks(func: &Function) -> Vec<bool> {
    let n = func.blocks.len();
    let mut in_loop = vec![false; n];
    if n == 0 { return in_loop; }
    if n == 1 {
        let last = func.blocks[0].last_inst;
        if last.is_valid() && last.index() < func.insts.len() {
            let inst = func.insts[last.index()];
            func.for_each_terminator_succ(&inst, |s| if s.index() == 0 { in_loop[0] = true; });
        }
        return in_loop;
    }
    let use_cached = !func.cfg_edges.is_empty();
    let (mut fb_succs, mut fb_preds): (Vec<Vec<usize>>, Vec<Vec<usize>>) = (Vec::new(), Vec::new());
    if !use_cached {
        fb_succs.resize_with(n, Vec::new);
        fb_preds.resize_with(n, Vec::new);
        for (bi, blk) in func.blocks.iter().enumerate() {
            if blk.last_inst.is_valid() && blk.last_inst.index() < func.insts.len() {
                let inst = func.insts[blk.last_inst.index()];
                func.for_each_terminator_succ(&inst, |s| {
                    if s.is_valid() && s.index() < n && !fb_succs[bi].contains(&s.index()) {
                        fb_succs[bi].push(s.index());
                        fb_preds[s.index()].push(bi);
                    }
                });
            }
        }
    }
    // DFS state: 0 = unvisited, 1 = on stack, 2 = finished.
    let (mut state, mut tin, mut tout) = (vec![0u8; n], vec![u32::MAX; n], vec![0u32; n]);
    let (mut timer, mut backedges, mut stack) = (1u32, Vec::<(usize, usize)>::new(), Vec::with_capacity(n.min(64)));
    state[0] = 1; tin[0] = 0; stack.push((0usize, 0usize));
    while let Some(&(cur, k)) = stack.last() {
        let slen = if use_cached { func.block_succs(BlockId::from_usize(cur)).len() } else { fb_succs[cur].len() };
        if k < slen {
            stack.last_mut().unwrap().1 = k + 1;
            let next_v = if use_cached {
                let b = func.block_succs(BlockId::from_usize(cur))[k];
                (b.is_valid() && b.index() < n).then_some(b.index())
            } else { Some(fb_succs[cur][k]) };
            let Some(v) = next_v else { continue };
            if state[v] == 0 { state[v] = 1; tin[v] = timer; timer += 1; stack.push((v, 0)); }
            else if state[v] == 1 { backedges.push((cur, v)); }
        } else {
            tout[cur] = timer.saturating_sub(1); state[cur] = 2; stack.pop();
        }
    }
    if backedges.is_empty() { return in_loop; }
    backedges.sort_unstable_by_key(|&(u, h)| (tin[h], h, u));
    let (mut queue, mut idx) = (VecDeque::new(), 0usize);
    while idx < backedges.len() {
        let h = backedges[idx].1;
        let (h_in, h_out) = (tin[h], tout[h]);
        in_loop[h] = true;
        while idx < backedges.len() && backedges[idx].1 == h {
            let latch = backedges[idx].0;
            if !in_loop[latch] { in_loop[latch] = true; queue.push_back(latch); }
            idx += 1;
        }
        while let Some(cur) = queue.pop_front() {
            let mut push_pred = |p: usize| {
                if !in_loop[p] && (h_in..=h_out).contains(&tin[p]) { in_loop[p] = true; queue.push_back(p); }
            };
            if use_cached {
                for &pb in func.block_preds(BlockId::from_usize(cur)) {
                    if pb.is_valid() && pb.index() < n { push_pred(pb.index()); }
                }
            } else {
                for &p in &fb_preds[cur] { push_pred(p); }
            }
        }
    }
    in_loop
}

/// Computes deterministic per-block affinity weights: cold/EH = 1, normal = 4, loop = 16.
pub(in crate::lto) fn compute_block_weights(func: &Function) -> Vec<u8> {
    let n = func.blocks.len();
    if n == 0 { return Vec::new(); }
    if func.meta.cold { return vec![WEIGHT_COLD; n]; }
    let in_loop = compute_loop_blocks(func);
    (0..n).map(|bi| if block_is_cold_or_eh(func, bi) { WEIGHT_COLD } else if in_loop[bi] { WEIGHT_LOOP } else { WEIGHT_NORMAL }).collect()
}

fn for_each_weighted_direct_call(func: &Function, mut on_call: impl FnMut(u8, FuncId)) {
    if func.aux_calls.is_empty() || func.blocks.is_empty() { return; }
    let weights = compute_block_weights(func);
    for (bi, &bw) in weights.iter().enumerate() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::Call | Opcode::TailCall | Opcode::Invoke)
                && let Some(call) = func.aux_calls.get(inst.aux as usize)
                && let CallTarget::Direct(fid) = call.target
            { on_call(bw, fid); }
        }
    }
}

fn finalize_adj(raw: Vec<FxHashMap<usize, usize>>) -> Vec<Vec<(usize, usize)>> {
    raw.into_iter().map(|m| { let mut e: Vec<_> = m.into_iter().collect(); e.sort_unstable_by_key(|&(k, _)| k); e }).collect()
}

pub(super) fn build_split_call_affinity(ir: &Module) -> Vec<Vec<(usize, usize)>> {
    let fn_count = ir.functions.len();
    let mut caller_cnt = vec![0usize; fn_count];
    let mut seen_callees: FxHashSet<usize> = FxHashSet::default();
    let mut has_local_edge = vec![false; fn_count];
    for (fi, func) in ir.functions.iter().enumerate() {
        if func.aux_calls.is_empty() || func.blocks.is_empty() { continue; }
        seen_callees.clear();
        for cd in &func.aux_calls {
            if let CallTarget::Direct(fid) = cd.target
                && let Some(FuncEntry::Defined(tfi)) = ir.func_index.get(fid.index()).copied()
            {
                let ti = tfi as usize;
                if ti != fi && ti < fn_count {
                    has_local_edge[fi] = true;
                    if seen_callees.insert(ti) {
                        caller_cnt[ti] += 1;
                    }
                }
            }
        }
    }
    let mut raw: Vec<FxHashMap<usize, usize>> = vec![FxHashMap::default(); fn_count];
    for (fi, func) in ir.functions.iter().enumerate() {
        if !has_local_edge[fi] { continue; }
        for_each_weighted_direct_call(func, |bw, fid| {
            if let Some(FuncEntry::Defined(tfi)) = ir.func_index.get(fid.index()).copied() {
                let ti = tfi as usize;
                if ti != fi && ti < fn_count {
                    let c = &ir.functions[ti];
                    let mut weight = edge_weight(bw, c.meta.cold, caller_cnt[ti]);
                    // Keep dedicated aggregate producers local for interprocedural optimization.
                    if weight > usize::from(WEIGHT_COLD) && caller_cnt[ti] == 1 && c.sig.sret_index().is_some() {
                        weight *= 2;
                    }
                    add_sym_edge(&mut raw, fi, ti, weight);
                }
            }
        });
    }
    finalize_adj(raw)
}

pub(super) fn build_bucket_call_affinity(buckets: &[(usize, usize, Vec<LtoInputModule>)]) -> Vec<Vec<(usize, usize)>> {
    let mut sym_info: FxHashMap<&str, (usize, bool, bool)> = FxHashMap::default();
    for (bi, (_, _, mods)) in buckets.iter().enumerate() {
        for m in mods {
            for f in &m.ir.functions {
                if !matches!(f.meta.linkage, Linkage::AvailableExternally | Linkage::Internal | Linkage::Private) {
                    sym_info
                        .entry(f.name.as_str())
                        .or_insert((bi, f.meta.cold, f.sig.sret_index().is_some()));
                }
            }
        }
    }
    let mut sym_caller_funcs: FxHashMap<&str, usize> = FxHashMap::default();
    let mut seen_syms: FxHashSet<&str> = FxHashSet::default();
    let mut cross_callers: Vec<(usize, usize, usize)> = Vec::new();
    for (bi, (_, _, mods)) in buckets.iter().enumerate() {
        for (mi, m) in mods.iter().enumerate() {
            for (fi, f) in m.ir.functions.iter().enumerate() {
                if f.meta.linkage == Linkage::AvailableExternally || f.aux_calls.is_empty() || f.blocks.is_empty() { continue; }
                seen_syms.clear();
                let mut any_cross = false;
                for cd in &f.aux_calls {
                    let CallTarget::Direct(fid) = cd.target else { continue };
                    let name = match m.ir.func_index.get(fid.index()).copied() {
                        Some(FuncEntry::Extern(ei)) => m.ir.extern_funcs.get(ei as usize).map(|e| e.name.as_str()),
                        Some(FuncEntry::Defined(dfi)) => m.ir.functions.get(dfi as usize).map(|df| df.name.as_str()),
                        None => None,
                    };
                    if let Some(name) = name && let Some(&(dst_b, _, _)) = sym_info.get(name) && dst_b != bi {
                        any_cross = true;
                        if seen_syms.insert(name) {
                            *sym_caller_funcs.entry(name).or_insert(0) += 1;
                        }
                    }
                }
                if any_cross {
                    cross_callers.push((bi, mi, fi));
                }
            }
        }
    }
    let mut raw: Vec<FxHashMap<usize, usize>> = vec![FxHashMap::default(); buckets.len()];
    for (bi, mi, fi) in cross_callers {
        let m = &buckets[bi].2[mi];
        let f = &m.ir.functions[fi];
        for_each_weighted_direct_call(f, |bw, fid| {
            let name = match m.ir.func_index.get(fid.index()).copied() {
                Some(FuncEntry::Extern(ei)) => m.ir.extern_funcs.get(ei as usize).map(|e| e.name.as_str()),
                Some(FuncEntry::Defined(dfi)) => m.ir.functions.get(dfi as usize).map(|df| df.name.as_str()),
                None => None,
            };
            if let Some(name) = name && let Some(&(dst_b, cold, is_sret)) = sym_info.get(name) && dst_b != bi {
                let cnt = sym_caller_funcs.get(name).copied().unwrap_or(1);
                let mut weight = edge_weight(bw, cold, cnt);
                if weight > usize::from(WEIGHT_COLD) && cnt == 1 && is_sret {
                    weight *= 2;
                }
                add_sym_edge(&mut raw, bi, dst_b, weight);
            }
        });
    }
    finalize_adj(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lto::partition_modules_balanced_disambiguated;
    use crate::pre_lto::WzModuleMeta;
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Signature, TrapCode, TypeId, verify_module};
    use wz_target::TargetSpec;

    fn build_caller_body(mb: &mut ModuleBuilder, caller: FuncId, hot: FuncId, cold: FuncId, pad_adds: usize) {
        let mut b = mb.build_function(caller);
        let (entry, bb_c1, bb_c2, bb_c3) = (b.create_block(), b.create_block(), b.create_block(), b.create_block());
        let (bb_hdr, bb_body, bb_latch, bb_exit) = (b.create_block(), b.create_block(), b.create_block(), b.create_block());
        b.set_block_cold(bb_c1, true);
        b.switch_to_block(entry);
        let (mut p, zero, one) = (b.param(0), b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1));
        for _ in 0..pad_adds { p = b.add(p, one); }
        let neg = b.icmp(ICmpPred::Slt, p, zero);
        b.branch(neg, bb_c1, bb_hdr);
        b.switch_to_block(bb_c1);
        let c1 = b.call(cold, &[p], TypeId::I64, None, None).unwrap();
        let is_z = b.icmp(ICmpPred::Eq, c1, zero);
        b.branch(is_z, bb_c2, bb_c3);
        b.switch_to_block(bb_c2); let _ = b.call(cold, &[c1], TypeId::I64, None, None); b.trap(TrapCode::Abort);
        b.switch_to_block(bb_c3); let _ = b.call(cold, &[c1], TypeId::I64, None, None); b.unreachable();
        b.switch_to_block(bb_hdr);
        let (phi, acc) = b.phi(TypeId::I64, &[(entry, p)]);
        let done = b.icmp(ICmpPred::Eq, acc, zero);
        b.branch(done, bb_exit, bb_body);
        b.switch_to_block(bb_body); let v = b.call(hot, &[acc], TypeId::I64, None, None).unwrap(); b.jump(bb_latch);
        b.switch_to_block(bb_latch); let next = b.sub(v, one); b.add_phi_incoming(phi, bb_latch, next); b.jump(bb_hdr);
        b.switch_to_block(bb_exit); b.ret(&[acc]); b.finish();
    }

    fn leaf_mod(target: TargetSpec, krate: &str, name: &str, adds: usize) -> LtoInputModule {
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function_sig(name, sig);
        let mut b = mb.build_function(id); let bb = b.create_block(); b.switch_to_block(bb);
        let (mut acc, one) = (b.param(0), b.const_int(TypeId::I64, 1));
        for _ in 0..adds { acc = b.add(acc, one); }
        b.ret(&[acc]); b.finish();
        let ir = mb.finish(); verify_module(&ir).unwrap();
        LtoInputModule { crate_name: krate.into(), is_local: false, ir, meta: WzModuleMeta { module_name: format!("{krate}.{name}"), ..WzModuleMeta::default() } }
    }

    #[test]
    fn sole_caller_prefers_sret_over_equal_weight_plain_callee() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust);
        let plain = mb.declare_function_sig("plain", sig.clone());
        let sret = mb.declare_function_sig(
            "aggregate",
            sig.clone().with_param_attrs(vec![wz_ir::ParamAttrs::SRET]),
        );
        let caller = mb.declare_function_sig("caller", sig);
        let filler = mb.declare_function("filler", vec![], vec![], CallingConv::Rust);

        // Equal-size callees seed separate chunks. With equal affinity, plain wins by index.
        for fid in [plain, sret] {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let one = b.const_int(TypeId::I64, 1);
            let two = b.add(one, one);
            b.store(b.param(0), two, 8);
            b.ret(&[]);
            b.finish();
        }
        let mut b = mb.build_function(caller);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let dst = b.param(0);
        b.call(plain, &[dst], TypeId::VOID, None, None);
        b.call(sret, &[dst], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
        let mut b = mb.build_function(filler);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.ret(&[]);
        b.finish();

        let mut ir = mb.finish();
        ir.functions[1].meta.linkage = Linkage::Internal;
        verify_module(&ir).unwrap();
        assert_eq!(build_split_call_affinity(&ir)[2], vec![(0, 32), (1, 64)]);
        let input = LtoInputModule {
            crate_name: "test".into(),
            is_local: true,
            ir,
            meta: WzModuleMeta::default(),
        };
        let chunks = super::super::split_single_module(0, input, 2, usize::MAX, &FxHashSet::default());
        assert_eq!(chunks.len(), 2);
        let functions = &chunks.iter().find(|c| c.ir.functions.iter().any(|f| f.name == "caller"))
            .unwrap().ir.functions;
        assert!(functions.iter().any(|f| f.name == "aggregate" && f.meta.linkage == Linkage::Internal));
        assert!(!functions.iter().any(|f| f.name == "plain"));
    }

    #[test]
    fn hot_loop_edge_outweighs_cold_panic_edges_and_colocates_partition() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut sm = ModuleBuilder::new(target);
        let (h_id, c_id, r_id) = (sm.declare_function_sig("hot_callee", sig.clone()), sm.declare_function_sig("cold_callee", sig.clone()), sm.declare_function_sig("caller", sig.clone()));
        for fid in [h_id, c_id] { let mut b = sm.build_function(fid); let bb = b.create_block(); b.switch_to_block(bb); let r = b.param(0); b.ret(&[r]); b.finish(); }
        build_caller_body(&mut sm, r_id, h_id, c_id, 0);
        let single_ir = sm.finish(); verify_module(&single_ir).unwrap();
        assert_eq!(compute_block_weights(&single_ir.functions[2]), vec![4, 1, 1, 1, 16, 16, 16, 4]);
        assert_eq!(build_split_call_affinity(&single_ir)[2], vec![(0, 128), (1, 3)]);
        let mut cm = ModuleBuilder::new(target);
        let (eh, ec, cf) = (cm.declare_extern("hot_callee", sig.clone()), cm.declare_extern("cold_callee", sig.clone()), cm.declare_function_sig("caller", sig));
        build_caller_body(&mut cm, cf, eh, ec, 30);
        let caller_ir = cm.finish(); verify_module(&caller_ir).unwrap();
        let caller_mod = LtoInputModule { crate_name: "crate_caller".into(), is_local: false, ir: caller_ir, meta: WzModuleMeta { module_name: "crate_caller.caller".into(), ..WzModuleMeta::default() } };
        let mods = vec![leaf_mod(target, "crate_hot", "hot_callee", 220), leaf_mod(target, "crate_cold", "cold_callee", 210), caller_mod, leaf_mod(target, "crate_pad", "pad_fn", 10)];
        let parts = partition_modules_balanced_disambiguated(mods, 2).unwrap();
        let part_of = |sym: &str| parts.iter().position(|(ir, _)| ir.functions.iter().any(|f| f.name == sym)).unwrap();
        assert_eq!(part_of("caller"), part_of("hot_callee"));
        assert_ne!(part_of("caller"), part_of("cold_callee"));
    }
}
