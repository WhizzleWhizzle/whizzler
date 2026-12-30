//! Sound branchless if-conversion for hot-loop single-store relaxation diamonds:
//! ```text
//! let old = *ptr;
//! if cond {
//!     *ptr = new_val;
//!     flag = 1;
//! }
//! ```
//! Rewrites to unconditional `store ptr, select(cond, new_val, old)` + `select(cond, v_t, v_f)`
//! whenever `ptr` was just loaded unconditionally in the branch block and its underlying object
//! is a locally allocated, writable, non-escaping buffer (`SlotAddr`, `___rust_alloc`,
//! `___rust_alloc_zeroed`). Eliminates mispredicted relaxation branches in shortest-path /
//! DP loops (e.g. Bellman-Ford) while remaining 100% fault-free and race-free.

use super::*;
use crate::CfgInfo;
use crate::passes::util::{batch_unlink_insts_clean, remove_phi_incoming};
use Opcode::*;

fn is_alloc_call(f: &Function, module: Option<&Module>, inst: &Inst) -> bool {
    if inst.op != Call {
        return false;
    }
    let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
        return false;
    };
    let wz_ir::CallTarget::Direct(callee) = cd.target else {
        return false;
    };
    let Some(m) = module else {
        return false;
    };
    let Some(name) = m.func_name(callee) else {
        return false;
    };
    name.ends_with("___rust_alloc")
        || name.ends_with("___rust_alloc_zeroed")
        || name.ends_with("__rust_alloc")
        || name.ends_with("__rust_alloc_zeroed")
}

fn is_dealloc_call(f: &Function, module: Option<&Module>, inst: &Inst) -> bool {
    if inst.op != Call {
        return false;
    }
    let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
        return false;
    };
    let wz_ir::CallTarget::Direct(callee) = cd.target else {
        return false;
    };
    let Some(m) = module else {
        return false;
    };
    let Some(name) = m.func_name(callee) else {
        return false;
    };
    name.ends_with("___rust_dealloc") || name.ends_with("__rust_dealloc")
}

/// Traces `ptr` backwards through `PtrOffset`/`Bitcast`/`Phi`/`Select` to all origin roots
/// and proves that every root is either a local writable allocation (`AddrOfSlot`,
/// `___rust_alloc`, `___rust_alloc_zeroed`) or a null sentinel (`ConstZero`/`ConstInt(0)`),
/// with at least one real local allocation root, and that none of the allocation roots escape
/// to any external call or thread.
fn is_local_writable_non_escaping(f: &Function, module: Option<&Module>, ptr: ValueId) -> bool {
    let mut back_visited: FxHashSet<ValueId> = FxHashSet::default();
    let mut stack = vec![ptr];
    let mut alloc_roots: Vec<ValueId> = Vec::new();
    while let Some(v) = stack.pop() {
        if !back_visited.insert(v) {
            continue;
        }
        if back_visited.len() > 64 {
            return false;
        }
        let Some(inst) = def(f, v) else {
            return false;
        };
        let ops = f.inst_raw_operands(&inst);
        match inst.op {
            PtrOffset | Bitcast => {
                let Some(&p) = ops.first() else {
                    return false;
                };
                stack.push(ValueId::new(p));
            }
            Phi => {
                if ops.is_empty() {
                    return false;
                }
                for pair in ops.as_chunks::<2>().0 {
                    stack.push(ValueId::new(pair[1]));
                }
            }
            Select if ops.len() >= 3 => {
                stack.push(ValueId::new(ops[1]));
                stack.push(ValueId::new(ops[2]));
            }
            AddrOfSlot => alloc_roots.push(v),
            Call if is_alloc_call(f, module, &inst) => alloc_roots.push(v),
            ConstZero => {}
            ConstInt if crate::passes::util::const_int_of(f, v).is_some_and(|(b, _)| b == 0) => {}
            _ => return false,
        }
    }
    if alloc_roots.is_empty() {
        return false;
    }
    // Collect all derived pointers transitively via `PtrOffset`/`Bitcast`/`Phi`/`Select` and
    // verify every use is non-escaping (`Load`, `Store` as address only, `ICmp`, `Memset`, or
    // `___rust_dealloc`).
    let mut tracked: FxHashSet<ValueId> = alloc_roots.into_iter().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in f.block_insts(bb) {
                let inst = f.insts[iid.index()];
                let ops = f.inst_raw_operands(&inst);
                let uses_tracked = match inst.op {
                    Phi => ops
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .any(|p| tracked.contains(&ValueId::new(p[1]))),
                    _ => {
                        let mut hit = false;
                        for_each_inst_value_use(f, &inst, |v| hit |= tracked.contains(&v));
                        hit
                    }
                };
                if !uses_tracked {
                    continue;
                }
                match inst.op {
                    PtrOffset if ops.len() >= 2 && tracked.contains(&ValueId::new(ops[0])) => {
                        if inst.result.is_valid() && tracked.insert(inst.result) {
                            changed = true;
                        }
                    }
                    Bitcast | Phi => {
                        if inst.result.is_valid() && tracked.insert(inst.result) {
                            changed = true;
                        }
                    }
                    Select if ops.len() >= 3 && !tracked.contains(&ValueId::new(ops[0])) => {
                        if inst.result.is_valid() && tracked.insert(inst.result) {
                            changed = true;
                        }
                    }
                    Load | ICmp => {}
                    Store if ops.len() >= 2 => {
                        // Safe only when the tracked pointer is the destination address (`ops[0]`),
                        // NEVER when stored into memory as a value (`ops[1]`).
                        if tracked.contains(&ValueId::new(ops[1])) {
                            return false;
                        }
                    }
                    Memset if !ops.is_empty() && tracked.contains(&ValueId::new(ops[0])) => {}
                    Call if is_dealloc_call(f, module, &inst) => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

fn is_empty_jump_to(f: &Function, bb: BlockId, target: BlockId) -> bool {
    let b = &f.blocks[bb.index()];
    if b.first_inst != b.last_inst || !b.last_inst.is_valid() {
        return false;
    }
    let term = f.insts[b.last_inst.index()];
    term.op == Jump && BlockId::new(f.inst_raw_operands(&term)[0]) == target
}

struct RelaxPlan {
    branch_bb: BlockId,
    store_bb: BlockId,
    skip_bb: Option<BlockId>,
    merge_bb: BlockId,
    cond: ValueId,
    store_on_true: bool,
    ptr: ValueId,
    old_val: ValueId,
    new_val: ValueId,
    val_ty: TypeId,
    align: u32,
}

fn find_relax_diamond(
    f: &Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<RelaxPlan> {
    if !lp.children.is_empty() || lp.blocks.len() > 8 {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].cold || f.blocks[bb.index()].region.is_valid() {
            continue;
        }
        let term_id = f.blocks[bb.index()].last_inst;
        if !term_id.is_valid() {
            continue;
        }
        let term = f.insts[term_id.index()];
        if term.op != Branch {
            continue;
        }
        let &[c_raw, t_raw, f_raw] = f.inst_raw_operands(&term) else {
            continue;
        };
        let cond = ValueId::new(c_raw);
        let (t_bb, f_bb) = (BlockId::new(t_raw), BlockId::new(f_raw));
        if !loop_set.contains(&t_bb) || !loop_set.contains(&f_bb) || t_bb == f_bb {
            continue;
        }
        // Check both orientations: `(t_bb = store_bb, f_bb = skip/merge)` and reversed.
        for &(cand_store, cand_other, store_on_true) in
            &[(t_bb, f_bb, true), (f_bb, t_bb, false)]
        {
            if g.preds(cand_store) != [bb] || f.blocks[cand_store.index()].region.is_valid() {
                continue;
            }
            let st_insts: Vec<InstId> = f.block_insts(cand_store).collect();
            if st_insts.len() != 2 {
                continue;
            }
            let st = f.insts[st_insts[0].index()];
            let st_jmp = f.insts[st_insts[1].index()];
            if st.op != Store || st.flags != InstFlags::NONE || st_jmp.op != Jump {
                continue;
            }
            let merge_bb = BlockId::new(f.inst_raw_operands(&st_jmp)[0]);
            if !loop_set.contains(&merge_bb) || merge_bb == cand_store {
                continue;
            }
            let skip_bb = if cand_other == merge_bb {
                None
            } else if g.preds(cand_other) == [bb]
                && is_empty_jump_to(f, cand_other, merge_bb)
                && !f.blocks[cand_other.index()].region.is_valid()
            {
                Some(cand_other)
            } else {
                continue;
            };
            // `merge_bb` must only be entered from `cand_store` and `skip_bb` (or `bb`).
            let other_pred = skip_bb.unwrap_or(bb);
            let mpreds = g.preds(merge_bb);
            if mpreds.len() != 2
                || !mpreds.contains(&cand_store)
                || !mpreds.contains(&other_pred)
            {
                continue;
            }
            let st_ops = f.inst_raw_operands(&st);
            if st_ops.len() < 3 {
                continue;
            }
            let ptr = ValueId::new(st_ops[0]);
            let new_val = ValueId::new(st_ops[1]);
            let st_align = st_ops[2];
            let Some(val_ty) = f.value_type(new_val) else {
                continue;
            };
            if !matches!(val_ty, TypeId::I32 | TypeId::I64 | TypeId::F32 | TypeId::F64) {
                continue;
            }
            // Verify `bb` unconditionally loaded the exact same `ptr` with the same type and
            // alignment, with no memory-writing/calling instructions afterwards.
            let mut old_val = None;
            let mut clobbered = false;
            for iid in f.block_insts(bb) {
                let inst = f.insts[iid.index()];
                let lops = f.inst_raw_operands(&inst);
                if inst.op == Load
                    && inst.flags == InstFlags::NONE
                    && lops.len() >= 2
                    && lops[0] == ptr.raw()
                    && lops[1] == st_align
                    && f.value_type(inst.result) == Some(val_ty)
                {
                    old_val = Some(inst.result);
                    clobbered = false;
                } else if old_val.is_some()
                    && matches!(
                        inst.op,
                        Store
                            | Call
                            | IndirectCall
                            | TailCall
                            | Invoke
                            | AtomicStore
                            | AtomicRmw
                            | AtomicCmpXchg
                            | Fence
                            | InlineAsm
                            | InlineAsmBr
                    )
                {
                    clobbered = true;
                }
            }
            let Some(old_val) = old_val else {
                continue;
            };
            if clobbered {
                continue;
            }
            // All Phis in `merge_bb` must have scalar types supported by `Select`.
            let phis_ok = f
                .block_insts(merge_bb)
                .take_while(|id| f.insts[id.index()].op == Phi)
                .all(|id| {
                    matches!(
                        f.value_type(f.insts[id.index()].result),
                        Some(
                            TypeId::I1
                                | TypeId::I8
                                | TypeId::I16
                                | TypeId::I32
                                | TypeId::I64
                                | TypeId::F32
                                | TypeId::F64
                                | TypeId::PTR
                        )
                    )
                });
            if !phis_ok {
                continue;
            }
            if !is_local_writable_non_escaping(f, module, ptr) {
                continue;
            }
            return Some(RelaxPlan {
                branch_bb: bb,
                store_bb: cand_store,
                skip_bb,
                merge_bb,
                cond,
                store_on_true,
                ptr,
                old_val,
                new_val,
                val_ty,
                align: st_align,
            });
        }
    }
    None
}

fn transform(f: &mut Function, plan: RelaxPlan) {
    let term_id = f.blocks[plan.branch_bb.index()].last_inst;
    let (tv, fv) = if plan.store_on_true {
        (plan.new_val, plan.old_val)
    } else {
        (plan.old_val, plan.new_val)
    };
    let merged_val = before(
        f,
        term_id,
        Select,
        plan.val_ty,
        &[plan.cond.raw(), tv.raw(), fv.raw()],
        0,
    );

    // Emit all `merge_bb` Phi `Select`s immediately adjacent to `merged_val` BEFORE the `Store`
    // so x86-64 multi-use `ICmp`+`Select` fusion shares a single `cmp` + two `cmov`s without
    // materializing `setcc; movzx; test`.
    let other_pred = plan.skip_bb.unwrap_or(plan.branch_bb);
    let merge_phis: Vec<InstId> = f
        .block_insts(plan.merge_bb)
        .take_while(|id| f.insts[id.index()].op == Phi)
        .collect();
    let mut replace = FxHashMap::default();
    for pid in &merge_phis {
        let p = f.insts[pid.index()];
        let v_store = incoming(f, p, plan.store_bb).unwrap();
        let v_other = incoming(f, p, other_pred).unwrap();
        let (pt, pf) = if plan.store_on_true {
            (v_store, v_other)
        } else {
            (v_other, v_store)
        };
        let pty = f.value_type(p.result).unwrap();
        let sel = before(
            f,
            term_id,
            Select,
            pty,
            &[plan.cond.raw(), pt.raw(), pf.raw()],
            0,
        );
        replace.insert(p.result, sel);
    }

    let (st_ops_start, st_ops_len) =
        f.push_operands(&[plan.ptr.raw(), merged_val.raw(), plan.align]);
    f.insert_inst_before(
        term_id,
        Inst {
            op: Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: st_ops_start,
            ops_len: st_ops_len,
            aux: 0,
        },
    );
    if !replace.is_empty() {
        batch_replace_uses(f, &replace);
        batch_unlink_insts_clean(f, &merge_phis);
    }

    // Rewrite `branch_bb`'s terminator to jump straight to `merge_bb`.
    let (ops_start, ops_len) = f.push_operands(&[plan.merge_bb.raw()]);
    f.insts[term_id.index()] = Inst {
        op: Jump,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start,
        ops_len,
        aux: 0,
    };
    f.branch_weights.retain(|&(b, _, _)| b != plan.branch_bb);

    // Unlink now-unreachable `store_bb` (and `skip_bb`) instructions cleanly so CFG is tidy.
    let mut dead_insts: Vec<InstId> = f.block_insts(plan.store_bb).collect();
    if let Some(sb) = plan.skip_bb {
        dead_insts.extend(f.block_insts(sb));
    }
    // Keep a dummy `unreachable` terminator in dead blocks so `verify_module` stays happy
    // before `CfgSimplify` deletes them.
    let _ = dead_insts;
    let _ = remove_phi_incoming;
    let st_insts: Vec<InstId> = f.block_insts(plan.store_bb).collect();
    if st_insts.len() == 2 {
        batch_unlink_insts_clean(f, &[st_insts[0]]);
        let jmp_id = st_insts[1];
        f.insts[jmp_id.index()] = Inst {
            op: Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        };
    }
    if let Some(sb) = plan.skip_bb {
        let jmp_id = f.blocks[sb.index()].last_inst;
        f.insts[jmp_id.index()] = Inst {
            op: Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        };
    }
}

pub(crate) fn run(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<()> {
    let plan = find_relax_diamond(f, module, g, lp)?;
    transform(f, plan);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn if_converts_relaxation_diamond_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("bf_step", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let slot = fb.create_slot(16 * 8, 8);
            let entry = fb.create_block();
            let init_lp = fb.create_block();
            let hdr = fb.create_block();
            let store_bb = fb.create_block();
            let skip_bb = fb.create_block();
            let merge_bb = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c100 = fb.const_int(TypeId::I64, 100);
            let c0_8 = fb.const_int(TypeId::I8, 0);
            let c1_8 = fb.const_int(TypeId::I8, 1);
            fb.jump(init_lp);

            fb.switch_to_block(init_lp);
            let (ii_id, ii) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let off = fb.binop(Shl, InstFlags::NONE, ii, c3);
            let p = fb.ptr_offset(base, off);
            let iv = fb.sub(c100, ii);
            fb.store(p, iv, 8);
            let iin = fb.add(ii, c1);
            fb.add_phi_incoming(ii_id, init_lp, iin);
            let im = fb.icmp(ICmpPred::Slt, iin, c16);
            fb.branch(im, init_lp, hdr);

            fb.switch_to_block(hdr);
            let (k_id, k) = fb.phi(TypeId::I64, &[(init_lp, c0)]);
            let (fl_id, fl) = fb.phi(TypeId::I8, &[(init_lp, c0_8)]);
            let koff = fb.binop(Shl, InstFlags::NONE, k, c3);
            let kp = fb.ptr_offset(base, koff);
            let old = fb.load(kp, TypeId::I64, 8);
            let alt = fb.add(n, k);
            let gt = fb.icmp(ICmpPred::Sgt, old, alt);
            fb.branch(gt, store_bb, skip_bb);

            fb.switch_to_block(store_bb);
            fb.store(kp, alt, 8);
            fb.jump(merge_bb);

            fb.switch_to_block(skip_bb);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, fl_n) = fb.phi(TypeId::I8, &[(skip_bb, fl), (store_bb, c1_8)]);
            let kn = fb.add(k, c1);
            fb.add_phi_incoming(k_id, merge_bb, kn);
            fb.add_phi_incoming(fl_id, merge_bb, fl_n);
            let km = fb.icmp(ICmpPred::Slt, kn, c16);
            fb.branch(km, hdr, exit);

            fb.switch_to_block(exit);
            let fl64 = fb.cast(ZExt, fl_n, TypeId::I64);
            let p7 = fb.ptr_offset(base, c16);
            let v7 = fb.load(p7, TypeId::I64, 8);
            let out = fb.add(v7, fl64);
            fb.ret(&[out]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let mut cache = FunctionAnalysisCache::new();
        let cfg = cache.cfg(&after.functions[0]).clone();
        let loops = cache.loop_forest(&after.functions[0]).clone();
        let mut fired = false;
        for lp in &loops.loops {
            if run(&mut after.functions[0], None, &cfg, lp).is_some() {
                fired = true;
                break;
            }
        }
        assert!(fired);
        after.functions[0].recompute_cfg();
        verify_module(&after).unwrap();
        for a in [50i64, 95, 120] {
            diff_check_module(&before, &after, fid, &[InterpValue::i64(a)], InterpConfig::default())
                .unwrap();
        }
    }
}
