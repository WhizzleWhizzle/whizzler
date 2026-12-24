//! `-O3` Constant-Argument Function Specialization (`ConstSpecializePass`).
//!
//! Clones internal/private callees at direct `Call`/`Invoke` sites that supply
//! compile-time constant integer arguments feeding control flow (`Branch`, `Switch`,
//! `ICmp`, `Select`) or memory fills (`Store`, `Memset`, nested calls). Keeping the
//! cloned function's ABI signature intact avoids parameter-attribute churn while
//! allowing downstream SCCP, CFG simplification, fill-to-memset, and inlining to
//! eliminate dead paths (e.g., `bfs(..., record = false)` and `from_elem(usize::MAX, n)`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, ConstData, FuncId, Function, Inst, InstFlags, InstId, Linkage, Module,
    Opcode, TypeId, ValueFlags, ValueId,
};
use wz_runtime::ContentCache;
use wz_target::{CallingConv, OptLevel};

use crate::Tier;

use crate::passes::util::{const_int_of, inst_value_uses, replace_all_uses_with};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Maximum live instruction count of a callee eligible for cloning at `Tier::Hot`.
const MAX_CALLEE_INSTS: usize = 450;
/// Tight live instruction cap for `Tier::Default` specialization sites to prevent code bloat.
const MAX_CALLEE_INSTS_DEFAULT_TIER: usize = 80;
/// Maximum specialized clones created per original callee.
const MAX_CLONES_PER_CALLEE: usize = 2;
/// Maximum total specialized clones created across one module run.
const MAX_TOTAL_CLONES: usize = 12;

/// `-O3`-only module pass cloning internal callees on constant integer arguments.
pub struct ConstSpecializePass;

impl ModulePass for ConstSpecializePass {
    fn name(&self) -> &'static str {
        "const-specialize"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if module.functions.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Snapshot existing defined function IDs before adding clones.
        let caller_ids: Vec<FuncId> = module.functions.iter().map(|f| f.id).collect();

        // Collect candidate `(caller_id, call_iid, callee_id, spec_args)` sites.
        type SpecCandidate = (FuncId, InstId, FuncId, Vec<(usize, u128, TypeId)>);
        let mut candidates: Vec<SpecCandidate> = Vec::new();
        for &caller_id in &caller_ids {
            let Some(caller) = module.defined_func(caller_id) else {
                continue;
            };
            if caller.blocks.is_empty() {
                continue;
            }
            for bi in 0..caller.blocks.len() {
                if caller.blocks[bi].cold {
                    continue;
                }
                let bb = BlockId::from_usize(bi);
                let mut block_tier: Option<Tier> = None;
                for iid in caller.block_insts(bb) {
                    let inst = caller.insts[iid.index()];
                    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                        continue;
                    }
                    let Some(cd) = caller.aux_calls.get(inst.aux as usize) else {
                        continue;
                    };
                    let CallTarget::Direct(callee_id) = cd.target else {
                        continue;
                    };
                    if callee_id == caller_id {
                        continue;
                    }
                    let Some(callee) = module.defined_func(callee_id) else {
                        continue;
                    };
                    let Some(callee_live_insts) = callee_eligible_live_insts(callee) else {
                        continue;
                    };
                    let args = call_arg_slice(caller, &inst);
                    if args.len() != callee.params.len() {
                        continue;
                    }
                    let mut spec_args: Vec<(usize, u128, TypeId)> = Vec::new();
                    let mut types_match = true;
                    for (idx, &raw_arg) in args.iter().enumerate() {
                        let arg_v = ValueId::new(raw_arg);
                        let Some(arg_ty) = caller.value_type(arg_v) else {
                            types_match = false;
                            break;
                        };
                        if callee.sig.params.get(idx).copied() != Some(arg_ty) {
                            types_match = false;
                            break;
                        }
                        if arg_ty.int_bits().is_some()
                            && let Some((bits, _width)) = const_int_of(caller, arg_v)
                            && param_benefits_from_const(callee, callee.params[idx])
                        {
                            spec_args.push((idx, bits, arg_ty));
                        }
                    }
                    if types_match && !spec_args.is_empty() {
                        let tier = *block_tier.get_or_insert_with(|| {
                            analyses
                                .func_cache(caller_id)
                                .cold_tiers(caller, Some(module))
                                .tier(bb)
                        });
                        if cfg.cold_tier_enabled && tier == Tier::Cold {
                            break;
                        }
                        if tier != Tier::Hot && callee_live_insts > MAX_CALLEE_INSTS_DEFAULT_TIER {
                            continue;
                        }
                        candidates.push((caller_id, iid, callee_id, spec_args));
                    }
                }
            }
        }

        if candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Lazily snapshot only existing `.__wz_spec_` symbol names to guarantee fresh clone
        // names never collide without cloning the entire module symbol table on no-op runs.
        let mut used_names: FxHashSet<String> = FxHashSet::default();
        for f in &module.functions {
            if f.name.contains(".__wz_spec_") {
                used_names.insert(f.name.clone());
            }
        }
        for e in &module.extern_funcs {
            if e.name.contains(".__wz_spec_") {
                used_names.insert(e.name.clone());
            }
        }
        for a in &module.aliases {
            if a.name.contains(".__wz_spec_") {
                used_names.insert(a.name.clone());
            }
        }
        for d in &module.data_objects {
            if d.name.contains(".__wz_spec_") {
                used_names.insert(d.name.clone());
            }
        }

        // Deduplicate clones by `(callee_id, [(param_idx, bits)])`.
        let mut clone_map: FxHashMap<(FuncId, Vec<(usize, u128)>), FuncId> = FxHashMap::default();
        let mut clones_per_callee: FxHashMap<FuncId, usize> = FxHashMap::default();
        let mut total_clones = 0usize;
        let mut name_seq = 0usize;
        let mut changed = false;

        for (caller_id, call_iid, callee_id, spec_args) in candidates {
            let key_args: Vec<(usize, u128)> =
                spec_args.iter().map(|&(idx, bits, _)| (idx, bits)).collect();
            let key = (callee_id, key_args);

            let target_fid = if let Some(&existing) = clone_map.get(&key) {
                existing
            } else {
                if total_clones >= MAX_TOTAL_CLONES {
                    break;
                }
                let per_callee = clones_per_callee.get(&callee_id).copied().unwrap_or(0);
                if per_callee >= MAX_CLONES_PER_CALLEE {
                    continue;
                }
                let Some(orig_callee) = module.defined_func(callee_id) else {
                    continue;
                };
                let mut cloned = orig_callee.clone();
                let base_name = cloned.name.clone();
                let mut fresh_name = format!("{base_name}.__wz_spec_{name_seq}");
                name_seq += 1;
                while !used_names.insert(fresh_name.clone()) {
                    fresh_name = format!("{base_name}.__wz_spec_{name_seq}");
                    name_seq += 1;
                }
                cloned.name = fresh_name.clone();
                cloned.meta.linkage = Linkage::Internal;
                cloned.meta.address_significant = false;

                materialize_const_params(&mut cloned, &spec_args);

                let new_fid = module.define_function(
                    fresh_name,
                    cloned.sig.clone(),
                    Some(cloned.meta.clone()),
                );
                cloned.id = new_fid;
                *module.defined_func_mut(new_fid).unwrap() = cloned;
                analyses.copy_effect_summary(callee_id, new_fid);

                clone_map.insert(key, new_fid);
                clones_per_callee.insert(callee_id, per_callee + 1);
                total_clones += 1;
                new_fid
            };

            if let Some(caller) = module.defined_func_mut(caller_id) {
                let aux = caller.insts[call_iid.index()].aux as usize;
                if let Some(cd) = caller.aux_calls.get_mut(aux) {
                    cd.target = CallTarget::Direct(target_fid);
                    changed = true;
                }
            }
        }

        if changed {
            // Specialized clones inherit their original callee's effect summary and callers
            // only redirect direct call targets, preserving CFG, ColdTier, and Effects.
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::COLD_TIER)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn call_arg_slice<'a>(func: &'a Function, inst: &Inst) -> &'a [u32] {
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Invoke {
        ops.get(2..).unwrap_or(&[])
    } else {
        ops
    }
}

fn callee_eligible_live_insts(callee: &Function) -> Option<usize> {
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.meta.no_inline
        || callee.meta.calling_conv == CallingConv::Naked
        || !matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
    {
        return None;
    }
    let live_insts: usize = (0..callee.blocks.len())
        .map(|bi| callee.block_insts(BlockId::from_usize(bi)).count())
        .sum();
    (live_insts > 0 && live_insts <= MAX_CALLEE_INSTS).then_some(live_insts)
}

/// Returns `true` when `param` flows within 2 pure hops into a branch, switch,
/// select, comparison, store value, memset fill byte, or nested call argument.
fn param_benefits_from_const(func: &Function, param: ValueId) -> bool {
    let mut tracked: FxHashSet<ValueId> = FxHashSet::default();
    tracked.insert(param);

    for hop in 0..3 {
        let mut next_layer: Vec<ValueId> = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Branch | Opcode::Switch => {
                        if ops
                            .first()
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Select => {
                        if ops
                            .first()
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Store => {
                        if ops
                            .get(1)
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Memset => {
                        if ops
                            .get(1)
                            .is_some_and(|&w| tracked.contains(&ValueId::new(w)))
                        {
                            return true;
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        let args = call_arg_slice(func, &inst);
                        if args.iter().any(|&w| tracked.contains(&ValueId::new(w))) {
                            return true;
                        }
                    }
                    Opcode::ICmp
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::Bitcast
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                        if hop < 2
                            && inst.result.is_valid()
                            && inst_value_uses(func, &inst)
                                .iter()
                                .any(|v| tracked.contains(v))
                            && !tracked.contains(&inst.result) =>
                    {
                        next_layer.push(inst.result);
                    }
                    _ => {}
                }
            }
        }
        if next_layer.is_empty() {
            break;
        }
        tracked.extend(next_layer);
    }
    false
}

/// Inserts `ConstInt` definitions at the top of `bb0` for each specialized parameter
/// and rewrites all uses of `func.params[param_idx]` to the materialized constant.
fn materialize_const_params(func: &mut Function, spec_args: &[(usize, u128, TypeId)]) {
    let entry = BlockId::new(0);
    for &(param_idx, bits, ty) in spec_args {
        let param_vid = func.params[param_idx];
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(ConstData::Int(bits));
        let next_iid = func.insts.len() as u32;
        let c_vid = func.alloc_value(next_iid, ty, ValueFlags::CONST);
        let c_inst = Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cidx,
            ops_len: 0,
            result: c_vid,
        };
        let first = func.blocks[entry.index()].first_inst;
        let inserted = if first.is_valid() {
            func.insert_inst_before(first, c_inst)
        } else {
            func.append_inst(entry, c_inst)
        };
        func.values[c_vid.index()].def = inserted.raw();
        replace_all_uses_with(func, param_vid, c_vid);
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, InstFlags, InterpConfig, InterpValue, Interpreter, Linkage, ModuleBuilder,
        Opcode, TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::ConstSpecializePass;
    use crate::passes::{CfgSimplifyPass, SccpPass};
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipeline, OptPipelineConfig};

    #[test]
    fn const_specialize_clones_branching_callee_and_preserves_semantics() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // internal helper(x: i64, flag: i1) -> i64 { if flag { x + 10 } else { x * 3 } }
        let helper_id = mb.declare_function(
            "helper",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_id);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c10 = fb.const_int(TypeId::I64, 10);
            let r1 = fb.binop(Opcode::Add, InstFlags::NONE, x, c10);
            fb.ret(&[r1]);

            fb.switch_to_block(else_bb);
            let c3 = fb.const_int(TypeId::I64, 3);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c3);
            fb.ret(&[r2]);
        }

        // entry(x: i64) -> i64 { helper(x, true) + helper(x, false) }
        let entry_id = mb.declare_function(
            "entry",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(entry_id);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let t = fb.const_int(TypeId::I1, 1);
            let f = fb.const_int(TypeId::I1, 0);
            let a = fb.call(helper_id, &[x, t], TypeId::I64, None, None).unwrap();
            let b = fb.call(helper_id, &[x, f], TypeId::I64, None, None).unwrap();
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, a, b);
            fb.ret(&[sum]);
        }

        let mut module = mb.finish();
        module.defined_func_mut(helper_id).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let before = Interpreter::new(&module, InterpConfig::default())
            .run(entry_id, &[InterpValue::i64(7)])
            .unwrap();

        // Must be a no-op under -O2.
        let cfg_o2 = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut module, &cfg_o2, &mut cache, None)
            .unwrap();
        assert_eq!(module.functions.len(), 2);

        // Under -O3, creates 2 specialized clones and folds each branch cleanly.
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(ConstSpecializePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 4);
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(entry_id, &[InterpValue::i64(7)])
            .unwrap();
        assert_eq!(before, after);

        // Verify each specialized clone folded its branch into a single block.
        let spec_fns: Vec<_> = module
            .functions
            .iter()
            .filter(|f| f.name.contains(".__wz_spec_"))
            .collect();
        assert_eq!(spec_fns.len(), 2);
        for sf in spec_fns {
            let has_branch = (0..sf.blocks.len()).any(|bi| {
                sf.block_insts(wz_ir::BlockId::from_usize(bi))
                    .any(|iid| sf.insts[iid.index()].op == wz_ir::Opcode::Branch)
            });
            assert!(
                !has_branch,
                "expected specialized clone {} to fold branch",
                sf.name
            );
        }
    }

    #[test]
    fn const_specialize_caps_default_tier_callee_size_while_keeping_hot_budget() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let helper_id = mb.declare_function(
            "large_branching_helper",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_id);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..95 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);

            fb.switch_to_block(else_bb);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c2);
            fb.ret(&[r2]);
        }

        let default_caller = mb.declare_function(
            "default_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(default_caller);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let t = fb.const_int(TypeId::I1, 1);
            let r = fb
                .call(helper_id, &[fb.param(0), t], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
        }

        let mut default_only = mb.finish();
        default_only
            .defined_func_mut(helper_id)
            .unwrap()
            .meta
            .linkage = Linkage::Internal;
        verify_module(&default_only).unwrap();

        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut default_only, &cfg_o3, &mut cache, None)
            .unwrap();
        assert_eq!(
            default_only.functions.len(),
            2,
            "Tier::Default must NOT specialize >80-inst callee"
        );

        // Now call the same >80-inst callee inside a loop (`Tier::Hot`).
        let mut mb2 = ModuleBuilder::new(target);
        let h2 = mb2.declare_function(
            "large_branching_helper_hot",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(h2);
            let bb0 = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let flag = fb.param(1);
            fb.branch(flag, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut acc = x;
            for _ in 0..95 {
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, c1);
            }
            fb.ret(&[acc]);

            fb.switch_to_block(else_bb);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, c2);
            fb.ret(&[r2]);
        }
        let hot_caller = mb2.declare_function(
            "hot_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(hot_caller);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);
            fb.switch_to_block(ph);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let t = fb.const_int(TypeId::I1, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
            let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let next_a = fb.call(h2, &[acc, t], TypeId::I64, None, None).unwrap();
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_a);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
        }
        let mut hot_mod = mb2.finish();
        hot_mod.defined_func_mut(h2).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&hot_mod).unwrap();

        let mut hot_cache = AnalysisCache::new();
        ConstSpecializePass
            .run(&mut hot_mod, &cfg_o3, &mut hot_cache, None)
            .unwrap();
        assert_eq!(
            hot_mod.functions.len(),
            3,
            "Tier::Hot loop site must retain full 450-inst specialization budget"
        );
    }
}
