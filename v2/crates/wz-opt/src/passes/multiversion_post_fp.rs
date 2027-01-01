//! Late `-O3` portable x86-64 `x86-64-v3` multiversion pass (`MultiversionX86PostFpPass`).
//!
//! Runs after `fp_loops::FpLoops`, `SlpVectorizePass`, and `Hoist2dRowPtrsPass` on portable
//! x86-64 builds (where static AVX2 is not enabled). Clones functions whose hot loops contain
//! `V128`/`V256` vector operations, scalar FP `Select`s, or dense scalar FP arithmetic into
//! `.__wz_v3` helpers tagged with `X86_64Features::x86_64_v3()` behind the shared relaxed
//! atomic CPUID+OSXSAVE+XGETBV dispatch guard. This gives portable binaries 3-operand VEX,
//! hardware `vpcmpgtq`/`vpblendvb`/`vblendvpd`/`vunpcklpd`, and BMI/POPCNT on AVX2 CPUs while
//! keeping full baseline SSE2 fallback parity on older x86-64 CPUs.

use rustc_hash::FxHashSet;
use wz_ir::{CallTarget, FuncId, Function, Linkage, Module, Opcode, TypeId, ValueFlags, ValueId, Visibility};
use wz_target::{Arch, CpuFeatures, X86_64Features};

use crate::passes::multiversion::{
    V3_FUNC_SUFFIX, ensure_v3_probe_func, ensure_v3_state_data, install_frameless_dispatch,
    is_multiversion_candidate,
};
use crate::passes::util::const_int_of;
use crate::pipeline::{
    AnalysisCache, FunctionAnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses,
    cfg_has_rpo_back_edge,
};

/// Maximum live instructions for late `x86-64-v3` cloning to prevent excessive code duplication.
const MAX_POST_FP_CLONE_INSTS: usize = 2500;
/// Extended instruction budget when a function contains SSSE3/AVX2-critical ops
/// (`VecSwizzle`, `VecPopcnt`, `VecUDot`, `VecSDot`) whose SSE2 fallbacks are multi-instruction.
const MAX_POST_FP_SWIZZLE_CLONE_INSTS: usize = 4500;

/// Returns `true` when `func` on `Arch::X86_64` will execute with SSSE3+ (either statically
/// enabled via target features or via `-O3` `MultiversionX86PostFpPass` specialization).
pub(crate) fn x86_can_use_v3_simd(func: &Function, cfg: &OptPipelineConfig) -> bool {
    if cfg.target.target.arch != Arch::X86_64 {
        return true;
    }
    if matches!(cfg.target.target.features, CpuFeatures::X86_64(f) if f.ssse3)
        || matches!(func.meta.target_features, CpuFeatures::X86_64(f) if f.ssse3)
    {
        return true;
    }
    if cfg.level != wz_target::OptLevel::Aggressive
        || crate::optimize_for_size(cfg.level)
        || !is_multiversion_candidate(func)
    {
        return false;
    }
    let live_insts: usize = (0..func.blocks.len())
        .map(|bi| func.block_insts(wz_ir::BlockId::from_usize(bi)).count())
        .sum();
    live_insts + 160 <= MAX_POST_FP_SWIZZLE_CLONE_INSTS
}

/// Late `-O3` multiversioning pass for post-`fp_loops`/post-SLP vector and dense-FP loops.
pub(crate) struct MultiversionX86PostFpPass;

fn func_has_hot_ssse3_vec_op(func: &Function) -> bool {
    for bi in 0..func.blocks.len() {
        if func.blocks[bi].cold {
            continue;
        }
        for iid in func.block_insts(wz_ir::BlockId::from_usize(bi)) {
            if matches!(
                func.insts[iid.index()].op,
                Opcode::VecSwizzle | Opcode::VecPopcnt | Opcode::VecUDot | Opcode::VecSDot
            ) {
                return true;
            }
        }
    }
    false
}

fn func_benefits_from_late_v3(func: &Function) -> bool {
    let live_insts: usize = (0..func.blocks.len())
        .map(|bi| func.block_insts(wz_ir::BlockId::from_usize(bi)).count())
        .sum();
    if live_insts <= MAX_POST_FP_SWIZZLE_CLONE_INSTS && func_has_hot_ssse3_vec_op(func) {
        return true;
    }
    if func.blocks.len() < 2 || live_insts > MAX_POST_FP_CLONE_INSTS {
        return false;
    }
    let mut fc = FunctionAnalysisCache::new();
    if !cfg_has_rpo_back_edge(fc.cfg(func)) {
        return false;
    }
    let loops = fc.loop_forest(func).clone();
    if loops.loops.is_empty() {
        return false;
    }
    for lp in &loops.loops {
        if func.blocks[lp.header.index()].cold {
            continue;
        }
        let mut scalar_fp_ops = 0usize;
        for &bb in &lp.blocks {
            if func.blocks[bb.index()].cold {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                let res_ty = inst.result.is_valid().then(|| func.value_type(inst.result)).flatten();
                if res_ty.is_some_and(TypeId::is_vec) {
                    return true;
                }
                match inst.op {
                    Opcode::Ctz | Opcode::Clz | Opcode::Popcnt => return true,
                    Opcode::And if matches!(res_ty, Some(TypeId::I32 | TypeId::I64)) => {
                        let ops = func.inst_raw_operands(&inst);
                        if ops.len() >= 2
                            && is_bmi1_bit_trick(func, ValueId::new(ops[0]), ValueId::new(ops[1]))
                        {
                            return true;
                        }
                    }
                    Opcode::Select
                        if matches!(res_ty, Some(TypeId::F32 | TypeId::F64)) =>
                    {
                        return true;
                    }
                    Opcode::FAdd
                    | Opcode::FSub
                    | Opcode::FMul
                    | Opcode::FDiv
                    | Opcode::FSqrt
                    | Opcode::FMin
                    | Opcode::FMax => {
                        scalar_fp_ops += 1;
                        if scalar_fp_ops >= 6 {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    crate::pipeline::fp_loops::has_fma_fdiv_candidate(func)
}

/// Returns `true` when `And(a, b)` matches a BMI1 single-instruction bit-manipulation idiom
/// (`x & -x` -> `blsi`, `x & (x - 1)` -> `blsr`, `x & !y` -> `andn`).
fn is_bmi1_bit_trick(func: &Function, a: ValueId, b: ValueId) -> bool {
    let check = |x: ValueId, y: ValueId| -> bool {
        let Some(m) = func.value_meta(y) else {
            return false;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let d = func.insts[m.def as usize];
        let dops = func.inst_raw_operands(&d);
        match d.op {
            Opcode::Neg => !dops.is_empty() && ValueId::new(dops[0]) == x,
            Opcode::Sub if dops.len() >= 2 => {
                (const_int_of(func, ValueId::new(dops[0])).is_some_and(|(c, _)| c == 0)
                    && ValueId::new(dops[1]) == x)
                    || (ValueId::new(dops[0]) == x
                        && const_int_of(func, ValueId::new(dops[1])).is_some_and(|(c, _)| c == 1))
            }
            Opcode::Add if dops.len() >= 2 => {
                let is_m1 = |v: ValueId| {
                    const_int_of(func, v).is_some_and(|(c, w)| {
                        let mask = if w >= 64 { u128::from(u64::MAX) } else { (1u128 << w) - 1 };
                        (c & mask) == mask
                    })
                };
                (ValueId::new(dops[0]) == x && is_m1(ValueId::new(dops[1])))
                    || (ValueId::new(dops[1]) == x && is_m1(ValueId::new(dops[0])))
            }
            _ => false,
        }
    };
    check(a, b) || check(b, a)
}

impl ModulePass for MultiversionX86PostFpPass {
    fn name(&self) -> &'static str {
        "multiversion-x86-post-fp"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&wz_runtime::ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if module.target.arch != Arch::X86_64
            || cfg.target.target.arch != Arch::X86_64
            || cfg.level != wz_target::OptLevel::Aggressive
            || crate::optimize_for_size(cfg.level)
        {
            return Ok(PreservedAnalyses::ALL);
        }
        if matches!(cfg.target.target.features, CpuFeatures::X86_64(f) if f.supports_avx2()) {
            let mut changed = false;
            let count = module.functions.len();
            for idx in 0..count {
                let f = &module.functions[idx];
                if f.meta.cold || f.blocks.len() < 3 {
                    continue;
                }
                let fid = f.id;
                let mut cloned = f.clone();
                if crate::pipeline::fp_loops::run_v3_fma_opts(&mut cloned, Some(module), cfg) {
                    cloned.recompute_cfg();
                    module.functions[idx] = cloned;
                    analyses.invalidate_function(fid, PreservedAnalyses::NONE);
                    changed = true;
                }
            }
            return Ok(if changed {
                PreservedAnalyses::NONE
            } else {
                PreservedAnalyses::ALL
            });
        }

        let existing_names: FxHashSet<String> =
            module.functions.iter().map(|f| f.name.clone()).collect();
        let orig_count = module.functions.len();
        let mut candidates: Vec<FuncId> = Vec::new();
        for f in &module.functions[..orig_count] {
            if !is_multiversion_candidate(f) {
                continue;
            }
            let v3_name = format!("{}{V3_FUNC_SUFFIX}", f.name);
            if existing_names.contains(&v3_name) {
                continue;
            }
            if func_benefits_from_late_v3(f) {
                candidates.push(f.id);
            }
        }
        if candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut state_id = None;
        let mut probe_fid = None;
        let mut names = existing_names;
        let mut changed = false;

        for orig_fid in candidates {
            let Some(orig_fn) = module.defined_func(orig_fid).cloned() else {
                continue;
            };
            let v3_name = format!("{}{V3_FUNC_SUFFIX}", orig_fn.name);
            if !names.insert(v3_name.clone()) {
                continue;
            }
            let sid = *state_id.get_or_insert_with(|| ensure_v3_state_data(module));
            let pfid = *probe_fid.get_or_insert_with(|| ensure_v3_probe_func(module));

            let mut v3_fn = orig_fn;
            let v3_fid = FuncId::from_usize(module.func_index.len());
            v3_fn.id = v3_fid;
            v3_fn.name = v3_name;
            v3_fn.meta.linkage = Linkage::Internal;
            v3_fn.meta.visibility = Visibility::Hidden;
            v3_fn.meta.address_significant = false;
            v3_fn.meta.no_inline = true;
            v3_fn.meta.inline_hint = false;
            v3_fn.meta.always_inline = false;
            v3_fn.meta.pin_identity = false;
            v3_fn.meta.target_features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
            // Run x86-64-v3 post-SLP optimizations (FMA3 exact reciprocals + AVX2 strided
            // distance probing) on the `v3` clone while baseline SSE2 stays untouched.
            if crate::pipeline::fp_loops::run_v3_fma_opts(&mut v3_fn, Some(module), cfg) {
                v3_fn.recompute_cfg();
            }
            // Keep direct self-recursion inside the `v3` clone without re-dispatching.
            for cd in &mut v3_fn.aux_calls {
                if cd.target == CallTarget::Direct(orig_fid) {
                    cd.target = CallTarget::Direct(v3_fid);
                }
            }
            let fn_idx = module.functions.len() as u32;
            module.functions.push(v3_fn);
            module.func_index.push(wz_ir::FuncEntry::Defined(fn_idx));

            install_frameless_dispatch(module, orig_fid, v3_fid, None, sid, pfid, &mut names);
            analyses.invalidate_function(orig_fid, PreservedAnalyses::NONE);
            changed = true;
        }

        if changed {
            analyses.invalidate_module(PreservedAnalyses::NONE);
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MultiversionX86PostFpPass;
    use crate::passes::multiversion::V3_FUNC_SUFFIX;
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
    use wz_ir::{ICmpPred, ModuleBuilder, TypeId, verify_module};
    use wz_target::{CallingConv, CpuFeatures, OptLevel, TargetSpec};

    #[test]
    fn clones_portable_x86_vec_i64_loop_to_v3_and_skips_plain_int_loop() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let vfid = mb.declare_function(
            "vec_min_loop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(vfid);
            let (ptr, n) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            let z = fb.const_vec(TypeId::V128_I64, &[0u8; 16]);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_id, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::V128_I64, &[(entry, z)]);
            let off = fb.mul(i, c16);
            let p = fb.ptr_offset(ptr, off);
            let v = fb.load(p, TypeId::V128_I64, 8);
            let lt = fb.icmp(ICmpPred::Slt, v, acc);
            let _ = lt;
            let sum = fb.add(acc, v);
            let i2 = fb.add(i, c1);
            fb.add_phi_incoming(i_id, hdr, i2);
            fb.add_phi_incoming(acc_id, hdr, sum);
            let more = fb.icmp(ICmpPred::Slt, i2, n);
            fb.branch(more, hdr, exit);
            fb.switch_to_block(exit);
            let lane0 = fb.vec_extract_lane(sum, 0);
            fb.ret(&[lane0]);
            fb.finish();
        }
        let plain_fid = mb.declare_function(
            "plain_int_loop",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(plain_fid);
            let n = fb.param(0);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_id, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let i2 = fb.add(i, c1);
            fb.add_phi_incoming(i_id, hdr, i2);
            let more = fb.icmp(ICmpPred::Slt, i2, n);
            fb.branch(more, hdr, exit);
            fb.switch_to_block(exit);
            fb.ret(&[i2]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        MultiversionX86PostFpPass
            .run(&mut m, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&m).unwrap();
        let v3 = m
            .functions
            .iter()
            .find(|f| f.name == format!("vec_min_loop{V3_FUNC_SUFFIX}"))
            .expect("vec_min_loop must get a v3 clone");
        assert!(matches!(v3.meta.target_features, CpuFeatures::X86_64(f) if f.supports_avx2()));
        assert!(
            !m.functions
                .iter()
                .any(|f| f.name == format!("plain_int_loop{V3_FUNC_SUFFIX}")),
            "plain integer loop must not be cloned"
        );
    }

    #[test]
    fn clones_portable_x86_bmi1_fenwick_loop_to_v3() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "fenwick_query",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (ptr, init_i) = (fb.param(0), fb.param(1));
            let [entry, hdr, exit] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let cm1 = fb.const_int(TypeId::I64, u128::from(u64::MAX));
            let c3 = fb.const_int(TypeId::I64, 3);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_id, i) = fb.phi(TypeId::I64, &[(entry, init_i)]);
            let (s_id, s) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let off = fb.binop(wz_ir::Opcode::Shl, wz_ir::InstFlags::NONE, i, c3);
            let p = fb.ptr_offset(ptr, off);
            let v = fb.load(p, TypeId::I64, 8);
            let s2 = fb.add(s, v);
            let im1 = fb.add(i, cm1);
            let i2 = fb.binop(wz_ir::Opcode::And, wz_ir::InstFlags::NONE, i, im1);
            fb.add_phi_incoming(i_id, hdr, i2);
            fb.add_phi_incoming(s_id, hdr, s2);
            let more = fb.icmp(ICmpPred::Sgt, i2, c0);
            fb.branch(more, hdr, exit);
            fb.switch_to_block(exit);
            fb.ret(&[s2]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        MultiversionX86PostFpPass
            .run(&mut m, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&m).unwrap();
        assert!(
            m.functions
                .iter()
                .any(|f| f.name == format!("fenwick_query{V3_FUNC_SUFFIX}")),
            "BMI1 lowbit loop must get a v3 clone"
        );
    }
}
