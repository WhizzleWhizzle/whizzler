//! Argument promotion (`ArgPromotionPass`): passes small read-only pointees by value.
//!
//! A pointer parameter of a module-local function that is only ever loaded from at
//! constant offsets is replaced by the loaded scalars, and every call site loads them
//! instead. When the caller spilled the value just to take its address, SROA then removes
//! the stack slot altogether.
//!
//! Functions are visited callee first, so a wrapper that merely hands its pointer on sees
//! a plain load at the already rewritten call and can be promoted itself.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, Inst, InstFlags, InstId, Linkage, Module, Opcode,
    ParamAttrs, Signature, TypeId, ValueFlags, ValueId, ValueRange,
};
use wz_runtime::ContentCache;
use wz_target::{Arch, CallingConv, OptLevel, Os, TargetSpec};

use crate::analysis::alias::{EffectKind, FnEffectSummary, classify_inst_effect, ptr_base_slot};
use crate::passes::const_specialize::{call_arg_slice, collect_ipcp_addr_taken};
use crate::passes::heap_opt::check_buffer_only_drop_glue;
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    insert_const_int_before, sign_extend_bits,
};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Most scalars one pointer parameter may turn into.
const MAX_SCALARS: usize = 2;
/// Most bytes the scalars of one pointer parameter may cover.
const MAX_BYTES: u32 = 16;

type Effects = FxHashMap<FuncId, FnEffectSummary>;

/// `-O2`/`-O3` module pass replacing read-only pointer parameters by the scalars behind them.
///
/// `BeforeHeapOpt` leaves drop glue that only frees one buffer alone: [`HeapOptPass`] tells by
/// its signature that calling it neither keeps nor writes the container.
///
/// [`HeapOptPass`]: super::HeapOptPass
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgPromotionPass {
    BeforeHeapOpt,
    AfterHeapOpt,
}

/// One value loaded through a promoted parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Scalar {
    offset: u32,
    ty: TypeId,
    /// Alignment that holds for a load placed at the call site.
    align: u32,
    /// Facts about the new parameter. The load at the call site does not get them, because
    /// its value may be reused where they do not hold.
    flags: ValueFlags,
    range: Option<ValueRange>,
}

/// How to replace one parameter.
struct Promotion {
    param: usize,
    scalars: Vec<Scalar>,
    /// Loads in the callee and the index of the scalar that replaces each of them.
    loads: Vec<(InstId, usize)>,
    /// Address computations that only fed those loads.
    addresses: Vec<InstId>,
}

/// Everything known about the uses of one pointer parameter.
#[derive(Default)]
struct ParamUses {
    loads: Vec<LoadUse>,
    addresses: Vec<InstId>,
    rejected: bool,
}

struct LoadUse {
    inst: InstId,
    offset: u32,
    ty: TypeId,
    align: u32,
    /// Runs on every call before anything that could keep the callee from reaching it.
    guaranteed: bool,
    /// Nothing the callee does before this load may write memory other than its own slots.
    unwritten: bool,
    cold: bool,
}

impl ModulePass for ArgPromotionPass {
    fn name(&self) -> &'static str {
        "arg-promotion"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || !module
                .functions
                .iter()
                .any(|f| may_have_promotable_param(f, &module.target))
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let addr_taken = collect_ipcp_addr_taken(module);
        let call_graph = analyses.call_graph_arc(module);
        let effects = analyses.effects_arc(module);
        let mut sites: FxHashMap<FuncId, Vec<(FuncId, InstId)>> = FxHashMap::default();
        for scc in &call_graph.sccs {
            for caller in scc {
                for site in call_graph.edges.get(caller).into_iter().flatten() {
                    sites
                        .entry(site.callee)
                        .or_default()
                        .push((site.caller, site.inst));
                }
            }
        }

        let mut touched: FxHashSet<FuncId> = FxHashSet::default();
        for &callee_id in call_graph.sccs.iter().flatten() {
            let Some(callee_sites) = sites.get(&callee_id) else {
                continue;
            };
            let Some(callee) = module.defined_func(callee_id) else {
                continue;
            };
            if addr_taken.contains(&callee_id)
                || cfg.for_function(callee.meta.opt_level).is_none()
                || !may_have_promotable_param(callee, &module.target)
                || (*self == Self::BeforeHeapOpt
                    && check_buffer_only_drop_glue(module, None, callee_id))
                || !callee_sites
                    .iter()
                    .all(|&(caller, inst)| site_can_change(module, caller, inst, callee))
            {
                continue;
            }
            let promotions = plan_promotions(callee, &module.target, &effects);
            if promotions.is_empty() {
                continue;
            }
            rewrite_callee(module.defined_func_mut(callee_id).unwrap(), &promotions);
            touched.insert(callee_id);
            for &(caller_id, inst) in callee_sites {
                rewrite_site(
                    module.defined_func_mut(caller_id).unwrap(),
                    inst,
                    &promotions,
                );
                touched.insert(caller_id);
            }
        }

        if touched.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        for fid in touched {
            analyses
                .func_cache(fid)
                .invalidate(PreservedAnalyses::CFG_ONLY);
        }
        Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::FUNC_CACHES_MANAGED))
    }
}

/// Cheap filter on everything about `func` that does not need its body.
fn may_have_promotable_param(func: &Function, target: &TargetSpec) -> bool {
    matches!(func.meta.linkage, Linkage::Internal | Linkage::Private)
        && !func.blocks.is_empty()
        && !func.sig.variadic
        && matches!(
            func.sig.calling_conv,
            CallingConv::Rust | CallingConv::C | CallingConv::Fast | CallingConv::Cold
        )
        && (0..func.sig.params.len()).any(|idx| is_plain_pointer(&func.sig, idx))
        && args_fit_registers(&func.sig, target)
}

fn is_plain_pointer(sig: &Signature, idx: usize) -> bool {
    sig.params[idx] == TypeId::PTR && sig.param_attr(idx).is_plain()
}

/// Returns `true` when every argument of `sig` is passed in a register, so neither the
/// function nor a tail call to it needs stack argument space.
fn args_fit_registers(sig: &Signature, target: &TargetSpec) -> bool {
    let mut gprs = 0usize;
    let mut fprs = 0usize;
    for (idx, &ty) in sig.params.iter().enumerate() {
        match sig.param_attr(idx).kind {
            wz_ir::ParamKind::Plain => {}
            wz_ir::ParamKind::SRet if target.arch == Arch::AArch64 => continue,
            wz_ir::ParamKind::SRet => {}
            wz_ir::ParamKind::ByVal { .. } | wz_ir::ParamKind::Block { .. } => return false,
        }
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR => {
                gprs += 1;
            }
            TypeId::I128 => gprs = gprs.next_multiple_of(2) + 2,
            TypeId::F16 | TypeId::F32 | TypeId::F64 => fprs += 1,
            _ => return false,
        }
    }
    match target.arch {
        Arch::AArch64 => gprs <= 8 && fprs <= 8,
        Arch::X86_64 if target.os == Os::Windows => gprs + fprs <= 4,
        Arch::X86_64 => gprs <= 6 && fprs <= 8,
        Arch::Wasm32 => true,
    }
}

/// Returns `true` when the call `inst` in `caller` matches the signature of `callee` and
/// may receive a different argument list.
fn site_can_change(module: &Module, caller: FuncId, inst: InstId, callee: &Function) -> bool {
    let Some(func) = module.defined_func(caller) else {
        return false;
    };
    let call = func.insts[inst.index()];
    let must_tail = call.op == Opcode::TailCall && call.flags.contains(InstFlags::MUST_TAIL);
    let args = call_arg_slice(func, &call);
    !must_tail
        && func.aux_calls.get(call.aux as usize).is_some_and(|cd| {
            cd.target == CallTarget::Direct(callee.id) && cd.fixed_arg_count.is_none()
        })
        && args.len() == callee.sig.params.len()
        && args
            .iter()
            .zip(&callee.sig.params)
            .all(|(&arg, &ty)| func.value_type(ValueId::new(arg)) == Some(ty))
}

fn plan_promotions(func: &Function, target: &TargetSpec, effects: &Effects) -> Vec<Promotion> {
    let mut sig = func.sig.clone();
    let mut promotions = Vec::new();
    for (param, uses) in collect_param_uses(func, effects) {
        let Some(promotion) = plan_param(func, param, uses) else {
            continue;
        };
        let candidate = promoted_signature(&sig, param, promotions.as_slice(), &promotion);
        if args_fit_registers(&candidate, target) {
            sig = candidate;
            promotions.push(promotion);
        }
    }
    promotions
}

/// Applies `next` to `sig`, which already reflects `done` (all for lower parameters).
fn promoted_signature(
    sig: &Signature,
    param: usize,
    done: &[Promotion],
    next: &Promotion,
) -> Signature {
    let at = done
        .iter()
        .fold(param, |at, promotion| at + promotion.scalars.len() - 1);
    let mut out = sig.clone();
    out.params
        .splice(at..=at, next.scalars.iter().map(|scalar| scalar.ty));
    if !out.param_attrs.is_empty() {
        out.param_attrs
            .splice(at..=at, next.scalars.iter().map(|_| ParamAttrs::PLAIN));
    }
    out
}

/// Finds every use of each plain pointer parameter, in parameter order.
fn collect_param_uses(func: &Function, effects: &Effects) -> Vec<(usize, ParamUses)> {
    let mut tracked: FxHashMap<ValueId, (usize, i128)> = FxHashMap::default();
    let mut uses: Vec<(usize, ParamUses)> = Vec::new();
    for (idx, &param) in func.params.iter().enumerate() {
        if is_plain_pointer(&func.sig, idx) {
            tracked.insert(param, (uses.len(), 0));
            uses.push((idx, ParamUses::default()));
        }
    }
    loop {
        let known = tracked.len();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if let Some((base, step)) = constant_address(func, &inst)
                    && !tracked.contains_key(&inst.result)
                    && let Some(&(slot, offset)) = tracked.get(&base)
                {
                    tracked.insert(inst.result, (slot, offset + step));
                    uses[slot].1.addresses.push(iid);
                }
            }
        }
        if tracked.len() == known {
            break;
        }
    }

    let written_at_entry = blocks_after_writes(func, effects);
    for bi in 0..func.blocks.len() {
        let mut unwritten = !written_at_entry[bi];
        let mut guaranteed = bi == 0;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let derives = constant_address(func, &inst).is_some();
            for_each_inst_value_use(func, &inst, |value| {
                let Some(&(slot, offset)) = tracked.get(&value) else {
                    return;
                };
                if derives {
                    return;
                }
                let entry = &mut uses[slot].1;
                match simple_load(func, &inst, offset) {
                    Some((offset, ty, align)) => entry.loads.push(LoadUse {
                        inst: iid,
                        offset,
                        ty,
                        align,
                        guaranteed,
                        unwritten,
                        cold: func.blocks[bi].cold,
                    }),
                    None => entry.rejected = true,
                }
            });
            let effect = classify_inst_effect(func, &inst, Some(effects));
            unwritten &= !may_write_param_memory(func, &inst, effect);
            guaranteed &= matches!(
                effect,
                EffectKind::Pure
                    | EffectKind::ReadOnly
                    | EffectKind::WriteOnly
                    | EffectKind::ReadWrite
            );
        }
    }
    uses
}

/// Returns `(base, byte_offset)` when `inst` moves a pointer by a constant.
fn constant_address(func: &Function, inst: &Inst) -> Option<(ValueId, i128)> {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::PtrOffset => {
            let (bits, width) = const_int_of(func, ValueId::new(*ops.get(1)?))?;
            Some((ValueId::new(ops[0]), sign_extend_bits(bits, width)))
        }
        Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
            Some((ValueId::new(*ops.first()?), 0))
        }
        _ => None,
    }
}

/// Returns `(offset, type, align)` when `inst` is an ordinary load of a scalar that fits
/// one argument register.
fn simple_load(func: &Function, inst: &Inst, offset: i128) -> Option<(u32, TypeId, u32)> {
    if inst.op != Opcode::Load || inst.flags != InstFlags::NONE {
        return None;
    }
    let ty = func.value_type(inst.result)?;
    let is_register_scalar = matches!(
        ty,
        TypeId::I1
            | TypeId::I8
            | TypeId::I16
            | TypeId::I32
            | TypeId::I64
            | TypeId::PTR
            | TypeId::F32
            | TypeId::F64
    );
    let align = *func.inst_raw_operands(inst).get(1)?;
    (is_register_scalar && align.is_power_of_two()).then_some((
        u32::try_from(offset).ok()?,
        ty,
        align,
    ))
}

/// Returns `true` when `inst` may write memory that a pointer parameter can point to. The
/// function's own stack slots do not exist yet when it is called, so they never qualify.
fn may_write_param_memory(func: &Function, inst: &Inst, effect: EffectKind) -> bool {
    match inst.op {
        Opcode::LifetimeStart | Opcode::LifetimeEnd => false,
        Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
            if matches!(effect, EffectKind::WriteOnly | EffectKind::ReadWrite) =>
        {
            func.inst_raw_operands(inst)
                .first()
                .is_none_or(|&dst| ptr_base_slot(func, ValueId::new(dst)).is_none())
        }
        _ => !matches!(effect, EffectKind::Pure | EffectKind::ReadOnly),
    }
}

/// Marks each block that some path enters after a possible write to parameter memory.
fn blocks_after_writes(func: &Function, effects: &Effects) -> Vec<bool> {
    let mut after_write = vec![false; func.blocks.len()];
    let mut worklist: Vec<BlockId> = (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter(|&bb| {
            func.block_insts(bb).any(|iid| {
                let inst = func.insts[iid.index()];
                may_write_param_memory(
                    func,
                    &inst,
                    classify_inst_effect(func, &inst, Some(effects)),
                )
            })
        })
        .collect();
    while let Some(bb) = worklist.pop() {
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        for succ in func.terminator_succs(&func.insts[last.index()]) {
            if !std::mem::replace(&mut after_write[succ.index()], true) {
                worklist.push(succ);
            }
        }
    }
    after_write
}

/// Decides whether parameter `param` can be passed by value.
///
/// Each load must see the bytes the caller would load just before the call: either nothing
/// was written before it, or the parameter is `NO_ALIAS`, so that memory reached through it
/// (and never written through it, as every use is a load) cannot change during the call.
/// Each scalar must also be loadable at the call: some load of it always runs, or the
/// parameter is known to be dereferenceable that far.
fn plan_param(func: &Function, param: usize, uses: ParamUses) -> Option<Promotion> {
    let entry_is_cold = func.blocks[0].cold;
    if uses.rejected
        || uses.loads.is_empty()
        || (!entry_is_cold && uses.loads.iter().all(|load| load.cold))
    {
        return None;
    }
    let no_alias = func
        .value_meta(func.params[param])?
        .flags
        .contains(ValueFlags::NO_ALIAS);
    if !no_alias && uses.loads.iter().any(|load| !load.unwritten) {
        return None;
    }

    let mut keys: Vec<(u32, TypeId)> = uses
        .loads
        .iter()
        .map(|load| (load.offset, load.ty))
        .collect();
    keys.sort_unstable_by_key(|&(offset, ty)| (offset, ty.raw()));
    keys.dedup();
    if keys.len() > MAX_SCALARS
        || keys
            .iter()
            .filter_map(|&(_, ty)| ty.byte_size(8))
            .sum::<u32>()
            > MAX_BYTES
    {
        return None;
    }
    let scalars = keys
        .iter()
        .map(|&key| plan_scalar(func, param, key, &uses.loads))
        .collect::<Option<Vec<_>>>()?;
    let loads = uses
        .loads
        .iter()
        .map(|load| {
            let index = keys
                .iter()
                .position(|&key| key == (load.offset, load.ty))
                .unwrap();
            (load.inst, index)
        })
        .collect();
    Some(Promotion {
        param,
        scalars,
        loads,
        addresses: uses.addresses,
    })
}

/// Plans the scalar that replaces all loads of `ty` at `offset`.
///
/// Facts about the loaded value are kept only when all of those loads agree on them. A load
/// at the function entry is no proof on its own: loop invariant code motion hoists loads that
/// only hold their fact behind a check, such as the payload of one enum variant.
fn plan_scalar(
    func: &Function,
    param: usize,
    (offset, ty): (u32, TypeId),
    loads: &[LoadUse],
) -> Option<Scalar> {
    let same = || {
        loads
            .iter()
            .filter(move |load| (load.offset, load.ty) == (offset, ty))
    };
    let mut scalar = Scalar {
        offset,
        ty,
        align: 0,
        flags: ValueFlags::NONE,
        range: None,
    };
    for load in same().filter(|load| load.guaranteed) {
        scalar.align = scalar.align.max(load.align);
    }
    if scalar.align != 0 {
        let results: Vec<ValueId> = same()
            .map(|load| func.insts[load.inst.index()].result)
            .collect();
        for flag in [ValueFlags::NON_NULL, ValueFlags::NO_UNDEF] {
            let holds = |&value: &ValueId| {
                func.value_meta(value)
                    .is_some_and(|meta| meta.flags.contains(flag))
            };
            if results.iter().all(holds) {
                scalar.flags = scalar.flags.union(flag);
            }
        }
        let range = func.value_range(results[0]);
        if results
            .iter()
            .all(|&value| func.value_range(value) == range)
        {
            scalar.range = range;
        }
    }
    if scalar.align == 0 {
        let (bytes, align) = func.param_dereferenceable(param as u32)?;
        if offset.checked_add(ty.byte_size(8)?)? > bytes {
            return None;
        }
        let at_offset = if offset == 0 {
            align
        } else {
            align.min(1 << offset.trailing_zeros())
        };
        scalar.align = same().map(|load| load.align).fold(at_offset, u32::min);
    }
    Some(scalar)
}

/// Replaces the promoted parameters of `func` and drops the loads they make redundant. The
/// first scalar of each parameter takes over the parameter's [`ValueId`].
fn rewrite_callee(func: &mut Function, promotions: &[Promotion]) {
    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead: Vec<InstId> = Vec::new();
    let mut promoted_values: FxHashMap<usize, Vec<ValueId>> = FxHashMap::default();
    for promotion in promotions {
        let first = func.params[promotion.param];
        let values: Vec<ValueId> = promotion
            .scalars
            .iter()
            .enumerate()
            .map(|(i, scalar)| {
                let flags = scalar.flags.union(ValueFlags::IS_PARAM);
                if i == 0 {
                    func.values[first.index()].ty = scalar.ty;
                    func.values[first.index()].flags = flags;
                    first
                } else {
                    func.alloc_value(0, scalar.ty, flags)
                }
            })
            .collect();
        for &(load, index) in &promotion.loads {
            replacements.insert(func.insts[load.index()].result, values[index]);
            dead.push(load);
        }
        dead.extend_from_slice(&promotion.addresses);
        promoted_values.insert(promotion.param, values);
    }
    batch_unlink_insts_clean(func, &dead);
    batch_replace_uses(func, &replacements);

    let old_params = std::mem::take(&mut func.params);
    let old_attrs = std::mem::take(&mut func.sig.param_attrs);
    let old_deref = std::mem::take(&mut func.param_deref);
    let mut attrs = Vec::new();
    for (old_idx, param) in old_params.into_iter().enumerate() {
        match promoted_values.remove(&old_idx) {
            Some(values) => {
                attrs.extend(values.iter().map(|_| ParamAttrs::PLAIN));
                func.params.extend(values);
            }
            None => {
                let new_idx = func.params.len() as u32;
                attrs.push(old_attrs.get(old_idx).copied().unwrap_or_default());
                func.params.push(param);
                func.param_deref.extend(
                    old_deref
                        .iter()
                        .filter(|entry| entry.0 as usize == old_idx)
                        .map(|&(_, bytes, align)| (new_idx, bytes, align)),
                );
            }
        }
    }
    func.sig.param_attrs = attrs;
    func.sig.canonicalize_attrs();
    func.sig.params.clear();
    for idx in 0..func.params.len() {
        let meta = &mut func.values[func.params[idx].index()];
        meta.def = idx as u32;
        func.sig.params.push(meta.ty);
    }
    for promotion in promotions {
        let mut at = promotions
            .iter()
            .take_while(|other| other.param < promotion.param)
            .fold(promotion.param, |at, other| at + other.scalars.len() - 1);
        for scalar in &promotion.scalars {
            if let Some(range) = scalar.range {
                func.set_value_range(func.params[at], range);
            }
            at += 1;
        }
    }
}

/// Loads the promoted scalars right before the call `site` and passes them instead.
fn rewrite_site(func: &mut Function, site: InstId, promotions: &[Promotion]) {
    let call = func.insts[site.index()];
    let ops = func.inst_raw_operands(&call).to_vec();
    let args_start = ops.len() - call_arg_slice(func, &call).len();
    let mut new_ops = ops[..args_start].to_vec();
    for (idx, &arg) in ops[args_start..].iter().enumerate() {
        match promotions.iter().find(|promotion| promotion.param == idx) {
            Some(promotion) => {
                for scalar in &promotion.scalars {
                    new_ops.push(load_before(func, site, ValueId::new(arg), scalar).raw());
                }
            }
            None => new_ops.push(arg),
        }
    }
    let (ops_start, ops_len) = func.push_operands(&new_ops);
    let call = &mut func.insts[site.index()];
    call.ops_start = ops_start;
    call.ops_len = ops_len;
}

fn load_before(func: &mut Function, before: InstId, base: ValueId, scalar: &Scalar) -> ValueId {
    let address = if scalar.offset == 0 {
        base
    } else {
        let offset = insert_const_int_before(func, before, TypeId::I64, u128::from(scalar.offset));
        insert_value_before(
            func,
            before,
            Opcode::PtrOffset,
            TypeId::PTR,
            ValueFlags::NONE,
            &[base.raw(), offset.raw()],
        )
    };
    insert_value_before(
        func,
        before,
        Opcode::Load,
        scalar.ty,
        ValueFlags::NONE,
        &[address.raw(), scalar.align],
    )
}

fn insert_value_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    flags: ValueFlags,
    ops: &[u32],
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(ops);
    let result = func.alloc_value(func.insts.len() as u32, ty, flags);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    result
}

#[cfg(test)]
#[path = "arg_promotion_tests.rs"]
mod tests;
