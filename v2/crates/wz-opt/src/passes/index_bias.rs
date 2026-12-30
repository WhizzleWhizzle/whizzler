//! Moves the constant part of an index out of the scaled offset: `base + (i - 1) * 48` becomes
//! `(base + i * 48) - 48`, whose last step is a displacement the memory access carries for free.
//!
//! `v.last()`, `v.len -= 1; v[v.len]` and `a[i + 1]` next to `a[i + 2]` all index this way. The
//! rewrite also lets `v[len]` and `v[len - 1]` share one scaled address. Displacements stacked on
//! each other become one, so that fields of a nested struct are read from the outer pointer.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use super::util::{const_int_of, insert_const_int_before, value_use_counts};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Displacements every load and store width reaches with one instruction.
const DISPLACEMENTS: std::ops::RangeInclusive<i64> = -256..=4_080;

/// Constant steps followed back from one index, as in popping an element and then reading the last.
const MAX_BIASES: usize = 4;

pub(crate) struct IndexBiasPass;

impl FunctionPass for IndexBiasPass {
    fn name(&self) -> &'static str {
        "index-bias"
    }

    fn run(
        &self,
        func: &mut Function,
        _: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || cfg.target.target.arch != Arch::AArch64
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let split = split_biased_indices(func);
        Ok(if flatten_displacements(func) || split {
            PreservedAnalyses::CFG
        } else {
            PreservedAnalyses::ALL
        })
    }
}

/// `address = base + (index + bias) * scale`, where `scaled` computes the product and `biased` the
/// sum. Both are absent when the address has no bias to move.
#[derive(Clone, Copy)]
struct BiasedAddress {
    address: InstId,
    base: ValueId,
    index: ValueId,
    scale: u64,
    bias: i64,
    scaled: InstId,
    biased: Option<ValueId>,
}

fn split_biased_indices(func: &mut Function) -> bool {
    let addresses: Vec<BiasedAddress> = (0..func.blocks.len())
        .flat_map(|bb| func.block_insts(BlockId::from_usize(bb)).collect::<Vec<_>>())
        .filter_map(|iid| match_biased_address(func, iid))
        .collect();
    if addresses.iter().all(|a| a.biased.is_none()) {
        return false;
    }
    let mut sharing: FxHashMap<(ValueId, ValueId, u64), usize> = FxHashMap::default();
    let mut scaled_uses: FxHashMap<ValueId, u32> = FxHashMap::default();
    for a in &addresses {
        *sharing.entry((a.base, a.index, a.scale)).or_default() += 1;
        if let Some(biased) = a.biased {
            *scaled_uses.entry(biased).or_default() += 1;
        }
    }
    let uses = value_use_counts(func);
    let mut changed = false;
    for a in addresses {
        let Some(biased) = a.biased else { continue };
        let folds_into_access = a.scale.is_power_of_two() && a.scale <= 8;
        if folds_into_access
            && (sharing[&(a.base, a.index, a.scale)] < 2
                || uses[biased.index()] != scaled_uses[&biased])
        {
            continue;
        }
        move_bias_out(func, &a);
        changed = true;
    }
    changed
}

/// Takes `(base + 16) + 8` from `base` in one step. The memory accesses at either address then share
/// `base`, and no register holds the step between them.
fn flatten_displacements(func: &mut Function) -> bool {
    let addresses: Vec<InstId> = (0..func.blocks.len())
        .flat_map(|bb| func.block_insts(BlockId::from_usize(bb)).collect::<Vec<_>>())
        .collect();
    let mut changed = false;
    for address in addresses {
        let Some((base, displacement)) = match_stacked_displacement(func, address) else { continue };
        let displacement =
            insert_const_int_before(func, address, TypeId::I64, u128::from(displacement as u64));
        let ops_start = push_operands(func, [base, displacement]);
        func.insts[address.index()].ops_start = ops_start;
        changed = true;
    }
    changed
}

fn match_stacked_displacement(func: &Function, address: InstId) -> Option<(ValueId, i64)> {
    let (inner, outer_step) = match_displacement(func, address)?;
    let (mut base, mut total) = (inner, outer_step);
    for _ in 0..MAX_BIASES {
        let Some((next, step)) = pointer_definition(func, base).and_then(|def| match_displacement(func, def))
        else {
            break;
        };
        base = next;
        total = total.checked_add(step)?;
    }
    (base != inner && DISPLACEMENTS.contains(&total)).then_some((base, total))
}

fn match_displacement(func: &Function, address: InstId) -> Option<(ValueId, i64)> {
    let inst = func.insts[address.index()];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let &[base, by] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (by, 64) = const_int_of(func, ValueId::new(by))? else {
        return None;
    };
    Some((ValueId::new(base), by as u64 as i64))
}

fn pointer_definition(func: &Function, value: ValueId) -> Option<InstId> {
    let meta = func.value_meta(value)?;
    (!meta.flags.contains(ValueFlags::IS_PARAM)).then(|| InstId::new(meta.def))
}

fn match_biased_address(func: &Function, address: InstId) -> Option<BiasedAddress> {
    let inst = func.insts[address.index()];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let &[base, offset] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let scaled = defining_inst(func, ValueId::new(offset))?;
    let (operand, scale) = match_scale(func, scaled)?;
    let (index, bias) = peel_biases(func, operand)?;
    let biased = (index != operand).then_some(operand);
    let displacement = bias.checked_mul(i64::try_from(scale).ok()?)?;
    DISPLACEMENTS.contains(&displacement).then_some(BiasedAddress {
        address,
        base: ValueId::new(base),
        index,
        scale,
        bias,
        scaled,
        biased,
    })
}

fn defining_inst(func: &Function, value: ValueId) -> Option<InstId> {
    let meta = func.value_meta(value)?;
    (!meta.flags.contains(ValueFlags::IS_PARAM) && meta.ty == TypeId::I64)
        .then(|| InstId::new(meta.def))
}

fn match_scale(func: &Function, scaled: InstId) -> Option<(ValueId, u64)> {
    let inst = func.insts[scaled.index()];
    let &[value, by] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (by, _) = const_int_of(func, ValueId::new(by))?;
    let scale = match inst.op {
        Opcode::Mul => u64::try_from(by).ok()?,
        Opcode::Shl if by < 12 => 1 << by,
        _ => return None,
    };
    (scale > 1).then_some((ValueId::new(value), scale))
}

fn peel_biases(func: &Function, value: ValueId) -> Option<(ValueId, i64)> {
    let (mut index, mut total) = (value, 0i64);
    for _ in 0..MAX_BIASES {
        let Some((inner, bias)) = match_bias(func, index) else { break };
        index = inner;
        total = total.checked_add(bias)?;
    }
    Some((index, total))
}

fn match_bias(func: &Function, value: ValueId) -> Option<(ValueId, i64)> {
    let inst = func.insts[defining_inst(func, value)?.index()];
    if !matches!(inst.op, Opcode::Add | Opcode::Sub) {
        return None;
    }
    let &[index, by] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let index = ValueId::new(index);
    let (by, 64) = const_int_of(func, ValueId::new(by))? else {
        return None;
    };
    let by = by as u64 as i64;
    let bias = if inst.op == Opcode::Sub { by.checked_neg()? } else { by };
    (const_int_of(func, index).is_none()).then_some((index, bias))
}

fn move_bias_out(func: &mut Function, a: &BiasedAddress) {
    let scale = insert_const_int_before(func, a.scaled, TypeId::I64, u128::from(a.scale));
    let product = insert_before(func, a.scaled, Opcode::Mul, TypeId::I64, [a.index, scale]);
    let unbiased = insert_before(func, a.address, Opcode::PtrOffset, TypeId::PTR, [a.base, product]);
    let displacement = a.bias.wrapping_mul(a.scale as i64) as u64;
    let displacement =
        insert_const_int_before(func, a.address, TypeId::I64, u128::from(displacement));
    let ops_start = push_operands(func, [unbiased, displacement]);
    let address = &mut func.insts[a.address.index()];
    address.ops_start = ops_start;
    address.flags = InstFlags::NONE;
}

fn push_operands(func: &mut Function, operands: [ValueId; 2]) -> u32 {
    let start = func.operand_pool.len() as u32;
    func.operand_pool.extend(operands.map(ValueId::raw));
    start
}

fn insert_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    operands: [ValueId; 2],
) -> ValueId {
    let ops_start = push_operands(func, operands);
    let result = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    func.insert_inst_before(
        before,
        Inst { op, flags: InstFlags::NONE, aux: 0, ops_len: 2, ops_start, result },
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        CallingConv, FuncId, FunctionBuilder, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, verify_module,
    };
    use wz_target::TargetSpec;

    /// `sum(base, index)` over loads at `base + (index + bias) * scale` for every bias.
    fn sample(scale: u128, biases: &[i64], escape: bool) -> (Module, FuncId) {
        build(|b, base, index| {
            let mut sum = b.const_int(TypeId::I64, 0);
            for &bias in biases {
                let by = b.const_int(TypeId::I64, u128::from(bias.unsigned_abs()));
                let op = if bias < 0 { Opcode::Sub } else { Opcode::Add };
                let biased = b.binop(op, InstFlags::NONE, index, by);
                let value = load_scaled(b, base, biased, scale);
                sum = b.add(sum, value);
                if escape {
                    sum = b.add(sum, biased);
                }
            }
            sum
        })
    }

    fn load_scaled(b: &mut FunctionBuilder<'_>, base: ValueId, index: ValueId, scale: u128) -> ValueId {
        let by = b.const_int(TypeId::I64, scale);
        let offset = b.binop(Opcode::Mul, InstFlags::NONE, index, by);
        let address = b.ptr_offset(base, offset);
        b.load(address, TypeId::I64, 8)
    }

    fn build(body: impl Fn(&mut FunctionBuilder<'_>, ValueId, ValueId) -> ValueId) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function(
            "sum",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let mut b = mb.build_function(id);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let (base, index) = (b.param(0), b.param(1));
        let out = body(&mut b, base, index);
        b.ret(&[out]);
        b.finish();
        (mb.finish(), id)
    }

    fn optimize_for(m: &mut Module, id: FuncId, target: &str) -> bool {
        verify_module(m).unwrap();
        let target = TargetSpec::parse(target).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let func = m.defined_func_mut(id).unwrap();
        let preserved = IndexBiasPass
            .run(func, None, &cfg, &mut FunctionAnalysisCache::default())
            .unwrap();
        verify_module(m).unwrap();
        preserved != PreservedAnalyses::ALL
    }

    fn optimize(m: &mut Module, id: FuncId) -> bool {
        optimize_for(m, id, "aarch64-apple-darwin")
    }

    fn run(m: &Module, id: FuncId, index: i64) -> u64 {
        let words: Vec<u8> = (0..96u64).flat_map(|word| (word * word + 7).to_le_bytes()).collect();
        let mut vm = Interpreter::new(m, InterpConfig::default());
        let p = vm.memory_mut().alloc_external(&words, 8, false);
        let args = [InterpValue::Ptr(p), InterpValue::i64(index)];
        let InterpStatus::Returned(values) = vm.run(id, &args).unwrap().status else {
            panic!("load did not return");
        };
        values[0].as_u64().unwrap()
    }

    fn displacements(m: &Module, id: FuncId) -> Vec<i64> {
        let func = m.defined_func(id).unwrap();
        func.block_insts(BlockId::new(0))
            .filter(|iid| func.insts[iid.index()].op == Opcode::PtrOffset)
            .filter_map(|iid| {
                let by = func.inst_raw_operands(&func.insts[iid.index()])[1];
                const_int_of(func, ValueId::new(by)).map(|(by, _)| by as u64 as i64)
            })
            .collect()
    }

    #[test]
    fn the_constant_part_of_a_wide_index_becomes_a_displacement() {
        for (biases, expected) in [(&[-1][..], &[-48][..]), (&[2, -3], &[96, -144])] {
            let (m, id) = sample(48, biases, false);
            let mut opt = m.clone();
            assert!(optimize(&mut opt, id));
            assert_eq!(displacements(&opt, id), expected);
            for index in 3..12 {
                assert_eq!(run(&opt, id, index), run(&m, id, index));
            }
        }
    }

    #[test]
    fn consecutive_steps_of_an_index_add_up() {
        let (m, id) = build(|b, base, index| {
            let one = b.const_int(TypeId::I64, 1);
            let popped = b.sub(index, one);
            let below = b.sub(popped, one);
            load_scaled(b, base, below, 24)
        });
        let mut opt = m.clone();
        assert!(optimize(&mut opt, id));
        assert_eq!(displacements(&opt, id), [-48]);
        for index in 2..12 {
            assert_eq!(run(&opt, id, index), run(&m, id, index));
        }
    }

    #[test]
    fn an_index_an_access_can_scale_moves_only_when_accesses_share_it() {
        let (mut alone, id) = sample(8, &[1], false);
        assert!(!optimize(&mut alone, id));
        let (mut kept_index, id) = sample(8, &[1, 2], true);
        assert!(!optimize(&mut kept_index, id));
        let (m, id) = sample(8, &[1, 2], false);
        let mut shared = m.clone();
        assert!(optimize(&mut shared, id));
        assert_eq!(displacements(&shared, id), [8, 16]);
        assert_eq!(run(&shared, id, 5), run(&m, id, 5));
    }

    #[test]
    fn far_displacements_narrow_indices_and_other_targets_stay() {
        for bias in [-6, 86] {
            let (mut m, id) = sample(48, &[bias], false);
            assert!(!optimize(&mut m, id));
        }
        let (mut narrow, id) = build(|b, base, index| {
            let index = b.cast(Opcode::Trunc, index, TypeId::I32);
            let one = b.const_int(TypeId::I32, 1);
            let biased = b.sub(index, one);
            let biased = b.cast(Opcode::ZExt, biased, TypeId::I64);
            load_scaled(b, base, biased, 48)
        });
        assert!(!optimize(&mut narrow, id));
        let (mut m, id) = sample(48, &[-1], false);
        assert!(!optimize_for(&mut m, id, "x86_64-unknown-linux-gnu"));
    }

    /// Displacements from the first parameter that the two loads use after the pass.
    fn load_displacements(steps: [&str; 2]) -> Vec<Option<i64>> {
        let source = format!(
            "target = \"aarch64-apple-darwin\"
func @fields(%p: ptr, %i: i64) -> [i64, i64] {{
bb0:
  %a: i64 = const.i64 {}
  %b: i64 = {}
  %q: ptr = ptr_offset %p, %a
  %x: i64 = load %q, align 8
  %r: ptr = ptr_offset %q, %b
  %y: i64 = load %r, align 8
  ret %x, %y
}}",
            steps[0], steps[1]
        );
        let mut module = wz_ir::parse_module(&source).unwrap();
        let id = FuncId::new(0);
        flatten_displacements(module.defined_func_mut(id).unwrap());
        verify_module(&module).unwrap();
        let func = module.defined_func(id).unwrap();
        func.block_insts(BlockId::new(0))
            .filter(|iid| func.insts[iid.index()].op == Opcode::Load)
            .map(|iid| {
                let address = ValueId::new(func.inst_raw_operands(&func.insts[iid.index()])[0]);
                let (base, step) = match_displacement(func, pointer_definition(func, address)?)?;
                (base == func.params[0]).then_some(step)
            })
            .collect()
    }

    #[test]
    fn stacked_displacements_become_one() {
        assert_eq!(load_displacements(["16", "const.i64 8"]), [Some(16), Some(24)]);
        assert_eq!(load_displacements(["48", "const.i64 -56"]), [Some(48), Some(-8)]);
    }

    #[test]
    fn displacements_no_access_reaches_stay_stacked() {
        assert_eq!(load_displacements(["4000", "const.i64 800"]), [Some(4000), None]);
        assert_eq!(load_displacements(["16", "const.i64 -400"]), [Some(16), None]);
        assert_eq!(load_displacements(["16", "add.wrap %i, %a"]), [Some(16), None]);
    }
}
