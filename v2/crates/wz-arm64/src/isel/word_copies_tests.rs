use wz_ir::{FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Module, Opcode, Signature, TypeId, ValueId, verify_module};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use crate::ModuleCtx;
use crate::enc::{A64Inst, LogicOp, Size, SymRef};
use crate::isel::{Lowered, ModuleInfo, lower_function_with_opt};
use crate::vcode::MKind;

fn lower(
    returns: Vec<TypeId>,
    opt_level: OptLevel,
    body: impl FnOnce(&mut FunctionBuilder<'_>, &[ValueId], wz_ir::FuncId),
) -> Lowered {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let params = vec![TypeId::PTR, TypeId::I32];
    let sig = Signature::new(params.clone(), returns.clone(), CallingConv::Aapcs64);
    let fid = m.define_function("reader", sig, Some(FunctionMeta::new(target.features)));
    let next_sig = Signature::new(params, returns, CallingConv::Aapcs64);
    let next = m.define_function("next", next_sig, Some(FunctionMeta::new(target.features)));
    {
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let ps = f.params.clone();
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        body(&mut fb, &ps, next);
    }
    {
        let f = m.defined_func_mut(next).unwrap();
        let bb = f.create_block();
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        fb.unreachable();
    }
    verify_module(&m).expect("test IR must verify");
    let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&m, &ctx);
    lower_function_with_opt(&mi, &m.functions[0], opt_level).expect("lower")
}

fn word_moves(lowered: &Lowered) -> usize {
    let is_word_move = |kind: &MKind| {
        matches!(
            kind,
            MKind::Real(A64Inst::LogicalShifted { op: LogicOp::Orr, size: Size::W, rn, .. })
                if rn.is_zr()
        )
    };
    lowered.vcode.insts.iter().filter(|vi| is_word_move(&vi.kind)).count()
}

fn byte_at(fb: &mut FunctionBuilder<'_>, word: ValueId, shift: u128) -> ValueId {
    let shift = fb.const_int(TypeId::I32, shift);
    let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, word, shift);
    let mask = fb.const_int(TypeId::I32, 0xff);
    fb.binop(Opcode::And, InstFlags::NONE, shifted, mask)
}

#[test]
fn fields_of_an_argument_read_it_directly() {
    let lowered = lower(vec![TypeId::I32], OptLevel::Default, |fb, ps, _| {
        let low = byte_at(fb, ps[1], 7);
        let high = byte_at(fb, ps[1], 16);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, low, high);
        fb.ret(&[sum]);
    });
    assert_eq!(word_moves(&lowered), 0);
}

#[test]
fn a_word_compare_and_a_word_store_read_the_argument_directly() {
    let lowered = lower(vec![TypeId::I1], OptLevel::Default, |fb, ps, _| {
        fb.store(ps[0], ps[1], 4);
        let limit = fb.const_int(TypeId::I32, 77);
        let is_low = fb.icmp(ICmpPred::Ult, ps[1], limit);
        fb.ret(&[is_low]);
    });
    assert_eq!(word_moves(&lowered), 0);
}

#[test]
fn a_word_handed_on_to_a_call_keeps_its_unspecified_half() {
    let lowered = lower(vec![TypeId::I32], OptLevel::Default, |fb, ps, next| {
        let field = byte_at(fb, ps[1], 16);
        fb.store(ps[0], field, 4);
        let result = fb.call(next, &[ps[0], ps[1]], TypeId::I32, None, None).unwrap();
        fb.ret(&[result]);
    });
    assert_eq!(word_moves(&lowered), 1, "only the result of the call is cleared");
}

#[test]
fn widening_an_argument_still_clears_its_upper_half() {
    let lowered = lower(vec![TypeId::I64], OptLevel::Default, |fb, ps, _| {
        let field = byte_at(fb, ps[1], 16);
        fb.store(ps[0], field, 4);
        let wide = fb.cast(Opcode::ZExt, ps[1], TypeId::I64);
        fb.ret(&[wide]);
    });
    assert_eq!(word_moves(&lowered), 1);
}

#[test]
fn arithmetic_on_a_widened_argument_still_clears_its_upper_half() {
    let lowered = lower(vec![TypeId::I64], OptLevel::Default, |fb, ps, _| {
        let wide = fb.cast(Opcode::ZExt, ps[1], TypeId::I64);
        let factor = fb.const_int(TypeId::I64, 12345);
        let product = fb.binop(Opcode::Mul, InstFlags::NONE, wide, factor);
        fb.ret(&[product]);
    });
    assert_eq!(word_moves(&lowered), 1);
}

#[test]
fn an_argument_merged_with_another_word_is_cleared_first() {
    let lowered = lower(vec![TypeId::I64], OptLevel::Default, |fb, ps, _| {
        let entry = wz_ir::BlockId::new(0);
        let other = fb.create_block();
        let merge = fb.create_block();
        let zero = fb.const_int(TypeId::I32, 0);
        let is_zero = fb.icmp(ICmpPred::Eq, ps[1], zero);
        fb.branch(is_zero, other, merge);
        fb.switch_to_block(other);
        let loaded = fb.load(ps[0], TypeId::I32, 4);
        fb.jump(merge);
        fb.switch_to_block(merge);
        let (_, word) = fb.phi(TypeId::I32, &[(entry, ps[1]), (other, loaded)]);
        let wide = fb.cast(Opcode::ZExt, word, TypeId::I64);
        fb.ret(&[wide]);
    });
    assert_eq!(word_moves(&lowered), 1);
}

#[test]
fn unoptimised_code_keeps_the_copy() {
    let lowered = lower(vec![TypeId::I32], OptLevel::None, |fb, ps, _| {
        let field = byte_at(fb, ps[1], 16);
        fb.ret(&[field]);
    });
    assert!(word_moves(&lowered) >= 1);
}
