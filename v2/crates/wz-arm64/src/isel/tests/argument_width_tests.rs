//! Accesses near a shared pointer, and word arguments that need no extension.

use super::*;

fn load_displacements_below_a_shared_pointer(below: i64) -> Vec<i64> {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = wz_ir::ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "fields_of_the_last_element",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let back = fb.const_int(TypeId::I64, u128::from(below.wrapping_neg() as u64));
        let last = fb.ptr_offset(fb.param(0), back);
        let eight = fb.const_int(TypeId::I64, 8);
        let second = fb.ptr_offset(last, eight);
        let a = fb.load(last, TypeId::I64, 8);
        let b = fb.load(second, TypeId::I64, 8);
        let out = fb.add(a, b);
        fb.ret(&[out]);
        fb.finish();
    }
    let (lowered, _) = compile_and_lower(&mb.finish());
    let mut offsets: Vec<i64> = lowered
        .vcode
        .insts
        .iter()
        .filter_map(|vi| match vi.kind {
            MKind::Mem { load: true, off, .. } => Some(off),
            _ => None,
        })
        .collect();
    offsets.sort_unstable();
    offsets
}

#[test]
fn a_shared_pointer_a_short_way_down_folds_into_every_access() {
    assert_eq!(load_displacements_below_a_shared_pointer(48), [-48, -40]);
    assert_eq!(load_displacements_below_a_shared_pointer(256), [-256, -248]);
    assert_ne!(load_displacements_below_a_shared_pointer(512), [-512, -504]);
}

/// Counts `mov wD, wS` in `f(x: i32) -> i64`, whose body `build` returns the result.
fn word_moves(build: impl Fn(&mut FunctionBuilder<'_>, ValueId) -> ValueId) -> usize {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = wz_ir::ModuleBuilder::new(target);
    let returns = vec![TypeId::I64];
    let fid = mb.declare_function("fields", vec![TypeId::I32], returns, CallingConv::Aapcs64);
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let x = fb.param(0);
    let result = build(&mut fb, x);
    fb.ret(&[result]);
    fb.finish();
    let (lowered, _) = compile_and_lower(&mb.finish());
    let insts = lowered.vcode.insts.iter();
    insts
        .filter(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalShifted { size: Size::W, rn: Gpr::ZR, .. })
            )
        })
        .count()
}

fn word_shift(fb: &mut FunctionBuilder<'_>, op: Opcode, x: ValueId, amount: u128) -> ValueId {
    let amount = fb.const_int(TypeId::I32, amount);
    fb.binop(op, wz_ir::InstFlags::NONE, x, amount)
}

#[test]
fn fields_of_a_word_parameter_need_no_extension() {
    let moves = word_moves(|fb, x| {
        let mask = fb.const_int(TypeId::I32, 0xff);
        let middle = word_shift(fb, Opcode::LShr, x, 16);
        let middle = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, middle, mask);
        let top = word_shift(fb, Opcode::AShr, x, 24);
        let both = fb.binop(Opcode::Xor, wz_ir::InstFlags::NONE, middle, top);
        fb.cast(Opcode::ZExt, both, TypeId::I64)
    });
    assert_eq!(moves, 0);
}

#[test]
fn widening_a_word_parameter_extends_it() {
    let moves = word_moves(|fb, x| {
        let top = word_shift(fb, Opcode::LShr, x, 24);
        let top = fb.cast(Opcode::ZExt, top, TypeId::I64);
        let wide = fb.cast(Opcode::ZExt, x, TypeId::I64);
        fb.add(top, wide)
    });
    assert!(moves > 0);
}
