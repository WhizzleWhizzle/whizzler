//! Runs branches on "boolean equals one bit of a word" natively against the IR interpreter.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::fmt::Write as _;

use wz_ir::{
    FunctionBuilder, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter,
    ModuleBuilder, Opcode, TypeId, ValueId,
};
use wz_target::{CallingConv, TargetSpec};

/// Ways to read one bit of `word` as an `i1`.
#[derive(Clone, Copy)]
enum Read {
    ShiftThenMask(ICmpPred),
    MaskEqualsMask(ICmpPred),
    Sign(ICmpPred),
    ShiftThenTrunc(Opcode),
    ByteOfWord(ICmpPred),
}

const READS: [Read; 11] = [
    Read::ShiftThenMask(ICmpPred::Ne),
    Read::ShiftThenMask(ICmpPred::Eq),
    Read::MaskEqualsMask(ICmpPred::Ne),
    Read::MaskEqualsMask(ICmpPred::Eq),
    Read::Sign(ICmpPred::Slt),
    Read::Sign(ICmpPred::Sge),
    Read::ShiftThenTrunc(Opcode::LShr),
    Read::ShiftThenTrunc(Opcode::AShr),
    Read::ByteOfWord(ICmpPred::Ne),
    Read::ByteOfWord(ICmpPred::Eq),
    Read::ByteOfWord(ICmpPred::Slt),
];

const OUTERS: [Option<ICmpPred>; 3] = [Some(ICmpPred::Ne), Some(ICmpPred::Eq), None];

fn read_bit(fb: &mut FunctionBuilder<'_>, read: Read, word: ValueId, ty: TypeId, bit: u128) -> ValueId {
    let [amount, one, mask, zero] = [bit, 1, 1 << bit, 0].map(|value| fb.const_int(ty, value));
    match read {
        Read::ShiftThenMask(pred) => {
            let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, word, amount);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, shifted, one);
            fb.icmp(pred, masked, zero)
        }
        Read::MaskEqualsMask(pred) => {
            let masked = fb.binop(Opcode::And, InstFlags::NONE, word, mask);
            fb.icmp(pred, masked, mask)
        }
        Read::Sign(pred) => fb.icmp(pred, word, zero),
        Read::ShiftThenTrunc(shift) => {
            let shifted = fb.binop(shift, InstFlags::NONE, word, amount);
            fb.cast(Opcode::Trunc, shifted, TypeId::I1)
        }
        Read::ByteOfWord(pred) => {
            let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, word, amount);
            let byte = fb.cast(Opcode::Trunc, shifted, TypeId::I8);
            let zero = fb.const_int(TypeId::I8, 0);
            if pred == ICmpPred::Slt {
                return fb.icmp(pred, byte, zero);
            }
            let four = fb.const_int(TypeId::I8, 4);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, byte, four);
            fb.icmp(pred, masked, zero)
        }
    }
}

#[test]
fn branches_and_values_match_the_interpreter() {
    check_against_interpreter("bool-bit", &[TypeId::I32, TypeId::I64], false);
}

#[test]
fn bits_of_narrow_and_computed_words_match_the_interpreter() {
    let types = [TypeId::I8, TypeId::I16, TypeId::I32, TypeId::I64];
    check_against_interpreter("bool-bit-computed", &types, true);
}

/// Runs every read of every tested bit. With `is_computed` the word is the result of arithmetic
/// that can leave garbage above a narrow type, and the boolean is a truncated word.
fn check_against_interpreter(scratch: &str, types: &[TypeId], is_computed: bool) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let mut functions = Vec::new();
    for &ty in types {
        let top = u128::from(ty.int_bits().unwrap()) - 1;
        for bit in [0, (top / 2).min(15), top] {
            for read in READS {
                if top < 31 && matches!(read, Read::ByteOfWord(_)) {
                    continue;
                }
                for outer in OUTERS {
                    for returns_value in [false, true] {
                        let name = format!("bool_bit_{}", functions.len());
                        let params = vec![TypeId::I64, TypeId::I64, ty];
                        let fid =
                            mb.declare_function(&name, params, vec![TypeId::I64], CallingConv::Aapcs64);
                        let mut fb = mb.build_function(fid);
                        let [entry, taken, other] = std::array::from_fn(|_| fb.create_block());
                        let (x, y, mut word) = (fb.param(0), fb.param(1), fb.param(2));
                        fb.switch_to_block(entry);
                        let less = if is_computed {
                            let five = fb.const_int(ty, 5);
                            let scaled = fb.binop(Opcode::Mul, InstFlags::NONE, word, five);
                            word = fb.binop(Opcode::Sub, InstFlags::NONE, scaled, five);
                            fb.cast(Opcode::Trunc, x, TypeId::I1)
                        } else {
                            fb.icmp(ICmpPred::Slt, x, y)
                        };
                        let tested = read_bit(&mut fb, read, word, ty, bit);
                        if returns_value {
                            let less = fb.cast(Opcode::ZExt, less, TypeId::I64);
                            let tested = fb.cast(Opcode::ZExt, tested, TypeId::I64);
                            let three = fb.const_int(TypeId::I64, 3);
                            let scaled = fb.binop(Opcode::Mul, InstFlags::NONE, tested, three);
                            let sum = fb.binop(Opcode::Add, InstFlags::NONE, scaled, less);
                            fb.ret(&[sum]);
                            fb.switch_to_block(taken);
                            fb.ret(&[sum]);
                            fb.switch_to_block(other);
                            fb.ret(&[sum]);
                        } else {
                            let decision = match outer {
                                Some(pred) => fb.icmp(pred, less, tested),
                                None => fb.binop(Opcode::Xor, InstFlags::NONE, tested, less),
                            };
                            fb.branch(decision, taken, other);
                            for (block, result) in [(taken, 1), (other, 2)] {
                                fb.switch_to_block(block);
                                let result = fb.const_int(TypeId::I64, result);
                                fb.ret(&[result]);
                            }
                        }
                        fb.finish();
                        functions.push((name, fid, ty));
                    }
                }
            }
        }
    }
    let mut module = mb.finish();
    for &(_, fid, _) in &functions {
        module.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    }
    wz_ir::verify_module(&module).unwrap();

    let words = [0, 1, 0x8000, 0x7fff, 1 << 31, 1 << 63, 0x0002_0000, 0x0040_0000, u64::MAX, !0x8000];
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut calls = String::new();
    let mut expected = String::new();
    for (name, fid, ty) in &functions {
        let bits = ty.int_bits().unwrap();
        writeln!(c, "extern uint64_t {name}(int64_t, int64_t, uint{bits}_t);").unwrap();
        for (x, y) in [(1u64, 2u64), (2, 1)] {
            for word in words {
                let args = [
                    InterpValue::int(u128::from(x), 64),
                    InterpValue::int(u128::from(y), 64),
                    InterpValue::int(u128::from(word), bits),
                ];
                let run = Interpreter::new(&module, InterpConfig::default()).run(*fid, &args).unwrap();
                let InterpStatus::Returned(values) = run.status else {
                    panic!("{name} did not return");
                };
                let [InterpValue::Int { bits: result, .. }] = values.as_slice() else {
                    panic!("{name} returned {values:?}");
                };
                writeln!(expected, "{name} {result}").unwrap();
                writeln!(
                    calls,
                    "printf(\"{name} %llu\\n\", (unsigned long long){name}({x}, {y}, (uint{bits}_t){word}ull));"
                )
                .unwrap();
            }
        }
    }
    writeln!(c, "int main(void) {{\n{calls}return 0;\n}}").unwrap();

    let dir = common::scratch_dir(scratch);
    let object = dir.join("bool_bit.o");
    let bytes = common::object_bytes(&module).unwrap();
    let is_eor_lsr_15 = |code: &[u8]| {
        let word = u32::from_le_bytes([code[0], code[1], code[2], code[3]]);
        word & 0xffe0_fc00 == 0x4a40_3c00
    };
    assert!(bytes.chunks_exact(4).filter(|code| is_eor_lsr_15(code)).count() >= 12);
    std::fs::write(&object, bytes).unwrap();
    let (code, out, err) = common::link_and_run(&dir, &[object], &c);
    assert_eq!(code, 0, "{err}");
    for (got, want) in out.lines().zip(expected.lines()) {
        assert_eq!(got, want);
    }
    assert_eq!(out.lines().count(), expected.lines().count());
    let _ = std::fs::remove_dir_all(&dir);
}
