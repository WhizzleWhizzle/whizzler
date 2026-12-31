//! Runs membership tests of small constant sets natively against plain C comparisons.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::fmt::Write as _;

use wz_ir::{
    FunctionBuilder, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter,
    ModuleBuilder, Opcode, TypeId, ValueId,
};
use wz_target::{CallingConv, TargetSpec};

const SETS: [&[u64]; 9] = [
    &[12, 13, 14, 15, 16, 18],
    &[0, 1, 2, 9],
    &[3, 40, 41, 42],
    &[97, 98, 122],
    &[5, 97, 98],
    &[1, 3, 5],
    &[7, 8, 9],
    &[60, 61, 63],
    &[31, 33, 34],
];

/// Undoes the multiplication by three of the computed values.
const THIRD: u64 = 0xaaaa_aaaa_aaaa_aaab;

fn any_equal(b: &mut FunctionBuilder<'_>, x: ValueId, ty: TypeId, set: &[u64]) -> ValueId {
    let mut any = None;
    for &value in set {
        let value = b.const_int(ty, u128::from(value));
        let same = b.icmp(ICmpPred::Eq, x, value);
        any = Some(match any {
            Some(any) => b.binop(Opcode::Or, InstFlags::NONE, any, same),
            None => same,
        });
    }
    any.unwrap()
}

/// The guarded table lookup that switches over small values become.
fn table_bit(b: &mut FunctionBuilder<'_>, x: ValueId, ty: TypeId, set: &[u64]) -> ValueId {
    let table = set.iter().fold(0u64, |table, value| table | 1 << value);
    let bound = b.const_int(ty, u128::from(set.iter().max().unwrap() + 1));
    let zero = b.const_int(TypeId::I64, 0);
    let one = b.const_int(TypeId::I64, 1);
    let table = b.const_int(TypeId::I64, u128::from(table));
    let inside = b.icmp(ICmpPred::Ult, x, bound);
    let wide = if ty == TypeId::I64 { x } else { b.cast(Opcode::ZExt, x, TypeId::I64) };
    let amount = b.select(inside, wide, zero);
    let shifted = b.binop(Opcode::LShr, InstFlags::NONE, table, amount);
    let bit = b.binop(Opcode::And, InstFlags::NONE, shifted, one);
    let is_set = b.icmp(ICmpPred::Ne, bit, zero);
    b.binop(Opcode::And, InstFlags::NONE, inside, is_set)
}

#[test]
fn membership_matches_the_interpreter() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let mut functions = Vec::new();
    for ty in [TypeId::I8, TypeId::I32, TypeId::I64] {
        for set in SETS {
            for uses_table in [false, true] {
                for is_computed in [false, true] {
                    if uses_table && set.iter().any(|&value| value > 63) {
                        continue;
                    }
                    let name = format!("bit_set_{}", functions.len());
                    let returns = vec![TypeId::I64];
                    let fid =
                        mb.declare_function(&name, vec![ty], returns, CallingConv::Aapcs64);
                    let mut b = mb.build_function(fid);
                    let [entry, inside, outside] = std::array::from_fn(|_| b.create_block());
                    b.switch_to_block(entry);
                    let mut x = b.param(0);
                    if is_computed {
                        let three = b.const_int(ty, 3);
                        x = b.binop(Opcode::Mul, InstFlags::NONE, x, three);
                    }
                    let test = if uses_table { table_bit } else { any_equal };
                    let is_member = test(&mut b, x, ty, set);
                    b.branch(is_member, inside, outside);
                    for (block, result) in [(inside, 1), (outside, 2)] {
                        b.switch_to_block(block);
                        let result = b.const_int(TypeId::I64, result);
                        b.ret(&[result]);
                    }
                    b.finish();
                    functions.push((name, fid, ty, set));
                }
            }
        }
    }
    let module = mb.finish();
    wz_ir::verify_module(&module).unwrap();

    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut calls = String::new();
    let mut expected = String::new();
    for (name, fid, ty, set) in &functions {
        let bits = ty.int_bits().unwrap();
        writeln!(c, "extern uint64_t {name}(uint{bits}_t);").unwrap();
        let top = u64::MAX >> (64 - bits);
        let around = set.iter().flat_map(|&v| [v.saturating_sub(1), v, v + 1, v + 64, v + 256]);
        let edges = [0, 32, 64, 255, 1 << 32, (1 << 32) + 13, top - 1, top];
        for x in around.chain(edges).flat_map(|x| [x, x.wrapping_mul(THIRD)]) {
            let x = x & top;
            let args = [InterpValue::int(u128::from(x), bits)];
            let run = Interpreter::new(&module, InterpConfig::default()).run(*fid, &args).unwrap();
            let InterpStatus::Returned(values) = run.status else {
                panic!("{name} did not return");
            };
            let [InterpValue::Int { bits: result, .. }] = values.as_slice() else {
                panic!("{name} returned {values:?}");
            };
            writeln!(expected, "{name} {x} {result}").unwrap();
            writeln!(
                calls,
                "printf(\"{name} {x} %llu\\n\", (unsigned long long){name}((uint{bits}_t){x}ull));"
            )
            .unwrap();
        }
    }
    writeln!(c, "int main(void) {{\n{calls}return 0;\n}}").unwrap();

    let dir = common::scratch_dir("bit-sets");
    let object = dir.join("bit_sets.o");
    std::fs::write(&object, common::object_bytes(&module).unwrap()).unwrap();
    let (code, out, err) = common::link_and_run(&dir, &[object], &c);
    assert_eq!(code, 0, "{err}");
    for (got, want) in out.lines().zip(expected.lines()) {
        assert_eq!(got, want);
    }
    assert_eq!(out.lines().count(), expected.lines().count());
    let _ = std::fs::remove_dir_all(&dir);
}
