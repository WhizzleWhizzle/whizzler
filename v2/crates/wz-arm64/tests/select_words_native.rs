//! Runs selections between two halves of a word natively: the half that is not wanted must not
//! show up above the selected value once it is widened.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
use wz_target::{CallingConv, TargetSpec};

const CHECKS: &str = r"
#include <stdint.h>
uint64_t pick_8(uint64_t, uint64_t);
uint64_t pick_16(uint64_t, uint64_t);
uint64_t pick_32(uint64_t, uint64_t);
int main(void) {
    uint64_t pair = 0x8123456789abcdefull;
    if (pick_8(0, pair) != 0xef || pick_8(1, pair) != 0x67) return 1;
    if (pick_16(0, pair) != 0xcdef || pick_16(1, pair) != 0x4567) return 2;
    if (pick_32(0, pair) != 0x89abcdef || pick_32(1, pair) != 0x81234567) return 3;
    return 0;
}
";

#[test]
fn a_widened_selection_of_a_truncated_word_has_a_clear_upper_half() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    for ty in [TypeId::I8, TypeId::I16, TypeId::I32] {
        let name = format!("pick_{}", ty.int_bits().unwrap());
        let params = vec![TypeId::I64, TypeId::I64];
        let id = mb.declare_function(&name, params, vec![TypeId::I64], CallingConv::Aapcs64);
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let [zero, half] = [0, 32].map(|value| fb.const_int(TypeId::I64, value));
        let (index, pair) = (fb.param(0), fb.param(1));
        let is_first = fb.icmp(ICmpPred::Eq, index, zero);
        let first = fb.cast(Opcode::Trunc, pair, ty);
        let second = fb.binop(Opcode::LShr, InstFlags::NONE, pair, half);
        let second = fb.cast(Opcode::Trunc, second, ty);
        let picked = fb.select(is_first, first, second);
        let widened = fb.cast(Opcode::ZExt, picked, TypeId::I64);
        fb.ret(&[widened]);
        fb.finish();
    }
    let dir = common::scratch_dir("select-words");
    let object = dir.join("pick.o");
    std::fs::write(&object, common::object_bytes(&mb.finish()).unwrap()).unwrap();
    let (code, stdout, stderr) = common::link_and_run(&dir, &[object], CHECKS);
    assert_eq!(code, 0, "{stdout}{stderr}");
}
