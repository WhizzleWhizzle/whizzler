//! Regression test for GitHub issue #21: optimized `Option::is_some() == *bool`
//! comparison at `-O2` and `-O3` on x86-64.
//!
//! Before commit `525055f9`, `TypeId::I1` `Opcode::Not` emitted unmasked `not al`,
//! turning `0`/`1` into `0xFF`/`0xFE` and causing `assert_eq!(y.is_some(), *x)` to
//! panic with `left: false, right: false` at `-O2`/`-O3`.

use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
use wz_opt::OptPipeline;
use wz_target::{OptLevel, TargetSpec};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

fn build_issue_21_module(target: TargetSpec, via_not_is_none: bool) -> wz_ir::Module {
    let mut mb = ModuleBuilder::new(target);
    let panic_fn = mb.declare_extern(
        "assert_failed",
        wz_ir::Signature::new(vec![TypeId::I8, TypeId::I8], vec![], CallingConv::C),
    );
    let check_fn = mb.declare_function(
        "check_option_is_some",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::C,
    );
    let mut fb = mb.build_function(check_fn);
    let entry = fb.create_block();
    let ok_bb = fb.create_block();
    let fail_bb = fb.create_block();

    fb.switch_to_block(entry);
    let x_ptr = fb.param(0);
    let y_ptr = fb.param(1);
    let x_byte = fb.load(x_ptr, TypeId::I8, 1);
    let x_bool = fb.cast(Opcode::Trunc, x_byte, TypeId::I1);
    let y_raw = fb.load(y_ptr, TypeId::I64, 8);
    let zero = fb.const_int(TypeId::I64, 0);
    let is_some = if via_not_is_none {
        let is_none = fb.icmp(ICmpPred::Eq, y_raw, zero);
        fb.unop(Opcode::Not, InstFlags::NONE, is_none)
    } else {
        fb.icmp(ICmpPred::Ne, y_raw, zero)
    };
    let eq = fb.icmp(ICmpPred::Eq, is_some, x_bool);
    fb.branch(eq, ok_bb, fail_bb);

    fb.switch_to_block(ok_bb);
    let z = fb.const_int(TypeId::I32, 0);
    fb.ret(&[z]);

    fb.switch_to_block(fail_bb);
    let l8 = fb.cast(Opcode::ZExt, is_some, TypeId::I8);
    let r8 = fb.cast(Opcode::ZExt, x_bool, TypeId::I8);
    let _ = fb.call(panic_fn, &[l8, r8], TypeId::VOID, None, None);
    let one = fb.const_int(TypeId::I32, 1);
    fb.ret(&[one]);

    fb.finish();
    mb.finish()
}

#[test]
fn issue_21_option_is_some_bool_comparison_optimizes_and_lowers_cleanly_at_o2_o3() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    for level in [OptLevel::Default, OptLevel::Aggressive] {
        for via_not_is_none in [false, true] {
            let mut module = build_issue_21_module(target, via_not_is_none);
            verify_module(&module).expect("input IR valid");
            OptPipeline::for_level(level, target)
                .run_module(&mut module, None)
                .expect("wz-opt succeeds");
            verify_module(&module).expect("optimized IR valid");

            let num_funcs = module.func_index.len();
            let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
            let compiled = compile_module(
                &module,
                &ModuleCtx {
                    func_syms: &func_syms,
                    data_syms: &[],
                    extern_data: &[],
                    first_free_sym: num_funcs as u32,
                    pic: true,
                    emit_debug: false,
                    verify_regalloc: true,
                    patchable_min_prefix: 0,
                },
            )
            .expect("wz-x86_64 compilation succeeds");
            let cf = &compiled.functions[0];
            assert!(!cf.bytes.is_empty());
            // Ensure no unmasked 8-bit `not r/m8` (`F6 /2`, ModRM in `0xD0..=0xD7`)
            // was emitted for boolean `Not` on `I1` values.
            assert!(
                !cf.bytes
                    .windows(2)
                    .any(|w| w[0] == 0xF6 && (0xD0..=0xD7).contains(&w[1])),
                "unexpected unmasked 8-bit `not` in x86-64 bytes for level={level:?} via_not={via_not_is_none}: {:02X?}",
                cf.bytes
            );
        }
    }
}
