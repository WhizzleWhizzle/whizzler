//! Register assignment against LLVM's, as read from what rustc's LLVM backend emits for the
//! same signatures (nightly-2026-11-13, LLVM 23.1).

use wz_arm64::abi::{ArgLoc, plan_args_for_os};
use wz_arm64::regs::{arm64_sve_env_for_function, env_for_function, px};
use wz_ir::{ParamAttrs, ParamKind, Signature, TypeId};
use wz_regalloc::{PreparedEnv, RegClass};
use wz_target::{CallingConv, Os, TargetSpec};

const PRESERVE_NONE: [u8; 24] = [
    20, 21, 22, 23, 24, 25, 26, 27, 28, 0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 9, 15,
];

fn plan(os: Os, cc: CallingConv, params: &[TypeId]) -> Vec<Vec<ArgLoc>> {
    let sig = Signature::new(params.to_vec(), vec![], cc);
    plan_args_for_os(os, &sig, params, params.len()).unwrap().args
}

fn x(n: u8) -> ArgLoc {
    ArgLoc::Reg(px(n))
}

fn slot(off: u32) -> ArgLoc {
    part(off, 8)
}

fn part(off: u32, size: u32) -> ArgLoc {
    ArgLoc::Stack { off, size }
}

#[test]
fn preserve_none_integers_follow_llvm() {
    for os in [Os::MacOs, Os::Linux, Os::Windows] {
        let regs = if os == Os::Windows { &PRESERVE_NONE[..23] } else { &PRESERVE_NONE[..] };
        let args = plan(os, CallingConv::PreserveNone, &[TypeId::I64; 26]);
        for (i, arg) in args.iter().enumerate() {
            let expected = match regs.get(i) {
                Some(&r) => x(r),
                None => slot(8 * (i - regs.len()) as u32),
            };
            assert_eq!(arg, &[expected], "{os:?} argument {i}");
        }
    }
}

#[test]
fn narrow_stack_arguments_leave_the_rest_of_their_slot_undefined() {
    let mut params = vec![TypeId::I64; 24];
    params.extend([TypeId::I8, TypeId::I1, TypeId::I32]);
    let expected = [part(0, 1), part(8, 1), part(16, 4)];
    for os in [Os::MacOs, Os::Linux] {
        let args = plan(os, CallingConv::PreserveNone, &params);
        assert_eq!(args[24..].concat(), expected, "{os:?}");
    }
    for os in [Os::Linux, Os::Windows] {
        let args = plan(os, CallingConv::C, &params[16..]);
        assert_eq!(args[8..].concat(), expected, "{os:?}");
    }
}

#[test]
fn preserve_none_narrow_integers_use_the_ordinary_registers() {
    let params = [
        TypeId::I8, TypeId::I64, TypeId::I1, TypeId::I16, TypeId::I32, TypeId::PTR, TypeId::I128,
    ];
    let mut crowded = vec![TypeId::I64; 13];
    crowded.push(TypeId::I8);
    crowded.extend([TypeId::I64; 3]);
    crowded.push(TypeId::I8);
    crowded.push(TypeId::I64);
    for os in [Os::MacOs, Os::Linux, Os::Windows] {
        let args = plan(os, CallingConv::PreserveNone, &params).concat();
        assert_eq!(args, [x(0), x(20), x(1), x(2), x(21), x(22), x(23), x(24)], "{os:?}");
        let args = plan(os, CallingConv::PreserveNone, &crowded).concat();
        assert_eq!(args[12..], [x(3), x(4), x(5), x(6), x(7), part(0, 1), x(10)], "{os:?}");
    }
}

#[test]
fn preserve_none_i128_is_two_integers() {
    let cc = CallingConv::PreserveNone;
    for os in [Os::MacOs, Os::Linux] {
        assert_eq!(plan(os, cc, &[TypeId::I64, TypeId::I128])[1], [x(21), x(22)]);

        let mut params = vec![TypeId::I64; 23];
        params.extend([TypeId::I128, TypeId::I64, TypeId::I128]);
        let args = plan(os, cc, &params);
        assert_eq!(args[23], [x(15), slot(0)], "{os:?}: straddles registers and stack");
        assert_eq!(args[24], [slot(8)]);
        assert_eq!(args[25], [slot(16), slot(24)]);

        let mut params = vec![TypeId::I64; 25];
        params.push(TypeId::I128);
        assert_eq!(plan(os, cc, &params)[25], [slot(16), slot(24)], "{os:?}: 16-byte aligned");
    }
}

#[test]
fn preserve_none_sret_is_an_ordinary_argument() {
    let params = [TypeId::PTR, TypeId::I64];
    let first = |cc| {
        let mut sig = Signature::new(params.to_vec(), vec![], cc);
        sig.param_attrs = vec![
            ParamAttrs { kind: ParamKind::SRet, ..Default::default() },
            ParamAttrs::default(),
        ];
        plan_args_for_os(Os::MacOs, &sig, &params, 2).unwrap().args.concat()
    };
    assert_eq!(first(CallingConv::PreserveNone), [x(20), x(21)]);
    assert_eq!(first(CallingConv::Tail), [x(8), x(0)]);
}

#[test]
fn darwin_does_not_align_i128_to_even_registers() {
    for cc in [CallingConv::C, CallingConv::Rust, CallingConv::Tail] {
        let params = [TypeId::I64, TypeId::I128, TypeId::I64];
        let darwin = plan(Os::MacOs, cc, &params).concat();
        assert_eq!(darwin, [x(0), x(1), x(2), x(3)], "{cc:?}");
        let linux = plan(Os::Linux, cc, &params).concat();
        assert_eq!(linux, [x(0), x(2), x(3), x(4)], "{cc:?}");
    }
}

#[test]
fn darwin_i128_that_does_not_fit_skips_the_last_register() {
    let mut params = vec![TypeId::I64; 7];
    params.extend([TypeId::I128, TypeId::I64]);
    let args = plan(Os::MacOs, CallingConv::C, &params);
    assert_eq!(args[7], [slot(0), slot(8)]);
    assert_eq!(args[8], [slot(16)]);
}

#[test]
fn tail_stack_arguments_are_refused() {
    let params = [TypeId::I64; 9];
    let sig = Signature::new(params.to_vec(), vec![], CallingConv::Tail);
    for os in [Os::MacOs, Os::Linux, Os::Windows] {
        let err = plan_args_for_os(os, &sig, &params, 9).unwrap_err();
        assert!(err.to_string().contains("unsupported"), "{err}");
        assert!(plan_args_for_os(os, &sig, &params[..8], 8).is_ok());
    }
}

#[test]
fn tail_structs_by_value_are_refused() {
    let mut sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Tail);
    sig.param_attrs = vec![
        ParamAttrs { kind: ParamKind::ByVal { size: 40, align: 8 }, ..Default::default() },
        ParamAttrs::default(),
    ];
    for os in [Os::MacOs, Os::Linux, Os::Windows] {
        let err = plan_args_for_os(os, &sig, &sig.params, 2).unwrap_err();
        assert!(err.to_string().contains("unsupported"), "{err}");
    }
}

/// `before`, one aggregate made of `block`, and `after`.
fn plan_block(os: Os, before: &[TypeId], block: &[TypeId], after: &[TypeId]) -> Vec<ArgLoc> {
    let params = [before, block, after].concat();
    let mut sig = Signature::new(params.clone(), vec![], CallingConv::C);
    sig.param_attrs = vec![ParamAttrs::default(); params.len()];
    for k in 0..block.len() {
        sig.param_attrs[before.len() + k] = ParamAttrs::block(k, block.len());
    }
    plan_args_for_os(os, &sig, &params, params.len()).unwrap().args.concat()
}

#[test]
fn a_struct_is_never_split_between_registers_and_stack() {
    let (word, double) = (TypeId::I64, TypeId::F64);
    let v = |n| ArgLoc::Reg(wz_arm64::regs::pv(n));
    for os in [Os::MacOs, Os::Linux, Os::Windows] {
        let args = plan_block(os, &[word; 6], &[word; 2], &[word]);
        assert_eq!(args[6..], [x(6), x(7), slot(0)], "{os:?}");
        let args = plan_block(os, &[word; 7], &[word; 2], &[word]);
        assert_eq!(args[7..], [slot(0), slot(8), slot(16)], "{os:?}");
        let args = plan_block(os, &[double; 7], &[double; 2], &[double, word]);
        assert_eq!(args[7..], [slot(0), slot(8), slot(16), x(0)], "{os:?}");
        let args = plan_block(os, &[double; 4], &[double; 4], &[double]);
        assert_eq!(args[4..], [v(4), v(5), v(6), v(7), slot(0)], "{os:?}");
    }
}

#[test]
fn struct_members_are_packed_on_the_stack() {
    let single = TypeId::F32;
    for os in [Os::MacOs, Os::Linux] {
        let args = plan_block(os, &[single; 7], &[single; 3], &[single]);
        let next = if os == Os::MacOs { 12 } else { 16 };
        assert_eq!(args[7..], [part(0, 4), part(4, 4), part(8, 4), part(next, 4)], "{os:?}");
        let args = plan_block(os, &[TypeId::I64; 7], &[TypeId::I64, TypeId::I32], &[]);
        assert_eq!(args[7..], [slot(0), part(8, 4)], "{os:?}");
    }
}

#[test]
fn x18_is_a_temporary_only_where_the_platform_leaves_it() {
    for (triple, free) in [
        ("aarch64-unknown-linux-gnu", true),
        ("aarch64-unknown-linux-musl", true),
        ("aarch64-linux-android", false),
        ("aarch64-apple-darwin", false),
        ("aarch64-pc-windows-msvc", false),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        assert_eq!(!target.reserves_x18(), free, "{triple}");
        for cc in [CallingConv::C, CallingConv::PreserveMost, CallingConv::PreserveAll, CallingConv::PreserveNone] {
            for build in [env_for_function, arm64_sve_env_for_function] {
                let env = build(target.os, cc, free);
                assert_eq!(env.allocatable(RegClass::Gpr64).contains(px(18)), free, "{triple} {cc:?}");
                assert_eq!(env.reserved.contains(px(18)), !free, "{triple} {cc:?}");
                PreparedEnv::new(env).unwrap();
            }
        }
    }
}
