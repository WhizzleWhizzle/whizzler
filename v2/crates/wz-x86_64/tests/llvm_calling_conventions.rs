//! Register assignment against LLVM's, as read from what rustc's LLVM backend emits for the
//! same signatures (nightly-2026-11-13, LLVM 23.1).

use wz_ir::{
    InstFlags, Module, ModuleBuilder, ParamAttrs, ParamKind, Signature, TypeId, verify_module,
};
use wz_target::{CallingConv, TargetSpec, X86_64Features};
use wz_x86_64::abi::{AbiError, ArgLoc, CallAbiLayout, plan_call_abi, plan_func_abi};
use wz_x86_64::enc::regs::Gpr::{self, *};
use wz_x86_64::regs::{call_clobbers, preg_gpr, preg_xmm};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

const PRESERVE_NONE: [Gpr; 12] = [R12, R13, R14, R15, Rdi, Rsi, Rdx, Rcx, R8, R9, R11, Rax];
const TAIL: [Gpr; 6] = [Rdi, Rsi, Rdx, Rcx, R8, R9];
const SYSV_TRIPLES: [&str; 2] = ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"];
const TRIPLES: [&str; 3] = [SYSV_TRIPLES[0], SYSV_TRIPLES[1], "x86_64-pc-windows-msvc"];

fn plan(triple: &str, cc: CallingConv, params: &[TypeId]) -> Result<CallAbiLayout, AbiError> {
    let target = TargetSpec::parse(triple).unwrap();
    let sig = Signature::new(params.to_vec(), vec![], cc);
    let call = plan_call_abi(&target, &sig, params, None, X86_64Features::baseline());
    match (&call, plan_func_abi(&target, &sig)) {
        (Ok(call), Ok(func)) => {
            assert_eq!(call.args, func.params);
            assert_eq!(call.callee_pop_bytes, func.callee_pop_bytes);
        }
        (Err(_), Err(_)) => {}
        (call, func) => panic!("caller {call:?} and callee {func:?} disagree"),
    }
    call
}

fn locs(layout: &CallAbiLayout) -> Vec<ArgLoc> {
    layout.args.iter().flat_map(|a| a.locs.clone()).collect()
}

fn regs(gprs: &[Gpr]) -> Vec<ArgLoc> {
    gprs.iter().map(|&g| ArgLoc::Reg(preg_gpr(g))).collect()
}

#[test]
fn preserve_none_integers_follow_llvm() {
    let cc = CallingConv::PreserveNone;
    for triple in TRIPLES {
        let layout = plan(triple, cc, &[TypeId::I64; 12]).unwrap();
        assert_eq!(locs(&layout), regs(&PRESERVE_NONE), "{triple}");
        assert_eq!(layout.callee_pop_bytes, 0);

        let layout = plan(triple, cc, &[TypeId::I64, TypeId::I128, TypeId::I8]).unwrap();
        let mut expected = regs(&PRESERVE_NONE[..3]);
        expected.extend(regs(&[Rdi]));
        assert_eq!(locs(&layout), expected, "{triple}");
    }
}

#[test]
fn preserve_none_narrow_integers_use_the_ordinary_registers() {
    let cc = CallingConv::PreserveNone;
    let params = [
        TypeId::I8, TypeId::I64, TypeId::I1, TypeId::I16, TypeId::I32, TypeId::PTR, TypeId::I128,
    ];
    let mut crowded = vec![TypeId::I64; 7];
    crowded.extend([TypeId::I8; 4]);
    for triple in TRIPLES {
        let layout = plan(triple, cc, &params).unwrap();
        assert_eq!(locs(&layout), regs(&[Rdi, R12, Rsi, Rdx, R13, R14, R15, Rcx]), "{triple}");

        let layout = plan(triple, cc, &crowded).unwrap();
        let mut expected = regs(&PRESERVE_NONE[..10]);
        expected.push(ArgLoc::Stack(0));
        assert_eq!(locs(&layout), expected, "{triple}");
    }
}

#[test]
fn preserve_none_integers_overflow_to_the_stack() {
    let cc = CallingConv::PreserveNone;
    for triple in TRIPLES {
        let mut params = vec![TypeId::I64; 13];
        params.extend([TypeId::I128, TypeId::I8]);
        let mut expected = regs(&PRESERVE_NONE);
        expected.extend([0, 16, 24, 32].map(ArgLoc::Stack));
        assert_eq!(locs(&plan(triple, cc, &params).unwrap()), expected, "{triple}");

        let mut straddling = vec![TypeId::I64; 11];
        straddling.extend([TypeId::I128, TypeId::I64]);
        let mut expected = regs(&PRESERVE_NONE);
        expected.extend([0, 8].map(ArgLoc::Stack));
        assert_eq!(locs(&plan(triple, cc, &straddling).unwrap()), expected, "{triple}");
    }
}

#[test]
fn variadic_signatures_are_refused() {
    for cc in [CallingConv::PreserveNone, CallingConv::Tail] {
        for triple in TRIPLES {
            let mut sig = Signature::new(vec![TypeId::I64], vec![], cc);
            sig.variadic = true;
            let err = plan_func_abi(&TargetSpec::parse(triple).unwrap(), &sig).unwrap_err();
            assert!(err.to_string().contains("unsupported"), "{err}");
        }
    }
}

#[test]
fn preserve_none_calls_clobber_all_but_the_frame() {
    let clobbers = call_clobbers(CallingConv::PreserveNone, X86_64Features::baseline());
    for g in Gpr::ALL {
        assert_eq!(clobbers.contains(preg_gpr(g)), !matches!(g, Rsp | Rbp), "{g}");
    }
    assert!((0..16).all(|n| clobbers.contains(preg_xmm(n))));
}

#[test]
fn preserve_none_floats_overflow_to_a_stack_the_caller_cleans() {
    let layout = plan(SYSV_TRIPLES[0], CallingConv::PreserveNone, &[TypeId::F64; 10]).unwrap();
    let mut expected: Vec<ArgLoc> = (0..8).map(|n| ArgLoc::Reg(preg_xmm(n))).collect();
    expected.extend([ArgLoc::Stack(0), ArgLoc::Stack(8)]);
    assert_eq!(locs(&layout), expected);
    assert_eq!(layout.callee_pop_bytes, 0);
}

#[test]
fn tail_has_six_registers_and_a_callee_that_pops() {
    for triple in SYSV_TRIPLES {
        for (count, pop) in [(0, 8), (6, 8), (7, 8), (8, 24), (9, 24), (10, 40)] {
            let layout = plan(triple, CallingConv::Tail, &vec![TypeId::I64; count]).unwrap();
            let mut expected = regs(&TAIL[..count.min(6)]);
            expected.extend((0..count.saturating_sub(6)).map(|i| ArgLoc::Stack(8 * i as i32)));
            assert_eq!(locs(&layout), expected, "{triple} {count}");
            assert_eq!(layout.callee_pop_bytes, pop, "{triple} {count}");
            assert!(layout.outgoing_arg_bytes >= pop);
        }
    }
}

/// Callees of over-aligned arguments pop what LLVM's do, not the more that its callers expect.
#[test]
fn tail_callees_pop_their_arguments_and_the_return_address_padding() {
    let mut params = vec![TypeId::I64; 5];
    params.push(TypeId::I128);
    let layout = plan(SYSV_TRIPLES[0], CallingConv::Tail, &params).unwrap();
    assert_eq!(layout.callee_pop_bytes, 24);
    params.extend([TypeId::I64; 2]);
    let layout = plan(SYSV_TRIPLES[0], CallingConv::Tail, &params).unwrap();
    assert_eq!(layout.callee_pop_bytes, 24);
}

#[test]
fn tail_on_windows_is_positional_and_pops_the_shadow_space() {
    for (count, pop) in [(0, 40), (4, 40), (5, 40), (6, 56), (7, 56)] {
        let layout = plan(TRIPLES[2], CallingConv::Tail, &vec![TypeId::I64; count]).unwrap();
        let mut expected = regs(&[Rcx, Rdx, R8, R9][..count.min(4)]);
        expected.extend((4..count).map(|i| ArgLoc::Stack(8 * i as i32)));
        assert_eq!(locs(&layout), expected, "{count}");
        assert_eq!(layout.callee_pop_bytes, pop, "{count}");
    }
    let params = [TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I128, TypeId::I8, TypeId::F32];
    let layout = plan(TRIPLES[2], CallingConv::Tail, &params).unwrap();
    let mut expected = regs(&[Rcx, Rdx, R8, R9]);
    expected.extend([32, 40, 48].map(ArgLoc::Stack));
    assert_eq!(locs(&layout), expected);
    assert_eq!(layout.callee_pop_bytes, 56);
}

fn compile(module: &Module) -> Result<CompiledModule, String> {
    verify_module(module).unwrap();
    let func_syms: Vec<SymRef> = (0..module.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(module, &ctx).map_err(|e| e.to_string())
}

/// `caller(..)` in `caller_cc`, which calls or `become`s `callee` in `cc` with `count` integers.
fn forwarding(caller_cc: CallingConv, cc: CallingConv, count: usize, jump: bool) -> Result<Vec<u8>, String> {
    forwarding_on(SYSV_TRIPLES[0], caller_cc, cc, count, jump)
}

fn forwarding_on(triple: &str, caller_cc: CallingConv, cc: CallingConv, count: usize, jump: bool) -> Result<Vec<u8>, String> {
    let mut mb = ModuleBuilder::new(TargetSpec::parse(triple).unwrap());
    let params = vec![TypeId::I64; count];
    let returns = vec![TypeId::I64];
    let callee = mb.declare_extern("callee", Signature::new(params.clone(), returns.clone(), cc));
    let caller = mb.declare_function("caller", params, returns, caller_cc);
    {
        let mut fb = mb.build_function(caller);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let args: Vec<_> = (0..count as u32).map(|i| fb.param(i as _)).collect();
        if jump {
            fb.tail_call(callee, &args, None);
        } else {
            let r = fb.call(callee, &args, TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
        }
        fb.finish();
    }
    let mut module = mb.finish();
    for inst in module.functions[0].insts.iter_mut().filter(|i| i.op == wz_ir::Opcode::TailCall) {
        inst.flags = inst.flags.union(InstFlags::MUST_TAIL);
    }
    Ok(compile(&module)?.functions.swap_remove(0).bytes)
}

fn contains(code: &[u8], bytes: &[u8]) -> bool {
    code.windows(bytes.len()).any(|w| w == bytes)
}

#[test]
fn preserve_most_functions_save_rax_unless_they_return_in_it() {
    let push_rax = Some(&0x50);
    let code = forwarding(CallingConv::PreserveMost, CallingConv::C, 1, false).unwrap();
    assert_ne!(code.first(), push_rax, "{code:x?}");

    let mut mb = ModuleBuilder::new(TargetSpec::parse(SYSV_TRIPLES[0]).unwrap());
    let helper = mb.declare_extern("helper", Signature::new(vec![], vec![], CallingConv::C));
    let f = mb.declare_function("f", vec![], vec![], CallingConv::PreserveMost);
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.call(helper, &[], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }
    let code = compile(&mb.finish()).unwrap().functions.swap_remove(0).bytes;
    assert_eq!(code.first(), push_rax);
    assert!(code.ends_with(&[0x58, 0xC3]), "pop rax; ret: {code:x?}");
}

#[test]
fn tail_functions_pop_and_their_callers_take_it_back() {
    let code = forwarding(CallingConv::C, CallingConv::Tail, 2, false).unwrap();
    assert!(contains(&code, &[0x48, 0x83, 0xEC, 0x08]), "sub rsp, 8: {code:x?}");
    assert_eq!(code.last(), Some(&0xC3));

    let code = forwarding(CallingConv::Tail, CallingConv::C, 2, false).unwrap();
    assert!(code.ends_with(&[0xC2, 0x08, 0x00]), "ret 8: {code:x?}");
}

fn ends_in_jump(code: &[u8]) -> bool {
    code.len() >= 5 && code[code.len() - 5] == 0xE9
}

#[test]
fn matching_conventions_stay_jumps() {
    for triple in TRIPLES {
        for (cc, count) in [(CallingConv::Tail, 4), (CallingConv::Tail, 10), (CallingConv::PreserveNone, 10)] {
            let code = forwarding_on(triple, cc, cc, count, true).unwrap();
            assert!(ends_in_jump(&code), "{triple} {cc}: {code:x?}");
        }
    }
    let code = forwarding(CallingConv::Tail, CallingConv::Tail, 10, true).unwrap();
    assert!(!contains(&code, &[0x89]), "arguments that stay in place need no stores: {code:x?}");
}

#[test]
fn late_preserve_none_arguments_travel_through_other_registers() {
    let (cc, mov_r10_r11) = (CallingConv::PreserveNone, [0x4D, 0x89, 0xDA]);
    for triple in TRIPLES {
        let code = forwarding_on(triple, cc, CallingConv::PreserveNone, 11, false).unwrap();
        assert!(code.starts_with(&mov_r10_r11), "{triple}: {code:x?}");
        let code = forwarding_on(triple, cc, CallingConv::PreserveNone, 12, false).unwrap();
        assert!(code.starts_with(&[0x4D, 0x89, 0xDA, 0x48, 0x89, 0xC3]), "{triple}: {code:x?}");
        let before_call = [0x4D, 0x89, 0xD3, 0x48, 0x89, 0xD8, 0xE8];
        assert!(contains(&code, &before_call), "mov r11, r10; mov rax, rbx; call: {triple}: {code:x?}");
        for count in [11, 12, 13] {
            forwarding_on(triple, cc, cc, count, true).unwrap();
        }
    }
}

/// LLVM runs out of registers for this one.
#[test]
fn an_indirect_jump_leaves_every_preserve_none_register_to_arguments() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse(SYSV_TRIPLES[0]).unwrap());
    let sig = Signature::new(vec![TypeId::I64; 12], vec![], CallingConv::PreserveNone);
    let callee = mb.declare_extern("callee", sig.clone());
    let f = mb.declare_function("f", sig.params.clone(), vec![], CallingConv::PreserveNone);
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let args = fb.params().to_vec();
        let target = fb.addr_of_func(callee);
        fb.indirect_tail_call(target, sig, &args, None);
        fb.finish();
    }
    let code = compile(&mb.finish()).unwrap().functions.swap_remove(0).bytes;
    // mov r11, r10; mov r10, rax; mov rax, rbx; jmp r10
    let end = [0x4D, 0x89, 0xD3, 0x49, 0x89, 0xC2, 0x48, 0x89, 0xD8, 0x41, 0xFF, 0xE2];
    assert!(code.ends_with(&end), "{code:x?}");
}

/// `f(a, b)` in `cc`, which tail calls `callee` in `cc` with `(a, b)`, swapped if asked to.
fn cold_jump(cc: CallingConv, swap: bool, must_tail: bool) -> Result<Vec<u8>, String> {
    let mut mb = ModuleBuilder::new(TargetSpec::parse(SYSV_TRIPLES[0]).unwrap());
    let sig = Signature::new(vec![TypeId::I64; 2], vec![], cc);
    let callee = mb.declare_extern("callee", sig.clone());
    let f = mb.declare_function("f", sig.params, sig.returns, cc);
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (a, b) = (fb.param(0), fb.param(1));
        fb.tail_call(callee, &if swap { [b, a] } else { [a, b] }, None);
        fb.finish();
    }
    let mut module = mb.finish();
    if must_tail {
        for inst in module.functions[0].insts.iter_mut().filter(|i| i.op == wz_ir::Opcode::TailCall) {
            inst.flags = inst.flags.union(InstFlags::MUST_TAIL);
        }
    }
    Ok(compile(&module)?.functions.swap_remove(0).bytes)
}

#[test]
fn a_jump_is_not_taken_when_the_epilogue_would_undo_its_arguments() {
    for cc in [CallingConv::Cold, CallingConv::PreserveMost, CallingConv::PreserveAll] {
        assert!(ends_in_jump(&cold_jump(cc, false, true).unwrap()), "{cc}");
        assert_eq!(cold_jump(cc, true, false).unwrap().last(), Some(&0xC3), "{cc}");
        let err = cold_jump(cc, true, true).unwrap_err();
        assert!(err.contains("unsupported"), "{cc}: {err}");
    }
}

/// Calls `callee` in `cc` with a struct of `size` bytes aligned to `align` by value.
fn passes_aligned(cc: CallingConv, size: u32, align: u32) -> Vec<u8> {
    let mut mb = ModuleBuilder::new(TargetSpec::parse(SYSV_TRIPLES[0]).unwrap());
    let mut sig = Signature::new(vec![TypeId::PTR], vec![], cc);
    sig.param_attrs = vec![ParamAttrs { kind: ParamKind::ByVal { size, align }, ..Default::default() }];
    let callee = mb.declare_extern("callee", sig);
    let f = mb.declare_function("f", vec![TypeId::PTR], vec![], CallingConv::C);
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        fb.call(callee, &[p], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }
    compile(&mb.finish()).unwrap().functions.swap_remove(0).bytes
}

#[test]
fn callers_align_the_stack_for_over_aligned_structs() {
    for cc in [CallingConv::C, CallingConv::Tail] {
        for align in [32u32, 64] {
            let code = passes_aligned(cc, align, align);
            let and_rsp = [0x48, 0x83, 0xE4, align.wrapping_neg() as u8];
            assert!(contains(&code, &and_rsp), "and rsp, -{align}: {cc}: {code:x?}");
        }
        assert!(!contains(&passes_aligned(cc, 32, 16), &[0x48, 0x83, 0xE4]), "{cc}");
    }
}

#[test]
fn become_across_different_pops_is_refused() {
    let err = forwarding(CallingConv::C, CallingConv::Tail, 2, true).unwrap_err();
    assert!(err.contains("unsupported"), "{err}");
}
