//! Win64 JIT execution + disassembly parity tests for S16 x86-64 peepholes:
//! 1. `Store(ptr, IntToPtr(ConstInt(imm32)))` folds directly to `mov qword ptr [mem], imm32`.
//! 2. Unsigned sign-bit threshold compares (`x >u i64::MAX`, `x >=u 0x8000_0000_0000_0000`,
//!    `x <=u i64::MAX`, `x <u 0x8000_0000_0000_0000`, and 32-bit equivalents) fold to
//!    `test x, x; js/jns` without materializing a 64-bit `movabs` immediate.

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Opcode, TypeId, verify_module};
use wz_target::{OptLevel, TargetSpec};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
    fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
}

struct JitBuf {
    ptr: *mut u8,
}

impl JitBuf {
    fn new(code: &[u8]) -> Self {
        let len = code.len().max(4096);
        let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x40) };
        assert!(!ptr.is_null(), "VirtualAlloc failed");
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len()) };
        Self { ptr }
    }
}

impl Drop for JitBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = VirtualFree(self.ptr, 0, 0x8000);
        }
    }
}

fn compile_win64(module: &wz_ir::Module) -> Vec<u8> {
    let syms = [SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let out = compile_module(module, &ctx).expect("compile_module failed");
    assert_eq!(out.functions.len(), 1);
    out.functions[0].bytes.clone()
}

#[test]
fn inttoptr_const_store_folds_to_store_imm_with_win64_parity() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "store_dangling",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        fb.func_mut().meta.opt_level = OptLevel::Aggressive;
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let dst = fb.param(0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let dangling = fb.cast(Opcode::IntToPtr, c1, TypeId::PTR);
        let off8 = fb.const_int(TypeId::I64, 8);
        let dst8 = fb.ptr_offset(dst, off8);
        fb.store(dst8, dangling, 8);
        fb.ret(&[]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).unwrap();
    let code = compile_win64(&m);
    // `mov qword ptr [rcx+8], 1` encodes as `48 c7 41 08 01 00 00 00` (REX.W C7 /0).
    assert!(
        code.windows(2).any(|w| w == [0x48, 0xc7]),
        "expected REX.W mov qword [mem], imm32 in {code:02x?}"
    );
    let jit = JitBuf::new(&code);
    let f: extern "win64" fn(*mut u64) = unsafe { std::mem::transmute(jit.ptr) };
    let mut buf = [0xDEAD_BEEF_u64, 0xCAFE_BABE_u64];
    f(buf.as_mut_ptr());
    assert_eq!(buf, [0xDEAD_BEEF, 1]);
}

#[test]
fn unsigned_sign_bit_threshold_cmp_avoids_movabs_and_matches_win64_parity() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    type SignCase = (ICmpPred, u128, fn(u64) -> u64);
    let cases: &[SignCase] = &[
        (ICmpPred::Ugt, i64::MAX as u128, |x| u64::from(x > i64::MAX as u64)),
        (ICmpPred::Uge, (1u64 << 63) as u128, |x| u64::from(x >= (1u64 << 63))),
        (ICmpPred::Ule, i64::MAX as u128, |x| u64::from(x <= i64::MAX as u64)),
        (ICmpPred::Ult, (1u64 << 63) as u128, |x| u64::from(x < (1u64 << 63))),
    ];
    let inputs: &[u64] = &[
        0,
        1,
        42,
        (i64::MAX as u64) - 1,
        i64::MAX as u64,
        1u64 << 63,
        (1u64 << 63) + 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    for &(pred, rhs_c, expected) in cases {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sign_thresh",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            fb.func_mut().meta.opt_level = OptLevel::Aggressive;
            let entry = fb.create_block();
            let tbb = fb.create_block();
            let fbb = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let k = fb.const_int(TypeId::I64, rhs_c);
            let cond = fb.icmp(pred, x, k);
            fb.branch(cond, tbb, fbb);
            fb.switch_to_block(tbb);
            let one = fb.const_int(TypeId::I64, 1);
            fb.ret(&[one]);
            fb.switch_to_block(fbb);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.ret(&[zero]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let code = compile_win64(&m);
        // Must NOT emit 64-bit `movabs` (`48 b8..bf` or `49 b8..bf`) for `i64::MAX`/`i64::MIN`.
        assert!(
            !code.windows(2).any(|w| (w[0] == 0x48 || w[0] == 0x49) && (0xb8..=0xbf).contains(&w[1])),
            "unexpected movabs for pred={pred:?} rhs=0x{rhs_c:x}: {code:02x?}"
        );
        let jit = JitBuf::new(&code);
        let f: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(jit.ptr) };
        for &x in inputs {
            assert_eq!(f(x), expected(x), "pred={pred:?} x=0x{x:x}");
        }
    }
}
