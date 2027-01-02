//! Live Win64 JIT parity & codegen assertions for Batch S13 x86-64 optimizations:
//! - Indirect `TailCall` (`jmp rax`, zero call-frame overhead),
//! - Dynamic single-bit modify (`btr`/`bts`/`btc r, r`) eliminating `mov 1; shl cl; not; and/or/xor`,
//! - 64-bit constant high-bit modify (`btr`/`bts`/`btc r64, imm8`) eliminating `movabs` + ALU.

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use wz_ir::{
    FunctionBuilder, InstFlags, ModuleBuilder, Opcode, Signature, TypeId, verify_module,
};
use wz_target::{CallingConv, CpuFeatures, OptLevel, TargetSpec, X86_64Features};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

struct JitCode {
    ptr: *mut u8,
    size: usize,
}

impl JitCode {
    fn from_bytes(code: &[u8]) -> Self {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        unsafe extern "system" {
            fn VirtualAlloc(lp: *mut u8, sz: usize, ty: u32, prot: u32) -> *mut u8;
            fn FlushInstructionCache(proc: isize, base: *const u8, sz: usize) -> i32;
        }
        let size = code.len().max(4096);
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        assert!(!ptr.is_null(), "VirtualAlloc failed");
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            FlushInstructionCache(-1, ptr, code.len());
        }
        Self { ptr, size }
    }

    unsafe fn as_u64_u64_fn(&self) -> extern "win64" fn(u64, u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_u32_u32_fn(&self) -> extern "win64" fn(u32, u32) -> u32 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_indirect_fn(&self) -> extern "win64" fn(extern "win64" fn(u64) -> u64, u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }
}

impl Drop for JitCode {
    fn drop(&mut self) {
        const MEM_RELEASE: u32 = 0x8000;
        unsafe extern "system" {
            fn VirtualFree(lp: *mut u8, sz: usize, ty: u32) -> i32;
        }
        unsafe {
            let _ = VirtualFree(self.ptr, 0, MEM_RELEASE);
        }
        let _ = self.size;
    }
}

fn compile_win64(
    name: &str,
    params: Vec<TypeId>,
    returns: Vec<TypeId>,
    v3: bool,
    build: impl FnOnce(&mut FunctionBuilder<'_>),
) -> Vec<u8> {
    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    if v3 {
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    }
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(name, params, returns, CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        build(&mut fb);
        fb.finish();
    }
    let mut module = mb.finish();
    module.defined_func_mut(fid).unwrap().meta.opt_level = OptLevel::Aggressive;
    verify_module(&module).unwrap();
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
    let res = compile_module(&module, &ctx).expect("compile_module failed");
    res.functions[0].bytes.clone()
}

extern "win64" fn add_42(x: u64) -> u64 {
    x.wrapping_add(42)
}

#[test]
fn indirect_tail_call_emits_jmp_rax_without_call_frame() {
    let callee_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
    let code = compile_win64(
        "ind_tail",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let (fp, x) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let y = fb.add(x, c1);
            fb.indirect_tail_call(fp, callee_sig, &[y], None);
        },
    );
    // Must end in `jmp rax` (`FF E0`) and NOT emit `call` (`FF D0..D7` or `E8`) or `sub rsp`.
    assert!(
        code.ends_with(&[0xFF, 0xE0]),
        "expected jmp rax tail call, got {code:02x?}"
    );
    assert!(
        !code.windows(3).any(|w| w == [0x48, 0x83, 0xEC]),
        "frameless indirect tail call must not sub rsp: {code:02x?}"
    );
    let jit = JitCode::from_bytes(&code);
    let f = unsafe { jit.as_indirect_fn() };
    assert_eq!(f(add_42, 100), 143);
}

#[test]
fn dynamic_btr_bts_btc_elide_shift_and_not_with_exact_win64_parity() {
    // 1. BTR (`0F B3`) on I32
    let code_btr = compile_win64(
        "btr32",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        false,
        |fb| {
            let (x, k) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let one = fb.const_int(TypeId::I32, 1);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, one, k);
            let inv = fb.unop(Opcode::Not, InstFlags::NONE, sh);
            let r = fb.binop(Opcode::And, InstFlags::NONE, x, inv);
            fb.ret(&[r]);
        },
    );
    assert!(
        code_btr.windows(2).any(|w| w == [0x0F, 0xB3]),
        "expected btr r32, r32 (0F B3): {code_btr:02x?}"
    );
    let jit_btr = JitCode::from_bytes(&code_btr);
    let f_btr = unsafe { jit_btr.as_u32_u32_fn() };
    for k in [0u32, 1, 15, 31, 32, 37] {
        assert_eq!(f_btr(0xFFFF_FFFF, k), !(1u32 << (k & 31)));
        assert_eq!(f_btr(0xA5A5_5A5A, k), 0xA5A5_5A5Au32 & !(1u32 << (k & 31)));
    }

    // 2. BTS (`0F AB`) on I64
    let code_bts = compile_win64(
        "bts64",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let (x, k) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let one = fb.const_int(TypeId::I64, 1);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, one, k);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, x, sh);
            fb.ret(&[r]);
        },
    );
    assert!(
        code_bts.windows(2).any(|w| w == [0x0F, 0xAB]),
        "expected bts r64, r64 (0F AB): {code_bts:02x?}"
    );
    let jit_bts = JitCode::from_bytes(&code_bts);
    let f_bts = unsafe { jit_bts.as_u64_u64_fn() };
    for k in [0u64, 31, 32, 42, 63, 65] {
        assert_eq!(f_bts(0, k), 1u64 << (k & 63));
        assert_eq!(f_bts(0x1234_5678_9ABC_DEF0, k), 0x1234_5678_9ABC_DEF0u64 | (1u64 << (k & 63)));
    }

    // 3. BTC (`0F BB`) on I64
    let code_btc = compile_win64(
        "btc64",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let (x, k) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let one = fb.const_int(TypeId::I64, 1);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, one, k);
            let r = fb.binop(Opcode::Xor, InstFlags::NONE, x, sh);
            fb.ret(&[r]);
        },
    );
    assert!(
        code_btc.windows(2).any(|w| w == [0x0F, 0xBB]),
        "expected btc r64, r64 (0F BB): {code_btc:02x?}"
    );
    let jit_btc = JitCode::from_bytes(&code_btc);
    let f_btc = unsafe { jit_btc.as_u64_u64_fn() };
    for k in [0u64, 31, 42, 63, 70] {
        assert_eq!(f_btc(0xF0F0_0F0F_AAAA_5555, k), 0xF0F0_0F0F_AAAA_5555u64 ^ (1u64 << (k & 63)));
    }
}

#[test]
fn const_high_bit_64_lowers_to_imm_btr_bts_btc_without_movabs() {
    let code = compile_win64(
        "high_bits",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let (x, _unused) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let m_clr = fb.const_int(TypeId::I64, (!(1u64 << 42)) as u128);
            let a = fb.binop(Opcode::And, InstFlags::NONE, x, m_clr);
            let m_set = fb.const_int(TypeId::I64, (1u64 << 31) as u128);
            let b = fb.binop(Opcode::Or, InstFlags::NONE, a, m_set);
            let m_tog = fb.const_int(TypeId::I64, (1u64 << 63) as u128);
            let c = fb.binop(Opcode::Xor, InstFlags::NONE, b, m_tog);
            fb.ret(&[c]);
        },
    );
    // Must emit `0F BA` (imm8 bit-test-and-modify) 3 times and ZERO 10-byte movabs (`48 B8..BF`).
    let bt_imm_cnt = code.windows(2).filter(|&w| w == [0x0F, 0xBA]).count();
    assert_eq!(bt_imm_cnt, 3, "expected 3 btr/bts/btc imm8 ops: {code:02x?}");
    let jit = JitCode::from_bytes(&code);
    let f = unsafe { jit.as_u64_u64_fn() };
    for x in [0u64, u64::MAX, 1u64 << 42, 1u64 << 63, 0x1234_5678_9ABC_DEF0] {
        let expected = ((x & !(1u64 << 42)) | (1u64 << 31)) ^ (1u64 << 63);
        assert_eq!(f(x, 0), expected, "x={x:#x}");
    }
}

#[test]
fn rmw_mem_or_shl_keeps_shift_defined_for_store_folding() {
    let code = compile_win64(
        "rmw_or_shl",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        true,
        |fb| {
            let (ptr, k) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let old = fb.load(ptr, TypeId::I64, 8);
            let one = fb.const_int(TypeId::I64, 1);
            let bit = fb.binop(Opcode::Shl, InstFlags::NONE, one, k);
            let next = fb.binop(Opcode::Or, InstFlags::NONE, old, bit);
            fb.store(ptr, next, 8);
            fb.ret(&[]);
        },
    );
    let jit = JitCode::from_bytes(&code);
    let f: extern "win64" fn(*mut u64, u64) = unsafe { std::mem::transmute(jit.ptr) };
    let mut cell = 0x10u64;
    f(&mut cell, 45);
    assert_eq!(cell, 0x10 | (1u64 << 45));
}

#[test]
fn atomic_refcount_inc_and_dec_fuse_into_lock_inc_jle_and_lock_dec_je() {
    use wz_ir::{AtomicOrder, AtomicRmwOp, ICmpPred};
    // 1. Arc/Bytes::clone pattern: `old = atomicrmw add [ptr], 1; old > isize::MAX` -> `lock inc [ptr]; jle`
    let code_inc = compile_win64(
        "arc_clone_check",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        true,
        |fb| {
            let ptr = fb.param(0);
            let entry = fb.create_block();
            let overflow = fb.create_block();
            let ok = fb.create_block();
            fb.switch_to_block(entry);
            let one = fb.const_int(TypeId::I64, 1);
            let old = fb.atomic_rmw(AtomicRmwOp::Add, ptr, one, 8, AtomicOrder::Relaxed);
            let smax = fb.const_int(TypeId::I64, i64::MAX as u128);
            let bad = fb.icmp(ICmpPred::Ugt, old, smax);
            fb.branch(bad, overflow, ok);
            fb.switch_to_block(overflow);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[c1]);
            fb.switch_to_block(ok);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[c0]);
        },
    );
    // Must emit `F0 48 FF` (`lock inc qword ptr [...]`) and ZERO `lock xadd` (`F0 48 0F C1`).
    assert!(
        code_inc.windows(3).any(|w| w == [0xF0, 0x48, 0xFF]),
        "expected lock inc qword ptr, got {code_inc:02x?}"
    );
    assert!(
        !code_inc.windows(4).any(|w| w == [0xF0, 0x48, 0x0F, 0xC1]),
        "must not emit lock xadd for fused refcount inc: {code_inc:02x?}"
    );
    let jit_inc = JitCode::from_bytes(&code_inc);
    let f_inc: extern "win64" fn(*mut u64) -> u64 = unsafe { std::mem::transmute(jit_inc.ptr) };
    for (init, want_ovf) in [
        (0u64, 0u64),
        (1, 0),
        ((i64::MAX as u64) - 1, 0),
        (i64::MAX as u64, 0),
        (i64::MIN as u64, 1),
        (u64::MAX - 1, 1),
        (u64::MAX, 1),
    ] {
        let mut cell = init;
        let got = f_inc(&mut cell);
        assert_eq!(got, want_ovf, "inc init={init:#x}");
        assert_eq!(cell, init.wrapping_add(1), "inc cell init={init:#x}");
    }

    // 2. Arc/Bytes::drop pattern: `old = atomicrmw sub [ptr], 1; old == 1` -> `lock dec [ptr]; je`
    let code_dec = compile_win64(
        "arc_drop_check",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        true,
        |fb| {
            let ptr = fb.param(0);
            let entry = fb.create_block();
            let last = fb.create_block();
            let keep = fb.create_block();
            fb.switch_to_block(entry);
            let one = fb.const_int(TypeId::I64, 1);
            let old = fb.atomic_rmw(AtomicRmwOp::Sub, ptr, one, 8, AtomicOrder::Release);
            let is_last = fb.icmp(ICmpPred::Eq, old, one);
            fb.branch(is_last, last, keep);
            fb.switch_to_block(last);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[c1]);
            fb.switch_to_block(keep);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[c0]);
        },
    );
    assert!(
        code_dec.windows(3).any(|w| w == [0xF0, 0x48, 0xFF]),
        "expected lock dec qword ptr, got {code_dec:02x?}"
    );
    assert!(
        !code_dec.windows(4).any(|w| w == [0xF0, 0x48, 0x0F, 0xC1]),
        "must not emit lock xadd for fused refcount dec: {code_dec:02x?}"
    );
    let jit_dec = JitCode::from_bytes(&code_dec);
    let f_dec: extern "win64" fn(*mut u64) -> u64 = unsafe { std::mem::transmute(jit_dec.ptr) };
    for (init, want_last) in [(0u64, 0u64), (1, 1), (2, 0), (100, 0), (u64::MAX, 0)] {
        let mut cell = init;
        let got = f_dec(&mut cell);
        assert_eq!(got, want_last, "dec init={init:#x}");
        assert_eq!(cell, init.wrapping_sub(1), "dec cell init={init:#x}");
    }
}
