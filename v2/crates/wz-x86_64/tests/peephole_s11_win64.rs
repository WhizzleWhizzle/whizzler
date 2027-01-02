//! Live Win64 JIT parity & codegen assertions for Batch S11 x86-64 optimizations:
//! - `MKind::Bt` (`bt r, r` for `((mask >> shift) & 1) ==/!= 0`; `bt r64, imm8` for bit `31..=62`),
//! - Sign-bit shift test (`((x >> 31) & 1) ==/!= 0`, `(x >> 63) ==/!= 0` -> `test r, r; jns/js`),
//! - `ICmp(ConstInt(imm32), x)` operand swap to `cmp r, imm32`,
//! - `Opcode::Not` on canonical byte-only `I1` -> `xor r8, 1`,
//! - `VecInsertLane(V128_F32, 0..4)` under AVX -> `vmovss`/`vinsertps` without XMM->GPR->XMM,
//! - `Phi`-cold-inferred branch weights keeping `Mutex::unlock`'s `!was_panicking` check inline.

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use wz_ir::{FunctionBuilder, ICmpPred, InstFlags, ModuleBuilder, Opcode, TrapCode, TypeId, verify_module};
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

    unsafe fn as_fn1(&self) -> extern "win64" fn(u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_fn2(&self) -> extern "win64" fn(u64, u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_fn4_f32(&self) -> extern "win64" fn(f32, f32, f32, f32) -> f32 {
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

fn build_and_compile<F>(
    v3: bool,
    params: Vec<TypeId>,
    rets: Vec<TypeId>,
    build: F,
) -> (Vec<u8>, JitCode)
where
    F: FnOnce(&mut FunctionBuilder<'_>),
{
    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    if v3 {
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    }
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("s11_fn", params, rets, CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        build(&mut fb);
        fb.finish();
    }
    let mut module = mb.finish();
    module.functions[0].meta.opt_level = OptLevel::Aggressive;
    verify_module(&module).expect("valid IR");
    let syms = [SymRef(0)];
    let compiled = compile_module(
        &module,
        &ModuleCtx {
            func_syms: &syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        },
    )
    .expect("compile_module");
    let bytes = compiled.functions[0].bytes.clone();
    assert!(compiled.functions[0].relocs.is_empty(), "expected self-contained JIT");
    let jit = JitCode::from_bytes(&bytes);
    (bytes, jit)
}

#[test]
fn bt_rr_and_bt_ri_parity_and_encoding() {
    for v3 in [false, true] {
        // Variable shift: `((mask >> idx) & 1) != 0` -> `bt r64, r64` (`0F A3`).
        let (b_rr, jit_rr) = build_and_compile(v3, vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], |fb| {
            let entry = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();
            fb.switch_to_block(entry);
            let mask = fb.param(0);
            let idx = fb.param(1);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c0 = fb.const_int(TypeId::I64, 0);
            let sh = fb.binop(Opcode::LShr, InstFlags::NONE, mask, idx);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, sh, c1);
            let nz = fb.icmp(ICmpPred::Ne, bit, c0);
            fb.branch(nz, t_bb, f_bb);
            fb.switch_to_block(t_bb);
            let one = fb.const_int(TypeId::I64, 11);
            fb.ret(&[one]);
            fb.switch_to_block(f_bb);
            let zero = fb.const_int(TypeId::I64, 22);
            fb.ret(&[zero]);
        });
        assert!(
            b_rr.windows(2).any(|w| w == [0x0F, 0xA3]),
            "v3={v3}: expected bt r64, r64 (0F A3): {b_rr:02x?}"
        );
        let f_rr = unsafe { jit_rr.as_fn2() };
        for &mask in &[0u64, 1, u64::MAX, 1 << 63, 0x8000_8008_0000_0000, 0x0020_0000_0000_0019] {
            for idx in 0..70u64 {
                let want = if ((mask >> (idx & 63)) & 1) != 0 { 11 } else { 22 };
                assert_eq!(f_rr(mask, idx), want, "v3={v3} mask={mask:#x} idx={idx}");
            }
        }

        // Constant bit `k = 45` (`31..=62`): `(x & (1 << 45)) != 0` -> `bt r64, 45` (`0F BA`).
        let (b_ri, jit_ri) = build_and_compile(v3, vec![TypeId::I64], vec![TypeId::I64], |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let m = fb.const_int(TypeId::I64, 1u128 << 45);
            let c0 = fb.const_int(TypeId::I64, 0);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, x, m);
            let nz = fb.icmp(ICmpPred::Ne, masked, c0);
            let res = fb.cast(Opcode::ZExt, nz, TypeId::I64);
            fb.ret(&[res]);
        });
        assert!(
            b_ri.windows(2).any(|w| w == [0x0F, 0xBA]),
            "v3={v3}: expected bt r64, 45 (0F BA): {b_ri:02x?}"
        );
        let f_ri = unsafe { jit_ri.as_fn1() };
        for &x in &[0u64, 1 << 44, 1 << 45, (1 << 45) | 7, u64::MAX ^ (1 << 45), u64::MAX] {
            assert_eq!(f_ri(x), u64::from((x & (1u64 << 45)) != 0), "v3={v3} x={x:#x}");
        }
    }
}

#[test]
fn sign_bit_shift_icmp_swap_and_i1_not_parity() {
    for v3 in [false, true] {
        // `((x >> 31) & 1) == 0` -> `test r32, r32; jns` (no `shr`).
        let (b_sgn, jit_sgn) = build_and_compile(v3, vec![TypeId::I64], vec![TypeId::I64], |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x64 = fb.param(0);
            let x = fb.cast(Opcode::Trunc, x64, TypeId::I32);
            let c31 = fb.const_int(TypeId::I32, 31);
            let c1 = fb.const_int(TypeId::I32, 1);
            let c0 = fb.const_int(TypeId::I32, 0);
            let sh = fb.binop(Opcode::LShr, InstFlags::NONE, x, c31);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, sh, c1);
            let eq = fb.icmp(ICmpPred::Eq, bit, c0);
            let out = fb.cast(Opcode::ZExt, eq, TypeId::I64);
            fb.ret(&[out]);
        });
        assert!(
            !b_sgn.windows(2).any(|w| w[0] == 0xC1 && (w[1] & 0x38) == 0x28),
            "v3={v3}: sign-bit test must not emit shr imm8: {b_sgn:02x?}"
        );
        let f_sgn = unsafe { jit_sgn.as_fn1() };
        for &x in &[0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF] {
            assert_eq!(f_sgn(u64::from(x)), u64::from((x >> 31) == 0), "v3={v3} x={x:#x}");
        }

        // `ICmp(Uge, 36, x)` -> swapped to `cmp x, 36; setbe` (no `mov r, 36`).
        let (b_sw, jit_sw) = build_and_compile(v3, vec![TypeId::I64], vec![TypeId::I64], |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let c36 = fb.const_int(TypeId::I64, 36);
            let cmp = fb.icmp(ICmpPred::Uge, c36, x);
            let out = fb.cast(Opcode::ZExt, cmp, TypeId::I64);
            fb.ret(&[out]);
        });
        assert!(
            !b_sw.windows(5).any(|w| (w[0] & 0xF8) == 0xB8 && w[1..5] == 36u32.to_le_bytes()),
            "v3={v3}: ICmp(36, x) must swap to cmp imm8, not mov reg, 36: {b_sw:02x?}"
        );
        let f_sw = unsafe { jit_sw.as_fn1() };
        for &x in &[0u64, 35, 36, 37, u64::MAX] {
            assert_eq!(f_sw(x), u64::from(36u64 >= x), "v3={v3} x={x}");
        }

        // Byte-only `Not(ICmp)` -> `xor r8, 1` (no `not`).
        let (b_not, jit_not) = build_and_compile(v3, vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], |fb| {
            let entry = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();
            fb.switch_to_block(entry);
            let a = fb.param(0);
            let b = fb.param(1);
            let c5 = fb.const_int(TypeId::I64, 5);
            let c1 = fb.icmp(ICmpPred::Ult, a, c5);
            let c2 = fb.icmp(ICmpPred::Ugt, b, c5);
            let n1 = fb.unop(Opcode::Not, InstFlags::NONE, c1);
            let both = fb.binop(Opcode::And, InstFlags::NONE, n1, c2);
            fb.branch(both, t_bb, f_bb);
            fb.switch_to_block(t_bb);
            let r1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[r1]);
            fb.switch_to_block(f_bb);
            let r0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[r0]);
        });
        assert!(
            !b_not.windows(2).any(|w| w[0] == 0xF7 && (w[1] & 0x38) == 0x10),
            "v3={v3}: byte-only I1 Not must use xor r8, 1, not `not r32`: {b_not:02x?}"
        );
        let f_not = unsafe { jit_not.as_fn2() };
        for a in [0u64, 4, 5, 9] {
            for b in [0u64, 5, 6, 9] {
                assert_eq!(f_not(a, b), u64::from(!(a < 5) && (b > 5)), "a={a} b={b}");
            }
        }
    }
}

#[test]
fn avx_f32_vec_insert_lane_uses_vmovss_and_vinsertps() {
    let (bytes, jit) = build_and_compile(
        true,
        vec![TypeId::F32, TypeId::F32, TypeId::F32, TypeId::F32],
        vec![TypeId::F32],
        |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let (a, b, c, d) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let z = fb.const_zero(TypeId::V128_F32);
            let v0 = fb.vec_insert_lane(z, 0, a);
            let v1 = fb.vec_insert_lane(v0, 1, b);
            let v2 = fb.vec_insert_lane(v1, 2, c);
            let v3 = fb.vec_insert_lane(v2, 3, d);
            let sum = fb.vec_reduce(Opcode::VecReduceAdd, v3);
            fb.ret(&[sum]);
        },
    );
    // Must not use `vpinsrd` (`C4 ... 22`) — should stay in XMM via `vmovss` + `vinsertps` (`21`).
    assert!(
        !bytes.windows(3).any(|w| w[0] == 0xC4 && (w[2] == 0x22)),
        "AVX F32 VecInsertLane must not round-trip via GPR vpinsrd: {bytes:02x?}"
    );
    let f = unsafe { jit.as_fn4_f32() };
    assert_eq!(f(1.5, 2.25, 3.5, 4.75), 12.0);
}

#[test]
fn phi_cold_branch_weight_keeps_mutex_unlock_check_inline() {
    // Shape of `Mutex::lock` + `Mutex::unlock`:
    // `entry` checks `p0 != 0` (cold slow path) -> `was_panicking = Phi(entry: 0, cold_lock: 1)`
    // `merge` branches on `was_panicking`: `true -> unlock`, `false -> check_global`
    // `check_global` checks `p1 != 0` (cold poison path) -> `unlock`.
    // `check_global` must stay BEFORE `unlock` (not sunk past `ret`)!
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "mutex_unlock_layout",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let [entry, cold_lock, after_lock, check_global, cold_poison, unlock] =
            std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let p0 = fb.param(0);
        let p1 = fb.param(1);
        let c0 = fb.const_int(TypeId::I64, 0);
        let slow0 = fb.icmp(ICmpPred::Ne, p0, c0);
        let f0 = fb.const_int(TypeId::I1, 0);
        fb.branch(slow0, cold_lock, after_lock);
        fb.set_branch_weight(entry, 1, 1000);

        fb.switch_to_block(cold_lock);
        let t1 = fb.const_int(TypeId::I1, 1);
        fb.jump(after_lock);

        fb.switch_to_block(after_lock);
        let (_, was_panicking) = fb.phi(TypeId::I1, &[(entry, f0), (cold_lock, t1)]);
        fb.branch(was_panicking, unlock, check_global);

        fb.switch_to_block(check_global);
        let slow1 = fb.icmp(ICmpPred::Ne, p1, c0);
        fb.branch(slow1, cold_poison, unlock);
        fb.set_branch_weight(check_global, 1, 1000);

        fb.switch_to_block(cold_poison);
        fb.trap(TrapCode::Unreachable);

        fb.switch_to_block(unlock);
        let ret_v = fb.const_int(TypeId::I64, 42);
        fb.ret(&[ret_v]);
        fb.finish();
    }
    let mut module = mb.finish();
    module.functions[0].meta.opt_level = OptLevel::Aggressive;
    module.functions[0].blocks[1].cold = true;
    module.functions[0].blocks[4].cold = true;
    verify_module(&module).expect("valid IR");
    let syms = [SymRef(0)];
    let compiled = compile_module(
        &module,
        &ModuleCtx {
            func_syms: &syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        },
    )
    .expect("compile_module");
    let bytes = &compiled.functions[0].bytes;
    // The `ret` (0xC3) of `unlock` must come AFTER `check_global` (i.e. near the end of hot code,
    // before only cold blocks), so there is no jump past `ret` to `check_global` and back.
    let jit = JitCode::from_bytes(bytes);
    let f = unsafe { jit.as_fn2() };
    assert_eq!(f(0, 0), 42);
    assert_eq!(f(1, 0), 42);
    // Verify the hot path contains at most one `ret` and `check_global`'s `test rdx, rdx` (`48 85 D2`)
    // appears BEFORE `ret` (0xC3).
    let ret_pos = bytes.iter().position(|&b| b == 0xC3).expect("ret present");
    let has_test_p1_before_ret = bytes[..ret_pos].windows(3).any(|w| w == [0x48, 0x85, 0xD2]);
    assert!(
        has_test_p1_before_ret,
        "check_global (`test rdx, rdx`) must be laid out BEFORE `ret`, not sunk past `ret`: {bytes:02x?}"
    );
}
