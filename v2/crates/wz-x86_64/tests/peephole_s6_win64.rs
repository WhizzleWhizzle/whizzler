//! Live Windows x86-64 hardware execution parity tests for Batch S6 mined
//! peephole optimizations across both `x86-64-v1` (baseline) and `x86-64-v3`
//! (AVX2 + BMI1/BMI2).
//!
//! Runs compiled machine code directly in-process via `VirtualAlloc` (`RW` -> `RX`),
//! asserting bit-identical results against Rust reference implementations on
//! boundary inputs (including signed overflow, zero masks, and dirty upper bits).

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::ffi::c_void;
use std::ptr;

use wz_ir::{
    CallingConv, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Linkage, Module,
    ModuleBuilder, Opcode, Signature, TypeId, verify_module,
};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READ: u32 = 0x20;

unsafe extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
    fn VirtualProtect(
        addr: *mut c_void,
        size: usize,
        new_protect: u32,
        old_protect: *mut u32,
    ) -> i32;
    fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
}

struct JitCode {
    ptr: *mut c_void,
}

impl JitCode {
    fn new(bytes: &[u8]) -> Self {
        assert!(!bytes.is_empty(), "compiled function bytes must be non-empty");
        let size = bytes.len().next_multiple_of(4096);
        // SAFETY: Allocates an anonymous RW page, copies machine code, then flips to RX.
        let ptr =
            unsafe { VirtualAlloc(ptr::null_mut(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!ptr.is_null(), "VirtualAlloc failed");
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            let mut old = 0u32;
            let ok = VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut old);
            assert!(ok != 0, "VirtualProtect(RX) failed");
        }
        Self { ptr }
    }

    unsafe fn as_fn1(&self) -> extern "C" fn(u64) -> u64 {
        // SAFETY: Caller guarantees compiled function has Win64 C ABI `(u64) -> u64`.
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_fn2(&self) -> extern "C" fn(u64, u64) -> u64 {
        // SAFETY: Caller guarantees compiled function has Win64 C ABI `(u64, u64) -> u64`.
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_fn3(&self) -> extern "C" fn(u64, u64, u64) -> u64 {
        // SAFETY: Caller guarantees compiled function has Win64 C ABI `(u64, u64, u64) -> u64`.
        unsafe { std::mem::transmute(self.ptr) }
    }
}

impl Drop for JitCode {
    fn drop(&mut self) {
        // SAFETY: Matches `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE, ...)`.
        unsafe {
            let _ = VirtualFree(self.ptr, 0, MEM_RELEASE);
        }
    }
}

fn target_for(v3: bool) -> TargetSpec {
    let mut t = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    t.features = CpuFeatures::X86_64(if v3 {
        X86_64Features::x86_64_v3()
    } else {
        X86_64Features::baseline()
    });
    t
}

fn compile_single(module: &Module) -> JitCode {
    verify_module(module).expect("IR must verify");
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
    let compiled = compile_module(module, &ctx).expect("compile_module");
    assert_eq!(compiled.functions.len(), 1);
    assert!(
        compiled.functions[0].relocs.is_empty(),
        "JIT test function must be relocation-free"
    );
    JitCode::new(&compiled.functions[0].bytes)
}

fn active_tiers() -> Vec<bool> {
    let mut tiers = vec![false];
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
        && std::arch::is_x86_feature_detected!("popcnt")
    {
        tiers.push(true);
    }
    tiers
}

fn build_module(
    v3: bool,
    params: Vec<TypeId>,
    f: impl FnOnce(&mut FunctionBuilder<'_>),
) -> Module {
    let mut mb = ModuleBuilder::new(target_for(v3));
    let sig = Signature::new(params, vec![TypeId::I64], CallingConv::Win64);
    let mut meta = FunctionMeta::new(mb.module().target.features);
    meta.linkage = Linkage::External;
    let fid = mb.declare_function_with_meta("entry", sig, meta);
    {
        let mut fb = mb.build_function(fid);
        f(&mut fb);
        fb.finish();
    }
    mb.finish()
}

/// Tests `AddOverflow` / `SubOverflow` / `MulOverflow` -> `ExtractResult(1)` -> `Branch` & `Select`
/// (including `AluRI` constant RHS and `live_overflow_flags` reuse).
#[test]
fn overflow_flag_fusion_parity() {
    let inputs: &[u64] = &[
        0,
        1,
        2,
        42,
        0x7fff_ffff_ffff_fffe,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        u64::MAX - 1,
        u64::MAX,
    ];

    for v3 in active_tiers() {
        // Unsigned AddOverflow(a, b) -> branch on overflow
        let m_uadd = build_module(v3, vec![TypeId::I64, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            let bb_ovf = fb.create_block();
            let bb_ok = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);
            let ov = fb.int_overflow(Opcode::AddOverflow, false, a, b);
            let sum = fb.extract_result(ov, 0);
            let flag = fb.extract_result(ov, 1);
            fb.branch(flag, bb_ovf, bb_ok);
            fb.switch_to_block(bb_ovf);
            let tag = fb.const_int(TypeId::I64, 0x1000);
            let r_ovf = fb.binop(Opcode::Xor, InstFlags::NONE, sum, tag);
            fb.ret(&[r_ovf]);
            fb.switch_to_block(bb_ok);
            fb.ret(&[sum]);
        });
        let j_uadd = compile_single(&m_uadd);
        let f_uadd = unsafe { j_uadd.as_fn2() };
        for &a in inputs {
            for &b in inputs {
                let (s, ov) = a.overflowing_add(b);
                let expected = if ov { s ^ 0x1000 } else { s };
                assert_eq!(f_uadd(a, b), expected, "uadd v3={v3} a={a:#x} b={b:#x}");
            }
        }

        // Signed SubOverflow(a, 1) -> Select on overflow (AluRI + live_overflow_flags)
        let m_ssub = build_module(v3, vec![TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let one = fb.const_int(TypeId::I64, 1);
            let ov = fb.int_overflow(Opcode::SubOverflow, true, a, one);
            let diff = fb.extract_result(ov, 0);
            let flag = fb.extract_result(ov, 1);
            let sentinel = fb.const_int(TypeId::I64, 0xdead_beef);
            let res = fb.select(flag, sentinel, diff);
            fb.ret(&[res]);
        });
        let j_ssub = compile_single(&m_ssub);
        let f_ssub = unsafe { j_ssub.as_fn1() };
        for &a in inputs {
            let (d, ov) = (a as i64).overflowing_sub(1);
            let expected = if ov { 0xdead_beef } else { d as u64 };
            assert_eq!(f_ssub(a), expected, "ssub1 v3={v3} a={a:#x}");
        }

        // Unsigned MulOverflow(a, b) -> Branch on overflow
        let m_umul = build_module(v3, vec![TypeId::I64, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            let bb_ovf = fb.create_block();
            let bb_ok = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);
            let ov = fb.int_overflow(Opcode::MulOverflow, false, a, b);
            let prod = fb.extract_result(ov, 0);
            let flag = fb.extract_result(ov, 1);
            fb.branch(flag, bb_ovf, bb_ok);
            fb.switch_to_block(bb_ovf);
            let tag = fb.const_int(TypeId::I64, 0x77);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, prod, tag);
            fb.ret(&[r]);
            fb.switch_to_block(bb_ok);
            fb.ret(&[prod]);
        });
        let j_umul = compile_single(&m_umul);
        let f_umul = unsafe { j_umul.as_fn2() };
        for &a in inputs {
            for &b in inputs {
                let (p, ov) = a.overflowing_mul(b);
                let expected = if ov { p | 0x77 } else { p };
                assert_eq!(f_umul(a, b), expected, "umul v3={v3} a={a:#x} b={b:#x}");
            }
        }
    }
}

/// Tests `Sub` flag reuse for `ICmp(Slt/Sge, diff, 0)` (`Cc::S` / `Cc::Ns`), including signed
/// wraparound where `SF` differs from `SF ^ OF` (e.g., `i64::MIN.wrapping_sub(1) == i64::MAX >= 0`).
#[test]
fn sub_sign_flag_reuse_parity() {
    let vals: &[i64] = &[
        0,
        1,
        -1,
        2,
        -2,
        100,
        -100,
        i64::MAX - 1,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
    ];
    for v3 in active_tiers() {
        // Exact teddy::Slim pattern: let d = a.wrapping_sub(b); if d >= 0 { d } else { 0 }
        let m = build_module(v3, vec![TypeId::I64, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);
            let d = fb.sub(a, b);
            let zero = fb.const_int(TypeId::I64, 0);
            let ge = fb.icmp(ICmpPred::Sge, d, zero);
            let res = fb.select(ge, d, zero);
            fb.ret(&[res]);
        });
        let jit = compile_single(&m);
        let f = unsafe { jit.as_fn2() };
        for &a in vals {
            for &b in vals {
                let d = a.wrapping_sub(b);
                let expected = if d >= 0 { d as u64 } else { 0 };
                assert_eq!(
                    f(a as u64, b as u64),
                    expected,
                    "sub_sge_zero v3={v3} a={a} b={b} d={d}"
                );
            }
        }
    }
}

/// Tests `x & !(1 << ctz(x))` -> `blsr` (v3) / `lea [x-1]; and` (v1), including `x == 0`,
/// plus dominating-block nonzero `Ctz(u64)` and `Ctz(u16)`.
#[test]
fn clear_lsb_and_known_nonzero_ctz_parity() {
    let inputs: &[u64] = &[
        0,
        1,
        2,
        3,
        4,
        6,
        0xff,
        0x8000,
        0x1_0000,
        0x8000_0000,
        0x1020_3040_5060_7080,
        0x8000_0000_0000_0000,
        u64::MAX,
    ];
    for v3 in active_tiers() {
        // Clear LSB: x & !(1u64 << ctz(x))
        let m_blsr = build_module(v3, vec![TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let c = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
            let one = fb.const_int(TypeId::I64, 1);
            let bit = fb.binop(Opcode::Shl, InstFlags::NONE, one, c);
            let mask = fb.unop(Opcode::Not, InstFlags::NONE, bit);
            let cleared = fb.binop(Opcode::And, InstFlags::NONE, x, mask);
            fb.ret(&[cleared]);
        });
        let j_blsr = compile_single(&m_blsr);
        let f_blsr = unsafe { j_blsr.as_fn1() };
        for &x in inputs {
            let expected = x & x.wrapping_sub(1);
            assert_eq!(f_blsr(x), expected, "blsr64 v3={v3} x={x:#x}");
        }

        // Dominating-block nonzero guard -> Ctz(u64) & Ctz(u16)
        let m_dom = build_module(v3, vec![TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            let bb_nz = fb.create_block();
            let bb_z = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_nz = fb.icmp(ICmpPred::Ne, x, zero);
            fb.branch(is_nz, bb_nz, bb_z);
            fb.switch_to_block(bb_nz);
            let c64 = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
            fb.ret(&[c64]);
            fb.switch_to_block(bb_z);
            let k = fb.const_int(TypeId::I64, 99);
            fb.ret(&[k]);
        });
        let j_dom = compile_single(&m_dom);
        let f_dom = unsafe { j_dom.as_fn1() };
        for &x in inputs {
            let expected = if x == 0 {
                99
            } else {
                x.trailing_zeros() as u64
            };
            assert_eq!(f_dom(x), expected, "dom_ctz64 v3={v3} x={x:#x}");
        }

        let m_dom16 = build_module(v3, vec![TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            let bb_nz = fb.create_block();
            let bb_z = fb.create_block();
            fb.switch_to_block(bb0);
            let raw = fb.param(0);
            let x16 = fb.cast(Opcode::Trunc, raw, TypeId::I16);
            let z16 = fb.const_int(TypeId::I16, 0);
            let is_eq = fb.icmp(ICmpPred::Eq, x16, z16);
            let not_eq = fb.unop(Opcode::Not, InstFlags::NONE, is_eq);
            fb.branch(not_eq, bb_nz, bb_z);
            fb.switch_to_block(bb_nz);
            let c16 = fb.unop(Opcode::Ctz, InstFlags::NONE, x16);
            let res = fb.cast(Opcode::ZExt, c16, TypeId::I64);
            fb.ret(&[res]);
            fb.switch_to_block(bb_z);
            let k = fb.const_int(TypeId::I64, 77);
            fb.ret(&[k]);
        });
        let j_dom16 = compile_single(&m_dom16);
        let f_dom16 = unsafe { j_dom16.as_fn1() };
        for &x in inputs {
            let x16 = x as u16;
            let expected = if x16 == 0 {
                77
            } else {
                x16.trailing_zeros() as u64
            };
            assert_eq!(f_dom16(x), expected, "dom_ctz16 v3={v3} x={x:#x}");
        }
    }
}

/// Tests subword `And(I8|I16, const)` -> `ZExt`, `Trunc` elision (`LShr` / `And`),
/// non-coalesced `Sub`/`Add`/`Shl` -> `lea`, zero-extended `I16` `ICmp(Ne, 0)`,
/// and byte-only `SetCc8` -> `i1` `Or`/`Not` -> `Branch` + `Store(I1)`.
#[test]
fn subword_and_trunc_lea_and_setcc8_parity() {
    let inputs: &[u64] = &[
        0,
        1,
        0x3f,
        0x7f,
        0x80,
        0xff,
        0x1234_5678_9abc_def0,
        0xffff_ffff_8000_0000,
        0xdead_beef_00ff_ff41,
        u64::MAX,
    ];
    for v3 in active_tiers() {
        // Subword And(I8, 0x3f) -> ZExt + LShr(I32, 24) -> Trunc(I8) -> ZExt + non-coalesced Sub/Add/Shl
        let m = build_module(v3, vec![TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let b = fb.cast(Opcode::Trunc, x, TypeId::I8);
            let mask = fb.const_int(TypeId::I8, 0x3f);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, b, mask);
            let z1 = fb.cast(Opcode::ZExt, masked, TypeId::I64);

            let x32 = fb.cast(Opcode::Trunc, x, TypeId::I32);
            let sh24 = fb.const_int(TypeId::I32, 24);
            let top = fb.binop(Opcode::LShr, InstFlags::NONE, x32, sh24);
            let top8 = fb.cast(Opcode::Trunc, top, TypeId::I8);
            let z2 = fb.cast(Opcode::ZExt, top8, TypeId::I64);

            let one = fb.const_int(TypeId::I64, 1);
            let four = fb.const_int(TypeId::I64, 4);
            let two = fb.const_int(TypeId::I64, 2);
            let s1 = fb.sub(x, one);
            let s4 = fb.sub(x, four);
            let sh2 = fb.binop(Opcode::Shl, InstFlags::NONE, x, two);

            let acc1 = fb.binop(Opcode::Xor, InstFlags::NONE, z1, z2);
            let acc2 = fb.binop(Opcode::Xor, InstFlags::NONE, s1, s4);
            let acc3 = fb.binop(Opcode::Xor, InstFlags::NONE, acc2, sh2);
            let acc4 = fb.binop(Opcode::Xor, InstFlags::NONE, acc3, x);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, acc1, acc4);
            fb.ret(&[out]);
        });
        let jit = compile_single(&m);
        let f = unsafe { jit.as_fn1() };
        for &x in inputs {
            let z1 = ((x as u8) & 0x3f) as u64;
            let z2 = (((x as u32) >> 24) as u8) as u64;
            let s1 = x.wrapping_sub(1);
            let s4 = x.wrapping_sub(4);
            let sh2 = x.wrapping_shl(2);
            let expected = (z1 ^ z2).wrapping_add(s1 ^ s4 ^ sh2 ^ x);
            assert_eq!(f(x), expected, "subword_lea v3={v3} x={x:#x}");
        }

        // Byte-only SetCc8 + i1 Or/Not + Store(I1) + zero-extended I16 ICmp(Ne, 0)
        let m_i1 = build_module(v3, vec![TypeId::I64, TypeId::I64, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            let bb_t = fb.create_block();
            let bb_f = fb.create_block();
            let slot = fb.create_slot(1, 1);
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);
            let c = fb.param(2);
            let c1 = fb.icmp(ICmpPred::Ult, a, b);
            let c32 = fb.cast(Opcode::Trunc, c, TypeId::I32);
            let sh16 = fb.const_int(TypeId::I32, 16);
            let hi16 = fb.binop(Opcode::LShr, InstFlags::NONE, c32, sh16);
            let w16 = fb.cast(Opcode::Trunc, hi16, TypeId::I16);
            let z16 = fb.const_int(TypeId::I16, 0);
            let c2 = fb.icmp(ICmpPred::Ne, w16, z16);
            let comb = fb.binop(Opcode::Or, InstFlags::NONE, c1, c2);
            let sp = fb.addr_of_slot(slot);
            fb.store(sp, comb, 1);
            let neg = fb.unop(Opcode::Not, InstFlags::NONE, comb);
            fb.branch(neg, bb_f, bb_t);
            fb.switch_to_block(bb_t);
            let loaded = fb.load(sp, TypeId::I8, 1);
            let l64 = fb.cast(Opcode::ZExt, loaded, TypeId::I64);
            let k10 = fb.const_int(TypeId::I64, 10);
            let rt = fb.binop(Opcode::Add, InstFlags::NONE, l64, k10);
            fb.ret(&[rt]);
            fb.switch_to_block(bb_f);
            let loaded2 = fb.load(sp, TypeId::I8, 1);
            let l64_2 = fb.cast(Opcode::ZExt, loaded2, TypeId::I64);
            let k20 = fb.const_int(TypeId::I64, 20);
            let rf = fb.binop(Opcode::Add, InstFlags::NONE, l64_2, k20);
            fb.ret(&[rf]);
        });
        let jit_i1 = compile_single(&m_i1);
        let f_i1 = unsafe { jit_i1.as_fn3() };
        for &a in &[0u64, 5, 10] {
            for &b in &[0u64, 5, 10] {
                for &c in &[0u64, 0x0000_ffff, 0x0001_0000, 0xffff_0000] {
                    let comb = (a < b) || (((c as u32) >> 16) as u16 != 0);
                    let expected = if comb { 11 } else { 20 };
                    assert_eq!(
                        f_i1(a, b, c),
                        expected,
                        "setcc8_i1 v3={v3} a={a} b={b} c={c:#x}"
                    );
                }
            }
        }
    }
}

/// Tests dominator-scoped `scaled_mul_cache` sharing (`idx * 3 * 8` across parent & child block).
#[test]
fn scaled_mul_sharing_parity() {
    let table: [u64; 24] = std::array::from_fn(|i| (i as u64 + 1) * 0x101);
    for v3 in active_tiers() {
        let m = build_module(v3, vec![TypeId::PTR, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            fb.switch_to_block(bb0);
            let base = fb.param(0);
            let idx = fb.param(1);
            let k24 = fb.const_int(TypeId::I64, 24);
            let off0 = fb.mul(idx, k24);
            let p0 = fb.ptr_offset(base, off0);
            let v0 = fb.load(p0, TypeId::I64, 8);
            fb.jump(bb1);
            fb.switch_to_block(bb1);
            let off1 = fb.mul(idx, k24);
            let p1 = fb.ptr_offset(base, off1);
            let k8 = fb.const_int(TypeId::I64, 8);
            let p2 = fb.ptr_offset(p1, k8);
            let v1 = fb.load(p2, TypeId::I64, 8);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, v0, v1);
            fb.ret(&[sum]);
        });
        let jit = compile_single(&m);
        let f = unsafe { jit.as_fn2() };
        for idx in 0u64..7 {
            let expected = table[(idx * 3) as usize] + table[(idx * 3 + 1) as usize];
            assert_eq!(
                f(table.as_ptr() as u64, idx),
                expected,
                "scaled_mul v3={v3} idx={idx}"
            );
        }
    }
}
