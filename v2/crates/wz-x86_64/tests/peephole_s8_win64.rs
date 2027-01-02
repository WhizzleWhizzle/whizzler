//! Live Windows x86-64 hardware execution parity tests for Batch S8:
//! - 32-bit zero-extended subword (`I8`/`I16`) register-register `And`/`Or`/`Xor` promotion
//!   (including chained bitwise trees, `ZExt` to `I64`, `ICmp(_, 0)`, and negative tests with
//!   dirty upper bits from `Trunc` of arbitrary `I64` values).
//! - Per-block bounded `StoreImm` constant materialization when the same constant is reused in
//!   multiple blocks or alongside ALU uses.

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
        assert!(!bytes.is_empty());
        let size = bytes.len().next_multiple_of(4096);
        let ptr =
            unsafe { VirtualAlloc(ptr::null_mut(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            let mut old = 0u32;
            assert!(VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut old) != 0);
        }
        Self { ptr }
    }

    unsafe fn as_fn2(&self) -> extern "C" fn(u64, u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_fn3(&self) -> extern "C" fn(u64, u64, u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }
}

impl Drop for JitCode {
    fn drop(&mut self) {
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

fn active_tiers() -> Vec<bool> {
    let mut tiers = vec![false];
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
    {
        tiers.push(true);
    }
    tiers
}

fn build_and_compile(
    v3: bool,
    params: Vec<TypeId>,
    f: impl FnOnce(&mut FunctionBuilder<'_>),
) -> JitCode {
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
    let module: Module = mb.finish();
    verify_module(&module).expect("IR must verify");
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
    assert!(compiled.functions[0].relocs.is_empty());
    JitCode::new(&compiled.functions[0].bytes)
}

#[test]
fn zext_subword_i16_and_i8_bitwise_chain_parity() {
    // Models the teddy::Slim `movzx r16; xor r16, r16; or r16, r16` chain plus I8 bitwise ops.
    for v3 in active_tiers() {
        let jit = build_and_compile(v3, vec![TypeId::PTR, TypeId::I64], |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let ptr = fb.param(0);
            let dirty_hi = fb.param(1);

            let c2 = fb.const_int(TypeId::I64, 2);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c6 = fb.const_int(TypeId::I64, 6);
            let c7 = fb.const_int(TypeId::I64, 7);

            // Zero-extended I16 loads -> chained Xor / Or / And -> ZExt to I64 & ICmp Ne 0.
            let p1 = fb.ptr_offset(ptr, c2);
            let p2 = fb.ptr_offset(ptr, c4);
            let a16 = fb.load(ptr, TypeId::I16, 2);
            let b16 = fb.load(p1, TypeId::I16, 2);
            let c16 = fb.load(p2, TypeId::I16, 2);
            let x16 = fb.binop(Opcode::Xor, InstFlags::NONE, a16, b16);
            let o16 = fb.binop(Opcode::Or, InstFlags::NONE, x16, c16);
            let n16 = fb.binop(Opcode::And, InstFlags::NONE, o16, a16);
            let z0_16 = fb.const_int(TypeId::I16, 0);
            let nz16 = fb.icmp(ICmpPred::Ne, o16, z0_16);
            let nz16_64 = fb.cast(Opcode::ZExt, nz16, TypeId::I64);

            // Zero-extended I8 loads -> Or / Xor.
            let p6 = fb.ptr_offset(ptr, c6);
            let p7 = fb.ptr_offset(ptr, c7);
            let a8 = fb.load(p6, TypeId::I8, 1);
            let b8 = fb.load(p7, TypeId::I8, 1);
            let o8 = fb.binop(Opcode::Or, InstFlags::NONE, a8, b8);
            let x8 = fb.binop(Opcode::Xor, InstFlags::NONE, o8, a8);

            // Negative case: Trunc from dirty_hi has nonzero upper bits in physical reg!
            // Bitwise ops with it must NOT leak high bits into ZExt or ICmp.
            let dirty16 = fb.cast(Opcode::Trunc, dirty_hi, TypeId::I16);
            let mix16 = fb.binop(Opcode::Xor, InstFlags::NONE, dirty16, b16);
            let mix_is_zero = fb.icmp(ICmpPred::Eq, mix16, z0_16);
            let mix_zero_64 = fb.cast(Opcode::ZExt, mix_is_zero, TypeId::I64);

            let r1 = fb.cast(Opcode::ZExt, o16, TypeId::I64);
            let r2 = fb.cast(Opcode::ZExt, n16, TypeId::I64);
            let r3 = fb.cast(Opcode::ZExt, x8, TypeId::I64);
            let r4 = fb.cast(Opcode::ZExt, mix16, TypeId::I64);

            let sh16 = fb.const_int(TypeId::I64, 16);
            let sh32 = fb.const_int(TypeId::I64, 32);
            let sh48 = fb.const_int(TypeId::I64, 48);
            let sh56 = fb.const_int(TypeId::I64, 56);
            let sh57 = fb.const_int(TypeId::I64, 57);

            let t1 = fb.binop(Opcode::Shl, InstFlags::NONE, r2, sh16);
            let t2 = fb.binop(Opcode::Shl, InstFlags::NONE, r4, sh32);
            let t3 = fb.binop(Opcode::Shl, InstFlags::NONE, r3, sh48);
            let t4 = fb.binop(Opcode::Shl, InstFlags::NONE, nz16_64, sh56);
            let t5 = fb.binop(Opcode::Shl, InstFlags::NONE, mix_zero_64, sh57);

            let acc = fb.binop(Opcode::Or, InstFlags::NONE, r1, t1);
            let acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, t2);
            let acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, t3);
            let acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, t4);
            let acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, t5);
            fb.ret(&[acc]);
        });
        let f = unsafe { jit.as_fn2() };
        let cases: &[([u8; 8], u64)] = &[
            ([0, 0, 0, 0, 0, 0, 0, 0], 0xFFFF_FFFF_FFFF_0000),
            ([0x34, 0x12, 0x34, 0x12, 0x00, 0x00, 0xAA, 0x55], 0xDEAD_BEEF_1234_1234),
            ([0xFF, 0x80, 0x0F, 0xF0, 0x01, 0x02, 0x80, 0x7F], 0xCAFE_BABE_0000_F00F),
            ([0xAB, 0xCD, 0x55, 0xAA, 0x11, 0x22, 0xFF, 0xFF], 0x1234_5678_9ABC_AA55),
        ];
        for &(buf, dirty_hi) in cases {
            let a16 = u16::from_le_bytes([buf[0], buf[1]]);
            let b16 = u16::from_le_bytes([buf[2], buf[3]]);
            let c16 = u16::from_le_bytes([buf[4], buf[5]]);
            let o16 = (a16 ^ b16) | c16;
            let n16 = o16 & a16;
            let nz16 = u64::from(o16 != 0);
            let x8 = (buf[6] | buf[7]) ^ buf[6];
            let mix16 = (dirty_hi as u16) ^ b16;
            let mix_z = u64::from(mix16 == 0);
            let expected = u64::from(o16)
                | (u64::from(n16) << 16)
                | (u64::from(mix16) << 32)
                | (u64::from(x8) << 48)
                | (nz16 << 56)
                | (mix_z << 57);
            let got = f(buf.as_ptr() as u64, dirty_hi);
            assert_eq!(got, expected, "v3={v3} buf={buf:02x?} dirty={dirty_hi:#x}");
        }
    }
}

#[test]
fn per_block_store_imm_across_branches_parity() {
    // Reuses the same `ConstInt(1)` / `ConstInt(0)` across multiple blocks so each block's
    // single store lowers to `StoreImm` without breaking register uses in sibling blocks.
    for v3 in active_tiers() {
        let jit = build_and_compile(v3, vec![TypeId::PTR, TypeId::I64, TypeId::I64], |fb| {
            let entry = fb.create_block();
            let b_left = fb.create_block();
            let b_right = fb.create_block();

            fb.switch_to_block(entry);
            let out = fb.param(0);
            let sel = fb.param(1);
            let extra = fb.param(2);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let out1 = fb.ptr_offset(out, c8);
            let is_zero = fb.icmp(ICmpPred::Eq, sel, c0);
            fb.branch(is_zero, b_left, b_right);

            fb.switch_to_block(b_left);
            fb.store(out, c1, 8);
            fb.store(out1, c0, 8);
            let lret = fb.binop(Opcode::Add, InstFlags::NONE, extra, c1);
            fb.ret(&[lret]);

            fb.switch_to_block(b_right);
            fb.store(out, c0, 8);
            fb.store(out1, c1, 8);
            let rret = fb.binop(Opcode::Sub, InstFlags::NONE, extra, c1);
            fb.ret(&[rret]);
        });
        let f = unsafe { jit.as_fn3() };
        for &(sel, extra) in &[(0u64, 41u64), (1, 43), (99, 0)] {
            let mut out = [0xAAAA_AAAA_AAAA_AAAAu64; 2];
            let got = f(out.as_mut_ptr() as u64, sel, extra);
            if sel == 0 {
                assert_eq!(out, [1, 0], "v3={v3}");
                assert_eq!(got, extra.wrapping_add(1), "v3={v3}");
            } else {
                assert_eq!(out, [0, 1], "v3={v3}");
                assert_eq!(got, extra.wrapping_sub(1), "v3={v3}");
            }
        }
    }
}
