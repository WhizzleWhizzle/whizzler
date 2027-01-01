//! Live Windows x86-64 hardware execution parity tests for Batch S7:
//! - Cross-block `AddrOfSlot` / chained `PtrOffset` folding into `VAddr::FrameSlot` & `LeaSlot`
//!   (including regression test ensuring `param(0)` never aliases `InstId(0) = AddrOfSlot(0)`).
//! - `MKind::StoreImm` (`mov [mem], imm`) across `I1`/`I8`/`I16`/`I32`/`I64` boundary values.
//! - Post-regalloc `Edit::Move` + flag-dead `AluRI` (`Add`/`Sub`/`Shl 1..=3`) and `AluRR(Add)`
//!   fusion into single 3-operand `lea` across `I32` and `I64` while keeping source regs live.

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

/// Regression test: `param(0)` has `ValueMeta::def == 0` with `IS_PARAM`; `InstId(0)` is
/// `AddrOfSlot(0)`. Cross-block `resolve_slot_offset` must NEVER confuse `param(0)` with slot 0,
/// while genuinely folding `AddrOfSlot(0)` + chained `PtrOffset` across blocks into `FrameSlot`.
#[test]
fn cross_block_frame_slot_and_param_aliasing_regression() {
    let external_buf: [u64; 4] = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 0x99aa, 0xbbcc];
    for v3 in active_tiers() {
        let jit = build_and_compile(v3, vec![TypeId::PTR, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            let bb_then = fb.create_block();
            let bb_else = fb.create_block();
            let slot = fb.create_slot(32, 8);
            fb.switch_to_block(bb0);
            // InstId(0) is intentionally AddrOfSlot(slot 0)!
            let sp0 = fb.addr_of_slot(slot);
            let k8 = fb.const_int(TypeId::I64, 8);
            let sp8 = fb.ptr_offset(sp0, k8);
            let p_ext = fb.param(0);
            let flag = fb.param(1);
            let c_slot0 = fb.const_int(TypeId::I64, 0xdead_0001);
            let c_slot8 = fb.const_int(TypeId::I64, 0xbeef_0002);
            fb.store(sp0, c_slot0, 8);
            fb.store(sp8, c_slot8, 8);
            let z = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(ICmpPred::Ne, flag, z);
            fb.branch(cond, bb_then, bb_else);

            fb.switch_to_block(bb_then);
            // Cross-block reads from both `p_ext` (param 0!) and `sp0`/`sp8` (FrameSlot folded!).
            let p_ext8 = fb.ptr_offset(p_ext, k8);
            let e0 = fb.load(p_ext, TypeId::I64, 8);
            let e1 = fb.load(p_ext8, TypeId::I64, 8);
            let s0 = fb.load(sp0, TypeId::I64, 8);
            let sp16 = fb.ptr_offset(sp8, k8);
            let c_m1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            fb.store(sp16, c_m1, 8);
            let s16 = fb.load(sp16, TypeId::I64, 8);
            let a = fb.binop(Opcode::Xor, InstFlags::NONE, e0, e1);
            let b = fb.binop(Opcode::Add, InstFlags::NONE, s0, s16);
            let r = fb.binop(Opcode::Xor, InstFlags::NONE, a, b);
            fb.ret(&[r]);

            fb.switch_to_block(bb_else);
            let e0_b = fb.load(p_ext, TypeId::I64, 8);
            let s8 = fb.load(sp8, TypeId::I64, 8);
            let r2 = fb.binop(Opcode::Add, InstFlags::NONE, e0_b, s8);
            fb.ret(&[r2]);
        });
        let f = unsafe { jit.as_fn2() };
        let exp_then = (external_buf[0] ^ external_buf[1]) ^ 0xdead_0001u64.wrapping_add(u64::MAX);
        let exp_else = external_buf[0].wrapping_add(0xbeef_0002);
        assert_eq!(f(external_buf.as_ptr() as u64, 1), exp_then, "then v3={v3}");
        assert_eq!(f(external_buf.as_ptr() as u64, 0), exp_else, "else v3={v3}");
    }
}

/// Tests `MKind::StoreImm` across `I1`/`I8`/`I16`/`I32`/`I64` including sign-extended negatives
/// and high-bit unsigned values (`0xff`, `0x8000`, `i32::MIN`, `-1`).
#[test]
fn store_imm_all_widths_parity() {
    for v3 in active_tiers() {
        let jit = build_and_compile(v3, vec![TypeId::PTR, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let buf = fb.param(0);
            let _unused = fb.param(1);

            let c_i1 = fb.const_int(TypeId::I1, 1);
            let c_i8 = fb.const_int(TypeId::I8, 0xff);
            let c_i16 = fb.const_int(TypeId::I16, 0x8001);
            let c_i32 = fb.const_int(TypeId::I32, 0x8000_1234);
            let c_i64_m1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            let c_i64_min32 = fb.const_int(TypeId::I64, (i32::MIN as i64 as u64) as u128);
            let c_i64_pos = fb.const_int(TypeId::I64, 0x7fff_4321);

            let o1 = fb.const_int(TypeId::I64, 1);
            let o2 = fb.const_int(TypeId::I64, 2);
            let o4 = fb.const_int(TypeId::I64, 4);
            let o8 = fb.const_int(TypeId::I64, 8);
            let o16 = fb.const_int(TypeId::I64, 16);
            let o24 = fb.const_int(TypeId::I64, 24);

            let p1 = fb.ptr_offset(buf, o1);
            let p2 = fb.ptr_offset(buf, o2);
            let p4 = fb.ptr_offset(buf, o4);
            let p8 = fb.ptr_offset(buf, o8);
            let p16 = fb.ptr_offset(buf, o16);
            let p24 = fb.ptr_offset(buf, o24);

            fb.store(buf, c_i1, 1);
            fb.store(p1, c_i8, 1);
            fb.store(p2, c_i16, 2);
            fb.store(p4, c_i32, 4);
            fb.store(p8, c_i64_m1, 8);
            fb.store(p16, c_i64_min32, 8);
            fb.store(p24, c_i64_pos, 8);

            let r = fb.load(p8, TypeId::I64, 8);
            fb.ret(&[r]);
        });
        let f = unsafe { jit.as_fn2() };
        let mut raw = [0xAAu8; 32];
        let ret = f(raw.as_mut_ptr() as u64, 0);
        assert_eq!(ret, u64::MAX, "v3={v3}");
        assert_eq!(raw[0], 1, "i1 v3={v3}");
        assert_eq!(raw[1], 0xff, "i8 v3={v3}");
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 0x8001, "i16 v3={v3}");
        assert_eq!(
            u32::from_le_bytes(raw[4..8].try_into().unwrap()),
            0x8000_1234,
            "i32 v3={v3}"
        );
        assert_eq!(
            u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            u64::MAX,
            "i64 -1 v3={v3}"
        );
        assert_eq!(
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            i32::MIN as i64 as u64,
            "i64 i32::MIN v3={v3}"
        );
        assert_eq!(
            u64::from_le_bytes(raw[24..32].try_into().unwrap()),
            0x7fff_4321,
            "i64 pos v3={v3}"
        );
    }
}

/// Tests post-regalloc `Edit::Move` + flag-dead `AluRI` (`Shl 1|2|3`, `Add`, `Sub`) and
/// `AluRR(Add)` fusion into 3-operand `lea` while keeping source values live across all ops.
#[test]
fn fused_use_move_lea_32_and_64_parity() {
    let vals: &[u64] = &[
        0,
        1,
        7,
        0x41,
        0x7fff_ffff,
        0x8000_0000,
        0x1234_5678_9abc_def0,
        u64::MAX,
    ];
    for v3 in active_tiers() {
        let jit = build_and_compile(v3, vec![TypeId::I64, TypeId::I64, TypeId::I64], |fb| {
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let y = fb.param(1);
            let z = fb.param(2);

            // Keep `x` live across Shl 2, Shl 3, Add(x, y), Add(x, z), and 32-bit Sub/Shl/Add.
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let sh2 = fb.binop(Opcode::Shl, InstFlags::NONE, x, c2);
            let sh3 = fb.binop(Opcode::Shl, InstFlags::NONE, x, c3);
            let sxy = fb.binop(Opcode::Add, InstFlags::NONE, x, y);
            let sxz = fb.binop(Opcode::Add, InstFlags::NONE, x, z);

            let x32 = fb.cast(Opcode::Trunc, x, TypeId::I32);
            let y32 = fb.cast(Opcode::Trunc, y, TypeId::I32);
            let k41 = fb.const_int(TypeId::I32, 0x41);
            let k2_32 = fb.const_int(TypeId::I32, 2);
            let d32 = fb.sub(x32, k41);
            let s32 = fb.binop(Opcode::Shl, InstFlags::NONE, x32, k2_32);
            let a32 = fb.binop(Opcode::Add, InstFlags::NONE, x32, y32);
            let m32 = fb.binop(Opcode::Xor, InstFlags::NONE, d32, s32);
            let m32b = fb.binop(Opcode::Xor, InstFlags::NONE, m32, a32);
            let m64 = fb.cast(Opcode::ZExt, m32b, TypeId::I64);

            let t1 = fb.binop(Opcode::Xor, InstFlags::NONE, sh2, sh3);
            let t2 = fb.binop(Opcode::Xor, InstFlags::NONE, sxy, sxz);
            let t3 = fb.binop(Opcode::Xor, InstFlags::NONE, t1, t2);
            let t4 = fb.binop(Opcode::Xor, InstFlags::NONE, t3, m64);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, t4, x);
            fb.ret(&[out]);
        });
        let f = unsafe { jit.as_fn3() };
        for &x in vals {
            for &y in &[0u64, 5, 0xffff_ffff_ffff_fffe] {
                let z = 0x1234_5678u64;
                let sh2 = x.wrapping_shl(2);
                let sh3 = x.wrapping_shl(3);
                let sxy = x.wrapping_add(y);
                let sxz = x.wrapping_add(z);
                let x32 = x as u32;
                let y32 = y as u32;
                let m32 = x32.wrapping_sub(0x41) ^ x32.wrapping_shl(2) ^ x32.wrapping_add(y32);
                let expected = (sh2 ^ sh3 ^ sxy ^ sxz ^ (m32 as u64)).wrapping_add(x);
                assert_eq!(f(x, y, z), expected, "lea_fuse v3={v3} x={x:#x} y={y:#x}");
            }
        }
    }
}
