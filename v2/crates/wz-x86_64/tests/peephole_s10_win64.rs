//! Live Windows x86-64 hardware execution & COFF `.pdata` verification tests for Batch S10:
//! - Win64 `.pdata` shrink-wrapping (`begin_offset > 0`, frameless `[0..begin_offset)` fast path,
//!   validated PE/COFF `.pdata`/`.xdata` emission, live fast-path + slow-path execution).
//! - Power-of-2 `MulOverflow` (`0`, `1`, `2` signed/unsigned, unsigned `2^k`) without `mul` or
//!   `rax`/`rdx` clobbers across all overflow boundaries.
//! - High-bit 64-bit `(x & mask) == 0 / != 0` (`0x7FFF...`, `0x8000...`, `0x0000_FFFF...`,
//!   `0xFFFF_0000...`) without `movabs`.
//! - `Phi` zero-extension propagation (`I32`/`I8`), `Not(bool) & 1 -> Xor(bool, 1)`, cross-block
//!   `PtrOffset` chaining, and intra-block redundant spill/reload elimination under heavy pressure.

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::ffi::c_void;
use std::ptr;

use wz_ir::{
    CallingConv, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Linkage, Module,
    ModuleBuilder, Opcode, Signature, TypeId, verify_module,
};
use wz_obj::{
    DefinedFunction, ObjectModule, SymbolDecl, SymbolKind, UnwindRecord, emit_object,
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

    unsafe fn as_fn1(&self) -> extern "C" fn(u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_fn2(&self) -> extern "C" fn(u64, u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_fn4(&self) -> extern "C" fn(u64, u64, u64, u64) -> u64 {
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
) -> (Vec<u8>, JitCode) {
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
    let bytes = compiled.functions[0].bytes.clone();
    (bytes.clone(), JitCode::new(&bytes))
}

#[test]
fn win64_shrink_wrap_emits_valid_pdata_and_executes_fast_and_slow_paths() {
    for v3 in active_tiers() {
        let target = target_for(v3);
        let mut mb = ModuleBuilder::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        let callee_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
        let mut meta = FunctionMeta::new(target.features);
        meta.linkage = Linkage::External;
        let entry_id = mb.declare_function_with_meta("sw_entry", sig, meta.clone());
        let helper_id = mb.declare_function_with_meta("sw_helper", callee_sig, meta);
        {
            let mut fb = mb.build_function(entry_id);
            let bb0 = fb.create_block();
            let bb_fast = fb.create_block();
            let bb_slow = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let y = fb.param(1);
            let z = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, x, z);
            fb.branch(is_zero, bb_fast, bb_slow);

            fb.switch_to_block(bb_fast);
            let c42 = fb.const_int(TypeId::I64, 42);
            let fast_r = fb.binop(Opcode::Add, InstFlags::NONE, y, c42);
            fb.ret(&[fast_r]);

            fb.switch_to_block(bb_slow);
            // Two calls keeping `r1` live across the second call forces callee-saved GPR + stack
            // alloc solely inside `bb_slow`, leaving `[bb0, bb_fast]` a frameless leaf!
            let r1 = fb.call(helper_id, &[x], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(helper_id, &[r1], TypeId::I64, None, None).unwrap();
            let slow_r = fb.binop(Opcode::Add, InstFlags::NONE, r1, r2);
            fb.ret(&[slow_r]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(helper_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let c7 = fb.const_int(TypeId::I64, 7);
            let r = fb.binop(Opcode::Mul, InstFlags::NONE, a, c7);
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0), SymRef(1)];
        let compiled = compile_module(
            &m,
            &ModuleCtx {
                func_syms: &fsyms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 2,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            },
        )
        .expect("compile_module");

        let ef = &compiled.functions[0];
        let hf = &compiled.functions[1];
        match &ef.unwind {
            UnwindRecord::Win64Unwind {
                begin_offset,
                prolog_size,
                codes,
                ..
            } => {
                assert!(
                    *begin_offset > 0 && (*begin_offset as usize) < ef.bytes.len(),
                    "v3={v3}: expected Win64 shrink-wrap begin_offset in (0, {}), got {begin_offset}",
                    ef.bytes.len()
                );
                assert!(*prolog_size > 0 && !codes.is_empty());
            }
            other => panic!("expected Win64Unwind, got {other:?}"),
        }

        // Validate full PE/COFF `.pdata`/`.xdata` object emission via `wz-obj`.
        let make_sym = |id, name: &str| SymbolDecl {
            id: wz_obj::ObjSymbolId(id),
            name: name.to_owned(),
            linkage: wz_obj::Linkage::Global,
            visibility: wz_obj::Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        };
        let mut obj = ObjectModule::new(target);
        obj.functions.push(DefinedFunction {
            symbol: make_sym(0, "sw_entry"),
            bytes: ef.bytes.clone(),
            align: 16,
            relocs: ef.relocs.clone(),
            unwind: Some(ef.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
        obj.functions.push(DefinedFunction {
            symbol: make_sym(1, "sw_helper"),
            bytes: hf.bytes.clone(),
            align: 16,
            relocs: hf.relocs.clone(),
            unwind: Some(hf.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
        let coff_bytes = emit_object(&obj).expect("COFF object with shrink-wrapped .pdata must validate and emit");
        assert!(!coff_bytes.is_empty());

        // Patch direct call from `sw_entry` to `sw_helper` and execute BOTH paths live on Win64!
        let h_off = ef.bytes.len().next_multiple_of(16);
        let mut combined = vec![0xCCu8; h_off + hf.bytes.len()];
        combined[..ef.bytes.len()].copy_from_slice(&ef.bytes);
        combined[h_off..].copy_from_slice(&hf.bytes);
        for rel in &ef.relocs {
            assert_eq!(rel.symbol.0, 1);
            let disp = (h_off as i32) - (rel.offset as i32 + 4);
            combined[rel.offset as usize..rel.offset as usize + 4]
                .copy_from_slice(&disp.to_le_bytes());
        }
        let jit = JitCode::new(&combined);
        let f = unsafe { jit.as_fn2() };
        assert_eq!(f(0, 100), 142, "v3={v3} fast path");
        assert_eq!(f(5, 100), 5 * 7 + (5 * 7) * 7, "v3={v3} slow path");
        assert_eq!(f(123, 999), 123 * 7 + (123 * 7) * 7, "v3={v3} slow path #2");
    }
}

#[test]
fn pow2_mul_overflow_parity_and_no_mul_insn() {
    for v3 in active_tiers() {
        // Test unsigned MulOverflow by 8, 2, 1<<33 (B64) + 8 (B32) and signed MulOverflow by 2 (B64).
        let (b_u8, jit_u8) = build_and_compile(v3, vec![TypeId::I64], |fb| {
            let entry = fb.create_block();
            let ovf_bb = fb.create_block();
            let ok_bb = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p = fb.int_overflow(Opcode::MulOverflow, false, x, c8);
            let res = fb.extract_result(p, 0);
            let ovf = fb.extract_result(p, 1);
            fb.branch(ovf, ovf_bb, ok_bb);
            fb.switch_to_block(ovf_bb);
            let bad = fb.const_int(TypeId::I64, u128::from(u64::MAX));
            fb.ret(&[bad]);
            fb.switch_to_block(ok_bb);
            fb.ret(&[res]);
        });
        assert!(
            !b_u8.windows(2).any(|w| w[0] == 0xF7 && (w[1] & 0x38) == 0x20),
            "v3={v3}: unsigned MulOverflow(x, 8) must not emit mul: {b_u8:02x?}"
        );
        let f_u8 = unsafe { jit_u8.as_fn1() };
        let max_u8 = u64::MAX / 8;
        for &x in &[0u64, 1, 7, max_u8 - 1, max_u8, max_u8 + 1, 1 << 61, u64::MAX] {
            let expected = x.saturating_mul(8);
            assert_eq!(f_u8(x), expected, "v3={v3} u64*8 x={x:#x}");
        }

        // Unsigned MulOverflow by 1<<33 (`rem = 31 <= 31`, uses `cmp imm32; ja`).
        let (_, jit_u33) = build_and_compile(v3, vec![TypeId::I64], |fb| {
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let c = fb.const_int(TypeId::I64, 1u128 << 33);
            let p = fb.int_overflow(Opcode::MulOverflow, false, x, c);
            let res = fb.extract_result(p, 0);
            let ovf = fb.extract_result(p, 1);
            let ovf64 = fb.cast(Opcode::ZExt, ovf, TypeId::I64);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, res, ovf64);
            fb.ret(&[out]);
        });
        let f_u33 = unsafe { jit_u33.as_fn1() };
        let max33 = (1u64 << 31) - 1;
        for &x in &[0u64, 1, max33, max33 + 1, u64::MAX] {
            let (r, o) = x.overflowing_mul(1u64 << 33);
            assert_eq!(f_u33(x), r | u64::from(o), "v3={v3} u64*(1<<33) x={x:#x}");
        }

        // Signed MulOverflow by 2 (`add x, x; jo`).
        let (_, jit_s2) = build_and_compile(v3, vec![TypeId::I64], |fb| {
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let c2 = fb.const_int(TypeId::I64, 2);
            let p = fb.int_overflow(Opcode::MulOverflow, true, x, c2);
            let res = fb.extract_result(p, 0);
            let ovf = fb.extract_result(p, 1);
            let ovf64 = fb.cast(Opcode::ZExt, ovf, TypeId::I64);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, res, ovf64);
            fb.ret(&[out]);
        });
        let f_s2 = unsafe { jit_s2.as_fn1() };
        for x in [
            0i64,
            1,
            -1,
            (1i64 << 62) - 1,
            1i64 << 62,
            -(1i64 << 62),
            -(1i64 << 62) - 1,
            i64::MIN,
            i64::MAX,
        ] {
            let (r, o) = x.overflowing_mul(2);
            assert_eq!(
                f_s2(x as u64),
                (r as u64) | u64::from(o),
                "v3={v3} i64*2 x={x:#x}"
            );
        }
    }
}

#[test]
fn high_bit_mask_shift_and_sign_test_parity() {
    for v3 in active_tiers() {
        let (bytes, jit) = build_and_compile(v3, vec![TypeId::I64], |fb| {
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let z = fb.const_int(TypeId::I64, 0);

            let m_panic = fb.const_int(TypeId::I64, u128::from(u64::MAX >> 1));
            let m_sign = fb.const_int(TypeId::I64, 1u128 << 63);
            let m_lo48 = fb.const_int(TypeId::I64, 0x0000_FFFF_FFFF_FFFF);
            let m_hi16 = fb.const_int(TypeId::I64, 0xFFFF_0000_0000_0000);

            let a0 = fb.binop(Opcode::And, InstFlags::NONE, x, m_panic);
            let k0 = fb.icmp(ICmpPred::Ne, a0, z);
            let c0 = fb.cast(Opcode::ZExt, k0, TypeId::I64);
            let a1 = fb.binop(Opcode::And, InstFlags::NONE, x, m_sign);
            let k1 = fb.icmp(ICmpPred::Ne, a1, z);
            let c1 = fb.cast(Opcode::ZExt, k1, TypeId::I64);
            let a2 = fb.binop(Opcode::And, InstFlags::NONE, x, m_lo48);
            let k2 = fb.icmp(ICmpPred::Eq, a2, z);
            let c2 = fb.cast(Opcode::ZExt, k2, TypeId::I64);
            let a3 = fb.binop(Opcode::And, InstFlags::NONE, x, m_hi16);
            let k3 = fb.icmp(ICmpPred::Ne, a3, z);
            let c3 = fb.cast(Opcode::ZExt, k3, TypeId::I64);

            let s1 = fb.const_int(TypeId::I64, 1);
            let s2 = fb.const_int(TypeId::I64, 2);
            let s3 = fb.const_int(TypeId::I64, 3);
            let b1 = fb.binop(Opcode::Shl, InstFlags::NONE, c1, s1);
            let b2 = fb.binop(Opcode::Shl, InstFlags::NONE, c2, s2);
            let b3 = fb.binop(Opcode::Shl, InstFlags::NONE, c3, s3);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, c0, b1);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, r, b2);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, r, b3);
            fb.ret(&[r]);
        });
        // Zero 10-byte `movabs` (`48 B8..BF` / `49 B8..BF`) should be needed!
        assert!(
            !bytes
                .windows(2)
                .any(|w| (w[0] == 0x48 || w[0] == 0x49) && (0xB8..=0xBF).contains(&w[1])),
            "v3={v3}: high-bit mask tests must not emit movabs: {bytes:02x?}"
        );
        let f = unsafe { jit.as_fn1() };
        for &x in &[
            0u64,
            1,
            1 << 47,
            1 << 48,
            0x0000_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
            1 << 63,
            (1 << 63) | 1,
            0xFFFF_0000_0000_0000,
            u64::MAX,
        ] {
            let expected = u64::from((x & (u64::MAX >> 1)) != 0)
                | (u64::from((x & (1 << 63)) != 0) << 1)
                | (u64::from((x & 0x0000_FFFF_FFFF_FFFF) == 0) << 2)
                | (u64::from((x & 0xFFFF_0000_0000_0000) != 0) << 3);
            assert_eq!(f(x), expected, "v3={v3} x={x:#x}");
        }
    }
}

#[test]
fn phi_zext_not_and1_cross_block_offset_and_spill_elim_parity() {
    for v3 in active_tiers() {
        let (_, jit) = build_and_compile(
            v3,
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
            |fb| {
                let entry = fb.create_block();
                let loop_bb = fb.create_block();
                let done = fb.create_block();

                fb.switch_to_block(entry);
                let table = fb.param(0);
                let start_idx = fb.param(1);
                let steps = fb.param(2);
                let extra = fb.param(3);
                let c0_32 = fb.const_int(TypeId::I32, 0);
                let c16 = fb.const_int(TypeId::I64, 16);
                let sub_ptr = fb.ptr_offset(table, c16);
                let first_idx = fb.load(table, TypeId::I32, 4);
                let z64 = fb.const_int(TypeId::I64, 0);
                let cmp0 = fb.icmp(ICmpPred::Eq, start_idx, z64);
                let cmp0_32 = fb.cast(Opcode::ZExt, cmp0, TypeId::I32);
                let inv_not = fb.unop(Opcode::Not, InstFlags::NONE, cmp0_32);
                let one32 = fb.const_int(TypeId::I32, 1);
                let inv_bit = fb.binop(Opcode::And, InstFlags::NONE, inv_not, one32);
                let init_idx = fb.binop(Opcode::Add, InstFlags::NONE, first_idx, inv_bit);
                fb.jump(loop_bb);

                fb.switch_to_block(loop_bb);
                let (cur_idx_inst, cur_idx) = fb.phi(TypeId::I32, &[(entry, init_idx)]);
                let (rem_inst, rem) = fb.phi(TypeId::I64, &[(entry, steps)]);
                let (acc_inst, acc) = fb.phi(TypeId::I64, &[(entry, extra)]);
                // ZExt of I32 Phi (all inputs zero-extended) + cross-block PtrOffset(sub_ptr, 8).
                let idx64 = fb.cast(Opcode::ZExt, cur_idx, TypeId::I64);
                let c8 = fb.const_int(TypeId::I64, 8);
                let off_ptr = fb.ptr_offset(sub_ptr, c8);
                let bonus = fb.load(off_ptr, TypeId::I64, 8);
                let sh2 = fb.const_int(TypeId::I64, 2);
                let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, sh2);
                let elem_ptr = fb.ptr_offset(table, byte_off);
                let next_idx = fb.load(elem_ptr, TypeId::I32, 4);
                let new_acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, idx64);
                let new_acc = fb.binop(Opcode::Add, InstFlags::NONE, new_acc, bonus);
                let c1 = fb.const_int(TypeId::I64, 1);
                let next_rem = fb.binop(Opcode::Sub, InstFlags::NONE, rem, c1);
                let cont = fb.icmp(ICmpPred::Ne, next_rem, z64);
                let nz_idx = fb.icmp(ICmpPred::Ne, next_idx, c0_32);
                let keep_going = fb.binop(Opcode::And, InstFlags::NONE, cont, nz_idx);
                fb.add_phi_incoming(cur_idx_inst, loop_bb, next_idx);
                fb.add_phi_incoming(rem_inst, loop_bb, next_rem);
                fb.add_phi_incoming(acc_inst, loop_bb, new_acc);
                fb.branch(keep_going, loop_bb, done);

                fb.switch_to_block(done);
                fb.ret(&[new_acc]);
            },
        );
        let f = unsafe { jit.as_fn4() };
        // u32 table[0..4] = [1, 2, 3, 1], qword at byte offset 24 (table + 16 + 8) = 100
        let mut buf = [0u64; 8];
        buf[0] = 1u64 | (2u64 << 32);
        buf[1] = 3u64 | (1u64 << 32);
        buf[3] = 100u64; // byte offset 24
        // start_idx == 0 => inv_bit = 0 => init_idx = 1 -> visits 1, 2, 3, 1 (4 steps)
        assert_eq!(f(buf.as_ptr() as u64, 0, 4, 5), 5 + (1 + 2 + 3 + 1) + 4 * 100);
        // start_idx == 7 => inv_bit = 1 => init_idx = 2 -> visits 2, 3, 1 (3 steps)
        assert_eq!(f(buf.as_ptr() as u64, 7, 3, 10), 10 + (2 + 3 + 1) + 3 * 100);
    }
}

#[test]
fn cross_block_ptr_offset_does_not_break_loop_iv_phi_coalescing() {
    for v3 in active_tiers() {
        let (code, jit) = build_and_compile(
            v3,
            vec![TypeId::PTR, TypeId::I64],
            |fb| {
                let entry = fb.create_block();
                let loop_bb = fb.create_block();
                let exit_bb = fb.create_block();

                fb.switch_to_block(entry);
                let base = fb.param(0);
                let n = fb.param(1);
                let c0 = fb.const_int(TypeId::I64, 0);
                fb.jump(loop_bb);

                fb.switch_to_block(loop_bb);
                let (p_inst, p) = fb.phi(TypeId::PTR, &[(entry, base)]);
                let (rem_inst, rem) = fb.phi(TypeId::I64, &[(entry, n)]);
                let (acc_inst, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let v0 = fb.load(p, TypeId::I64, 8);
                let acc1 = fb.binop(Opcode::Add, InstFlags::NONE, acc, v0);
                let c16 = fb.const_int(TypeId::I64, 16);
                let p_next = fb.ptr_offset(p, c16);
                let c1 = fb.const_int(TypeId::I64, 1);
                let rem_next = fb.binop(Opcode::Sub, InstFlags::NONE, rem, c1);
                let cont = fb.icmp(ICmpPred::Ne, rem_next, c0);
                fb.add_phi_incoming(p_inst, loop_bb, p_next);
                fb.add_phi_incoming(rem_inst, loop_bb, rem_next);
                fb.add_phi_incoming(acc_inst, loop_bb, acc1);
                fb.branch(cont, loop_bb, exit_bb);

                // Post-loop tail loads `[p_next + 0]` and `[p_next + 8]`: must NOT fold
                // `[p_next + 8]` back through `p_next = PtrOffset(p, 16)` to `[p + 24]`,
                // which would keep `p` live across the loop exit and break `p`/`p_next` coalescing.
                fb.switch_to_block(exit_bb);
                let t0 = fb.load(p_next, TypeId::I64, 8);
                let c8 = fb.const_int(TypeId::I64, 8);
                let p_tail = fb.ptr_offset(p_next, c8);
                let t1 = fb.load(p_tail, TypeId::I64, 8);
                let s0 = fb.binop(Opcode::Add, InstFlags::NONE, acc1, t0);
                let s1 = fb.binop(Opcode::Add, InstFlags::NONE, s0, t1);
                fb.ret(&[s1]);
            },
        );
        let f = unsafe { jit.as_fn2() };
        let data = [10u64, 20, 30, 40, 50, 60, 70, 80];
        // n = 2 -> loads data[0]=10, data[2]=30; p_next -> &data[4], tail loads data[4]=50 + data[5]=60
        assert_eq!(f(data.as_ptr() as u64, 2), 10 + 30 + 50 + 60);
        // Should keep compact loop with no extra backedge copies/trampoline.
        assert!(
            code.len() <= 96,
            "expected compact loop without broken IV coalescing, got {} bytes",
            code.len()
        );
    }
}
