//! Live Win64 JIT parity & codegen assertions for Batch S12 x86-64 optimizations:
//! - Dead-result `AtomicRmw(Add|Sub|And|Or|Xor)` -> single `lock <alu> [base+disp], imm/reg`
//!   (no `lock cmpxchg` CAS loop, no `lea`),
//! - `Switch` on `Load(I8)` with unsigned cases: zero `movsx`, direct `test`/`cmp`+`je` for
//!   4-case switches inside loops (no jump table), and signed preservation for `-1` (`0xFF`),
//! - `I16` `Xor(VecMovemask, 0xFFFF) != 0` flag reuse (no redundant `test` after `xor`).

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use wz_ir::{
    AtomicOrder, AtomicRmwOp, FunctionBuilder, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId,
    verify_module,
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

    unsafe fn as_ptr_fn(&self) -> extern "win64" fn(*mut u64, u64) -> u64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    unsafe fn as_slice_fn(&self) -> extern "win64" fn(*const u8, usize) -> u64 {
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

#[test]
fn dead_result_atomic_rmw_lowers_to_single_lock_alu_without_cmpxchg() {
    let code = compile_win64(
        "atomic_dead_ops",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let base = fb.param(0);
            let dyn_v = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c16 = fb.const_int(TypeId::I64, 16);
            let p2 = fb.ptr_offset(base, c16);
            let neg3 = fb.const_int(TypeId::I64, (!2u64) as u128);
            let _ = fb.atomic_rmw(AtomicRmwOp::And, p2, neg3, 8, AtomicOrder::AcqRel);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(base, c8);
            let _ = fb.atomic_rmw(AtomicRmwOp::Or, p1, dyn_v, 8, AtomicOrder::AcqRel);
            let c5 = fb.const_int(TypeId::I64, 5);
            let _ = fb.atomic_rmw(AtomicRmwOp::Add, base, c5, 8, AtomicOrder::AcqRel);
            let r = fb.load(p2, TypeId::I64, 8);
            fb.ret(&[r]);
        },
    );
    // Must emit `lock` (`0xF0`) ALU ops and ZERO `lock cmpxchg` (`0F B1`).
    assert!(code.contains(&0xF0), "expected LOCK prefix in {code:02x?}");
    assert!(
        !code.windows(2).any(|w| w == [0x0F, 0xB1]),
        "dead-result atomic_rmw must not emit cmpxchg CAS loop: {code:02x?}"
    );
    let jit = JitCode::from_bytes(&code);
    let f = unsafe { jit.as_ptr_fn() };
    let mut buf = [10u64, 0x100u64, 0xFFu64];
    let ret = f(buf.as_mut_ptr(), 0x24);
    assert_eq!(buf[0], 15);
    assert_eq!(buf[1], 0x124);
    assert_eq!(buf[2], 0xFD);
    assert_eq!(ret, 0xFD);
}

#[test]
fn loop_4case_u8_switch_uses_direct_branches_and_elides_movsx() {
    let code = compile_win64(
        "scan_4case",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let ptr = fb.param(0);
            let len = fb.param(1);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let c1 = fb.create_block();
            let c2 = fb.create_block();
            let c3 = fb.create_block();
            let def_bb = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, len);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i);
            let b = fb.load(p, TypeId::I8, 1);
            fb.switch(b, def_bb, vec![(0, latch), (1, c1), (2, c2), (3, c3)]);

            fb.switch_to_block(c1);
            let k1 = fb.const_int(TypeId::I64, 10);
            let a1 = fb.add(acc, k1);
            fb.jump(latch);

            fb.switch_to_block(c2);
            let k2 = fb.const_int(TypeId::I64, 100);
            let a2 = fb.add(acc, k2);
            fb.jump(latch);

            fb.switch_to_block(c3);
            let k3 = fb.const_int(TypeId::I64, 1000);
            let a3 = fb.add(acc, k3);
            fb.jump(latch);

            fb.switch_to_block(def_bb);
            let kd = fb.const_int(TypeId::I64, 1);
            let ad = fb.add(acc, kd);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, next_acc) = fb.phi(
                TypeId::I64,
                &[(body, acc), (c1, a1), (c2, a2), (c3, a3), (def_bb, ad)],
            );
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(i_phi, latch, next_i);
            fb.add_phi_incoming(acc_phi, latch, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
        },
    );
    // Must not emit `movsx r64, r8` (`0F BE`) or indirect jump `jmp r10` (`41 FF E2`).
    assert!(
        !code.windows(2).any(|w| w == [0x0F, 0xBE]),
        "unsigned Load(I8) switch must not emit movsx: {code:02x?}"
    );
    assert!(
        !code.windows(3).any(|w| w == [0x41, 0xFF, 0xE2]),
        "4-case loop switch must not emit indirect jump table: {code:02x?}"
    );

    let jit = JitCode::from_bytes(&code);
    let f = unsafe { jit.as_slice_fn() };
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    // 0 -> +0, 1 -> +10, 2 -> +100, 3 -> +1000, remaining 252 bytes -> +1 each.
    assert_eq!(f(all_bytes.as_ptr(), all_bytes.len()), 10 + 100 + 1000 + 252);
}

#[test]
fn signed_u8_switch_with_eof_ff_keeps_exact_semantics() {
    let code = compile_win64(
        "switch_eof",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let ptr = fb.param(0);
            let _len = fb.param(1);
            let entry = fb.create_block();
            let b_eof = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b_def = fb.create_block();
            fb.switch_to_block(entry);
            let b = fb.load(ptr, TypeId::I8, 1);
            fb.switch(b, b_def, vec![(0xFF, b_eof), (0, b0), (1, b1)]);
            fb.switch_to_block(b_eof);
            let r_eof = fb.const_int(TypeId::I64, 99);
            fb.ret(&[r_eof]);
            fb.switch_to_block(b0);
            let r0 = fb.const_int(TypeId::I64, 10);
            fb.ret(&[r0]);
            fb.switch_to_block(b1);
            let r1 = fb.const_int(TypeId::I64, 20);
            fb.ret(&[r1]);
            fb.switch_to_block(b_def);
            let rd = fb.const_int(TypeId::I64, 7);
            fb.ret(&[rd]);
        },
    );
    let jit = JitCode::from_bytes(&code);
    let f = unsafe { jit.as_slice_fn() };
    for b in 0u8..=255 {
        let expected = match b {
            0xFF => 99,
            0 => 10,
            1 => 20,
            _ => 7,
        };
        assert_eq!(f(&b, 1), expected, "byte {b}");
    }
}

#[test]
fn i16_xor_movemask_reuses_zf_without_redundant_test() {
    let code = compile_win64(
        "movemask_xor_zf",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        true,
        |fb| {
            let ptr = fb.param(0);
            let _unused = fb.param(1);
            let entry = fb.create_block();
            let hit = fb.create_block();
            let miss = fb.create_block();
            fb.switch_to_block(entry);
            let v = fb.load(ptr, TypeId::V128_I8, 1);
            let mask = fb.vec_movemask(v, TypeId::I16);
            let all = fb.const_int(TypeId::I16, 0xFFFF);
            let inv = fb.binop(Opcode::Xor, InstFlags::NONE, mask, all);
            let z = fb.const_int(TypeId::I16, 0);
            let ne = fb.icmp(ICmpPred::Ne, inv, z);
            fb.branch(ne, hit, miss);
            fb.switch_to_block(hit);
            let iz = fb.cast(Opcode::ZExt, inv, TypeId::I64);
            fb.ret(&[iz]);
            fb.switch_to_block(miss);
            let r0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[r0]);
        },
    );
    // Must not emit `test reg, reg` (`85`) right after `xor reg, 0xFFFF` (`81 F? FF FF 00 00`).
    let xor_pos = code
        .windows(4)
        .position(|w| w == [0xFF, 0xFF, 0x00, 0x00])
        .expect("expected xor imm32 0xFFFF");
    let after = &code[xor_pos + 4..];
    assert!(
        !after.starts_with(&[0x45, 0x85]) && !after.starts_with(&[0x85]),
        "redundant test after xor r32, 0xFFFF must be elided: {after:02x?}"
    );

    let jit = JitCode::from_bytes(&code);
    let f = unsafe { jit.as_slice_fn() };
    let all_neg = [0x80u8; 16];
    assert_eq!(f(all_neg.as_ptr(), 16), 0);
    let mut one_pos = [0x80u8; 16];
    one_pos[5] = 0x01;
    assert_eq!(f(one_pos.as_ptr(), 16), 1 << 5);
}

#[test]
fn vec_movemask_inverted_ne_and_trunc_and_mask_reuse_zf() {
    // 1. `VecMovemask(ICmp(Ne, v, 0))` lowers to `vpcmpeqb + vpmovmskb + xor r32, 0xFFFF`;
    //    testing `mask != 0` must reuse `ZF` from `xor` with no redundant `test`.
    let code_mm = compile_win64(
        "movemask_ne_zf",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        true,
        |fb| {
            let ptr = fb.param(0);
            let _unused = fb.param(1);
            let entry = fb.create_block();
            let hit = fb.create_block();
            let miss = fb.create_block();
            fb.switch_to_block(entry);
            let v = fb.load(ptr, TypeId::V128_I8, 1);
            let vz = fb.const_vec(TypeId::V128_I8, &[0u8; 16]);
            let ne_v = fb.icmp(ICmpPred::Ne, v, vz);
            let mask = fb.vec_movemask(ne_v, TypeId::I16);
            let z16 = fb.const_int(TypeId::I16, 0);
            let any_hit = fb.icmp(ICmpPred::Ne, mask, z16);
            fb.branch(any_hit, hit, miss);
            fb.switch_to_block(hit);
            let iz = fb.cast(Opcode::ZExt, mask, TypeId::I64);
            fb.ret(&[iz]);
            fb.switch_to_block(miss);
            let r0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[r0]);
        },
    );
    let xor_pos = code_mm
        .windows(4)
        .position(|w| w == [0xFF, 0xFF, 0x00, 0x00])
        .expect("expected xor imm32 0xFFFF");
    let after = &code_mm[xor_pos + 4..];
    assert!(
        !after.starts_with(&[0x45, 0x85]) && !after.starts_with(&[0x85]),
        "redundant test after inverted VecMovemask xor must be elided: {after:02x?}"
    );
    let jit_mm = JitCode::from_bytes(&code_mm);
    let f_mm = unsafe { jit_mm.as_slice_fn() };
    assert_eq!(f_mm([0u8; 16].as_ptr(), 16), 0);
    let mut one_nz = [0u8; 16];
    one_nz[9] = 42;
    assert_eq!(f_mm(one_nz.as_ptr(), 16), 1 << 9);

    // 2. `Trunc(And(x: I64, 0x3FF), I32) == 0` must reuse `ZF` from `and r64, 0x3FF`.
    let code_tr = compile_win64(
        "trunc_and_zf",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        false,
        |fb| {
            let _ptr = fb.param(0);
            let x = fb.param(1);
            let entry = fb.create_block();
            let hit = fb.create_block();
            let miss = fb.create_block();
            fb.switch_to_block(entry);
            let c3ff = fb.const_int(TypeId::I64, 0x3FF);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, x, c3ff);
            let tr = fb.cast(Opcode::Trunc, masked, TypeId::I32);
            let z32 = fb.const_int(TypeId::I32, 0);
            let eq0 = fb.icmp(ICmpPred::Eq, tr, z32);
            fb.branch(eq0, miss, hit);
            fb.switch_to_block(hit);
            let r = fb.cast(Opcode::ZExt, tr, TypeId::I64);
            fb.ret(&[r]);
            fb.switch_to_block(miss);
            let r0 = fb.const_int(TypeId::I64, 999);
            fb.ret(&[r0]);
        },
    );
    let and_pos = code_tr
        .windows(4)
        .position(|w| w == [0xFF, 0x03, 0x00, 0x00])
        .expect("expected and imm32 0x3FF");
    let after_and = &code_tr[and_pos + 4..];
    assert!(
        !after_and.starts_with(&[0x85])
            && !after_and.starts_with(&[0x45, 0x85])
            && !after_and.starts_with(&[0x48, 0x85]),
        "redundant test after and r64, 0x3FF + trunc i32 must be elided: {after_and:02x?}"
    );
    let jit_tr = JitCode::from_bytes(&code_tr);
    let f_tr = unsafe { jit_tr.as_slice_fn() };
    assert_eq!(f_tr(std::ptr::null(), 0xFFFF_FC00), 999);
    assert_eq!(f_tr(std::ptr::null(), 0xFFFF_FC07), 7);
    assert_eq!(f_tr(std::ptr::null(), 0x1_0000_0000), 999);
}
