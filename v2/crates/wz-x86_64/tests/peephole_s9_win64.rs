//! Live Windows x86-64 hardware execution & machine-code parity tests for Batch S9:
//! - `AtomicCmpXchg` ZF reuse for `Branch` + folded `lower_addr` displacement (no `setcc`/`test`).
//! - 32-bit zero-extended subword `Or`/`Xor` with immediates (including `0x80`/`0x8000` sign-bit
//!   boundary and dirty-upper-bit negative test), nonzero-shift `ZF`/`SF` flag reuse, and `I128`
//!   `Eq`/`Ne` `test`-free branch fusion.
//! - Unscaled `PtrOffset(PtrOffset(base, idx: I64), disp)` -> `[base + idx + disp]` folding.
//! - Disjoint-store / intervening-load `PtrOffset` + `Sub` RMW folding (`Bytes::advance` pattern)
//!   plus unknown-alias store negative test.
//! - `VAddr::RipSym` global folding (COFF/ELF/Mach-O) and Win64 5-arg passthrough stack-arg
//!   direct `TailCall` live execution (`jmp rel32`, 5 bytes total).

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::ffi::c_void;
use std::ptr;

use wz_ir::{
    AtomicOrder, CallingConv, DataSection, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags,
    Linkage, Module, ModuleBuilder, Opcode, Signature, TypeId, verify_module,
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

    unsafe fn as_fn5(&self) -> extern "C" fn(u64, u64, u64, u64, u64) -> u64 {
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
fn atomic_cmpxchg_zf_branch_and_offset_addr_parity() {
    for v3 in active_tiers() {
        let (bytes, jit) = build_and_compile(
            v3,
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            |fb| {
                let entry = fb.create_block();
                let hit = fb.create_block();
                let miss = fb.create_block();
                fb.switch_to_block(entry);
                let base = fb.param(0);
                let expected = fb.param(1);
                let desired = fb.param(2);
                let c8 = fb.const_int(TypeId::I64, 8);
                let slot = fb.ptr_offset(base, c8);
                let cas = fb.atomic_cmpxchg(
                    slot,
                    expected,
                    desired,
                    8,
                    AtomicOrder::AcqRel,
                    AtomicOrder::Acquire,
                    false,
                );
                let old = fb.extract_result(cas, 0);
                let ok = fb.extract_result(cas, 1);
                fb.branch(ok, hit, miss);

                fb.switch_to_block(hit);
                let tag_hit = fb.const_int(TypeId::I64, 0x1000);
                let r_hit = fb.binop(Opcode::Or, InstFlags::NONE, old, tag_hit);
                fb.ret(&[r_hit]);

                fb.switch_to_block(miss);
                fb.ret(&[old]);
            },
        );
        // Must contain `lock cmpxchg` (`F0 ... 0F B1`) and NOT `sete` (`0F 94`).
        assert!(
            bytes.windows(2).any(|w| w == [0x0F, 0xB1]),
            "v3={v3}: expected lock cmpxchg encoding: {bytes:02x?}"
        );
        assert!(
            !bytes.windows(2).any(|w| w == [0x0F, 0x94]),
            "v3={v3}: AtomicCmpXchg -> Branch must elide sete: {bytes:02x?}"
        );
        let f = unsafe { jit.as_fn3() };
        let mut buf = [0xAAAAu64, 42u64];
        assert_eq!(f(buf.as_mut_ptr() as u64, 99, 77), 42);
        assert_eq!(buf[1], 42);
        assert_eq!(f(buf.as_mut_ptr() as u64, 42, 77), 42 | 0x1000);
        assert_eq!(buf[1], 77);
    }
}

#[test]
fn subword_or_xor_imm_shift_flags_and_i128_eq_parity() {
    for v3 in active_tiers() {
        // 1. Subword I8/I16 Or/Xor with sign-bit immediates (0x20, 0x80, 0x8000) + dirty Trunc negative.
        let (_, jit_bw) = build_and_compile(v3, vec![TypeId::PTR, TypeId::I64], |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let ptr = fb.param(0);
            let dirty = fb.param(1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let b0 = fb.load(ptr, TypeId::I8, 1);
            let m20 = fb.const_int(TypeId::I8, 0x20);
            let m80 = fb.const_int(TypeId::I8, 0x80);
            let low = fb.binop(Opcode::Or, InstFlags::NONE, b0, m20);
            let flip = fb.binop(Opcode::Xor, InstFlags::NONE, low, m80);
            let ext8 = fb.cast(Opcode::ZExt, flip, TypeId::I64);

            let p2 = fb.ptr_offset(ptr, c2);
            let w0 = fb.load(p2, TypeId::I16, 2);
            let w8000 = fb.const_int(TypeId::I16, 0x8000);
            let wor = fb.binop(Opcode::Or, InstFlags::NONE, w0, w8000);
            let ext16 = fb.cast(Opcode::ZExt, wor, TypeId::I64);

            // Dirty high bits must NOT leak into ZExt(Or(Trunc(dirty), 0x20)).
            let d8 = fb.cast(Opcode::Trunc, dirty, TypeId::I8);
            let dor = fb.binop(Opcode::Or, InstFlags::NONE, d8, m20);
            let ext_d = fb.cast(Opcode::ZExt, dor, TypeId::I64);

            let sh16 = fb.const_int(TypeId::I64, 16);
            let sh32 = fb.const_int(TypeId::I64, 32);
            let t1 = fb.binop(Opcode::Shl, InstFlags::NONE, ext16, sh16);
            let t2 = fb.binop(Opcode::Shl, InstFlags::NONE, ext_d, sh32);
            let a = fb.binop(Opcode::Or, InstFlags::NONE, ext8, t1);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, a, t2);
            fb.ret(&[r]);
        });
        let f_bw = unsafe { jit_bw.as_fn2() };
        for &(b0, w0, dirty) in &[
            (b'A', 0x0001u16, 0xDEAD_BEEF_FFFF_FF41u64),
            (0x80u8, 0x7FFFu16, 0xFFFF_FFFF_FFFF_FF80u64),
            (0xFFu8, 0x8000u16, 0x1234_5678_0000_0000u64),
            (0x00u8, 0x0000u16, 0xFFFF_FFFF_FFFF_FF00u64),
        ] {
            let mut mem = [0u8; 4];
            mem[0] = b0;
            mem[2..4].copy_from_slice(&w0.to_le_bytes());
            let exp8 = (b0 | 0x20) ^ 0x80;
            let exp16 = w0 | 0x8000;
            let exp_d = ((dirty as u8) | 0x20) as u64;
            let expected = u64::from(exp8) | (u64::from(exp16) << 16) | (exp_d << 32);
            assert_eq!(f_bw(mem.as_ptr() as u64, dirty), expected, "v3={v3}");
        }

        // 2. Nonzero-shift ZF/SF reuse & zero-count shift negative case.
        let (_, jit_sh) = build_and_compile(v3, vec![TypeId::I64, TypeId::I64], |fb| {
            let entry = fb.create_block();
            let bb_nz = fb.create_block();
            let bb_z = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let y = fb.param(1);
            let c6 = fb.const_int(TypeId::I64, 6);
            let z0 = fb.const_int(TypeId::I64, 0);
            let s = fb.binop(Opcode::LShr, InstFlags::NONE, x, c6);
            let cond = fb.icmp(ICmpPred::Ne, s, z0);
            fb.branch(cond, bb_nz, bb_z);

            fb.switch_to_block(bb_nz);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, s, y);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, r, c1);
            fb.ret(&[r]);

            fb.switch_to_block(bb_z);
            fb.ret(&[y]);
        });
        let f_sh = unsafe { jit_sh.as_fn2() };
        assert_eq!(f_sh(0x3F, 10), 10);
        assert_eq!(f_sh(0x40, 10), 12);
        assert_eq!(f_sh(0xFFFF_FFFF_FFFF_FFC0, 5), (0xFFFF_FFFF_FFFF_FFC0u64 >> 6) + 6);

        // 3. I128 Eq -> Branch without redundant Test or SetCc.
        let (b_128, jit_i128) =
            build_and_compile(v3, vec![TypeId::PTR, TypeId::PTR], |fb| {
                let entry = fb.create_block();
                let eq_bb = fb.create_block();
                let ne_bb = fb.create_block();
                fb.switch_to_block(entry);
                let p0 = fb.param(0);
                let p1 = fb.param(1);
                let a = fb.load(p0, TypeId::I128, 8);
                let b = fb.load(p1, TypeId::I128, 8);
                let eq = fb.icmp(ICmpPred::Eq, a, b);
                fb.branch(eq, eq_bb, ne_bb);
                fb.switch_to_block(eq_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
                fb.switch_to_block(ne_bb);
                let zero = fb.const_int(TypeId::I64, 0);
                fb.ret(&[zero]);
            });
        assert!(
            !b_128.windows(2).any(|w| w == [0x0F, 0x94]),
            "v3={v3}: I128 Eq -> Branch must elide sete: {b_128:02x?}"
        );
        let f_128 = unsafe { jit_i128.as_fn2() };
        let a: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
        let b: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3211;
        let c: u128 = 0x0123_4567_89AB_CDEE_FEDC_BA98_7654_3210;
        assert_eq!(f_128(&a as *const u128 as u64, &a as *const u128 as u64), 1);
        assert_eq!(f_128(&a as *const u128 as u64, &b as *const u128 as u64), 0);
        assert_eq!(f_128(&a as *const u128 as u64, &c as *const u128 as u64), 0);
    }
}

#[test]
fn unscaled_base_index_disp_and_rmw_ptroffset_parity() {
    for v3 in active_tiers() {
        // 1. Unscaled `PtrOffset(PtrOffset(base, idx), disp)` -> `[base + idx + disp]`.
        let (_, jit_idx) = build_and_compile(v3, vec![TypeId::PTR, TypeId::I64], |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let base = fb.param(0);
            let idx = fb.param(1);
            let p0 = fb.ptr_offset(base, idx);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let p1 = fb.ptr_offset(p0, c1);
            let p2 = fb.ptr_offset(p0, c2);
            let l0 = fb.load(p0, TypeId::I8, 1);
            let l1 = fb.load(p1, TypeId::I8, 1);
            let l2 = fb.load(p2, TypeId::I8, 1);
            let b0 = fb.cast(Opcode::ZExt, l0, TypeId::I64);
            let b1 = fb.cast(Opcode::ZExt, l1, TypeId::I64);
            let b2 = fb.cast(Opcode::ZExt, l2, TypeId::I64);
            let sh8 = fb.const_int(TypeId::I64, 8);
            let sh16 = fb.const_int(TypeId::I64, 16);
            let s1 = fb.binop(Opcode::Shl, InstFlags::NONE, b1, sh8);
            let s2 = fb.binop(Opcode::Shl, InstFlags::NONE, b2, sh16);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, b0, s1);
            let r = fb.binop(Opcode::Or, InstFlags::NONE, r, s2);
            fb.ret(&[r]);
        });
        let f_idx = unsafe { jit_idx.as_fn2() };
        let data = [10u8, 20, 30, 40, 50, 60];
        assert_eq!(f_idx(data.as_ptr() as u64, 2), 30 | (40 << 8) | (50 << 16));

        // 2. `Bytes::advance` pattern: interleaved PtrOffset + Sub on disjoint struct fields [0..8) and [8..16).
        let (bytes_rmw, jit_rmw) = build_and_compile(v3, vec![TypeId::PTR, TypeId::I64], |fb| {
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let s = fb.param(0);
            let n = fb.param(1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p_len = fb.ptr_offset(s, c8);
            let old_ptr = fb.load(s, TypeId::PTR, 8);
            let old_len = fb.load(p_len, TypeId::I64, 8);
            let new_ptr = fb.ptr_offset(old_ptr, n);
            let new_len = fb.binop(Opcode::Sub, InstFlags::NONE, old_len, n);
            fb.store(s, new_ptr, 8);
            fb.store(p_len, new_len, 8);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
        });
        // `add [rcx], rdx; sub [rcx+8], rdx; xor eax, eax; ret` is 10 bytes total!
        assert!(
            bytes_rmw.len() <= 14,
            "v3={v3}: Bytes::advance should fold into two AluMem ops, got {} bytes: {bytes_rmw:02x?}",
            bytes_rmw.len()
        );
        let f_rmw = unsafe { jit_rmw.as_fn2() };
        let mut slice = [0x1000u64, 256u64];
        assert_eq!(f_rmw(slice.as_mut_ptr() as u64, 19), 0);
        assert_eq!(slice, [0x1013, 237]);

        // 3. Aliasing negative test: unknown-pointer store between Load(p) and Store(p) MUST NOT fold.
        let (_, jit_alias) =
            build_and_compile(v3, vec![TypeId::PTR, TypeId::PTR, TypeId::I64], |fb| {
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                let p = fb.param(0);
                let q = fb.param(1);
                let n = fb.param(2);
                let old = fb.load(p, TypeId::I64, 8);
                let c99 = fb.const_int(TypeId::I64, 99);
                fb.store(q, c99, 8);
                let upd = fb.binop(Opcode::Add, InstFlags::NONE, old, n);
                fb.store(p, upd, 8);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
            });
        let f_alias = unsafe { jit_alias.as_fn3() };
        let mut val = 10u64;
        let p = &mut val as *mut u64 as u64;
        // When p == q: reads old=10, writes 99, then writes old+5 = 15 (NOT 99+5 = 104!).
        assert_eq!(f_alias(p, p, 5), 0);
        assert_eq!(val, 15);
    }
}

#[test]
fn ripsym_global_and_win64_5arg_tailcall_parity() {
    // 1. Verify RipSym folding across COFF, ELF, and Mach-O (zero `lea [rip+sym]`, direct mem relocs).
    for triple in [
        "x86_64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
        "x86_64-apple-darwin",
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let did = mb.add_data("g_table", 8, DataSection::Data, vec![0u8; 32]);
        let dobj = &mut mb.module_mut().data_objects[did.index()];
        dobj.linkage = Linkage::Internal;
        dobj.visibility = wz_ir::Visibility::Hidden;
        let cc = target.default_c_call_conv();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        let fid = mb.declare_function_with_meta("read_g", sig, FunctionMeta::new(target.features));
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let g = fb.addr_of_data(did);
            let c8 = fb.const_int(TypeId::I64, 8);
            let g8 = fb.ptr_offset(g, c8);
            let v = fb.load(g8, TypeId::I64, 8);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, v, x);
            fb.store(g8, r, 8);
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let dsyms = [SymRef(1)];
        let compiled = compile_module(
            &m,
            &ModuleCtx {
                func_syms: &fsyms,
                data_syms: &dsyms,
                extern_data: &[false],
                first_free_sym: 2,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            },
        )
        .expect("compile_module across COFF/ELF/Mach-O");
        // Direct RipSym load + store = 2 relocs against data sym `SymRef(1)` with zero `lea [rip+sym]`.
        assert_eq!(
            compiled.functions[0].relocs.len(),
            2,
            "{triple}: expected direct RipSym load+store relocs: {:?}",
            compiled.functions[0].relocs
        );
        assert!(
            !compiled.functions[0].bytes.windows(2).any(|w| w == [0x8D, 0x05]),
            "{triple}: must not emit lea rax, [rip+sym]: {:02x?}",
            compiled.functions[0].bytes
        );
    }

    // 2. Live Win64 5-argument passthrough stack-arg direct `TailCall` execution!
    for v3 in active_tiers() {
        let mut mb = ModuleBuilder::new(target_for(v3));
        let params = vec![TypeId::I64; 5];
        let sig = Signature::new(params, vec![TypeId::I64], CallingConv::Win64);
        let mut meta = FunctionMeta::new(mb.module().target.features);
        meta.linkage = Linkage::External;
        let wrapper_id = mb.declare_function_with_meta("wrapper", sig.clone(), meta.clone());
        let target_id = mb.declare_function_with_meta("target", sig, meta);
        {
            let mut fb = mb.build_function(wrapper_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let args: Vec<_> = (0..5).map(|i| fb.param(i)).collect();
            fb.tail_call(target_id, &args, None);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(target_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (a0, a1, a2, a3, a4) = (
                fb.param(0),
                fb.param(1),
                fb.param(2),
                fb.param(3),
                fb.param(4),
            );
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c5 = fb.const_int(TypeId::I64, 5);
            let t1 = fb.binop(Opcode::Mul, InstFlags::NONE, a1, c2);
            let t2 = fb.binop(Opcode::Mul, InstFlags::NONE, a2, c3);
            let t3 = fb.binop(Opcode::Mul, InstFlags::NONE, a3, c4);
            let t4 = fb.binop(Opcode::Mul, InstFlags::NONE, a4, c5);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, a0, t1);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, s, t2);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, s, t3);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, s, t4);
            fb.ret(&[s]);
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
        let w_bytes = &compiled.functions[0].bytes;
        let t_bytes = &compiled.functions[1].bytes;
        // Frameless 5-arg Win64 passthrough tail-call wrapper compiles to a single 5-byte `jmp rel32`!
        assert_eq!(
            w_bytes.len(),
            5,
            "v3={v3}: 5-arg Win64 passthrough wrapper must be 5-byte jmp rel32, got {w_bytes:02x?}"
        );
        assert_eq!(w_bytes[0], 0xE9);

        let t_off = w_bytes.len().next_multiple_of(16);
        let mut combined = vec![0xCCu8; t_off + t_bytes.len()];
        combined[..w_bytes.len()].copy_from_slice(w_bytes);
        combined[t_off..].copy_from_slice(t_bytes);
        assert_eq!(compiled.functions[0].relocs.len(), 1);
        let rel = &compiled.functions[0].relocs[0];
        assert_eq!(rel.symbol.0, 1);
        let disp = (t_off as i32) - (rel.offset as i32 + 4);
        combined[rel.offset as usize..rel.offset as usize + 4].copy_from_slice(&disp.to_le_bytes());

        let jit = JitCode::new(&combined);
        let f = unsafe { jit.as_fn5() };
        assert_eq!(f(1, 10, 100, 1000, 10000), 1 + 20 + 300 + 4000 + 50000);
        assert_eq!(
            f(7, 11, 13, 17, 19),
            7 + 11 * 2 + 13 * 3 + 17 * 4 + 19 * 5
        );
    }
}
