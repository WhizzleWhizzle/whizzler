//! Win64 JIT execution & encoding parity tests for Batch S15 x86-64 optimizations:
//! 1. Non-overlapping `InlineCopy` (`len` in `{6, 12, 17, 18, 20, 24, 36, 40, 56}`) for
//!    both `Memcpy` and forward/backward overlapping `Memmove` (eliminating 24B STLF stalls).
//! 2. Sparse-switch unsigned range guard (`>= 5` cases) exact across signed/unsigned edge keys.
//! 3. VCode DCE of dead `MKind::BitMod` (`(x & 0x7FFF_FFFF_FFFF_FFFF) != 0` emits zero `btr`).
//! 4. `bt` hardware mod-64 `Select` peeling (`And(Ult(x, 54), bt(mask, Select(Ult(x, 54), x, 0)))`).
//! 5. `ICmp` mid-op branch fusion (`find_fusible_branch_cmp` with intervening `ICmp`).

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use wz_ir::{
    FunctionBuilder, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

struct ExecBuf {
    ptr: *mut u8,
}

impl ExecBuf {
    fn new(code: &[u8]) -> Self {
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut u8, size: usize, fl_alloc: u32, fl_prot: u32) -> *mut u8;
            fn FlushInstructionCache(proc: isize, base: *const u8, sz: usize) -> i32;
        }
        let len = code.len().max(4096);
        let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x40) };
        assert!(!ptr.is_null(), "VirtualAlloc failed");
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            FlushInstructionCache(-1, ptr, code.len());
        }
        Self { ptr }
    }

    unsafe fn as_fn<F: Copy>(&self) -> F {
        assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*const u8>());
        unsafe { std::mem::transmute_copy(&self.ptr) }
    }
}

impl Drop for ExecBuf {
    fn drop(&mut self) {
        unsafe extern "system" {
            fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
        }
        unsafe {
            let _ = VirtualFree(self.ptr, 0, 0x8000);
        }
    }
}

fn compile_win64(
    name: &str,
    params: Vec<TypeId>,
    returns: Vec<TypeId>,
    build: impl FnOnce(&mut FunctionBuilder<'_>),
) -> Vec<u8> {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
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
fn non_overlapping_inline_memcpy_and_memmove_parity() {
    for &is_memmove in &[false, true] {
        for &len in &[6u32, 12, 17, 18, 20, 24, 36, 40, 56] {
            let code = compile_win64("copy_fn", vec![TypeId::PTR, TypeId::PTR], vec![], |fb| {
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst = fb.param(0);
                let src = fb.param(1);
                let n = fb.const_int(TypeId::I64, u128::from(len));
                if is_memmove {
                    fb.memmove(dst, src, n, 1, false);
                } else {
                    fb.memcpy(dst, src, n, 1, false);
                }
                fb.ret(&[]);
            });
            if len == 24 && !is_memmove {
                let movdqu_count = code.windows(2).filter(|w| *w == [0xF3, 0x0F]).count();
                assert_eq!(
                    movdqu_count, 2,
                    "24B memcpy should emit 1 load + 1 store movdqu (plus 8B scalar tail), got {movdqu_count} in {:02x?}",
                    code
                );
            }
            let buf = ExecBuf::new(&code);
            let f: extern "win64" fn(*mut u8, *const u8) = unsafe { buf.as_fn() };

            let mut src_mem = [0u8; 96];
            for (i, b) in src_mem.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(37).wrapping_add(11);
            }
            let mut dst_mem = [0xAAu8; 96];
            f(unsafe { dst_mem.as_mut_ptr().add(8) }, unsafe {
                src_mem.as_ptr().add(5)
            });
            assert_eq!(&dst_mem[..8], &[0xAAu8; 8]);
            assert_eq!(
                &dst_mem[8..8 + len as usize],
                &src_mem[5..5 + len as usize],
                "disjoint mismatch for len={len} memmove={is_memmove}"
            );
            assert_eq!(
                &dst_mem[8 + len as usize..],
                &vec![0xAAu8; 88 - len as usize][..]
            );

            if is_memmove {
                for &(dst_off, src_off) in &[(11usize, 8usize), (8usize, 11usize), (16usize, 8usize)]
                {
                    let mut mem = src_mem;
                    let mut expected = src_mem;
                    expected.copy_within(src_off..src_off + len as usize, dst_off);
                    f(
                        unsafe { mem.as_mut_ptr().add(dst_off) },
                        unsafe { mem.as_ptr().add(src_off) },
                    );
                    assert_eq!(
                        mem, expected,
                        "overlapping memmove mismatch len={len} dst={dst_off} src={src_off}"
                    );
                }
            }
        }
    }
}

#[test]
fn sparse_switch_unsigned_range_guard_exact_across_edge_keys() {
    let keys = [9u128, 10, 13, 0x23, 0x2F, 0x3A, 0x3F, 0x5B, 0x5C, 0x5D];
    let code = compile_win64("host_sw", vec![TypeId::I64], vec![TypeId::I64], |fb| {
        let entry = fb.create_block();
        let def_bb = fb.create_block();
        let mut arms = Vec::new();
        for (idx, &k) in keys.iter().enumerate() {
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I64, (idx as u128) + 1);
            fb.ret(&[c]);
            arms.push((k, bb));
        }
        fb.switch_to_block(def_bb);
        let z = fb.const_zero(TypeId::I64);
        fb.ret(&[z]);

        fb.switch_to_block(entry);
        let x = fb.param(0);
        fb.switch(x, def_bb, arms);
    });
    let buf = ExecBuf::new(&code);
    let f: extern "win64" fn(i64) -> i64 = unsafe { buf.as_fn() };
    for &k in &[
        i64::MIN,
        -100,
        -1,
        0,
        8,
        9,
        10,
        11,
        13,
        0x22,
        0x23,
        0x2F,
        0x3A,
        0x3F,
        0x5B,
        0x5C,
        0x5D,
        0x5E,
        b'a' as i64,
        b'z' as i64,
        0x100,
        i64::MAX,
    ] {
        let expected = keys
            .iter()
            .position(|&ck| ck == k as u64 as u128)
            .map_or(0, |p| (p as i64) + 1);
        assert_eq!(f(k), expected, "switch mismatch for key={k:#x}");
    }
}

#[test]
fn dead_bitmod_dced_and_bt_select_peeled_with_exact_parity() {
    let code = compile_win64("panic_count_check", vec![TypeId::I64], vec![TypeId::I64], |fb| {
        let entry = fb.create_block();
        let slow = fb.create_block();
        let fast = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let mask = fb.const_int(TypeId::I64, 0x7FFF_FFFF_FFFF_FFFF);
        let masked = fb.binop(Opcode::And, InstFlags::NONE, x, mask);
        let zero = fb.const_zero(TypeId::I64);
        let nz = fb.icmp(ICmpPred::Ne, masked, zero);
        fb.branch(nz, slow, fast);
        fb.switch_to_block(slow);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.ret(&[c1]);
        fb.switch_to_block(fast);
        let c0 = fb.const_zero(TypeId::I64);
        fb.ret(&[c0]);
    });
    assert!(
        !code.windows(2).any(|w| w == [0x0F, 0xBA]),
        "dead btr must be DCE'd when fused into add reg, reg: {:02x?}",
        code
    );
    let buf = ExecBuf::new(&code);
    let f: extern "win64" fn(u64) -> u64 = unsafe { buf.as_fn() };
    for &v in &[0u64, 1, 1u64 << 63, (1u64 << 63) | 1, u64::MAX] {
        assert_eq!(f(v), u64::from((v & 0x7FFF_FFFF_FFFF_FFFF) != 0));
    }

    let code2 = compile_win64("form_punct", vec![TypeId::I64], vec![TypeId::I64], |fb| {
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let b = fb.param(0);
        let k2a = fb.const_int(TypeId::I64, 0x2A);
        let idx = fb.sub(b, k2a);
        let k54 = fb.const_int(TypeId::I64, 54);
        let in_rng = fb.icmp(ICmpPred::Ult, idx, k54);
        let z64 = fb.const_zero(TypeId::I64);
        let safe_idx = fb.select(in_rng, idx, z64);
        let punct_mask = fb.const_int(TypeId::I64, 0x0020_0000_0000_0019);
        let shr = fb.binop(Opcode::LShr, InstFlags::NONE, punct_mask, safe_idx);
        let one = fb.const_int(TypeId::I64, 1);
        let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, one);
        let bit_nz = fb.icmp(ICmpPred::Ne, bit, z64);
        let both = fb.binop(Opcode::And, InstFlags::NONE, in_rng, bit_nz);
        let res = fb.cast(Opcode::ZExt, both, TypeId::I64);
        fb.ret(&[res]);
    });
    assert!(
        !code2.windows(2).any(|w| w == [0x0F, 0x42]),
        "Select before bt must be peeled and DCE'd (no cmovb 0F 42): {:02x?}",
        code2
    );
    let buf2 = ExecBuf::new(&code2);
    let f2: extern "win64" fn(u64) -> u64 = unsafe { buf2.as_fn() };
    for byte in 0u64..=255 {
        let expected = u64::from(matches!(byte as u8, b'*' | b'-' | b'.' | b'_'));
        assert_eq!(f2(byte), expected, "punct mismatch for byte {byte:#x}");
    }
}

#[test]
fn icmp_mid_op_branch_fusion_parity() {
    let code = compile_win64(
        "chunk_header_shape",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        |fb| {
            let entry = fb.create_block();
            let digit = fb.create_block();
            let other = fb.create_block();
            fb.switch_to_block(entry);
            let ch = fb.param(0);
            let count = fb.param(1);
            let c30 = fb.const_int(TypeId::I32, 0x30);
            let d = fb.sub(ch, c30);
            let c9 = fb.const_int(TypeId::I32, 9);
            let not_digit = fb.icmp(ICmpPred::Ugt, d, c9);
            let c15 = fb.const_int(TypeId::I32, 15);
            let too_many = fb.icmp(ICmpPred::Sgt, count, c15);
            let c1 = fb.const_int(TypeId::I32, 1);
            let next_count = fb.add(count, c1);
            fb.branch(not_digit, other, digit);

            fb.switch_to_block(digit);
            let tm_ext = fb.cast(Opcode::ZExt, too_many, TypeId::I32);
            let r1 = fb.add(next_count, tm_ext);
            fb.ret(&[r1]);

            fb.switch_to_block(other);
            let tm_ext2 = fb.cast(Opcode::ZExt, too_many, TypeId::I32);
            let r2 = fb.add(ch, tm_ext2);
            fb.ret(&[r2]);
        },
    );
    let buf = ExecBuf::new(&code);
    let f: extern "win64" fn(i32, i32) -> i32 = unsafe { buf.as_fn() };
    assert_eq!(f(b'5' as i32, 3), 4);
    assert_eq!(f(b'5' as i32, 16), 18);
    assert_eq!(f(b'a' as i32, 3), b'a' as i32);
    assert_eq!(f(b'a' as i32, 16), b'a' as i32 + 1);
}
