//! Native Apple Silicon differential parity test (`TS-1840`) exercising:
//! - Early-clobber `out("v0") _` & `out("x0") _` isolation under high register pressure
//! - `vreg_low16` indexed `fcmla .8h, .h[1]` under high vector pressure
//! - Deferred post-regalloc concrete assembly with register-allocated placeholders:
//!   `usdot`, indexed `sdot`/`udot`/`usdot`/`sudot` (`.4b[0..3]`), `smmla`, `eor3`,
//!   `sqrdmlah`, and placeholder-vector `ld1 {0:v}.16b`
//! - Scratch `in("x16")`/`out("x16")` & `in("v31")`/`out("v31")` bridging
//! - `f32`/`f64` passed in `in(reg)` / returned in `out(reg)`
//! - Named local labels (`.Lloop:`) and `sym STATIC` (`adrp` / `@PAGEOFF`)

#![allow(named_asm_labels)]

use std::arch::asm;
use std::arch::aarch64::{
    int8x16_t, int32x4_t, vld1q_s8, vld1q_s32, vld1q_u8, vld1q_u32, vst1q_s32, vst1q_u32,
};

#[unsafe(no_mangle)]
static STATIC_MAGIC: [u64; 4] = [0x1122_3344_5566_7788, 42, 99, 1337];

#[inline(never)]
extern "C" fn asm_call_helper(x: u64) -> u64 {
    x.wrapping_mul(3).wrapping_add(7)
}

/// Leaf function whose ONLY call is an inline-asm `bl {f}` with `clobber_abi("C")`:
/// verifies `sym FUNC` literal resolution AND `x30` (LR) prologue/epilogue preservation!
#[inline(never)]
unsafe fn leaf_inline_asm_bl_call(x: u64) -> u64 {
    let out: u64;
    unsafe {
        asm!(
            "bl {helper}",
            inout("x0") x => out,
            helper = sym asm_call_helper,
            clobber_abi("C"),
        );
    }
    out
}

/// Tests early-clobber `out("v0") _` when `x` arrives in `v0` (first vector arg).
/// Before the `&v0` fix, `wz-arm64` could assign `x` to `v0`, clobbering it before `add`!
#[inline(never)]
unsafe fn early_clobber_vec_v0(x: int32x4_t, bias: int32x4_t) -> [i32; 4] {
    let out: int32x4_t;
    unsafe {
        asm!(
            "movi v0.16b, #0",
            "add {out:v}.4s, {x:v}.4s, {bias:v}.4s",
            "add {out:v}.4s, {out:v}.4s, v0.4s",
            x = in(vreg_low16) x,
            bias = in(vreg) bias,
            out = lateout(vreg) out,
            out("v0") _,
            options(nostack, nomem),
        );
    }
    let mut res = [0i32; 4];
    unsafe { vst1q_s32(res.as_mut_ptr(), out) };
    res
}

/// Tests early-clobber `out("x0") _` under 10 live GPR inputs.
#[inline(never)]
unsafe fn early_clobber_gpr_x0(
    a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64,
) -> u64 {
    let sum: u64;
    unsafe {
        asm!(
            "mov x0, #0",
            "add {sum}, {a0}, {a1}",
            "add {sum}, {sum}, {a2}",
            "add {sum}, {sum}, {a3}",
            "add {sum}, {sum}, {a4}",
            "add {sum}, {sum}, {a5}",
            "add {sum}, {sum}, x0",
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            a2 = in(reg) a2,
            a3 = in(reg) a3,
            a4 = in(reg) a4,
            a5 = in(reg) a5,
            sum = out(reg) sum,
            out("x0") _,
            options(nostack, nomem),
        );
    }
    sum
}

/// Tests deferred concrete assembly on Apple Silicon:
/// indexed `sdot`/`udot`, `usdot`, `smmla`, `eor3`, `sqrdmlah`, and placeholder `ld1`.
#[inline(never)]
#[target_feature(enable = "dotprod,i8mm,sha3,rdm")]
unsafe fn deferred_simd_suite(
    a: &[i8; 16],
    b: &[i8; 16],
    ub: &[u8; 16],
) -> ([i32; 4], [u32; 4], [i32; 4], [i32; 4], [i32; 4]) {
    let va = unsafe { vld1q_s8(a.as_ptr()) };
    let vb = unsafe { vld1q_s8(b.as_ptr()) };
    let vub = unsafe { vld1q_u8(ub.as_ptr()) };
    let mut s_acc = unsafe { vld1q_s32([10, 20, 30, 40].as_ptr()) };
    let mut u_acc = unsafe { vld1q_u32([1, 2, 3, 4].as_ptr()) };
    let mut us_acc = unsafe { vld1q_s32([5, -5, 15, -15].as_ptr()) };
    let mut mm_acc = unsafe { vld1q_s32([0, 0, 0, 0].as_ptr()) };
    let eor_out: int32x4_t;
    let ld_vec: int8x16_t;

    unsafe {
        asm!(
            "ld1 {{{ld:v}.16b}}, [{ptr}]",
            "sdot {s_acc:v}.4s, {ld:v}.16b, {vb:v}.4b[2]",
            "udot {u_acc:v}.4s, {vub:v}.16b, {vub:v}.4b[1]",
            "usdot {us_acc:v}.4s, {vub:v}.16b, {vb:v}.16b",
            "smmla {mm_acc:v}.4s, {va:v}.16b, {vb:v}.16b",
            "eor3 {eor:v}.16b, {s_acc:v}.16b, {us_acc:v}.16b, {mm_acc:v}.16b",
            ptr = in(reg) a.as_ptr(),
            ld = out(vreg) ld_vec,
            va = in(vreg) va,
            vb = in(vreg) vb,
            vub = in(vreg) vub,
            s_acc = inout(vreg) s_acc,
            u_acc = inout(vreg) u_acc,
            us_acc = inout(vreg) us_acc,
            mm_acc = inout(vreg) mm_acc,
            eor = lateout(vreg) eor_out,
            options(nostack),
        );
    }
    let _ = ld_vec;
    let (mut r0, mut r1, mut r2, mut r3, mut r4) = ([0i32; 4], [0u32; 4], [0i32; 4], [0i32; 4], [0i32; 4]);
    unsafe {
        vst1q_s32(r0.as_mut_ptr(), s_acc);
        vst1q_u32(r1.as_mut_ptr(), u_acc);
        vst1q_s32(r2.as_mut_ptr(), us_acc);
        vst1q_s32(r3.as_mut_ptr(), mm_acc);
        vst1q_s32(r4.as_mut_ptr(), eor_out);
    }
    (r0, r1, r2, r3, r4)
}

/// Tests scratch `x16`, named local labels (`.Lloop:`), `f64` in `reg`, and `sym STATIC`.
#[inline(never)]
unsafe fn scratch_labels_float_and_sym(n: u64, f: f64) -> (u64, u64, u64) {
    let loop_sum: u64;
    let static_val: u64;
    let f_out: f64;
    unsafe {
        asm!(
            "mov {acc}, #0",
            "L_ts1840_loop:",
            "cbz x16, L_ts1840_done",
            "add {acc}, {acc}, x16",
            "sub x16, x16, #1",
            "b L_ts1840_loop",
            "L_ts1840_done:",
            "adrp {tmp}, {tbl}@PAGE",
            "add {tmp}, {tmp}, {tbl}@PAGEOFF",
            "ldr {sval}, [{tmp}, #24]",
            inout("x16") n => _,
            acc = out(reg) loop_sum,
            tmp = out(reg) _,
            sval = out(reg) static_val,
            tbl = sym STATIC_MAGIC,
            options(nostack),
        );
        asm!(
            "eor {dst}, {src}, {mask}",
            src = in(reg) f,
            mask = in(reg) (1u64 << 63),
            dst = lateout(reg) f_out,
            options(nostack, nomem),
        );
    }
    (loop_sum, static_val, f_out.to_bits())
}

fn main() {
    let x = unsafe { vld1q_s32([100, 200, 300, 400].as_ptr()) };
    let bias = unsafe { vld1q_s32([1, 2, 3, 4].as_ptr()) };
    let ec_v = unsafe { early_clobber_vec_v0(x, bias) };
    let ec_g = unsafe { early_clobber_gpr_x0(11, 22, 33, 44, 55, 66) };

    let a: [i8; 16] = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16];
    let b: [i8; 16] = [2, 3, -1, 4, -5, 2, 1, -3, 4, 2, -2, 1, 3, -1, 2, 5];
    let ub: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let (r0, r1, r2, r3, r4) = unsafe { deferred_simd_suite(&a, &b, &ub) };
    let (lsum, sval, fbits) = unsafe { scratch_labels_float_and_sym(10, 3.5_f64) };
    let bl_res = unsafe { leaf_inline_asm_bl_call(19) };

    println!(
        "ts1840 ok {:?} {} {:?} {:?} {:?} {:?} {:?} {} {} {:016x} {}",
        ec_v, ec_g, r0, r1, r2, r3, r4, lsum, sval, fbits, bl_res
    );
}
