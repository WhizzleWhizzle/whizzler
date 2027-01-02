//! Native ARM64 execution test for vector `Rotl` / `Rotr` across `i8`/`i16`/`i32`/`i64`
//! (`V128`, `V256_I64`, `V512_I64`) at `O0` and `O2`, including dirty upper bytes in shift lanes.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use wz_ir::{InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
use wz_target::{CallingConv, OptLevel, TargetSpec};

const CHECKS: &str = r#"
#include <stdint.h>
#include <stdio.h>

#define DECL(name) void name(const void *a, const void *b, void *out);
DECL(rotl_v128_i8_o0)  DECL(rotr_v128_i8_o0)  DECL(rotl_v128_i8_o2)  DECL(rotr_v128_i8_o2)
DECL(rotl_v128_i16_o0) DECL(rotr_v128_i16_o0) DECL(rotl_v128_i16_o2) DECL(rotr_v128_i16_o2)
DECL(rotl_v128_i32_o0) DECL(rotr_v128_i32_o0) DECL(rotl_v128_i32_o2) DECL(rotr_v128_i32_o2)
DECL(rotl_v128_i64_o0) DECL(rotr_v128_i64_o0) DECL(rotl_v128_i64_o2) DECL(rotr_v128_i64_o2)
DECL(rotl_v256_i64_o0) DECL(rotr_v256_i64_o0) DECL(rotl_v256_i64_o2) DECL(rotr_v256_i64_o2)
DECL(rotl_v512_i64_o0) DECL(rotr_v512_i64_o0) DECL(rotl_v512_i64_o2) DECL(rotr_v512_i64_o2)

static uint8_t  rol8 (uint8_t  x, uint8_t  k) { k &= 7;  return k ? (uint8_t )((x << k) | (x >> (8  - k))) : x; }
static uint8_t  ror8 (uint8_t  x, uint8_t  k) { k &= 7;  return k ? (uint8_t )((x >> k) | (x << (8  - k))) : x; }
static uint16_t rol16(uint16_t x, uint16_t k) { k &= 15; return k ? (uint16_t)((x << k) | (x >> (16 - k))) : x; }
static uint16_t ror16(uint16_t x, uint16_t k) { k &= 15; return k ? (uint16_t)((x >> k) | (x << (16 - k))) : x; }
static uint32_t rol32(uint32_t x, uint32_t k) { k &= 31; return k ? (x << k) | (x >> (32 - k)) : x; }
static uint32_t ror32(uint32_t x, uint32_t k) { k &= 31; return k ? (x >> k) | (x << (32 - k)) : x; }
static uint64_t rol64(uint64_t x, uint64_t k) { k &= 63; return k ? (x << k) | (x >> (64 - k)) : x; }
static uint64_t ror64(uint64_t x, uint64_t k) { k &= 63; return k ? (x >> k) | (x << (64 - k)) : x; }

typedef void (*vec_fn)(const void *, const void *, void *);

static int check_i8(vec_fn fl, vec_fn fr) {
    uint8_t a[16] = {0x01,0x80,0x5a,0xa5,0xf0,0x0f,0x12,0x34,0x7f,0x81,0xc3,0x3c,0x99,0x66,0xfe,0x00};
    uint8_t b[16] = {0, 1, 7, 8, 9, 15, 16, 255, 0x80, 0x81, 0xf8, 0xff, 3, 5, 6, 4};
    uint8_t out[16];
    fl(a, b, out);
    for (int i = 0; i < 16; i++) if (out[i] != rol8(a[i], b[i])) return 10 + i;
    fr(a, b, out);
    for (int i = 0; i < 16; i++) if (out[i] != ror8(a[i], b[i])) return 30 + i;
    return 0;
}

static int check_i16(vec_fn fl, vec_fn fr) {
    uint16_t a[8] = {0x0001,0x8000,0x1234,0xabcd,0xf00f,0x55aa,0x00ff,0xff00};
    uint16_t b[8] = {0, 1, 15, 16, 0xff00, 0xab05, 0x8087, 0xffff};
    uint16_t out[8];
    fl(a, b, out);
    for (int i = 0; i < 8; i++) if (out[i] != rol16(a[i], b[i])) return 50 + i;
    fr(a, b, out);
    for (int i = 0; i < 8; i++) if (out[i] != ror16(a[i], b[i])) return 60 + i;
    return 0;
}

static int check_i32(vec_fn fl, vec_fn fr) {
    uint32_t a[4] = {0x01234567u, 0x89abcdefu, 0xf0f0f0f0u, 0x00000001u};
    uint32_t b[4] = {0u, 0xfffffff0u, 0x12345605u, 0x8080801fu};
    uint32_t out[4];
    fl(a, b, out);
    for (int i = 0; i < 4; i++) if (out[i] != rol32(a[i], b[i])) return 70 + i;
    fr(a, b, out);
    for (int i = 0; i < 4; i++) if (out[i] != ror32(a[i], b[i])) return 80 + i;
    return 0;
}

static int check_i64(vec_fn fl, vec_fn fr, int n) {
    uint64_t a[8] = {
        0x0123456789abcdefull, 0xfedcba9876543210ull,
        0x8000000000000001ull, 0x0000ffff0000ffffull,
        0xdeadbeefcafebabeull, 0x1122334455667788ull,
        0xffffffff00000000ull, 0x0000000000000001ull,
    };
    uint64_t b[8] = {
        0ull,
        1ull,
        63ull,
        64ull,
        0x123456789abcde05ull,
        0xffffffffffffff00ull,
        0x808080808080803full,
        0xdeadbeefcafeba20ull,
    };
    uint64_t out[8];
    fl(a, b, out);
    for (int i = 0; i < n; i++) {
        if (out[i] != rol64(a[i], b[i])) {
            fprintf(stderr, "rol64 lane %d: got 0x%llx want 0x%llx\n", i, (unsigned long long)out[i], (unsigned long long)rol64(a[i], b[i]));
            return 100 + i;
        }
    }
    fr(a, b, out);
    for (int i = 0; i < n; i++) {
        if (out[i] != ror64(a[i], b[i])) {
            fprintf(stderr, "ror64 lane %d: got 0x%llx want 0x%llx\n", i, (unsigned long long)out[i], (unsigned long long)ror64(a[i], b[i]));
            return 120 + i;
        }
    }
    return 0;
}

int main(void) {
    int rc;
    if ((rc = check_i8 (rotl_v128_i8_o0,  rotr_v128_i8_o0)))     return rc;
    if ((rc = check_i8 (rotl_v128_i8_o2,  rotr_v128_i8_o2)))     return rc + 1000;
    if ((rc = check_i16(rotl_v128_i16_o0, rotr_v128_i16_o0)))    return rc;
    if ((rc = check_i16(rotl_v128_i16_o2, rotr_v128_i16_o2)))    return rc + 1000;
    if ((rc = check_i32(rotl_v128_i32_o0, rotr_v128_i32_o0)))    return rc;
    if ((rc = check_i32(rotl_v128_i32_o2, rotr_v128_i32_o2)))    return rc + 1000;
    if ((rc = check_i64(rotl_v128_i64_o0, rotr_v128_i64_o0, 2))) return rc;
    if ((rc = check_i64(rotl_v128_i64_o2, rotr_v128_i64_o2, 2))) return rc + 1000;
    if ((rc = check_i64(rotl_v256_i64_o0, rotr_v256_i64_o0, 4))) return rc + 200;
    if ((rc = check_i64(rotl_v256_i64_o2, rotr_v256_i64_o2, 4))) return rc + 1200;
    if ((rc = check_i64(rotl_v512_i64_o0, rotr_v512_i64_o0, 8))) return rc + 400;
    if ((rc = check_i64(rotl_v512_i64_o2, rotr_v512_i64_o2, 8))) return rc + 1400;
    return 0;
}
"#;

#[test]
fn vector_rotl_rotr_executes_natively_including_v128_v256_v512_i64() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let specs: &[(&str, TypeId)] = &[
        ("v128_i8", TypeId::V128_I8),
        ("v128_i16", TypeId::V128_I16),
        ("v128_i32", TypeId::V128_I32),
        ("v128_i64", TypeId::V128_I64),
        ("v256_i64", TypeId::V256_I64),
        ("v512_i64", TypeId::V512_I64),
    ];
    for &(label, ty) in specs {
        for (op_name, op) in [("rotl", Opcode::Rotl), ("rotr", Opcode::Rotr)] {
            for (opt_name, opt) in [("o0", OptLevel::None), ("o2", OptLevel::Default)] {
                let fn_name = format!("{op_name}_{label}_{opt_name}");
                let id = mb.declare_function(
                    &fn_name,
                    vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                    vec![],
                    CallingConv::Aapcs64,
                );
                let mut fb = mb.build_function(id);
                fb.func_mut().meta.opt_level = opt;
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                let (pa, pb, pout) = (fb.param(0), fb.param(1), fb.param(2));
                let va = fb.load(pa, ty, 8);
                let vb = fb.load(pb, ty, 8);
                let vr = fb.binop(op, InstFlags::NONE, va, vb);
                fb.store(pout, vr, 8);
                fb.ret(&[]);
                fb.finish();
            }
        }
    }
    let module = mb.finish();
    verify_module(&module).expect("valid IR");
    let dir = common::scratch_dir("vec-rotate");
    let object = dir.join("vec_rotate.o");
    std::fs::write(&object, common::object_bytes(&module).unwrap()).unwrap();
    let (code, stdout, stderr) = common::link_and_run(&dir, &[object], CHECKS);
    assert_eq!(code, 0, "{stdout}{stderr}");
}
