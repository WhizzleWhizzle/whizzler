//! Table-driven lowering for SSE, SSE2, SSSE3, SSE4.1, SSE4.2, SSE4a, AVX, AVX2,
//! and AVX-NE-CONVERT `llvm.x86.*` intrinsics (`TS-1564`).

use rustc_codegen_ssa::mir::operand::OperandRef;
use wz_ir::{AsmData, AsmOperandKind, AsmOptions, InstFlags, Opcode, TypeId};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::{
    const_imm8, emit_flag_cmp_i32, pure_nomem_opts, read_ir_arg, reg_constraint_for_vec,
    side_effect_opts,
};

#[derive(Copy, Clone)]
struct LegacyVec2Spec {
    llvm_name: &'static str,
    mnem: &'static str,
    a_ty: TypeId,
    b_ty: TypeId,
    ret_ty: TypeId,
}

#[derive(Copy, Clone)]
struct LegacyVec1Spec {
    llvm_name: &'static str,
    mnem: &'static str,
    in_ty: TypeId,
    ret_ty: TypeId,
    /// When `true`, emit `mnem {0}, {0}` with `InOut(a)` to preserve upper scalar lanes (`rcpss`/`rsqrtss`).
    preserve_upper: bool,
}

#[derive(Copy, Clone)]
struct LegacyVec2ImmSpec {
    llvm_name: &'static str,
    mnem: &'static str,
    a_ty: TypeId,
    b_ty: TypeId,
    ret_ty: TypeId,
}

#[derive(Copy, Clone)]
struct VexVec3Spec {
    llvm_name: &'static str,
    mnem: &'static str,
    a_ty: TypeId,
    b_ty: TypeId,
    ret_ty: TypeId,
}

#[derive(Copy, Clone)]
struct VexVec2Spec {
    llvm_name: &'static str,
    mnem: &'static str,
    in_ty: TypeId,
    ret_ty: TypeId,
}

#[derive(Copy, Clone)]
struct VexVec3ImmSpec {
    llvm_name: &'static str,
    mnem: &'static str,
    a_ty: TypeId,
    b_ty: TypeId,
    ret_ty: TypeId,
}

#[derive(Copy, Clone)]
struct GatherSpec {
    llvm_name: &'static str,
    mnem: &'static str,
    dst_ty: TypeId,
    idx_ty: TypeId,
}

#[derive(Copy, Clone)]
struct NeConvertLoadSpec {
    llvm_name: &'static str,
    mnem: &'static str,
    ret_ty: TypeId,
    word_ptr: bool,
}

const LEGACY_VEC1_TABLE: &[LegacyVec1Spec] = &[
    LegacyVec1Spec { llvm_name: "llvm.x86.sse.rcp.ps", mnem: "rcpps", in_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32, preserve_upper: false },
    LegacyVec1Spec { llvm_name: "llvm.x86.sse.rsqrt.ps", mnem: "rsqrtps", in_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32, preserve_upper: false },
    LegacyVec1Spec { llvm_name: "llvm.x86.sse.rcp.ss", mnem: "rcpss", in_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32, preserve_upper: true },
    LegacyVec1Spec { llvm_name: "llvm.x86.sse.rsqrt.ss", mnem: "rsqrtss", in_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32, preserve_upper: true },
    LegacyVec1Spec { llvm_name: "llvm.x86.sse2.cvtpd2dq", mnem: "cvtpd2dq", in_ty: TypeId::V128_F64, ret_ty: TypeId::V128_I32, preserve_upper: false },
    LegacyVec1Spec { llvm_name: "llvm.x86.sse2.cvttpd2dq", mnem: "cvttpd2dq", in_ty: TypeId::V128_F64, ret_ty: TypeId::V128_I32, preserve_upper: false },
    LegacyVec1Spec { llvm_name: "llvm.x86.sse2.cvttps2dq", mnem: "cvttps2dq", in_ty: TypeId::V128_F32, ret_ty: TypeId::V128_I32, preserve_upper: false },
];

const LEGACY_VEC2_TABLE: &[LegacyVec2Spec] = &[
    LegacyVec2Spec { llvm_name: "llvm.x86.sse.min.ss", mnem: "minss", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse.max.ss", mnem: "maxss", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.min.sd", mnem: "minsd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.max.sd", mnem: "maxsd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.min.pd", mnem: "minpd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.max.pd", mnem: "maxpd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.cvtsd2ss", mnem: "cvtsd2ss", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F32 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.pavg.b", mnem: "pavgb", a_ty: TypeId::V128_I8, b_ty: TypeId::V128_I8, ret_ty: TypeId::V128_I8 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.pavg.w", mnem: "pavgw", a_ty: TypeId::V128_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V128_I16 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psll.w", mnem: "psllw", a_ty: TypeId::V128_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V128_I16 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psll.d", mnem: "pslld", a_ty: TypeId::V128_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_I32 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psll.q", mnem: "psllq", a_ty: TypeId::V128_I64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V128_I64 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psrl.w", mnem: "psrlw", a_ty: TypeId::V128_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V128_I16 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psrl.d", mnem: "psrld", a_ty: TypeId::V128_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_I32 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psrl.q", mnem: "psrlq", a_ty: TypeId::V128_I64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V128_I64 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psra.w", mnem: "psraw", a_ty: TypeId::V128_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V128_I16 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse2.psra.d", mnem: "psrad", a_ty: TypeId::V128_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_I32 },
    LegacyVec2Spec { llvm_name: "llvm.x86.ssse3.psign.b.128", mnem: "psignb", a_ty: TypeId::V128_I8, b_ty: TypeId::V128_I8, ret_ty: TypeId::V128_I8 },
    LegacyVec2Spec { llvm_name: "llvm.x86.ssse3.psign.w.128", mnem: "psignw", a_ty: TypeId::V128_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V128_I16 },
    LegacyVec2Spec { llvm_name: "llvm.x86.ssse3.psign.d.128", mnem: "psignd", a_ty: TypeId::V128_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_I32 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse4a.extrq", mnem: "extrq", a_ty: TypeId::V128_I64, b_ty: TypeId::V128_I8, ret_ty: TypeId::V128_I64 },
    LegacyVec2Spec { llvm_name: "llvm.x86.sse4a.insertq", mnem: "insertq", a_ty: TypeId::V128_I64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V128_I64 },
];

const LEGACY_VEC2_IMM_TABLE: &[LegacyVec2ImmSpec] = &[
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse.cmp.ss", mnem: "cmpss", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse2.cmp.sd", mnem: "cmpsd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse2.cmp.pd", mnem: "cmppd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse41.dppd", mnem: "dppd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse41.dpps", mnem: "dpps", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse41.insertps", mnem: "insertps", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse41.mpsadbw", mnem: "mpsadbw", a_ty: TypeId::V128_I8, b_ty: TypeId::V128_I8, ret_ty: TypeId::V128_I16 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse41.round.ss", mnem: "roundss", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_F32, ret_ty: TypeId::V128_F32 },
    LegacyVec2ImmSpec { llvm_name: "llvm.x86.sse41.round.sd", mnem: "roundsd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_F64, ret_ty: TypeId::V128_F64 },
];

const VEX_VEC2_TABLE: &[VexVec2Spec] = &[
    VexVec2Spec { llvm_name: "llvm.x86.avx.cvt.pd2dq.256", mnem: "vcvtpd2dq", in_ty: TypeId::V256_F64, ret_ty: TypeId::V128_I32 },
    VexVec2Spec { llvm_name: "llvm.x86.avx.cvtt.pd2dq.256", mnem: "vcvttpd2dq", in_ty: TypeId::V256_F64, ret_ty: TypeId::V128_I32 },
    VexVec2Spec { llvm_name: "llvm.x86.avx.cvtt.ps2dq.256", mnem: "vcvttps2dq", in_ty: TypeId::V256_F32, ret_ty: TypeId::V256_I32 },
    VexVec2Spec { llvm_name: "llvm.x86.avx.rcp.ps.256", mnem: "vrcpps", in_ty: TypeId::V256_F32, ret_ty: TypeId::V256_F32 },
    VexVec2Spec { llvm_name: "llvm.x86.avx.rsqrt.ps.256", mnem: "vrsqrtps", in_ty: TypeId::V256_F32, ret_ty: TypeId::V256_F32 },
    VexVec2Spec { llvm_name: "llvm.x86.vcvtneps2bf16128", mnem: "vcvtneps2bf16", in_ty: TypeId::V128_F32, ret_ty: TypeId::V128_I16 },
    VexVec2Spec { llvm_name: "llvm.x86.vcvtneps2bf16256", mnem: "vcvtneps2bf16", in_ty: TypeId::V256_F32, ret_ty: TypeId::V128_I16 },
];

const VEX_VEC3_TABLE: &[VexVec3Spec] = &[
    VexVec3Spec { llvm_name: "llvm.x86.avx.min.pd.256", mnem: "vminpd", a_ty: TypeId::V256_F64, b_ty: TypeId::V256_F64, ret_ty: TypeId::V256_F64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx.max.pd.256", mnem: "vmaxpd", a_ty: TypeId::V256_F64, b_ty: TypeId::V256_F64, ret_ty: TypeId::V256_F64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx.vpermilvar.ps", mnem: "vpermilps", a_ty: TypeId::V128_F32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_F32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx.vpermilvar.ps.256", mnem: "vpermilps", a_ty: TypeId::V256_F32, b_ty: TypeId::V256_I32, ret_ty: TypeId::V256_F32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx.vpermilvar.pd", mnem: "vpermilpd", a_ty: TypeId::V128_F64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V128_F64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx.vpermilvar.pd.256", mnem: "vpermilpd", a_ty: TypeId::V256_F64, b_ty: TypeId::V256_I64, ret_ty: TypeId::V256_F64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.pavg.b", mnem: "vpavgb", a_ty: TypeId::V256_I8, b_ty: TypeId::V256_I8, ret_ty: TypeId::V256_I8 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.pavg.w", mnem: "vpavgw", a_ty: TypeId::V256_I16, b_ty: TypeId::V256_I16, ret_ty: TypeId::V256_I16 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psign.b", mnem: "vpsignb", a_ty: TypeId::V256_I8, b_ty: TypeId::V256_I8, ret_ty: TypeId::V256_I8 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psign.w", mnem: "vpsignw", a_ty: TypeId::V256_I16, b_ty: TypeId::V256_I16, ret_ty: TypeId::V256_I16 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psign.d", mnem: "vpsignd", a_ty: TypeId::V256_I32, b_ty: TypeId::V256_I32, ret_ty: TypeId::V256_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psll.w", mnem: "vpsllw", a_ty: TypeId::V256_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V256_I16 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psll.d", mnem: "vpslld", a_ty: TypeId::V256_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V256_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psll.q", mnem: "vpsllq", a_ty: TypeId::V256_I64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V256_I64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrl.w", mnem: "vpsrlw", a_ty: TypeId::V256_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V256_I16 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrl.d", mnem: "vpsrld", a_ty: TypeId::V256_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V256_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrl.q", mnem: "vpsrlq", a_ty: TypeId::V256_I64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V256_I64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psra.w", mnem: "vpsraw", a_ty: TypeId::V256_I16, b_ty: TypeId::V128_I16, ret_ty: TypeId::V256_I16 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psra.d", mnem: "vpsrad", a_ty: TypeId::V256_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V256_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psllv.d", mnem: "vpsllvd", a_ty: TypeId::V128_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psllv.d.256", mnem: "vpsllvd", a_ty: TypeId::V256_I32, b_ty: TypeId::V256_I32, ret_ty: TypeId::V256_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psllv.q", mnem: "vpsllvq", a_ty: TypeId::V128_I64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V128_I64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psllv.q.256", mnem: "vpsllvq", a_ty: TypeId::V256_I64, b_ty: TypeId::V256_I64, ret_ty: TypeId::V256_I64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrlv.d", mnem: "vpsrlvd", a_ty: TypeId::V128_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrlv.d.256", mnem: "vpsrlvd", a_ty: TypeId::V256_I32, b_ty: TypeId::V256_I32, ret_ty: TypeId::V256_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrlv.q", mnem: "vpsrlvq", a_ty: TypeId::V128_I64, b_ty: TypeId::V128_I64, ret_ty: TypeId::V128_I64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrlv.q.256", mnem: "vpsrlvq", a_ty: TypeId::V256_I64, b_ty: TypeId::V256_I64, ret_ty: TypeId::V256_I64 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrav.d", mnem: "vpsravd", a_ty: TypeId::V128_I32, b_ty: TypeId::V128_I32, ret_ty: TypeId::V128_I32 },
    VexVec3Spec { llvm_name: "llvm.x86.avx2.psrav.d.256", mnem: "vpsravd", a_ty: TypeId::V256_I32, b_ty: TypeId::V256_I32, ret_ty: TypeId::V256_I32 },
];

const VEX_VEC3_IMM_TABLE: &[VexVec3ImmSpec] = &[
    VexVec3ImmSpec { llvm_name: "llvm.x86.avx.cmp.ps.256", mnem: "vcmpps", a_ty: TypeId::V256_F32, b_ty: TypeId::V256_F32, ret_ty: TypeId::V256_F32 },
    VexVec3ImmSpec { llvm_name: "llvm.x86.avx.cmp.pd.256", mnem: "vcmppd", a_ty: TypeId::V256_F64, b_ty: TypeId::V256_F64, ret_ty: TypeId::V256_F64 },
    VexVec3ImmSpec { llvm_name: "llvm.x86.avx.dp.ps.256", mnem: "vdpps", a_ty: TypeId::V256_F32, b_ty: TypeId::V256_F32, ret_ty: TypeId::V256_F32 },
    VexVec3ImmSpec { llvm_name: "llvm.x86.avx2.mpsadbw", mnem: "vmpsadbw", a_ty: TypeId::V256_I8, b_ty: TypeId::V256_I8, ret_ty: TypeId::V256_I16 },
];

const GATHER_TABLE: &[GatherSpec] = &[
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.d", mnem: "vpgatherdd", dst_ty: TypeId::V128_I32, idx_ty: TypeId::V128_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.d.256", mnem: "vpgatherdd", dst_ty: TypeId::V256_I32, idx_ty: TypeId::V256_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.q", mnem: "vpgatherdq", dst_ty: TypeId::V128_I64, idx_ty: TypeId::V128_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.q.256", mnem: "vpgatherdq", dst_ty: TypeId::V256_I64, idx_ty: TypeId::V128_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.d", mnem: "vpgatherqd", dst_ty: TypeId::V128_I32, idx_ty: TypeId::V128_I64 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.d.256", mnem: "vpgatherqd", dst_ty: TypeId::V128_I32, idx_ty: TypeId::V256_I64 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.q", mnem: "vpgatherqq", dst_ty: TypeId::V128_I64, idx_ty: TypeId::V128_I64 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.q.256", mnem: "vpgatherqq", dst_ty: TypeId::V256_I64, idx_ty: TypeId::V256_I64 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.ps", mnem: "vgatherdps", dst_ty: TypeId::V128_F32, idx_ty: TypeId::V128_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.ps.256", mnem: "vgatherdps", dst_ty: TypeId::V256_F32, idx_ty: TypeId::V256_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.pd", mnem: "vgatherdpd", dst_ty: TypeId::V128_F64, idx_ty: TypeId::V128_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.d.pd.256", mnem: "vgatherdpd", dst_ty: TypeId::V256_F64, idx_ty: TypeId::V128_I32 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.ps", mnem: "vgatherqps", dst_ty: TypeId::V128_F32, idx_ty: TypeId::V128_I64 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.ps.256", mnem: "vgatherqps", dst_ty: TypeId::V128_F32, idx_ty: TypeId::V256_I64 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.pd", mnem: "vgatherqpd", dst_ty: TypeId::V128_F64, idx_ty: TypeId::V128_I64 },
    GatherSpec { llvm_name: "llvm.x86.avx2.gather.q.pd.256", mnem: "vgatherqpd", dst_ty: TypeId::V256_F64, idx_ty: TypeId::V256_I64 },
];

const NE_CONVERT_LOAD_TABLE: &[NeConvertLoadSpec] = &[
    NeConvertLoadSpec { llvm_name: "llvm.x86.vbcstnebf162ps128", mnem: "vbcstnebf162ps", ret_ty: TypeId::V128_F32, word_ptr: true },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vbcstnebf162ps256", mnem: "vbcstnebf162ps", ret_ty: TypeId::V256_F32, word_ptr: true },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vbcstnesh2ps128", mnem: "vbcstnesh2ps", ret_ty: TypeId::V128_F32, word_ptr: true },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vbcstnesh2ps256", mnem: "vbcstnesh2ps", ret_ty: TypeId::V256_F32, word_ptr: true },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneebf162ps128", mnem: "vcvtneebf162ps", ret_ty: TypeId::V128_F32, word_ptr: false },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneebf162ps256", mnem: "vcvtneebf162ps", ret_ty: TypeId::V256_F32, word_ptr: false },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneeph2ps128", mnem: "vcvtneeph2ps", ret_ty: TypeId::V128_F32, word_ptr: false },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneeph2ps256", mnem: "vcvtneeph2ps", ret_ty: TypeId::V256_F32, word_ptr: false },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneobf162ps128", mnem: "vcvtneobf162ps", ret_ty: TypeId::V128_F32, word_ptr: false },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneobf162ps256", mnem: "vcvtneobf162ps", ret_ty: TypeId::V256_F32, word_ptr: false },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneoph2ps128", mnem: "vcvtneoph2ps", ret_ty: TypeId::V128_F32, word_ptr: false },
    NeConvertLoadSpec { llvm_name: "llvm.x86.vcvtneoph2ps256", mnem: "vcvtneoph2ps", ret_ty: TypeId::V256_F32, word_ptr: false },
];

/// Returns `true` if `llvm_name` is handled by this module (used by the coverage test).
#[cfg(test)]
pub(super) fn is_handled(llvm_name: &str) -> bool {
    LEGACY_VEC1_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || LEGACY_VEC2_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || LEGACY_VEC2_IMM_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || VEX_VEC2_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || VEX_VEC3_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || VEX_VEC3_IMM_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || GATHER_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || NE_CONVERT_LOAD_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || lookup_comi(llvm_name).is_some()
        || lookup_vtest(llvm_name).is_some()
        || lookup_cvt2si(llvm_name).is_some()
        || lookup_round_unary(llvm_name).is_some()
        || lookup_pcmpstr(llvm_name).is_some()
        || matches!(
            llvm_name,
            "llvm.x86.sse.sfence"
                | "llvm.x86.sse.ldmxcsr"
                | "llvm.x86.sse.stmxcsr"
                | "llvm.x86.sse2.clflush"
                | "llvm.x86.sse2.maskmov.dqu"
                | "llvm.x86.avx.vzeroall"
                | "llvm.x86.sse4a.extrqi"
                | "llvm.x86.sse4a.insertqi"
                | "llvm.x86.sse42.crc32.32.8"
                | "llvm.x86.sse42.crc32.32.16"
                | "llvm.x86.sse42.crc32.32.32"
                | "llvm.x86.sse42.crc32.64.64"
        )
}

#[derive(Copy, Clone)]
enum ComiPred {
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
}

fn lookup_comi(name: &str) -> Option<(&'static str, TypeId, ComiPred)> {
    match name {
        "llvm.x86.sse.comieq.ss" => Some(("comiss", TypeId::V128_F32, ComiPred::Eq)),
        "llvm.x86.sse.comineq.ss" => Some(("comiss", TypeId::V128_F32, ComiPred::Neq)),
        "llvm.x86.sse.comilt.ss" => Some(("comiss", TypeId::V128_F32, ComiPred::Lt)),
        "llvm.x86.sse.comile.ss" => Some(("comiss", TypeId::V128_F32, ComiPred::Le)),
        "llvm.x86.sse.comigt.ss" => Some(("comiss", TypeId::V128_F32, ComiPred::Gt)),
        "llvm.x86.sse.comige.ss" => Some(("comiss", TypeId::V128_F32, ComiPred::Ge)),
        "llvm.x86.sse.ucomieq.ss" => Some(("ucomiss", TypeId::V128_F32, ComiPred::Eq)),
        "llvm.x86.sse.ucomineq.ss" => Some(("ucomiss", TypeId::V128_F32, ComiPred::Neq)),
        "llvm.x86.sse.ucomilt.ss" => Some(("ucomiss", TypeId::V128_F32, ComiPred::Lt)),
        "llvm.x86.sse.ucomile.ss" => Some(("ucomiss", TypeId::V128_F32, ComiPred::Le)),
        "llvm.x86.sse.ucomigt.ss" => Some(("ucomiss", TypeId::V128_F32, ComiPred::Gt)),
        "llvm.x86.sse.ucomige.ss" => Some(("ucomiss", TypeId::V128_F32, ComiPred::Ge)),
        "llvm.x86.sse2.comieq.sd" => Some(("comisd", TypeId::V128_F64, ComiPred::Eq)),
        "llvm.x86.sse2.comineq.sd" => Some(("comisd", TypeId::V128_F64, ComiPred::Neq)),
        "llvm.x86.sse2.comilt.sd" => Some(("comisd", TypeId::V128_F64, ComiPred::Lt)),
        "llvm.x86.sse2.comile.sd" => Some(("comisd", TypeId::V128_F64, ComiPred::Le)),
        "llvm.x86.sse2.comigt.sd" => Some(("comisd", TypeId::V128_F64, ComiPred::Gt)),
        "llvm.x86.sse2.comige.sd" => Some(("comisd", TypeId::V128_F64, ComiPred::Ge)),
        "llvm.x86.sse2.ucomieq.sd" => Some(("ucomisd", TypeId::V128_F64, ComiPred::Eq)),
        "llvm.x86.sse2.ucomineq.sd" => Some(("ucomisd", TypeId::V128_F64, ComiPred::Neq)),
        "llvm.x86.sse2.ucomilt.sd" => Some(("ucomisd", TypeId::V128_F64, ComiPred::Lt)),
        "llvm.x86.sse2.ucomile.sd" => Some(("ucomisd", TypeId::V128_F64, ComiPred::Le)),
        "llvm.x86.sse2.ucomigt.sd" => Some(("ucomisd", TypeId::V128_F64, ComiPred::Gt)),
        "llvm.x86.sse2.ucomige.sd" => Some(("ucomisd", TypeId::V128_F64, ComiPred::Ge)),
        _ => None,
    }
}

fn lookup_vtest(name: &str) -> Option<(&'static str, TypeId, &'static str)> {
    match name {
        "llvm.x86.sse41.ptestnzc" => Some(("ptest", TypeId::V128_I64, "seta")),
        "llvm.x86.avx.ptestnzc.256" => Some(("vptest", TypeId::V256_I64, "seta")),
        "llvm.x86.avx.vtestz.ps.256" => Some(("vtestps", TypeId::V256_F32, "setz")),
        "llvm.x86.avx.vtestc.ps.256" => Some(("vtestps", TypeId::V256_F32, "setc")),
        "llvm.x86.avx.vtestnzc.ps" => Some(("vtestps", TypeId::V128_F32, "seta")),
        "llvm.x86.avx.vtestnzc.ps.256" => Some(("vtestps", TypeId::V256_F32, "seta")),
        "llvm.x86.avx.vtestz.pd.256" => Some(("vtestpd", TypeId::V256_F64, "setz")),
        "llvm.x86.avx.vtestc.pd.256" => Some(("vtestpd", TypeId::V256_F64, "setc")),
        "llvm.x86.avx.vtestnzc.pd" => Some(("vtestpd", TypeId::V128_F64, "seta")),
        "llvm.x86.avx.vtestnzc.pd.256" => Some(("vtestpd", TypeId::V256_F64, "seta")),
        _ => None,
    }
}

fn lookup_cvt2si(name: &str) -> Option<(&'static str, TypeId, TypeId, &'static str)> {
    match name {
        "llvm.x86.sse.cvtss2si" => Some(("cvtss2si", TypeId::V128_F32, TypeId::I32, ":e")),
        "llvm.x86.sse.cvtss2si64" => Some(("cvtss2si", TypeId::V128_F32, TypeId::I64, ":r")),
        "llvm.x86.sse.cvttss2si" => Some(("cvttss2si", TypeId::V128_F32, TypeId::I32, ":e")),
        "llvm.x86.sse.cvttss2si64" => Some(("cvttss2si", TypeId::V128_F32, TypeId::I64, ":r")),
        "llvm.x86.sse2.cvtsd2si" => Some(("cvtsd2si", TypeId::V128_F64, TypeId::I32, ":e")),
        "llvm.x86.sse2.cvtsd2si64" => Some(("cvtsd2si", TypeId::V128_F64, TypeId::I64, ":r")),
        "llvm.x86.sse2.cvttsd2si" => Some(("cvttsd2si", TypeId::V128_F64, TypeId::I32, ":e")),
        "llvm.x86.sse2.cvttsd2si64" => Some(("cvttsd2si", TypeId::V128_F64, TypeId::I64, ":r")),
        _ => None,
    }
}

fn lookup_round_unary(name: &str) -> Option<(&'static str, TypeId)> {
    match name {
        "llvm.x86.sse41.round.ps" => Some(("roundps", TypeId::V128_F32)),
        "llvm.x86.sse41.round.pd" => Some(("roundpd", TypeId::V128_F64)),
        "llvm.x86.avx.round.ps.256" => Some(("vroundps", TypeId::V256_F32)),
        "llvm.x86.avx.round.pd.256" => Some(("vroundpd", TypeId::V256_F64)),
        _ => None,
    }
}

#[derive(Copy, Clone)]
enum PcmpResult {
    Index,
    Mask,
    Flag(&'static str),
}

fn lookup_pcmpstr(name: &str) -> Option<(bool, PcmpResult)> {
    // `(is_explicit_len, result_kind)`
    match name {
        "llvm.x86.sse42.pcmpestri128" => Some((true, PcmpResult::Index)),
        "llvm.x86.sse42.pcmpestrm128" => Some((true, PcmpResult::Mask)),
        "llvm.x86.sse42.pcmpestria128" => Some((true, PcmpResult::Flag("seta"))),
        "llvm.x86.sse42.pcmpestric128" => Some((true, PcmpResult::Flag("setc"))),
        "llvm.x86.sse42.pcmpestrio128" => Some((true, PcmpResult::Flag("seto"))),
        "llvm.x86.sse42.pcmpestris128" => Some((true, PcmpResult::Flag("sets"))),
        "llvm.x86.sse42.pcmpestriz128" => Some((true, PcmpResult::Flag("setz"))),
        "llvm.x86.sse42.pcmpistri128" => Some((false, PcmpResult::Index)),
        "llvm.x86.sse42.pcmpistrm128" => Some((false, PcmpResult::Mask)),
        "llvm.x86.sse42.pcmpistria128" => Some((false, PcmpResult::Flag("seta"))),
        "llvm.x86.sse42.pcmpistric128" => Some((false, PcmpResult::Flag("setc"))),
        "llvm.x86.sse42.pcmpistrio128" => Some((false, PcmpResult::Flag("seto"))),
        "llvm.x86.sse42.pcmpistris128" => Some((false, PcmpResult::Flag("sets"))),
        "llvm.x86.sse42.pcmpistriz128" => Some((false, PcmpResult::Flag("setz"))),
        _ => None,
    }
}

pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    _ret_ty: WzType,
) -> Option<WzValue> {
    // 1. Bare / 1-ptr SSE/AVX system ops (`sfence`, `vzeroall`, `ldmxcsr`, `stmxcsr`, `clflush`, `maskmovdqu`).
    match llvm_name {
        "llvm.x86.sse.sfence" if args.is_empty() => {
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "sfence".to_owned(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.avx.vzeroall" if args.is_empty() => {
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "vzeroall".to_owned(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.sse.ldmxcsr" | "llvm.x86.sse.stmxcsr" | "llvm.x86.sse2.clflush"
            if args.len() == 1 =>
        {
            let p = read_ir_arg(bx, args[0], TypeId::PTR);
            let tmpl = match llvm_name {
                "llvm.x86.sse.ldmxcsr" => "ldmxcsr dword ptr [{0}]",
                "llvm.x86.sse.stmxcsr" => "stmxcsr dword ptr [{0}]",
                _ => "clflush byte ptr [{0}]",
            };
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: tmpl.to_owned(),
                    operands: vec![AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: p,
                    }],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.sse2.maskmov.dqu" if args.len() == 3 => {
            let a = read_ir_arg(bx, args[0], TypeId::V128_I8);
            let mask = read_ir_arg(bx, args[1], TypeId::V128_I8);
            let p = read_ir_arg(bx, args[2], TypeId::PTR);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "maskmovdqu {0}, {1}".to_owned(),
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: mask,
                        },
                        AsmOperandKind::In {
                            constraint: "rdi".to_owned(),
                            value: p,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        _ => {}
    }

    // 2. SSE/SSE2 `comi*` / `ucomi*` (24 intrinsics).
    if let Some((mnem, vty, pred)) = lookup_comi(llvm_name)
        && args.len() == 2
    {
        let a = read_ir_arg(bx, args[0], vty);
        let b = read_ir_arg(bx, args[1], vty);
        let res = match pred {
            ComiPred::Gt => emit_flag_cmp_i32(bx, mnem, "seta", "xmm_reg", a, b)?,
            ComiPred::Ge => emit_flag_cmp_i32(bx, mnem, "setae", "xmm_reg", a, b)?,
            ComiPred::Lt => emit_flag_cmp_i32(bx, mnem, "seta", "xmm_reg", b, a)?,
            ComiPred::Le => emit_flag_cmp_i32(bx, mnem, "setae", "xmm_reg", b, a)?,
            ComiPred::Eq | ComiPred::Neq => {
                let (s1, s2, combine) = if matches!(pred, ComiPred::Eq) {
                    ("sete", "setnp", "and")
                } else {
                    ("setne", "setp", "or")
                };
                let tok = bx.emit_inline_asm(
                    TypeId::TOKEN,
                    AsmData {
                        template: format!(
                            "xor {{0:e}}, {{0:e}}; {mnem} {{2}}, {{3}}; {s1} {{0:l}}; {s2} {{1:l}}; {combine} {{0:l}}, {{1:l}}"
                        ),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::In {
                                constraint: "xmm_reg".to_owned(),
                                value: a,
                            },
                            AsmOperandKind::In {
                                constraint: "xmm_reg".to_owned(),
                                value: b,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            preserves_flags: false,
                            ..AsmOptions::default()
                        },
                    },
                )?;
                let r = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 0, InstFlags::NONE);
                bx.ssa(r, TypeId::I32)
            }
        };
        return Some(res);
    }

    // 3. SSE4.1 `ptestnzc` & AVX `vtest*` / `ptestnzc.256` (10 intrinsics).
    if let Some((mnem, vty, setcc)) = lookup_vtest(llvm_name)
        && args.len() == 2
    {
        let a = read_ir_arg(bx, args[0], vty);
        let b = read_ir_arg(bx, args[1], vty);
        return emit_flag_cmp_i32(bx, mnem, setcc, reg_constraint_for_vec(vty), a, b);
    }

    // 4. SSE/SSE2 `cvt*2si*` (8 intrinsics).
    if let Some((mnem, in_ty, out_ty, mod_s)) = lookup_cvt2si(llvm_name)
        && args.len() == 1
    {
        let a = read_ir_arg(bx, args[0], in_ty);
        let res = bx.emit_inline_asm(
            out_ty,
            AsmData {
                template: format!("{mnem} {{0{mod_s}}}, {{1}}"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "reg".to_owned(),
                        ty: out_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "xmm_reg".to_owned(),
                        value: a,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, out_ty));
    }

    // 5. SSE4.1 / AVX unary `round.{ps,pd}` (4 intrinsics).
    if let Some((mnem, vty)) = lookup_round_unary(llvm_name)
        && args.len() == 2
        && let Some(imm) = const_imm8(bx, args[1])
    {
        let a = read_ir_arg(bx, args[0], vty);
        let c = reg_constraint_for_vec(vty);
        let res = bx.emit_inline_asm(
            vty,
            AsmData {
                template: format!("{mnem} {{0}}, {{1}}, {imm}"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: c.to_owned(),
                        ty: vty,
                    },
                    AsmOperandKind::In {
                        constraint: c.to_owned(),
                        value: a,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, vty));
    }

    // 6. SSE4.2 `crc32` (4 intrinsics).
    if args.len() == 2
        && let Some((dst_ty, src_ty, dst_mod, src_mod)) = match llvm_name {
            "llvm.x86.sse42.crc32.32.8" => Some((TypeId::I32, TypeId::I8, ":e", ":l")),
            "llvm.x86.sse42.crc32.32.16" => Some((TypeId::I32, TypeId::I16, ":e", ":x")),
            "llvm.x86.sse42.crc32.32.32" => Some((TypeId::I32, TypeId::I32, ":e", ":e")),
            "llvm.x86.sse42.crc32.64.64" => Some((TypeId::I64, TypeId::I64, ":r", ":r")),
            _ => None,
        }
    {
        let crc = read_ir_arg(bx, args[0], dst_ty);
        let v = read_ir_arg(bx, args[1], src_ty);
        let res = bx.emit_inline_asm(
            dst_ty,
            AsmData {
                template: format!("crc32 {{0{dst_mod}}}, {{1{src_mod}}}"),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: crc,
                        out_ty: dst_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: v,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, dst_ty));
    }

    // 7. SSE4.2 `pcmpestri*` / `pcmpestrm` / `pcmpistri*` / `pcmpistrm` (14 intrinsics).
    if let Some((explicit_len, res_kind)) = lookup_pcmpstr(llvm_name) {
        let expected_args = if explicit_len { 5 } else { 3 };
        if args.len() == expected_args
            && let Some(imm) = const_imm8(bx, args[expected_args - 1])
        {
            let a = read_ir_arg(bx, args[0], TypeId::V128_I8);
            let b = read_ir_arg(bx, args[if explicit_len { 2 } else { 1 }], TypeId::V128_I8);
            let (out_ty, out_constraint, mnem, tmpl) = match res_kind {
                PcmpResult::Index => {
                    let m = if explicit_len { "pcmpestri" } else { "pcmpistri" };
                    (TypeId::I32, "ecx", m, format!("{m} {{1}}, {{2}}, {imm}"))
                }
                PcmpResult::Mask => {
                    let m = if explicit_len { "pcmpestrm" } else { "pcmpistrm" };
                    (TypeId::V128_I8, "xmm0", m, format!("{m} {{1}}, {{2}}, {imm}"))
                }
                PcmpResult::Flag(setcc) => {
                    let m = if explicit_len { "pcmpestri" } else { "pcmpistri" };
                    (
                        TypeId::I32,
                        "ecx",
                        m,
                        format!("{m} {{1}}, {{2}}, {imm}; {setcc} {{0:l}}; movzx {{0:e}}, {{0:l}}"),
                    )
                }
            };
            let _ = mnem;
            let mut operands = vec![
                AsmOperandKind::LateOut {
                    constraint: out_constraint.to_owned(),
                    ty: out_ty,
                },
                AsmOperandKind::In {
                    constraint: "xmm_reg".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "xmm_reg".to_owned(),
                    value: b,
                },
            ];
            if explicit_len {
                let la = read_ir_arg(bx, args[1], TypeId::I32);
                let lb = read_ir_arg(bx, args[3], TypeId::I32);
                operands.push(AsmOperandKind::In {
                    constraint: "eax".to_owned(),
                    value: la,
                });
                operands.push(AsmOperandKind::In {
                    constraint: "edx".to_owned(),
                    value: lb,
                });
            }
            let res = bx.emit_inline_asm(
                out_ty,
                AsmData {
                    template: tmpl,
                    operands,
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: false,
                        ..AsmOptions::default()
                    },
                },
            )?;
            return Some(bx.ssa(res, out_ty));
        }
    }

    // 8. SSE4a `extrqi` / `insertqi` (2 immediate intrinsics).
    if llvm_name == "llvm.x86.sse4a.extrqi"
        && args.len() == 3
        && let (Some(len), Some(idx)) = (const_imm8(bx, args[1]), const_imm8(bx, args[2]))
    {
        let x = read_ir_arg(bx, args[0], TypeId::V128_I64);
        let res = bx.emit_inline_asm(
            TypeId::V128_I64,
            AsmData {
                template: format!("extrq {{0}}, {len}, {idx}"),
                operands: vec![AsmOperandKind::InOut {
                    constraint: "xmm_reg".to_owned(),
                    in_value: x,
                    out_ty: TypeId::V128_I64,
                }],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, TypeId::V128_I64));
    }
    if llvm_name == "llvm.x86.sse4a.insertqi"
        && args.len() == 4
        && let (Some(len), Some(idx)) = (const_imm8(bx, args[2]), const_imm8(bx, args[3]))
    {
        let x = read_ir_arg(bx, args[0], TypeId::V128_I64);
        let y = read_ir_arg(bx, args[1], TypeId::V128_I64);
        let res = bx.emit_inline_asm(
            TypeId::V128_I64,
            AsmData {
                template: format!("insertq {{0}}, {{1}}, {len}, {idx}"),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: "xmm_reg".to_owned(),
                        in_value: x,
                        out_ty: TypeId::V128_I64,
                    },
                    AsmOperandKind::In {
                        constraint: "xmm_reg".to_owned(),
                        value: y,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, TypeId::V128_I64));
    }

    // 9. Table-driven Legacy 1-op SSE/SSE2.
    if args.len() == 1
        && let Some(spec) = LEGACY_VEC1_TABLE.iter().find(|s| s.llvm_name == llvm_name)
    {
        let a = read_ir_arg(bx, args[0], spec.in_ty);
        let asm_data = if spec.preserve_upper {
            AsmData {
                template: format!("{} {{0}}, {{0}}", spec.mnem),
                operands: vec![AsmOperandKind::InOut {
                    constraint: "xmm_reg".to_owned(),
                    in_value: a,
                    out_ty: spec.ret_ty,
                }],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            }
        } else {
            AsmData {
                template: format!("{} {{0}}, {{1}}", spec.mnem),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "xmm_reg".to_owned(),
                        ty: spec.ret_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "xmm_reg".to_owned(),
                        value: a,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            }
        };
        let res = bx.emit_inline_asm(spec.ret_ty, asm_data)?;
        return Some(bx.ssa(res, spec.ret_ty));
    }

    // 10. Table-driven Legacy 2-op SSE/SSE2/SSSE3/SSE4a.
    if args.len() == 2
        && let Some(spec) = LEGACY_VEC2_TABLE.iter().find(|s| s.llvm_name == llvm_name)
    {
        let a = read_ir_arg(bx, args[0], spec.a_ty);
        let b = read_ir_arg(bx, args[1], spec.b_ty);
        let a_in = if spec.a_ty == spec.ret_ty {
            a
        } else {
            bx.emit_inst(Opcode::Bitcast, spec.ret_ty, &[a.raw()], 0, InstFlags::NONE)
        };
        let res = bx.emit_inline_asm(
            spec.ret_ty,
            AsmData {
                template: format!("{} {{0}}, {{1}}", spec.mnem),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: "xmm_reg".to_owned(),
                        in_value: a_in,
                        out_ty: spec.ret_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "xmm_reg".to_owned(),
                        value: b,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, spec.ret_ty));
    }

    // 11. Table-driven Legacy 2-op + imm8 SSE/SSE2/SSE4.1.
    if args.len() == 3
        && let Some(spec) = LEGACY_VEC2_IMM_TABLE.iter().find(|s| s.llvm_name == llvm_name)
        && let Some(imm) = const_imm8(bx, args[2])
    {
        let a = read_ir_arg(bx, args[0], spec.a_ty);
        let b = read_ir_arg(bx, args[1], spec.b_ty);
        let a_in = if spec.a_ty == spec.ret_ty {
            a
        } else {
            bx.emit_inst(Opcode::Bitcast, spec.ret_ty, &[a.raw()], 0, InstFlags::NONE)
        };
        let res = bx.emit_inline_asm(
            spec.ret_ty,
            AsmData {
                template: format!("{} {{0}}, {{1}}, {imm}", spec.mnem),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: "xmm_reg".to_owned(),
                        in_value: a_in,
                        out_ty: spec.ret_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "xmm_reg".to_owned(),
                        value: b,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, spec.ret_ty));
    }

    // 12. Table-driven VEX 2-op (AVX / AVX-NE-CONVERT reg-reg).
    if args.len() == 1
        && let Some(spec) = VEX_VEC2_TABLE.iter().find(|s| s.llvm_name == llvm_name)
    {
        let a = read_ir_arg(bx, args[0], spec.in_ty);
        let res = bx.emit_inline_asm(
            spec.ret_ty,
            AsmData {
                template: format!("{} {{0}}, {{1}}", spec.mnem),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: reg_constraint_for_vec(spec.ret_ty).to_owned(),
                        ty: spec.ret_ty,
                    },
                    AsmOperandKind::In {
                        constraint: reg_constraint_for_vec(spec.in_ty).to_owned(),
                        value: a,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, spec.ret_ty));
    }

    // 13. Table-driven VEX 3-op (AVX / AVX2).
    if args.len() == 2
        && let Some(spec) = VEX_VEC3_TABLE.iter().find(|s| s.llvm_name == llvm_name)
    {
        let a = read_ir_arg(bx, args[0], spec.a_ty);
        let b = read_ir_arg(bx, args[1], spec.b_ty);
        let res = bx.emit_inline_asm(
            spec.ret_ty,
            AsmData {
                template: format!("{} {{0}}, {{1}}, {{2}}", spec.mnem),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: reg_constraint_for_vec(spec.ret_ty).to_owned(),
                        ty: spec.ret_ty,
                    },
                    AsmOperandKind::In {
                        constraint: reg_constraint_for_vec(spec.a_ty).to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: reg_constraint_for_vec(spec.b_ty).to_owned(),
                        value: b,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, spec.ret_ty));
    }

    // 14. Table-driven VEX 3-op + imm8 (AVX / AVX2).
    if args.len() == 3
        && let Some(spec) = VEX_VEC3_IMM_TABLE.iter().find(|s| s.llvm_name == llvm_name)
        && let Some(imm) = const_imm8(bx, args[2])
    {
        let a = read_ir_arg(bx, args[0], spec.a_ty);
        let b = read_ir_arg(bx, args[1], spec.b_ty);
        let res = bx.emit_inline_asm(
            spec.ret_ty,
            AsmData {
                template: format!("{} {{0}}, {{1}}, {{2}}, {imm}", spec.mnem),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: reg_constraint_for_vec(spec.ret_ty).to_owned(),
                        ty: spec.ret_ty,
                    },
                    AsmOperandKind::In {
                        constraint: reg_constraint_for_vec(spec.a_ty).to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: reg_constraint_for_vec(spec.b_ty).to_owned(),
                        value: b,
                    },
                ],
                clobbers: Vec::new(),
                options: pure_nomem_opts(),
            },
        )?;
        return Some(bx.ssa(res, spec.ret_ty));
    }

    // 15. AVX2 VSIB gathers (`src, base_ptr, offsets, mask, scale` -> `dst`).
    // Hardware requires `dst`, `offsets`, and `mask` to occupy 3 distinct vector registers,
    // and zeroes `mask` on completion, so both `dst` and `mask` are `InOut` (copied fresh).
    if args.len() == 5
        && let Some(spec) = GATHER_TABLE.iter().find(|s| s.llvm_name == llvm_name)
        && let Some(scale) = const_imm8(bx, args[4])
    {
        let src = read_ir_arg(bx, args[0], spec.dst_ty);
        let base = read_ir_arg(bx, args[1], TypeId::PTR);
        let offsets = read_ir_arg(bx, args[2], spec.idx_ty);
        let mask = read_ir_arg(bx, args[3], spec.dst_ty);
        let dst_c = reg_constraint_for_vec(spec.dst_ty);
        let idx_c = reg_constraint_for_vec(spec.idx_ty);
        let tok = bx.emit_inline_asm(
            TypeId::TOKEN,
            AsmData {
                template: format!("{} {{0}}, [{{2}} + {{3}}*{scale}], {{1}}", spec.mnem),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: dst_c.to_owned(),
                        in_value: src,
                        out_ty: spec.dst_ty,
                    },
                    AsmOperandKind::InOut {
                        constraint: dst_c.to_owned(),
                        in_value: mask,
                        out_ty: spec.dst_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: base,
                    },
                    AsmOperandKind::In {
                        constraint: idx_c.to_owned(),
                        value: offsets,
                    },
                ],
                clobbers: Vec::new(),
                options: side_effect_opts(true),
            },
        )?;
        let out = bx.emit_inst(Opcode::ExtractResult, spec.dst_ty, &[tok.raw()], 0, InstFlags::NONE);
        return Some(bx.ssa(out, spec.dst_ty));
    }

    // 16. AVX-NE-CONVERT memory loads (`vbcstne*` / `vcvtne*`).
    if args.len() == 1
        && let Some(spec) = NE_CONVERT_LOAD_TABLE.iter().find(|s| s.llvm_name == llvm_name)
    {
        let p = read_ir_arg(bx, args[0], TypeId::PTR);
        let mem = if spec.word_ptr {
            "word ptr [{1}]"
        } else {
            "[{1}]"
        };
        let res = bx.emit_inline_asm(
            spec.ret_ty,
            AsmData {
                template: format!("{} {{0}}, {mem}", spec.mnem),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: reg_constraint_for_vec(spec.ret_ty).to_owned(),
                        ty: spec.ret_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: p,
                    },
                ],
                clobbers: Vec::new(),
                options: side_effect_opts(true),
            },
        )?;
        return Some(bx.ssa(res, spec.ret_ty));
    }

    None
}
