# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room x86-64 AVX-512F/BW/DQ/VL/CD/IFMA/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ/FP16/BF16/VP2INTERSECT,
Opmask (k0..k7), and AMX ISA encoding forms."""

from __future__ import annotations
from typing import List
from x86_model import (
    X86Form, vex, evex, op,
    EVEX_ALLOW_MASK, EVEX_MASK_Z, EVEX_MASK_Z_BCST, EVEX_MASK_Z_BCST_RND,
    EVEX_MASK_Z_BCST_SAE, EVEX_MASK_Z_RND, EVEX_MASK_Z_SAE,
)


def _evex_vl(F: List[X86Form], mnem: str, pp: int, w: int, omap: str, opc: int,
             ops_fn, tup: str, flags: int, disp_imm: str = "None",
             widths=(0, 1, 2)):
    """Emit EVEX forms for requested VL widths (0=128, 1=256, 2=512)."""
    for ll in widths:
        vr = ("Xmm", "Ymm", "Zmm")[ll]
        rm_b = ("XmmM128Bcst", "YmmM256Bcst", "ZmmM512Bcst")[ll]
        rm_m = ("XmmM128", "YmmM256", "ZmmM512")[ll]
        # Rounding / SAE only valid on 512-bit reg-reg (ll == 2)
        f_ll = flags if ll == 2 else (flags & ~(EVEX_MASK_Z_RND ^ EVEX_MASK_Z) & ~(EVEX_MASK_Z_SAE ^ EVEX_MASK_Z))
        F.append(evex(mnem, pp, ll, w, omap, opc, ("Reg",), ops_fn(vr, rm_b, rm_m), tup=tup, flags=f_ll, disp_imm=disp_imm))


def build_forms() -> List[X86Form]:
    F: List[X86Form] = []

    # ------------------------------------------------------------------
    # Opmask register instructions (VEX L0/L1, k0..k7)
    # ------------------------------------------------------------------
    # kadd / kand / kandn / kor / kxnor / kxor (b/w/d/q)
    mask_bin = [
        ("kadd", 0x4A), ("kand", 0x41), ("kandn", 0x42),
        ("kor", 0x45), ("kxnor", 0x46), ("kxor", 0x47),
    ]
    for stem, opc in mask_bin:
        F.append(vex(f"{stem}b", 1, 1, 0, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Vvvv"), op("K", "Rm")]))
        F.append(vex(f"{stem}w", 0, 1, 0, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Vvvv"), op("K", "Rm")]))
        F.append(vex(f"{stem}d", 1, 1, 1, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Vvvv"), op("K", "Rm")]))
        F.append(vex(f"{stem}q", 0, 1, 1, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Vvvv"), op("K", "Rm")]))

    # knot / kortest / ktest
    for stem, opc in [("knot", 0x44), ("kortest", 0x98), ("ktest", 0x99)]:
        F.append(vex(f"{stem}b", 1, 0, 0, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Rm")]))
        F.append(vex(f"{stem}w", 0, 0, 0, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Rm")]))
        F.append(vex(f"{stem}d", 1, 0, 1, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Rm")]))
        F.append(vex(f"{stem}q", 0, 0, 1, "M0F", opc, ("Reg",), [op("K", "Reg"), op("K", "Rm")]))

    # kshiftl / kshiftr
    for stem, opc_bw, opc_dq in [("kshiftl", 0x32, 0x33), ("kshiftr", 0x30, 0x31)]:
        F.append(vex(f"{stem}b", 1, 0, 0, "M0F3A", opc_bw, ("Reg",), [op("K", "Reg"), op("K", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(vex(f"{stem}w", 1, 0, 1, "M0F3A", opc_bw, ("Reg",), [op("K", "Reg"), op("K", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(vex(f"{stem}d", 1, 0, 0, "M0F3A", opc_dq, ("Reg",), [op("K", "Reg"), op("K", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
        F.append(vex(f"{stem}q", 1, 0, 1, "M0F3A", opc_dq, ("Reg",), [op("K", "Reg"), op("K", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    # kunpckbw / wd / dq
    F.append(vex("kunpckbw", 1, 1, 0, "M0F", 0x4B, ("Reg",), [op("K", "Reg"), op("K", "Vvvv"), op("K", "Rm")]))
    F.append(vex("kunpckwd", 0, 1, 0, "M0F", 0x4B, ("Reg",), [op("K", "Reg"), op("K", "Vvvv"), op("K", "Rm")]))
    F.append(vex("kunpckdq", 0, 1, 1, "M0F", 0x4B, ("Reg",), [op("K", "Reg"), op("K", "Vvvv"), op("K", "Rm")]))

    # kmov b/w/d/q (k<-k/m, m<-k, k<-r, r<-k)
    for suf, pp_km, w_km, pp_kr, opc_kr, opc_rk, gpr_k, mem_k in [
        ("b", 1, 0, 1, 0x92, 0x93, "R32", "KM8"),
        ("w", 0, 0, 0, 0x92, 0x93, "R32", "KM16"),
        ("d", 1, 1, 3, 0x92, 0x93, "R32", "KM32"),
        ("q", 0, 1, 3, 0x92, 0x93, "R64", "KM64"),
    ]:
        F.append(vex(f"kmov{suf}", pp_km, 0, w_km, "M0F", 0x90, ("Reg",), [op("K", "Reg"), op(mem_k, "Rm")]))
        F.append(vex(f"kmov{suf}", pp_km, 0, w_km, "M0F", 0x91, ("Reg",), [op(f"M{mem_k[2:]}", "Rm"), op("K", "Reg")]))
        w_gpr = 1 if suf == "q" else 0
        F.append(vex(f"kmov{suf}", pp_kr, 0, w_gpr, "M0F", opc_kr, ("Reg",), [op("K", "Reg"), op(gpr_k, "Rm")]))
        F.append(vex(f"kmov{suf}", pp_kr, 0, w_gpr, "M0F", opc_rk, ("Reg",), [op(gpr_k, "Reg"), op("K", "Rm")]))

    # ------------------------------------------------------------------
    # AMX (Intel AMX-TILE, AMX-INT8, AMX-BF16, AMX-FP16)
    # ------------------------------------------------------------------
    F.append(vex("ldtilecfg", 0, 0, 0, "M0F38", 0x49, ("Ext", 0), [op("M", "Rm")]))
    F.append(vex("sttilecfg", 1, 0, 0, "M0F38", 0x49, ("Ext", 0), [op("M", "Rm")]))
    F.append(vex("tilerelease", 0, 0, 0, "M0F38", 0x49, ("Fixed", 0xC0), []))
    F.append(vex("tilezero", 3, 0, 0, "M0F38", 0x49, ("RegFixedRm", 0), [op("Tmm", "Reg")]))
    F.append(vex("tileloadd", 3, 0, 0, "M0F38", 0x4B, ("Reg",), [op("Tmm", "Reg"), op("SibMem", "Rm")]))
    F.append(vex("tileloaddt1", 1, 0, 0, "M0F38", 0x4B, ("Reg",), [op("Tmm", "Reg"), op("SibMem", "Rm")]))
    F.append(vex("tilestored", 2, 0, 0, "M0F38", 0x4B, ("Reg",), [op("SibMem", "Rm"), op("Tmm", "Reg")]))
    for mnem, pp, opc in [
        ("tdpbssd", 3, 0x5E), ("tdpbsud", 2, 0x5E),
        ("tdpbusd", 1, 0x5E), ("tdpbuud", 0, 0x5E),
        ("tdpbf16ps", 2, 0x5C), ("tdpfp16ps", 3, 0x5C),
    ]:
        F.append(vex(mnem, pp, 0, 0, "M0F38", opc, ("Reg",), [op("Tmm", "Reg"), op("Tmm", "Rm"), op("Tmm", "Vvvv")]))

    # ------------------------------------------------------------------
    # AVX-512 Moves (EVEX, 128/256/512 with {k1}{z})
    # ------------------------------------------------------------------
    for mnem, pp, w, ld, st, tup in [
        ("vmovaps", 0, 0, 0x28, 0x29, "FullMem"), ("vmovups", 0, 0, 0x10, 0x11, "FullMem"),
        ("vmovapd", 1, 1, 0x28, 0x29, "FullMem"), ("vmovupd", 1, 1, 0x10, 0x11, "FullMem"),
        ("vmovdqa32", 1, 0, 0x6F, 0x7F, "FullMem"), ("vmovdqa64", 1, 1, 0x6F, 0x7F, "FullMem"),
        ("vmovdqu8", 3, 0, 0x6F, 0x7F, "FullMem"), ("vmovdqu16", 3, 1, 0x6F, 0x7F, "FullMem"),
        ("vmovdqu32", 2, 0, 0x6F, 0x7F, "FullMem"), ("vmovdqu64", 2, 1, 0x6F, 0x7F, "FullMem"),
    ]:
        for ll in (0, 1, 2):
            vr = ("Xmm", "Ymm", "Zmm")[ll]
            rm = ("XmmM128", "YmmM256", "ZmmM512")[ll]
            mk = ("M128", "M256", "M512")[ll]
            # Load/reg-reg supports {k1}{z}
            F.append(evex(mnem, pp, ll, w, "M0F", ld, ("Reg",), [op(vr, "Reg"), op(rm, "Rm")], tup=tup, flags=EVEX_MASK_Z))
            # Store supports {k1} only (no {z})
            F.append(evex(mnem, pp, ll, w, "M0F", st, ("Reg",), [op(mk, "Rm"), op(vr, "Reg")], tup=tup, flags=EVEX_ALLOW_MASK))

    # EVEX scalar moves (vmovss / vmovsd)
    F.append(evex("vmovss", 2, 3, 0, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("M32", "Rm")], tup="Tuple1Scalar4", flags=EVEX_MASK_Z))
    F.append(evex("vmovss", 2, 3, 0, "M0F", 0x11, ("Reg",), [op("M32", "Rm"), op("Xmm", "Reg")], tup="Tuple1Scalar4", flags=EVEX_ALLOW_MASK))
    F.append(evex("vmovss", 2, 3, 0, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Xmm", "Rm")], tup="Tuple1Scalar4", flags=EVEX_MASK_Z))
    F.append(evex("vmovsd", 3, 3, 1, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("M64", "Rm")], tup="Tuple1Scalar8", flags=EVEX_MASK_Z))
    F.append(evex("vmovsd", 3, 3, 1, "M0F", 0x11, ("Reg",), [op("M64", "Rm"), op("Xmm", "Reg")], tup="Tuple1Scalar8", flags=EVEX_ALLOW_MASK))
    F.append(evex("vmovsd", 3, 3, 1, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Xmm", "Rm")], tup="Tuple1Scalar8", flags=EVEX_MASK_Z))

    # EVEX element inserts (vpinsrb / vpinsrw / vpinsrd / vpinsrq, no masking)
    F.append(evex("vpinsrb", 1, 0, 0, "M0F3A", 0x20, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("R32", "Rm"), op("Imm8", "Imm8")], tup="Tuple1Scalar1", flags=0, disp_imm="Imm8"))
    F.append(evex("vpinsrb", 1, 0, 0, "M0F3A", 0x20, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("M8", "Rm"), op("Imm8", "Imm8")], tup="Tuple1Scalar1", flags=0, disp_imm="Imm8"))
    F.append(evex("vpinsrw", 1, 0, 0, "M0F", 0xC4, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("R32", "Rm"), op("Imm8", "Imm8")], tup="Tuple1Scalar2", flags=0, disp_imm="Imm8"))
    F.append(evex("vpinsrw", 1, 0, 0, "M0F", 0xC4, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("M16", "Rm"), op("Imm8", "Imm8")], tup="Tuple1Scalar2", flags=0, disp_imm="Imm8"))
    F.append(evex("vpinsrd", 1, 0, 0, "M0F3A", 0x22, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Rm32", "Rm"), op("Imm8", "Imm8")], tup="Tuple1Scalar4", flags=0, disp_imm="Imm8"))
    F.append(evex("vpinsrq", 1, 0, 1, "M0F3A", 0x22, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Rm64", "Rm"), op("Imm8", "Imm8")], tup="Tuple1Scalar8", flags=0, disp_imm="Imm8"))

    # EVEX sub-vector lane inserts & extracts (128-bit in 256/512 and 256-bit in 512)
    for mnem, w, opc, tup in [
        ("vinsertf32x4", 0, 0x18, "Tuple4_4"), ("vinsertf64x2", 1, 0x18, "Tuple2_8"),
        ("vinserti32x4", 0, 0x38, "Tuple4_4"), ("vinserti64x2", 1, 0x38, "Tuple2_8"),
    ]:
        for ll, vr in [(1, "Ymm"), (2, "Zmm")]:
            F.append(evex(mnem, 1, ll, w, "M0F3A", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op("XmmM128", "Rm"), op("Imm8", "Imm8")], tup=tup, flags=EVEX_MASK_Z, disp_imm="Imm8"))
    for mnem, w, opc, tup in [
        ("vinsertf32x8", 0, 0x1A, "Tuple8_4"), ("vinsertf64x4", 1, 0x1A, "Tuple4_8"),
        ("vinserti32x8", 0, 0x3A, "Tuple8_4"), ("vinserti64x4", 1, 0x3A, "Tuple4_8"),
    ]:
        F.append(evex(mnem, 1, 2, w, "M0F3A", opc, ("Reg",), [op("Zmm", "Reg"), op("Zmm", "Vvvv"), op("YmmM256", "Rm"), op("Imm8", "Imm8")], tup=tup, flags=EVEX_MASK_Z, disp_imm="Imm8"))
    for mnem, w, opc, tup in [
        ("vextractf32x4", 0, 0x19, "Tuple4_4"), ("vextractf64x2", 1, 0x19, "Tuple2_8"),
        ("vextracti32x4", 0, 0x39, "Tuple4_4"), ("vextracti64x2", 1, 0x39, "Tuple2_8"),
    ]:
        for ll, vr in [(1, "Ymm"), (2, "Zmm")]:
            F.append(evex(mnem, 1, ll, w, "M0F3A", opc, ("Reg",), [op("Xmm", "Rm"), op(vr, "Reg"), op("Imm8", "Imm8")], tup=tup, flags=EVEX_MASK_Z, disp_imm="Imm8"))
            F.append(evex(mnem, 1, ll, w, "M0F3A", opc, ("Reg",), [op("M128", "Rm"), op(vr, "Reg"), op("Imm8", "Imm8")], tup=tup, flags=EVEX_ALLOW_MASK, disp_imm="Imm8"))
    for mnem, w, opc, tup in [
        ("vextractf32x8", 0, 0x1B, "Tuple8_4"), ("vextractf64x4", 1, 0x1B, "Tuple4_8"),
        ("vextracti32x8", 0, 0x3B, "Tuple8_4"), ("vextracti64x4", 1, 0x3B, "Tuple4_8"),
    ]:
        F.append(evex(mnem, 1, 2, w, "M0F3A", opc, ("Reg",), [op("Ymm", "Rm"), op("Zmm", "Reg"), op("Imm8", "Imm8")], tup=tup, flags=EVEX_MASK_Z, disp_imm="Imm8"))
        F.append(evex(mnem, 1, 2, w, "M0F3A", opc, ("Reg",), [op("M256", "Rm"), op("Zmm", "Reg"), op("Imm8", "Imm8")], tup=tup, flags=EVEX_ALLOW_MASK, disp_imm="Imm8"))

    # EVEX 128-bit lane shuffles (256 & 512)
    for mnem, w, opc, tup in [
        ("vshuff32x4", 0, 0x23, "Full4"), ("vshuff64x2", 1, 0x23, "Full8"),
        ("vshufi32x4", 0, 0x43, "Full4"), ("vshufi64x2", 1, 0x43, "Full8"),
    ]:
        _evex_vl(F, mnem, 1, w, "M0F3A", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm"), op("Imm8", "Imm8")], tup, EVEX_MASK_Z_BCST, "Imm8", widths=(1, 2))

    # ------------------------------------------------------------------
    # AVX-512F / DQ / VL FP32 & FP64 arithmetic + FMA3 + compare
    # ------------------------------------------------------------------
    for stem, opc, fl in [
        ("vadd", 0x58, EVEX_MASK_Z_BCST_RND), ("vsub", 0x5C, EVEX_MASK_Z_BCST_RND),
        ("vmul", 0x59, EVEX_MASK_Z_BCST_RND), ("vdiv", 0x5E, EVEX_MASK_Z_BCST_RND),
        ("vmin", 0x5D, EVEX_MASK_Z_BCST_SAE), ("vmax", 0x5F, EVEX_MASK_Z_BCST_SAE),
        ("vand", 0x54, EVEX_MASK_Z_BCST), ("vandn", 0x55, EVEX_MASK_Z_BCST),
        ("vor", 0x56, EVEX_MASK_Z_BCST), ("vxor", 0x57, EVEX_MASK_Z_BCST),
    ]:
        _evex_vl(F, f"{stem}ps", 0, 0, "M0F", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full4", fl)
        _evex_vl(F, f"{stem}pd", 1, 1, "M0F", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full8", fl)

    # Scalar EVEX FP (vaddss/sd etc. with {k1}{z}/{rn-sae})
    for stem, opc, fl in [
        ("vadd", 0x58, EVEX_MASK_Z_RND), ("vsub", 0x5C, EVEX_MASK_Z_RND),
        ("vmul", 0x59, EVEX_MASK_Z_RND), ("vdiv", 0x5E, EVEX_MASK_Z_RND),
        ("vmin", 0x5D, EVEX_MASK_Z_SAE), ("vmax", 0x5F, EVEX_MASK_Z_SAE),
    ]:
        F.append(evex(f"{stem}ss", 2, 3, 0, "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM32", "Rm")], tup="Tuple1Scalar4", flags=fl))
        F.append(evex(f"{stem}sd", 3, 3, 1, "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM64", "Rm")], tup="Tuple1Scalar8", flags=fl))

    # Sqrt / rcp14 / rsqrt14 / rndscale / scalef / getexp / getmant / range / reduce / fpclass / cmp
    _evex_vl(F, "vsqrtps", 0, 0, "M0F", 0x51, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full4", EVEX_MASK_Z_BCST_RND)
    _evex_vl(F, "vsqrtpd", 1, 1, "M0F", 0x51, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full8", EVEX_MASK_Z_BCST_RND)
    _evex_vl(F, "vrcp14ps", 1, 0, "M0F38", 0x4C, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full4", EVEX_MASK_Z_BCST)
    _evex_vl(F, "vrcp14pd", 1, 1, "M0F38", 0x4C, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full8", EVEX_MASK_Z_BCST)
    _evex_vl(F, "vrsqrt14ps", 1, 0, "M0F38", 0x4E, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full4", EVEX_MASK_Z_BCST)
    _evex_vl(F, "vrsqrt14pd", 1, 1, "M0F38", 0x4E, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full8", EVEX_MASK_Z_BCST)
    _evex_vl(F, "vscalefps", 1, 0, "M0F38", 0x2C, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full4", EVEX_MASK_Z_BCST_RND)
    _evex_vl(F, "vscalefpd", 1, 1, "M0F38", 0x2C, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full8", EVEX_MASK_Z_BCST_RND)
    _evex_vl(F, "vgetexpps", 1, 0, "M0F38", 0x42, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full4", EVEX_MASK_Z_BCST_SAE)
    _evex_vl(F, "vgetexppd", 1, 1, "M0F38", 0x42, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full8", EVEX_MASK_Z_BCST_SAE)
    _evex_vl(F, "vrndscaleps", 1, 0, "M0F3A", 0x08, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full4", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vrndscalepd", 1, 1, "M0F3A", 0x09, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full8", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vgetmantps", 1, 0, "M0F3A", 0x26, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full4", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vgetmantpd", 1, 1, "M0F3A", 0x26, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full8", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vreduceps", 1, 0, "M0F3A", 0x56, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full4", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vreducepd", 1, 1, "M0F3A", 0x56, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full8", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vrangeps", 1, 0, "M0F3A", 0x50, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full4", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vrangepd", 1, 1, "M0F3A", 0x50, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full8", EVEX_MASK_Z_BCST_SAE, "Imm8")
    _evex_vl(F, "vcmpps", 0, 0, "M0F", 0xC2, lambda vr, rmb, _: [op("K", "Reg"), op(vr, "Vvvv"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full4", EVEX_ALLOW_MASK | EVEX_MASK_Z_BCST_SAE ^ EVEX_MASK_Z, "Imm8")
    _evex_vl(F, "vcmppd", 1, 1, "M0F", 0xC2, lambda vr, rmb, _: [op("K", "Reg"), op(vr, "Vvvv"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full8", EVEX_ALLOW_MASK | EVEX_MASK_Z_BCST_SAE ^ EVEX_MASK_Z, "Imm8")
    _evex_vl(F, "vfpclassps", 1, 0, "M0F3A", 0x66, lambda vr, rmb, _: [op("K", "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full4", EVEX_ALLOW_MASK | (EVEX_MASK_Z_BCST ^ EVEX_MASK_Z), "Imm8")
    _evex_vl(F, "vfpclasspd", 1, 1, "M0F3A", 0x66, lambda vr, rmb, _: [op("K", "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full8", EVEX_ALLOW_MASK | (EVEX_MASK_Z_BCST ^ EVEX_MASK_Z), "Imm8")

    # EVEX FMA3 (512-bit + VL with rounding & broadcast)
    for stem, opc in [
        ("vfmadd132", 0x98), ("vfmadd213", 0xA8), ("vfmadd231", 0xB8),
        ("vfmsub132", 0x9A), ("vfmsub213", 0xAA), ("vfmsub231", 0xBA),
        ("vfnmadd132", 0x9C), ("vfnmadd213", 0xAC), ("vfnmadd231", 0xBC),
        ("vfnmsub132", 0x9E), ("vfnmsub213", 0xAE), ("vfnmsub231", 0xBE),
    ]:
        _evex_vl(F, f"{stem}ps", 1, 0, "M0F38", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full4", EVEX_MASK_Z_BCST_RND)
        _evex_vl(F, f"{stem}pd", 1, 1, "M0F38", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full8", EVEX_MASK_Z_BCST_RND)

    # ------------------------------------------------------------------
    # AVX-512 Integer / BW / DQ / CD / IFMA / VBMI / VBMI2 / VNNI / BITALG / VPOPCNTDQ
    # ------------------------------------------------------------------
    int_3op_evex = [
        ("vpaddb", 1, 0, "M0F", 0xFC, "FullMem", EVEX_MASK_Z),
        ("vpaddw", 1, 0, "M0F", 0xFD, "FullMem", EVEX_MASK_Z),
        ("vpaddd", 1, 0, "M0F", 0xFE, "Full4", EVEX_MASK_Z_BCST),
        ("vpaddq", 1, 1, "M0F", 0xD4, "Full8", EVEX_MASK_Z_BCST),
        ("vpsubb", 1, 0, "M0F", 0xF8, "FullMem", EVEX_MASK_Z),
        ("vpsubw", 1, 0, "M0F", 0xF9, "FullMem", EVEX_MASK_Z),
        ("vpsubd", 1, 0, "M0F", 0xFA, "Full4", EVEX_MASK_Z_BCST),
        ("vpsubq", 1, 1, "M0F", 0xFB, "Full8", EVEX_MASK_Z_BCST),
        ("vpmullw", 1, 0, "M0F", 0xD5, "FullMem", EVEX_MASK_Z),
        ("vpmulld", 1, 0, "M0F38", 0x40, "Full4", EVEX_MASK_Z_BCST),
        ("vpmullq", 1, 1, "M0F38", 0x40, "Full8", EVEX_MASK_Z_BCST),
        ("vpmuldq", 1, 1, "M0F38", 0x28, "Full8", EVEX_MASK_Z_BCST),
        ("vpmuludq", 1, 1, "M0F", 0xF4, "Full8", EVEX_MASK_Z_BCST),
        ("vpshufb", 1, 0, "M0F38", 0x00, "FullMem", EVEX_MASK_Z),
        ("vpunpcklbw", 1, 0, "M0F", 0x60, "FullMem", EVEX_MASK_Z),
        ("vpunpcklwd", 1, 0, "M0F", 0x61, "FullMem", EVEX_MASK_Z),
        ("vpunpckldq", 1, 0, "M0F", 0x62, "Full4", EVEX_MASK_Z_BCST),
        ("vpunpcklqdq", 1, 1, "M0F", 0x6C, "Full8", EVEX_MASK_Z_BCST),
        ("vpunpckhbw", 1, 0, "M0F", 0x68, "FullMem", EVEX_MASK_Z),
        ("vpunpckhwd", 1, 0, "M0F", 0x69, "FullMem", EVEX_MASK_Z),
        ("vpunpckhdq", 1, 0, "M0F", 0x6A, "Full4", EVEX_MASK_Z_BCST),
        ("vpunpckhqdq", 1, 1, "M0F", 0x6D, "Full8", EVEX_MASK_Z_BCST),
        ("vpandd", 1, 0, "M0F", 0xDB, "Full4", EVEX_MASK_Z_BCST),
        ("vpandq", 1, 1, "M0F", 0xDB, "Full8", EVEX_MASK_Z_BCST),
        ("vpandnd", 1, 0, "M0F", 0xDF, "Full4", EVEX_MASK_Z_BCST),
        ("vpandnq", 1, 1, "M0F", 0xDF, "Full8", EVEX_MASK_Z_BCST),
        ("vpord", 1, 0, "M0F", 0xEB, "Full4", EVEX_MASK_Z_BCST),
        ("vporq", 1, 1, "M0F", 0xEB, "Full8", EVEX_MASK_Z_BCST),
        ("vpxord", 1, 0, "M0F", 0xEF, "Full4", EVEX_MASK_Z_BCST),
        ("vpxorq", 1, 1, "M0F", 0xEF, "Full8", EVEX_MASK_Z_BCST),
        ("vpminsd", 1, 0, "M0F38", 0x39, "Full4", EVEX_MASK_Z_BCST),
        ("vpminud", 1, 0, "M0F38", 0x3B, "Full4", EVEX_MASK_Z_BCST),
        ("vpminsq", 1, 1, "M0F38", 0x39, "Full8", EVEX_MASK_Z_BCST),
        ("vpminuq", 1, 1, "M0F38", 0x3B, "Full8", EVEX_MASK_Z_BCST),
        ("vpmaxsd", 1, 0, "M0F38", 0x3D, "Full4", EVEX_MASK_Z_BCST),
        ("vpmaxud", 1, 0, "M0F38", 0x3F, "Full4", EVEX_MASK_Z_BCST),
        ("vpmaxsq", 1, 1, "M0F38", 0x3D, "Full8", EVEX_MASK_Z_BCST),
        ("vpmaxuq", 1, 1, "M0F38", 0x3F, "Full8", EVEX_MASK_Z_BCST),
        ("vprolvd", 1, 0, "M0F38", 0x15, "Full4", EVEX_MASK_Z_BCST),
        ("vprolvq", 1, 1, "M0F38", 0x15, "Full8", EVEX_MASK_Z_BCST),
        ("vprorvd", 1, 0, "M0F38", 0x14, "Full4", EVEX_MASK_Z_BCST),
        ("vprorvq", 1, 1, "M0F38", 0x14, "Full8", EVEX_MASK_Z_BCST),
        # VBMI / Permute / Blend
        ("vpermb", 1, 0, "M0F38", 0x8D, "FullMem", EVEX_MASK_Z),
        ("vpermw", 1, 1, "M0F38", 0x8D, "FullMem", EVEX_MASK_Z),
        ("vpermd", 1, 0, "M0F38", 0x36, "Full4", EVEX_MASK_Z_BCST),
        ("vpermq", 1, 1, "M0F38", 0x36, "Full8", EVEX_MASK_Z_BCST),
        ("vpermps", 1, 0, "M0F38", 0x16, "Full4", EVEX_MASK_Z_BCST),
        ("vpermpd", 1, 1, "M0F38", 0x16, "Full8", EVEX_MASK_Z_BCST),
        ("vpermt2b", 1, 0, "M0F38", 0x7D, "FullMem", EVEX_MASK_Z),
        ("vpermt2w", 1, 1, "M0F38", 0x7D, "FullMem", EVEX_MASK_Z),
        ("vpermt2d", 1, 0, "M0F38", 0x7E, "Full4", EVEX_MASK_Z_BCST),
        ("vpermt2q", 1, 1, "M0F38", 0x7E, "Full8", EVEX_MASK_Z_BCST),
        ("vpermi2b", 1, 0, "M0F38", 0x75, "FullMem", EVEX_MASK_Z),
        ("vpermi2w", 1, 1, "M0F38", 0x75, "FullMem", EVEX_MASK_Z),
        ("vpermi2d", 1, 0, "M0F38", 0x76, "Full4", EVEX_MASK_Z_BCST),
        ("vpermi2q", 1, 1, "M0F38", 0x76, "Full8", EVEX_MASK_Z_BCST),
        ("vpblendmb", 1, 0, "M0F38", 0x66, "FullMem", EVEX_MASK_Z),
        ("vpblendmw", 1, 1, "M0F38", 0x66, "FullMem", EVEX_MASK_Z),
        ("vpblendmd", 1, 0, "M0F38", 0x64, "Full4", EVEX_MASK_Z_BCST),
        ("vpblendmq", 1, 1, "M0F38", 0x64, "Full8", EVEX_MASK_Z_BCST),
        ("vblendmps", 1, 0, "M0F38", 0x65, "Full4", EVEX_MASK_Z_BCST),
        ("vblendmpd", 1, 1, "M0F38", 0x65, "Full8", EVEX_MASK_Z_BCST),
        # IFMA / VNNI / VBMI2 variable funnels / BF16 / VAES / GFNI
        ("vpmadd52luq", 1, 1, "M0F38", 0xB4, "Full8", EVEX_MASK_Z_BCST),
        ("vpmadd52huq", 1, 1, "M0F38", 0xB5, "Full8", EVEX_MASK_Z_BCST),
        ("vpdpbusd", 1, 0, "M0F38", 0x50, "Full4", EVEX_MASK_Z_BCST),
        ("vpdpbusds", 1, 0, "M0F38", 0x51, "Full4", EVEX_MASK_Z_BCST),
        ("vpdpwssd", 1, 0, "M0F38", 0x52, "Full4", EVEX_MASK_Z_BCST),
        ("vpdpwssds", 1, 0, "M0F38", 0x53, "Full4", EVEX_MASK_Z_BCST),
        ("vpshldvw", 1, 1, "M0F38", 0x70, "FullMem", EVEX_MASK_Z),
        ("vpshldvd", 1, 0, "M0F38", 0x71, "Full4", EVEX_MASK_Z_BCST),
        ("vpshldvq", 1, 1, "M0F38", 0x71, "Full8", EVEX_MASK_Z_BCST),
        ("vpshrdvw", 1, 1, "M0F38", 0x72, "FullMem", EVEX_MASK_Z),
        ("vpshrdvd", 1, 0, "M0F38", 0x73, "Full4", EVEX_MASK_Z_BCST),
        ("vpshrdvq", 1, 1, "M0F38", 0x73, "Full8", EVEX_MASK_Z_BCST),
        ("vdpbf16ps", 2, 0, "M0F38", 0x52, "Full4", EVEX_MASK_Z_BCST),
        ("vcvtne2ps2bf16", 3, 0, "M0F38", 0x72, "Full4", EVEX_MASK_Z_BCST),
        ("vaesenc", 1, 0, "M0F38", 0xDC, "FullMem", 0),
        ("vaesenclast", 1, 0, "M0F38", 0xDD, "FullMem", 0),
        ("vaesdec", 1, 0, "M0F38", 0xDE, "FullMem", 0),
        ("vaesdeclast", 1, 0, "M0F38", 0xDF, "FullMem", 0),
        ("vgf2p8mulb", 1, 0, "M0F38", 0xCF, "FullMem", EVEX_MASK_Z),
    ]
    for mnem, pp, w, omap, opc, tup, fl in int_3op_evex:
        widths = (2,) if mnem.startswith("vaes") else (0, 1, 2)
        if mnem in ("vpermd", "vpermq", "vpermps", "vpermpd"):
            widths = (1, 2)
        _evex_vl(F, mnem, pp, w, omap, opc, lambda vr, rmb, rmm, fl=fl: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb if (fl & 4) else rmm, "Rm")], tup, fl, widths=widths)

    # 2-op EVEX (CD / VPOPCNTDQ / BITALG / compress / expand / abs)
    int_2op_evex = [
        ("vplzcntd", 1, 0, "M0F38", 0x44, "Full4", EVEX_MASK_Z_BCST),
        ("vplzcntq", 1, 1, "M0F38", 0x44, "Full8", EVEX_MASK_Z_BCST),
        ("vpconflictd", 1, 0, "M0F38", 0xC4, "Full4", EVEX_MASK_Z_BCST),
        ("vpconflictq", 1, 1, "M0F38", 0xC4, "Full8", EVEX_MASK_Z_BCST),
        ("vpopcntb", 1, 0, "M0F38", 0x54, "FullMem", EVEX_MASK_Z),
        ("vpopcntw", 1, 1, "M0F38", 0x54, "FullMem", EVEX_MASK_Z),
        ("vpopcntd", 1, 0, "M0F38", 0x55, "Full4", EVEX_MASK_Z_BCST),
        ("vpopcntq", 1, 1, "M0F38", 0x55, "Full8", EVEX_MASK_Z_BCST),
        ("vpabsb", 1, 0, "M0F38", 0x1C, "FullMem", EVEX_MASK_Z),
        ("vpabsw", 1, 0, "M0F38", 0x1D, "FullMem", EVEX_MASK_Z),
        ("vpabsd", 1, 0, "M0F38", 0x1E, "Full4", EVEX_MASK_Z_BCST),
        ("vpabsq", 1, 1, "M0F38", 0x1F, "Full8", EVEX_MASK_Z_BCST),
        ("vpexpandb", 1, 0, "M0F38", 0x62, "Tuple1Scalar1", EVEX_MASK_Z),
        ("vpexpandw", 1, 1, "M0F38", 0x62, "Tuple1Scalar2", EVEX_MASK_Z),
        ("vpexpandd", 1, 0, "M0F38", 0x89, "Tuple1Scalar4", EVEX_MASK_Z),
        ("vpexpandq", 1, 1, "M0F38", 0x89, "Tuple1Scalar8", EVEX_MASK_Z),
        ("vexpandps", 1, 0, "M0F38", 0x88, "Tuple1Scalar4", EVEX_MASK_Z),
        ("vexpandpd", 1, 1, "M0F38", 0x88, "Tuple1Scalar8", EVEX_MASK_Z),
    ]
    for mnem, pp, w, omap, opc, tup, fl in int_2op_evex:
        _evex_vl(F, mnem, pp, w, omap, opc, lambda vr, rmb, rmm, fl=fl: [op(vr, "Reg"), op(rmb if (fl & 4) else rmm, "Rm")], tup, fl)

    # Compress (dst is Rm, src is Reg)
    for mnem, w, opc, tup in [
        ("vpcompressb", 0, 0x63, "Tuple1Scalar1"), ("vpcompressw", 1, 0x63, "Tuple1Scalar2"),
        ("vpcompressd", 0, 0x8B, "Tuple1Scalar4"), ("vpcompressq", 1, 0x8B, "Tuple1Scalar8"),
        ("vcompressps", 0, 0x8A, "Tuple1Scalar4"), ("vcompresspd", 1, 0x8A, "Tuple1Scalar8"),
    ]:
        _evex_vl(F, mnem, 1, w, "M0F38", opc, lambda vr, _, rmm: [op(rmm, "Rm"), op(vr, "Reg")], tup, EVEX_MASK_Z)

    # EVEX imm8 ops: vpternlog, valign, vpshld/vpshrd, vpcmp*, vpclmulqdq 512, vgf2p8affine* 512
    for mnem, w, omap, opc, tup, fl in [
        ("vpternlogd", 0, "M0F3A", 0x25, "Full4", EVEX_MASK_Z_BCST),
        ("vpternlogq", 1, "M0F3A", 0x25, "Full8", EVEX_MASK_Z_BCST),
        ("valignd", 0, "M0F3A", 0x03, "Full4", EVEX_MASK_Z_BCST),
        ("valignq", 1, "M0F3A", 0x03, "Full8", EVEX_MASK_Z_BCST),
        ("vpshldw", 1, "M0F3A", 0x70, "FullMem", EVEX_MASK_Z),
        ("vpshldd", 0, "M0F3A", 0x71, "Full4", EVEX_MASK_Z_BCST),
        ("vpshldq", 1, "M0F3A", 0x71, "Full8", EVEX_MASK_Z_BCST),
        ("vpshrdw", 1, "M0F3A", 0x72, "FullMem", EVEX_MASK_Z),
        ("vpshrdd", 0, "M0F3A", 0x73, "Full4", EVEX_MASK_Z_BCST),
        ("vpshrdq", 1, "M0F3A", 0x73, "Full8", EVEX_MASK_Z_BCST),
        ("vgf2p8affineqb", 1, "M0F3A", 0xCE, "Full8", EVEX_MASK_Z_BCST),
        ("vgf2p8affineinvqb", 1, "M0F3A", 0xCF, "Full8", EVEX_MASK_Z_BCST),
    ]:
        _evex_vl(F, mnem, 1, w, omap, opc, lambda vr, rmb, rmm, fl=fl: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb if (fl & 4) else rmm, "Rm"), op("Imm8", "Imm8")], tup, fl, "Imm8")

    # 512-bit EVEX vpclmulqdq (W0)
    F.append(evex("vpclmulqdq", 1, 2, 0, "M0F3A", 0x44, ("Reg",), [op("Zmm", "Reg"), op("Zmm", "Vvvv"), op("ZmmM512", "Rm"), op("Imm8", "Imm8")], tup="FullMem", flags=0, disp_imm="Imm8"))

    # EVEX rotates & shifts by imm8 (vprold/q, vprord/q, vpsll*/vpsrl*/vpsra*)
    for mnem, w, opc, ext, tup, fl in [
        ("vprold", 0, 0x72, 1, "Full4", EVEX_MASK_Z_BCST),
        ("vprolq", 1, 0x72, 1, "Full8", EVEX_MASK_Z_BCST),
        ("vprord", 0, 0x72, 0, "Full4", EVEX_MASK_Z_BCST),
        ("vprorq", 1, 0x72, 0, "Full8", EVEX_MASK_Z_BCST),
        ("vpsllw", 0, 0x71, 6, "FullMem", EVEX_MASK_Z),
        ("vpsrlw", 0, 0x71, 2, "FullMem", EVEX_MASK_Z),
        ("vpsraw", 0, 0x71, 4, "FullMem", EVEX_MASK_Z),
        ("vpslld", 0, 0x72, 6, "Full4", EVEX_MASK_Z_BCST),
        ("vpsrld", 0, 0x72, 2, "Full4", EVEX_MASK_Z_BCST),
        ("vpsrad", 0, 0x72, 4, "Full4", EVEX_MASK_Z_BCST),
        ("vpsllq", 1, 0x73, 6, "Full8", EVEX_MASK_Z_BCST),
        ("vpsrlq", 1, 0x73, 2, "Full8", EVEX_MASK_Z_BCST),
        ("vpsraq", 1, 0x72, 4, "Full8", EVEX_MASK_Z_BCST),
        ("vpslldq", 0, 0x73, 7, "FullMem", 0),
        ("vpsrldq", 0, 0x73, 3, "FullMem", 0),
    ]:
        for ll in (0, 1, 2):
            vr = ("Xmm", "Ymm", "Zmm")[ll]
            rm_k = (("XmmM128Bcst", "YmmM256Bcst", "ZmmM512Bcst") if (fl & 4) else ("XmmM128", "YmmM256", "ZmmM512"))[ll]
            F.append(evex(mnem, 1, ll, w, "M0F", opc, ("Ext", ext), [op(vr, "Vvvv"), op(rm_k, "Rm"), op("Imm8", "Imm8")], tup=tup, flags=fl, disp_imm="Imm8"))

    # EVEX mask-producing compares & tests & BITALG vpshufbitqmb & VP2INTERSECT
    for mnem, w, opc, tup, bcst in [
        ("vpcmpb", 0, 0x3F, "FullMem", False), ("vpcmpub", 0, 0x3E, "FullMem", False),
        ("vpcmpw", 1, 0x3F, "FullMem", False), ("vpcmpuw", 1, 0x3E, "FullMem", False),
        ("vpcmpd", 0, 0x1F, "Full4", True), ("vpcmpud", 0, 0x1E, "Full4", True),
        ("vpcmpq", 1, 0x1F, "Full8", True), ("vpcmpuq", 1, 0x1E, "Full8", True),
    ]:
        fl = EVEX_ALLOW_MASK | (EVEX_MASK_Z_BCST ^ EVEX_MASK_Z if bcst else 0)
        _evex_vl(F, mnem, 1, w, "M0F3A", opc, lambda vr, rmb, rmm, b=bcst: [op("K", "Reg"), op(vr, "Vvvv"), op(rmb if b else rmm, "Rm"), op("Imm8", "Imm8")], tup, fl, "Imm8")

    for mnem, pp, w, opc, tup, bcst in [
        ("vptestmb", 1, 0, 0x26, "FullMem", False), ("vptestmw", 1, 1, 0x26, "FullMem", False),
        ("vptestmd", 1, 0, 0x27, "Full4", True), ("vptestmq", 1, 1, 0x27, "Full8", True),
        ("vptestnmb", 2, 0, 0x26, "FullMem", False), ("vptestnmw", 2, 1, 0x26, "FullMem", False),
        ("vptestnmd", 2, 0, 0x27, "Full4", True), ("vptestnmq", 2, 1, 0x27, "Full8", True),
        ("vpshufbitqmb", 1, 0, 0x8F, "FullMem", False),
        ("vp2intersectd", 3, 0, 0x68, "Full4", True), ("vp2intersectq", 3, 1, 0x68, "Full8", True),
    ]:
        fl = 0 if mnem.startswith("vp2intersect") else (EVEX_ALLOW_MASK | (EVEX_MASK_Z_BCST ^ EVEX_MASK_Z if bcst else 0))
        dst_k = "KEven" if mnem.startswith("vp2intersect") else "K"
        _evex_vl(F, mnem, pp, w, "M0F38", opc, lambda vr, rmb, rmm, b=bcst, dk=dst_k: [op(dk, "Reg"), op(vr, "Vvvv"), op(rmb if b else rmm, "Rm")], tup, fl)

    # Mask <-> Vector conversions (DQ/BW)
    for mnem, pp, w, opc, to_mask in [
        ("vpmovb2m", 2, 0, 0x29, True), ("vpmovw2m", 2, 1, 0x29, True),
        ("vpmovd2m", 2, 0, 0x39, True), ("vpmovq2m", 2, 1, 0x39, True),
        ("vpmovm2b", 2, 0, 0x28, False), ("vpmovm2w", 2, 1, 0x28, False),
        ("vpmovm2d", 2, 0, 0x38, False), ("vpmovm2q", 2, 1, 0x38, False),
    ]:
        if to_mask:
            _evex_vl(F, mnem, pp, w, "M0F38", opc, lambda vr, _, __: [op("K", "Reg"), op(vr, "Rm")], "FullMem", 0)
        else:
            _evex_vl(F, mnem, pp, w, "M0F38", opc, lambda vr, _, __: [op(vr, "Reg"), op("K", "Rm")], "FullMem", 0)

    # ------------------------------------------------------------------
    # AVX-512 FP16 (Map5 / Map6)
    # ------------------------------------------------------------------
    for stem, opc, fl in [
        ("vaddph", 0x58, EVEX_MASK_Z_BCST_RND), ("vsubph", 0x5C, EVEX_MASK_Z_BCST_RND),
        ("vmulph", 0x59, EVEX_MASK_Z_BCST_RND), ("vdivph", 0x5E, EVEX_MASK_Z_BCST_RND),
        ("vminph", 0x5D, EVEX_MASK_Z_BCST_SAE), ("vmaxph", 0x5F, EVEX_MASK_Z_BCST_SAE),
    ]:
        _evex_vl(F, stem, 0, 0, "Map5", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full2", fl)

    for stem, opc, fl in [
        ("vaddsh", 0x58, EVEX_MASK_Z_RND), ("vsubsh", 0x5C, EVEX_MASK_Z_RND),
        ("vmulsh", 0x59, EVEX_MASK_Z_RND), ("vdivsh", 0x5E, EVEX_MASK_Z_RND),
        ("vminsh", 0x5D, EVEX_MASK_Z_SAE), ("vmaxsh", 0x5F, EVEX_MASK_Z_SAE),
    ]:
        F.append(evex(stem, 2, 3, 0, "Map5", opc, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM16", "Rm")], tup="Tuple1Scalar2", flags=fl))

    _evex_vl(F, "vsqrtph", 0, 0, "Map5", 0x51, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full2", EVEX_MASK_Z_BCST_RND)
    _evex_vl(F, "vrcpph", 1, 0, "Map6", 0x4C, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full2", EVEX_MASK_Z_BCST)
    _evex_vl(F, "vrsqrtph", 1, 0, "Map6", 0x4E, lambda vr, rmb, _: [op(vr, "Reg"), op(rmb, "Rm")], "Full2", EVEX_MASK_Z_BCST)
    for stem, opc in [
        ("vfmadd132ph", 0x98), ("vfmadd213ph", 0xA8), ("vfmadd231ph", 0xB8),
        ("vfmsub213ph", 0xAA), ("vfnmadd213ph", 0xAC), ("vfnmsub213ph", 0xAE),
    ]:
        _evex_vl(F, stem, 1, 0, "Map6", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full2", EVEX_MASK_Z_BCST_RND)
    for stem, pp, opc in [
        ("vfmaddcph", 2, 0x56), ("vfcmaddcph", 3, 0x56),
        ("vfmulcph", 2, 0xD6), ("vfcmulcph", 3, 0xD6),
    ]:
        _evex_vl(F, stem, pp, 0, "Map6", opc, lambda vr, rmb, _: [op(vr, "Reg"), op(vr, "Vvvv"), op(rmb, "Rm")], "Full4", EVEX_MASK_Z_BCST_RND)
    _evex_vl(F, "vcmpph", 0, 0, "M0F3A", 0xC2, lambda vr, rmb, _: [op("K", "Reg"), op(vr, "Vvvv"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full2", EVEX_ALLOW_MASK | (EVEX_MASK_Z_BCST_SAE ^ EVEX_MASK_Z), "Imm8")
    _evex_vl(F, "vfpclassph", 0, 0, "M0F3A", 0x66, lambda vr, rmb, _: [op("K", "Reg"), op(rmb, "Rm"), op("Imm8", "Imm8")], "Full2", EVEX_ALLOW_MASK | (EVEX_MASK_Z_BCST ^ EVEX_MASK_Z), "Imm8")
    F.append(evex("vcomish", 0, 3, 0, "Map5", 0x2F, ("Reg",), [op("Xmm", "Reg"), op("XmmM16", "Rm")], tup="Tuple1Scalar2", flags=EVEX_MASK_Z_SAE ^ EVEX_MASK_Z))
    F.append(evex("vucomish", 0, 3, 0, "Map5", 0x2E, ("Reg",), [op("Xmm", "Reg"), op("XmmM16", "Rm")], tup="Tuple1Scalar2", flags=EVEX_MASK_Z_SAE ^ EVEX_MASK_Z))
    F.append(evex("vmovw", 1, 0, 0, "Map5", 0x6E, ("Reg",), [op("Xmm", "Reg"), op("Rm32", "Rm")], tup="Tuple1Scalar2", flags=0))
    F.append(evex("vmovw", 1, 0, 0, "Map5", 0x7E, ("Reg",), [op("Rm32", "Rm"), op("Xmm", "Reg")], tup="Tuple1Scalar2", flags=0))
    F.append(evex("vmovsh", 2, 3, 0, "Map5", 0x10, ("Reg",), [op("Xmm", "Reg"), op("M16", "Rm")], tup="Tuple1Scalar2", flags=EVEX_MASK_Z))
    F.append(evex("vmovsh", 2, 3, 0, "Map5", 0x11, ("Reg",), [op("M16", "Rm"), op("Xmm", "Reg")], tup="Tuple1Scalar2", flags=EVEX_ALLOW_MASK))
    F.append(evex("vmovsh", 2, 3, 0, "Map5", 0x10, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Xmm", "Rm")], tup="Tuple1Scalar2", flags=EVEX_MASK_Z))
    # AVX-512 FP16 / BF16 conversions & broadcasts & down-converts
    F.append(evex("vcvtph2psx", 1, 0, 0, "Map6", 0x13, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Rm")], tup="Half2", flags=EVEX_MASK_Z_BCST))
    F.append(evex("vcvtph2psx", 1, 1, 0, "Map6", 0x13, ("Reg",), [op("Ymm", "Reg"), op("Xmm", "Rm")], tup="Half2", flags=EVEX_MASK_Z_BCST))
    F.append(evex("vcvtph2psx", 1, 2, 0, "Map6", 0x13, ("Reg",), [op("Zmm", "Reg"), op("Ymm", "Rm")], tup="Half2", flags=EVEX_MASK_Z_BCST_SAE))
    F.append(evex("vcvtps2phx", 1, 0, 0, "Map5", 0x1D, ("Reg",), [op("Xmm", "Reg"), op("XmmM128Bcst", "Rm")], tup="Full4", flags=EVEX_MASK_Z_BCST))
    F.append(evex("vcvtps2phx", 1, 1, 0, "Map5", 0x1D, ("Reg",), [op("Xmm", "Reg"), op("YmmM256Bcst", "Rm")], tup="Full4", flags=EVEX_MASK_Z_BCST))
    F.append(evex("vcvtps2phx", 1, 2, 0, "Map5", 0x1D, ("Reg",), [op("Ymm", "Reg"), op("ZmmM512Bcst", "Rm")], tup="Full4", flags=EVEX_MASK_Z_BCST_RND))
    F.append(evex("vcvtneps2bf16", 2, 0, 0, "M0F38", 0x72, ("Reg",), [op("Xmm", "Reg"), op("XmmM128Bcst", "Rm")], tup="Full4", flags=EVEX_MASK_Z_BCST))
    F.append(evex("vcvtneps2bf16", 2, 1, 0, "M0F38", 0x72, ("Reg",), [op("Xmm", "Reg"), op("YmmM256Bcst", "Rm")], tup="Full4", flags=EVEX_MASK_Z_BCST))
    F.append(evex("vcvtneps2bf16", 2, 2, 0, "M0F38", 0x72, ("Reg",), [op("Ymm", "Reg"), op("ZmmM512Bcst", "Rm")], tup="Full4", flags=EVEX_MASK_Z_BCST))
    for mnem, opc, gprk, tup in [
        ("vpbroadcastb", 0x7A, "R32", "Tuple1Scalar1"),
        ("vpbroadcastw", 0x7B, "R32", "Tuple1Scalar2"),
        ("vpbroadcastd", 0x7C, "R32", "Tuple1Scalar4"),
        ("vpbroadcastq", 0x7C, "R64", "Tuple1Scalar8"),
    ]:
        w = 1 if gprk == "R64" else 0
        for ll in (0, 1, 2):
            vr = ("Xmm", "Ymm", "Zmm")[ll]
            F.append(evex(mnem, 1, ll, w, "M0F38", opc, ("Reg",), [op(vr, "Reg"), op(gprk, "Rm")], tup=tup, flags=EVEX_MASK_Z))
    for mnem, opc, tup in [
        ("vpbroadcastb", 0x78, "Tuple1Scalar1"), ("vpbroadcastw", 0x79, "Tuple1Scalar2"),
        ("vpbroadcastd", 0x58, "Tuple1Scalar4"), ("vpbroadcastq", 0x59, "Tuple1Scalar8"),
        ("vbroadcastss", 0x18, "Tuple1Scalar4"), ("vbroadcastsd", 0x19, "Tuple1Scalar8"),
    ]:
        w = 1 if mnem in ("vbroadcastsd", "vpbroadcastq") else 0
        widths = (1, 2) if mnem == "vbroadcastsd" else (0, 1, 2)
        for ll in widths:
            vr = ("Xmm", "Ymm", "Zmm")[ll]
            F.append(evex(mnem, 1, ll, w, "M0F38", opc, ("Reg",), [op(vr, "Reg"), op("Xmm", "Rm")], tup=tup, flags=EVEX_MASK_Z))
    for mnem, opc in [
        ("vpmovdb", 0x31), ("vpmovsdb", 0x21), ("vpmovusdb", 0x11),
        ("vpmovdw", 0x33), ("vpmovsdw", 0x23), ("vpmovusdw", 0x13),
        ("vpmovqb", 0x32), ("vpmovsqb", 0x22), ("vpmovusqb", 0x12),
        ("vpmovqw", 0x34), ("vpmovsqw", 0x24), ("vpmovusqw", 0x14),
        ("vpmovqd", 0x35), ("vpmovsqd", 0x25), ("vpmovusqd", 0x15),
        ("vpmovwb", 0x30), ("vpmovswb", 0x20), ("vpmovuswb", 0x10),
    ]:
        dst512 = "Ymm" if mnem.endswith(("dw", "qd", "wb")) else "Xmm"
        F.append(evex(mnem, 2, 2, 0, "M0F38", opc, ("Reg",), [op(dst512, "Rm"), op("Zmm", "Reg")], tup="HalfMem", flags=EVEX_MASK_Z))

    return F
