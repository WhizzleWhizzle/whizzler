# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room x86-64 SSE..SSE4.2, AVX/AVX2, FMA3, F16C, AES/SHA/GFNI/VAES/VNNI/SM3/SM4/AVX-NE-CONVERT ISA forms."""

from __future__ import annotations
from typing import List
from x86_model import X86Form, legacy, vex, op


def build_forms() -> List[X86Form]:
    F: List[X86Form] = []

    # ------------------------------------------------------------------
    # SSE / SSE2 / SSE3 / SSSE3 / SSE4.1 / SSE4.2 (legacy xmm, xmm/m)
    # ------------------------------------------------------------------
    # Moves (reg-reg / load + store)
    sse_moves = [
        ("movaps", "Legacy", 0x28, 0x29), ("movups", "Legacy", 0x10, 0x11),
        ("movapd", "Legacy66", 0x28, 0x29), ("movupd", "Legacy66", 0x10, 0x11),
        ("movdqa", "Legacy66", 0x6F, 0x7F), ("movdqu", "LegacyF3", 0x6F, 0x7F),
    ]
    for mnem, pref, ld, st in sse_moves:
        F.append(legacy(mnem, "M0F", ld, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")], prefix=pref))
        F.append(legacy(mnem, "M0F", st, ("Reg",), [op("M128", "Rm"), op("Xmm", "Reg")], prefix=pref))

    # Scalar moves & GPR<->XMM
    F.append(legacy("movss", "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("XmmM32", "Rm")], prefix="LegacyF3"))
    F.append(legacy("movss", "M0F", 0x11, ("Reg",), [op("M32", "Rm"), op("Xmm", "Reg")], prefix="LegacyF3"))
    F.append(legacy("movsd", "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("XmmM64", "Rm")], prefix="LegacyF2"))
    F.append(legacy("movsd", "M0F", 0x11, ("Reg",), [op("M64", "Rm"), op("Xmm", "Reg")], prefix="LegacyF2"))
    F.append(legacy("movd", "M0F", 0x6E, ("Reg",), [op("Xmm", "Reg"), op("Rm32", "Rm")], prefix="Legacy66"))
    F.append(legacy("movd", "M0F", 0x7E, ("Reg",), [op("Rm32", "Rm"), op("Xmm", "Reg")], prefix="Legacy66"))
    F.append(legacy("movq", "M0F", 0x6E, ("Reg",), [op("Xmm", "Reg"), op("Rm64", "Rm")], prefix="Legacy66RexW"))
    F.append(legacy("movq", "M0F", 0x7E, ("Reg",), [op("Rm64", "Rm"), op("Xmm", "Reg")], prefix="Legacy66RexW"))
    F.append(legacy("movq", "M0F", 0x7E, ("Reg",), [op("Xmm", "Reg"), op("XmmM64", "Rm")], prefix="LegacyF3"))
    F.append(legacy("movq", "M0F", 0xD6, ("Reg",), [op("M64", "Rm"), op("Xmm", "Reg")], prefix="Legacy66"))
    F.append(legacy("movddup", "M0F", 0x12, ("Reg",), [op("Xmm", "Reg"), op("XmmM64", "Rm")], prefix="LegacyF2"))
    F.append(legacy("movshdup", "M0F", 0x16, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")], prefix="LegacyF3"))
    F.append(legacy("movsldup", "M0F", 0x12, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")], prefix="LegacyF3"))
    F.append(legacy("lddqu", "M0F", 0xF0, ("Reg",), [op("Xmm", "Reg"), op("M128", "Rm")], prefix="LegacyF2"))
    F.append(legacy("pmovmskb", "M0F", 0xD7, ("Reg",), [op("R32", "Reg"), op("Xmm", "Rm")], prefix="Legacy66"))
    F.append(legacy("movmskps", "M0F", 0x50, ("Reg",), [op("R32", "Reg"), op("Xmm", "Rm")]))
    F.append(legacy("movmskpd", "M0F", 0x50, ("Reg",), [op("R32", "Reg"), op("Xmm", "Rm")], prefix="Legacy66"))

    # SSE FP binary ops (ps, pd, ss, sd)
    fp_bin = [
        ("add", 0x58), ("sub", 0x5C), ("mul", 0x59), ("div", 0x5E),
        ("min", 0x5D), ("max", 0x5F), ("sqrt", 0x51),
    ]
    for stem, opc in fp_bin:
        F.append(legacy(f"{stem}ps", "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
        F.append(legacy(f"{stem}pd", "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")], prefix="Legacy66"))
        F.append(legacy(f"{stem}ss", "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("XmmM32", "Rm")], prefix="LegacyF3"))
        F.append(legacy(f"{stem}sd", "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("XmmM64", "Rm")], prefix="LegacyF2"))

    # SSE FP logical, rcp/rsqrt, hadd/hsub/addsub, compare, unpck
    for mnem, pref, opc in [
        ("rcpps", "Legacy", 0x53), ("rsqrtps", "Legacy", 0x52),
        ("rcpss", "LegacyF3", 0x53), ("rsqrtss", "LegacyF3", 0x52),
        ("andps", "Legacy", 0x54), ("andpd", "Legacy66", 0x54),
        ("andnps", "Legacy", 0x55), ("andnpd", "Legacy66", 0x55),
        ("orps", "Legacy", 0x56), ("orpd", "Legacy66", 0x56),
        ("xorps", "Legacy", 0x57), ("xorpd", "Legacy66", 0x57),
        ("haddps", "LegacyF2", 0x7C), ("haddpd", "Legacy66", 0x7C),
        ("hsubps", "LegacyF2", 0x7D), ("hsubpd", "Legacy66", 0x7D),
        ("addsubps", "LegacyF2", 0xD0), ("addsubpd", "Legacy66", 0xD0),
        ("ucomiss", "Legacy", 0x2E), ("ucomisd", "Legacy66", 0x2E),
        ("comiss", "Legacy", 0x2F), ("comisd", "Legacy66", 0x2F),
        ("unpcklps", "Legacy", 0x14), ("unpcklpd", "Legacy66", 0x14),
        ("unpckhps", "Legacy", 0x15), ("unpckhpd", "Legacy66", 0x15),
    ]:
        rmk = "XmmM32" if mnem.endswith("ss") else ("XmmM64" if mnem.endswith("sd") else "XmmM128")
        F.append(legacy(mnem, "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op(rmk, "Rm")], prefix=pref))

    # SSE integer binary (0F, 66 prefix)
    sse_int_0f = [
        ("paddb", 0xFC), ("paddw", 0xFD), ("paddd", 0xFE), ("paddq", 0xD4),
        ("paddsb", 0xEC), ("paddsw", 0xED), ("paddusb", 0xDC), ("paddusw", 0xDD),
        ("psubb", 0xF8), ("psubw", 0xF9), ("psubd", 0xFA), ("psubq", 0xFB),
        ("psubsb", 0xE8), ("psubsw", 0xE9), ("psubusb", 0xD8), ("psubusw", 0xD9),
        ("pmullw", 0xD5), ("pmulhw", 0xE5), ("pmulhuw", 0xE4), ("pmuludq", 0xF4),
        ("pmaddwd", 0xF5), ("pavgb", 0xE0), ("pavgw", 0xE3), ("psadbw", 0xF6),
        ("pminub", 0xDA), ("pmaxub", 0xDE), ("pminsw", 0xEA), ("pmaxsw", 0xEE),
        ("pand", 0xDB), ("pandn", 0xDF), ("por", 0xEB), ("pxor", 0xEF),
        ("pcmpeqb", 0x74), ("pcmpeqw", 0x75), ("pcmpeqd", 0x76),
        ("pcmpgtb", 0x64), ("pcmpgtw", 0x65), ("pcmpgtd", 0x66),
        ("punpcklbw", 0x60), ("punpcklwd", 0x61), ("punpckldq", 0x62), ("punpcklqdq", 0x6C),
        ("punpckhbw", 0x68), ("punpckhwd", 0x69), ("punpckhdq", 0x6A), ("punpckhqdq", 0x6D),
        ("packsswb", 0x63), ("packssdw", 0x6B), ("packuswb", 0x67),
        ("psllw", 0xF1), ("pslld", 0xF2), ("psllq", 0xF3),
        ("psrlw", 0xD1), ("psrld", 0xD2), ("psrlq", 0xD3),
        ("psraw", 0xE1), ("psrad", 0xE2),
    ]
    for mnem, opc in sse_int_0f:
        F.append(legacy(mnem, "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")], prefix="Legacy66"))

    # SSE shifts by imm8
    for mnem, opc, ext in [
        ("psllw", 0x71, 6), ("psrlw", 0x71, 2), ("psraw", 0x71, 4),
        ("pslld", 0x72, 6), ("psrld", 0x72, 2), ("psrad", 0x72, 4),
        ("psllq", 0x73, 6), ("psrlq", 0x73, 2), ("pslldq", 0x73, 7), ("psrldq", 0x73, 3),
    ]:
        F.append(legacy(mnem, "M0F", opc, ("Ext", ext), [op("Xmm", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66", disp_imm="Imm8"))

    # SSSE3 / SSE4.1 / SSE4.2 (0F 38, 66 prefix)
    sse_0f38 = [
        ("pshufb", 0x00), ("phaddw", 0x01), ("phaddd", 0x02), ("phaddsw", 0x03),
        ("pmaddubsw", 0x04), ("phsubw", 0x05), ("phsubd", 0x06), ("phsubsw", 0x07),
        ("psignb", 0x08), ("psignw", 0x09), ("psignd", 0x0A), ("pmulhrsw", 0x0B),
        ("pabsb", 0x1C), ("pabsw", 0x1D), ("pabsd", 0x1E),
        ("ptest", 0x17), ("pmuldq", 0x28), ("pcmpeqq", 0x29), ("packusdw", 0x2B),
        ("pcmpgtq", 0x37), ("pminsb", 0x38), ("pminsd", 0x39), ("pminuw", 0x3A),
        ("pminud", 0x3B), ("pmaxsb", 0x3C), ("pmaxsd", 0x3D), ("pmaxuw", 0x3E),
        ("pmaxud", 0x3F), ("pmulld", 0x40), ("phminposuw", 0x41),
        ("pmovsxbw", 0x20), ("pmovsxbd", 0x21), ("pmovsxbq", 0x22),
        ("pmovsxwd", 0x23), ("pmovsxwq", 0x24), ("pmovsxdq", 0x25),
        ("pmovzxbw", 0x30), ("pmovzxbd", 0x31), ("pmovzxbq", 0x32),
        ("pmovzxwd", 0x33), ("pmovzxwq", 0x34), ("pmovzxdq", 0x35),
        # AES-NI
        ("aesimc", 0xDB), ("aesenc", 0xDC), ("aesenclast", 0xDD),
        ("aesdec", 0xDE), ("aesdeclast", 0xDF),
        # GFNI legacy
        ("gf2p8mulb", 0xCF),
    ]
    for mnem, opc in sse_0f38:
        F.append(legacy(mnem, "M0F38", opc, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")], prefix="Legacy66"))

    # SSE imm8 ops (0F / 0F 3A)
    for mnem, omap, pref, opc in [
        ("shufps", "M0F", "Legacy", 0xC6), ("shufpd", "M0F", "Legacy66", 0xC6),
        ("pshufd", "M0F", "Legacy66", 0x70), ("pshufhw", "M0F", "LegacyF3", 0x70), ("pshuflw", "M0F", "LegacyF2", 0x70),
        ("cmpps", "M0F", "Legacy", 0xC2), ("cmppd", "M0F", "Legacy66", 0xC2),
        ("cmpss", "M0F", "LegacyF3", 0xC2), ("cmpsd", "M0F", "LegacyF2", 0xC2),
        ("roundps", "M0F3A", "Legacy66", 0x08), ("roundpd", "M0F3A", "Legacy66", 0x09),
        ("roundss", "M0F3A", "Legacy66", 0x0A), ("roundsd", "M0F3A", "Legacy66", 0x0B),
        ("blendps", "M0F3A", "Legacy66", 0x0C), ("blendpd", "M0F3A", "Legacy66", 0x0D),
        ("pblendw", "M0F3A", "Legacy66", 0x0E), ("palignr", "M0F3A", "Legacy66", 0x0F),
        ("dpps", "M0F3A", "Legacy66", 0x40), ("dppd", "M0F3A", "Legacy66", 0x41),
        ("mpsadbw", "M0F3A", "Legacy66", 0x42),
        ("pclmulqdq", "M0F3A", "Legacy66", 0x44),
        ("pcmpestrm", "M0F3A", "Legacy66", 0x60), ("pcmpestri", "M0F3A", "Legacy66", 0x61),
        ("pcmpistrm", "M0F3A", "Legacy66", 0x62), ("pcmpistri", "M0F3A", "Legacy66", 0x63),
        ("aeskeygenassist", "M0F3A", "Legacy66", 0xDF),
        ("gf2p8affineqb", "M0F3A", "Legacy66", 0xCE),
        ("gf2p8affineinvqb", "M0F3A", "Legacy66", 0xCF),
    ]:
        F.append(legacy(mnem, omap, opc, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm"), op("Imm8", "Imm8")], prefix=pref, disp_imm="Imm8"))

    # SSE implicit-xmm0 blends + SHA-NI
    F.append(legacy("pblendvb", "M0F38", 0x10, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm"), op("Xmm0", "Implicit")], prefix="Legacy66"))
    F.append(legacy("blendvps", "M0F38", 0x14, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm"), op("Xmm0", "Implicit")], prefix="Legacy66"))
    F.append(legacy("blendvpd", "M0F38", 0x15, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm"), op("Xmm0", "Implicit")], prefix="Legacy66"))
    F.append(legacy("sha1nexte", "M0F38", 0xC8, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
    F.append(legacy("sha1msg1", "M0F38", 0xC9, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
    F.append(legacy("sha1msg2", "M0F38", 0xCA, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
    F.append(legacy("sha256rnds2", "M0F38", 0xCB, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm"), op("Xmm0", "Implicit")]))
    F.append(legacy("sha256rnds2", "M0F38", 0xCB, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
    F.append(legacy("sha256msg1", "M0F38", 0xCC, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
    F.append(legacy("sha256msg2", "M0F38", 0xCD, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
    F.append(legacy("sha1rnds4", "M0F3A", 0xCC, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    # SSE conversions
    for mnem, pref, opc, dstk, srck in [
        ("cvtps2pd", "Legacy", 0x5A, "Xmm", "XmmM64"),
        ("cvtpd2ps", "Legacy66", 0x5A, "Xmm", "XmmM128"),
        ("cvtss2sd", "LegacyF3", 0x5A, "Xmm", "XmmM32"),
        ("cvtsd2ss", "LegacyF2", 0x5A, "Xmm", "XmmM64"),
        ("cvtdq2ps", "Legacy", 0x5B, "Xmm", "XmmM128"),
        ("cvtps2dq", "Legacy66", 0x5B, "Xmm", "XmmM128"),
        ("cvttps2dq", "LegacyF3", 0x5B, "Xmm", "XmmM128"),
        ("cvtdq2pd", "LegacyF3", 0xE6, "Xmm", "XmmM64"),
        ("cvtpd2dq", "LegacyF2", 0xE6, "Xmm", "XmmM128"),
        ("cvttpd2dq", "Legacy66", 0xE6, "Xmm", "XmmM128"),
        ("cvtsi2ss", "LegacyF3", 0x2A, "Xmm", "Rm32"),
        ("cvtsi2ss", "LegacyF3RexW", 0x2A, "Xmm", "Rm64"),
        ("cvtsi2sd", "LegacyF2", 0x2A, "Xmm", "Rm32"),
        ("cvtsi2sd", "LegacyF2RexW", 0x2A, "Xmm", "Rm64"),
        ("cvtss2si", "LegacyF3", 0x2D, "R32", "XmmM32"),
        ("cvtss2si", "LegacyF3RexW", 0x2D, "R64", "XmmM32"),
        ("cvttss2si", "LegacyF3", 0x2C, "R32", "XmmM32"),
        ("cvttss2si", "LegacyF3RexW", 0x2C, "R64", "XmmM32"),
        ("cvtsd2si", "LegacyF2", 0x2D, "R32", "XmmM64"),
        ("cvtsd2si", "LegacyF2RexW", 0x2D, "R64", "XmmM64"),
        ("cvttsd2si", "LegacyF2", 0x2C, "R32", "XmmM64"),
        ("cvttsd2si", "LegacyF2RexW", 0x2C, "R64", "XmmM64"),
    ]:
        F.append(legacy(mnem, "M0F", opc, ("Reg",), [op(dstk, "Reg"), op(srck, "Rm")], prefix=pref))

    # SSE4.1 element inserts (legacy xmm, r32/r64/m, imm8)
    F.append(legacy("pinsrb", "M0F3A", 0x20, ("Reg",), [op("Xmm", "Reg"), op("R32", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66", disp_imm="Imm8"))
    F.append(legacy("pinsrb", "M0F3A", 0x20, ("Reg",), [op("Xmm", "Reg"), op("M8", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66", disp_imm="Imm8"))
    F.append(legacy("pinsrw", "M0F", 0xC4, ("Reg",), [op("Xmm", "Reg"), op("R32", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66", disp_imm="Imm8"))
    F.append(legacy("pinsrw", "M0F", 0xC4, ("Reg",), [op("Xmm", "Reg"), op("M16", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66", disp_imm="Imm8"))
    F.append(legacy("pinsrd", "M0F3A", 0x22, ("Reg",), [op("Xmm", "Reg"), op("Rm32", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66", disp_imm="Imm8"))
    F.append(legacy("pinsrq", "M0F3A", 0x22, ("Reg",), [op("Xmm", "Reg"), op("Rm64", "Rm"), op("Imm8", "Imm8")], prefix="Legacy66RexW", disp_imm="Imm8"))

    # ------------------------------------------------------------------
    # AVX / AVX2 (VEX 128-bit & 256-bit)
    # ------------------------------------------------------------------
    F.append(vex("vzeroupper", 0, 0, 0, "M0F", 0x77, ("None",), []))
    F.append(vex("vzeroall", 0, 1, 0, "M0F", 0x77, ("None",), []))
    F.append(vex("vldmxcsr", 0, 0, 0, "M0F", 0xAE, ("Ext", 2), [op("M32", "Rm")]))
    F.append(vex("vstmxcsr", 0, 0, 0, "M0F", 0xAE, ("Ext", 3), [op("M32", "Rm")]))

    # VEX scalar moves (vmovss / vmovsd: load, store, and 3-op reg merge)
    F.append(vex("vmovss", 2, 0, 0, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("M32", "Rm")]))
    F.append(vex("vmovss", 2, 0, 0, "M0F", 0x11, ("Reg",), [op("M32", "Rm"), op("Xmm", "Reg")]))
    F.append(vex("vmovss", 2, 0, 0, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Xmm", "Rm")]))
    F.append(vex("vmovsd", 3, 0, 0, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("M64", "Rm")]))
    F.append(vex("vmovsd", 3, 0, 0, "M0F", 0x11, ("Reg",), [op("M64", "Rm"), op("Xmm", "Reg")]))
    F.append(vex("vmovsd", 3, 0, 0, "M0F", 0x10, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Xmm", "Rm")]))

    # VEX element inserts (vpinsrb / vpinsrw / vpinsrd / vpinsrq)
    F.append(vex("vpinsrb", 1, 0, 0, "M0F3A", 0x20, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("R32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vpinsrb", 1, 0, 0, "M0F3A", 0x20, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("M8", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vpinsrw", 1, 0, 0, "M0F", 0xC4, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("R32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vpinsrw", 1, 0, 0, "M0F", 0xC4, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("M16", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vpinsrd", 1, 0, 0, "M0F3A", 0x22, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Rm32", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vpinsrq", 1, 0, 1, "M0F3A", 0x22, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("Rm64", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    # VEX moves (128 & 256)
    for mnem, pp, ld, st in [
        ("vmovaps", 0, 0x28, 0x29), ("vmovups", 0, 0x10, 0x11),
        ("vmovapd", 1, 0x28, 0x29), ("vmovupd", 1, 0x10, 0x11),
        ("vmovdqa", 1, 0x6F, 0x7F), ("vmovdqu", 2, 0x6F, 0x7F),
    ]:
        F.append(vex(mnem, pp, 0, 0, "M0F", ld, ("Reg",), [op("Xmm", "Reg"), op("XmmM128", "Rm")]))
        F.append(vex(mnem, pp, 0, 0, "M0F", st, ("Reg",), [op("M128", "Rm"), op("Xmm", "Reg")]))
        F.append(vex(mnem, pp, 1, 0, "M0F", ld, ("Reg",), [op("Ymm", "Reg"), op("YmmM256", "Rm")]))
        F.append(vex(mnem, pp, 1, 0, "M0F", st, ("Reg",), [op("M256", "Rm"), op("Ymm", "Reg")]))

    # VEX FP binary 3-op (128 & 256)
    for stem, opc in [
        ("vadd", 0x58), ("vsub", 0x5C), ("vmul", 0x59), ("vdiv", 0x5E),
        ("vmin", 0x5D), ("vmax", 0x5F), ("vand", 0x54), ("vandn", 0x55),
        ("vor", 0x56), ("vxor", 0x57), ("vunpckl", 0x14), ("vunpckh", 0x15),
    ]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(f"{stem}ps", 0, l, 0, "M0F", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))
            F.append(vex(f"{stem}pd", 1, l, 0, "M0F", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))

    for stem, opc in [("vadd", 0x58), ("vsub", 0x5C), ("vmul", 0x59), ("vdiv", 0x5E), ("vmin", 0x5D), ("vmax", 0x5F)]:
        F.append(vex(f"{stem}ss", 2, 0, 0, "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM32", "Rm")]))
        F.append(vex(f"{stem}sd", 3, 0, 0, "M0F", opc, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM64", "Rm")]))

    # VEX FP 2-op (sqrt/rcp/rsqrt/hadd/hsub/addsub)
    for mnem, pp, opc in [
        ("vsqrtps", 0, 0x51), ("vsqrtpd", 1, 0x51),
        ("vrcpps", 0, 0x53), ("vrsqrtps", 0, 0x52),
        ("vmovshdup", 2, 0x16), ("vmovsldup", 2, 0x12),
    ]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, pp, l, 0, "M0F", opc, ("Reg",), [op(vr, "Reg"), op(rm, "Rm")]))

    # VEX AVX/AVX2 integer 3-op (0F and 0F38, 128 & 256)
    vex_int_0f = [
        ("vpaddb", 0xFC), ("vpaddw", 0xFD), ("vpaddd", 0xFE), ("vpaddq", 0xD4),
        ("vpaddsb", 0xEC), ("vpaddsw", 0xED), ("vpaddusb", 0xDC), ("vpaddusw", 0xDD),
        ("vpsubb", 0xF8), ("vpsubw", 0xF9), ("vpsubd", 0xFA), ("vpsubq", 0xFB),
        ("vpsubsb", 0xE8), ("vpsubsw", 0xE9), ("vpsubusb", 0xD8), ("vpsubusw", 0xD9),
        ("vpmullw", 0xD5), ("vpmulhw", 0xE5), ("vpmulhuw", 0xE4), ("vpmuludq", 0xF4),
        ("vpmaddwd", 0xF5), ("vpavgb", 0xE0), ("vpavgw", 0xE3), ("vpsadbw", 0xF6),
        ("vpminub", 0xDA), ("vpmaxub", 0xDE), ("vpminsw", 0xEA), ("vpmaxsw", 0xEE),
        ("vpand", 0xDB), ("vpandn", 0xDF), ("vpor", 0xEB), ("vpxor", 0xEF),
        ("vpcmpeqb", 0x74), ("vpcmpeqw", 0x75), ("vpcmpeqd", 0x76),
        ("vpcmpgtb", 0x64), ("vpcmpgtw", 0x65), ("vpcmpgtd", 0x66),
        ("vpunpcklbw", 0x60), ("vpunpcklwd", 0x61), ("vpunpckldq", 0x62), ("vpunpcklqdq", 0x6C),
        ("vpunpckhbw", 0x68), ("vpunpckhwd", 0x69), ("vpunpckhdq", 0x6A), ("vpunpckhqdq", 0x6D),
        ("vpacksswb", 0x63), ("vpackssdw", 0x6B), ("vpackuswb", 0x67),
    ]
    for mnem, opc in vex_int_0f:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, 1, l, 0, "M0F", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))

    vex_int_0f38 = [
        ("vpshufb", 0x00, 0), ("vphaddw", 0x01, 0), ("vphaddd", 0x02, 0), ("vphaddsw", 0x03, 0),
        ("vpmaddubsw", 0x04, 0), ("vphsubw", 0x05, 0), ("vphsubd", 0x06, 0), ("vphsubsw", 0x07, 0),
        ("vpsignb", 0x08, 0), ("vpsignw", 0x09, 0), ("vpsignd", 0x0A, 0), ("vpmulhrsw", 0x0B, 0),
        ("vpmuldq", 0x28, 0), ("vpcmpeqq", 0x29, 0), ("vpackusdw", 0x2B, 0),
        ("vpcmpgtq", 0x37, 0), ("vpminsb", 0x38, 0), ("vpminsd", 0x39, 0), ("vpminuw", 0x3A, 0),
        ("vpminud", 0x3B, 0), ("vpmaxsb", 0x3C, 0), ("vpmaxsd", 0x3D, 0), ("vpmaxuw", 0x3E, 0),
        ("vpmaxud", 0x3F, 0), ("vpmulld", 0x40, 0),
        # Variable shifts (AVX2)
        ("vpsrlvd", 0x45, 0), ("vpsrlvq", 0x45, 1),
        ("vpsravd", 0x46, 0),
        ("vpsllvd", 0x47, 0), ("vpsllvq", 0x47, 1),
        # VAES (VEX 128 & 256)
        ("vaesenc", 0xDC, 0), ("vaesenclast", 0xDD, 0),
        ("vaesdec", 0xDE, 0), ("vaesdeclast", 0xDF, 0),
        # GFNI VEX (128 & 256)
        ("vgf2p8mulb", 0xCF, 0),
    ]
    for mnem, opc, w in vex_int_0f38:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, 1, l, w, "M0F38", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))

    # AVX2 broadcasts, permutes, 2-op abs/shuf/imm8/vpclmulqdq/vgf2p8affine*
    for mnem, opc in [("vpabsb", 0x1C), ("vpabsw", 0x1D), ("vpabsd", 0x1E)]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, 1, l, 0, "M0F38", opc, ("Reg",), [op(vr, "Reg"), op(rm, "Rm")]))

    for mnem, opc in [
        ("vpbroadcastb", 0x78), ("vpbroadcastw", 0x79),
        ("vpbroadcastd", 0x58), ("vpbroadcastq", 0x59),
        ("vbroadcastss", 0x18),
    ]:
        F.append(vex(mnem, 1, 0, 0, "M0F38", opc, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Rm")]))
        F.append(vex(mnem, 1, 1, 0, "M0F38", opc, ("Reg",), [op("Ymm", "Reg"), op("Xmm", "Rm")]))
    F.append(vex("vbroadcastsd", 1, 1, 0, "M0F38", 0x19, ("Reg",), [op("Ymm", "Reg"), op("Xmm", "Rm")]))

    F.append(vex("vpermd", 1, 1, 0, "M0F38", 0x36, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Vvvv"), op("YmmM256", "Rm")]))
    F.append(vex("vpermps", 1, 1, 0, "M0F38", 0x16, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Vvvv"), op("YmmM256", "Rm")]))
    F.append(vex("vpermq", 1, 1, 1, "M0F3A", 0x00, ("Reg",), [op("Ymm", "Reg"), op("YmmM256", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vpermpd", 1, 1, 1, "M0F3A", 0x01, ("Reg",), [op("Ymm", "Reg"), op("YmmM256", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vperm2f128", 1, 1, 0, "M0F3A", 0x06, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Vvvv"), op("YmmM256", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vperm2i128", 1, 1, 0, "M0F3A", 0x46, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Vvvv"), op("YmmM256", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vinserti128", 1, 1, 0, "M0F3A", 0x38, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Vvvv"), op("XmmM128", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vextracti128", 1, 1, 0, "M0F3A", 0x39, ("Reg",), [op("XmmM128", "Rm"), op("Ymm", "Reg"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vinsertf128", 1, 1, 0, "M0F3A", 0x18, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Vvvv"), op("XmmM128", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vextractf128", 1, 1, 0, "M0F3A", 0x19, ("Reg",), [op("XmmM128", "Rm"), op("Ymm", "Reg"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    # VEX shifts by imm8, shuffles, vpclmulqdq, vgf2p8affine*
    for mnem, opc, ext in [
        ("vpsllw", 0x71, 6), ("vpsrlw", 0x71, 2), ("vpsraw", 0x71, 4),
        ("vpslld", 0x72, 6), ("vpsrld", 0x72, 2), ("vpsrad", 0x72, 4),
        ("vpsllq", 0x73, 6), ("vpsrlq", 0x73, 2), ("vpslldq", 0x73, 7), ("vpsrldq", 0x73, 3),
    ]:
        for l, vr in [(0, "Xmm"), (1, "Ymm")]:
            F.append(vex(mnem, 1, l, 0, "M0F", opc, ("Ext", ext), [op(vr, "Vvvv"), op(vr, "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    for mnem, pp, w, opc in [
        ("vpclmulqdq", 1, 0, 0x44), ("vpalignr", 1, 0, 0x0F),
        ("vpblendw", 1, 0, 0x0E), ("vblendps", 1, 0, 0x0C), ("vblendpd", 1, 0, 0x0D),
        ("vgf2p8affineqb", 1, 1, 0xCE), ("vgf2p8affineinvqb", 1, 1, 0xCF),
    ]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, pp, l, w, "M0F3A", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    for mnem, pp, opc in [("vpshufd", 1, 0x70), ("vpshufhw", 2, 0x70), ("vpshuflw", 3, 0x70)]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, pp, l, 0, "M0F", opc, ("Reg",), [op(vr, "Reg"), op(rm, "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    # VEX variable blends (Is4)
    for mnem, opc in [("vpblendvb", 0x4C), ("vblendvps", 0x4A), ("vblendvpd", 0x4B)]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, 1, l, 0, "M0F3A", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm"), op(vr, "Is4")], disp_imm="Is4"))

    # FMA3 (128/256 packed + scalar)
    fma3 = [
        ("vfmadd132", 0x98, 0x99), ("vfmadd213", 0xA8, 0xA9), ("vfmadd231", 0xB8, 0xB9),
        ("vfmsub132", 0x9A, 0x9B), ("vfmsub213", 0xAA, 0xAB), ("vfmsub231", 0xBA, 0xBB),
        ("vfnmadd132", 0x9C, 0x9D), ("vfnmadd213", 0xAC, 0xAD), ("vfnmadd231", 0xBC, 0xBD),
        ("vfnmsub132", 0x9E, 0x9F), ("vfnmsub213", 0xAE, 0xAF), ("vfnmsub231", 0xBE, 0xBF),
    ]
    for stem, opc_p, opc_s in fma3:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(f"{stem}ps", 1, l, 0, "M0F38", opc_p, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))
            F.append(vex(f"{stem}pd", 1, l, 1, "M0F38", opc_p, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))
        F.append(vex(f"{stem}ss", 1, 0, 0, "M0F38", opc_s, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM32", "Rm")]))
        F.append(vex(f"{stem}sd", 1, 0, 1, "M0F38", opc_s, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM64", "Rm")]))

    for stem, opc in [
        ("vfmaddsub132", 0x96), ("vfmaddsub213", 0xA6), ("vfmaddsub231", 0xB6),
        ("vfmsubadd132", 0x97), ("vfmsubadd213", 0xA7), ("vfmsubadd231", 0xB7),
    ]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(f"{stem}ps", 1, l, 0, "M0F38", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))
            F.append(vex(f"{stem}pd", 1, l, 1, "M0F38", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))

    # F16C
    F.append(vex("vcvtph2ps", 1, 0, 0, "M0F38", 0x13, ("Reg",), [op("Xmm", "Reg"), op("XmmM64", "Rm")]))
    F.append(vex("vcvtph2ps", 1, 1, 0, "M0F38", 0x13, ("Reg",), [op("Ymm", "Reg"), op("XmmM128", "Rm")]))
    F.append(vex("vcvtps2ph", 1, 0, 0, "M0F3A", 0x1D, ("Reg",), [op("XmmM64", "Rm"), op("Xmm", "Reg"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    F.append(vex("vcvtps2ph", 1, 1, 0, "M0F3A", 0x1D, ("Reg",), [op("XmmM128", "Rm"), op("Ymm", "Reg"), op("Imm8", "Imm8")], disp_imm="Imm8"))

    # AVX-VNNI-INT8 (VEX 128 & 256)
    for mnem, pp, opc in [
        ("vpdpbssd", 3, 0x50), ("vpdpbssds", 3, 0x51),
        ("vpdpbsud", 2, 0x50), ("vpdpbsuds", 2, 0x51),
        ("vpdpbuud", 0, 0x50), ("vpdpbuuds", 0, 0x51),
    ]:
        for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
            F.append(vex(mnem, pp, l, 0, "M0F38", opc, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))

    # AVX-NE-CONVERT
    for mnem, pp, opc in [
        ("vcvtneebf162ps", 2, 0xB0), ("vcvtneeph2ps", 1, 0xB0),
        ("vcvtneobf162ps", 3, 0xB0), ("vcvtneoph2ps", 0, 0xB0),
    ]:
        F.append(vex(mnem, pp, 0, 0, "M0F38", opc, ("Reg",), [op("Xmm", "Reg"), op("M128", "Rm")]))
        F.append(vex(mnem, pp, 1, 0, "M0F38", opc, ("Reg",), [op("Ymm", "Reg"), op("M256", "Rm")]))
    for mnem, pp, opc in [("vbcstnebf162ps", 2, 0xB1), ("vbcstnesh2ps", 1, 0xB1)]:
        F.append(vex(mnem, pp, 0, 0, "M0F38", opc, ("Reg",), [op("Xmm", "Reg"), op("M16", "Rm")]))
        F.append(vex(mnem, pp, 1, 0, "M0F38", opc, ("Reg",), [op("Ymm", "Reg"), op("M16", "Rm")]))

    # SHA512 / SM3 / SM4 (VEX 256 / 128)
    F.append(vex("vsha512msg1", 3, 1, 0, "M0F38", 0xCC, ("Reg",), [op("Ymm", "Reg"), op("Xmm", "Rm")]))
    F.append(vex("vsha512msg2", 3, 1, 0, "M0F38", 0xCD, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Rm")]))
    F.append(vex("vsha512rnds2", 3, 1, 0, "M0F38", 0xCB, ("Reg",), [op("Ymm", "Reg"), op("Ymm", "Vvvv"), op("Xmm", "Rm")]))
    F.append(vex("vsm3msg1", 0, 0, 0, "M0F38", 0xDA, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM128", "Rm")]))
    F.append(vex("vsm3msg2", 1, 0, 0, "M0F38", 0xDA, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM128", "Rm")]))
    F.append(vex("vsm3rnds2", 1, 0, 0, "M0F3A", 0xDE, ("Reg",), [op("Xmm", "Reg"), op("Xmm", "Vvvv"), op("XmmM128", "Rm"), op("Imm8", "Imm8")], disp_imm="Imm8"))
    for l, vr, rm in [(0, "Xmm", "XmmM128"), (1, "Ymm", "YmmM256")]:
        F.append(vex("vsm4key4", 2, l, 0, "M0F38", 0xDA, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))
        F.append(vex("vsm4rnds4", 3, l, 0, "M0F38", 0xDA, ("Reg",), [op(vr, "Reg"), op(vr, "Vvvv"), op(rm, "Rm")]))

    return F
