#ifndef TS_ARM64_ENC_H
#define TS_ARM64_ENC_H

#include "ts_common.h"

// ARM64 Condition codes
enum Arm64Cond : uint32_t {
    COND_EQ = 0x0u, // ==
    COND_NE = 0x1u, // !=
    COND_HS = 0x2u, // unsigned >=
    COND_LO = 0x3u, // unsigned <
    COND_HI = 0x8u, // unsigned >
    COND_LS = 0x9u, // unsigned <=
    COND_GE = 0xAu, // signed >=
    COND_LT = 0xBu, // signed <
    COND_GT = 0xCu, // signed >
    COND_LE = 0xDu, // signed <=
    COND_AL = 0xEu,
};

TS_INLINE uint32_t arm64_invert_cond(uint32_t c) {
    return c ^ 1u;
}

// 32-bit MOVZ Wd, #imm16, LSL #(hw*16)
TS_INLINE uint32_t enc_movz_w(uint32_t rd, uint32_t imm16, uint32_t hw = 0u) {
    return 0x52800000u | ((hw & 1u) << 21u) | ((imm16 & 0xFFFFu) << 5u) | (rd & 31u);
}

// 32-bit MOVK Wd, #imm16, LSL #(hw*16)
TS_INLINE uint32_t enc_movk_w(uint32_t rd, uint32_t imm16, uint32_t hw = 1u) {
    return 0x72800000u | ((hw & 1u) << 21u) | ((imm16 & 0xFFFFu) << 5u) | (rd & 31u);
}

// 32-bit MOVN Wd, #imm16, LSL #(hw*16)
TS_INLINE uint32_t enc_movn_w(uint32_t rd, uint32_t imm16, uint32_t hw = 0u) {
    return 0x12800000u | ((hw & 1u) << 21u) | ((imm16 & 0xFFFFu) << 5u) | (rd & 31u);
}

// MOV Wd, Wm (ORR Wd, WZR, Wm)
TS_INLINE uint32_t enc_mov_w(uint32_t rd, uint32_t rm) {
    return 0x2A0003E0u | ((rm & 31u) << 16u) | (rd & 31u);
}

// MOV Xd, Xm (ORR Xd, XZR, Xm)
TS_INLINE uint32_t enc_mov_x(uint32_t rd, uint32_t rm) {
    return 0xAA0003E0u | ((rm & 31u) << 16u) | (rd & 31u);
}

// MOV X29, SP (ADD X29, SP, #0)
TS_INLINE uint32_t enc_mov_fp_sp() {
    return 0x910003FDu;
}

// UXTH Wd, Wn (UBFM Wd, Wn, #0, #15)
TS_INLINE uint32_t enc_uxth_w(uint32_t rd, uint32_t rn) {
    return 0x53003C00u | ((rn & 31u) << 5u) | (rd & 31u);
}

// LSR Wd, Wn, #shift (UBFM Wd, Wn, #shift, #31)
TS_INLINE uint32_t enc_lsr_imm_w(uint32_t rd, uint32_t rn, uint32_t shift) {
    return 0x53007C00u | ((shift & 31u) << 16u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// ADD Wd, Wn, #imm12
TS_INLINE uint32_t enc_add_imm_w(uint32_t rd, uint32_t rn, uint32_t imm12, uint32_t shift12 = 0u) {
    return 0x11000000u | ((shift12 & 1u) << 22u) | ((imm12 & 0xFFFu) << 10u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// SUB Wd, Wn, #imm12
TS_INLINE uint32_t enc_sub_imm_w(uint32_t rd, uint32_t rn, uint32_t imm12, uint32_t shift12 = 0u) {
    return 0x51000000u | ((shift12 & 1u) << 22u) | ((imm12 & 0xFFFu) << 10u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// SUBS Wd, Wn, #imm12 (CMP when rd=31)
TS_INLINE uint32_t enc_subs_imm_w(uint32_t rd, uint32_t rn, uint32_t imm12, uint32_t shift12 = 0u) {
    return 0x71000000u | ((shift12 & 1u) << 22u) | ((imm12 & 0xFFFu) << 10u) | ((rn & 31u) << 5u) | (rd & 31u);
}

TS_INLINE uint32_t enc_cmp_imm_w(uint32_t rn, uint32_t imm12, uint32_t shift12 = 0u) {
    return enc_subs_imm_w(31u, rn, imm12, shift12);
}

// ADD Wd, Wn, Wm
TS_INLINE uint32_t enc_add_reg_w(uint32_t rd, uint32_t rn, uint32_t rm) {
    return 0x0B000000u | ((rm & 31u) << 16u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// SUB Wd, Wn, Wm
TS_INLINE uint32_t enc_sub_reg_w(uint32_t rd, uint32_t rn, uint32_t rm) {
    return 0x4B000000u | ((rm & 31u) << 16u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// CMP Wn, Wm (SUBS WZR, Wn, Wm)
TS_INLINE uint32_t enc_cmp_reg_w(uint32_t rn, uint32_t rm) {
    return 0x6B00001Fu | ((rm & 31u) << 16u) | ((rn & 31u) << 5u);
}

// ADD Xd, Xn, #imm12 (for PAGEOFF12 reloc: imm12=0)
TS_INLINE uint32_t enc_add_imm_x(uint32_t rd, uint32_t rn, uint32_t imm12) {
    return 0x91000000u | ((imm12 & 0xFFFu) << 10u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// ADD Xd, Xn, Xm, LSL #shift (0..63)
TS_INLINE uint32_t enc_add_x_lsl(uint32_t rd, uint32_t rn, uint32_t rm, uint32_t shift) {
    return 0x8B000000u | ((rm & 31u) << 16u) | ((shift & 63u) << 10u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// ADD Xd, Xn, Wm, SXTW (#0)
TS_INLINE uint32_t enc_add_x_sxtw(uint32_t rd, uint32_t rn, uint32_t rm) {
    return 0x8B20C000u | ((rm & 31u) << 16u) | ((rn & 31u) << 5u) | (rd & 31u);
}

// ADRP Xd, #0 (patched by ARM64_RELOC_PAGE21)
TS_INLINE uint32_t enc_adrp(uint32_t rd) {
    return 0x90000000u | (rd & 31u);
}

// ADR Xd, #byte_offset (signed 21-bit byte offset)
TS_INLINE uint32_t enc_adr(uint32_t rd, int32_t byte_off) {
    uint32_t u = uint32_t(byte_off);
    uint32_t immlo = u & 3u;
    uint32_t immhi = (u >> 2u) & 0x7FFFFu;
    return 0x10000000u | (immlo << 29u) | (immhi << 5u) | (rd & 31u);
}

// CSET Wd, cond (CSINC Wd, WZR, WZR, invert(cond))
TS_INLINE uint32_t enc_cset_w(uint32_t rd, uint32_t cond) {
    return 0x1A9F07E0u | ((arm64_invert_cond(cond) & 15u) << 12u) | (rd & 31u);
}

// LDR Wt, [Xn, #uimm_bytes] (uimm must be multiple of 4)
TS_INLINE uint32_t enc_ldr_uoff_w(uint32_t rt, uint32_t rn, uint32_t byte_off) {
    return 0xB9400000u | (((byte_off >> 2u) & 0xFFFu) << 10u) | ((rn & 31u) << 5u) | (rt & 31u);
}

// LDR Xt, [Xn, #uimm_bytes] (uimm must be multiple of 8)
TS_INLINE uint32_t enc_ldr_uoff_x(uint32_t rt, uint32_t rn, uint32_t byte_off) {
    return 0xF9400000u | (((byte_off >> 3u) & 0xFFFu) << 10u) | ((rn & 31u) << 5u) | (rt & 31u);
}

// STRH Wt, [Xn, #uimm_bytes] (uimm must be multiple of 2)
TS_INLINE uint32_t enc_strh_uoff_w(uint32_t rt, uint32_t rn, uint32_t byte_off) {
    return 0x79000000u | (((byte_off >> 1u) & 0xFFFu) << 10u) | ((rn & 31u) << 5u) | (rt & 31u);
}

// LDR Wt, [Xn, Xm, LSL #2]
TS_INLINE uint32_t enc_ldr_reg_lsl2_w(uint32_t rt, uint32_t rn, uint32_t rm) {
    return 0xB8607800u | ((rm & 31u) << 16u) | ((rn & 31u) << 5u) | (rt & 31u);
}

// LDP Wt1, Wt2, [Xn, #soff_bytes] (signed offset, multiple of 4)
TS_INLINE uint32_t enc_ldp_off_w(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t byte_off) {
    uint32_t imm7 = (uint32_t(byte_off >> 2) & 0x7Fu);
    return 0x29400000u | (imm7 << 15u) | ((rt2 & 31u) << 10u) | ((rn & 31u) << 5u) | (rt1 & 31u);
}

// STP Xt1, Xt2, [Xn, #soff_bytes]! (pre-index, multiple of 8)
TS_INLINE uint32_t enc_stp_pre_x(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t byte_off) {
    uint32_t imm7 = (uint32_t(byte_off >> 3) & 0x7Fu);
    return 0xA9800000u | (imm7 << 15u) | ((rt2 & 31u) << 10u) | ((rn & 31u) << 5u) | (rt1 & 31u);
}

// STP Xt1, Xt2, [Xn, #soff_bytes] (signed offset, multiple of 8)
TS_INLINE uint32_t enc_stp_off_x(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t byte_off) {
    uint32_t imm7 = (uint32_t(byte_off >> 3) & 0x7Fu);
    return 0xA9000000u | (imm7 << 15u) | ((rt2 & 31u) << 10u) | ((rn & 31u) << 5u) | (rt1 & 31u);
}

// LDP Xt1, Xt2, [Xn, #soff_bytes] (signed offset, multiple of 8)
TS_INLINE uint32_t enc_ldp_off_x(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t byte_off) {
    uint32_t imm7 = (uint32_t(byte_off >> 3) & 0x7Fu);
    return 0xA9400000u | (imm7 << 15u) | ((rt2 & 31u) << 10u) | ((rn & 31u) << 5u) | (rt1 & 31u);
}

// LDP Xt1, Xt2, [Xn], #soff_bytes (post-index, multiple of 8)
TS_INLINE uint32_t enc_ldp_post_x(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t byte_off) {
    uint32_t imm7 = (uint32_t(byte_off >> 3) & 0x7Fu);
    return 0xA8C00000u | (imm7 << 15u) | ((rt2 & 31u) << 10u) | ((rn & 31u) << 5u) | (rt1 & 31u);
}

// B #word_offset (signed 26-bit word offset)
TS_INLINE uint32_t enc_b(int32_t word_off) {
    return 0x14000000u | (uint32_t(word_off) & 0x03FFFFFFu);
}

// BL #word_offset (signed 26-bit word offset)
TS_INLINE uint32_t enc_bl(int32_t word_off) {
    return 0x94000000u | (uint32_t(word_off) & 0x03FFFFFFu);
}

// B.cond #word_offset (signed 19-bit word offset)
TS_INLINE uint32_t enc_b_cond(uint32_t cond, int32_t word_off) {
    return 0x54000000u | ((uint32_t(word_off) & 0x7FFFFu) << 5u) | (cond & 15u);
}

// CBZ Wt, #word_offset (signed 19-bit word offset)
TS_INLINE uint32_t enc_cbz_w(uint32_t rt, int32_t word_off) {
    return 0x34000000u | ((uint32_t(word_off) & 0x7FFFFu) << 5u) | (rt & 31u);
}

// CBNZ Wt, #word_offset (signed 19-bit word offset)
TS_INLINE uint32_t enc_cbnz_w(uint32_t rt, int32_t word_off) {
    return 0x35000000u | ((uint32_t(word_off) & 0x7FFFFu) << 5u) | (rt & 31u);
}

// TBZ Wt, #bit, #word_offset (signed 14-bit word offset)
TS_INLINE uint32_t enc_tbz_w(uint32_t rt, uint32_t bit, int32_t word_off) {
    return 0x36000000u | ((bit & 31u) << 19u) | ((uint32_t(word_off) & 0x3FFFu) << 5u) | (rt & 31u);
}

// TBNZ Wt, #bit, #word_offset (signed 14-bit word offset)
TS_INLINE uint32_t enc_tbnz_w(uint32_t rt, uint32_t bit, int32_t word_off) {
    return 0x37000000u | ((bit & 31u) << 19u) | ((uint32_t(word_off) & 0x3FFFu) << 5u) | (rt & 31u);
}

// BR Xn
TS_INLINE uint32_t enc_br(uint32_t rn) {
    return 0xD61F0000u | ((rn & 31u) << 5u);
}

// BLR Xn
TS_INLINE uint32_t enc_blr(uint32_t rn) {
    return 0xD63F0000u | ((rn & 31u) << 5u);
}

// RET (X30)
TS_INLINE uint32_t enc_ret() {
    return 0xD65F03C0u;
}

#endif // TS_ARM64_ENC_H
