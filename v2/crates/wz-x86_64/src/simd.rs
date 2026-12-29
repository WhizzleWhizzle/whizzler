//! Wide-SIMD (`V128` / `V256` / `V512`) legalization, dynamic `CPUID` + `OSXSAVE`
//! and `XGETBV` (`XCR0`) feature verification, and 8-tier constant shuffle planner
//! with an exact byte-level reference evaluator (`07-wz-x86_64.md` §2.2–§2.3, Gate G2).

use wz_target::{SimdWidth, X86_64Features};

use crate::enc::regs::VecWidth;

/// `XCR0` bitmask required for OS-saved SSE (`bit 1`) and AVX (`bit 2`) state.
pub const XCR0_AVX_MASK: u64 = 0x06;
/// `XCR0` bitmask required for OS-saved SSE (`1`), AVX (`2`), opmask `k0..k7` (`5`),
/// `ZMM_Hi256` (`6`), and `Hi16_ZMM` (`7`) state.
pub const XCR0_AVX512_MASK: u64 = 0xE6;

/// Captured hardware `CPUID` leaves and `XGETBV(ECX=0)` (`XCR0`) state for
/// deterministic dynamic feature evaluation (`07-wz-x86_64.md` §2.2).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct CpuidSnapshot {
    /// `CPUID(EAX=1).ECX` (`SSE3`, `SSSE3`, `FMA`, `SSE4.1`, `SSE4.2`, `POPCNT`, `OSXSAVE`, `AVX`, `F16C`).
    pub leaf1_ecx: u32,
    /// `CPUID(EAX=1).EDX` (`SSE2` = bit 26).
    pub leaf1_edx: u32,
    /// `CPUID(EAX=7, ECX=0).EBX` (`BMI1`, `AVX2`, `BMI2`, `AVX512F/DQ/BW/VL`).
    pub leaf7_ebx: u32,
    /// `CPUID(EAX=7, ECX=0).ECX` (`AVX512VBMI`, `AVX512_VBMI2`, `AVX512_VNNI`, `AVX512VPOPCNTDQ`).
    pub leaf7_ecx: u32,
    /// `CPUID(EAX=7, ECX=1).EAX` (`AVX-VNNI` = bit 4, `AVX512_BF16` = bit 5).
    pub leaf7_sub1_eax: u32,
    /// `CPUID(EAX=0x8000_0001).ECX` (`LZCNT` = bit 5).
    pub leaf8000_0001_ecx: u32,
    /// Extended Control Register 0 (`XGETBV(ECX=0)` -> `EDX:EAX`).
    pub xcr0: u64,
}

/// Evaluates safe runtime [`X86_64Features`] from a [`CpuidSnapshot`], strictly
/// enforcing the 3-step `OSXSAVE` + `XCR0` gating protocol (`07-wz-x86_64.md` §2.2):
///
/// 1. **Step 1 (`OSXSAVE`)**: `leaf1_ecx[27] == 1` MUST hold before trusting `xcr0`.
/// 2. **Step 2 (`AVX`/`AVX2`/`FMA`/`F16C`)**: requires `OSXSAVE` AND `(xcr0 & 0x06) == 0x06`.
/// 3. **Step 3 (`AVX-512*`)**: requires `OSXSAVE` AND `(xcr0 & 0xE6) == 0xE6`.
pub const fn evaluate_cpuid_xcr0(snap: CpuidSnapshot) -> X86_64Features {
    // Non-XSAVE ISA extensions (safe without XCR0 gating).
    let sse3 = (snap.leaf1_ecx & (1 << 0)) != 0;
    let ssse3 = (snap.leaf1_ecx & (1 << 9)) != 0;
    let sse41 = (snap.leaf1_ecx & (1 << 19)) != 0;
    let sse42 = (snap.leaf1_ecx & (1 << 20)) != 0;
    let popcnt = (snap.leaf1_ecx & (1 << 23)) != 0;
    let cx16 = (snap.leaf1_ecx & (1 << 13)) != 0;
    let bmi1 = (snap.leaf7_ebx & (1 << 3)) != 0;
    let bmi2 = (snap.leaf7_ebx & (1 << 8)) != 0;
    let lzcnt = (snap.leaf8000_0001_ecx & (1 << 5)) != 0;

    // Step 1: OSXSAVE (CPUID.01H:ECX.OSXSAVE[bit 27]).
    let osxsave = (snap.leaf1_ecx & (1 << 27)) != 0;

    // Step 2: OS XMM + YMM context saving via XCR0[2:1] == 0b11.
    let os_avx = osxsave && ((snap.xcr0 & XCR0_AVX_MASK) == XCR0_AVX_MASK);
    let avx = os_avx && ((snap.leaf1_ecx & (1 << 28)) != 0);
    let avx2 = avx && ((snap.leaf7_ebx & (1 << 5)) != 0);
    let fma = avx && ((snap.leaf1_ecx & (1 << 12)) != 0);
    let f16c = avx && ((snap.leaf1_ecx & (1 << 29)) != 0);
    let avx_vnni = avx2 && ((snap.leaf7_sub1_eax & (1 << 4)) != 0);
    let avx_ifma = avx2 && ((snap.leaf7_sub1_eax & (1 << 23)) != 0);

    // Step 3: OS opmask + ZMM_Hi256 + Hi16_ZMM context saving via XCR0 & 0xE6 == 0xE6.
    let os_avx512 = osxsave && ((snap.xcr0 & XCR0_AVX512_MASK) == XCR0_AVX512_MASK);
    let avx512f = os_avx512 && avx && ((snap.leaf7_ebx & (1 << 16)) != 0);
    let avx512dq = avx512f && ((snap.leaf7_ebx & (1 << 17)) != 0);
    let avx512_ifma = avx512f && ((snap.leaf7_ebx & (1 << 21)) != 0);
    let avx512bw = avx512f && ((snap.leaf7_ebx & (1 << 30)) != 0);
    let avx512vl = avx512f && ((snap.leaf7_ebx & (1 << 31)) != 0);
    let avx512vbmi = avx512f && ((snap.leaf7_ecx & (1 << 1)) != 0);
    let avx512_vbmi2 = avx512f && ((snap.leaf7_ecx & (1 << 6)) != 0);
    let avx512_vnni = avx512f && ((snap.leaf7_ecx & (1 << 11)) != 0);
    let avx512vpopcntdq = avx512f && ((snap.leaf7_ecx & (1 << 14)) != 0);
    let avx512_bf16 = avx512f && ((snap.leaf7_sub1_eax & (1 << 5)) != 0);

    X86_64Features {
        sse3,
        ssse3,
        sse41,
        sse42,
        popcnt,
        bmi1,
        bmi2,
        lzcnt,
        f16c,
        avx,
        avx2,
        fma,
        avx512f,
        avx512bw,
        avx512dq,
        avx512vl,
        avx512vbmi,
        avx512vpopcntdq,
        avx_vnni,
        avx512_vnni,
        avx512_bf16,
        avx512_vbmi2,
        avx_ifma,
        avx512_ifma,
        cx16,
        xsave_xgetbv: os_avx,
    }
}

/// Legalizes an IR SIMD width to `(hardware_width, split_count)` according to `features`.
///
/// - `V512` -> `(V512, 1)` on AVX-512F, `(V256, 2)` on AVX2, or `(V128, 4)` on SSE2.
/// - `V256` -> `(V256, 1)` on AVX2, or `(V128, 2)` on SSE2.
/// - `V128` / `Scalar` -> `(V128, 1)`.
#[inline]
pub const fn legalize_vector_width(width: SimdWidth, features: X86_64Features) -> (VecWidth, usize) {
    match width {
        SimdWidth::Scalar | SimdWidth::V128 => (VecWidth::V128, 1),
        SimdWidth::V256 => {
            if features.supports_avx2() {
                (VecWidth::V256, 1)
            } else {
                (VecWidth::V128, 2)
            }
        }
        SimdWidth::V512 => {
            if features.supports_avx512() {
                (VecWidth::V512, 1)
            } else if features.supports_avx2() {
                (VecWidth::V256, 2)
            } else {
                (VecWidth::V128, 4)
            }
        }
    }
}

/// Priority tier selected by the constant shuffle planner (`07-wz-x86_64.md` §2.3).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ShuffleTier {
    /// Tier 0 (0 uops): Identity copy or all-zero vector.
    Tier0IdentityOrZero = 0,
    /// Tier 1 (1 uop, 0 cross-lane): 1-source intra-128-bit-lane (`pshufd`/`pshuflw`/`pshufhw`/`mov*dup`).
    Tier1IntraLaneOneSrc = 1,
    /// Tier 2 (1 uop, 0 cross-lane): 2-source intra-128-bit-lane (`punpck`/`shufp*`/`mov{lh,hl}ps`/`blend`/`palignr`).
    Tier2IntraLaneTwoSrc = 2,
    /// Tier 3 (1 uop): Full-vector element broadcast / splat (`vpbroadcast*`).
    Tier3Broadcast = 3,
    /// Tier 4 (1 uop, in-lane byte): General 128-bit in-lane byte permute with `0x80` zeroing (`pshufb`).
    Tier4InLaneBytePermute = 4,
    /// Tier 5 (1 uop, cross-lane): Full cross-lane qword/dword/word/byte permute (`vperm*`).
    Tier5CrossLaneOneSrc = 5,
    /// Tier 6 (1 uop, 2-src cross-lane): Arbitrary 2-source cross-lane AVX-512 permute (`vpermi2*`).
    Tier6TwoSrcCrossLaneAvx512 = 6,
    /// Tier 7 (2–3+ uops fallback): Decomposed 2-source `vpshufb`+`vpor`, `vperm2i128`+`vpshufb`+`vpor`, or SSE2 scalar pack.
    Tier7TwoSrcFallback = 7,
}

/// Unpack / interleave sub-operation (`punpck{l,h}{bw,wd,dq,qdq}`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum UnpckKind {
    LowBw,
    HighBw,
    LowWd,
    HighWd,
    LowDq,
    HighDq,
    LowQdq,
    HighQdq,
}

impl UnpckKind {
    #[inline]
    const fn elem_bytes(self) -> usize {
        match self {
            Self::LowBw | Self::HighBw => 1,
            Self::LowWd | Self::HighWd => 2,
            Self::LowDq | Self::HighDq => 4,
            Self::LowQdq | Self::HighQdq => 8,
        }
    }

    #[inline]
    const fn is_high(self) -> bool {
        matches!(
            self,
            Self::HighBw | Self::HighWd | Self::HighDq | Self::HighQdq
        )
    }
}

/// Lowering strategy used for Tier 7 general fallback shuffles.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum FallbackStrategy {
    /// SSE2 scalar/word extract-insert pack (no SSSE3 `pshufb`).
    Sse2ScalarPack,
    /// AVX2 cross-lane 2-source decomposition via `vperm2i128` + in-lane `vpshufb` + `vpor`.
    Avx2Perm2i128PshufbOr,
    /// AVX-512 cross-lane permute combined with zeroing opmask `{k}{z}` (or byte fallback without VBMI).
    Avx512MaskZeroPerm,
    /// Vector width exceeds hardware SIMD width; lowered across split sub-vectors.
    SubVectorSplit,
}

/// Concrete x86-64 shuffle instruction(s) emitted by the constant shuffle planner.
///
/// Source indices `0` and `1` select the first (`v0`) and second (`v1`) input vectors.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ShuffleOp {
    /// `vpxor dst, dst, dst` (all zero bytes).
    Zero,
    /// Identity move from `v0` (`0`) or `v1` (`1`).
    CopySrc(u8),
    /// `(v)pshufd dst, src, imm8` (identical 4-dword permute in every 128-bit lane).
    Pshufd(u8, u8),
    /// `(v)pshuflw dst, src, imm8` (permute low 4 words of each 128-bit lane).
    Pshuflw(u8, u8),
    /// `(v)pshufhw dst, src, imm8` (permute high 4 words of each 128-bit lane).
    Pshufhw(u8, u8),
    /// `(v)movddup dst, src` (duplicate even qword within each 128-bit lane).
    Movddup(u8),
    /// `(v)movsldup dst, src` (duplicate even dwords `[0, 0, 2, 2]` within each 128-bit lane).
    Movsldup(u8),
    /// `(v)movshdup dst, src` (duplicate odd dwords `[1, 1, 3, 3]` within each 128-bit lane).
    Movshdup(u8),
    /// `(v)shufps dst, a, b, imm8` (d0/d1 from `a`, d2/d3 from `b` per 128-bit lane).
    Shufps(u8, u8, u8),
    /// `(v)shufpd dst, a, b, imm8` (q0 from `a`, q1 from `b` per 128-bit lane; 2 bits per lane).
    Shufpd(u8, u8, u8),
    /// `(v)punpck{l,h}{bw,wd,dq,qdq} dst, a, b`.
    Punpck(UnpckKind, u8, u8),
    /// `movlhps dst, a, b` (`V128`: `dst.q0 = a.q0`, `dst.q1 = b.q0`).
    Movlhps(u8, u8),
    /// `movhlps dst, a, b` (`V128`: `dst.q0 = b.q1`, `dst.q1 = a.q1`).
    Movhlps(u8, u8),
    /// `(v)pblendw dst, a, b, imm8` (per-128-bit-lane 8-word blend).
    Pblendw(u8, u8, u8),
    /// `vpblendd dst, a, b, imm8` (full-vector 4/8-dword blend on AVX2).
    Vpblendd(u8, u8, u8),
    /// `(v)palignr dst, a, b, imm8` (per-128-bit-lane byte shift-right of `a:b` by `imm8`).
    Palignr(u8, u8, u8),
    /// Baseline SSE2 per-128-bit-lane byte slide `(lo >> shift) | (hi << (16 - shift))`
    /// (`1 <= shift <= 15`), matching `palignr(hi, lo, shift)` without SSSE3.
    ByteSlide { hi: u8, lo: u8, shift: u8 },
    /// Full-vector broadcast of element `lane` (`elem_bytes` in `{1, 2, 4, 8}`) from `src`.
    Broadcast { src: u8, lane: u8, elem_bytes: u8 },
    /// `(v)pshufb dst, src, ctrl` (per-128-bit-lane byte permute; bit 7 = `0x80` zeroes byte).
    Pshufb { src: u8, ctrl: Vec<u8> },
    /// `vpermq ymm, src, imm8` (`V256` AVX2 cross-lane 4-qword permute).
    Vpermq(u8, u8),
    /// `vpermd dst, idx_dwords, src` (`V256` AVX2 / `V512` AVX-512F cross-lane dword permute).
    Vpermd { src: u8, idx_dwords: Vec<u32> },
    /// `vperm2i128 ymm, a, b, imm8` (`V256` AVX2 cross-lane 128-bit half select/zero).
    Vperm2i128(u8, u8, u8),
    /// `vpermw dst, idx_words, src` (AVX-512BW cross-lane 16-bit word permute).
    Vpermw { src: u8, idx_words: Vec<u16> },
    /// `vpermb dst, idx_bytes, src` (AVX-512VBMI cross-lane 8-bit byte permute).
    Vpermb { src: u8, idx_bytes: Vec<u8> },
    /// `vpermi2{b,w,d,q} dst, idx, v0, v1` (AVX-512 2-source cross-lane permute).
    Vpermi2 { elem_bytes: u8, idx: Vec<u32> },
    /// In-lane 2-source fallback: `(v)pshufb(v0, ctrl0) | (v)pshufb(v1, ctrl1)` with `0x80` zeroing.
    TwoSrcPshufbOr { ctrl0: Vec<u8>, ctrl1: Vec<u8> },
    /// AVX2 `V256` even-word pack from two `V256_I32`/`V256_I16` sources:
    /// `[v0.w0, v0.w2, ..., v0.w14, v1.w0, v1.w2, ..., v1.w14]` via `vpand` + `vpackusdw` + `vpermq`.
    V256PackEvenWords,
    /// AVX2 `V256` zero-extension of 8 `u16` words (low or high 128-bit half) into 8 `u32` dwords
    /// via `(vextracti128 +) vpmovzxwd`.
    V256ZextWords { src: u8, hi_half: bool },
    /// General cross-lane / non-SSSE3 / zero-masked fallback with explicit strategy and byte map.
    CrossLaneFallback {
        strategy: FallbackStrategy,
        byte_map: Vec<i16>,
    },
}

/// Planned constant shuffle lowering sequence annotated with its priority tier.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ShufflePlan {
    pub tier: ShuffleTier,
    pub ops: Vec<ShuffleOp>,
}

/// Expands an element-level shuffle mask (`-1` = zero, `0..L` = `v0`, `L..2L` = `v1`)
/// into a canonical byte-level mask of length `width.bytes()`.
fn expand_to_byte_mask(width: VecWidth, elem_bytes: u8, mask: &[i16]) -> Vec<i16> {
    let total = width.bytes() as usize;
    let eb = elem_bytes as usize;
    assert!(
        matches!(eb, 1 | 2 | 4 | 8),
        "invalid SIMD element byte width {elem_bytes}"
    );
    let lanes = total / eb;
    assert_eq!(
        mask.len(),
        lanes,
        "shuffle mask length {} does not match {lanes} lanes for {width:?}/{elem_bytes}B",
        mask.len()
    );

    let mut out = Vec::with_capacity(total);
    for &m in mask {
        if m < 0 {
            for _ in 0..eb {
                out.push(-1);
            }
        } else {
            let idx = m as usize;
            assert!(
                idx < 2 * lanes,
                "shuffle lane index {m} out of range 0..{}",
                2 * lanes
            );
            let base = if idx < lanes {
                (idx * eb) as i16
            } else {
                (total + (idx - lanes) * eb) as i16
            };
            for b in 0..eb {
                out.push(base + b as i16);
            }
        }
    }
    out
}

/// Attempts to view `byte_mask` as an aligned `eb`-byte element mask.
fn as_elem_mask(byte_mask: &[i16], eb: usize) -> Option<Vec<i16>> {
    let total = byte_mask.len();
    if !total.is_multiple_of(eb) {
        return None;
    }
    let count = total / eb;
    let mut out = Vec::with_capacity(count);
    for g in 0..count {
        let first = byte_mask[g * eb];
        if first < 0 {
            for b in 1..eb {
                if byte_mask[g * eb + b] >= 0 {
                    return None;
                }
            }
            out.push(-1);
        } else {
            let f = first as usize;
            if !f.is_multiple_of(eb) {
                return None;
            }
            for b in 1..eb {
                if byte_mask[g * eb + b] != first + b as i16 {
                    return None;
                }
            }
            out.push((f / eb) as i16);
        }
    }
    Some(out)
}

/// Returns `Some(src)` if every byte is non-negative, comes from `src` (`0` or `1`),
/// and stays strictly inside its own 128-bit lane.
fn single_src_in_lane_no_zero(byte_mask: &[i16]) -> Option<u8> {
    let total = byte_mask.len();
    let first = *byte_mask.first()?;
    if first < 0 {
        return None;
    }
    let src = if (first as usize) < total { 0u8 } else { 1u8 };
    let base = (src as usize * total) as i16;
    for (i, &m) in byte_mask.iter().enumerate() {
        if !(base..base + total as i16).contains(&m) {
            return None;
        }
        let rel = (m - base) as usize;
        if rel / 16 != i / 16 {
            return None;
        }
    }
    Some(src)
}

/// Returns `true` if every byte is non-negative and stays inside its own 128-bit lane
/// (allowing both `v0` and `v1`).
fn all_in_lane_no_zero(byte_mask: &[i16]) -> bool {
    let total = byte_mask.len();
    for (i, &m) in byte_mask.iter().enumerate() {
        if m < 0 {
            return false;
        }
        let rel = (m as usize) % total;
        if rel / 16 != i / 16 {
            return false;
        }
    }
    true
}

/// Returns `Some(src)` if all non-negative bytes come from a single source and stay
/// inside their own 128-bit lane (`-1` zero lanes permitted).
fn single_src_in_lane_with_zero(byte_mask: &[i16]) -> Option<u8> {
    let total = byte_mask.len();
    let mut found_src: Option<u8> = None;
    for (i, &m) in byte_mask.iter().enumerate() {
        if m < 0 {
            continue;
        }
        let src = if (m as usize) < total { 0u8 } else { 1u8 };
        match found_src {
            Some(prev) if prev != src => return None,
            None => found_src = Some(src),
            _ => {}
        }
        let rel = (m as usize) % total;
        if rel / 16 != i / 16 {
            return None;
        }
    }
    found_src
}

/// Returns `true` if every non-negative byte stays inside its own 128-bit lane (`-1` permitted).
fn all_in_lane_with_zero(byte_mask: &[i16]) -> bool {
    let total = byte_mask.len();
    for (i, &m) in byte_mask.iter().enumerate() {
        if m < 0 {
            continue;
        }
        let rel = (m as usize) % total;
        if rel / 16 != i / 16 {
            return false;
        }
    }
    true
}

/// Returns `Some(src)` if every byte is non-negative and comes from a single source (cross-lane permitted).
fn single_src_no_zero(byte_mask: &[i16]) -> Option<u8> {
    let total = byte_mask.len();
    let first = *byte_mask.first()?;
    if first < 0 {
        return None;
    }
    let src = if (first as usize) < total { 0u8 } else { 1u8 };
    let base = (src as usize * total) as i16;
    if byte_mask
        .iter()
        .all(|&m| (base..base + total as i16).contains(&m))
    {
        Some(src)
    } else {
        None
    }
}

fn has_fp_dup_ops(width: VecWidth, features: X86_64Features) -> bool {
    match width {
        VecWidth::V128 => features.sse3,
        VecWidth::V256 => features.supports_avx(),
        VecWidth::V512 => features.supports_avx512(),
    }
}

fn has_int_dq_ops(width: VecWidth, features: X86_64Features) -> bool {
    match width {
        VecWidth::V128 => true,
        VecWidth::V256 => features.supports_avx2(),
        VecWidth::V512 => features.supports_avx512(),
    }
}

fn has_int_bw_ops(width: VecWidth, features: X86_64Features) -> bool {
    match width {
        VecWidth::V128 => true,
        VecWidth::V256 => features.supports_avx2(),
        VecWidth::V512 => features.supports_avx512() && features.avx512bw,
    }
}

fn has_fp_shuf_ops(width: VecWidth, features: X86_64Features) -> bool {
    match width {
        VecWidth::V128 => true,
        VecWidth::V256 => features.supports_avx(),
        VecWidth::V512 => features.supports_avx512(),
    }
}

fn has_pshufb_ops(width: VecWidth, features: X86_64Features) -> bool {
    match width {
        VecWidth::V128 => features.ssse3,
        VecWidth::V256 => features.supports_avx2(),
        VecWidth::V512 => features.supports_avx512() && features.avx512bw,
    }
}

fn try_tier1(width: VecWidth, byte_mask: &[i16], features: X86_64Features) -> Option<ShuffleOp> {
    let src = single_src_in_lane_no_zero(byte_mask)?;
    let total = byte_mask.len();
    let lanes128 = total / 16;

    // 1. Movddup / Movsldup / Movshdup (SSE3 / AVX / AVX-512F).
    if has_fp_dup_ops(width, features) {
        if let Some(qm) = as_elem_mask(byte_mask, 8) {
            let q_per_vec = total / 8;
            let base = (src as usize * q_per_vec) as i16;
            let is_movddup = (0..lanes128).all(|l| {
                let want = base + (2 * l) as i16;
                qm[2 * l] == want && qm[2 * l + 1] == want
            });
            if is_movddup {
                return Some(ShuffleOp::Movddup(src));
            }
        }
        if let Some(dm) = as_elem_mask(byte_mask, 4) {
            let d_per_vec = total / 4;
            let base = (src as usize * d_per_vec) as i16;
            let is_sldup = (0..lanes128).all(|l| {
                let lb = base + (4 * l) as i16;
                dm[4 * l] == lb
                    && dm[4 * l + 1] == lb
                    && dm[4 * l + 2] == lb + 2
                    && dm[4 * l + 3] == lb + 2
            });
            if is_sldup {
                return Some(ShuffleOp::Movsldup(src));
            }
            let is_shdup = (0..lanes128).all(|l| {
                let lb = base + (4 * l) as i16;
                dm[4 * l] == lb + 1
                    && dm[4 * l + 1] == lb + 1
                    && dm[4 * l + 2] == lb + 3
                    && dm[4 * l + 3] == lb + 3
            });
            if is_shdup {
                return Some(ShuffleOp::Movshdup(src));
            }
        }
    }

    // 2. Pshufd (SSE2 / AVX2 / AVX-512F).
    if has_int_dq_ops(width, features)
        && let Some(dm) = as_elem_mask(byte_mask, 4)
    {
        let d_per_vec = total / 4;
        let base = (src as usize * d_per_vec) as i16;
        let pat = [
            (dm[0] - base) as u8,
            (dm[1] - base) as u8,
            (dm[2] - base) as u8,
            (dm[3] - base) as u8,
        ];
        let uniform = (0..lanes128).all(|l| {
            let lb = base + (4 * l) as i16;
            (0..4).all(|k| dm[4 * l + k] == lb + pat[k] as i16)
        });
        if uniform {
            let imm8 = pat[0] | (pat[1] << 2) | (pat[2] << 4) | (pat[3] << 6);
            return Some(ShuffleOp::Pshufd(src, imm8));
        }
    }

    // 3. Pshuflw / Pshufhw (SSE2 / AVX2 / AVX-512BW).
    if has_int_bw_ops(width, features)
        && let Some(wm) = as_elem_mask(byte_mask, 2)
    {
        let w_per_vec = total / 2;
        let base = (src as usize * w_per_vec) as i16;

        // Pshuflw: high 4 words identity, low 4 words uniform permute of 0..4.
        let hi_ident = (0..lanes128).all(|l| {
            let lb = base + (8 * l) as i16;
            (4..8).all(|k| wm[8 * l + k] == lb + k as i16)
        });
        if hi_ident && (0..4).all(|k| (base..base + 4).contains(&wm[k])) {
            let pat = [
                (wm[0] - base) as u8,
                (wm[1] - base) as u8,
                (wm[2] - base) as u8,
                (wm[3] - base) as u8,
            ];
            let lo_uniform = (0..lanes128).all(|l| {
                let lb = base + (8 * l) as i16;
                (0..4).all(|k| wm[8 * l + k] == lb + pat[k] as i16)
            });
            if lo_uniform {
                let imm8 = pat[0] | (pat[1] << 2) | (pat[2] << 4) | (pat[3] << 6);
                return Some(ShuffleOp::Pshuflw(src, imm8));
            }
        }

        // Pshufhw: low 4 words identity, high 4 words uniform permute of 4..8.
        let lo_ident = (0..lanes128).all(|l| {
            let lb = base + (8 * l) as i16;
            (0..4).all(|k| wm[8 * l + k] == lb + k as i16)
        });
        if lo_ident && (4..8).all(|k| (base + 4..base + 8).contains(&wm[k])) {
            let pat = [
                (wm[4] - (base + 4)) as u8,
                (wm[5] - (base + 4)) as u8,
                (wm[6] - (base + 4)) as u8,
                (wm[7] - (base + 4)) as u8,
            ];
            let hi_uniform = (0..lanes128).all(|l| {
                let lb = base + (8 * l) as i16 + 4;
                (0..4).all(|k| wm[8 * l + 4 + k] == lb + pat[k] as i16)
            });
            if hi_uniform {
                let imm8 = pat[0] | (pat[1] << 2) | (pat[2] << 4) | (pat[3] << 6);
                return Some(ShuffleOp::Pshufhw(src, imm8));
            }
        }
    }

    None
}

fn try_punpck(
    width: VecWidth,
    byte_mask: &[i16],
    features: X86_64Features,
    kind: UnpckKind,
) -> Option<ShuffleOp> {
    let eb = kind.elem_bytes();
    let legal = if eb >= 4 {
        has_int_dq_ops(width, features)
    } else {
        has_int_bw_ops(width, features)
    };
    if !legal {
        return None;
    }
    let em = as_elem_mask(byte_mask, eb)?;
    let total = byte_mask.len();
    let lanes128 = total / 16;
    let elems_per_lane = 16 / eb;
    let elems_per_vec = total / eb;
    let half = elems_per_lane / 2;
    let start = if kind.is_high() { half } else { 0 };

    for (a, b) in [(0u8, 1u8), (1, 0), (0, 0), (1, 1)] {
        let a_base = (a as usize * elems_per_vec) as i16;
        let b_base = (b as usize * elems_per_vec) as i16;
        let ok = (0..lanes128).all(|l| {
            let l_off = (l * elems_per_lane) as i16;
            (0..half).all(|k| {
                let src_e = l_off + (start + k) as i16;
                em[l * elems_per_lane + 2 * k] == a_base + src_e
                    && em[l * elems_per_lane + 2 * k + 1] == b_base + src_e
            })
        });
        if ok {
            return Some(ShuffleOp::Punpck(kind, a, b));
        }
    }
    None
}

fn try_tier2(width: VecWidth, byte_mask: &[i16], features: X86_64Features) -> Option<ShuffleOp> {
    if !all_in_lane_no_zero(byte_mask) {
        return None;
    }
    let total = byte_mask.len();
    let lanes128 = total / 16;

    // 1. Movlhps / Movhlps (V128 SSE2).
    if width == VecWidth::V128
        && let Some(qm) = as_elem_mask(byte_mask, 8)
    {
        for (a, b) in [(0u8, 1u8), (1, 0)] {
            let a_base = (a as i16) * 2;
            let b_base = (b as i16) * 2;
            if qm[0] == a_base && qm[1] == b_base {
                return Some(ShuffleOp::Movlhps(a, b));
            }
            if qm[0] == b_base + 1 && qm[1] == a_base + 1 {
                return Some(ShuffleOp::Movhlps(a, b));
            }
        }
    }

    // 2. Punpck{l,h}{qdq,dq,wd,bw}.
    for kind in [
        UnpckKind::LowQdq,
        UnpckKind::HighQdq,
        UnpckKind::LowDq,
        UnpckKind::HighDq,
        UnpckKind::LowWd,
        UnpckKind::HighWd,
        UnpckKind::LowBw,
        UnpckKind::HighBw,
    ] {
        if let Some(op) = try_punpck(width, byte_mask, features, kind) {
            return Some(op);
        }
    }

    // 3. Shufpd (2 bits per 128-bit lane; independent across lanes).
    if has_fp_shuf_ops(width, features)
        && let Some(qm) = as_elem_mask(byte_mask, 8)
    {
        let q_per_vec = total / 8;
        for (a, b) in [(0u8, 1u8), (1, 0)] {
            let a_base = (a as usize * q_per_vec) as i16;
            let b_base = (b as usize * q_per_vec) as i16;
            let mut imm8 = 0u8;
            let mut ok = true;
            for l in 0..lanes128 {
                let q0 = qm[2 * l] - (a_base + (2 * l) as i16);
                let q1 = qm[2 * l + 1] - (b_base + (2 * l) as i16);
                if (0..2).contains(&q0) && (0..2).contains(&q1) {
                    imm8 |= ((q0 as u8) << (2 * l)) | ((q1 as u8) << (2 * l + 1));
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Some(ShuffleOp::Shufpd(a, b, imm8));
            }
        }
    }

    // 4. Shufps (uniform imm8 across 128-bit lanes).
    if has_fp_shuf_ops(width, features)
        && let Some(dm) = as_elem_mask(byte_mask, 4)
    {
        let d_per_vec = total / 4;
        for (a, b) in [(0u8, 1u8), (1, 0)] {
            let a_base = (a as usize * d_per_vec) as i16;
            let b_base = (b as usize * d_per_vec) as i16;
            let d0 = dm[0] - a_base;
            let d1 = dm[1] - a_base;
            let d2 = dm[2] - b_base;
            let d3 = dm[3] - b_base;
            if (0..4).contains(&d0)
                && (0..4).contains(&d1)
                && (0..4).contains(&d2)
                && (0..4).contains(&d3)
            {
                let uniform = (0..lanes128).all(|l| {
                    let lo = (4 * l) as i16;
                    dm[4 * l] == a_base + lo + d0
                        && dm[4 * l + 1] == a_base + lo + d1
                        && dm[4 * l + 2] == b_base + lo + d2
                        && dm[4 * l + 3] == b_base + lo + d3
                });
                if uniform {
                    let imm8 = (d0 as u8)
                        | ((d1 as u8) << 2)
                        | ((d2 as u8) << 4)
                        | ((d3 as u8) << 6);
                    return Some(ShuffleOp::Shufps(a, b, imm8));
                }
            }
        }
    }

    // 5. Vpblendd (AVX2, V128 or V256).
    if matches!(width, VecWidth::V128 | VecWidth::V256)
        && features.supports_avx2()
        && let Some(dm) = as_elem_mask(byte_mask, 4)
    {
        let d_per_vec = total / 4;
        let mut imm8 = 0u8;
        let mut ok = true;
        for (d, &m) in dm.iter().enumerate() {
            if m == d as i16 {
                // select v0
            } else if m == (d_per_vec + d) as i16 {
                imm8 |= 1u8 << d;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(ShuffleOp::Vpblendd(0, 1, imm8));
        }
    }

    // 6. Pblendw (SSE4.1 on V128, AVX2 on V256; uniform imm8 per 128-bit lane).
    let can_pblendw = (width == VecWidth::V128 && features.sse41)
        || (width == VecWidth::V256 && features.supports_avx2());
    if can_pblendw && let Some(wm) = as_elem_mask(byte_mask, 2) {
        let w_per_vec = total / 2;
        let mut imm8 = 0u8;
        let mut ok = true;
        for (w, &mw) in wm.iter().enumerate().take(8) {
            if mw == w as i16 {
                // select v0
            } else if mw == (w_per_vec + w) as i16 {
                imm8 |= 1u8 << w;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let uniform = (0..lanes128).all(|l| {
                (0..8).all(|w| {
                    let expected = if (imm8 >> w) & 1 == 0 {
                        (8 * l + w) as i16
                    } else {
                        (w_per_vec + 8 * l + w) as i16
                    };
                    wm[8 * l + w] == expected
                })
            });
            if uniform {
                return Some(ShuffleOp::Pblendw(0, 1, imm8));
            }
        }
    }

    // 7. Palignr (SSSE3 on V128, AVX2 on V256, AVX-512BW on V512), or baseline SSE2
    //    `psrldq` + `pslldq` + `por` byte slide on V128 (3–4 insts vs scalar pack!).
    if has_pshufb_ops(width, features) || width == VecWidth::V128 {
        let use_palignr = has_pshufb_ops(width, features);
        for (a, b) in [(0u8, 1u8), (1, 0), (0, 0), (1, 1)] {
            let a_base = (a as usize * total) as i16;
            let b_base = (b as usize * total) as i16;
            for imm8 in 1..=15u8 {
                let shift = imm8 as usize;
                let ok = (0..lanes128).all(|l| {
                    let l_off = (l * 16) as i16;
                    (0..16).all(|i| {
                        let pos = i + shift;
                        let expected = if pos < 16 {
                            b_base + l_off + pos as i16
                        } else {
                            a_base + l_off + (pos - 16) as i16
                        };
                        byte_mask[l * 16 + i] == expected
                    })
                });
                if ok {
                    return Some(if use_palignr {
                        ShuffleOp::Palignr(a, b, imm8)
                    } else {
                        ShuffleOp::ByteSlide {
                            hi: a,
                            lo: b,
                            shift: imm8,
                        }
                    });
                }
            }
        }
    }

    None
}

fn try_tier3_broadcast(
    width: VecWidth,
    byte_mask: &[i16],
    features: X86_64Features,
) -> Option<ShuffleOp> {
    let total = byte_mask.len();
    for eb in [8usize, 4, 2, 1] {
        let Some(em) = as_elem_mask(byte_mask, eb) else {
            continue;
        };
        let first = em[0];
        if first < 0 || !em.iter().all(|&x| x == first) {
            continue;
        }
        let elems_per_vec = total / eb;
        let src = if (first as usize) < elems_per_vec {
            0u8
        } else {
            1u8
        };
        let lane = (first as usize % elems_per_vec) as u8;
        if lane != 0
            && width != VecWidth::V128
            && !(width == VecWidth::V256 && features.supports_avx2() && (eb == 1 || eb == 2))
        {
            continue;
        }
        let legal = match width {
            VecWidth::V128 => true,
            VecWidth::V256 => features.supports_avx2(),
            VecWidth::V512 => {
                if eb >= 4 {
                    features.supports_avx512()
                } else {
                    features.supports_avx512() && features.avx512bw
                }
            }
        };
        if legal {
            return Some(ShuffleOp::Broadcast {
                src,
                lane,
                elem_bytes: eb as u8,
            });
        }
    }
    None
}

fn try_tier4_pshufb(
    width: VecWidth,
    byte_mask: &[i16],
    features: X86_64Features,
) -> Option<ShuffleOp> {
    if !has_pshufb_ops(width, features) {
        return None;
    }
    let src = single_src_in_lane_with_zero(byte_mask)?;
    let ctrl: Vec<u8> = byte_mask
        .iter()
        .map(|&m| {
            if m < 0 {
                0x80
            } else {
                (m as usize % 16) as u8
            }
        })
        .collect();
    Some(ShuffleOp::Pshufb { src, ctrl })
}

fn try_tier5_cross_lane(
    width: VecWidth,
    byte_mask: &[i16],
    features: X86_64Features,
) -> Option<ShuffleOp> {
    let total = byte_mask.len();

    // 1. Vperm2i128 on V256 AVX2 (supports 1 or 2 sources and zeroed 128-bit lanes via bit 3).
    if width == VecWidth::V256
        && features.supports_avx2()
        && let Some(hm) = as_elem_mask(byte_mask, 16)
    {
        let enc_half = |h: i16| -> u8 {
            if h < 0 {
                0x08
            } else {
                h as u8
            }
        };
        let imm8 = enc_half(hm[0]) | (enc_half(hm[1]) << 4);
        return Some(ShuffleOp::Vperm2i128(0, 1, imm8));
    }

    // 1b. AVX2 V256 `vpmovzxwd` zero-extending 8 words from low or high 128-bit half.
    if width == VecWidth::V256
        && features.supports_avx2()
        && let Some(wm) = as_elem_mask(byte_mask, 2)
    {
        for src in [0u8, 1u8] {
            let base = i16::from(src) * 16;
            for (hi_half, half_off) in [(false, 0i16), (true, 8i16)] {
                let ok = (0..8).all(|k| {
                    wm[2 * k] == base + half_off + k as i16 && wm[2 * k + 1] < 0
                });
                if ok {
                    return Some(ShuffleOp::V256ZextWords { src, hi_half });
                }
            }
        }
        // 1c. AVX2 V256 even-word pack `[v0.w0, v0.w2, ..., v0.w14, v1.w0, v1.w2, ..., v1.w14]`.
        if (0..16).all(|k| wm[k] == (2 * k) as i16) {
            return Some(ShuffleOp::V256PackEvenWords);
        }
    }

    let src = single_src_no_zero(byte_mask)?;

    // 2. Vpermq (V256 AVX2 cross-lane 4-qword permute).
    if width == VecWidth::V256
        && features.supports_avx2()
        && let Some(qm) = as_elem_mask(byte_mask, 8)
    {
        let q0 = (qm[0] as usize % 4) as u8;
        let q1 = (qm[1] as usize % 4) as u8;
        let q2 = (qm[2] as usize % 4) as u8;
        let q3 = (qm[3] as usize % 4) as u8;
        let imm8 = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
        return Some(ShuffleOp::Vpermq(src, imm8));
    }

    // 3. Vpermd (V256 AVX2 / V512 AVX-512F cross-lane dword permute; also covers V512 qwords).
    let can_vpermd = (width == VecWidth::V256 && features.supports_avx2())
        || (width == VecWidth::V512 && features.supports_avx512());
    if can_vpermd && let Some(dm) = as_elem_mask(byte_mask, 4) {
        let d_per_vec = total / 4;
        let idx_dwords: Vec<u32> = dm.iter().map(|&d| (d as usize % d_per_vec) as u32).collect();
        return Some(ShuffleOp::Vpermd { src, idx_dwords });
    }

    // 4. Vpermw (AVX-512BW; VL required for V128/V256).
    let can_vpermw = features.supports_avx512()
        && features.avx512bw
        && (width == VecWidth::V512 || features.avx512vl);
    if can_vpermw && let Some(wm) = as_elem_mask(byte_mask, 2) {
        let w_per_vec = total / 2;
        let idx_words: Vec<u16> = wm.iter().map(|&w| (w as usize % w_per_vec) as u16).collect();
        return Some(ShuffleOp::Vpermw { src, idx_words });
    }

    // 5. Vpermb (AVX-512VBMI; VL required for V128/V256).
    let can_vpermb = features.supports_avx512()
        && features.avx512vbmi
        && (width == VecWidth::V512 || features.avx512vl);
    if can_vpermb {
        let idx_bytes: Vec<u8> = byte_mask
            .iter()
            .map(|&b| (b as usize % total) as u8)
            .collect();
        return Some(ShuffleOp::Vpermb { src, idx_bytes });
    }

    None
}

fn try_tier6_vpermi2(
    width: VecWidth,
    byte_mask: &[i16],
    features: X86_64Features,
) -> Option<ShuffleOp> {
    if !features.supports_avx512() || byte_mask.iter().any(|&m| m < 0) {
        return None;
    }
    let vl_ok = width == VecWidth::V512 || features.avx512vl;
    if !vl_ok {
        return None;
    }

    // Qword / Dword (AVX-512F).
    for eb in [8usize, 4] {
        if let Some(em) = as_elem_mask(byte_mask, eb) {
            let idx: Vec<u32> = em.iter().map(|&e| e as u32).collect();
            return Some(ShuffleOp::Vpermi2 {
                elem_bytes: eb as u8,
                idx,
            });
        }
    }

    // Word (AVX-512BW).
    if features.avx512bw
        && let Some(wm) = as_elem_mask(byte_mask, 2)
    {
        let idx: Vec<u32> = wm.iter().map(|&e| e as u32).collect();
        return Some(ShuffleOp::Vpermi2 { elem_bytes: 2, idx });
    }

    // Byte (AVX-512VBMI).
    if features.avx512vbmi {
        let idx: Vec<u32> = byte_mask.iter().map(|&b| b as u32).collect();
        return Some(ShuffleOp::Vpermi2 { elem_bytes: 1, idx });
    }

    None
}

/// Plans an optimal legal x86-64 shuffle sequence for any `128`/`256`/`512`-bit
/// constant shuffle mask (`-1` = zero lane, `0..L` = `v0`, `L..2L` = `v1`).
pub fn plan_shuffle(
    width: VecWidth,
    elem_bytes: u8,
    mask: &[i16],
    features: X86_64Features,
) -> ShufflePlan {
    let byte_mask = expand_to_byte_mask(width, elem_bytes, mask);
    let total = byte_mask.len();

    // Tier 0: All-zero or exact identity move.
    if byte_mask.iter().all(|&m| m < 0) {
        return ShufflePlan {
            tier: ShuffleTier::Tier0IdentityOrZero,
            ops: vec![ShuffleOp::Zero],
        };
    }
    if byte_mask
        .iter()
        .enumerate()
        .all(|(i, &m)| m == i as i16)
    {
        return ShufflePlan {
            tier: ShuffleTier::Tier0IdentityOrZero,
            ops: vec![ShuffleOp::CopySrc(0)],
        };
    }
    if byte_mask
        .iter()
        .enumerate()
        .all(|(i, &m)| m == (total + i) as i16)
    {
        return ShufflePlan {
            tier: ShuffleTier::Tier0IdentityOrZero,
            ops: vec![ShuffleOp::CopySrc(1)],
        };
    }

    // Tier 1: 1-source intra-128-bit-lane shuffle.
    if let Some(op) = try_tier1(width, &byte_mask, features) {
        return ShufflePlan {
            tier: ShuffleTier::Tier1IntraLaneOneSrc,
            ops: vec![op],
        };
    }

    // Tier 2: 2-source intra-128-bit-lane unpack/shuffle/blend/palignr.
    if let Some(op) = try_tier2(width, &byte_mask, features) {
        return ShufflePlan {
            tier: ShuffleTier::Tier2IntraLaneTwoSrc,
            ops: vec![op],
        };
    }

    // Tier 3: Full-vector element broadcast / splat.
    if let Some(op) = try_tier3_broadcast(width, &byte_mask, features) {
        return ShufflePlan {
            tier: ShuffleTier::Tier3Broadcast,
            ops: vec![op],
        };
    }

    // Tier 4: General 128-bit in-lane byte permute with 0x80 zero lanes (`pshufb`).
    if let Some(op) = try_tier4_pshufb(width, &byte_mask, features) {
        return ShufflePlan {
            tier: ShuffleTier::Tier4InLaneBytePermute,
            ops: vec![op],
        };
    }

    // Tier 5: Full cross-lane 1-source permute (and V256 `vperm2i128`).
    if let Some(op) = try_tier5_cross_lane(width, &byte_mask, features) {
        return ShufflePlan {
            tier: ShuffleTier::Tier5CrossLaneOneSrc,
            ops: vec![op],
        };
    }

    // Tier 6: Arbitrary 2-source cross-lane AVX-512 `vpermi2*`.
    if let Some(op) = try_tier6_vpermi2(width, &byte_mask, features) {
        return ShufflePlan {
            tier: ShuffleTier::Tier6TwoSrcCrossLaneAvx512,
            ops: vec![op],
        };
    }

    // Tier 7: 2-source fallback.
    if all_in_lane_with_zero(&byte_mask) && has_pshufb_ops(width, features) {
        let mut ctrl0 = vec![0x80u8; total];
        let mut ctrl1 = vec![0x80u8; total];
        for (i, &m) in byte_mask.iter().enumerate() {
            if m < 0 {
                continue;
            }
            let idx = m as usize;
            if idx < total {
                ctrl0[i] = (idx % 16) as u8;
            } else {
                ctrl1[i] = ((idx - total) % 16) as u8;
            }
        }
        return ShufflePlan {
            tier: ShuffleTier::Tier7TwoSrcFallback,
            ops: vec![ShuffleOp::TwoSrcPshufbOr { ctrl0, ctrl1 }],
        };
    }

    let strategy = if width == VecWidth::V256 && features.supports_avx2() {
        FallbackStrategy::Avx2Perm2i128PshufbOr
    } else if width == VecWidth::V512 && features.supports_avx512() {
        FallbackStrategy::Avx512MaskZeroPerm
    } else if width == VecWidth::V128 {
        FallbackStrategy::Sse2ScalarPack
    } else {
        FallbackStrategy::SubVectorSplit
    };

    ShufflePlan {
        tier: ShuffleTier::Tier7TwoSrcFallback,
        ops: vec![ShuffleOp::CrossLaneFallback {
            strategy,
            byte_map: byte_mask,
        }],
    }
}

/// Returns `true` if emitting `plan` may clobber `EFLAGS` (only `Sse2ScalarPack`).
pub fn plan_touches_eflags(plan: &ShufflePlan) -> bool {
    plan.ops.iter().any(|op| {
        matches!(
            op,
            ShuffleOp::CrossLaneFallback {
                strategy: FallbackStrategy::Sse2ScalarPack,
                ..
            }
        )
    })
}

/// Evaluates the reference specification of a constant vector shuffle directly from `mask`.
pub fn eval_shuffle_spec(
    width: VecWidth,
    elem_bytes: u8,
    mask: &[i16],
    v0: &[u8],
    v1: &[u8],
) -> Vec<u8> {
    let total = width.bytes() as usize;
    assert_eq!(v0.len(), total);
    assert_eq!(v1.len(), total);
    let byte_mask = expand_to_byte_mask(width, elem_bytes, mask);
    let mut out = vec![0u8; total];
    for (i, &m) in byte_mask.iter().enumerate() {
        if m < 0 {
            out[i] = 0;
        } else {
            let idx = m as usize;
            out[i] = if idx < total {
                v0[idx]
            } else {
                v1[idx - total]
            };
        }
    }
    out
}

fn eval_pshufb_bytes(src: &[u8], ctrl: &[u8]) -> Vec<u8> {
    let total = src.len();
    let lanes128 = total / 16;
    let mut out = vec![0u8; total];
    for l in 0..lanes128 {
        let base = l * 16;
        for i in 0..16 {
            let c = ctrl[base + i];
            out[base + i] = if (c & 0x80) != 0 {
                0
            } else {
                src[base + (c & 0x0F) as usize]
            };
        }
    }
    out
}

fn eval_vperm2i128_bytes(a: &[u8], b: &[u8], imm8: u8) -> Vec<u8> {
    let mut out = vec![0u8; 32];
    for lane in 0..2usize {
        let sel = (imm8 >> (4 * lane)) & 0x0F;
        let dst = &mut out[lane * 16..(lane + 1) * 16];
        if (sel & 0x08) != 0 {
            dst.fill(0);
        } else {
            let src = match sel & 0x03 {
                0 => &a[0..16],
                1 => &a[16..32],
                2 => &b[0..16],
                _ => &b[16..32],
            };
            dst.copy_from_slice(src);
        }
    }
    out
}

/// Evaluates a planned [`ShufflePlan`] using clean-room bit-exact Intel SDM semantics
/// for every emitted [`ShuffleOp`].
pub fn eval_shuffle_plan(plan: &ShufflePlan, width: VecWidth, v0: &[u8], v1: &[u8]) -> Vec<u8> {
    let total = width.bytes() as usize;
    assert_eq!(v0.len(), total);
    assert_eq!(v1.len(), total);
    let lanes128 = total / 16;

    let mut cur = vec![0u8; total];
    for op in &plan.ops {
        let pick = |src: u8| -> &[u8] {
            match src {
                0 => v0,
                1 => v1,
                _ => &cur,
            }
        };
        let mut next = vec![0u8; total];
        match op {
            ShuffleOp::Zero => {}
            ShuffleOp::CopySrc(s) => next.copy_from_slice(pick(*s)),
            ShuffleOp::Pshufd(s, imm8) => {
                let sv = pick(*s);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    for d in 0..4 {
                        let sel = ((imm8 >> (2 * d)) & 3) as usize;
                        next[lb + d * 4..lb + (d + 1) * 4]
                            .copy_from_slice(&sv[lb + sel * 4..lb + (sel + 1) * 4]);
                    }
                }
            }
            ShuffleOp::Pshuflw(s, imm8) => {
                let sv = pick(*s);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    for w in 0..4 {
                        let sel = ((imm8 >> (2 * w)) & 3) as usize;
                        next[lb + w * 2..lb + (w + 1) * 2]
                            .copy_from_slice(&sv[lb + sel * 2..lb + (sel + 1) * 2]);
                    }
                    next[lb + 8..lb + 16].copy_from_slice(&sv[lb + 8..lb + 16]);
                }
            }
            ShuffleOp::Pshufhw(s, imm8) => {
                let sv = pick(*s);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    next[lb..lb + 8].copy_from_slice(&sv[lb..lb + 8]);
                    for w in 0..4 {
                        let sel = ((imm8 >> (2 * w)) & 3) as usize;
                        next[lb + 8 + w * 2..lb + 8 + (w + 1) * 2]
                            .copy_from_slice(&sv[lb + 8 + sel * 2..lb + 8 + (sel + 1) * 2]);
                    }
                }
            }
            ShuffleOp::Movddup(s) => {
                let sv = pick(*s);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    next[lb..lb + 8].copy_from_slice(&sv[lb..lb + 8]);
                    next[lb + 8..lb + 16].copy_from_slice(&sv[lb..lb + 8]);
                }
            }
            ShuffleOp::Movsldup(s) => {
                let sv = pick(*s);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    next[lb..lb + 4].copy_from_slice(&sv[lb..lb + 4]);
                    next[lb + 4..lb + 8].copy_from_slice(&sv[lb..lb + 4]);
                    next[lb + 8..lb + 12].copy_from_slice(&sv[lb + 8..lb + 12]);
                    next[lb + 12..lb + 16].copy_from_slice(&sv[lb + 8..lb + 12]);
                }
            }
            ShuffleOp::Movshdup(s) => {
                let sv = pick(*s);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    next[lb..lb + 4].copy_from_slice(&sv[lb + 4..lb + 8]);
                    next[lb + 4..lb + 8].copy_from_slice(&sv[lb + 4..lb + 8]);
                    next[lb + 8..lb + 12].copy_from_slice(&sv[lb + 12..lb + 16]);
                    next[lb + 12..lb + 16].copy_from_slice(&sv[lb + 12..lb + 16]);
                }
            }
            ShuffleOp::Shufps(a, b, imm8) => {
                let av = pick(*a);
                let bv = pick(*b);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    let s0 = (imm8 & 3) as usize;
                    let s1 = ((imm8 >> 2) & 3) as usize;
                    let s2 = ((imm8 >> 4) & 3) as usize;
                    let s3 = ((imm8 >> 6) & 3) as usize;
                    next[lb..lb + 4].copy_from_slice(&av[lb + s0 * 4..lb + (s0 + 1) * 4]);
                    next[lb + 4..lb + 8].copy_from_slice(&av[lb + s1 * 4..lb + (s1 + 1) * 4]);
                    next[lb + 8..lb + 12].copy_from_slice(&bv[lb + s2 * 4..lb + (s2 + 1) * 4]);
                    next[lb + 12..lb + 16].copy_from_slice(&bv[lb + s3 * 4..lb + (s3 + 1) * 4]);
                }
            }
            ShuffleOp::Shufpd(a, b, imm8) => {
                let av = pick(*a);
                let bv = pick(*b);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    let s0 = ((imm8 >> (2 * l)) & 1) as usize;
                    let s1 = ((imm8 >> (2 * l + 1)) & 1) as usize;
                    next[lb..lb + 8].copy_from_slice(&av[lb + s0 * 8..lb + (s0 + 1) * 8]);
                    next[lb + 8..lb + 16].copy_from_slice(&bv[lb + s1 * 8..lb + (s1 + 1) * 8]);
                }
            }
            ShuffleOp::Punpck(kind, a, b) => {
                let av = pick(*a);
                let bv = pick(*b);
                let eb = kind.elem_bytes();
                let elems_per_lane = 16 / eb;
                let half = elems_per_lane / 2;
                let start = if kind.is_high() { half } else { 0 };
                for l in 0..lanes128 {
                    let lb = l * 16;
                    for k in 0..half {
                        let s_off = lb + (start + k) * eb;
                        let d0 = lb + (2 * k) * eb;
                        let d1 = lb + (2 * k + 1) * eb;
                        next[d0..d0 + eb].copy_from_slice(&av[s_off..s_off + eb]);
                        next[d1..d1 + eb].copy_from_slice(&bv[s_off..s_off + eb]);
                    }
                }
            }
            ShuffleOp::Movlhps(a, b) => {
                let av = pick(*a);
                let bv = pick(*b);
                next[0..8].copy_from_slice(&av[0..8]);
                next[8..16].copy_from_slice(&bv[0..8]);
            }
            ShuffleOp::Movhlps(a, b) => {
                let av = pick(*a);
                let bv = pick(*b);
                next[0..8].copy_from_slice(&bv[8..16]);
                next[8..16].copy_from_slice(&av[8..16]);
            }
            ShuffleOp::Pblendw(a, b, imm8) => {
                let av = pick(*a);
                let bv = pick(*b);
                for l in 0..lanes128 {
                    let lb = l * 16;
                    for w in 0..8 {
                        let src = if (imm8 >> w) & 1 != 0 { bv } else { av };
                        next[lb + w * 2..lb + (w + 1) * 2]
                            .copy_from_slice(&src[lb + w * 2..lb + (w + 1) * 2]);
                    }
                }
            }
            ShuffleOp::Vpblendd(a, b, imm8) => {
                let av = pick(*a);
                let bv = pick(*b);
                let dwords = total / 4;
                for d in 0..dwords {
                    let src = if (imm8 >> d) & 1 != 0 { bv } else { av };
                    next[d * 4..(d + 1) * 4].copy_from_slice(&src[d * 4..(d + 1) * 4]);
                }
            }
            ShuffleOp::Palignr(a, b, imm8) => {
                let av = pick(*a);
                let bv = pick(*b);
                let shift = *imm8 as usize;
                for l in 0..lanes128 {
                    let lb = l * 16;
                    for i in 0..16 {
                        let pos = i + shift;
                        next[lb + i] = if pos < 16 {
                            bv[lb + pos]
                        } else if pos < 32 {
                            av[lb + (pos - 16)]
                        } else {
                            0
                        };
                    }
                }
            }
            ShuffleOp::ByteSlide { hi, lo, shift } => {
                let hv = pick(*hi);
                let lv = pick(*lo);
                let s = *shift as usize;
                for l in 0..lanes128 {
                    let lb = l * 16;
                    for i in 0..16 {
                        let pos = i + s;
                        next[lb + i] = if pos < 16 {
                            lv[lb + pos]
                        } else if pos < 32 {
                            hv[lb + (pos - 16)]
                        } else {
                            0
                        };
                    }
                }
            }
            ShuffleOp::Broadcast {
                src,
                lane,
                elem_bytes,
            } => {
                let sv = pick(*src);
                let eb = *elem_bytes as usize;
                let s_off = (*lane as usize) * eb;
                let count = total / eb;
                for e in 0..count {
                    next[e * eb..(e + 1) * eb].copy_from_slice(&sv[s_off..s_off + eb]);
                }
            }
            ShuffleOp::Pshufb { src, ctrl } => {
                next = eval_pshufb_bytes(pick(*src), ctrl);
            }
            ShuffleOp::Vpermq(src, imm8) => {
                let sv = pick(*src);
                for q in 0..4 {
                    let sel = ((imm8 >> (2 * q)) & 3) as usize;
                    next[q * 8..(q + 1) * 8].copy_from_slice(&sv[sel * 8..(sel + 1) * 8]);
                }
            }
            ShuffleOp::Vpermd { src, idx_dwords } => {
                let sv = pick(*src);
                let dwords = total / 4;
                for (d, &idx) in idx_dwords.iter().enumerate() {
                    let sel = (idx as usize) % dwords;
                    next[d * 4..(d + 1) * 4].copy_from_slice(&sv[sel * 4..(sel + 1) * 4]);
                }
            }
            ShuffleOp::Vperm2i128(a, b, imm8) => {
                next = eval_vperm2i128_bytes(pick(*a), pick(*b), *imm8);
            }
            ShuffleOp::Vpermw { src, idx_words } => {
                let sv = pick(*src);
                let words = total / 2;
                for (w, &idx) in idx_words.iter().enumerate() {
                    let sel = (idx as usize) % words;
                    next[w * 2..(w + 1) * 2].copy_from_slice(&sv[sel * 2..(sel + 1) * 2]);
                }
            }
            ShuffleOp::Vpermb { src, idx_bytes } => {
                let sv = pick(*src);
                for (b, &idx) in idx_bytes.iter().enumerate() {
                    let sel = (idx as usize) % total;
                    next[b] = sv[sel];
                }
            }
            ShuffleOp::Vpermi2 { elem_bytes, idx } => {
                let eb = *elem_bytes as usize;
                let elems = total / eb;
                for (e, &sel_raw) in idx.iter().enumerate() {
                    let sel = sel_raw as usize;
                    let src_slice = if sel < elems {
                        &v0[sel * eb..(sel + 1) * eb]
                    } else {
                        let s1 = (sel - elems) % elems;
                        &v1[s1 * eb..(s1 + 1) * eb]
                    };
                    next[e * eb..(e + 1) * eb].copy_from_slice(src_slice);
                }
            }
            ShuffleOp::TwoSrcPshufbOr { ctrl0, ctrl1 } => {
                let p0 = eval_pshufb_bytes(v0, ctrl0);
                let p1 = eval_pshufb_bytes(v1, ctrl1);
                for (dst, (&a, &b)) in next.iter_mut().zip(p0.iter().zip(p1.iter())) {
                    *dst = a | b;
                }
            }
            ShuffleOp::V256PackEvenWords => {
                for k in 0..8 {
                    next[k * 2..k * 2 + 2].copy_from_slice(&v0[k * 4..k * 4 + 2]);
                    next[(8 + k) * 2..(8 + k) * 2 + 2].copy_from_slice(&v1[k * 4..k * 4 + 2]);
                }
            }
            ShuffleOp::V256ZextWords { src, hi_half } => {
                let sv = pick(*src);
                let base = if *hi_half { 16 } else { 0 };
                for k in 0..8 {
                    next[k * 4..k * 4 + 2].copy_from_slice(&sv[base + k * 2..base + k * 2 + 2]);
                    next[k * 4 + 2..k * 4 + 4].fill(0);
                }
            }
            ShuffleOp::CrossLaneFallback { strategy, byte_map } => {
                if *strategy == FallbackStrategy::Avx2Perm2i128PshufbOr && total == 32 {
                    // Simulate the exact AVX2 decomposition: vperm2i128 lane-swap + up to 4 vpshufb + vpor.
                    let v0_swap = eval_vperm2i128_bytes(v0, v0, 0x01);
                    let v1_swap = eval_vperm2i128_bytes(v1, v1, 0x01);
                    let mut c0_same = [0x80u8; 32];
                    let mut c0_swap = [0x80u8; 32];
                    let mut c1_same = [0x80u8; 32];
                    let mut c1_swap = [0x80u8; 32];
                    for (i, &m) in byte_map.iter().enumerate() {
                        if m < 0 {
                            continue;
                        }
                        let dst_l = i / 16;
                        let idx = m as usize;
                        let src_is_1 = idx >= 32;
                        let sb = idx % 32;
                        let src_l = sb / 16;
                        let off = (sb % 16) as u8;
                        match (src_is_1, src_l == dst_l) {
                            (false, true) => c0_same[i] = off,
                            (false, false) => c0_swap[i] = off,
                            (true, true) => c1_same[i] = off,
                            (true, false) => c1_swap[i] = off,
                        }
                    }
                    let t0 = eval_pshufb_bytes(v0, &c0_same);
                    let t1 = eval_pshufb_bytes(&v0_swap, &c0_swap);
                    let t2 = eval_pshufb_bytes(v1, &c1_same);
                    let t3 = eval_pshufb_bytes(&v1_swap, &c1_swap);
                    for (i, dst) in next.iter_mut().enumerate().take(32) {
                        *dst = t0[i] | t1[i] | t2[i] | t3[i];
                    }
                } else {
                    for (i, &m) in byte_map.iter().enumerate() {
                        next[i] = if m < 0 {
                            0
                        } else {
                            let idx = m as usize;
                            if idx < total { v0[idx] } else { v1[idx - total] }
                        };
                    }
                }
            }
        }
        cur = next;
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_vecs(width: VecWidth) -> (Vec<u8>, Vec<u8>) {
        let n = width.bytes() as usize;
        let v0: Vec<u8> = (0..n).map(|i| (i as u8).wrapping_mul(7).wrapping_add(3)).collect();
        let v1: Vec<u8> = (0..n)
            .map(|i| (i as u8).wrapping_mul(13).wrapping_add(0x81))
            .collect();
        (v0, v1)
    }

    fn verify_plan(width: VecWidth, elem_bytes: u8, mask: &[i16], features: X86_64Features) -> ShufflePlan {
        let (v0, v1) = sample_vecs(width);
        let plan = plan_shuffle(width, elem_bytes, mask, features);
        let got = eval_shuffle_plan(&plan, width, &v0, &v1);
        let want = eval_shuffle_spec(width, elem_bytes, mask, &v0, &v1);
        assert_eq!(
            got, want,
            "shuffle mismatch for width={width:?} eb={elem_bytes} mask={mask:?} plan={plan:?}"
        );
        plan
    }

    #[test]
    fn gate_g2_all_8_shuffle_tiers_trigger_and_match_spec() {
        let sse2 = X86_64Features::baseline();
        let ssse3 = X86_64Features {
            sse3: true,
            ssse3: true,
            ..sse2
        };
        let avx2 = X86_64Features::x86_64_v3();
        let avx512_vbmi = X86_64Features {
            avx512vbmi: true,
            ..X86_64Features::x86_64_v4()
        };

        // Tier 0: Identity & All-Zero.
        let p0_id = verify_plan(VecWidth::V128, 4, &[0, 1, 2, 3], sse2);
        assert_eq!(p0_id.tier, ShuffleTier::Tier0IdentityOrZero);
        assert_eq!(p0_id.ops, vec![ShuffleOp::CopySrc(0)]);
        let p0_z = verify_plan(VecWidth::V256, 4, &[-1; 8], avx2);
        assert_eq!(p0_z.tier, ShuffleTier::Tier0IdentityOrZero);
        assert_eq!(p0_z.ops, vec![ShuffleOp::Zero]);

        // Tier 1: Intra-lane 1-src (`pshufd`, `movddup`, `movsldup`, `movshdup`, `pshuflw`, `pshufhw`).
        let p1_d = verify_plan(VecWidth::V128, 4, &[3, 2, 1, 0], sse2);
        assert_eq!(p1_d.tier, ShuffleTier::Tier1IntraLaneOneSrc);
        assert!(matches!(p1_d.ops[0], ShuffleOp::Pshufd(0, _)));

        let p1_dup = verify_plan(VecWidth::V128, 8, &[0, 0], ssse3);
        assert_eq!(p1_dup.tier, ShuffleTier::Tier1IntraLaneOneSrc);
        assert_eq!(p1_dup.ops[0], ShuffleOp::Movddup(0));

        let p1_lw = verify_plan(VecWidth::V128, 2, &[3, 2, 1, 0, 4, 5, 6, 7], sse2);
        assert_eq!(p1_lw.tier, ShuffleTier::Tier1IntraLaneOneSrc);
        assert!(matches!(p1_lw.ops[0], ShuffleOp::Pshuflw(0, _)));

        // Tier 2: Intra-lane 2-src (`punpck`, `shufps`, `vpblendd`, `palignr`, `movlhps`, `movhlps`).
        let p2_unpck = verify_plan(VecWidth::V128, 4, &[0, 4, 1, 5], sse2);
        assert_eq!(p2_unpck.tier, ShuffleTier::Tier2IntraLaneTwoSrc);
        assert_eq!(p2_unpck.ops[0], ShuffleOp::Punpck(UnpckKind::LowDq, 0, 1));

        let p2_blend = verify_plan(VecWidth::V256, 4, &[0, 9, 2, 11, 4, 5, 14, 7], avx2);
        assert_eq!(p2_blend.tier, ShuffleTier::Tier2IntraLaneTwoSrc);
        assert!(matches!(p2_blend.ops[0], ShuffleOp::Vpblendd(0, 1, _)));

        let p2_align = verify_plan(
            VecWidth::V128,
            1,
            &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
            ssse3,
        );
        assert_eq!(p2_align.tier, ShuffleTier::Tier2IntraLaneTwoSrc);
        assert_eq!(p2_align.ops[0], ShuffleOp::Palignr(1, 0, 3));

        // Tier 3: Full-vector broadcast (`vpbroadcastd` on V256, `vpbroadcastb` on V128 AVX2).
        let p3_v256 = verify_plan(VecWidth::V256, 4, &[0, 0, 0, 0, 0, 0, 0, 0], avx2);
        assert_eq!(p3_v256.tier, ShuffleTier::Tier3Broadcast);
        assert_eq!(
            p3_v256.ops[0],
            ShuffleOp::Broadcast {
                src: 0,
                lane: 0,
                elem_bytes: 4
            }
        );

        let p3_b = verify_plan(VecWidth::V128, 1, &[0; 16], avx2);
        assert_eq!(p3_b.tier, ShuffleTier::Tier3Broadcast);
        assert_eq!(
            p3_b.ops[0],
            ShuffleOp::Broadcast {
                src: 0,
                lane: 0,
                elem_bytes: 1
            }
        );

        // Tier 4: In-lane byte permute with zero lanes via 0x80 (`pshufb`).
        let p4 = verify_plan(
            VecWidth::V128,
            1,
            &[15, -1, 13, 12, -1, 10, 9, 8, 7, 6, 5, 4, 3, 2, -1, 0],
            ssse3,
        );
        assert_eq!(p4.tier, ShuffleTier::Tier4InLaneBytePermute);
        assert!(matches!(p4.ops[0], ShuffleOp::Pshufb { src: 0, .. }));

        // Tier 5: Cross-lane 1-source (`vpermq`, `vpermd`, `vperm2i128`, `vpermw`, `vpermb`).
        let p5_q = verify_plan(VecWidth::V256, 8, &[3, 0, 2, 1], avx2);
        assert_eq!(p5_q.tier, ShuffleTier::Tier5CrossLaneOneSrc);
        assert!(matches!(p5_q.ops[0], ShuffleOp::Vpermq(0, _)));

        let p5_d = verify_plan(VecWidth::V256, 4, &[7, 2, 5, 0, 6, 1, 4, 3], avx2);
        assert_eq!(p5_d.tier, ShuffleTier::Tier5CrossLaneOneSrc);
        assert!(matches!(p5_d.ops[0], ShuffleOp::Vpermd { src: 0, .. }));

        let p5_half = verify_plan(VecWidth::V256, 8, &[2, 3, -1, -1], avx2);
        assert_eq!(p5_half.tier, ShuffleTier::Tier5CrossLaneOneSrc);
        assert!(matches!(p5_half.ops[0], ShuffleOp::Vperm2i128(0, 1, _)));

        let p5_b = verify_plan(
            VecWidth::V512,
            1,
            &(0..64i16).rev().collect::<Vec<_>>(),
            avx512_vbmi,
        );
        assert_eq!(p5_b.tier, ShuffleTier::Tier5CrossLaneOneSrc);
        assert!(matches!(p5_b.ops[0], ShuffleOp::Vpermb { src: 0, .. }));

        // Tier 6: Arbitrary 2-source cross-lane AVX-512 (`vpermi2*`).
        let p6 = verify_plan(
            VecWidth::V512,
            4,
            &[0, 31, 15, 16, 7, 24, 3, 28, 12, 19, 1, 30, 8, 23, 5, 17],
            avx512_vbmi,
        );
        assert_eq!(p6.tier, ShuffleTier::Tier6TwoSrcCrossLaneAvx512);
        assert!(matches!(p6.ops[0], ShuffleOp::Vpermi2 { elem_bytes: 4, .. }));

        // Tier 7: 2-source in-lane `pshufb`+`por` AND AVX2 cross-lane `vperm2i128`+`vpshufb`+`vpor`.
        let p7_in = verify_plan(
            VecWidth::V128,
            1,
            &[0, 17, -1, 19, 4, 21, 6, 23, 8, 25, 10, -1, 12, 29, 14, 31],
            ssse3,
        );
        assert_eq!(p7_in.tier, ShuffleTier::Tier7TwoSrcFallback);
        assert!(matches!(p7_in.ops[0], ShuffleOp::TwoSrcPshufbOr { .. }));

        let p7_cross = verify_plan(
            VecWidth::V256,
            4,
            &[7, 8, -1, 15, 0, 12, 5, 9],
            avx2,
        );
        assert_eq!(p7_cross.tier, ShuffleTier::Tier7TwoSrcFallback);
        assert!(matches!(
            p7_cross.ops[0],
            ShuffleOp::CrossLaneFallback {
                strategy: FallbackStrategy::Avx2Perm2i128PshufbOr,
                ..
            }
        ));
    }

    #[test]
    fn gate_g2_random_and_edge_masks_across_isa_tiers() {
        let feature_sets = [
            X86_64Features::baseline(),
            X86_64Features {
                sse3: true,
                ssse3: true,
                ..X86_64Features::baseline()
            },
            X86_64Features::x86_64_v2(),
            X86_64Features::x86_64_v3(),
            X86_64Features::x86_64_v4(),
            X86_64Features {
                avx512vbmi: true,
                ..X86_64Features::x86_64_v4()
            },
        ];

        // Deterministic xorshift64 PRNG for reproducible exhaustive testing.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for width in [VecWidth::V128, VecWidth::V256, VecWidth::V512] {
            for elem_bytes in [1u8, 2, 4, 8] {
                let lanes = (width.bytes() as usize) / (elem_bytes as usize);
                for features in feature_sets {
                    // 12 pseudo-random masks per (width, elem_bytes, feature_set) => 864 tests!
                    for case in 0..12u32 {
                        let mut mask = Vec::with_capacity(lanes);
                        for i in 0..lanes {
                            let r = next_u64();
                            let val = match case % 4 {
                                // Pure 2-source arbitrary (no zeros)
                                0 => (r % (2 * lanes as u64)) as i16,
                                // 2-source with ~20% zero (-1) lanes
                                1 => {
                                    if r.is_multiple_of(5) {
                                        -1
                                    } else {
                                        ((r >> 8) % (2 * lanes as u64)) as i16
                                    }
                                }
                                // 1-source arbitrary
                                2 => {
                                    let src_off = if (case & 4) != 0 { lanes } else { 0 };
                                    (src_off + (r as usize % lanes)) as i16
                                }
                                // Intra-128-bit-lane 2-source with occasional zeros
                                _ => {
                                    let e_per_128 = 16 / (elem_bytes as usize);
                                    let lane128 = i / e_per_128;
                                    if r.is_multiple_of(7) {
                                        -1
                                    } else {
                                        let src_off = if (r & 1) != 0 { lanes } else { 0 };
                                        let in_l = ((r >> 1) as usize) % e_per_128;
                                        (src_off + lane128 * e_per_128 + in_l) as i16
                                    }
                                }
                            };
                            mask.push(val);
                        }
                        verify_plan(width, elem_bytes, &mask, features);
                    }
                }
            }
        }
    }

    #[test]
    fn gate_g2_cpuid_xcr0_safety_matrix() {
        let full_hw_leaf1_ecx = (1 << 0) // SSE3
            | (1 << 9)  // SSSE3
            | (1 << 12) // FMA
            | (1 << 19) // SSE4.1
            | (1 << 20) // SSE4.2
            | (1 << 23) // POPCNT
            | (1 << 27) // OSXSAVE
            | (1 << 28) // AVX
            | (1 << 29); // F16C
        let full_hw_leaf7_ebx = (1 << 3) // BMI1
            | (1 << 5)  // AVX2
            | (1 << 8)  // BMI2
            | (1 << 16) // AVX512F
            | (1 << 17) // AVX512DQ
            | (1 << 30) // AVX512BW
            | (1 << 31); // AVX512VL
        let full_hw_leaf7_ecx = (1 << 1) | (1 << 14); // VBMI + VPOPCNTDQ
        let full_hw_ext_ecx = 1 << 5; // LZCNT

        // Case 1 (Gate G2 critical): Hardware AVX-512=1, OSXSAVE=1, XCR0=0x06 (ZMM bits=0).
        // MUST enable AVX2/FMA/F16C and STRICTLY REFUSE all AVX-512 features!
        let snap_avx2_only = CpuidSnapshot {
            leaf1_ecx: full_hw_leaf1_ecx,
            leaf1_edx: 1 << 26,
            leaf7_ebx: full_hw_leaf7_ebx,
            leaf7_ecx: full_hw_leaf7_ecx | (1 << 6) | (1 << 11),
            leaf7_sub1_eax: (1 << 4) | (1 << 5),
            leaf8000_0001_ecx: full_hw_ext_ecx,
            xcr0: 0x06,
        };
        let f_avx2 = evaluate_cpuid_xcr0(snap_avx2_only);
        assert!(f_avx2.supports_avx());
        assert!(f_avx2.supports_avx2());
        assert!(f_avx2.supports_avx_vnni());
        assert!(f_avx2.fma && f_avx2.f16c && f_avx2.bmi1 && f_avx2.bmi2 && f_avx2.lzcnt);
        assert!(!f_avx2.avx512f);
        assert!(!f_avx2.avx512bw);
        assert!(!f_avx2.avx512dq);
        assert!(!f_avx2.avx512vl);
        assert!(!f_avx2.avx512vbmi);
        assert!(!f_avx2.avx512vpopcntdq);
        assert!(!f_avx2.avx512_vnni && !f_avx2.avx512_bf16 && !f_avx2.avx512_vbmi2);
        assert!(!f_avx2.supports_avx512());
        assert_eq!(legalize_vector_width(SimdWidth::V512, f_avx2), (VecWidth::V256, 2));

        // Case 2: OSXSAVE=0 even with XCR0=0xE6 and full silicon bits -> MUST refuse AVX/AVX2/AVX-512!
        let snap_no_osxsave = CpuidSnapshot {
            leaf1_ecx: full_hw_leaf1_ecx & !(1 << 27),
            xcr0: 0xE6,
            ..snap_avx2_only
        };
        let f_no_os = evaluate_cpuid_xcr0(snap_no_osxsave);
        assert!(!f_no_os.xsave_xgetbv);
        assert!(!f_no_os.avx && !f_no_os.avx2 && !f_no_os.fma && !f_no_os.f16c);
        assert!(!f_no_os.avx512f && !f_no_os.supports_avx512());
        // Non-XSAVE scalar/SSE features remain intact.
        assert!(f_no_os.sse42 && f_no_os.popcnt && f_no_os.bmi2 && f_no_os.lzcnt);
        assert_eq!(legalize_vector_width(SimdWidth::V512, f_no_os), (VecWidth::V128, 4));
        assert_eq!(legalize_vector_width(SimdWidth::V256, f_no_os), (VecWidth::V128, 2));

        // Case 3: Partial ZMM XCR0 (e.g., opmask=1, ZMM_Hi256=1, Hi16_ZMM=0 -> 0x66) MUST refuse AVX-512!
        let snap_partial_zmm = CpuidSnapshot {
            xcr0: 0x66,
            ..snap_avx2_only
        };
        let f_partial = evaluate_cpuid_xcr0(snap_partial_zmm);
        assert!(f_partial.supports_avx2());
        assert!(!f_partial.supports_avx512());

        // Case 4: Full OSXSAVE=1 + XCR0=0xE6 -> enables full AVX-512!
        let snap_full = CpuidSnapshot {
            xcr0: 0xE6,
            ..snap_avx2_only
        };
        let f_full = evaluate_cpuid_xcr0(snap_full);
        assert!(f_full.supports_avx512_full());
        assert!(f_full.avx512dq && f_full.avx512vbmi && f_full.avx512vpopcntdq);
        assert!(f_full.supports_avx_vnni());
        assert!(f_full.supports_avx512_vnni());
        assert!(f_full.supports_avx512_bf16());
        assert!(f_full.supports_avx512_vbmi2());
        assert_eq!(legalize_vector_width(SimdWidth::V512, f_full), (VecWidth::V512, 1));
    }
}
