//! Exact IEEE-754 binary128 (`f128`) software arithmetic and conversions for the
//! `wz-ir` reference interpreter (1-bit sign, 15-bit exponent bias 16383, 112-bit
//! fraction, round-to-nearest-ties-to-even).

use crate::inst::FCmpPred;
use crate::interp::{InterpError, f16_bits_to_f32};

const SIGN_BIT: u128 = 1u128 << 127;
const EXP_MASK: u128 = 0x7FFFu128 << 112;
const FRAC_MASK: u128 = (1u128 << 112) - 1;
const IMPLICIT_BIT: u128 = 1u128 << 112;
const INF_BITS: u128 = 0x7FFFu128 << 112;
const QNAN_BITS: u128 = (0x7FFFu128 << 112) | (1u128 << 111);
const EXP_BIAS: i32 = 16383;
const EXP_MAX: i32 = 16383;
const EXP_MIN: i32 = -16382;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct U256 {
    hi: u128,
    lo: u128,
}

impl U256 {
    const ZERO: Self = Self { hi: 0, lo: 0 };

    #[inline]
    fn from_u128(v: u128) -> Self {
        Self { hi: 0, lo: v }
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.hi == 0 && self.lo == 0
    }

    #[inline]
    fn msb(self) -> Option<u32> {
        if self.hi != 0 {
            Some(255 - self.hi.leading_zeros())
        } else if self.lo != 0 {
            Some(127 - self.lo.leading_zeros())
        } else {
            None
        }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (lo, carry) = self.lo.overflowing_add(rhs.lo);
        let hi = self.hi.wrapping_add(rhs.hi).wrapping_add(u128::from(carry));
        Self { hi, lo }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let (lo, borrow) = self.lo.overflowing_sub(rhs.lo);
        let hi = self.hi.wrapping_sub(rhs.hi).wrapping_sub(u128::from(borrow));
        Self { hi, lo }
    }

    #[inline]
    fn cmp_val(self, rhs: Self) -> core::cmp::Ordering {
        self.hi.cmp(&rhs.hi).then_with(|| self.lo.cmp(&rhs.lo))
    }

    #[inline]
    fn shl(self, n: u32) -> Self {
        if n == 0 {
            self
        } else if n < 128 {
            Self {
                hi: (self.hi << n) | (self.lo >> (128 - n)),
                lo: self.lo << n,
            }
        } else if n < 256 {
            Self {
                hi: self.lo << (n - 128),
                lo: 0,
            }
        } else {
            Self::ZERO
        }
    }

    /// Shifts right by `n`, returning `(shifted_lo, guard, sticky)`.
    /// Caller guarantees the shifted result fits in `u128`.
    fn shr_u128_gs(self, n: u32, extra_sticky: bool) -> (u128, bool, bool) {
        if n == 0 {
            return (self.lo, false, extra_sticky);
        }
        let val = if n < 128 {
            (self.hi << (128 - n)) | (self.lo >> n)
        } else if n < 256 {
            self.hi >> (n - 128)
        } else {
            0
        };
        let guard = self.bit(n - 1);
        let sticky = extra_sticky || self.any_bit_below(n - 1);
        (val, guard, sticky)
    }

    #[inline]
    fn bit(self, idx: u32) -> bool {
        if idx < 128 {
            ((self.lo >> idx) & 1) != 0
        } else if idx < 256 {
            ((self.hi >> (idx - 128)) & 1) != 0
        } else {
            false
        }
    }

    #[inline]
    fn any_bit_below(self, idx: u32) -> bool {
        if idx == 0 {
            false
        } else if idx < 128 {
            (self.lo & ((1u128 << idx) - 1)) != 0
        } else if idx == 128 {
            self.lo != 0
        } else if idx < 256 {
            self.lo != 0 || (self.hi & ((1u128 << (idx - 128)) - 1)) != 0
        } else {
            !self.is_zero()
        }
    }
}

fn u128_mul_wide(a: u128, b: u128) -> U256 {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;

    let ll = a_lo * b_lo;
    let lh = a_lo * b_hi;
    let hl = a_hi * b_lo;
    let hh = a_hi * b_hi;

    let (mid, carry0) = lh.overflowing_add(hl);
    let (lo, carry1) = ll.overflowing_add(mid << 64);
    let hi = hh
        .wrapping_add(mid >> 64)
        .wrapping_add(u128::from(carry0) << 64)
        .wrapping_add(u128::from(carry1));
    U256 { hi, lo }
}

/// 512-bit unsigned integer for exact single-rounded binary128 FMA.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct U512([u128; 4]);

impl U512 {
    const ZERO: Self = Self([0; 4]);

    fn from_u256(v: U256) -> Self {
        Self([v.lo, v.hi, 0, 0])
    }

    fn is_zero(&self) -> bool {
        self.0 == [0; 4]
    }

    fn msb(&self) -> Option<u32> {
        for i in (0..4).rev() {
            if self.0[i] != 0 {
                return Some((i as u32) * 128 + (127 - self.0[i].leading_zeros()));
            }
        }
        None
    }

    fn shl(self, n: u32) -> Self {
        if n == 0 {
            return self;
        }
        if n >= 512 {
            return Self::ZERO;
        }
        let word_shift = (n / 128) as usize;
        let bit_shift = n % 128;
        let mut out = [0u128; 4];
        for i in (word_shift..4).rev() {
            let src = i - word_shift;
            out[i] = self.0[src] << bit_shift;
            if bit_shift != 0 && src > 0 {
                out[i] |= self.0[src - 1] >> (128 - bit_shift);
            }
        }
        Self(out)
    }

    fn add(self, rhs: Self) -> Self {
        let mut out = [0u128; 4];
        let mut carry = 0u128;
        for (i, slot) in out.iter_mut().enumerate() {
            let (s1, c1) = self.0[i].overflowing_add(rhs.0[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            *slot = s2;
            carry = u128::from(c1) + u128::from(c2);
        }
        Self(out)
    }

    fn sub(self, rhs: Self) -> Self {
        let mut out = [0u128; 4];
        let mut borrow = 0u128;
        for (i, slot) in out.iter_mut().enumerate() {
            let (d1, b1) = self.0[i].overflowing_sub(rhs.0[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            *slot = d2;
            borrow = u128::from(b1) + u128::from(b2);
        }
        Self(out)
    }

    fn cmp_val(&self, rhs: &Self) -> core::cmp::Ordering {
        for i in (0..4).rev() {
            let c = self.0[i].cmp(&rhs.0[i]);
            if c != core::cmp::Ordering::Equal {
                return c;
            }
        }
        core::cmp::Ordering::Equal
    }

    fn bit(&self, idx: u32) -> bool {
        if idx >= 512 {
            return false;
        }
        let w = (idx / 128) as usize;
        let b = idx % 128;
        ((self.0[w] >> b) & 1) != 0
    }

    fn any_bit_below(&self, idx: u32) -> bool {
        if idx == 0 {
            return false;
        }
        if idx >= 512 {
            return !self.is_zero();
        }
        let w = (idx / 128) as usize;
        let b = idx % 128;
        for &limb in self.0.iter().take(w) {
            if limb != 0 {
                return true;
            }
        }
        b != 0 && (self.0[w] & ((1u128 << b) - 1)) != 0
    }

    fn shr_u128_gs(&self, n: u32, extra_sticky: bool) -> (u128, bool, bool) {
        if n == 0 {
            return (self.0[0], false, extra_sticky);
        }
        let val = if n >= 512 {
            0
        } else {
            let w = (n / 128) as usize;
            let b = n % 128;
            let lo = self.0[w] >> b;
            let hi = if b != 0 && w + 1 < 4 {
                self.0[w + 1] << (128 - b)
            } else {
                0
            };
            lo | hi
        };
        let guard = self.bit(n - 1);
        let sticky = extra_sticky || self.any_bit_below(n - 1);
        (val, guard, sticky)
    }
}

#[inline]
fn f128_is_nan(q: u128) -> bool {
    (q & EXP_MASK) == INF_BITS && (q & FRAC_MASK) != 0
}

#[inline]
fn f128_is_inf(q: u128) -> bool {
    (q & !SIGN_BIT) == INF_BITS
}

#[inline]
fn f128_is_zero(q: u128) -> bool {
    (q & !SIGN_BIT) == 0
}

#[inline]
fn f128_sign(q: u128) -> bool {
    (q & SIGN_BIT) != 0
}

#[inline]
fn quiet_nan(q: u128) -> u128 {
    q | QNAN_BITS
}

/// Unpacks a finite non-zero binary128 into `(sign, unbiased_exp_of_msb, norm_sig)`
/// where `norm_sig` has bit 112 set (`1u128 << 112`).
fn unpack_nonzero(q: u128) -> (bool, i32, u128) {
    let sign = f128_sign(q);
    let raw_exp = ((q >> 112) & 0x7FFF) as i32;
    let frac = q & FRAC_MASK;
    if raw_exp != 0 {
        (sign, raw_exp - EXP_BIAS, IMPLICIT_BIT | frac)
    } else {
        let lz = frac.leading_zeros() as i32;
        let shift = lz - 15; // bit 112 has 15 leading zeros in u128
        (sign, EXP_MIN - shift, frac << (shift as u32))
    }
}

/// Packs `(sign, exp, sig, guard, sticky)` with IEEE-754 RNE rounding.
/// `sig` has bit 112 set (`IMPLICIT_BIT`) and represents `sig * 2^(exp - 112)`.
fn pack_f128_rne(sign: bool, mut exp: i32, mut sig: u128, mut guard: bool, mut sticky: bool) -> u128 {
    let sbit = if sign { SIGN_BIT } else { 0 };
    if sig == 0 {
        return sbit;
    }
    debug_assert!((sig & IMPLICIT_BIT) != 0 && (sig >> 113) == 0);
    if exp < EXP_MIN {
        let shift = (EXP_MIN - exp) as u32;
        if shift >= 114 {
            sticky = true;
            guard = false;
            sig = 0;
        } else {
            let old_sticky = sticky || guard;
            guard = ((sig >> (shift - 1)) & 1) != 0;
            let below_mask = if shift == 1 { 0 } else { (1u128 << (shift - 1)) - 1 };
            sticky = old_sticky || (sig & below_mask) != 0;
            sig >>= shift;
        }
        if guard && (sticky || (sig & 1) != 0) {
            sig += 1;
        }
        if sig >= IMPLICIT_BIT {
            // Rounded up to smallest normal (`exp_field = 1, frac = 0`).
            return sbit | (1u128 << 112);
        }
        return sbit | sig;
    }
    if guard && (sticky || (sig & 1) != 0) {
        sig += 1;
        if sig >= (IMPLICIT_BIT << 1) {
            sig >>= 1;
            exp += 1;
        }
    }
    if exp > EXP_MAX {
        return sbit | INF_BITS;
    }
    let exp_field = ((exp + EXP_BIAS) as u128) << 112;
    sbit | exp_field | (sig & FRAC_MASK)
}

/// Rounds `(-1)^sign * (val + eps) * 2^exp_of_bit0` to binary128 with RNE,
/// where `extra_sticky` indicates a strictly positive fractional tail `< 1`.
fn round_u256_to_f128(sign: bool, exp_of_bit0: i32, val: U256, extra_sticky: bool) -> u128 {
    let Some(msb) = val.msb() else {
        return if sign { SIGN_BIT } else { 0 };
    };
    let exp = exp_of_bit0 + msb as i32;
    let (sig, guard, sticky) = if msb > 112 {
        val.shr_u128_gs(msb - 112, extra_sticky)
    } else {
        (val.lo << (112 - msb), false, extra_sticky)
    };
    pack_f128_rne(sign, exp, sig, guard, sticky)
}

fn round_u512_to_f128(sign: bool, exp_of_bit0: i32, val: U512, extra_sticky: bool) -> u128 {
    let Some(msb) = val.msb() else {
        return if sign { SIGN_BIT } else { 0 };
    };
    let exp = exp_of_bit0 + msb as i32;
    let (sig, guard, sticky) = if msb > 112 {
        val.shr_u128_gs(msb - 112, extra_sticky)
    } else {
        (val.0[0] << (112 - msb), false, extra_sticky)
    };
    pack_f128_rne(sign, exp, sig, guard, sticky)
}

/// Generic single-step RNE narrowing from IEEE-754 binary128 to binary64/32/16.
fn f128_to_narrow(q: u128, exp_bits: u32, frac_bits: u32) -> u64 {
    let sign = ((q >> 127) as u64) << (exp_bits + frac_bits);
    let max_exp = (1u64 << exp_bits) - 1;
    let bias = (1i32 << (exp_bits - 1)) - 1;
    let min_exp = 1 - bias;
    let q_exp = ((q >> 112) & 0x7FFF) as i32;
    let q_frac = q & FRAC_MASK;

    if q_exp == 0x7FFF {
        if q_frac == 0 {
            return sign | (max_exp << frac_bits);
        }
        let qnan_bit = 1u64 << (frac_bits - 1);
        let payload = (q_frac >> (112 - frac_bits)) as u64;
        return sign | (max_exp << frac_bits) | qnan_bit | payload;
    }
    if q_exp == 0 && q_frac == 0 {
        return sign;
    }

    let (_, mut exp, sig) = unpack_nonzero(q);
    let shift = 112 - frac_bits;
    if exp < min_exp {
        let extra = (min_exp - exp) as u32;
        let total_shift = shift + extra;
        let (mut nsig, guard, sticky) = if total_shift >= 114 {
            (0u64, false, true)
        } else {
            let s = (sig >> total_shift) as u64;
            let g = ((sig >> (total_shift - 1)) & 1) != 0;
            let st = (sig & ((1u128 << (total_shift - 1)) - 1)) != 0;
            (s, g, st)
        };
        if guard && (sticky || (nsig & 1) != 0) {
            nsig += 1;
        }
        if nsig >= (1u64 << frac_bits) {
            return sign | (1u64 << frac_bits);
        }
        return sign | nsig;
    }

    let mut nsig = (sig >> shift) as u64;
    let guard = ((sig >> (shift - 1)) & 1) != 0;
    let sticky = (sig & ((1u128 << (shift - 1)) - 1)) != 0;
    if guard && (sticky || (nsig & 1) != 0) {
        nsig += 1;
        if nsig >= (1u64 << (frac_bits + 1)) {
            nsig >>= 1;
            exp += 1;
        }
    }
    if exp > bias {
        return sign | (max_exp << frac_bits);
    }
    let e_field = ((exp + bias) as u64) << frac_bits;
    let f_mask = (1u64 << frac_bits) - 1;
    sign | e_field | (nsig & f_mask)
}

/// Converts IEEE-754 binary64 to binary128 bit representation (exact).
pub fn f64_to_f128_bits(f: f64) -> u128 {
    let bits = f.to_bits();
    let sign = ((bits >> 63) as u128) << 127;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = (bits & 0x000F_FFFF_FFFF_FFFF) as u128;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -1022i32;
            while (m & (1u128 << 52)) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= (1u128 << 52) - 1;
            let q_exp = ((e + EXP_BIAS) as u128) << 112;
            sign | q_exp | (m << 60)
        }
    } else if exp == 0x7FF {
        if mant == 0 {
            sign | INF_BITS
        } else {
            sign | QNAN_BITS | (mant << 60)
        }
    } else {
        let q_exp = ((exp - 1023 + EXP_BIAS) as u128) << 112;
        sign | q_exp | (mant << 60)
    }
}

/// Converts IEEE-754 binary128 bit representation to binary64 (exact RNE rounding).
pub fn f128_bits_to_f64(q: u128) -> f64 {
    f64::from_bits(f128_to_narrow(q, 11, 52))
}

/// Converts IEEE-754 binary32 to binary128 bit representation (exact).
pub fn f32_to_f128_bits(f: f32) -> u128 {
    let bits = f.to_bits();
    let sign = ((bits >> 31) as u128) << 127;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = (bits & 0x007F_FFFF) as u128;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -126i32;
            while (m & (1u128 << 23)) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= (1u128 << 23) - 1;
            let q_exp = ((e + EXP_BIAS) as u128) << 112;
            sign | q_exp | (m << 89)
        }
    } else if exp == 0xFF {
        if mant == 0 {
            sign | INF_BITS
        } else {
            sign | QNAN_BITS | (mant << 89)
        }
    } else {
        let q_exp = ((exp - 127 + EXP_BIAS) as u128) << 112;
        sign | q_exp | (mant << 89)
    }
}

/// Converts IEEE-754 binary128 bit representation to binary32 (exact RNE rounding).
pub fn f128_bits_to_f32(q: u128) -> f32 {
    f32::from_bits(f128_to_narrow(q, 8, 23) as u32)
}

/// Converts IEEE-754 binary16 bits to binary128 bit representation (exact).
pub fn f16_to_f128_bits(h: u16) -> u128 {
    f32_to_f128_bits(f16_bits_to_f32(h))
}

/// Converts IEEE-754 binary128 bit representation to binary16 bits (exact RNE rounding).
pub fn f128_bits_to_f16(q: u128) -> u16 {
    f128_to_narrow(q, 5, 10) as u16
}

/// Exact IEEE-754 binary128 negation (flips sign bit).
#[inline]
pub fn f128_neg(a: u128) -> u128 {
    a ^ SIGN_BIT
}

/// Exact IEEE-754 binary128 absolute value (clears sign bit).
#[inline]
pub fn f128_abs(a: u128) -> u128 {
    a & !SIGN_BIT
}

/// Exact IEEE-754 binary128 addition (RNE).
pub fn f128_add(a: u128, b: u128) -> u128 {
    if f128_is_nan(a) {
        return quiet_nan(a);
    }
    if f128_is_nan(b) {
        return quiet_nan(b);
    }
    let sa = f128_sign(a);
    let sb = f128_sign(b);
    if f128_is_inf(a) {
        if f128_is_inf(b) && sa != sb {
            return QNAN_BITS;
        }
        return a;
    }
    if f128_is_inf(b) {
        return b;
    }
    if f128_is_zero(a) {
        if f128_is_zero(b) {
            return if sa && sb { SIGN_BIT } else { 0 };
        }
        return b;
    }
    if f128_is_zero(b) {
        return a;
    }

    let (_, mut ea, mut ma) = unpack_nonzero(a);
    let (_, mut eb, mut mb) = unpack_nonzero(b);
    let (mut sign_a, mut sign_b) = (sa, sb);
    if ea < eb || (ea == eb && ma < mb) {
        core::mem::swap(&mut ea, &mut eb);
        core::mem::swap(&mut ma, &mut mb);
        core::mem::swap(&mut sign_a, &mut sign_b);
    }

    let diff = (ea - eb) as u32;
    if diff <= 120 {
        let va = U256::from_u128(ma).shl(diff);
        let vb = U256::from_u128(mb);
        let exp0 = eb - 112;
        if sign_a == sign_b {
            round_u256_to_f128(sign_a, exp0, va.add(vb), false)
        } else if va == vb {
            0 // exact cancellation yields +0.0 under RNE
        } else {
            round_u256_to_f128(sign_a, exp0, va.sub(vb), false)
        }
    } else {
        // `eb < ea - 120`: `b` is strictly between 0 and 1 ULPs of `(ma << 120)`.
        let va = U256::from_u128(ma).shl(120);
        let exp0 = ea - 112 - 120;
        if sign_a == sign_b {
            round_u256_to_f128(sign_a, exp0, va, true)
        } else {
            round_u256_to_f128(sign_a, exp0, va.sub(U256::from_u128(1)), true)
        }
    }
}

/// Exact IEEE-754 binary128 subtraction (RNE).
#[inline]
pub fn f128_sub(a: u128, b: u128) -> u128 {
    f128_add(a, f128_neg(b))
}

/// Exact IEEE-754 binary128 multiplication (RNE).
pub fn f128_mul(a: u128, b: u128) -> u128 {
    if f128_is_nan(a) {
        return quiet_nan(a);
    }
    if f128_is_nan(b) {
        return quiet_nan(b);
    }
    let sign = f128_sign(a) ^ f128_sign(b);
    let sbit = if sign { SIGN_BIT } else { 0 };
    if f128_is_inf(a) || f128_is_inf(b) {
        if f128_is_zero(a) || f128_is_zero(b) {
            return QNAN_BITS;
        }
        return sbit | INF_BITS;
    }
    if f128_is_zero(a) || f128_is_zero(b) {
        return sbit;
    }
    let (_, ea, ma) = unpack_nonzero(a);
    let (_, eb, mb) = unpack_nonzero(b);
    let prod = u128_mul_wide(ma, mb);
    round_u256_to_f128(sign, ea + eb - 224, prod, false)
}

/// Exact IEEE-754 binary128 division (RNE).
pub fn f128_div(a: u128, b: u128) -> u128 {
    if f128_is_nan(a) {
        return quiet_nan(a);
    }
    if f128_is_nan(b) {
        return quiet_nan(b);
    }
    let sign = f128_sign(a) ^ f128_sign(b);
    let sbit = if sign { SIGN_BIT } else { 0 };
    if f128_is_inf(a) {
        return if f128_is_inf(b) { QNAN_BITS } else { sbit | INF_BITS };
    }
    if f128_is_zero(b) {
        return if f128_is_zero(a) { QNAN_BITS } else { sbit | INF_BITS };
    }
    if f128_is_zero(a) || f128_is_inf(b) {
        return sbit;
    }

    let (_, ea, mut ma) = unpack_nonzero(a);
    let (_, eb, mb) = unpack_nonzero(b);
    let mut exp_q = ea - eb;
    if ma < mb {
        ma <<= 1;
        exp_q -= 1;
    }

    let mut rem = ma;
    let mut q = 0u128;
    for _ in 0..114 {
        q <<= 1;
        if rem >= mb {
            rem -= mb;
            q |= 1;
        }
        rem <<= 1;
    }
    pack_f128_rne(sign, exp_q, q >> 1, (q & 1) != 0, rem != 0)
}

/// Exact IEEE-754 binary128 truncating remainder (`fmodl` semantics).
pub fn f128_rem(a: u128, b: u128) -> u128 {
    if f128_is_nan(a) {
        return quiet_nan(a);
    }
    if f128_is_nan(b) {
        return quiet_nan(b);
    }
    if f128_is_inf(a) || f128_is_zero(b) {
        return QNAN_BITS;
    }
    if f128_is_zero(a) || f128_is_inf(b) {
        return a;
    }
    let sa = f128_sign(a);
    let (_, ea, ma) = unpack_nonzero(a);
    let (_, eb, mb) = unpack_nonzero(b);
    if ea < eb || (ea == eb && ma < mb) {
        return a;
    }
    let mut rem = ma;
    let mut diff = (ea - eb) as u32;
    while diff > 0 {
        if rem >= mb {
            rem -= mb;
        }
        if rem == 0 {
            return if sa { SIGN_BIT } else { 0 };
        }
        // Fast-normalize `rem` up to bit 112 without overshooting `diff`.
        let lead = (rem.leading_zeros() as i32) - 15;
        let step = if lead > 0 { (lead as u32).min(diff) } else { 1 };
        rem <<= step;
        diff -= step;
    }
    if rem >= mb {
        rem -= mb;
    }
    if rem == 0 {
        return if sa { SIGN_BIT } else { 0 };
    }
    round_u256_to_f128(sa, eb - 112, U256::from_u128(rem), false)
}

/// Exact IEEE-754 binary128 square root (RNE).
pub fn f128_sqrt(a: u128) -> u128 {
    if f128_is_nan(a) {
        return quiet_nan(a);
    }
    if f128_is_zero(a) {
        return a;
    }
    if f128_sign(a) {
        return QNAN_BITS;
    }
    if f128_is_inf(a) {
        return INF_BITS;
    }

    let (_, mut ea, mut ma) = unpack_nonzero(a);
    if (ea & 1) != 0 {
        ma <<= 1;
        ea -= 1;
    }
    let exp_r = ea / 2;
    // Compute exact `floor(sqrt(ma * 2^114))` in `[2^113, 2^114)`.
    let target = U256::from_u128(ma).shl(114);
    let mut lo = 1u128 << 113;
    let mut hi = 1u128 << 114;
    while lo + 1 < hi {
        let mid = lo + ((hi - lo) >> 1);
        if u128_mul_wide(mid, mid).cmp_val(target) != core::cmp::Ordering::Greater {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let exact = u128_mul_wide(lo, lo) == target;
    pack_f128_rne(false, exp_r, lo >> 1, (lo & 1) != 0, !exact)
}

/// Exact single-rounded IEEE-754 binary128 fused multiply-add (`a * b + c`).
pub fn f128_fma(a: u128, b: u128, c: u128) -> u128 {
    if f128_is_nan(a) {
        return quiet_nan(a);
    }
    if f128_is_nan(b) {
        return quiet_nan(b);
    }
    if f128_is_nan(c) {
        return quiet_nan(c);
    }
    let sp = f128_sign(a) ^ f128_sign(b);
    let sc = f128_sign(c);
    let p_inf = f128_is_inf(a) || f128_is_inf(b);
    let p_zero = f128_is_zero(a) || f128_is_zero(b);
    if p_inf {
        if p_zero {
            return QNAN_BITS;
        }
        if f128_is_inf(c) && sp != sc {
            return QNAN_BITS;
        }
        return if sp { SIGN_BIT | INF_BITS } else { INF_BITS };
    }
    if f128_is_inf(c) {
        return c;
    }
    if p_zero {
        if f128_is_zero(c) {
            return if sp && sc { SIGN_BIT } else { 0 };
        }
        return c;
    }
    if f128_is_zero(c) {
        return f128_mul(a, b);
    }

    let (_, ea, ma) = unpack_nonzero(a);
    let (_, eb, mb) = unpack_nonzero(b);
    let (_, ec, mc) = unpack_nonzero(c);
    let prod = u128_mul_wide(ma, mb);
    let p_msb = prod.msb().unwrap_or(0);
    let exp_p_top = (ea + eb - 224) + p_msb as i32;
    let exp_p0 = ea + eb - 224;
    let exp_c0 = ec - 112;

    if exp_p_top - ec > 240 {
        // `c` is completely in the sticky region below `prod`.
        let vp = U512::from_u256(prod).shl(2);
        let exp0 = exp_p0 - 2;
        if sp == sc {
            return round_u512_to_f128(sp, exp0, vp, true);
        }
        return round_u512_to_f128(sp, exp0, vp.sub(U512([1, 0, 0, 0])), true);
    }
    if ec - exp_p_top > 120 {
        // `prod` is completely in the sticky region below `c`.
        let vc = U512::from_u256(U256::from_u128(mc)).shl(120);
        let exp0 = exp_c0 - 120;
        if sp == sc {
            return round_u512_to_f128(sc, exp0, vc, true);
        }
        return round_u512_to_f128(sc, exp0, vc.sub(U512([1, 0, 0, 0])), true);
    }

    let min_exp0 = exp_p0.min(exp_c0);
    let vp = U512::from_u256(prod).shl((exp_p0 - min_exp0) as u32);
    let vc = U512::from_u256(U256::from_u128(mc)).shl((exp_c0 - min_exp0) as u32);
    if sp == sc {
        round_u512_to_f128(sp, min_exp0, vp.add(vc), false)
    } else {
        match vp.cmp_val(&vc) {
            core::cmp::Ordering::Equal => 0,
            core::cmp::Ordering::Greater => round_u512_to_f128(sp, min_exp0, vp.sub(vc), false),
            core::cmp::Ordering::Less => round_u512_to_f128(sc, min_exp0, vc.sub(vp), false),
        }
    }
}

/// Ordered IEEE-754 binary128 comparison (`None` if either operand is NaN).
fn f128_partial_cmp(a: u128, b: u128) -> Option<core::cmp::Ordering> {
    if f128_is_nan(a) || f128_is_nan(b) {
        return None;
    }
    if f128_is_zero(a) && f128_is_zero(b) {
        return Some(core::cmp::Ordering::Equal);
    }
    let sa = f128_sign(a);
    let sb = f128_sign(b);
    if sa != sb {
        return Some(if sa {
            core::cmp::Ordering::Less
        } else {
            core::cmp::Ordering::Greater
        });
    }
    let ma = a & !SIGN_BIT;
    let mb = b & !SIGN_BIT;
    Some(if sa { mb.cmp(&ma) } else { ma.cmp(&mb) })
}

/// Evaluates an `FCmpPred` on two IEEE-754 binary128 bit patterns.
pub fn f128_cmp(pred: FCmpPred, a: u128, b: u128) -> bool {
    let ord = f128_partial_cmp(a, b);
    let uno = ord.is_none();
    match pred {
        FCmpPred::Oeq => ord == Some(core::cmp::Ordering::Equal),
        FCmpPred::One => !uno && ord != Some(core::cmp::Ordering::Equal),
        FCmpPred::Olt => ord == Some(core::cmp::Ordering::Less),
        FCmpPred::Ole => matches!(
            ord,
            Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
        ),
        FCmpPred::Ogt => ord == Some(core::cmp::Ordering::Greater),
        FCmpPred::Oge => matches!(
            ord,
            Some(core::cmp::Ordering::Greater | core::cmp::Ordering::Equal)
        ),
        FCmpPred::Ord => !uno,
        FCmpPred::Ueq => uno || ord == Some(core::cmp::Ordering::Equal),
        FCmpPred::Une => uno || ord != Some(core::cmp::Ordering::Equal),
        FCmpPred::Ult => uno || ord == Some(core::cmp::Ordering::Less),
        FCmpPred::Ule => {
            uno || matches!(
                ord,
                Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
            )
        }
        FCmpPred::Ugt => uno || ord == Some(core::cmp::Ordering::Greater),
        FCmpPred::Uge => {
            uno || matches!(
                ord,
                Some(core::cmp::Ordering::Greater | core::cmp::Ordering::Equal)
            )
        }
        FCmpPred::Uno => uno,
    }
}

/// IEEE-754 `minNum` for binary128 (NaN-ignoring, `-0.0 < +0.0`).
pub fn f128_min(a: u128, b: u128) -> u128 {
    if f128_is_nan(a) {
        return b;
    }
    if f128_is_nan(b) {
        return a;
    }
    if f128_is_zero(a) && f128_is_zero(b) {
        return if f128_sign(a) || f128_sign(b) { SIGN_BIT } else { 0 };
    }
    if f128_partial_cmp(a, b) == Some(core::cmp::Ordering::Less) {
        a
    } else {
        b
    }
}

/// IEEE-754 `maxNum` for binary128 (NaN-ignoring, `+0.0 > -0.0`).
pub fn f128_max(a: u128, b: u128) -> u128 {
    if f128_is_nan(a) {
        return b;
    }
    if f128_is_nan(b) {
        return a;
    }
    if f128_is_zero(a) && f128_is_zero(b) {
        return if !f128_sign(a) || !f128_sign(b) { 0 } else { SIGN_BIT };
    }
    if f128_partial_cmp(a, b) == Some(core::cmp::Ordering::Greater) {
        a
    } else {
        b
    }
}

/// Exact IEEE-754 binary128 rounding to integral value.
fn f128_round_int(a: u128, mode: RoundIntMode) -> u128 {
    if f128_is_nan(a) {
        return quiet_nan(a);
    }
    if f128_is_inf(a) || f128_is_zero(a) {
        return a;
    }
    let sign = f128_sign(a);
    let sbit = if sign { SIGN_BIT } else { 0 };
    let exp = (((a >> 112) & 0x7FFF) as i32) - EXP_BIAS;
    if exp >= 112 {
        return a; // Already an integer.
    }
    if exp < 0 {
        let inc = match mode {
            RoundIntMode::Trunc => false,
            RoundIntMode::Floor => sign,
            RoundIntMode::Ceil => !sign,
            RoundIntMode::RoundAway => exp == -1,
        };
        return if inc {
            sbit | ((EXP_BIAS as u128) << 112)
        } else {
            sbit
        };
    }
    let frac_bits = (112 - exp) as u32;
    let frac_mask = (1u128 << frac_bits) - 1;
    let frac = a & frac_mask;
    if frac == 0 {
        return a;
    }
    let trunc = a & !frac_mask;
    let inc = match mode {
        RoundIntMode::Trunc => false,
        RoundIntMode::Floor => sign,
        RoundIntMode::Ceil => !sign,
        RoundIntMode::RoundAway => (frac >> (frac_bits - 1)) != 0,
    };
    if inc {
        trunc.wrapping_add(1u128 << frac_bits)
    } else {
        trunc
    }
}

#[derive(Copy, Clone)]
enum RoundIntMode {
    Trunc,
    Floor,
    Ceil,
    RoundAway,
}

pub fn f128_trunc(a: u128) -> u128 {
    f128_round_int(a, RoundIntMode::Trunc)
}

pub fn f128_floor(a: u128) -> u128 {
    f128_round_int(a, RoundIntMode::Floor)
}

pub fn f128_ceil(a: u128) -> u128 {
    f128_round_int(a, RoundIntMode::Ceil)
}

pub fn f128_round(a: u128) -> u128 {
    f128_round_int(a, RoundIntMode::RoundAway)
}

/// Converts `u128` to binary128 (exact RNE).
pub fn f128_from_u128(v: u128) -> u128 {
    if v == 0 {
        return 0;
    }
    round_u256_to_f128(false, 0, U256::from_u128(v), false)
}

/// Converts `i128` to binary128 (exact RNE).
pub fn f128_from_i128(v: i128) -> u128 {
    if v == 0 {
        return 0;
    }
    let sign = v < 0;
    let mag = v.unsigned_abs();
    round_u256_to_f128(sign, 0, U256::from_u128(mag), false)
}

/// Converts `u64` to binary128 (always exact).
#[inline]
pub fn f128_from_u64(v: u64) -> u128 {
    f128_from_u128(u128::from(v))
}

/// Converts `i64` to binary128 (always exact).
#[inline]
pub fn f128_from_i64(v: i64) -> u128 {
    f128_from_i128(i128::from(v))
}

/// Converts binary128 to an integer of width `dst_width` (1..=128), truncating toward zero.
pub fn f128_to_int(
    q: u128,
    dst_width: u8,
    signed: bool,
    saturating: bool,
) -> Result<u128, InterpError> {
    let mask = if dst_width >= 128 {
        u128::MAX
    } else {
        (1u128 << dst_width) - 1
    };
    if f128_is_nan(q) {
        return if saturating {
            Ok(0)
        } else {
            Err(InterpError::InvalidFloatToIntCast)
        };
    }
    if f128_is_zero(q) {
        return Ok(0);
    }
    let sign = f128_sign(q);
    if f128_is_inf(q) {
        if !saturating {
            return Err(InterpError::InvalidFloatToIntCast);
        }
        return Ok(if signed {
            if sign {
                (1u128 << (dst_width - 1)) & mask
            } else {
                ((1u128 << (dst_width - 1)) - 1) & mask
            }
        } else if sign {
            0
        } else {
            mask
        });
    }

    let (_, exp, sig) = unpack_nonzero(q);
    if exp < 0 {
        return Ok(0);
    }
    if signed {
        let min_bits = (1u128 << (dst_width - 1)) & mask;
        let max_bits = ((1u128 << (dst_width - 1)) - 1) & mask;
        let limit_exp = i32::from(dst_width - 1);
        if exp > limit_exp {
            return if saturating {
                Ok(if sign { min_bits } else { max_bits })
            } else {
                Err(InterpError::InvalidFloatToIntCast)
            };
        }
        let mag = if exp >= 112 {
            sig << ((exp - 112) as u32)
        } else {
            sig >> ((112 - exp) as u32)
        };
        if sign {
            let min_mag = 1u128 << (dst_width - 1);
            if mag > min_mag {
                return if saturating {
                    Ok(min_bits)
                } else {
                    Err(InterpError::InvalidFloatToIntCast)
                };
            }
            Ok(mag.wrapping_neg() & mask)
        } else {
            if exp == limit_exp {
                return if saturating {
                    Ok(max_bits)
                } else {
                    Err(InterpError::InvalidFloatToIntCast)
                };
            }
            Ok(mag & mask)
        }
    } else {
        if sign {
            return if saturating {
                Ok(0)
            } else {
                Err(InterpError::InvalidFloatToIntCast)
            };
        }
        let limit_exp = i32::from(dst_width);
        if exp >= limit_exp {
            return if saturating {
                Ok(mask)
            } else {
                Err(InterpError::InvalidFloatToIntCast)
            };
        }
        let mag = if exp >= 112 {
            sig << ((exp - 112) as u32)
        } else {
            sig >> ((112 - exp) as u32)
        };
        Ok(mag & mask)
    }
}

/// Truncating binary128 -> `i64` (saturating to `i64::MIN..=i64::MAX`, NaN -> 0).
pub fn f128_to_i64(q: u128) -> i64 {
    f128_to_int(q, 64, true, true).unwrap_or(0) as i64
}

/// Truncating binary128 -> `u64` (saturating to `0..=u64::MAX`, NaN -> 0).
pub fn f128_to_u64(q: u128) -> u64 {
    f128_to_int(q, 64, false, true).unwrap_or(0) as u64
}

/// Truncating binary128 -> `i128` (saturating to `i128::MIN..=i128::MAX`, NaN -> 0).
pub fn f128_to_i128(q: u128) -> i128 {
    f128_to_int(q, 128, true, true).unwrap_or(0) as i128
}

/// Truncating binary128 -> `u128` (saturating to `0..=u128::MAX`, NaN -> 0).
pub fn f128_to_u128(q: u128) -> u128 {
    f128_to_int(q, 128, false, true).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f128_exceeds_53bit_f64_precision() {
        // 1.0 + 2^-60 must NOT lose the low bit (f64 only has 53 bits!).
        let one = f64_to_f128_bits(1.0);
        let eps = f64_to_f128_bits(f64::from_bits((1023u64 - 60) << 52));
        let sum = f128_add(one, eps);
        assert_ne!(sum, one, "1.0 + 2^-60 must be distinct from 1.0 in f128");
        assert_eq!(sum, one | (1u128 << (112 - 60)));
        assert_eq!(f128_sub(sum, one), eps);

        // 1.0 + 2^-112 is the exact 1 ULP step of binary128.
        let ulp = (EXP_BIAS as u128 - 112) << 112;
        let one_plus_ulp = f128_add(one, ulp);
        assert_eq!(one_plus_ulp, one + 1);
        assert_eq!(f128_sub(one_plus_ulp, one), ulp);
        assert!(f128_cmp(FCmpPred::Olt, one, one_plus_ulp));
        assert!(f128_cmp(FCmpPred::One, one, one_plus_ulp));
    }

    #[test]
    fn f128_rne_narrowing_to_f64_f32_f16() {
        // Midpoint between 1.0 and nextafter(1.0, +inf) in f64 is 1.0 + 2^-53:
        // RNE ties to even -> 1.0; 1.0 + 2^-53 + 2^-112 -> nextafter(1.0, +inf).
        let one = f64_to_f128_bits(1.0);
        let half_f64_ulp = 1u128 << (112 - 53);
        let tie_even = one | half_f64_ulp;
        assert_eq!(f128_bits_to_f64(tie_even).to_bits(), 1.0f64.to_bits());
        let above_tie = tie_even | 1;
        assert_eq!(f128_bits_to_f64(above_tie).to_bits(), 1.0f64.to_bits() + 1);

        // Odd significand tie: (1.0 + 2^-52) + 2^-53 -> rounds UP to 1.0 + 2^-51.
        let one_plus_f64_ulp = one | (1u128 << (112 - 52));
        let tie_odd = one_plus_f64_ulp | half_f64_ulp;
        assert_eq!(f128_bits_to_f64(tie_odd).to_bits(), 1.0f64.to_bits() + 2);

        // Single-step f128 -> f32 and f128 -> f16 conversions.
        assert_eq!(f128_bits_to_f32(f32_to_f128_bits(3.25f32)), 3.25f32);
        assert_eq!(f128_bits_to_f16(f16_to_f128_bits(0x3C00)), 0x3C00); // 1.0
    }

    #[test]
    fn f128_mul_div_sqrt_fma_rem_and_ints() {
        // Exact 113-bit integer roundtrip via i128/u128.
        let big: u128 = (1u128 << 112) | 0x1234_5678_9ABC_DEF1;
        let q = f128_from_u128(big);
        assert_eq!(f128_to_u128(q), big);

        let neg_big: i128 = -((1i128 << 100) + 777);
        assert_eq!(f128_to_i128(f128_from_i128(neg_big)), neg_big);

        // (1 + 2^-60) * (1 + 2^-60) = 1 + 2^-59 + 2^-120 -> rounds to 1 + 2^-59 (exact in f128).
        let one = f64_to_f128_bits(1.0);
        let a = one | (1u128 << (112 - 60));
        let prod = f128_mul(a, a);
        assert_eq!(prod, one | (1u128 << (112 - 59)));

        // FMA captures the exact 2^-120 tail when cancelling `1 + 2^-59`!
        let neg_cancel = f128_neg(one | (1u128 << (112 - 59)));
        let fma_res = f128_fma(a, a, neg_cancel);
        let expected_2_m120 = ((EXP_BIAS - 120) as u128) << 112;
        assert_eq!(fma_res, expected_2_m120);

        // Division: 1.0 / 3.0 * 3.0 == 1.0 to 113 bits.
        let three = f64_to_f128_bits(3.0);
        let third = f128_div(one, three);
        assert_eq!(f128_mul(third, three), one);

        // Sqrt: sqrt(4.0) == 2.0, and sqrt(2.0)^2 == 2.0 (within 1 ULP).
        let two = f64_to_f128_bits(2.0);
        let four = f64_to_f128_bits(4.0);
        assert_eq!(f128_sqrt(four), two);
        let s2 = f128_sqrt(two);
        let sq = f128_mul(s2, s2);
        assert!(sq.abs_diff(two) <= 1, "sqrt(2)^2={sq:#x}, two={two:#x}");

        // Remainder: 7.5 % 2.0 == 1.5
        let seven_half = f64_to_f128_bits(7.5);
        assert_eq!(f128_rem(seven_half, two), f64_to_f128_bits(1.5));

        // NaN comparison semantics.
        assert!(f128_cmp(FCmpPred::Uno, QNAN_BITS, one));
        assert!(!f128_cmp(FCmpPred::Oeq, QNAN_BITS, QNAN_BITS));
        assert!(f128_cmp(FCmpPred::Une, QNAN_BITS, QNAN_BITS));
    }
}
