use crate::constants::{BIG_POWERS_10, MAX_I32_SCALE, MAX_SCALE_U32, POWERS_10, POWERS_10_U128};
use crate::decimal::Decimal;
use crate::ops::common::Dec64;
use core::cmp::Ordering;

#[inline]
pub(crate) fn cmp_impl(d1: &Decimal, d2: &Decimal) -> Ordering {
    // Same sign and scale: the mantissas decide.
    if d1.flags() == d2.flags() {
        let ord = mantissa(d1).cmp(&mantissa(d2));
        return if d1.is_sign_negative() { ord.reverse() } else { ord };
    }
    // Read flags once — is_zero() and is_sign_negative() both touch the same
    // fields; pulling them up front lets the compiler reuse the loads.
    let d1_neg = d1.is_sign_negative();
    let d2_neg = d2.is_sign_negative();
    let d1_zero = d1.is_zero();
    let d2_zero = d2.is_zero();

    // Fused zero/sign table — handles all degenerate cases in 4 branches
    // instead of the original 6, with no repeated flag reads.
    if d1_zero & d2_zero {
        return Ordering::Equal;
    }
    if d1_zero {
        return if d2_neg { Ordering::Greater } else { Ordering::Less };
    }
    if d2_zero {
        return if d1_neg { Ordering::Less } else { Ordering::Greater };
    }
    if d1_neg != d2_neg {
        return if d1_neg { Ordering::Less } else { Ordering::Greater };
    }

    // Negative: ordering flips — −0.5 < −0.01
    if d1_neg {
        cmp_magnitude(d2, d1)
    } else {
        cmp_magnitude(d1, d2)
    }
}

// Compares the mantissas of two non-zero decimals and ignores the sign.
#[inline(always)]
fn cmp_magnitude(d1: &Decimal, d2: &Decimal) -> Ordering {
    let s1 = d1.scale();
    let s2 = d2.scale();
    if s1 == s2 {
        let hi_order = d1.hi().cmp(&d2.hi());
        if hi_order != Ordering::Equal {
            return hi_order;
        }
        let lo1 = (d1.lo() as u64) | ((d1.mid() as u64) << 32);
        let lo2 = (d2.lo() as u64) | ((d2.mid() as u64) << 32);
        return lo1.cmp(&lo2);
    }
    let m1 = d1.mantissa_u128();
    let m2 = d2.mantissa_u128();
    // Both mantissas fit in 64 bits: one u64 multiply, also on 32-bit targets. If it
    // overflows, the product is more than 2^64 and so more than the other mantissa.
    if (m1 | m2) >> 64 == 0 && s1.abs_diff(s2) <= 19 {
        let (a, b) = (m1 as u64, m2 as u64);
        return if s1 < s2 {
            a.checked_mul(BIG_POWERS_10[(s2 - s1) as usize - 1])
                .map_or(Ordering::Greater, |v| v.cmp(&b))
        } else {
            b.checked_mul(BIG_POWERS_10[(s1 - s2) as usize - 1])
                .map_or(Ordering::Less, |v| a.cmp(&v))
        };
    }
    if s1 < s2 {
        let diff = s2 - s1;
        if diff >= 10 && exceeds_96_bits(m1, diff) {
            return Ordering::Greater;
        }
        match m1.checked_mul(POWERS_10_U128[diff as usize]) {
            Some(v) => v.cmp(&m2),
            None => Ordering::Greater,
        }
    } else {
        let diff = s1 - s2;
        if diff >= 10 && exceeds_96_bits(m2, diff) {
            return Ordering::Less;
        }
        match m2.checked_mul(POWERS_10_U128[diff as usize]) {
            Some(v) => m1.cmp(&v),
            None => Ordering::Less,
        }
    }
}

// Whether a non-zero `mantissa * 10^scale_diff` is surely 2^96 or more, so it is
// larger than any other mantissa: 10^29, 2^64 * 10^10 and 2^32 * 10^20 are all
// more than 2^96. The caller checks `scale_diff >= 10` first.
#[inline(always)]
const fn exceeds_96_bits(mantissa: u128, scale_diff: u32) -> bool {
    scale_diff > MAX_SCALE_U32 || mantissa >> 64 != 0 || (scale_diff >= 20 && mantissa >> 32 != 0)
}

pub(in crate::ops) fn cmp_internal(d1: &Dec64, d2: &Dec64) -> Ordering {
    let mut d1_low = d1.low64;
    let mut d1_high = d1.hi;
    let mut d2_low = d2.low64;
    let mut d2_high = d2.hi;

    if d1.scale != d2.scale {
        let raw_diff = d2.scale as i32 - d1.scale as i32;
        if raw_diff < 0 {
            if !rescale(&mut d2_low, &mut d2_high, (-raw_diff) as u32) {
                return Ordering::Less;
            }
        } else if !rescale(&mut d1_low, &mut d1_high, raw_diff as u32) {
            return Ordering::Greater;
        }
    }

    if d1_high < d2_high {
        return Ordering::Less;
    }
    if d1_high > d2_high {
        return Ordering::Greater;
    }
    if d1_low < d2_low {
        return Ordering::Less;
    }
    if d1_low > d2_low {
        return Ordering::Greater;
    }
    Ordering::Equal
}

/// Scale `(low64, high)` up by `10^diff` in-place.
/// Returns `false` if the result overflows 96 bits.
///
/// Uses u128 to collapse what was 3 separate u64 multiplications + manual
/// carry chains into a single widening multiply per loop iteration.
/// The compiler lowers `u128 * u128` on x86-64 to two MUL instructions;
/// the overflow check is a single comparison of the top 32 bits.
#[inline]
fn rescale(low64: &mut u64, high: &mut u32, diff: u32) -> bool {
    let mut diff = diff as i32;
    loop {
        let power = if diff >= MAX_I32_SCALE {
            POWERS_10[9]
        } else {
            POWERS_10[diff as usize]
        } as u128;

        // Pack the 96-bit value into a u128, multiply, then check/unpack.
        let val = (*low64 as u128) | ((*high as u128) << 64);
        let result = val * power;

        // Overflow: result must fit in 96 bits (bits 96–127 must all be zero).
        if result >> 96 != 0 {
            return false;
        }

        *low64 = result as u64;
        *high = (result >> 64) as u32;

        diff -= MAX_I32_SCALE;
        if diff <= 0 {
            break;
        }
    }
    true
}

#[inline(always)]
fn mantissa(d: &Decimal) -> u128 {
    let [lo, mid, hi] = d.mantissa_array3();
    ((hi as u128) << 64) | ((mid as u128) << 32) | lo as u128
}
