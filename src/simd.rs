//! Lane-wise decimal vectors built on [`fearless_simd`].
//!
//! [`DecimalX4`] and [`DecimalX8`] hold four or eight [`Decimal`] values in a
//! structure-of-arrays layout (one vector per 32-bit mantissa limb, one for the scales and one
//! mask for the signs), in the same spirit as `f64x4`/`f64x8`. Like the `fearless_simd` vector
//! types they are generic over a [`Simd`] token, so they are used from code that has been
//! dispatched to a SIMD level (see [`fearless_simd::dispatch`]).
//!
//! Every operation produces **exactly** the same result as the corresponding scalar
//! [`Decimal`] operation, lane by lane. The vector code handles the common cases (operand scales
//! within nine digits of each other and results that fit in 96 bits without rounding) for all
//! lanes at once; the remaining lanes, if any, are recomputed with the scalar implementation.
//!
//! For whole slices, the free functions in this module ([`add`], [`sub`], [`mul`], [`sum`],
//! [`to_f64`]) pick the best SIMD level at runtime and run the vector kernel over the slice.
//!
//! # Performance
//!
//! Measured on an AVX-512 x86-64 machine over 4096 element slices, relative to the equivalent
//! scalar loop:
//!
//! | operation                           | speed-up |
//! |-------------------------------------|----------|
//! | [`sum`]                             | 3.2-4.4x |
//! | [`add`] / [`sub`], equal scales     | 1.9x     |
//! | [`add`] / [`sub`], mixed scales     | 1.2x     |
//! | [`to_f64`]                          | 1.6x     |
//! | [`mul`]                             | 0.6-0.9x |
//! | lane-wise comparisons               | 0.5-1.0x |
//!
//! A decimal multiply needs nine 32x32-bit partial products per lane, whereas the scalar code
//! multiplies 64-bit mantissas with a single 64x64->128-bit instruction; comparisons are
//! dominated by moving four or eight decimals into the vector layout. Both are provided for
//! completeness rather than speed.
//!
//! ```
//! use rust_decimal::simd::{self, DecimalX4};
//! use rust_decimal::Decimal;
//! use fearless_simd::{dispatch, Level};
//!
//! let prices = [Decimal::new(1999, 2), Decimal::new(500, 2), Decimal::new(-125, 2), Decimal::new(1, 0)];
//! let qty = [Decimal::new(3, 0), Decimal::new(10, 0), Decimal::new(4, 0), Decimal::new(25, 1)];
//!
//! let totals = dispatch!(Level::new(), s => {
//!     let p = DecimalX4::from_array(s, prices);
//!     let q = DecimalX4::from_array(s, qty);
//!     (p * q).to_array()
//! });
//! assert_eq!(totals[0], Decimal::new(5997, 2));
//!
//! // Slice helpers dispatch internally.
//! let mut out = [Decimal::ZERO; 4];
//! simd::mul(&prices, &qty, &mut out);
//! assert_eq!(out, totals);
//! assert_eq!(simd::sum(&prices), prices.iter().sum());
//! ```

// Trivial accessors on SIMD vectors gain nothing from being `const`.
#![allow(clippy::missing_const_for_fn)]

use crate::constants::{MAX_SCALE_U32, SCALE_SHIFT, SIGN_SHIFT};
use crate::Decimal;
use core::fmt;
use core::ops::{Add, Mul, Neg, Sub};
use fearless_simd::{f64x4, f64x8, mask64x4, mask64x8, prelude::*, u64x4, u64x8};

pub use fearless_simd::{Level, Simd};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::Avx2;

const LIMB: u64 = 0xFFFF_FFFF;

/// `10^n` for the scales at which `as_f64` takes its exact single-division path.
const POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20,
    1e21, 1e22,
];

/// Full 64-bit products of lanes that are below 2^32.
///
/// Masking the operands lets LLVM prove the upper halves are zero and select a 32x32->64
/// multiply (`vpmuludq`) for the generic 64-bit multiply. That covers AVX-512, but
/// `fearless_simd` implements the 64-bit multiply on AVX2 one lane at a time, so that level
/// calls the intrinsic directly.
#[inline(always)]
fn mul32_x4<S: Simd>(a: u64x4<S>, b: u64x4<S>) -> u64x4<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Level::Avx2(avx2) = a.simd.level() {
        let product = mul_epu32_avx2(
            avx2,
            u64x4::simd_from(avx2, a.to_array()),
            u64x4::simd_from(avx2, b.to_array()),
        );
        return u64x4::simd_from(a.simd, product.to_array());
    }
    (a & LIMB) * (b & LIMB)
}

/// [`mul32_x4`] for eight lanes.
#[inline(always)]
fn mul32_x8<S: Simd>(a: u64x8<S>, b: u64x8<S>) -> u64x8<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Level::Avx2(_) = a.simd.level() {
        let (a_lo, a_hi) = a.split();
        let (b_lo, b_hi) = b.split();
        return mul32_x4(a_lo, b_lo).combine(mul32_x4(a_hi, b_hi));
    }
    (a & LIMB) * (b & LIMB)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fearless_simd::kernel!(
    #[inline(always)]
    fn mul_epu32_avx2(avx2: Avx2, a: u64x4<Avx2>, b: u64x4<Avx2>) -> u64x4<Avx2> {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::_mm256_mul_epu32;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::_mm256_mul_epu32;
        _mm256_mul_epu32(a.into(), b.into()).simd_into(avx2)
    }
);

macro_rules! decimal_vector {
    ($(#[$doc:meta])* $name:ident, $lanes:literal, $u64s:ident, $mask:ident, $f64s:ident, $mul32:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub struct $name<S: Simd> {
            // 32-bit limbs of the 96-bit mantissa, each held in a 64-bit lane (upper half zero).
            l0: $u64s<S>,
            l1: $u64s<S>,
            l2: $u64s<S>,
            scale: $u64s<S>,
            neg: $mask<S>,
        }

        impl<S: Simd> $name<S> {
            /// The number of decimals held by this vector.
            pub const LANES: usize = $lanes;

            /// Loads the given decimals into a vector.
            #[inline(always)]
            pub fn from_array(simd: S, values: [Decimal; $lanes]) -> Self {
                let mut l0 = [0u64; $lanes];
                let mut l1 = [0u64; $lanes];
                let mut l2 = [0u64; $lanes];
                let mut scale = [0u64; $lanes];
                let mut neg = 0u64;
                for (i, d) in values.iter().enumerate() {
                    l0[i] = d.lo() as u64;
                    l1[i] = d.mid() as u64;
                    l2[i] = d.hi() as u64;
                    scale[i] = d.scale() as u64;
                    neg |= (d.is_sign_negative() as u64) << i;
                }
                Self {
                    l0: $u64s::simd_from(simd, l0),
                    l1: $u64s::simd_from(simd, l1),
                    l2: $u64s::simd_from(simd, l2),
                    scale: $u64s::simd_from(simd, scale),
                    neg: $mask::from_bitmask(simd, neg),
                }
            }

            /// Loads the first [`Self::LANES`] decimals of `values`.
            ///
            /// # Panics
            ///
            /// Panics if `values` holds fewer than [`Self::LANES`] elements.
            #[inline(always)]
            pub fn from_slice(simd: S, values: &[Decimal]) -> Self {
                let mut array = [Decimal::ZERO; $lanes];
                array.copy_from_slice(&values[..$lanes]);
                Self::from_array(simd, array)
            }

            /// Creates a vector with every lane set to `value`.
            #[inline(always)]
            pub fn splat(simd: S, value: Decimal) -> Self {
                Self {
                    l0: $u64s::splat(simd, value.lo() as u64),
                    l1: $u64s::splat(simd, value.mid() as u64),
                    l2: $u64s::splat(simd, value.hi() as u64),
                    scale: $u64s::splat(simd, value.scale() as u64),
                    neg: $mask::splat(simd, value.is_sign_negative()),
                }
            }

            /// Returns the decimals held by this vector.
            #[inline(always)]
            pub fn to_array(self) -> [Decimal; $lanes] {
                let l0 = self.l0.to_array();
                let l1 = self.l1.to_array();
                let l2 = self.l2.to_array();
                let scale = self.scale.to_array();
                let neg = self.neg.to_bitmask();
                let mut out = [Decimal::ZERO; $lanes];
                for (i, d) in out.iter_mut().enumerate() {
                    // Lanes always hold the exact bits of a valid Decimal (including a negative
                    // zero produced by negation), so they are reassembled without normalization.
                    *d = Decimal::from_parts_raw_unchecked(
                        l0[i] as u32,
                        l1[i] as u32,
                        l2[i] as u32,
                        ((scale[i] as u32) << SCALE_SHIFT) | (((neg >> i) as u32 & 1) << SIGN_SHIFT),
                    );
                }
                out
            }

            /// Stores the decimals into the first [`Self::LANES`] elements of `out`.
            ///
            /// # Panics
            ///
            /// Panics if `out` holds fewer than [`Self::LANES`] elements.
            #[inline(always)]
            pub fn store_slice(self, out: &mut [Decimal]) {
                out[..$lanes].copy_from_slice(&self.to_array());
            }

            /// Returns the SIMD token this vector was created with.
            #[inline(always)]
            pub fn simd(&self) -> S {
                self.l0.simd
            }

            /// Lanes whose value is zero (of any sign or scale).
            #[inline(always)]
            pub fn is_zero(self) -> $mask<S> {
                (self.l0 | self.l1 | self.l2).simd_eq(0)
            }

            /// Lanes whose sign bit is set. As with [`Decimal::is_sign_negative`], this includes
            /// a negative zero.
            #[inline(always)]
            pub fn is_sign_negative(self) -> $mask<S> {
                self.neg
            }

            /// The scale of each lane.
            #[inline(always)]
            pub fn scale(self) -> $u64s<S> {
                self.scale
            }

            /// Lane-wise [`Decimal::abs`].
            #[inline(always)]
            pub fn abs(self) -> Self {
                Self { neg: $mask::splat(self.simd(), false), ..self }
            }

            /// Picks each lane from `if_true` where `mask` is set and from `if_false` otherwise.
            #[inline(always)]
            pub fn select(mask: $mask<S>, if_true: Self, if_false: Self) -> Self {
                Self {
                    l0: mask.select(if_true.l0, if_false.l0),
                    l1: mask.select(if_true.l1, if_false.l1),
                    l2: mask.select(if_true.l2, if_false.l2),
                    scale: mask.select(if_true.scale, if_false.scale),
                    neg: mask.select(if_true.neg, if_false.neg),
                }
            }

            /// Lane-wise [`Decimal::checked_add`]: `None` if any lane overflows.
            #[inline(always)]
            pub fn checked_add(self, rhs: Self) -> Option<Self> {
                let (result, ok) = self.add_sub_fast(rhs, false);
                result.patch(ok, self, rhs, |a, b| a.checked_add(b))
            }

            /// Lane-wise [`Decimal::checked_sub`]: `None` if any lane overflows.
            #[inline(always)]
            pub fn checked_sub(self, rhs: Self) -> Option<Self> {
                let (result, ok) = self.add_sub_fast(rhs, true);
                result.patch(ok, self, rhs, |a, b| a.checked_sub(b))
            }

            /// Lane-wise [`Decimal::checked_mul`]: `None` if any lane overflows.
            #[inline(always)]
            pub fn checked_mul(self, rhs: Self) -> Option<Self> {
                let (result, ok) = self.mul_fast(rhs);
                result.patch(ok, self, rhs, |a, b| a.checked_mul(b))
            }

            /// Lanes where `self == rhs` (numerically, as [`Decimal`]'s `PartialEq`).
            #[inline(always)]
            pub fn simd_eq(self, rhs: Self) -> $mask<S> {
                self.compare(rhs).1
            }

            /// Lanes where `self < rhs`.
            #[inline(always)]
            pub fn simd_lt(self, rhs: Self) -> $mask<S> {
                self.compare(rhs).0
            }

            /// Lanes where `self <= rhs`.
            #[inline(always)]
            pub fn simd_le(self, rhs: Self) -> $mask<S> {
                let (lt, eq) = self.compare(rhs);
                lt | eq
            }

            /// Lanes where `self > rhs`.
            #[inline(always)]
            pub fn simd_gt(self, rhs: Self) -> $mask<S> {
                rhs.compare(self).0
            }

            /// Lanes where `self >= rhs`.
            #[inline(always)]
            pub fn simd_ge(self, rhs: Self) -> $mask<S> {
                let (gt, eq) = rhs.compare(self);
                gt | eq
            }

            /// Lane-wise [`Decimal::min`] (returns the `self` lane when the values compare equal).
            #[inline(always)]
            pub fn min(self, rhs: Self) -> Self {
                Self::select(self.simd_gt(rhs), rhs, self)
            }

            /// Lane-wise [`Decimal::max`] (returns the `self` lane when the values compare equal).
            #[inline(always)]
            pub fn max(self, rhs: Self) -> Self {
                Self::select(self.simd_lt(rhs), rhs, self)
            }

            /// Lane-wise [`Decimal::to_f64`]; bit-for-bit identical to the scalar conversion.
            #[inline(always)]
            pub fn to_f64(self) -> $f64s<S> {
                let simd = self.simd();
                // The scalar conversion is a single correctly rounded division whenever the
                // mantissa fits in 53 bits and the scale is at most 22.
                let scale_ok = Self::lt(self.scale, $u64s::splat(simd, 23));
                let ok = (self.l2 | (self.l1 >> 21)).simd_eq(0) & scale_ok;
                let mantissa = self.l0 | (self.l1 << 32);
                let scale = scale_ok.select(self.scale, $u64s::splat(simd, 22)).to_array();
                let divisor = $f64s::from_fn(simd, |i| POW10_F64[scale[i] as usize]);
                let magnitude: $f64s<S> = mantissa.to_float::<$f64s<S>>() / divisor;
                let value = self.neg.select(-magnitude, magnitude);
                if ok.all_true() {
                    return value;
                }
                let bits = ok.to_bitmask();
                let decimals = self.to_array();
                let mut out = value.to_array();
                for i in 0..$lanes {
                    if (bits >> i) & 1 == 0 {
                        out[i] = decimals[i].as_f64();
                    }
                }
                $f64s::simd_from(simd, out)
            }

            /// Replaces the lanes not set in `ok` with the scalar result of `f`.
            #[inline(always)]
            fn or_scalar(self, ok: $mask<S>, lhs: Self, rhs: Self, f: impl Fn(Decimal, Decimal) -> Decimal) -> Self {
                if ok.all_true() {
                    return self;
                }
                Self::scalar_lanes(self, ok.to_bitmask(), lhs, rhs, f)
            }

            #[cold]
            #[inline(never)]
            fn scalar_lanes(self, ok: u64, lhs: Self, rhs: Self, f: impl Fn(Decimal, Decimal) -> Decimal) -> Self {
                let a = lhs.to_array();
                let b = rhs.to_array();
                let mut out = self.to_array();
                for i in 0..$lanes {
                    if (ok >> i) & 1 == 0 {
                        out[i] = f(a[i], b[i]);
                    }
                }
                Self::from_array(self.simd(), out)
            }

            /// Replaces the lanes not set in `ok` with the scalar result of `f`, or returns
            /// `None` if `f` does.
            #[inline(always)]
            fn patch(
                self,
                ok: $mask<S>,
                lhs: Self,
                rhs: Self,
                f: impl Fn(Decimal, Decimal) -> Option<Decimal>,
            ) -> Option<Self> {
                if ok.all_true() {
                    return Some(self);
                }
                Self::patch_slow(self, ok.to_bitmask(), lhs, rhs, f)
            }

            #[cold]
            #[inline(never)]
            fn patch_slow(
                self,
                ok: u64,
                lhs: Self,
                rhs: Self,
                f: impl Fn(Decimal, Decimal) -> Option<Decimal>,
            ) -> Option<Self> {
                let a = lhs.to_array();
                let b = rhs.to_array();
                let mut out = self.to_array();
                for i in 0..$lanes {
                    if (ok >> i) & 1 == 0 {
                        out[i] = f(a[i], b[i])?;
                    }
                }
                Some(Self::from_array(self.simd(), out))
            }

            /// `a < b` for lanes below 2^63, from the sign of `a - b`. (Unsigned 64-bit
            /// comparisons and min/max are emulated one lane at a time on AVX2.)
            #[inline(always)]
            fn lt(a: $u64s<S>, b: $u64s<S>) -> $mask<S> {
                ((a - b) >> 63).simd_eq(1)
            }

            /// `10^exp` for each lane, with `exp <= 9` so the result fits in 32 bits. Built from
            /// the binary digits of `exp` in registers rather than with a table lookup per lane.
            #[inline(always)]
            fn pow10(exp: $u64s<S>) -> $u64s<S> {
                let one = $u64s::splat(exp.simd, 1);
                let mut power = (exp & 1).simd_eq(0).select(one, $u64s::splat(exp.simd, 10));
                power = Self::mul32(power, (exp & 2).simd_eq(0).select(one, $u64s::splat(exp.simd, 100)));
                power = Self::mul32(power, (exp & 4).simd_eq(0).select(one, $u64s::splat(exp.simd, 10_000)));
                (exp & 8).simd_eq(0).select(power, Self::mul32(power, $u64s::splat(exp.simd, 100_000_000)))
            }

            /// Full 64-bit product of two vectors whose lanes are below 2^32.
            #[inline(always)]
            fn mul32(a: $u64s<S>, b: $u64s<S>) -> $u64s<S> {
                $mul32(a, b)
            }

            /// Multiplies each 96-bit mantissa by the matching `power` (< 2^32), returning four
            /// normalized limbs.
            #[inline(always)]
            fn mul_limbs(
                l0: $u64s<S>,
                l1: $u64s<S>,
                l2: $u64s<S>,
                power: $u64s<S>,
            ) -> [$u64s<S>; 4] {
                let t = Self::mul32(l0, power);
                let r0 = t & LIMB;
                let t = Self::mul32(l1, power) + (t >> 32);
                let r1 = t & LIMB;
                let t = Self::mul32(l2, power) + (t >> 32);
                [r0, r1, t & LIMB, t >> 32]
            }

            /// Brings both operands to the larger of their two scales, returning the aligned
            /// 128-bit magnitudes as four limbs each, the common scale, and the lanes where the
            /// alignment was exact (scale difference of at most nine digits).
            #[inline(always)]
            fn align(self, rhs: Self) -> ([$u64s<S>; 4], [$u64s<S>; 4], $u64s<S>, $mask<S>) {
                let simd = self.simd();
                let zero = $u64s::splat(simd, 0);
                let self_smaller = Self::lt(self.scale, rhs.scale);
                let scale = self_smaller.select(rhs.scale, self.scale);
                if self.scale.simd_eq(rhs.scale).all_true() {
                    return (
                        [self.l0, self.l1, self.l2, zero],
                        [rhs.l0, rhs.l1, rhs.l2, zero],
                        scale,
                        $mask::splat(simd, true),
                    );
                }
                // One of the two differences is zero.
                let diff = (scale - self.scale) | (scale - rhs.scale);
                let ok = Self::lt(diff, $u64s::splat(simd, 10));
                let power = Self::pow10(ok.select(diff, $u64s::splat(simd, 9)));
                let small = Self::select(self_smaller, self, rhs);
                let big = Self::select(self_smaller, rhs, self);
                let scaled = Self::mul_limbs(small.l0, small.l1, small.l2, power);
                let big = [big.l0, big.l1, big.l2, zero];
                let mut a = scaled;
                let mut b = big;
                for k in 0..4 {
                    a[k] = self_smaller.select(scaled[k], big[k]);
                    b[k] = self_smaller.select(big[k], scaled[k]);
                }
                (a, b, scale, ok)
            }

            /// `a - b` over four limbs, returning the normalized limbs and the lanes that
            /// borrowed out of the top limb (i.e. where `a < b`).
            #[inline(always)]
            fn sub_limbs(a: [$u64s<S>; 4], b: [$u64s<S>; 4]) -> ([$u64s<S>; 4], $mask<S>) {
                let d = a[0] - b[0];
                let r0 = d & LIMB;
                let d = a[1] - b[1] - (d >> 63);
                let r1 = d & LIMB;
                let d = a[2] - b[2] - (d >> 63);
                let r2 = d & LIMB;
                let d = a[3] - b[3] - (d >> 63);
                let borrow = (d >> 63).simd_eq(1);
                ([r0, r1, r2, d & LIMB], borrow)
            }

            /// Vector part of add/sub: the result for every lane plus the lanes that are exact.
            #[inline(always)]
            fn add_sub_fast(self, rhs: Self, subtract: bool) -> (Self, $mask<S>) {
                let simd = self.simd();
                let (a, b, scale, aligned) = self.align(rhs);

                let s = a[0] + b[0];
                let s0 = s & LIMB;
                let s = a[1] + b[1] + (s >> 32);
                let s1 = s & LIMB;
                let s = a[2] + b[2] + (s >> 32);
                let s2 = s & LIMB;
                let s3 = a[3] + b[3] + (s >> 32);

                let (d_ab, a_lt_b) = Self::sub_limbs(a, b);
                let (d_ba, _) = Self::sub_limbs(b, a);

                let effective_sub = self.neg ^ rhs.neg ^ $mask::splat(simd, subtract);
                let r0 = effective_sub.select(a_lt_b.select(d_ba[0], d_ab[0]), s0);
                let r1 = effective_sub.select(a_lt_b.select(d_ba[1], d_ab[1]), s1);
                let r2 = effective_sub.select(a_lt_b.select(d_ba[2], d_ab[2]), s2);
                let r3 = effective_sub.select(a_lt_b.select(d_ba[3], d_ab[3]), s3);
                let result_zero = (r0 | r1 | r2).simd_eq(0);
                // A zero result is always positive.
                let neg = (self.neg ^ (effective_sub & a_lt_b)) & !result_zero;
                let computed = Self { l0: r0, l1: r1, l2: r2, scale, neg };

                // x + 0 == x and 0 + x == x (0 - x == -x) keep the operand as is, scale included.
                let self_zero = self.is_zero();
                let rhs_zero = rhs.is_zero();
                let rhs_adjusted = if subtract { Self { neg: rhs.neg ^ !rhs_zero, ..rhs } } else { rhs };
                let result = Self::select(self_zero, rhs_adjusted, Self::select(rhs_zero, self, computed));
                let ok = (aligned & r3.simd_eq(0)) | self_zero | rhs_zero;
                (result, ok)
            }

            /// Vector part of mul: the result for every lane plus the lanes that are exact.
            #[inline(always)]
            fn mul_fast(self, rhs: Self) -> (Self, $mask<S>) {
                let simd = self.simd();
                let (a0, a1, a2) = (self.l0, self.l1, self.l2);
                let (b0, b1, b2) = (rhs.l0, rhs.l1, rhs.l2);
                // Schoolbook multiplication with the 32-bit halves of each partial product
                // accumulated in separate columns, so no column can overflow 64 bits.
                let p00 = Self::mul32(a0, b0);
                let p01 = Self::mul32(a0, b1);
                let p10 = Self::mul32(a1, b0);
                let p02 = Self::mul32(a0, b2);
                let p11 = Self::mul32(a1, b1);
                let p20 = Self::mul32(a2, b0);
                let p12 = Self::mul32(a1, b2);
                let p21 = Self::mul32(a2, b1);
                let p22 = Self::mul32(a2, b2);

                let c1 = (p00 >> 32) + (p01 & LIMB) + (p10 & LIMB);
                let c2 = (p01 >> 32) + (p10 >> 32) + (p02 & LIMB) + (p11 & LIMB) + (p20 & LIMB) + (c1 >> 32);
                let c3 = (p02 >> 32) + (p11 >> 32) + (p20 >> 32) + (p12 & LIMB) + (p21 & LIMB) + (c2 >> 32);
                let high = c3 | p12 | p21 | p22;

                let scale = self.scale + rhs.scale;
                let any_zero = self.is_zero() | rhs.is_zero();
                let ok = (high.simd_eq(0) & Self::lt(scale, $u64s::splat(simd, MAX_SCALE_U32 as u64 + 1))) | any_zero;

                let zero = $u64s::splat(simd, 0);
                let result = Self {
                    l0: any_zero.select(zero, p00 & LIMB),
                    l1: any_zero.select(zero, c1 & LIMB),
                    l2: any_zero.select(zero, c2 & LIMB),
                    scale: any_zero.select(zero, scale),
                    neg: (self.neg ^ rhs.neg) & !any_zero,
                };
                (result, ok)
            }

            /// Returns the lanes where `self < rhs` and where `self == rhs`.
            #[inline(always)]
            fn compare(self, rhs: Self) -> ($mask<S>, $mask<S>) {
                let (a, b, _, aligned) = self.align(rhs);
                let (_, a_lt_b) = Self::sub_limbs(a, b);
                let mags_eq = ((a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3])).simd_eq(0);
                let a_gt_b = !(a_lt_b | mags_eq);

                let self_zero = self.is_zero();
                let rhs_zero = rhs.is_zero();
                let both_zero = self_zero & rhs_zero;
                let signs_differ = self.neg ^ rhs.neg;
                // Same sign: compare magnitudes (reversed when negative). Different signs: the
                // negative one is smaller. Two zeros are equal whatever their signs.
                let same_sign_lt = self.neg.select(a_gt_b, a_lt_b);
                let lt = signs_differ.select(self.neg, same_sign_lt) & !both_zero;
                let eq = both_zero | (mags_eq & !signs_differ);

                // With a zero operand the magnitude comparison is right even if the alignment
                // was clamped.
                let ok = aligned | self_zero | rhs_zero;
                if ok.all_true() {
                    return (lt, eq);
                }
                Self::compare_slow(self, rhs, ok.to_bitmask(), lt, eq)
            }

            #[cold]
            #[inline(never)]
            fn compare_slow(self, rhs: Self, ok: u64, lt: $mask<S>, eq: $mask<S>) -> ($mask<S>, $mask<S>) {
                let a = self.to_array();
                let b = rhs.to_array();
                let mut lt = lt;
                let mut eq = eq;
                for i in 0..$lanes {
                    if (ok >> i) & 1 == 0 {
                        let ord = a[i].cmp(&b[i]);
                        lt.set(i, ord.is_lt());
                        eq.set(i, ord.is_eq());
                    }
                }
                (lt, eq)
            }
        }

        impl<S: Simd> fmt::Debug for $name<S> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($name)).field(&self.to_array()).finish()
            }
        }

        impl<S: Simd> Add for $name<S> {
            type Output = Self;

            /// Lane-wise `+`.
            ///
            /// # Panics
            ///
            /// Panics if any lane overflows, like [`Decimal`]'s `+`.
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                let (result, ok) = self.add_sub_fast(rhs, false);
                result.or_scalar(ok, self, rhs, |a, b| a + b)
            }
        }

        impl<S: Simd> Sub for $name<S> {
            type Output = Self;

            /// Lane-wise `-`.
            ///
            /// # Panics
            ///
            /// Panics if any lane overflows, like [`Decimal`]'s `-`.
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                let (result, ok) = self.add_sub_fast(rhs, true);
                result.or_scalar(ok, self, rhs, |a, b| a - b)
            }
        }

        impl<S: Simd> Mul for $name<S> {
            type Output = Self;

            /// Lane-wise `*`.
            ///
            /// # Panics
            ///
            /// Panics if any lane overflows, like [`Decimal`]'s `*`.
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                let (result, ok) = self.mul_fast(rhs);
                result.or_scalar(ok, self, rhs, |a, b| a * b)
            }
        }

        impl<S: Simd> Neg for $name<S> {
            type Output = Self;

            /// Lane-wise negation: flips the sign bit, like [`Decimal`]'s `-x`.
            #[inline(always)]
            fn neg(self) -> Self {
                Self { neg: !self.neg, ..self }
            }
        }
    };
}

decimal_vector!(
    /// Four [`Decimal`] values processed together. See the [module documentation](self).
    DecimalX4,
    4,
    u64x4,
    mask64x4,
    f64x4,
    mul32_x4
);

decimal_vector!(
    /// Eight [`Decimal`] values processed together. See the [module documentation](self).
    DecimalX8,
    8,
    u64x8,
    mask64x8,
    f64x8,
    mul32_x8
);

/// The SIMD level used by the slice functions in this module.
#[inline]
fn level() -> Level {
    #[cfg(feature = "std")]
    {
        Level::new()
    }
    #[cfg(not(feature = "std"))]
    {
        Level::baseline()
    }
}

/// Applies a lane-wise binary operation to whole slices, four lanes at a time. `fast` returns
/// the vector result and the lanes it computed exactly; chunks with any other lane are
/// recomputed with `scalar`.
#[inline(always)]
fn binary_kernel<S: Simd>(
    simd: S,
    a: &[Decimal],
    b: &[Decimal],
    out: &mut [Decimal],
    fast: impl Fn(DecimalX4<S>, DecimalX4<S>) -> (DecimalX4<S>, mask64x4<S>),
    scalar: impl Fn(Decimal, Decimal) -> Decimal,
) {
    assert!(
        a.len() == b.len() && a.len() == out.len(),
        "slices must have the same length"
    );
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    let mut out_chunks = out.chunks_exact_mut(4);
    for ((a, b), out) in (&mut a_chunks).zip(&mut b_chunks).zip(&mut out_chunks) {
        let (result, ok) = fast(DecimalX4::from_slice(simd, a), DecimalX4::from_slice(simd, b));
        if ok.all_true() {
            result.store_slice(out);
        } else {
            scalar_chunk(a, b, out, &scalar);
        }
    }
    scalar_chunk(
        a_chunks.remainder(),
        b_chunks.remainder(),
        out_chunks.into_remainder(),
        &scalar,
    );
}

#[cold]
#[inline(never)]
fn scalar_chunk(a: &[Decimal], b: &[Decimal], out: &mut [Decimal], scalar: &impl Fn(Decimal, Decimal) -> Decimal) {
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        *out = scalar(*a, *b);
    }
}

/// Element-wise addition: `out[i] = a[i] + b[i]`, using SIMD where available.
///
/// # Panics
///
/// Panics if the slices have different lengths, or if an addition overflows (like `+`).
pub fn add(a: &[Decimal], b: &[Decimal], out: &mut [Decimal]) {
    fearless_simd::dispatch!(level(), s => binary_kernel(s, a, b, out, |x, y| x.add_sub_fast(y, false), |x, y| x + y))
}

/// Element-wise subtraction: `out[i] = a[i] - b[i]`, using SIMD where available.
///
/// # Panics
///
/// Panics if the slices have different lengths, or if a subtraction overflows (like `-`).
pub fn sub(a: &[Decimal], b: &[Decimal], out: &mut [Decimal]) {
    fearless_simd::dispatch!(level(), s => binary_kernel(s, a, b, out, |x, y| x.add_sub_fast(y, true), |x, y| x - y))
}

/// Element-wise multiplication: `out[i] = a[i] * b[i]`, using SIMD where available.
///
/// Note that this is currently slower than a scalar loop on x86-64 (see the
/// [module documentation](self#performance)).
///
/// # Panics
///
/// Panics if the slices have different lengths, or if a multiplication overflows (like `*`).
pub fn mul(a: &[Decimal], b: &[Decimal], out: &mut [Decimal]) {
    fearless_simd::dispatch!(level(), s => binary_kernel(s, a, b, out, |x, y| x.mul_fast(y), |x, y| x * y))
}

/// Element-wise conversion: `out[i] = a[i].to_f64()`, bit-for-bit identical to
/// [`Decimal::to_f64`](num_traits::ToPrimitive::to_f64).
///
/// # Panics
///
/// Panics if the slices have different lengths.
pub fn to_f64(values: &[Decimal], out: &mut [f64]) {
    #[inline(always)]
    fn kernel<S: Simd>(simd: S, values: &[Decimal], out: &mut [f64]) {
        assert_eq!(values.len(), out.len(), "slices must have the same length");
        let mut chunks = values.chunks_exact(4);
        let mut out_chunks = out.chunks_exact_mut(4);
        for (v, o) in (&mut chunks).zip(&mut out_chunks) {
            DecimalX4::from_slice(simd, v).to_f64().store_slice(o);
        }
        for (v, o) in chunks.remainder().iter().zip(out_chunks.into_remainder()) {
            *o = v.as_f64();
        }
    }
    fearless_simd::dispatch!(level(), s => kernel(s, values, out))
}

/// Sums a slice of decimals, using SIMD where available.
///
/// The terms are accumulated exactly (in wide integer lanes, without rounding), and the result
/// is numerically equal to `values.iter().sum()` whenever that sequential sum does not overflow
/// or round an intermediate result. The result has the largest scale of the non-zero terms.
///
/// Inputs the vector kernel does not cover (non-zero terms whose scales differ by more than nine
/// digits, an exact sum that does not fit in 96 bits, or an exact sum of zero) are summed
/// with the sequential scalar implementation, so it panics on overflow like
/// [`Sum`](core::iter::Sum).
pub fn sum(values: &[Decimal]) -> Decimal {
    match fearless_simd::dispatch!(level(), s => sum_kernel(s, values)) {
        Some(sum) => sum,
        None => values.iter().sum(),
    }
}

/// Number of vectors accumulated before the lane accumulators are folded into scalar totals.
/// Each addend limb is below 2^32, so 2^31 additions cannot overflow a 64-bit lane.
const SUM_BLOCK: usize = 1 << 31;

#[inline(always)]
fn sum_kernel<S: Simd>(simd: S, values: &[Decimal]) -> Option<Decimal> {
    // The target scale is the largest scale of the non-zero terms (zero terms are skipped by
    // scalar addition, scale and all).
    let mut max_scale = 0;
    let mut min_scale = u32::MAX;
    for d in values {
        if !d.is_zero() {
            let scale = d.scale();
            max_scale = max_scale.max(scale);
            min_scale = min_scale.min(scale);
        }
    }
    if min_scale == u32::MAX || max_scale - min_scale > 9 {
        return None;
    }

    let target = u64x4::splat(simd, max_scale as u64);
    let zero = u64x4::splat(simd, 0);
    // Exact totals of the positive and the negative terms, as 32-bit limbs (least significant
    // first) that have not been normalized yet.
    let mut positive = [0u128; 4];
    let mut negative = [0u128; 4];

    let mut chunks = values.chunks_exact(4);
    let tail = chunks.remainder();
    let tail = {
        let mut padded = [Decimal::ZERO; 4];
        padded[..tail.len()].copy_from_slice(tail);
        padded
    };
    let mut remaining_vectors = values.len() / 4 + 1;
    let mut tail_done = false;
    while remaining_vectors > 0 {
        let block = remaining_vectors.min(SUM_BLOCK);
        remaining_vectors -= block;
        let mut pos = [zero; 4];
        let mut neg = [zero; 4];
        for _ in 0..block {
            let v = match chunks.next() {
                Some(chunk) => DecimalX4::from_slice(simd, chunk),
                None if !tail_done => {
                    tail_done = true;
                    DecimalX4::from_array(simd, tail)
                }
                None => break,
            };
            // Every non-zero lane is within nine digits of the target scale. Zero lanes may have
            // any scale, so they are treated as already being at the target.
            let diff = target - v.is_zero().select(target, v.scale);
            let limbs = if diff.simd_eq(0).all_true() {
                [v.l0, v.l1, v.l2, zero]
            } else {
                let power = DecimalX4::pow10(diff);
                DecimalX4::mul_limbs(v.l0, v.l1, v.l2, power)
            };
            for k in 0..4 {
                pos[k] += v.neg.select(zero, limbs[k]);
                neg[k] += v.neg.select(limbs[k], zero);
            }
        }
        for k in 0..4 {
            positive[k] += pos[k].as_slice().iter().map(|&x| x as u128).sum::<u128>();
            negative[k] += neg[k].as_slice().iter().map(|&x| x as u128).sum::<u128>();
        }
    }

    let positive = normalize_limbs(positive);
    let negative = normalize_limbs(negative);
    let (magnitude, is_negative) = if !lt_wide(&positive, &negative) {
        (sub_wide(positive, negative), false)
    } else {
        (sub_wide(negative, positive), true)
    };
    if magnitude[3..].iter().any(|&l| l != 0) || magnitude[..3].iter().all(|&l| l == 0) {
        return None;
    }
    Some(Decimal::from_parts(
        magnitude[0],
        magnitude[1],
        magnitude[2],
        is_negative,
        max_scale,
    ))
}

/// Carries unnormalized 32-bit limb sums into a normalized little-endian 256-bit number.
#[inline]
fn normalize_limbs(limbs: [u128; 4]) -> [u32; 8] {
    let mut out = [0u32; 8];
    let mut carry = 0u128;
    for (i, slot) in out.iter_mut().enumerate() {
        let t = carry + limbs.get(i).copied().unwrap_or(0);
        *slot = t as u32;
        carry = t >> 32;
    }
    out
}

/// `a < b` for little-endian limb arrays.
#[inline]
fn lt_wide(a: &[u32; 8], b: &[u32; 8]) -> bool {
    a.iter().rev().lt(b.iter().rev())
}

/// `a - b` for little-endian limb arrays with `a >= b`.
#[inline]
fn sub_wide(a: [u32; 8], b: [u32; 8]) -> [u32; 8] {
    let mut out = [0u32; 8];
    let mut borrow = 0u64;
    for i in 0..8 {
        let d = (a[i] as u64).wrapping_sub(b[i] as u64).wrapping_sub(borrow);
        out[i] = d as u32;
        borrow = d >> 63;
    }
    out
}
