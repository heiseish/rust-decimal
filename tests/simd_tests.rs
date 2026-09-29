//! Differential tests: every lane-wise operation must match the scalar `Decimal` operation
//! bit for bit, on every SIMD level available on the test machine.
#![cfg(feature = "simd")]

use fearless_simd::{dispatch, prelude::*, Level};
use rust_decimal::simd::{self, DecimalX4, DecimalX8};
use rust_decimal::Decimal;
use std::panic::{catch_unwind, AssertUnwindSafe};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    /// A decimal biased towards the interesting cases: zeros (including negative zero and
    /// non-zero scales), small mantissas, 64-bit and full 96-bit mantissas, and extreme scales.
    fn decimal(&mut self) -> Decimal {
        let bits = match self.below(8) {
            0 => 0,
            1 => 1 + self.below(8) as u32,
            2 | 3 => 1 + self.below(32) as u32,
            4 | 5 => 33 + self.below(32) as u32,
            _ => 65 + self.below(32) as u32,
        };
        let m: u128 = if bits == 0 {
            0
        } else {
            (((self.next() as u128) << 64) | self.next() as u128) >> (128 - bits)
        };
        let scale = match self.below(4) {
            0 => self.below(29) as u32,
            1 => 28 - self.below(3) as u32,
            _ => self.below(8) as u32,
        };
        let mut d = Decimal::from_parts(m as u32, (m >> 32) as u32, (m >> 64) as u32, self.below(2) == 1, scale);
        if m == 0 && self.below(2) == 1 {
            d = -d; // negative zero
        }
        d
    }
    /// Pairs frequently share a scale or are equal/opposite, to exercise those paths.
    fn pair(&mut self) -> (Decimal, Decimal) {
        let a = self.decimal();
        let b = match self.below(6) {
            0 => a,
            1 => -a,
            2 => {
                let b = self.decimal();
                Decimal::from_i128_with_scale(b.mantissa() % 1_000_000_000_000, a.scale())
            }
            _ => self.decimal(),
        };
        if self.below(2) == 0 {
            (a, b)
        } else {
            (b, a)
        }
    }
}

fn bits(d: Decimal) -> [u8; 16] {
    d.serialize()
}

fn levels() -> Vec<Level> {
    let mut levels = vec![Level::new()];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let level = Level::new();
        if let Some(t) = level.as_avx2() {
            levels.push(Level::Avx2(t));
        }
        if let Some(t) = level.as_sse4_2() {
            levels.push(Level::Sse4_2(t));
        }
        if let Some(t) = level.as_sse2() {
            levels.push(Level::Sse2(t));
        }
    }
    levels
}

thread_local!(static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// Runs `f`, returning `None` if it panics (without printing the expected panic).
fn scalar<T>(f: impl FnOnce() -> T) -> Option<T> {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !QUIET.with(|q| q.get()) {
                default(info)
            }
        }));
    });
    QUIET.with(|q| q.set(true));
    let result = catch_unwind(AssertUnwindSafe(f)).ok();
    QUIET.with(|q| q.set(false));
    result
}

macro_rules! check_vector {
    ($name:ident, $vec:ident, $lanes:literal) => {
        #[test]
        fn $name() {
            // The dispatched body is instantiated once per SIMD level, which makes for a large
            // stack frame in unoptimized builds.
            std::thread::Builder::new().stack_size(64 << 20).spawn(body).unwrap().join().unwrap();

            fn body() {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ $lanes);
            for level in levels() {
                for _ in 0..if cfg!(debug_assertions) { 2_000 } else { 20_000 } {
                    let mut a = [Decimal::ZERO; $lanes];
                    let mut b = [Decimal::ZERO; $lanes];
                    for i in 0..$lanes {
                        (a[i], b[i]) = rng.pair();
                    }
                    dispatch!(level, s => {
                        let va = $vec::from_array(s, a);
                        let vb = $vec::from_array(s, b);
                        assert_eq!(va.to_array().map(bits), a.map(bits));

                        // Panicking operators: either every lane matches or both panic.
                        let expect_add: Option<Vec<_>> = (0..$lanes).map(|i| scalar(|| a[i] + b[i])).collect();
                        let got_add = scalar(|| (va + vb).to_array());
                        assert_eq!(got_add.map(|r| r.map(bits).to_vec()), expect_add.map(|r| r.into_iter().map(bits).collect()), "add {a:?} {b:?}");
                        let expect_sub: Option<Vec<_>> = (0..$lanes).map(|i| scalar(|| a[i] - b[i])).collect();
                        let got_sub = scalar(|| (va - vb).to_array());
                        assert_eq!(got_sub.map(|r| r.map(bits).to_vec()), expect_sub.map(|r| r.into_iter().map(bits).collect()), "sub {a:?} {b:?}");
                        let expect_mul: Option<Vec<_>> = (0..$lanes).map(|i| scalar(|| a[i] * b[i])).collect();
                        let got_mul = scalar(|| (va * vb).to_array());
                        assert_eq!(got_mul.map(|r| r.map(bits).to_vec()), expect_mul.map(|r| r.into_iter().map(bits).collect()), "mul {a:?} {b:?}");

                        let checked: Option<Vec<_>> = (0..$lanes).map(|i| a[i].checked_add(b[i])).collect();
                        assert_eq!(va.checked_add(vb).map(|r| r.to_array().to_vec()), checked);
                        let checked: Option<Vec<_>> = (0..$lanes).map(|i| a[i].checked_sub(b[i])).collect();
                        assert_eq!(va.checked_sub(vb).map(|r| r.to_array().to_vec()), checked);
                        let checked: Option<Vec<_>> = (0..$lanes).map(|i| a[i].checked_mul(b[i])).collect();
                        assert_eq!(va.checked_mul(vb).map(|r| r.to_array().to_vec()), checked);

                        let (lt, le, gt, ge, eq) = (va.simd_lt(vb), va.simd_le(vb), va.simd_gt(vb), va.simd_ge(vb), va.simd_eq(vb));
                        let (min, max) = (va.min(vb).to_array(), va.max(vb).to_array());
                        let f = va.to_f64().to_array();
                        let (neg, abs, zero, sign) = ((-va).to_array(), va.abs().to_array(), va.is_zero(), va.is_sign_negative());
                        for i in 0..$lanes {
                            let (x, y) = (a[i], b[i]);
                            assert_eq!(lt.test(i), x < y, "lt {x:?} {y:?}");
                            assert_eq!(le.test(i), x <= y, "le {x:?} {y:?}");
                            assert_eq!(gt.test(i), x > y, "gt {x:?} {y:?}");
                            assert_eq!(ge.test(i), x >= y, "ge {x:?} {y:?}");
                            assert_eq!(eq.test(i), x == y, "eq {x:?} {y:?}");
                            assert_eq!(bits(min[i]), bits(x.min(y)), "min {x:?} {y:?}");
                            assert_eq!(bits(max[i]), bits(x.max(y)), "max {x:?} {y:?}");
                            assert_eq!(f[i].to_bits(), x.as_f64().to_bits(), "to_f64 {x:?}");
                            assert_eq!(bits(neg[i]), bits(-x));
                            assert_eq!(bits(abs[i]), bits(x.abs()));
                            assert_eq!(zero.test(i), x.is_zero());
                            assert_eq!(sign.test(i), x.is_sign_negative());
                        }
                    });
                }
            }
            }
        }
    };
}

check_vector!(decimal_x4_matches_scalar, DecimalX4, 4);
check_vector!(decimal_x8_matches_scalar, DecimalX8, 8);

#[test]
fn slice_ops_match_scalar() {
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);
    for len in [0usize, 1, 3, 4, 5, 8, 17, 64, 1001] {
        for _ in 0..50 {
            let (a, b): (Vec<_>, Vec<_>) = (0..len)
                .map(|_| {
                    // Keep values small enough that the operators do not overflow.
                    let (x, y) = rng.pair();
                    (
                        x.trunc_with_scale(x.scale().min(20)) / Decimal::from(1_000_000),
                        y.round_dp(8),
                    )
                })
                .unzip();
            let mut out = vec![Decimal::ZERO; len];
            simd::add(&a, &b, &mut out);
            assert!(out
                .iter()
                .zip(a.iter().zip(&b))
                .all(|(o, (x, y))| bits(*o) == bits(x + y)));
            simd::sub(&a, &b, &mut out);
            assert!(out
                .iter()
                .zip(a.iter().zip(&b))
                .all(|(o, (x, y))| bits(*o) == bits(x - y)));
            let small: Vec<_> = b.iter().map(|y| y.round_dp(2) % Decimal::from(1000)).collect();
            simd::mul(&a, &small, &mut out);
            assert!(out
                .iter()
                .zip(a.iter().zip(&small))
                .all(|(o, (x, y))| bits(*o) == bits(x * y)));
            let mut f = vec![0f64; len];
            simd::to_f64(&a, &mut f);
            assert!(f.iter().zip(&a).all(|(f, x)| f.to_bits() == x.as_f64().to_bits()));
        }
    }
}

#[test]
fn sum_matches_scalar() {
    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    let mut mismatched_scale = 0;
    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 100, 1000] {
        for round in 0..200 {
            let spread = round % 12;
            let base = rng.below(29 - spread as u64) as u32;
            let values: Vec<Decimal> = (0..len)
                .map(|_| {
                    let m = (rng.next() >> rng.below(64)) as i64 >> 1;
                    let scale = base + rng.below(spread as u64 + 1) as u32;
                    if rng.below(10) == 0 {
                        Decimal::new(0, scale)
                    } else {
                        Decimal::new(if rng.below(2) == 0 { m } else { -m }, scale)
                    }
                })
                .collect();
            let expected = scalar(|| values.iter().sum::<Decimal>());
            let got = scalar(|| simd::sum(&values));
            match (expected, got) {
                (Some(e), Some(g)) => {
                    assert_eq!(e, g, "{values:?}");
                    if bits(e) != bits(g) {
                        // Only the representation may differ (a sequential partial sum cancelled to
                        // zero and dropped its scale): the SIMD sum keeps the largest scale.
                        let max_nonzero_scale = values.iter().filter(|d| !d.is_zero()).map(|d| d.scale()).max();
                        assert_eq!(Some(g.scale()), max_nonzero_scale, "{values:?}");
                        mismatched_scale += 1;
                    }
                }
                (None, None) => {}
                (e, g) => panic!("scalar {e:?} vs simd {g:?} for {values:?}"),
            }
        }
    }
    // Representation differences are the rare exception.
    assert!(mismatched_scale < 20, "{mismatched_scale}");
    // Exact accumulation: the sequential sum of these values never overflows, and the result
    // matches bit for bit.
    let values = vec![Decimal::new(1999, 2); 10_001];
    assert_eq!(bits(simd::sum(&values)), bits(values.iter().sum()));
}
