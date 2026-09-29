//! Benchmarks for SIMD-related work: string formatting/parsing hot paths and (with the `simd`
//! feature) the lane-wise `DecimalX4`/`DecimalX8` types and slice kernels.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rust_decimal::Decimal;
use std::str::FromStr;

fn fmt_parse(c: &mut Criterion) {
    let values = [
        Decimal::from_str("0.01").unwrap(),
        Decimal::from_str("12345.6789").unwrap(),
        Decimal::from_str("-98765432109.87").unwrap(),
        Decimal::from_str("79228162514264337593543950335").unwrap(),
        Decimal::from_str("3.1415926535897932384626433832").unwrap(),
    ];
    for (i, v) in values.iter().enumerate() {
        c.bench_function(&format!("to_string_{i}"), |b| b.iter(|| black_box(*v).to_string()));
    }
    let strs = values.map(|v| v.to_string());
    for (i, s) in strs.iter().enumerate() {
        c.bench_function(&format!("parse_{i}"), |b| {
            b.iter(|| Decimal::from_str(black_box(s)).unwrap())
        });
    }
}

#[cfg(feature = "simd")]
fn simd_kernels(c: &mut Criterion) {
    use rust_decimal::simd;

    const N: usize = 4096;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Prices: 40-bit mantissas at scale 2 with random signs; quantities: small, scales 0..=3.
    let prices: Vec<Decimal> = (0..N)
        .map(|_| Decimal::from_i128_with_scale((next() >> 24) as i128 - (1 << 39), 2))
        .collect();
    let other: Vec<Decimal> = (0..N)
        .map(|_| Decimal::from_i128_with_scale((next() >> 24) as i128 - (1 << 39), 2))
        .collect();
    let mixed: Vec<Decimal> = (0..N)
        .map(|_| Decimal::from_i128_with_scale((next() >> 24) as i128 - (1 << 39), (next() % 7) as u32))
        .collect();
    let qty: Vec<Decimal> = (0..N)
        .map(|_| Decimal::from_i128_with_scale((next() % 100_000) as i128, (next() % 4) as u32))
        .collect();
    let mut out = vec![Decimal::ZERO; N];
    let mut floats = vec![0f64; N];

    let mut group = c.benchmark_group("simd_4096");
    group.bench_function("add/scalar", |b| {
        b.iter(|| {
            for ((o, x), y) in out.iter_mut().zip(black_box(&prices)).zip(&other) {
                *o = x + y;
            }
        })
    });
    group.bench_function("add/simd", |b| {
        b.iter(|| simd::add(black_box(&prices), &other, &mut out))
    });
    group.bench_function("add_mixed_scale/scalar", |b| {
        b.iter(|| {
            for ((o, x), y) in out.iter_mut().zip(black_box(&prices)).zip(&mixed) {
                *o = x + y;
            }
        })
    });
    group.bench_function("add_mixed_scale/simd", |b| {
        b.iter(|| simd::add(black_box(&prices), &mixed, &mut out))
    });
    group.bench_function("mul/scalar", |b| {
        b.iter(|| {
            for ((o, x), y) in out.iter_mut().zip(black_box(&prices)).zip(&qty) {
                *o = x * y;
            }
        })
    });
    group.bench_function("mul/simd", |b| b.iter(|| simd::mul(black_box(&prices), &qty, &mut out)));
    group.bench_function("sum/scalar", |b| b.iter(|| black_box(&prices).iter().sum::<Decimal>()));
    group.bench_function("sum/simd", |b| b.iter(|| simd::sum(black_box(&prices))));
    group.bench_function("to_f64/scalar", |b| {
        b.iter(|| {
            for (f, x) in floats.iter_mut().zip(black_box(&prices)) {
                *f = x.as_f64();
            }
        })
    });
    group.bench_function("to_f64/simd", |b| {
        b.iter(|| simd::to_f64(black_box(&prices), &mut floats))
    });
    group.finish();
}

#[cfg(not(feature = "simd"))]
fn simd_kernels(_: &mut Criterion) {}

criterion_group!(g, fmt_parse, simd_kernels);
criterion_main!(g);
