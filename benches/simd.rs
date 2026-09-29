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

criterion_group!(g, fmt_parse);
criterion_main!(g);
