//! Criterion benchmarks for [`lag_matrix`] and [`lag_matrix_2d`].
//!
//! Each benchmark returns the `Result` from its closure. Criterion keeps the value alive, so the
//! compiler cannot remove the call. The unit and property tests check the results.

use criterion::Criterion;
use std::hint::black_box;
use timelag::{MatrixLayout, lag_matrix, lag_matrix_2d};

/// One [`lag_matrix_2d`] benchmark: the name, data, layout, lags and row stride.
type Case<'a> = (&'a str, &'a [f64], MatrixLayout, &'a [usize], usize);

/// Benchmarks [`lag_matrix`] on a short series with different strides.
fn benchmark_lag_matrix(c: &mut Criterion) {
    let data = [42.0, 40.0, 38.0, 36.0];
    let lag = f64::INFINITY;

    for (name, stride) in [
        ("lag_matrix_0_to_3", 0),
        ("lag_matrix_stride_5", 5),
        ("lag_matrix_stride_8", 8),
    ] {
        c.bench_function(name, |b| {
            b.iter(|| lag_matrix(black_box(&data), black_box(0..=3), lag, black_box(stride)));
        });
    }
}

/// Benchmarks [`lag_matrix_2d`] on two short series, in both layouts.
fn benchmark_lag_matrix_2d(c: &mut Criterion) {
    let data_rowwise = [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
    let data_columnwise = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0];
    let lag = f64::INFINITY;

    let cases: [Case; 4] = [
        (
            "lag_matrix_2d_rowwise_stride_5",
            &data_rowwise,
            MatrixLayout::RowMajor(4),
            &[0, 1, 2, 3],
            5,
        ),
        (
            "lag_matrix_2d_rowwise_stride_7",
            &data_rowwise,
            MatrixLayout::RowMajor(4),
            &[1, 3, 2],
            7,
        ),
        (
            "lag_matrix_2d_columnwise_stride_9",
            &data_columnwise,
            MatrixLayout::ColumnMajor(4),
            &[0, 1, 2, 3],
            9,
        ),
        (
            "lag_matrix_2d_columnwise_stride_7",
            &data_columnwise,
            MatrixLayout::ColumnMajor(4),
            &[1, 3, 2],
            7,
        ),
    ];

    for (name, data, layout, lags, stride) in cases {
        c.bench_function(name, |b| {
            b.iter(|| {
                lag_matrix_2d(
                    black_box(data),
                    black_box(layout),
                    black_box(lags.iter().copied()),
                    lag,
                    black_box(stride),
                )
            });
        });
    }
}

/// Benchmarks [`lag_matrix_2d`] on one row-major series of 20 000 values with 1 000 lags.
fn benchmark_long_series(c: &mut Criterion) {
    let data: Vec<f64> = (0..20_000).map(f64::from).collect();
    let lag = f64::INFINITY;

    c.bench_function("lag_matrix_2d_long_series_rowwise", |b| {
        b.iter(|| {
            lag_matrix_2d(
                black_box(&data),
                black_box(MatrixLayout::RowMajor(20_000)),
                black_box(0..=999),
                lag,
                black_box(20_000),
            )
        });
    });
}

/// Runs every benchmark in this file with criterion's command-line flags.
///
/// A plain `main` replaces `criterion_group!` and `criterion_main!`, because those macros
/// generate functions without doc comments.
fn main() {
    let mut criterion = Criterion::default().configure_from_args();

    benchmark_lag_matrix(&mut criterion);
    benchmark_lag_matrix_2d(&mut criterion);
    benchmark_long_series(&mut criterion);
    criterion.final_summary();
}
