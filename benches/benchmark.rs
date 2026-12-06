//! Criterion benchmarks for [`lag_matrix`] and [`lag_matrix_2d`].

use criterion::Criterion;
use std::hint::black_box;
use timelag::{lag_matrix, lag_matrix_2d, MatrixLayout};

/// Benchmarks [`lag_matrix`] on a short series with different strides.
fn benchmark_lag_matrix(c: &mut Criterion) {
    let data = [42.0, 40.0, 38.0, 36.0];
    let lag = f64::INFINITY;

    c.bench_function("lag_matrix_0_to_3", |b| {
        b.iter(|| {
            let _ = lag_matrix(
                black_box(&data),
                black_box(0..=3),
                black_box(lag),
                black_box(0),
            )
            .unwrap();
        })
    });

    c.bench_function("lag_matrix_stride_5", |b| {
        b.iter(|| {
            let _ = lag_matrix(
                black_box(&data),
                black_box(0..=3),
                black_box(lag),
                black_box(5),
            )
            .unwrap();
        })
    });

    c.bench_function("lag_matrix_stride_8", |b| {
        b.iter(|| {
            let _ = lag_matrix(
                black_box(&data),
                black_box(0..=3),
                black_box(lag),
                black_box(8),
            )
            .unwrap();
        })
    });
}

/// Benchmarks [`lag_matrix_2d`] in both layouts, and on one long row-major series.
fn benchmark_lag_matrix_2d(c: &mut Criterion) {
    let data_rowwise = [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
    let data_columnwise = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0];
    let lag = f64::INFINITY;

    c.bench_function("lag_matrix_2d_rowwise_stride_5", |b| {
        b.iter(|| {
            let _ = lag_matrix_2d(
                black_box(&data_rowwise),
                black_box(MatrixLayout::RowMajor(4)),
                black_box(0..=3),
                black_box(lag),
                black_box(5),
            )
            .unwrap();
        })
    });

    c.bench_function("lag_matrix_2d_rowwise_stride_7", |b| {
        b.iter(|| {
            let _ = lag_matrix_2d(
                black_box(&data_rowwise),
                black_box(MatrixLayout::RowMajor(4)),
                black_box([1, 3, 2]),
                black_box(lag),
                black_box(5),
            )
            .unwrap();
        })
    });

    c.bench_function("lag_matrix_2d_columnwise_stride_9", |b| {
        b.iter(|| {
            let _ = lag_matrix_2d(
                black_box(&data_columnwise),
                black_box(MatrixLayout::ColumnMajor(4)),
                black_box(0..=3),
                black_box(lag),
                black_box(9),
            )
            .unwrap();
        })
    });

    c.bench_function("lag_matrix_2d_columnwise_stride_7", |b| {
        b.iter(|| {
            let _ = lag_matrix_2d(
                black_box(&data_columnwise),
                black_box(MatrixLayout::ColumnMajor(4)),
                black_box([1, 3, 2]),
                black_box(lag),
                black_box(7),
            )
            .unwrap();
        })
    });

    // Benchmark with a significantly longer series for lag_matrix_2d
    let long_data_rowwise: Vec<f64> = (0..20_000).map(|i| i as f64).collect();

    c.bench_function("lag_matrix_2d_long_series_rowwise", |b| {
        b.iter(|| {
            let _ = lag_matrix_2d(
                black_box(&long_data_rowwise),
                black_box(MatrixLayout::RowMajor(20_000)),
                black_box(0..=999),
                black_box(lag),
                black_box(20_000),
            )
            .unwrap();
        })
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
    criterion.final_summary();
}
