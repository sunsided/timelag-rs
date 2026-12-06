//! Fuzz target for [`timelag::lag_matrix_2d`].
//!
//! The target sends arbitrary data, layouts, lags and strides to the function. It fails when
//! the function panics, or when a successful result has an inconsistent shape.

#![no_main]
#![forbid(unsafe_code)]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use timelag::{LagMatrix, MatrixLayout, lag_matrix_2d};

/// The largest number of lags the target uses, to bound the output size.
const MAX_LAGS: usize = 16;

/// One fuzz input: the arguments for one call of [`lag_matrix_2d`].
#[derive(Debug, Arbitrary)]
struct Input {
    /// The flat data matrix.
    data: Vec<i16>,
    /// `true` selects [`MatrixLayout::RowMajor`], `false` selects [`MatrixLayout::ColumnMajor`].
    row_major: bool,
    /// The length of each time series. Small values keep the inputs fast.
    series_length: u8,
    /// The lags. The target uses at most [`MAX_LAGS`] of them.
    lags: Vec<u8>,
    /// The row stride. Zero selects the default stride of the layout.
    row_stride: u8,
}

impl Input {
    /// Returns the layout that this input selects.
    fn layout(&self) -> MatrixLayout {
        let series_length = usize::from(self.series_length);
        if self.row_major {
            MatrixLayout::RowMajor(series_length)
        } else {
            MatrixLayout::ColumnMajor(series_length)
        }
    }

    /// Returns the lags as `usize` values, at most [`MAX_LAGS`] of them.
    fn lags(&self) -> impl Iterator<Item = usize> + '_ {
        self.lags.iter().take(MAX_LAGS).map(|&lag| usize::from(lag))
    }
}

/// Checks that the shape properties of `matrix` agree with each other and with its data.
fn assert_consistent_shape(matrix: &LagMatrix<i16>) {
    let physical_rows = if matrix.is_row_major() {
        matrix.num_rows()
    } else {
        matrix.series_length()
    };

    assert_eq!(
        physical_rows.checked_mul(matrix.row_stride()),
        Some(matrix.len()),
        "the data length must be the physical rows times the row stride"
    );
    assert!(
        matrix.num_cols() <= matrix.row_stride(),
        "a row must fit into the row stride"
    );
    assert_eq!(
        matrix.num_rows().checked_mul(matrix.num_cols()),
        matrix
            .series_count()
            .checked_mul(matrix.num_lags())
            .and_then(|lagged| lagged.checked_mul(matrix.series_length())),
        "the logical shape must hold one copy of every series per lag"
    );
}

fuzz_target!(|input: Input| {
    let result = lag_matrix_2d(
        &input.data,
        input.layout(),
        input.lags(),
        0,
        usize::from(input.row_stride),
    );

    if let Ok(matrix) = result {
        assert_consistent_shape(&matrix);
    }
});
