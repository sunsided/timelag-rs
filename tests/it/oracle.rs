//! Property tests that compare [`lag_matrix`] and [`lag_matrix_2d`] with a naive reference.
//!
//! The reference computes each output element on its own from its definition. It has no
//! shared offsets or slice copies, so it does not share the failure modes of the real code.

use proptest::prelude::*;
use timelag::{LagError, MatrixLayout, lag_matrix, lag_matrix_2d};

/// The value that fills lagged gaps and stride padding.
const FILL: i32 = -1;

/// The arguments for one call of [`lag_matrix_2d`], with valid lags only.
#[derive(Debug, Clone)]
struct Case {
    /// The number of time series. Always at least 1.
    series_count: usize,
    /// The length of each time series. Always at least 1.
    series_length: usize,
    /// The flat data, `series_count * series_length` values in the order the layout selects.
    data: Vec<i32>,
    /// The lags, each in `0..=series_length`. Never empty.
    lags: Vec<usize>,
    /// The padding to add to the minimum row stride, or `None` for stride `0` (the default).
    extra_stride: Option<usize>,
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "test oracle: case() bounds every size to at most 48 values, so no sum or product overflows"
)]
impl Case {
    /// Returns the smallest valid row stride for `layout`.
    fn min_stride(&self, layout: Layout) -> usize {
        match layout {
            Layout::RowMajor => self.series_length,
            Layout::ColumnMajor => self.series_count * self.lags.len(),
        }
    }

    /// Returns the row stride that the case sends to the function under test.
    fn stride_argument(&self, layout: Layout) -> usize {
        self.extra_stride
            .map_or(0, |extra| self.min_stride(layout) + extra)
    }

    /// Returns the row stride that the result must have.
    fn expected_stride(&self, layout: Layout) -> usize {
        self.min_stride(layout) + self.extra_stride.unwrap_or(0)
    }
}

/// The matrix layout, without the series length that [`MatrixLayout`] carries.
#[derive(Debug, Clone, Copy)]
enum Layout {
    /// Each series is one row of the data. See [`MatrixLayout::RowMajor`].
    RowMajor,
    /// Each series is one column of the data. See [`MatrixLayout::ColumnMajor`].
    ColumnMajor,
}

impl Layout {
    /// Returns the [`MatrixLayout`] for series of length `series_length`.
    fn with_length(self, series_length: usize) -> MatrixLayout {
        match self {
            Layout::RowMajor => MatrixLayout::RowMajor(series_length),
            Layout::ColumnMajor => MatrixLayout::ColumnMajor(series_length),
        }
    }
}

/// Returns the value of series `series` at time `time`, read from `case.data` in `layout` order.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test oracle: case() bounds every size to at most 48 values, so no sum or product overflows"
)]
fn source(case: &Case, layout: Layout, series: usize, time: usize) -> i32 {
    match layout {
        Layout::RowMajor => case.data[series * case.series_length + time],
        Layout::ColumnMajor => case.data[time * case.series_count + series],
    }
}

/// Returns the value of series `series` at time `time`, shifted by `lag`, or [`FILL`] in the gap.
fn lagged(case: &Case, layout: Layout, series: usize, time: usize, lag: usize) -> i32 {
    time.checked_sub(lag)
        .map_or(FILL, |shifted| source(case, layout, series, shifted))
}

/// Computes the expected flat output of [`lag_matrix_2d`] one element at a time.
///
/// Row-major output has one row per lag and series, and one column per time step.
/// Column-major output has one row per time step, and one column per lag and series.
/// Positions after the logical columns, up to the row stride, hold [`FILL`].
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test oracle: case() bounds every size to at most 48 values, so no sum or product overflows"
)]
fn reference(case: &Case, layout: Layout) -> Vec<i32> {
    let stride = case.expected_stride(layout);
    let (rows, cols) = match layout {
        Layout::RowMajor => (case.series_count * case.lags.len(), case.series_length),
        Layout::ColumnMajor => (case.series_length, case.series_count * case.lags.len()),
    };

    let mut out = vec![FILL; rows * stride];
    for row in 0..rows {
        for col in 0..cols {
            let (set, series, time) = match layout {
                Layout::RowMajor => (row / case.series_count, row % case.series_count, col),
                Layout::ColumnMajor => (col / case.series_count, col % case.series_count, row),
            };
            out[row * stride + col] = lagged(case, layout, series, time, case.lags[set]);
        }
    }

    out
}

/// Generates a [`Case`] with up to 4 series of up to 12 values and up to 6 lags.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test oracle: case() bounds every size to at most 48 values, so no sum or product overflows"
)]
fn case() -> impl Strategy<Value = Case> {
    (1..=4usize, 1..=12usize)
        .prop_flat_map(|(series_count, series_length)| {
            (
                Just(series_count),
                Just(series_length),
                prop::collection::vec(any::<i32>(), series_count * series_length),
                prop::collection::vec(0..=series_length, 1..=6),
                prop::option::of(0..=3usize),
            )
        })
        .prop_map(
            |(series_count, series_length, data, lags, extra_stride)| Case {
                series_count,
                series_length,
                data,
                lags,
                extra_stride,
            },
        )
}

/// Generates either layout.
fn layout() -> impl Strategy<Value = Layout> {
    prop_oneof![Just(Layout::RowMajor), Just(Layout::ColumnMajor)]
}

proptest! {
    /// [`lag_matrix_2d`] matches the reference for every valid input, in both layouts.
    #[test]
    fn lag_matrix_2d_matches_reference(case in case(), layout in layout()) {
        let matrix = lag_matrix_2d(
            &case.data,
            layout.with_length(case.series_length),
            case.lags.clone(),
            FILL,
            case.stride_argument(layout),
        )
        .expect("the case has valid lags and a valid stride");

        prop_assert_eq!(matrix.row_stride(), case.expected_stride(layout));
        prop_assert_eq!(matrix.series_count(), case.series_count);
        prop_assert_eq!(matrix.num_lags(), case.lags.len());
        prop_assert_eq!(matrix.into_vec(), reference(&case, layout));
    }

    /// [`lag_matrix`] matches the reference for a single row-major series.
    #[test]
    fn lag_matrix_matches_reference(case in case()) {
        let case = Case {
            series_count: 1,
            data: case.data[..case.series_length].to_vec(),
            ..case
        };

        let matrix = lag_matrix(
            &case.data,
            case.lags.clone(),
            FILL,
            case.stride_argument(Layout::RowMajor),
        )
        .expect("the case has valid lags and a valid stride");

        prop_assert_eq!(matrix.into_vec(), reference(&case, Layout::RowMajor));
    }

    /// A lag larger than the series length gives an error, not a panic.
    #[test]
    fn lag_beyond_length_is_an_error(case in case(), layout in layout(), excess in 1..=8usize) {
        let mut lags = case.lags.clone();
        lags.push(case.series_length.saturating_add(excess));

        let result = lag_matrix_2d(
            &case.data,
            layout.with_length(case.series_length),
            lags,
            FILL,
            0,
        );

        prop_assert_eq!(result, Err(LagError::LagExceedsValueCount));
    }

    /// A row stride below the minimum gives an error, not a panic.
    #[test]
    fn too_small_stride_is_an_error(case in case(), layout in layout()) {
        let min = case.min_stride(layout);
        prop_assume!(min > 1);

        let result = lag_matrix_2d(
            &case.data,
            layout.with_length(case.series_length),
            case.lags.clone(),
            FILL,
            min.saturating_sub(1),
        );

        prop_assert_eq!(result, Err(LagError::InvalidStride));
    }
}
