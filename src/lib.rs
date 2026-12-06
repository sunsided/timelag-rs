#![doc = include_str!("../README.md")]
// SPDX-FileCopyrightText: 2023 Markus Mayer
// SPDX-License-Identifier: EUPL-1.2

// only enables the `doc_cfg` feature when
// the `docsrs` configuration attribute is defined
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(unsafe_code)]

// Enable ndarray based on the feature.
#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
mod ndarray_support;

use core::borrow::Borrow;
use core::fmt::{Display, Formatter};
use core::ops::Deref;

#[cfg(feature = "ndarray")]
#[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
pub use ndarray_support::LagMatrixFromArray;

/// The prelude.
pub mod prelude {
    pub use crate::CreateLagMatrix;

    #[cfg(feature = "ndarray")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ndarray")))]
    pub use crate::ndarray_support::LagMatrixFromArray;
}

/// A matrix of time-lagged values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LagMatrix<T> {
    /// The matrix elements, row after row. Each row has `row_stride` elements.
    data: Vec<T>,
    /// The number of logical rows.
    num_rows: usize,
    /// The number of logical columns. Never more than `row_stride`.
    num_cols: usize,
    /// The length of each source time series.
    series_length: usize,
    /// The number of source time series.
    series_count: usize,
    /// The number of lags, including duplicate lag values.
    num_lags: usize,
    /// The number of elements from the start of one row to the start of the next row.
    row_stride: usize,
    /// `true` if each row holds one lagged series, `false` if each column holds one.
    row_major: bool,
}

impl<T> LagMatrix<T> {
    /// The number of logical rows in the matrix.
    ///
    /// Note that the physical row length, i.e. the number of elements
    /// to skip in order to go the next row, is determined by the [`row_stride`](Self::row_stride).
    #[inline]
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// The number of logical columns in the matrix.
    /// This value is less than or equal to [`row_stride`](Self::row_stride).
    #[inline]
    #[must_use]
    pub const fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// The number of time series captured by the matrix.
    #[inline]
    #[must_use]
    pub const fn series_count(&self) -> usize {
        self.series_count
    }

    /// The length of each time series captured by the matrix.
    /// This represents the length of the original series at lag zero.
    #[inline]
    #[must_use]
    pub const fn series_length(&self) -> usize {
        self.series_length
    }

    /// The number of lags represented in the matrix.
    /// This represents solely the number of different lag values used, but not their value.
    #[inline]
    #[must_use]
    pub const fn num_lags(&self) -> usize {
        self.num_lags
    }

    /// The number of elements to skip in order to go from one
    /// row to another. This value is greater than or equal to [`num_cols`](Self::num_cols).
    #[inline]
    #[must_use]
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Determines whether the matrix is row-major, i.e. time series data
    /// lies along the rows and lags are produced along the rows.
    #[inline]
    #[must_use]
    pub const fn is_row_major(&self) -> bool {
        self.row_major
    }

    /// Determines whether the matrix is column-major, i.e. time series data
    /// lies along the columns and lags are produced along the columns.
    #[inline]
    #[must_use]
    pub const fn is_column_major(&self) -> bool {
        !self.row_major
    }

    /// Obtains the matrix layout.
    #[must_use]
    pub const fn matrix_layout(&self) -> MatrixLayout {
        if self.row_major {
            MatrixLayout::RowMajor(self.series_length)
        } else {
            MatrixLayout::ColumnMajor(self.series_length)
        }
    }

    /// Converts this [`LagMatrix`] into a vector.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }
}

impl<T> From<LagMatrix<T>> for Vec<T> {
    #[inline]
    fn from(value: LagMatrix<T>) -> Self {
        value.data
    }
}

impl<T> From<LagMatrix<T>> for Box<[T]> {
    #[inline]
    fn from(value: LagMatrix<T>) -> Self {
        value.data.into_boxed_slice()
    }
}

impl<T> Deref for LagMatrix<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T> PartialEq<[T]> for LagMatrix<T>
where
    T: PartialEq,
{
    fn eq(&self, other: &[T]) -> bool {
        self.data.iter().eq(other)
    }
}

impl<S, T> PartialEq<S> for LagMatrix<T>
where
    S: AsRef<[T]>,
    T: PartialEq,
{
    #[inline]
    fn eq(&self, other: &S) -> bool {
        self.data.eq(other.as_ref())
    }
}

/// Provides the [`lag_matrix`](CreateLagMatrix::lag_matrix) and [`lag_matrix_2d`](CreateLagMatrix::lag_matrix_2d)
/// functions for slice-able copy-able types.
pub trait CreateLagMatrix<T> {
    /// Create a time-lagged matrix of time series values.
    ///
    /// This function creates lagged copies of the provided data and pads them with a placeholder value.
    /// The source data is interpreted as increasing time steps with every subsequent element; as a
    /// result, earlier (lower index) elements of the source array will be retained while later (higher
    /// index) elements will be dropped with each lag. Lagged versions are prepended with the placeholder.
    ///
    /// ## Arguments
    /// * `lags` - The number of lagged versions to create.
    /// * `fill` - The value to use to fill in lagged gaps.
    /// * `stride` - The number of elements between lagged versions in the resulting vector.
    ///   If set to `0`, no padding is introduced. Values larger than the minimum
    ///   create padding entries set to the `fill` value.
    ///
    /// ## Returns
    /// A vector containing lagged copies of the original data, or an error.
    ///
    /// For `N` datapoints and `M` lags, the result can be interpreted as an `M×N` matrix with
    /// lagged versions along the rows. With strides `S >= N`, the resulting matrix is of shape `M×S`
    /// with an `M×N` submatrix at `0×0` and padding to the right.
    ///
    /// # Errors
    ///
    /// See [`lag_matrix_2d`](crate::lag_matrix_2d#errors).
    ///
    /// See [`lag_matrix`] for examples.
    fn lag_matrix<R: IntoIterator<Item = usize>>(
        &self,
        lags: R,
        fill: T,
        stride: usize,
    ) -> Result<LagMatrix<T>, LagError>;

    /// Create a time-lagged matrix of multiple time series.
    ///
    /// This function creates lagged copies of the provided data and pads them with a placeholder value.
    /// The source data is interpreted as multiple time series with increasing time steps for every
    /// subsequent element along either a matrix row or column; as a result, earlier (lower index)
    /// elements of the source array will be retained while later (higher index) elements will be
    /// dropped with each lag. Lagged versions are prepended with the placeholder.
    ///
    /// ## Arguments
    /// * `lags` - The number of lagged versions to create.
    /// * `layout` - The matrix layout, specifying column- or row-major order and the series length.
    /// * `fill` - The value to use to fill in lagged gaps.
    /// * `row_stride` - The number of elements along a row of the matrix.
    ///   If set to `0`, no padding is introduced. Values larger than the minimum
    ///   create padding entries set to the `fill` value.
    ///
    /// ## Returns
    /// A vector containing lagged copies of the original data, or an error.
    ///
    /// For `D` data points of `S` series and `L` lags in column-major order, the result can be
    /// interpreted as an `D×(S·L)` matrix with different time series along the columns and
    /// subsequent lags in subsequent columns. With row strides `M >= (S·L)`, the
    /// resulting matrix is of shape `D×M`.
    ///
    /// For `D` data points of `S` series and `L` lags in row-major order, the result can be
    /// interpreted as an `(S·L)×D` matrix with different time series along the rows and
    /// subsequent lags in subsequent rows. With row strides `M >= D`, the
    /// resulting matrix is of shape `(S·L)×M`.
    ///
    /// # Errors
    ///
    /// See [`lag_matrix_2d`](crate::lag_matrix_2d#errors).
    ///
    /// See [`lag_matrix_2d`] for examples.
    fn lag_matrix_2d<R: IntoIterator<Item = usize>>(
        &self,
        layout: MatrixLayout,
        lags: R,
        fill: T,
        row_stride: usize,
    ) -> Result<LagMatrix<T>, LagError>;
}

impl<S, T> CreateLagMatrix<T> for S
where
    S: Borrow<[T]>,
    T: Copy,
{
    #[inline]
    fn lag_matrix<R: IntoIterator<Item = usize>>(
        &self,
        lags: R,
        fill: T,
        stride: usize,
    ) -> Result<LagMatrix<T>, LagError> {
        lag_matrix(self.borrow(), lags, fill, stride)
    }

    #[inline]
    fn lag_matrix_2d<R: IntoIterator<Item = usize>>(
        &self,
        layout: MatrixLayout,
        lags: R,
        fill: T,
        row_stride: usize,
    ) -> Result<LagMatrix<T>, LagError> {
        lag_matrix_2d(self.borrow(), layout, lags, fill, row_stride)
    }
}

/// Create a time-lagged matrix of time series values.
///
/// This function creates lagged copies of the provided data and pads them with a placeholder value.
/// The source data is interpreted as increasing time steps with every subsequent element; as a
/// result, earlier (lower index) elements of the source array will be retained while later (higher
/// index) elements will be dropped with each lag. Lagged versions are prepended with the placeholder.
///
/// ## Arguments
/// * `data` - The time series data to create lagged versions of.
/// * `lags` - The number of lagged versions to create.
/// * `fill` - The value to use to fill in lagged gaps.
/// * `stride` - The number of elements between lagged versions in the resulting vector.
///   If set to `0`, no padding is introduced. Values larger than the minimum
///   create padding entries set to the `fill` value.
///
/// ## Returns
/// A vector containing lagged copies of the original data, or an error.
///
/// For `D` data points and `L` lags, the result can be interpreted as an `L×D` matrix with
/// lagged versions along the rows. With strides `S >= D`, the resulting matrix is of shape `L×S`
/// with an `L×D` submatrix at `0×0` and padding to the right.
///
/// ## Errors
/// See [`lag_matrix_2d`]. A single series of length `data.len()` has the same error conditions.
///
/// ## Example
/// ```
/// # use timelag::lag_matrix;
/// let data = [1.0, 2.0, 3.0, 4.0];
///
/// // Using infinity for padding because NaN doesn't equal itself.
/// let lag = f64::INFINITY;
/// let padding = f64::INFINITY;
///
/// // Create three lagged versions.
/// // Use a stride of 5 for the rows, i.e. pad with one extra entry.
/// let lagged = lag_matrix(&data, 0..=3, lag, 5).unwrap();
///
/// assert_eq!(
///     lagged,
///     &[
///         1.0, 2.0, 3.0, 4.0, padding, // original data
///         lag, 1.0, 2.0, 3.0, padding, // first lag
///         lag, lag, 1.0, 2.0, padding, // second lag
///         lag, lag, lag, 1.0, padding, // third lag
///     ]
/// );
/// ```
pub fn lag_matrix<T: Copy, R: IntoIterator<Item = usize>>(
    data: &[T],
    lags: R,
    fill: T,
    stride: usize,
) -> Result<LagMatrix<T>, LagError> {
    lag_matrix_2d(data, MatrixLayout::RowMajor(data.len()), lags, fill, stride)
}

/// Describes the layout of the data matrix.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
pub enum MatrixLayout {
    /// Data is laid out row-wise, i.e. reach row of the matrix contains a time series
    /// and the columns represent points in time.
    ///
    /// The values represent the number of elements per row, i.e. the length of each time series.
    RowMajor(usize),
    /// Data is laid out column-wise, i.e. reach column of the matrix contains a time series
    /// and the rows represent points in time.
    ///
    /// The values represent the number of elements per column, i.e. the length of each time series.
    ColumnMajor(usize),
}

impl MatrixLayout {
    /// Returns the length of each time series in the layout.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            MatrixLayout::RowMajor(len) | MatrixLayout::ColumnMajor(len) => *len,
        }
    }

    /// Returns `true` if the time series in the layout have no elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Create a time-lagged matrix of multiple time series.
///
/// This function creates lagged copies of the provided data and pads them with a placeholder value.
/// The source data is interpreted as multiple time series with increasing time steps for every
/// subsequent element along either a matrix row or column; as a result, earlier (lower index)
/// elements of the source array will be retained while later (higher index) elements will be
/// dropped with each lag. Lagged versions are prepended with the placeholder.
///
/// ## Arguments
/// * `data_matrix` - The matrix of multiple time series data to create lagged versions of.
/// * `lags` - The number of lagged versions to create.
/// * `layout` - The matrix layout, specifying column- or row-major order and the series length.
/// * `fill` - The value to use to fill in lagged gaps.
/// * `row_stride` - The number of elements along a row of the matrix.
///   If set to `0`, no padding is introduced. Values larger than the minimum
///   create padding entries set to the `fill` value.
///
/// ## Returns
/// A vector containing lagged copies of the original data, or an error.
///
/// For `D` data points of `S` series and `L` lags in column-major order, the result can be
/// interpreted as an `D×(S·L)` matrix with different time series along the columns and
/// subsequent lags in subsequent columns. With row strides `M >= (S·L)`, the
/// resulting matrix is of shape `D×M`.
///
/// For `D` data points of `S` series and `L` lags in row-major order, the result can be
/// interpreted as an `(S·L)×D` matrix with different time series along the rows and
/// subsequent lags in subsequent rows. With row strides `M >= D`, the
/// resulting matrix is of shape `(S·L)×M`.
///
/// ## Errors
///
/// - [`LagError::InvalidLags`] if `lags` is empty.
/// - [`LagError::EmptyData`] if `data_matrix` is empty.
/// - [`LagError::InvalidLength`] if the series length is `0`, or if the length of
///   `data_matrix` is not a multiple of the series length.
/// - [`LagError::LagExceedsValueCount`] if a lag is greater than the series length.
/// - [`LagError::InvalidStride`] if `row_stride` is not `0` and less than one output row, or if
///   the output size does not fit into memory.
///
/// ## Example
///
/// For matrices with time series along their rows:
///
/// ```
/// # use timelag::{lag_matrix_2d, MatrixLayout};
/// let data = [
///      1.0,  2.0,  3.0,  4.0,
///     -1.0, -2.0, -3.0, -4.0
/// ];
///
/// // Using infinity for padding because NaN doesn't equal itself.
/// let lag = f64::INFINITY;
/// let padding = f64::INFINITY;
///
/// let lagged = lag_matrix_2d(&data, MatrixLayout::RowMajor(4), 0..=3, lag, 5).unwrap();
///
/// assert_eq!(
///     lagged,
///     &[
///          1.0,  2.0,  3.0,  4.0, padding, // original data
///         -1.0, -2.0, -3.0, -4.0, padding,
///          lag,  1.0,  2.0,  3.0, padding, // first lag
///          lag, -1.0, -2.0, -3.0, padding,
///          lag,  lag,  1.0,  2.0, padding, // second lag
///          lag,  lag, -1.0, -2.0, padding,
///          lag,  lag,  lag,  1.0, padding, // third lag
///          lag,  lag,  lag, -1.0, padding,
///     ]
/// );
/// ```
///
/// For matrices with time series along their columns:
///
/// ```
/// # use timelag::{lag_matrix_2d, MatrixLayout};
/// let data = [
///     1.0, -1.0,
///     2.0, -2.0,
///     3.0, -3.0,
///     4.0, -4.0
/// ];
///
/// // Using infinity for padding because NaN doesn't equal itself.
/// let lag = f64::INFINITY;
/// let padding = f64::INFINITY;
///
/// // Example row stride of nine: 2 time series × (1 original + 3 lags) + 1 extra padding.
/// let lagged = lag_matrix_2d(&data, MatrixLayout::ColumnMajor(4), 0..=3, lag, 9).unwrap();
///
/// assert_eq!(
///     lagged,
///     &[
///     //   original
///     //   |-----|    first lag
///     //   |     |     |-----|    second lag
///     //   |     |     |     |     |-----|    third lag
///     //   |     |     |     |     |     |     |-----|
///     //   ↓     ↓     ↓     ↓     ↓     ↓     ↓     ↓
///         1.0, -1.0,  lag,  lag,  lag,  lag,  lag,  lag, padding,
///         2.0, -2.0,  1.0, -1.0,  lag,  lag,  lag,  lag, padding,
///         3.0, -3.0,  2.0, -2.0,  1.0, -1.0,  lag,  lag, padding,
///         4.0, -4.0,  3.0, -3.0,  2.0, -2.0,  1.0, -1.0, padding
///     ]
/// );
/// ```
pub fn lag_matrix_2d<T: Copy, R: IntoIterator<Item = usize>>(
    data_matrix: &[T],
    layout: MatrixLayout,
    lags: R,
    fill: T,
    row_stride: usize,
) -> Result<LagMatrix<T>, LagError> {
    let lags = Vec::from_iter(lags);
    let dims = Dimensions::validate(data_matrix, layout, &lags)?;

    match layout {
        MatrixLayout::RowMajor(_) => lag_row_major(data_matrix, &lags, dims, fill, row_stride),
        MatrixLayout::ColumnMajor(_) => {
            lag_column_major(data_matrix, &lags, dims, fill, row_stride)
        }
    }
}

/// The validated dimensions of the input to [`lag_matrix_2d`].
#[derive(Debug, Clone, Copy)]
struct Dimensions {
    /// The length of each time series. Always at least 1, and never less than a lag.
    series_length: usize,
    /// The number of time series. Always at least 1.
    series_count: usize,
    /// The number of lags. Always at least 1.
    num_lags: usize,
    /// The number of lagged series in the output: `series_count * num_lags`.
    lagged_count: usize,
}

impl Dimensions {
    /// Checks the input of [`lag_matrix_2d`] and returns its dimensions.
    ///
    /// # Errors
    ///
    /// Returns the errors that [`lag_matrix_2d`] lists, except the stride errors.
    fn validate<T>(data: &[T], layout: MatrixLayout, lags: &[usize]) -> Result<Self, LagError> {
        if lags.is_empty() {
            return Err(LagError::InvalidLags);
        }

        if data.is_empty() {
            return Err(LagError::EmptyData);
        }

        let series_length = layout.len();
        if series_length == 0 {
            return Err(LagError::InvalidLength);
        }

        if lags.iter().any(|&lag| lag > series_length) {
            return Err(LagError::LagExceedsValueCount);
        }

        let chunks = data.chunks_exact(series_length);
        if !chunks.remainder().is_empty() {
            return Err(LagError::InvalidLength);
        }

        let series_count = chunks.len();
        let lagged_count = series_count
            .checked_mul(lags.len())
            .ok_or(LagError::InvalidStride)?;

        Ok(Self {
            series_length,
            series_count,
            num_lags: lags.len(),
            lagged_count,
        })
    }
}

/// Lags series that lie along the rows of `data`. See [`lag_matrix_2d`].
///
/// The output has one row per lag and series, in the order of `lags`.
///
/// # Errors
///
/// Returns [`LagError::InvalidStride`] if the stride is too small or the output is too large.
fn lag_row_major<T: Copy>(
    data: &[T],
    lags: &[usize],
    dims: Dimensions,
    fill: T,
    row_stride: usize,
) -> Result<LagMatrix<T>, LagError> {
    let row_stride = resolve_stride(row_stride, dims.series_length)?;
    let mut lagged = filled_vec(dims.lagged_count, row_stride, fill)?;

    let sources = lags.iter().flat_map(|&lag| {
        data.chunks_exact(dims.series_length)
            .map(move |series| (lag, series))
    });

    for (row, (lag, series)) in lagged.chunks_exact_mut(row_stride).zip(sources) {
        // The row takes the series values from column `lag` to the series end.
        let targets = row.iter_mut().take(dims.series_length).skip(lag);
        copy_into(targets, series);
    }

    Ok(LagMatrix {
        data: lagged,
        num_rows: dims.lagged_count,
        num_cols: dims.series_length,
        series_length: dims.series_length,
        series_count: dims.series_count,
        num_lags: dims.num_lags,
        row_stride,
        row_major: true,
    })
}

/// Lags series that lie along the columns of `data`. See [`lag_matrix_2d`].
///
/// The output has one row per time step, and one column per lag and series.
///
/// # Errors
///
/// Returns [`LagError::InvalidStride`] if the stride is too small or the output is too large.
fn lag_column_major<T: Copy>(
    data: &[T],
    lags: &[usize],
    dims: Dimensions,
    fill: T,
    row_stride: usize,
) -> Result<LagMatrix<T>, LagError> {
    let row_stride = resolve_stride(row_stride, dims.lagged_count)?;
    let mut lagged = filled_vec(dims.series_length, row_stride, fill)?;

    for (set, &lag) in lags.iter().enumerate() {
        // Output row `time + lag` takes input row `time`; the first `lag` rows keep `fill`.
        let output_rows = lagged.chunks_exact_mut(row_stride).skip(lag);
        let input_rows = data.chunks_exact(dims.series_count);

        for (output_row, input_row) in output_rows.zip(input_rows) {
            if let Some(block) = output_row.chunks_exact_mut(dims.series_count).nth(set) {
                copy_into(block.iter_mut(), input_row);
            }
        }
    }

    Ok(LagMatrix {
        data: lagged,
        num_rows: dims.series_length,
        num_cols: dims.lagged_count,
        series_length: dims.series_length,
        series_count: dims.series_count,
        num_lags: dims.num_lags,
        row_stride,
        row_major: false,
    })
}

/// Returns the row stride to use: `requested`, or `minimum` if `requested` is `0`.
///
/// # Errors
///
/// Returns [`LagError::InvalidStride`] if `requested` is not `0` and less than `minimum`.
fn resolve_stride(requested: usize, minimum: usize) -> Result<usize, LagError> {
    match requested {
        0 => Ok(minimum),
        stride if stride < minimum => Err(LagError::InvalidStride),
        stride => Ok(stride),
    }
}

/// Allocates `rows * row_stride` elements, all set to `fill`.
///
/// # Errors
///
/// Returns [`LagError::InvalidStride`] if the size overflows `usize` or the allocation fails.
fn filled_vec<T: Copy>(rows: usize, row_stride: usize, fill: T) -> Result<Vec<T>, LagError> {
    let len = rows
        .checked_mul(row_stride)
        .ok_or(LagError::InvalidStride)?;

    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| LagError::InvalidStride)?;
    buffer.resize(len, fill);

    Ok(buffer)
}

/// Copies `source` into `targets`, element by element, until one of the two ends.
fn copy_into<'a, T: Copy + 'a>(targets: impl Iterator<Item = &'a mut T>, source: &[T]) {
    for (target, &value) in targets.zip(source) {
        *target = value;
    }
}

/// An error during creation of a lagged data matrix.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum LagError {
    /// Invalid or no lags were specified.
    InvalidLags,
    /// The data slice was empty.
    EmptyData,
    /// A lag is greater than the length of the time series.
    LagExceedsValueCount,
    /// The row stride is less than one output row, or the output size does not fit into memory.
    InvalidStride,
    /// The number of data points does not match the row/column length specified.
    InvalidLength,
    /// The data is in an invalid (e.g. non-contiguous) memory layout.
    InvalidMemoryLayout,
}

impl std::error::Error for LagError {}

impl Display for LagError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            LagError::LagExceedsValueCount => {
                write!(
                    f,
                    "The specified lag exceeds the number of values in the time series"
                )
            }
            LagError::InvalidStride => {
                write!(
                    f,
                    "The row stride is less than one output row, or the output is too large"
                )
            }
            LagError::InvalidLength => write!(
                f,
                "The number of data points does not match the row/column length specified"
            ),
            LagError::InvalidMemoryLayout => write!(
                f,
                "The data is in an invalid (e.g. non-contiguous) memory layout"
            ),
            LagError::InvalidLags => write!(f, "Invalid or no lags were specified"),
            LagError::EmptyData => write!(f, "The data slice was empty"),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the lag matrix functions and their error cases.

    use super::*;

    #[test]
    #[rustfmt::skip]
    fn test_lag() {
        let data = [42.0, 40.0, 38.0, 36.0];
        let lag = f64::INFINITY;

        let direct = lag_matrix(&data, 0..=3, lag, 0).unwrap();
        let implicit = data.lag_matrix(0..=3, lag, 0).unwrap();

        assert_eq!(direct.num_lags(), 4);
        assert_eq!(direct.num_rows(), 4);
        assert_eq!(direct.num_cols(), 4);
        assert_eq!(direct.row_stride(), 4);
        assert_eq!(direct.series_count(), 1);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::RowMajor(4));
        assert!(direct.is_row_major());

        assert_eq!(
            direct,
            &[
                42.0, 40.0, 38.0, 36.0, // original data
                 lag, 42.0, 40.0, 38.0, // first lag
                 lag,  lag, 42.0, 40.0, // second lag
                 lag,  lag,  lag, 42.0  // third lag
            ]
        );
        assert_eq!(direct, implicit);
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2() {
        let data = [42.0, 40.0, 38.0, 36.0];
        let lag = f64::INFINITY;

        let direct = lag_matrix(&data, [1, 3, 2], lag, 0).unwrap();

        assert_eq!(direct.num_lags(), 3);
        assert_eq!(direct.num_rows(), 3);
        assert_eq!(direct.num_cols(), 4);
        assert_eq!(direct.row_stride(), 4);
        assert_eq!(direct.series_count(), 1);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::RowMajor(4));
        assert!(direct.is_row_major());

        assert_eq!(
            direct,
            &[
                lag, 42.0, 40.0, 38.0,
                lag,  lag,  lag, 42.0,
                lag,  lag, 42.0, 40.0
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_strided_lag_1() {
        let data = [42.0, 40.0, 38.0, 36.0];
        let lag = f64::INFINITY;
        let padding = f64::INFINITY;

        let direct = lag_matrix(&data, 0..=3, lag, 5).unwrap();

        assert_eq!(direct.num_lags(), 4);
        assert_eq!(direct.num_rows(), 4);
        assert_eq!(direct.num_cols(), 4);
        assert_eq!(direct.row_stride(), 5);
        assert_eq!(direct.series_count(), 1);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::RowMajor(4));
        assert!(direct.is_row_major());

        assert_eq!(
            direct,
            &[
                42.0, 40.0, 38.0, 36.0, padding, // original data
                 lag, 42.0, 40.0, 38.0, padding, // first lag
                 lag,  lag, 42.0, 40.0, padding, // second lag
                 lag,  lag,  lag, 42.0, padding  // third lag
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_strided_lag_2() {
        let data = [42.0, 40.0, 38.0, 36.0];
        let lag = f64::INFINITY;
        let padding = f64::INFINITY;

        let direct = lag_matrix(&data, 0..=3, lag, 8).unwrap();

        assert_eq!(direct.num_lags(), 4);
        assert_eq!(direct.num_rows(), 4);
        assert_eq!(direct.num_cols(), 4);
        assert_eq!(direct.row_stride(), 8);
        assert_eq!(direct.series_count(), 1);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::RowMajor(4));
        assert!(direct.is_row_major());

        assert_eq!(
            direct,
            &[
                42.0, 40.0, 38.0, 36.0, padding, padding, padding, padding, // original data
                 lag, 42.0, 40.0, 38.0, padding, padding, padding, padding, // first lag
                 lag,  lag, 42.0, 40.0, padding, padding, padding, padding, // second lag
                 lag,  lag,  lag, 42.0, padding, padding, padding, padding  // third lag
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2d_rowwise() {
        let data = [
             1.0,  2.0,  3.0,  4.0,
            -1.0, -2.0, -3.0, -4.0
        ];

        // Using infinity for padding because NaN doesn't equal itself.
        let lag = f64::INFINITY;
        let padding = f64::INFINITY;

        let direct = lag_matrix_2d(&data, MatrixLayout::RowMajor(4), 0..=3, lag, 5).unwrap();

        assert_eq!(direct.num_lags(), 4);
        assert_eq!(direct.num_rows(), 8);
        assert_eq!(direct.num_cols(), 4);
        assert_eq!(direct.row_stride(), 5);
        assert_eq!(direct.series_count(), 2);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::RowMajor(4));
        assert!(direct.is_row_major());

        assert_eq!(
            direct,
            &[
                 1.0,  2.0,  3.0,  4.0, padding, // original data
                -1.0, -2.0, -3.0, -4.0, padding,
                 lag,  1.0,  2.0,  3.0, padding, // first lag
                 lag, -1.0, -2.0, -3.0, padding,
                 lag,  lag,  1.0,  2.0, padding, // second lag
                 lag,  lag, -1.0, -2.0, padding,
                 lag,  lag,  lag,  1.0, padding, // third lag
                 lag,  lag,  lag, -1.0, padding,
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2d_rowwise_2() {
        let data = [
            1.0,  2.0,  3.0,  4.0,
            -1.0, -2.0, -3.0, -4.0
        ];

        // Using infinity for padding because NaN doesn't equal itself.
        let lag = f64::INFINITY;
        let padding = f64::INFINITY;

        let direct = lag_matrix_2d(&data, MatrixLayout::RowMajor(4), [1, 3, 2], lag, 5).unwrap();

        assert_eq!(direct.num_lags(), 3);
        assert_eq!(direct.num_rows(), 6);
        assert_eq!(direct.num_cols(), 4);
        assert_eq!(direct.row_stride(), 5);
        assert_eq!(direct.series_count(), 2);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::RowMajor(4));
        assert!(direct.is_row_major());

        assert_eq!(
            direct,
            &[
                lag,  1.0,  2.0,  3.0, padding,
                lag, -1.0, -2.0, -3.0, padding,
                lag,  lag,  lag,  1.0, padding,
                lag,  lag,  lag, -1.0, padding,
                lag,  lag,  1.0,  2.0, padding,
                lag,  lag, -1.0, -2.0, padding,
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2d_columnwise() {
        let data = [
            1.0, -1.0,
            2.0, -2.0,
            3.0, -3.0,
            4.0, -4.0
        ];

        // Using infinity for padding because NaN doesn't equal itself.
        let lag = f64::INFINITY;
        let padding = f64::INFINITY;

        let direct = lag_matrix_2d(&data, MatrixLayout::ColumnMajor(4), 0..=3, lag, 9).unwrap();

        assert_eq!(direct.num_lags(), 4);
        assert_eq!(direct.num_rows(), 4);
        assert_eq!(direct.num_cols(), 8);
        assert_eq!(direct.row_stride(), 9);
        assert_eq!(direct.series_count(), 2);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::ColumnMajor(4));
        assert!(!direct.is_row_major());

        assert_eq!(
            direct,
            &[
            //   original
            //   |-----|    first lag
            //   |     |     |-----|    second lag
            //   |     |     |     |     |-----|    third lag
            //   |     |     |     |     |     |     |-----|
            //   ↓     ↓     ↓     ↓     ↓     ↓     ↓     ↓
                1.0, -1.0,  lag,  lag,  lag,  lag,  lag,  lag, padding,
                2.0, -2.0,  1.0, -1.0,  lag,  lag,  lag,  lag, padding,
                3.0, -3.0,  2.0, -2.0,  1.0, -1.0,  lag,  lag, padding,
                4.0, -4.0,  3.0, -3.0,  2.0, -2.0,  1.0, -1.0, padding
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2d_columnwise_2() {
        let data = [
            1.0, -1.0,
            2.0, -2.0,
            3.0, -3.0,
            4.0, -4.0
        ];

        // Using infinity for padding because NaN doesn't equal itself.
        let lag = f64::INFINITY;
        let padding = f64::INFINITY;

        let direct = lag_matrix_2d(&data, MatrixLayout::ColumnMajor(4), [1, 3, 2], lag, 7).unwrap();

        assert_eq!(direct.num_lags(), 3);
        assert_eq!(direct.num_rows(), 4);
        assert_eq!(direct.num_cols(), 6);
        assert_eq!(direct.row_stride(), 7);
        assert_eq!(direct.series_count(), 2);
        assert_eq!(direct.series_length(), 4);
        assert_eq!(direct.matrix_layout(), MatrixLayout::ColumnMajor(4));
        assert!(!direct.is_row_major());

        assert_eq!(
            direct,
            &[
                lag,  lag,  lag,  lag,  lag,  lag,  padding,
                1.0, -1.0,  lag,  lag,  lag,  lag,  padding,
                2.0, -2.0,  lag,  lag,  1.0, -1.0,  padding,
                3.0, -3.0,  1.0, -1.0,  2.0, -2.0,  padding
            ]
        );
    }

    #[test]
    fn test_lag_matrix_2d_long_series_rowwise() {
        let long_data_rowwise: Vec<f64> = (0..20_000).map(f64::from).collect();
        let lag = f64::INFINITY;

        // Run the lag_matrix_2d function and check that it does not return an error
        let result = lag_matrix_2d(
            &long_data_rowwise,
            MatrixLayout::RowMajor(20_000),
            0..=999,
            lag,
            20_000,
        );

        assert!(result.is_ok(), "lag_matrix_2d returned an error");
        let matrix = result.unwrap();
        assert_eq!(matrix.num_rows(), 1000);
        assert_eq!(matrix.num_cols(), 20000);
        assert!(matrix.is_row_major());
    }

    #[test]
    fn test_invalid_input() {
        let data = [1.0, 2.0, 3.0];

        assert_eq!(lag_matrix(&data, [], 0.0, 0), Err(LagError::InvalidLags));
        assert_eq!(lag_matrix(&[0.0; 0], [0], 0.0, 0), Err(LagError::EmptyData));

        // The output size `rows * stride` overflows usize.
        assert_eq!(
            lag_matrix(&data, [0, 1], 0.0, usize::MAX),
            Err(LagError::InvalidStride)
        );
        assert_eq!(
            lag_matrix(&data, [4], 0.0, 0),
            Err(LagError::LagExceedsValueCount)
        );
        assert_eq!(lag_matrix(&data, [0], 0.0, 2), Err(LagError::InvalidStride));

        for layout in [MatrixLayout::RowMajor(3), MatrixLayout::ColumnMajor(3)] {
            assert_eq!(
                lag_matrix_2d(&data, layout, [4], 0.0, 0),
                Err(LagError::LagExceedsValueCount)
            );
        }

        assert_eq!(
            lag_matrix_2d(&data, MatrixLayout::RowMajor(0), [0], 0.0, 0),
            Err(LagError::InvalidLength)
        );
        assert_eq!(
            lag_matrix_2d(&data, MatrixLayout::RowMajor(2), [0], 0.0, 0),
            Err(LagError::InvalidLength)
        );
    }

    #[test]
    fn test_lag_equal_to_length_and_duplicate_lags() {
        let lag = f64::INFINITY;

        let full = lag_matrix(&[1.0, 2.0], [2], lag, 0).unwrap();
        assert_eq!(full, &[lag, lag]);

        let duplicates = lag_matrix(&[1.0, 2.0], [0, 0, 0], lag, 0).unwrap();
        assert_eq!(duplicates, &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2d_rowwise_default_stride() {
        let lag = f64::INFINITY;

        let single = lag_matrix_2d(&[1.0, 2.0, 3.0, 4.0], MatrixLayout::RowMajor(4), 0..=1, lag, 0).unwrap();
        assert_eq!(single.row_stride(), 4);
        assert_eq!(single, &[1.0, 2.0, 3.0, 4.0, lag, 1.0, 2.0, 3.0]);

        let data = [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let multi = lag_matrix_2d(&data, MatrixLayout::RowMajor(4), 0..=2, lag, 0).unwrap();
        assert_eq!(multi.row_stride(), 4);
        assert_eq!(multi.len(), 2 * 3 * 4);
    }
}
