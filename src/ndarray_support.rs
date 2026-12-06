//! [`ndarray`] support: lag matrices from [`Array1`] and [`Array2`] values.

use crate::{LagError, LagMatrix, MatrixLayout, lag_matrix, lag_matrix_2d};
use ndarray::Array1;
use ndarray::prelude::*;

/// Provides the [`lag_matrix`](LagMatrixFromArray::lag_matrix) function for [`Array1`] and [`Array2`] types.
pub trait LagMatrixFromArray<A>
where
    A: Copy,
{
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
    /// For `N` data points and `M` lags, the result can be interpreted as an `M×N` matrix with
    /// lagged versions along the rows. With strides `S >= N`, the resulting matrix is of shape `M×S`
    /// with an `M×N` submatrix at `0×0` and padding to the right.
    ///
    /// # Errors
    ///
    /// - [`LagError::InvalidMemoryLayout`] if an [`Array1`] is not contiguous.
    /// - The errors of [`lag_matrix_2d`](crate::lag_matrix_2d#errors).
    ///
    /// ## Example
    /// ```
    /// use timelag::prelude::*;
    ///
    /// let data = [1.0, 2.0, 3.0, 4.0];
    ///
    /// // Using infinity for padding because NaN doesn't equal itself.
    /// let lag = f64::INFINITY;
    /// let padding = f64::INFINITY;
    ///
    /// // Create three lagged versions.
    /// // Use a stride of 5 for the rows, i.e. pad with one extra entry.
    /// let lagged = data.lag_matrix(0..=3, lag, 5).unwrap();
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
    ///
    /// Lags can be provided in arbitrary order:
    ///
    /// ```
    /// # use timelag::prelude::*;
    /// # let data = [1.0, 2.0, 3.0, 4.0];
    /// # let lag = f64::INFINITY;
    /// # let padding = f64::INFINITY;
    /// let lagged = data.lag_matrix([3, 1, 2], lag, 5).unwrap();
    ///
    /// assert_eq!(
    ///     lagged,
    ///     &[
    ///         lag, lag, lag, 1.0, padding,
    ///         lag, 1.0, 2.0, 3.0, padding,
    ///         lag, lag, 1.0, 2.0, padding,
    ///     ]
    /// );
    /// ```
    fn lag_matrix<R: IntoIterator<Item = usize>>(
        &self,
        lags: R,
        fill: A,
        stride: usize,
    ) -> Result<Array2<A>, LagError>;
}

impl<A> LagMatrixFromArray<A> for Array1<A>
where
    A: Copy,
{
    fn lag_matrix<R: IntoIterator<Item = usize>>(
        &self,
        lags: R,
        fill: A,
        stride: usize,
    ) -> Result<Array2<A>, LagError> {
        if let Some(slice) = self.as_slice() {
            let lagged = lag_matrix(slice, lags, fill, stride)?;
            Ok(make_array(lagged))
        } else {
            Err(LagError::InvalidMemoryLayout)
        }
    }
}

/// Each row of the array is treated as one time series, regardless of the array's memory order.
impl<A> LagMatrixFromArray<A> for Array2<A>
where
    A: Copy,
{
    fn lag_matrix<R: IntoIterator<Item = usize>>(
        &self,
        lags: R,
        fill: A,
        stride: usize,
    ) -> Result<Array2<A>, LagError> {
        // Always row-major, so rows are the series whatever the input's memory order
        // (e.g. Fortran order or negative strides). Copies only if the input isn't already.
        let standard = self.as_standard_layout();
        let slice = standard.as_slice().ok_or(LagError::InvalidMemoryLayout)?;
        let lagged = lag_matrix_2d(
            slice,
            MatrixLayout::RowMajor(self.ncols()),
            lags,
            fill,
            stride,
        )?;
        Ok(make_array(lagged))
    }
}

/// Converts a row-major [`LagMatrix`] into an [`Array2`] of shape `num_rows × num_cols`,
/// using the matrix's row stride to skip any padding.
///
/// # Panics
///
/// Panics if `matrix` is column-major, or if its data does not hold `num_rows` rows of
/// `row_stride` elements. [`lag_matrix_2d`] always returns a matrix that satisfies both.
fn make_array<A>(matrix: LagMatrix<A>) -> Array2<A> {
    debug_assert!(
        matrix.is_row_major(),
        "the ndarray adapters only produce row-major lag matrices"
    );

    let shape = (matrix.num_rows, matrix.num_cols).strides((matrix.row_stride, 1));
    Array2::from_shape_vec(shape, matrix.data).expect(
        "lag_matrix_2d returns num_rows rows of row_stride elements, num_cols <= row_stride",
    )
}

#[cfg(test)]
mod tests {
    //! Unit tests for the ndarray adapters.

    use super::*;

    #[test]
    #[rustfmt::skip]
    fn test_lag() {
        let data = Array1::from_iter([42.0, 40.0, 38.0, 36.0]);
        let lag = f64::INFINITY;

        let array = data.lag_matrix(0..=3, lag, 0).unwrap();

        assert_eq!(array.ncols(), 4);
        assert_eq!(array.nrows(), 4);
        assert_eq!(
            array.as_slice().unwrap(),
            &[
                42.0, 40.0, 38.0, 36.0, // original data
                 lag, 42.0, 40.0, 38.0, // first lag
                 lag,  lag, 42.0, 40.0, // second lag
                 lag,  lag,  lag, 42.0  // third lag
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_strided_lag_2() {
        let data = Array1::from_iter([42.0, 40.0, 38.0, 36.0]);
        let lag = f64::INFINITY;

        let array = data.lag_matrix(0..=3, lag, 8).unwrap();

        assert_eq!(array.ncols(), 4);
        assert_eq!(array.nrows(), 4);
        assert_eq!(
            array.as_standard_layout().as_slice().unwrap(),
            &[
                42.0, 40.0, 38.0, 36.0, // original data
                 lag, 42.0, 40.0, 38.0, // first lag
                 lag,  lag, 42.0, 40.0, // second lag
                 lag,  lag,  lag, 42.0  // third lag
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

        let data = Array2::from_shape_vec((2, 4), data.into_iter().collect()).unwrap();

        // Using infinity for padding because NaN doesn't equal itself.
        let lag = f64::INFINITY;

        let array = data.lag_matrix(0..=3, lag, 5).unwrap();

        assert_eq!(array.ncols(), 4);
        assert_eq!(array.nrows(), 8);
        assert_eq!(
            array.as_standard_layout().as_slice().unwrap(),
            &[
                 1.0,  2.0,  3.0,  4.0, // original data
                -1.0, -2.0, -3.0, -4.0,
                 lag,  1.0,  2.0,  3.0, // first lag
                 lag, -1.0, -2.0, -3.0,
                 lag,  lag,  1.0,  2.0, // second lag
                 lag,  lag, -1.0, -2.0,
                 lag,  lag,  lag,  1.0, // third lag
                 lag,  lag,  lag, -1.0,
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2d_fortran_order_matches_standard_order() {
        // Stored column by column, but logically the same 2×4 matrix as in `test_lag_2d_rowwise`.
        let data = [
            1.0, -1.0,
            2.0, -2.0,
            3.0, -3.0,
            4.0, -4.0
        ];

        let data = Array2::from_shape_vec((4, 2), data.into_iter().collect())
            .unwrap()
            .reversed_axes();
        assert!(!data.is_standard_layout());

        // Using infinity for padding because NaN doesn't equal itself.
        let lag = f64::INFINITY;

        let array = data.lag_matrix(0..=3, lag, 0).unwrap();

        assert_eq!(array.ncols(), 4);
        assert_eq!(array.nrows(), 8);
        assert_eq!(
            array.as_standard_layout().as_slice().unwrap(),
            &[
                 1.0,  2.0,  3.0,  4.0, // original data
                -1.0, -2.0, -3.0, -4.0,
                 lag,  1.0,  2.0,  3.0, // first lag
                 lag, -1.0, -2.0, -3.0,
                 lag,  lag,  1.0,  2.0, // second lag
                 lag,  lag, -1.0, -2.0,
                 lag,  lag,  lag,  1.0, // third lag
                 lag,  lag,  lag, -1.0,
            ]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_non_square() {
        let data = Array1::from_iter([1.0, 2.0, 3.0, 4.0, 5.0]);
        let lag = f64::INFINITY;
        let expected = [
            1.0, 2.0, 3.0, 4.0, 5.0,
            lag, 1.0, 2.0, 3.0, 4.0,
        ];

        for stride in [0, 5, 8] {
            let array = data.lag_matrix(0..=1, lag, stride).unwrap();
            assert_eq!(array.dim(), (2, 5), "stride {stride}");
            assert_eq!(array.as_standard_layout().as_slice().unwrap(), &expected, "stride {stride}");
        }
    }

    #[test]
    #[rustfmt::skip]
    fn test_lag_2d_non_square() {
        let data = Array2::from_shape_vec((2, 4), vec![
             1.0,  2.0,  3.0,  4.0,
            -1.0, -2.0, -3.0, -4.0,
        ]).unwrap();
        let lag = f64::INFINITY;
        let expected = [
             1.0,  2.0,  3.0,  4.0,
            -1.0, -2.0, -3.0, -4.0,
             lag,  1.0,  2.0,  3.0,
             lag, -1.0, -2.0, -3.0,
             lag,  lag,  1.0,  2.0,
             lag,  lag, -1.0, -2.0,
        ];

        for stride in [0, 4, 7] {
            let array = data.lag_matrix(0..=2, lag, stride).unwrap();
            assert_eq!(array.dim(), (6, 4), "stride {stride}");
            assert_eq!(array.as_standard_layout().as_slice().unwrap(), &expected, "stride {stride}");
        }
    }
}
