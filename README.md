# timelag — creating time-lagged time series data

[![crates.io](https://img.shields.io/crates/v/timelag.svg)](https://crates.io/crates/timelag)
[![docs.rs](https://img.shields.io/docsrs/timelag)](https://docs.rs/timelag)
[![CI](https://github.com/sunsided/timelag-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/sunsided/timelag-rs/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sunsided/timelag-rs/graph/badge.svg)](https://codecov.io/gh/sunsided/timelag-rs)
[![MSRV](https://img.shields.io/crates/msrv/timelag)](https://crates.io/crates/timelag)
[![License](https://img.shields.io/crates/l/timelag)](https://github.com/sunsided/timelag-rs#license)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)

---

This crate provides the `lag_matrix` and related functions to create time-lagged versions of time series similar
to MATLAB's [`lagmatrix`](https://mathworks.com/help/econ/lagmatrix.html) for time series analysis.

## Install

```sh
cargo add timelag
```

## Features

- `ndarray`: Adds `LagMatrixFromArray` for [ndarray](https://crates.io/crates/ndarray)'s `Array1` and
  `Array2`. Each row of an `Array2` is one time series, whatever the memory order of the array.

## Examples

For singular time series:

```rust
use timelag::{lag_matrix, CreateLagMatrix};

let data = [1.0, 2.0, 3.0, 4.0];

// Using infinity for padding because NaN doesn't equal itself.
let lag = f64::INFINITY;
let padding = f64::INFINITY;

// Create three lagged versions.
// Use a stride of 5 for the rows, i.e. pad with one extra entry.
let lagged = lag_matrix(&data, 0..=3, lag, 5).unwrap();

assert_eq!(
    lagged,
    &[
        1.0, 2.0, 3.0, 4.0, padding, // original data
        lag, 1.0, 2.0, 3.0, padding, // first lag
        lag, lag, 1.0, 2.0, padding, // second lag
        lag, lag, lag, 1.0, padding, // third lag
    ]
);

// The function is also available via the CreateLagMatrix trait.
// All methods take an IntoIterator<Item = usize> for the lags.
// The stride can be defaulted to `0` to produce tightly-packed consecutive values.
let lagged = data.lag_matrix([0, 1, 2, 3], lag, 0).unwrap();
assert_eq!(
    lagged,
    &[
        1.0, 2.0, 3.0, 4.0,
        lag, 1.0, 2.0, 3.0,
        lag, lag, 1.0, 2.0,
        lag, lag, lag, 1.0,
    ]
);
```

For matrices with time series along their rows:

```rust
use timelag::{lag_matrix_2d, MatrixLayout};

let data = [
    1.0, 2.0, 3.0, 4.0,
    -1.0, -2.0, -3.0, -4.0
];

// Using infinity for padding because NaN doesn't equal itself.
let lag = f64::INFINITY;
let padding = f64::INFINITY;

let lagged = lag_matrix_2d(&data, MatrixLayout::RowMajor(4), 0..=3, lag, 5).unwrap();

assert_eq!(
    lagged,
    &[
        1.0, 2.0, 3.0, 4.0, padding, // original data
        -1.0, -2.0, -3.0, -4.0, padding,
        lag, 1.0, 2.0, 3.0, padding, // first lag
        lag, -1.0, -2.0, -3.0, padding,
        lag, lag, 1.0, 2.0, padding, // second lag
        lag, lag, -1.0, -2.0, padding,
        lag, lag, lag, 1.0, padding, // third lag
        lag, lag, lag, -1.0, padding,
    ]
);
```

For matrices with time series along their columns:

```rust
use timelag::{lag_matrix_2d, MatrixLayout};

let data = [
    1.0, -1.0,
    2.0, -2.0,
    3.0, -3.0,
    4.0, -4.0
];

// Using infinity for padding because NaN doesn't equal itself.
let lag = f64::INFINITY;
let padding = f64::INFINITY;

// Example row stride of nine: 2 time series × (1 original + 3 lags) + 1 extra padding.
let lagged = lag_matrix_2d(&data, MatrixLayout::ColumnMajor(4), 0..=3, lag, 9).unwrap();

assert_eq!(
    lagged,
    &[
        //   original
        //   |-----|    first lag
        //   |     |     |-----|    second lag
        //   |     |     |     |     |-----|    third lag
        //   |     |     |     |     |     |     |-----|
        //   ↓     ↓     ↓     ↓     ↓     ↓     ↓     ↓
        1.0, -1.0, lag, lag, lag, lag, lag, lag, padding,
        2.0, -2.0, 1.0, -1.0, lag, lag, lag, lag, padding,
        3.0, -3.0, 2.0, -2.0, 1.0, -1.0, lag, lag, padding,
        4.0, -4.0, 3.0, -3.0, 2.0, -2.0, 1.0, -1.0, padding
    ]
);
```

## MSRV

The minimum supported Rust version is 1.85. A raise of the MSRV is a minor release, and the
changelog records it.

## Contributing

See [CONTRIBUTING.md](https://github.com/sunsided/timelag-rs/blob/main/CONTRIBUTING.md).

## License

Licensed under the European Union Public Licence, version 1.2 ([EUPL-1.2](https://github.com/sunsided/timelag-rs/blob/main/LICENSE-EUPL-1.2)).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you shall be licensed as above, without any additional terms or conditions.
