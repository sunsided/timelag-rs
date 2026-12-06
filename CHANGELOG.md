# Changelog

All notable changes to this project will be documented in this file.
This project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## [0.5.2](https://github.com/sunsided/timelag-rs/compare/v0.5.1...v0.5.2) - 2026-12-06

### Dependencies

- Bump the cargo-major group across 1 directory with 2 updates

### Fixed

- Fix publish workflow failing on its own log file

## [0.5.1](https://github.com/sunsided/timelag-rs/compare/v0.5.0...v0.5.1) - 2026-12-06

### Added

- Add release-plz and tag-triggered crates.io publishing
- Add CONTRIBUTING.md
- Add prek hooks and Copilot review instructions
- Add property tests, a fuzz target and a documented bench main
- Add REUSE licensing metadata
- Add cargo-deny, Dependabot, typos and MSRV
- Add Codecov configuration
- Add Taskfile and hardened CI workflows
- Add code coverage badge
- Add code coverage
- Add badge about unsafe code

### Changed

- Build fuzz targets for the GNU target in CI
- Enable pedantic and High-assurance lints
- Align README badges and sections with the baseline
- Render mermaid diagrams on docs.rs
- Explain why Array2 input is normalized to standard layout
- Update tea.yaml

### Fixed

- Fix output size overflow and remove unchecked indexing in lag_matrix_2d
- Fix lag validation, ndarray shapes and unsafe guard
- Fix tag in CHANGELOG.md

### Fixed

- A lag greater than the series length now returns `LagError::LagExceedsValueCount`
  instead of panicking (or causing undefined behavior with the `unsafe` feature).
  Repeated lags (e.g. `[0, 0, 0]`) are no longer rejected when there are more lags than values.
- `lag_matrix_2d` with `MatrixLayout::RowMajor` and a stride of `0` now uses the series length
  as the row stride, as documented.
- The `ndarray` conversions now return correctly shaped arrays for non-square inputs and for
  a row stride equal to the series length.
- `Array2::lag_matrix` always treats rows as time series, independent of the array's memory order.
  Previously, column-major (Fortran-order) arrays produced scrambled output.
- `#![forbid(unsafe_code)]` now applies to the whole crate.
- Fixed the README examples and the `EmptyData` error message.

### Removed

- The `unsafe` feature no longer has any effect and will be removed in a future release.

## [0.5.0] - 2024-11-09

[0.5.0]: https://github.com/sunsided/timelag-rs/releases/tag/v0.5.0

### Added

- Added `Into<Box[T]>` for `TimeLag`.
- The crate is now explicitly labeled `forbid(unsafe)` unless the `unsafe` feature is enabled.

### Changed

- Upgraded `ndarray` from 0.15 to 0.16.

### Internal

- Add criterion benchmarks to the project.
- Change `Into<_>` implementations to `From<_>` for broader support.

## [0.4.0] - 2023-09-02

[0.4.0]: https://github.com/sunsided/timelag-rs/releases/tag/0.4.0

### Changed

- [#2](https://github.com/sunsided/timelag-rs/pull/2):
  Changed functions operating on slices to return a `LagMatrix` struct
  providing meta information about the generated matrix.
- [#3](https://github.com/sunsided/timelag-rs/pull/3):
  Lag indices can now be specified as any `IntoIterator<Item = usize>`, e.g. range, array or slice.

## [0.3.0] - 2023-09-02

[0.3.0]: https://github.com/sunsided/timelag-rs/releases/tag/0.3.0

### Added

- [#1](https://github.com/sunsided/timelag-rs/pull/1):
  Added support for `ndarray::Array1` and `ndarray::Array2` inputs via the `ndarray` feature.

### Changed

- Renamed `MatrixLayout::RowWise` and `MatrixLayout::ColumnWise` to
  `MatrixLayout::RowMajor` and `MatrixLayout::ColumnMajor`.

## [0.2.0] - 2023-09-02

[0.2.0]: https://github.com/sunsided/timelag-rs/releases/tag/0.2.0

### Added

- Added `lag_matrix_2d` with `MatrixLayout::RowWise` and `MatrixLayout::ColumnWise` support.

## [0.1.0] - 2023-09-01

[0.1.0]: https://github.com/sunsided/timelag-rs/releases/tag/0.1.0

## Added

- Added the `lag_matrix` function, as well as `CreateLagMatrix` trait for slice-able types of copyable data.

### Internal

- 🎉 Initial release.
