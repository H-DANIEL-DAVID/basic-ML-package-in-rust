# Machine learning package in rust

A lightweight matrix and linear regression engine written from scratch in Rust using a flat row-major `Vec<f64>` layout.

## What's Currently Inside

- **`Matrix` (`src/main.rs`):** Flat 1D row-major `Vec<f64>` storage (`r * cols + c`) with indexing helpers (`get`, `set`), transpose (`t`), elementwise/bias ops, and `collapse`.
- **Matrix Multiplication Variants:**
  - `matmul`: Naive `i -> k -> j` loop returning a new `Matrix`.
  - `matmul_into`: Pre-allocated output target (`z`) to avoid extra output allocations.
  - `tiled_matmul`: Cache-blocked (`ii`, `kk`, `jj`) multiplication with slice `.iter_mut().zip()` inner loops.
- **Linear Regression Demo (`main`):** Runs 100 gradient-descent steps on a `1x5` input/target pair (`y = 2x`) with a `5x5` weight matrix and `1x5` bias.

## Running It

Run in release mode for optimizations:

```bash
cargo run --release
