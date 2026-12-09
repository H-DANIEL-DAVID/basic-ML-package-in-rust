# Machine learning package in rust

A lightweight matrix and linear regression engine written from scratch in Rust.


## Why Nr?
High-level Python/ML frameworks hide memory layout, cache behavior, and allocation overhead behind abstractions. So for improving my low level intiution, I have created the Nr package which is a basic Matrix engine written in pure rust which I am using to showcase the low level optimisation techniques used in high performance engines and use it play around and optimise even more.

## What's Currently Inside

- **`Matrix` (`src/main.rs`):** Flat 1D row-major `Vec<f64>` storage (`r * cols + c`) with indexing helpers (`get`, `set`), transpose (`t`), elementwise/bias ops, and `collapse`.
- **Matrix Multiplication Variants:**
  - `matmul`: Naive `i -> k -> j` loop returning a new `Matrix`.
  - `matmul_into`: Pre-allocated output target (`z`) to avoid extra output allocations.
  - `tiled_matmul`: Cache-blocked (`ii`, `kk`, `jj`) multiplication with slice `.iter_mut().zip()` inner loops.
- **Linear Regression Demo (`main`):** Runs 100 gradient-descent steps on a `1x5` input/target pair (`y = 2x`) with a `5x5` weight matrix and `1x5` bias.

## Core techniques
- Whether it be CPU registers, L1/L2/L3 cache or Ram, in all of them memory is stored as continous 1 dimensional arrays so instead of using nested Vectors for arrays we use a 1D vector with indexing to for fast data lookups.
- Usage of indexing inside functions instead of get/set functions to avoid function calling overhead.
- Using in-place mutations instead of allocating new memory every forward, drastically speeding up for large epoch runs.
- Instead of using i-j-k loop in matmul which can cause cache misses, I use i-k-j loop in which we get the first matrix's value and pin it to the cpu register which helps us reuse the same value without reading the same value again and again in a loop and looping in this way maximizes cache hits which helps LLVM auto vectorize multiple bits in a single cycle.
- To efficiently exploit L1/L2 cache, I created a tiled matmul fn which takes chunks of the matrices and perfoms matmul of those chunks while keeping those data hot in cache in order to maximize throughput.
- Usage of f32 instead of f64 to double the number of numbers LLVM can fit inside a CPU register with an instruction set like AVX2, nearly doubling performance. 

## Benchmarks
`Testings done on Matrix Multiplication on two matrices of size (1000,100) and (100,1000) for 1000 iterations with release mode.`

- matmul:
  12.0735748s
- matmul_into:
  9.4981737s
- tiled_matmul(tile = 32):
  10.6975781s

Here matmul comes last because of allocating a 1000 X 1000 matrix every forward pass which slows it down. Tiled matmul is supposed to faster than matmul_into but for a small matrix size , the cache sizes are large enough in modern CPUs to not need tiling which makes the extra loops and compute reduce its speed compared to matmul_into
  

## Running It

Run in release mode for LLVM optimizations:

```bash
cargo run --release
```
