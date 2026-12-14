# When is padded convolution worth its workspace?

Run the [benchmark](run.jl) from the repository root. The optional benchmark project uses Julia 1.11 or later for its local `[sources]` entry. It installs FFTW.jl and BenchmarkTools separately from the library.

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark --threads=1 benchmark/run.jl
julia --project=benchmark --threads=1 benchmark/run.jl --profile
```

## Workload and comparison

We multiply two shifted, exponentially decaying fields with different boundary profiles, represented by `ComplexF64` matrices on a quadratic mesh. Every row contains modes $-N:N$. The operation under comparison interpolates the product at the existing spline nodes and keeps $-N:N$. It is useful when repeatedly applying a quadratic nonlinearity at fixed resolution.

* `projected_product(u,v)` sums only pairs whose indices add to a requested output mode. The inner update acts on contiguous columns. Work is $O(dN^2)$ for $d$ spline nodes.
* The comparison kernel in `run.jl` stores the two rows of signed input coefficients starting at array position one. Each row is zero-padded to the smallest $L\ge4N+1$ with prime factors in $\{2,3,5\}$. Two forward transforms, an elementwise product and a normalized inverse give the full **linear** convolution, since the product support has length $4N+1$. Its first column is frequency $-2N$, so we retain columns `N+1:3N+1`. Work is $O(dL\log L)$.
* `u * v` retains the entire product on a degree-four space with bandwidth $2N$. Its timings show the additional cost of retaining information. It solves a larger problem and is excluded from the speed ratios.

The FFT timings include zero-fill, input copies, transforms, cropping and construction of a new output. They assume repeated calls of the same size. The two scratch arrays and estimated FFT plans are created before timing. The direct path needs no equivalent setup. The scratch arrays alone use $32dL$ bytes in addition to the output. The benchmark closure owns mutable workspace and should be used serially.

The script checks the direct output against restriction of the enlarged product, then compares the FFT and direct coefficient matrices in relative Frobenius norm. The largest observed relative difference over the ten cases was $9.87\times10^{-16}$. The [products example](../examples/products.jl) separately checks aliasing and analytic identities.

## Measurements

Julia 1.13.4 on Windows x64, Intel Core Ultra X7 358H, BenchmarkTools 1.8.0 and FFTW.jl 1.10.0, with one Julia compute thread and one thread each for FFTW and BLAS. Each closure ran once before measurement. BenchmarkTools recorded up to 101 single-evaluation samples with a 0.6 second limit per trial. The timing columns give the first complete run after the allocation changes in `cbacbac`. The last column spans the ratios of trial medians over three independent Julia processes. On this shared machine absolute times varied substantially. The ranges describe these runs and carry no statistical confidence guarantee.

### Fourier refinement at 65 spline nodes

All times are medians in microseconds. Both nodal methods made three measured Julia allocations and used the same bytes per call in this run. The persistent FFT buffers are listed separately. Ratios above one favor FFT.

| $N$ | Direct μs | FFT μs | Bytes per call | Extra FFT buffer bytes | Direct / FFT range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 3.7 | 16.0 | 9,495 | 37,440 | 0.23–0.41 |
| 8 | 25.8 | 22.6 | 17,815 | 74,880 | 0.49–1.14 |
| 16 | 46.5 | 34.9 | 34,455 | 149,760 | 1.08–1.33 |
| 32 | 161.9 | 112.8 | 67,735 | 280,800 | 1.31–2.36 |
| 64 | 585.1 | 232.4 | 134,295 | 561,600 | 2.44–2.52 |
| 128 | 2,237.3 | 480.9 | 267,415 | 1,123,200 | 1.95–4.65 |
| 256 | 9,228.7 | 1,175.4 | 533,655 | 2,246,400 | 6.68–8.44 |

At $N=256$ the other two runs took 23.20 and 25.47 ms for direct convolution, and 3.47 and 3.02 ms for FFT. In all three runs the FFT path won at large bandwidth. At $N=8$ the winner changed. A reusable FFT plan is promising for repeated large transforms. These figures do not justify a universal crossover threshold or a mandatory FFT dependency.

### Mesh refinement at bandwidth 16

| Nodes | Direct μs | FFT μs | Bytes per nodal call | Enlarged product μs | Enlarged product bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 13.4 | 9.0 | 9,111 | 52.9 | 70,581 |
| 65 | 46.5 | 34.9 | 34,455 | 181.9 | 273,781 |
| 257 | 181.9 | 172.0 | 135,831 | 725.1 | 1,086,435 |
| 1,025 | 713.5 | 730.2 | 541,335 | 3,309.6 | 4,336,609 |

The direct time at fixed bandwidth grows roughly in proportion to the row count. At 1,025 nodes the FFT buffers alone occupy 2,361,600 bytes. Here the direct path was faster in all three runs, even though the smaller 65-node case favored FFT at the same bandwidth.

### Local evaluation and sparse assembly

The evaluation timing sums a quadratic spline at 1,000 ordered query points. It avoids allocating a result vector. Assembly forms the complete sparse mass matrix from a reference block. The two workloads have different scaling because evaluation finds one element per point and assembly visits all elements.

| Nodes | 1,000 queries μs | Query bytes | Mass matrix μs | Matrix assembly bytes |
| ---: | ---: | ---: | ---: | ---: |
| 65 | 11.2 | 0 | 6.9 | 40,555 |
| 1,025 | 45.4 | 0 | 174.3 | 567,077 |
| 8,193 | 82.3 | 0 | 1,103.9 | 4,495,157 |

## Optimization record

A warmed sampling profile of 350 direct products at $N=128$, $d=65$ put 1,133 of 1,291 product samples in the convolution update. The constructor copying the result accounted for 56 samples. Allocations revealed the same duplicate matrix. Internal kernels now transfer ownership of fresh matrices while public constructors still copy caller data. At that resolution the direct benchmark dropped from 534,830 to 267,415 bytes per call. The updated profile put 409 of 469 samples in the convolution update. Sampling counts are noisy, especially at short durations.

The optimized scalar path uses closed-form degree-one and degree-two cardinal polynomials. Aligned mass assembly computes the reference block once and scales it by each element length. The package tests verify polynomial reproduction and projection identities. The benchmark assertions verify product consistency at every measured resolution.
