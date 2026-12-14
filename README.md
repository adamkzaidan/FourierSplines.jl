# FourierSplines.jl

Approximate a function that repeats in one direction and varies on uneven length scales in another. A Fourier series handles the periodic coordinate. Continuous piecewise polynomials let you put resolution near a boundary, a narrow pulse or a sharp transition.

**What does a better mesh buy?** In a harmonic extension problem, clustering 64 quadratic elements near the boundary reduced the relative $L^2$ error from $3.53\times10^{-4}$ to $5.35\times10^{-6}$. Both approximations used 129 spline nodes and 193 Fourier modes. That factor of 66 is specific to the peak and meshes below.

![At a boundary peak the graded quadratic spline follows the analytic profile closely. Relative error falls as the mesh is refined.](docs/harmonic.svg)

[Run the experiment](examples/harmonic.jl) · [Error analysis](docs/experiments.md) · [Mathematical guide](docs/methods.md) · [API reference](docs/api.md) · [Benchmarks](benchmark/README.md)

## Installation

Use Julia 1.10 or later. Run these commands inside this checkout so that Julia loads the redesigned code. The core uses only `LinearAlgebra` and `SparseArrays`.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=.
```

To work from another Julia environment, enter `]` at its REPL prompt and run `develop /path/to/FourierSplines.jl` with the path to this checkout.

## Represent a periodic field

The phase $\theta$ is in turns, so adding one gives the same point. Each column in the coefficient matrix holds values of a spline $s_k$ at the common interpolation nodes.

$$
u(\theta,t)=\sum_{k=-N}^{N}s_k(t)e^{2\pi i k\theta}.
$$

```julia
using FourierSplines, LinearAlgebra

V = SplineSpace([0.0, 0.15, 0.5, 1.0]; degree=2)
f(θ, t) = (1 + t)^2 * cospi(2θ)
u = interpolate(f, V, 1)

@assert isrealvalued(u)
@assert u(0.125, 0.4) ≈ f(0.125, 0.4)
@assert u[:, 1](0.4) ≈ (1 + 0.4)^2 / 2
@assert norm(u)^2 ≈ 31/10

square = u * u
@assert degree(space(square)) == 4 && bandwidth(square) == 2
@assert integrate(square) ≈ 31/10
```

The square above doubles both the polynomial degree and the bandwidth. When memory or a downstream algorithm requires the original space, choose the approximation explicitly.

| Expression | Meaning |
| --- | --- |
| `u * v` | Pointwise product on a common mesh, retaining all modes and the summed degree |
| `projected_product(u, v; bandwidth=N)` | Nodal interpolation on a shared spline grid and linear Fourier convolution restricted to `-N:N` |
| `project(truncate_modes(u * v, N), V)` | Orthogonal $L^2$ projection onto the chosen tensor space |
| `resample(u, V)` | Interpolation in the spline variable at new nodes |

## Resolve a boundary layer

The Poisson kernel extends a narrow periodic peak harmonically into a strip. Its high modes decay rapidly with distance $t$ from the boundary. A uniform grid spends many points where the field has already become nearly constant. The experiment uses the known solution to measure discretization error directly.

```julia
using FourierSplines

δ, N, m = 0.03, 96, 64
V = SplineSpace([(j/m)^2 for j in 0:m]; degree=2)
C = [exp(-2π * abs(k) * (t + δ)) for t in nodes(V), k in -N:N]
u = FourierSpline(V, C)
@assert integrate(u) ≈ 1
@assert isapprox(real(u(0.023, 0.014)), 5.727878; atol=1e-6)
```

Increasing $N$ from 64 to 96 on this mesh changes the relative error by less than 0.3%. The Fourier tail is already small. Further accuracy requires refining the splines. The [derivation and convergence tables](docs/experiments.md) separate both errors.

## Test and reproduce

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. examples/harmonic.jl
julia --project=. examples/products.jl
julia --project=. docs/make.jl
```

The first example regenerates the figure and prints the refinement study. The second measures aliasing in a squared wave and checks why the function-space adjoint differs from the coordinate transpose. The documentation script runs the Julia blocks in this README and the mathematical guide, then rebuilds the API reference. The [optional benchmark project](benchmark/README.md) compares direct convolution with padded FFTs using Julia 1.11 or later.

## Scope and development

The spline basis is nodal, with shared element endpoints and no enforced continuity of higher derivatives. `dt` evaluates a one-sided derivative at a breakpoint. `dtheta` differentiates Fourier coefficients. The sparse mass matrix defines integration, projection and the adjoint of `SplineOperator`. See the [implementation guide](docs/methods.md) for formulas, costs and numerical limits.

This development version replaces the prototype API. Mesh and quadrature arithmetic use Float64. Sampled nonlinear expressions can alias. Repeated exact products can grow expensive, and the operator norm uses dense factorizations. The harmonic experiment evaluates an analytic solution and its approximations. It does not solve a general boundary-value problem.

Background reading includes the [Poisson kernel](https://mathworld.wolfram.com/PoissonKernel.html), [Fourier interpolation and aliasing](https://people.maths.ox.ac.uk/trefethen/trigpaper.pdf) and [Gaussian quadrature](https://dlmf.nist.gov/3.5).

## Credits

Adam Zaidan created FourierSplines.jl in 2023 and directed its redesign in collaboration with OpenAI Codex. Codex contributed to the numerical algorithms, implementation, tests, computational experiments and documentation.

Released under the [MIT license](LICENSE).
