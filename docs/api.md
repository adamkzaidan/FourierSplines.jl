# FourierSplines API

Generated from package docstrings by [make.jl](make.jl). See the [mathematical guide](methods.md) for arithmetic, inner products and worked examples.

## Spaces and fields

### `SplineSpace`

```julia
SplineSpace(breakpoints; degree=1)
```

Continuous piecewise polynomials of degree at most `degree` on a closed interval. Breakpoints must be strictly increasing. Each element uses the Chebyshev–Lobatto nodes, sharing endpoints with its neighbors. Mesh arithmetic uses Float64.

### `Spline`

```julia
Spline(V, c)
```

Continuous spline with values `c` at `nodes(V)`. Call `s(t)` to evaluate. Values outside the closed domain throw a DomainError.

### `FourierSpline`

```julia
FourierSpline(V, C)
```

The function ∑ₖ sₖ(t) exp(2πikθ), with θ measured in turns. Each column of C stores nodal values of one coefficient spline, ordered from -N to N. Use `u[i,k]` for a nodal value, `u[:,k]` for the spline of mode k, `u(θ)` for a phase slice, and `u(θ,t)` for a point value.

### `space`

Return the spline space in the nonperiodic coordinate.

### `breaks`

Return a copy of the element boundaries (including both endpoints).

### `nodes`

Return a copy of the global interpolation nodes, in increasing order.

### `degree`

Return the polynomial degree on each element.

### `dimension`

Return the number of independent spline coefficients.

### `coefficients`

Return a copy of the nodal vector or nodal-by-Fourier-mode matrix.

### `modes`

The signed Fourier indices, in column order.

### `bandwidth`

Largest nonnegative Fourier index in the representation.

## Approximation

### `interpolate`

```julia
interpolate(f, V)
interpolate(f, V, N; samples=2N+1)
```

Interpolate `f(t)` at the nodes of `V`. With bandwidth `N`, sample `f(θ,t)` at equispaced phases in [0,1) and retain modes `-N:N` of the discrete Fourier transform. Oversampling reduces aliasing but does not guarantee its absence.

### `resample`

Interpolate onto another mesh or degree on the same interval, preserving Fourier modes.

### `truncate_modes`

Orthogonally truncate a finite Fourier expansion to modes -N:N without aliasing.

### `project`

```julia
project(u, W)
```

L²-orthogonal projection onto a new spline space on the same domain. The cross-mass matrix uses Gaussian quadrature on the common refinement. Fourier modes are projected independently with their bandwidth unchanged. Sparse mass solves require Float64 or ComplexF64 data after promotion.

### `projected_product`

```julia
projected_product(s, r)
projected_product(u, v; bandwidth=max(bandwidth(u), bandwidth(v)))
```

Interpolate the product at the original nodes of a shared spline space. For Fourier series, compute the requested modes of the full linear convolution. Use `project(u * v, space(u))` for an L² projection in the spline variable.

### `isrealvalued`

```julia
isrealvalued(u; atol=0, rtol=sqrt(eps(Float64)))
```

Test conjugate symmetry, including the zero mode. Tolerance is absolute plus relative to the largest nodal coefficient magnitude.

## Calculus and operators

### `dt`

```julia
dt(s, t)
dt(u, θ, t)
```

Evaluate the piecewise derivative in the spline variable. Take the right derivative at interior knots and the left derivative at the final endpoint.

### `dtheta`

Differentiate the finite Fourier expansion with respect to phase in turns.

### `integrate`

```julia
integrate(s)
integrate(u)
```

Integrate a spline over its interval, or a Fourier spline over the interval and one period in θ. Only the zero mode contributes to the latter.

### `integrate_t`

Integrate over the full spline interval at a fixed phase in turns.

### `mass_matrix`

```julia
mass_matrix(V)
```

Sparse L² Gram matrix of the nodal basis. Element quadrature integrates basis products exactly up to roundoff. Overlapping endpoint contributions are summed.

### `SplineOperator`

```julia
SplineOperator(V, W, A)
```

A linear map from `V` to `W` with nodal matrix `A`. Application to a Fourier spline acts independently on all modes. The adjoint `L'` and `opnorm(L)` use the continuous L² metric, while `Matrix(L)` exposes coordinates. Backslash solves square systems only. The adjoint uses a sparse mass solve with Float64 or ComplexF64 data.
