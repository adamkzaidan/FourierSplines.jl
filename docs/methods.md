# Function spaces and numerical methods

[Overview](../README.md) · [API](api.md) · [Experiments](experiments.md) · [Measured costs](../benchmark/README.md)

## One variable at a time

Let $a=b_0<\cdots<b_m=b$. A `SplineSpace` of degree $p\ge1$ is

$$
V=\{s\in C[a,b]\mid s|_{[b_j,b_{j+1}]}\in\mathcal P_p\}.
$$

Adjacent polynomial pieces share a value at their common endpoint. The other $p-1$ local values lie at the affine images of the Chebyshev–Lobatto points $\xi_i=(1-\cos(\pi i/p))/2$ on the reference interval. Thus `dimension(V) == m*p + 1`. The basis is cardinal, so a coefficient is a value at a physical node. `breaks(V)` returns the element boundaries, while `nodes(V)` includes the interior points. These accessors and `coefficients` return copies.

For $F_N=\operatorname{span}\{e^{2\pi i k\theta}\}_{k=-N}^N$, `FourierSpline(V, C)` is a member of $F_N\otimes V$. It stores a matrix of size $(mp+1)\times(2N+1)$. Column $k+N+1$ contains the nodal values of the coefficient function $s_k$. Consecutive nodal values of a mode are contiguous in Julia memory. An odd column count gives a unique zero mode and a partner for each positive frequency. Real-valued fields satisfy $s_{-k}=\overline{s_k}$, including a real mean. `isrealvalued` checks this condition up to tolerance. Evaluation keeps complex arithmetic.

```julia
using FourierSplines

V = SplineSpace([-1.0, 0.0, 1.0]; degree=2)
a = nodes(V)
C = hcat(im .* a, a.^2, -im .* a)
u = FourierSpline(V, C)             # t² + 2t sin(2πθ)
@assert modes(u) == -1:1
@assert isrealvalued(u)
@assert u[1, -1] == -im
@assert u[:, 0](0.4) ≈ 0.16
@assert u(0.25)(0.4) ≈ 0.96
@assert u(-0.75, 0.4) ≈ 0.96
```

### Evaluation and differentiation

A binary search selects the element. For linear and quadratic evaluation, the code evaluates the two or three basis functions directly. Higher degrees and quadrature assembly use barycentric weights $w_j=(-1)^j$ with the endpoint weights halved. The standard quotient contains terms $w_j/(x-\xi_j)$. For a nearest node $\xi_q$, multiply numerator and denominator by $x-\xi_q$ and take the term at $q$ to be $w_q$. Each remaining ratio has magnitude at most one. This scaled form avoids division by a tiny distance at a node.

Write the scaled terms as $b_j$ and $S=\sum b_j$. The basis functions are $\ell_j=b_j/S$ and their derivatives are $\ell_j'=(b_j'-\ell_j S')/S$. For $j\ne q$,

$$
b_j' = w_j \frac{\xi_q-\xi_j}{(x-\xi_j)^2}.
$$

The term $b_q$ is constant on this stencil. Scaling by the inverse element width converts reference derivatives to physical ones. `dt(s,t)` takes the derivative from the right at an interior breakpoint and from the left at $b$. It returns a value since the derivative of a continuous piecewise polynomial can jump. `dtheta(u)` returns another field by multiplying mode $k$ by $2\pi i k$. The phase unit is one turn.

```julia
using FourierSplines

V = SplineSpace([0.0, 0.5, 1.0])
s = Spline(V, [0.0, 1.0, 0.0])
@assert s(0.5) == 1
@assert dt(s, 0.5) == -2
@assert dt(s, 1.0) == -2
u = interpolate((θ,t) -> t * sinpi(2θ), V, 1)
@assert dtheta(u)(0.0, 0.4) ≈ 0.8π
@assert dt(u, 0.25, 0.5) ≈ 1
@assert integrate(s) ≈ 0.5
```

### Interpolation, aliasing and products

`interpolate(f, V)` samples `f(t)` at the nodes. The periodic overload with $M$ samples computes

$$
C_{i,k+N+1}=\frac{1}{M}\sum_{j=0}^{M-1}f(j/M,t_i)e^{-2\pi i k j/M},
\quad -N\le k\le N.
$$

With $M=2N+1$ this interpolates the sampled phase data. A larger $M$ retains only the requested modes. Distinct true frequencies congruent modulo $M$ contribute to the same discrete coefficient. For a bandlimited input of bandwidth $K\ge N$, $M>K+N$ suffices to exclude other contributions to each retained frequency. For a general nonlinear transform, increase the sampling rate and compare coefficients. Increasing the rate in phase leaves interpolation error in $t$ untouched. [Wright et al., Section 3](https://people.maths.ox.ac.uk/trefethen/trigpaper.pdf) derive the aliasing identity.

For two fields, the exact product has coefficients $r_k=\sum_\ell s_\ell v_{k-\ell}$. A degree-$p$ and a degree-$q$ piece give degree at most $p+q$ on each element of the union mesh. The degrees and bandwidths thus **add**. `u * v` interpolates both factors on the common mesh at degree $p+q$ and convolves their signed modes. This recovers the product within floating-point error. Addition and subtraction use the maximum of each degree and bandwidth, zero-filling missing modes.

`projected_product` fixes the shared spline space. It computes the requested linear convolution at the original nodes. The approximation in $t$ is interpolation and the Fourier restriction is orthogonal truncation. It has no circular wraparound. The two projections generally differ in the spline variable, even for the simple square below.

```julia
using FourierSplines, LinearAlgebra

V = SplineSpace([0.0, 1.0])
s = interpolate(identity, V)
q = s * s
nodal = projected_product(s, s)
best = project(q, V)
@assert q(0.5) ≈ 0.25
@assert nodal(0.5) ≈ 0.5
@assert best(0.5) ≈ 1/3
@assert norm(q - best) < norm(q - nodal)
@assert abs(dot(q - best, s)) < 1e-13
```

## Integration and orthogonal projection

The continuous inner product is conjugate linear in the first argument. For trial functions in $V$ and test functions in $W$ let

$$
(B_{WV})_{ij}=\int_a^b \overline{\phi_i^W(t)}\phi_j^V(t)\,dt,\qquad
M_V=B_{VV}.
$$

On each cell of the common refinement the integrand has degree at most $p+q$. Gauss–Legendre quadrature with $\lceil(p+q+1)/2\rceil$ points integrates this degree in exact arithmetic. A symmetric tridiagonal eigenproblem gives the abscissas and weights. See [NIST DLMF Section 3.5](https://dlmf.nist.gov/3.5). Assembly adds the contributions at shared nodes into a sparse matrix. For aligned meshes, all local matrices are scalar multiples of a single reference block, computed once per assembly.

For coefficient vectors $c,d$ in $W,V$ the inner product is $c^* B_{WV}d$. Fourier orthogonality pairs only matching frequencies in `dot(u, v)`. `norm(u)` measures the continuous $L^2$ norm, with scaling to reduce overflow during squaring. Since the spline basis sums to one, `integrate(s)` is $\mathbf 1^T M_V c$. Integrating also over the circle kills every nonzero Fourier mode. To integrate over $t$ at a fixed phase instead, use `integrate_t(u, θ)`.

`project(u,W)` enforces orthogonality of the residual to every test function, giving $M_W D=B_{WV}C$. The positive-definite mass matrix admits a sparse Cholesky factorization, reused across the Fourier columns in a call. By comparison, `resample(u,W)` evaluates at the target nodes. This preserves the full input when $V\subseteq W$. For a coarser space it generally changes the integral. Orthogonal projection preserves the integral because constants belong to $W$.

## Coordinate matrices and adjoints

`SplineOperator(V,W,A)` acts on a spline in $V$ by left multiplication. It applies independently to each column of a Fourier spline. Composition checks that the intermediate spaces agree. Backslash solves square coordinate systems using Julia's matrix solver. A rectangular least-squares problem requires a metric choice.

For $A:V\to W$, the identity $\langle Ac,d\rangle_W=\langle c,A^\dagger d\rangle_V$ implies

$$
M_V A^\dagger=A^* M_W.
$$

Consequently `L'` solves with the domain mass matrix. `Matrix(L)'` gives the Euclidean coordinate adjoint. With $M_V=R^*R$ and $M_W=S^*S$, the induced function norm is $\|S A R^{-1}\|_2$. `opnorm(L)` forms this dense matrix using a triangular solve and computes its largest singular value. The example [products.jl](../examples/products.jl) checks an adjoint between spaces of different dimensions.

```julia
using FourierSplines, LinearAlgebra

V = SplineSpace([0.0, 0.25, 1.0])
A = SplineOperator(V, V, [2.0 1 0; 0 2 1; 0 0 2])
x = Spline(V, [1.0, 2.0, -1.0])
y = Spline(V, [1im, 0, -1])
@assert dot(A * x, y) ≈ dot(x, A' * y)
@assert norm(A \ (A * x) - x) < 1e-13
@assert norm(A * x) ≤ opnorm(A) * norm(x) + 1e-13
```

## Costs and numerical limits

Let $d=mp+1$ and $K=2N+1$. The table gives leading costs for moderate degree. Constants depend on the scalar type. Matrix products may use threaded BLAS.

| Operation | Work and storage considerations |
| --- | --- |
| Point evaluation | $O(\log d + K(p+1))$ with one shared local stencil |
| Many evaluations on the same phase slice | Build `u(θ)` once in $O(dK)$, then each spline query costs $O(\log d+p)$ |
| Interpolation from $M$ phase samples | Direct DFT in $O(dMK)$, with $dM$ field samples and an $M\times K$ transform |
| Nodal convolution | $O(dK_1K_2)$ upper bound, skipping pairs outside the requested bandwidth |
| Exact product | Resample both inputs and convolve on $d'$ nodes, with $K_1+K_2-1$ output columns |
| Mass and projection | Local dense blocks assembled sparsely. A degree-$p$ mass matrix has at most $2p+1$ nonzeros per row and is banded. Each projection assembles and factors afresh |
| Adjoint and operator norm | The adjoint materializes its result even for sparse input. For square size $d$ the dense norm calculation takes $O(d^3)$ work and $O(d^2)$ storage |

Use moderate degree and resolve steep features locally. Closely spaced Float64 breakpoints can make differentiation inaccurate, amplify the condition number of the mass matrix or collapse interior nodes. Constructors reject coincident nodes. Domain endpoints must agree exactly for mesh transfer. Outside the closed interval, evaluation throws `DomainError`. A large angular argument can lose fractional-turn precision before evaluation. Retain phase modulo one when possible.

Use floating-point coefficients for numerical workflows. The mesh, phase and quadrature machinery is built around Float64. Integer-only arithmetic can overflow, and higher-precision coefficient types alone cannot improve grid precision. The sparse mass solves used by projection and operator adjoints require a Float64 or ComplexF64 right-hand side after promotion. The package supplies neither interval enclosures nor a posteriori error guarantees.

## Source map and migration

| File | Responsibility |
| --- | --- |
| [splines.jl](../src/splines.jl) | Validated spaces, local cardinal functions, evaluation and spline arithmetic |
| [fourier.jl](../src/fourier.jl) | Signed indexing, phase sampling, differentiation and convolution |
| [projection.jl](../src/projection.jl) | Quadrature, sparse assembly, inner products and projection |
| [operators.jl](../src/operators.jl) | Operator algebra, solves and metric-aware adjoints |

The earlier `Knots` order flag supported piecewise linear evaluation only. Construct `SplineSpace(old_knots; degree=1)` for that representation. The old nodal product corresponds to `projected_product` with the full desired Fourier bandwidth. The previous coefficient norms have different units from the continuous norm. Apply `norm` to `coefficients(u)` explicitly when coefficient size is the desired quantity. `SplineOperator` replaces `SplineLinOp`. The redesign has no dependency on DelayMaps.jl.
