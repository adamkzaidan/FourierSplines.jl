# Two numerical experiments

The following runs use Julia 1.13.4 and floating-point arithmetic. Both scripts are independent, use standard libraries and contain numerical assertions. Run them from the checkout.

```sh
julia --project=. examples/harmonic.jl
julia --project=. examples/products.jl
```

## Where should the mesh be fine?

[Source and figure generator](../examples/harmonic.jl)

Consider Laplace's equation $u_{\theta\theta}+u_{tt}=0$ for $\theta\in\mathbb R/\mathbb Z$, $t>0$. Set $\delta=0.03$, $q(t)=e^{-2\pi(t+\delta)}$. We prescribe at $t=0$ the trace of the [Poisson kernel](https://mathworld.wolfram.com/PoissonKernel.html) with the normalization for period one. The bounded solution is

$$
u(\theta,t)=\frac{1-q(t)^2}{1-2q(t)\cos(2\pi\theta)+q(t)^2}
=\sum_{k\in\mathbb Z} q(t)^{|k|}e^{2\pi i k\theta}.
$$

The geometric series gives the rational formula, and each term is harmonic. The offset ensures absolute convergence together with all derivatives on the closed half-strip. Mode $k\ne 0$ has decay length $1/(2\pi |k|)$. The closer we are to the boundary, the more modes matter. Near $t=1$ the mean already dominates.

We restrict the experiment to $0\le t\le1$. At each interpolation node we supply the **analytic Fourier coefficients**, eliminating angular sampling error. The discretization keeps $|k|\le N$ and interpolates each retained coefficient in $t$. This isolates the effect of spline resolution and Fourier truncation.

![Cross-section and relative L² convergence for the harmonic extension](harmonic.svg)

The left panel is a slice at the peak. Markers show interpolation nodes within the displayed part of the interval. The right panel reports an error over the entire strip. Doubling the element count doubles the number of intervals in the spline variable, with the angular bandwidth fixed.

### Error budget

Write $s_k$ for the numerical spline and $U$ for the truncated field. The zero mode is exactly one, and the positive and negative coefficients coincide. Parseval gives

$$
\|u-U\|_2^2 =
2\sum_{k=1}^N\int_0^1 |s_k(t)-q(t)^k|^2\,dt+R_N^2,
\qquad
R_N^2=\sum_{k=N+1}^{\infty}
\frac{e^{-4\pi k\delta}(1-e^{-4\pi k})}{2\pi k}.
$$

The reported error divides the square root by $\|u\|_2=\sqrt{1+R_0^2}$. Computing the positive tail directly avoids subtracting two almost equal energies. For $a=e^{-4\pi\delta}$ the ratio of successive summands is less than $a$, since $(1-e^{-4\pi k})/k$ decreases with $k$. After adding a term $z$ we stop when $za/(1-a)$ falls below a floating-point spacing of the partial sum.

For the retained terms, the example applies 32-point Gauss–Legendre quadrature separately on each element. A polynomial quadrature rule has no exactness guarantee for this exponential residual. Comparing 16 and 32 points changed the computed relative errors across the mesh study by at most $8.6\times10^{-12}$ in relative terms. An earlier comparison of 8 and 16 points gave about $3.0\times10^{-5}$, motivating the higher orders. This refinement check measures consistency. It does not bound the true quadrature error.

### Refining the splines

For uniform meshes, $b_j=j/m$. For graded meshes, $b_j=(j/m)^2$. The latter starts with width $m^{-2}$ while the broadest element still has width less than $2/m$. The following table fixes $N=96$. Entries are relative $L^2$ errors.

| Elements $m$ | Uniform linear | Uniform quadratic | Graded quadratic |
| ---: | ---: | ---: | ---: |
| 8 | 1.379e-1 | 3.767e-2 | 2.550e-3 |
| 16 | 5.489e-2 | 1.043e-2 | 3.368e-4 |
| 32 | 1.822e-2 | 2.173e-3 | 4.269e-5 |
| 64 | 5.204e-3 | 3.531e-4 | 5.355e-6 |
| 128 | 1.364e-3 | 4.887e-5 | 6.699e-7 |
| 256 | 3.458e-4 | 6.302e-6 | 8.376e-8 |

The local interpolation remainder at degree $p$ contains a product of $p+1$ distances to the nodes times the $(p+1)$st derivative divided by $(p+1)!$. At fixed bandwidth and bounded derivatives, this predicts order $p+1$ in maximum element width for the retained coefficients. On the last doubling the rates $\log_2(E_m/E_{2m})$ are **1.980, 2.955 and 3.000**. Continued refinement must eventually reach the Fourier tail.

The two quadratic columns use identical coefficient counts. At $m=64$ the error ratio is **65.94**. For a comparison across degrees at fixed cost, use 128 linear elements and 64 quadratic elements. Both have 129 spline nodes. Grading helps here because the location of the steep features is known. A displaced feature or less regular data may call for a different mesh.

### Refining the Fourier modes

At 64 graded quadratic elements, `truncate_modes` changes only $N$.

| Bandwidth $N$ | Relative Fourier tail | Total relative error |
| ---: | ---: | ---: |
| 4 | 9.975e-2 | 9.975e-2 |
| 8 | 3.662e-2 | 3.662e-2 |
| 16 | 6.108e-3 | 6.108e-3 |
| 32 | 2.198e-4 | 2.199e-4 |
| 48 | 8.920e-6 | 1.040e-5 |
| 64 | 3.813e-7 | 5.368e-6 |
| 96 | 7.532e-10 | 5.355e-6 |

The tail decreases geometrically up to a slowly varying factor. Above $N=64$ refining in phase alone gives little improvement. As a separate check, evaluating the field at $(0.023,0.014)$ gives 5.72787798 at $N=96$, compared with 5.72786515 from the rational formula. A local error need not equal a global relative norm.

## What survives a nonlinear product?

[Source](../examples/products.jl)

Start with $f(\theta,t)=(1+t)\cos(4\pi\theta)$ on $[0,1]$ in both variables. Bandwidth two and linear splines represent this field exactly in exact arithmetic. Its square is $(1+t)^2(1+\cos(8\pi\theta))/2$. The bandwidth doubles and so does the polynomial degree.

On the linear mesh with breaks $0,0.3,1$ the example compares three distinct effects.

1. **Angular aliasing.** At five equispaced phases, frequencies $4$ and $-1$ agree. Squaring the samples and taking a DFT gives a spurious mode of spline norm 0.638930 at frequency one. With nine samples that norm falls to $3.13\times10^{-16}$. Truncated linear convolution also avoids folding.
2. **Spline projection.** First restrict the exact square to bandwidth two. Relative to this retained field, nodal interpolation gives an absolute $L^2$ error of 0.037694 and orthogonal projection gives 0.017180. The former changes the integral to 1.197500. The latter preserves $7/6$ to rounding precision.
3. **Adjoint geometry.** Refine the linear space to a nested quadratic space. The embedding $R$ preserves functions and has induced norm one. Thus $R^\dagger R=I$ and $R^\dagger$ is the orthogonal restriction. For the interpolated wave $e^{2\pi i t}$, using `R'` gives a distance of about $2.3\times10^{-16}$ from independently assembled projection. Using `Matrix(R)'` gives 0.616799. This distinction matters whenever a coarse solver pulls information back from a finer grid.

The script also checks analytic derivatives and integrals of the original field. See the [mathematical guide](methods.md) for the derivation of the weighted adjoint.
