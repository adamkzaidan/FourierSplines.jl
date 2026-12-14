# Run with julia --project=. examples/products.jl
using LinearAlgebra
using FourierSplines
using Printf

function products()
    V = SplineSpace([0.0, 0.3, 1.0])
    N = 2
    f(θ, t) = (1 + t) * cospi(4θ)
    u = interpolate(f, V, N)
    θ, t = 0.08, 0.27
    @assert isrealvalued(u)
    @assert dt(u, θ, t) ≈ cospi(4θ)
    @assert dtheta(u)(θ, t) ≈ -4π * (1 + t) * sinpi(4θ)
    @assert integrate_t(u, θ) ≈ 1.5cospi(4θ)

    # Exact result in a larger space. Only modes 0 and ±4 can occur.
    square = u * u
    @assert degree(space(square)) == 2 && bandwidth(square) == 4
    @assert square(θ, t) ≈ f(θ, t)^2
    @assert integrate(square) ≈ 7/6
    low = truncate_modes(square, N)

    # Keeping five phase samples would fold mode 4 onto -1. Linear convolution
    # and a nine-point discrete transform both avoid this contamination.
    naive = interpolate((θ, t) -> f(θ, t)^2, V, N)
    oversampled = interpolate((θ, t) -> f(θ, t)^2, V, N; samples=9)
    nodal = projected_product(u, u; bandwidth=N)
    orthogonal = project(low, V)
    @assert norm(naive[:, 1]) > 0.5
    @assert norm(nodal[:, 1]) < 1e-13
    @assert norm(nodal - oversampled) < 1e-13
    @assert norm(low - orthogonal) < norm(low - nodal)
    @assert integrate(orthogonal) ≈ integrate(low)
    @printf("Spurious mode 1, L² norm: 5 samples %.6f, 9 samples %.2e\n",
            norm(naive[:, 1]), norm(oversampled[:, 1]))
    @printf("Spline error after Fourier truncation: nodal %.6f, Galerkin %.6f\n",
            norm(low - nodal), norm(low - orthogonal))
    @printf("Integral of retained product: nodal %.6f, Galerkin %.6f, exact %.6f\n",
            real(integrate(nodal)), real(integrate(orthogonal)), real(integrate(square)))
end

function restriction()
    # R embeds the coarse space into a nested fine one. The L² adjoint then
    # restricts by orthogonal projection, while the coordinate transpose does not.
    V = SplineSpace([0.0, 0.3, 1.0])
    W = SplineSpace([0.0, 0.1, 0.3, 0.65, 1.0]; degree=2)
    basis = Matrix{Float64}(I, dimension(V), dimension(V))
    columns = [coefficients(resample(Spline(V, c), W)) for c in eachcol(basis)]
    R = SplineOperator(V, W, hcat(columns...))
    y = interpolate(t -> cispi(2t), W)
    projected = project(y, V)
    transpose_result = Spline(V, Matrix(R)' * coefficients(y))
    # Solve the normal equation in the function inner product.
    coarse = (R' * R) \ (R' * y)
    @assert opnorm(R) ≈ 1
    @assert norm(coarse - projected) < 1e-12
    @assert norm(R' * y - projected) < 1e-12
    @printf("Distance from L² restriction: adjoint %.2e, matrix transpose %.6f\n",
            norm(R' * y - projected), norm(transpose_result - projected))
end

products()
restriction()
