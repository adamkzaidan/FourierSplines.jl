# Golub–Welsch for [0,1]: the weights sum to one after the affine change.
function _gauss(n)
    β = [i / sqrt(4i^2 - 1) for i in 1:(n - 1)]
    J = SymTridiagonal(zeros(n), β)
    λ, Q = eigen(J)
    return (λ .+ 1) ./ 2, Q[1,:].^2
end

function _local_basis(V, a, b, ξ)
    e = searchsortedlast(V.mesh, a)
    h = V.mesh[e+1] - V.mesh[e]
    # Transform reference coordinates directly between elements. Forming the
    # physical quadrature points first loses digits on narrow shifted meshes.
    q = @. (a - V.mesh[e]) / h + ξ * ((b - a) / h)
    B = reduce(hcat, [_basis(V.reference, t, false) for t in q])
    return (e - 1) * degree(V), B
end

# Rows are test functions from W, columns are trial functions from V.
# On a common subelement the polynomial degree is at most p + q.
function _cross_mass(W, V)
    _same_domain(W, V)
    aligned = W.mesh == V.mesh
    mesh = aligned ? W.mesh : sort!(union(W.mesh, V.mesh))
    ξ, weights = _gauss(cld(degree(W) + degree(V) + 1, 2))
    count = (length(mesh) - 1) * (degree(W) + 1) * (degree(V) + 1)
    rows, cols = Vector{Int}(undef, count), Vector{Int}(undef, count)
    values = Vector{Float64}(undef, count)
    # With aligned breakpoints, each element uses the same reference matrix.
    if aligned
        a, b = mesh[1], mesh[2]
        _, BW = _local_basis(W, a, b, ξ)
        _, BV = _local_basis(V, a, b, ξ)
        reference = BW * Diagonal(weights) * transpose(BV)
    end
    n = 0
    for e in 1:(length(mesh) - 1)
        a, b = mesh[e], mesh[e+1]
        if aligned
            i₀, j₀ = (e - 1) * degree(W), (e - 1) * degree(V)
            M = reference
        else
            i₀, BW = _local_basis(W, a, b, ξ)
            j₀, BV = _local_basis(V, a, b, ξ)
            M = BW * Diagonal(weights) * transpose(BV)
        end
        for j in axes(M, 2), i in axes(M, 1)
            n += 1
            rows[n] = i₀ + i
            cols[n] = j₀ + j
            values[n] = (b - a) * M[i,j]
        end
    end
    return sparse(rows, cols, values, dimension(W), dimension(V))
end

"""
    mass_matrix(V)

Sparse L² Gram matrix of the nodal basis. Element quadrature integrates basis
products exactly up to roundoff. Overlapping endpoint contributions are summed.
"""
function mass_matrix(V::SplineSpace)
    M = _cross_mass(V, V)
    return (M + transpose(M)) / 2
end

function _mass_solve(V, rhs)
    # CHOLMOD can silently convert a BigFloat right-hand side to Float64.
    eltype(rhs) in (Float64, ComplexF64) ||
        throw(ArgumentError("sparse mass solves require Float64 or ComplexF64 data after promotion"))
    # One positive-definite factorization for all Fourier modes.
    factor = cholesky(Symmetric(mass_matrix(V)))
    return factor \ rhs
end

function _project(u, W)
    B = _cross_mass(W, u.V)
    return _mass_solve(W, B * u.coeffs)
end

"""
    project(u, W)

L²-orthogonal projection onto a new spline space on the same domain.
The cross-mass matrix uses Gaussian quadrature on the common refinement.
Fourier modes are projected independently with their bandwidth unchanged.
Sparse mass solves require Float64 or ComplexF64 data after promotion.
"""
project(s::Spline, W::SplineSpace) = s.V == W ? s : Spline(W, _project(s, W))
project(u::FourierSpline, W::SplineSpace) = u.V == W ? u : FourierSpline(W, _project(u, W))

function LinearAlgebra.dot(s::Spline, r::Spline)
    return dot(s.coeffs, _cross_mass(s.V, r.V) * r.coeffs)
end

function LinearAlgebra.dot(u::FourierSpline, v::FourierSpline)
    N = min(bandwidth(u), bandwidth(v))
    a = view(u.coeffs, :, _column(u, -N):_column(u, N))
    b = view(v.coeffs, :, _column(v, -N):_column(v, N))
    return dot(a, _cross_mass(u.V, v.V) * b)
end

function LinearAlgebra.norm(u::Union{Spline,FourierSpline})
    # Scale before squaring, just as for a Euclidean vector norm.
    scale = maximum(abs, u.coeffs)
    iszero(scale) && return float(scale)
    v = u / scale
    return scale * sqrt(real(dot(v, v)))
end

"""
    integrate(s)
    integrate(u)

Integrate a spline over its interval, or a Fourier spline over the interval
and one period in θ. Only the zero mode contributes to the latter.
"""
function integrate(s::Spline)
    # The nodal basis partitions unity, so column sums integrate each basis function.
    return sum(mass_matrix(s.V) * s.coeffs)
end
integrate(u::FourierSpline) = integrate(u[:, 0])

"""Integrate over the full spline interval at a fixed phase in turns."""
integrate_t(u::FourierSpline, θ::Real) = integrate(u(θ))
