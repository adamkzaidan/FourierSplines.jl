"""
    FourierSpline(V, C)

The function ∑ₖ sₖ(t) exp(2πikθ), with θ measured in turns. Each column of C
stores nodal values of one coefficient spline, ordered from -N to N. Use
`u[i,k]` for a nodal value, `u[:,k]` for the spline of mode k, `u(θ)` for
a phase slice, and `u(θ,t)` for a point value.
"""
struct FourierSpline{T<:Number}
    V::SplineSpace
    coeffs::Matrix{T}
    # Only internal kernels hand over a fresh, unaliased result matrix.
    function FourierSpline(V::SplineSpace, C::Matrix{T}, ::Val{:owned}) where {T<:Number}
        size(C, 1) == dimension(V) || throw(DimensionMismatch("need one row per node"))
        isodd(size(C, 2)) || throw(DimensionMismatch("need 2N+1 columns ordered -N:N"))
        isconcretetype(T) || throw(ArgumentError("use a concrete numeric coefficient type"))
        new{T}(V, C)
    end
end

FourierSpline(V::SplineSpace, C::AbstractMatrix{T}) where {T<:Number} =
    FourierSpline(V, Matrix{T}(C), Val(:owned))

space(u::FourierSpline) = u.V
coefficients(u::FourierSpline) = copy(u.coeffs)

"""Largest nonnegative Fourier index in the representation."""
bandwidth(u::FourierSpline) = size(u.coeffs, 2) ÷ 2

"""The signed Fourier indices, in column order."""
modes(u::FourierSpline) = -bandwidth(u):bandwidth(u)

function _column(u, k)
    k in modes(u) || throw(BoundsError(modes(u), k))
    return Int(k) + bandwidth(u) + 1
end

Base.getindex(u::FourierSpline, i::Integer, k::Integer) = u.coeffs[i, _column(u, k)]
Base.getindex(u::FourierSpline, ::Colon, k::Integer) =
    Spline(u.V, view(u.coeffs, :, _column(u, k)))

function _ncols(n)
    n >= 0 || throw(ArgumentError("bandwidth must be nonnegative"))
    return Base.checked_add(Base.checked_mul(2, Int(n)), 1)
end

function interpolate(f, V::SplineSpace, N::Integer; samples::Integer=_ncols(N))
    samples >= _ncols(N) || throw(ArgumentError("samples must be at least 2N+1"))
    # Keep signed modes explicit. The negative sign belongs to analysis.
    phases = (0:(samples - 1)) ./ samples
    data = [f(θ, x) for x in V.grid, θ in phases]
    F = [cispi(-2k * θ) / samples for θ in phases, k in -Int(N):Int(N)]
    return FourierSpline(V, data * F, Val(:owned))
end

function _phase(θ)
    isfinite(θ) || throw(DomainError(θ, "phase must be finite"))
    return Float64(rem(θ, one(θ)))
end

function (u::FourierSpline)(θ::Real)
    x = _phase(θ)
    return Spline(u.V, u.coeffs * [cispi(2k * x) for k in modes(u)])
end

function _fourier_value(u, θ, t, derivative)
    x = _phase(θ)
    i, b = _stencil(u.V, t, derivative)
    s = zero(promote_type(eltype(u.coeffs), ComplexF64))
    for (j, k) in enumerate(modes(u))
        s += cispi(2k * x) * _evaluate(view(u.coeffs, :, j), i, b)
    end
    return s
end

(u::FourierSpline)(θ::Real, t::Real) = _fourier_value(u, θ, t, false)
dt(u::FourierSpline, θ::Real, t::Real) = _fourier_value(u, θ, t, true)

"""Differentiate the finite Fourier expansion with respect to phase in turns."""
function dtheta(u::FourierSpline)
    scale = [2π * im * k for k in modes(u)]
    return FourierSpline(u.V, u.coeffs .* transpose(scale))
end

"""
    isrealvalued(u; atol=0, rtol=sqrt(eps(Float64)))

Test conjugate symmetry, including the zero mode. Tolerance is absolute plus
relative to the largest nodal coefficient magnitude.
"""
function isrealvalued(u::FourierSpline; atol::Real=0, rtol::Real=sqrt(eps(Float64)))
    atol >= 0 && rtol >= 0 || throw(ArgumentError("tolerances must be nonnegative"))
    tol = atol + rtol * maximum(abs, u.coeffs)
    return all(abs(u[i,k] - conj(u[i,-k])) <= tol
               for k in 0:bandwidth(u), i in axes(u.coeffs, 1))
end

"""Orthogonally truncate a finite Fourier expansion to modes -N:N without aliasing."""
function truncate_modes(u::FourierSpline, N::Integer)
    0 <= N <= bandwidth(u) || throw(ArgumentError("require 0 ≤ N ≤ current bandwidth"))
    return FourierSpline(u.V, view(u.coeffs, :, _column(u, -Int(N)):_column(u, N)))
end

function resample(u::FourierSpline, W::SplineSpace)
    _same_domain(u.V, W)
    u.V == W && return u
    C = Matrix{promote_type(Float64, eltype(u.coeffs))}(undef, dimension(W), length(modes(u)))
    for (i, t) in enumerate(W.grid)
        k, b = _stencil(u.V, t, false)
        for j in axes(C, 2)
            C[i,j] = _evaluate(view(u.coeffs, :, j), k, b)
        end
    end
    return FourierSpline(W, C, Val(:owned))
end

Base.:*(a::Number, u::FourierSpline) = FourierSpline(u.V, a .* u.coeffs)
Base.:*(u::FourierSpline, a::Number) = a * u
Base.:/(u::FourierSpline, a::Number) = FourierSpline(u.V, u.coeffs ./ a)
Base.:-(u::FourierSpline) = FourierSpline(u.V, -u.coeffs)

function Base.:+(u::FourierSpline, v::FourierSpline)
    W = u.V == v.V ? u.V : _common_space(u.V, v.V, max(degree(u.V), degree(v.V)))
    a, b = resample(u, W), resample(v, W)
    N = max(bandwidth(a), bandwidth(b))
    C = zeros(promote_type(eltype(a.coeffs), eltype(b.coeffs)), dimension(W), _ncols(N))
    for w in (a, b)
        offset = N - bandwidth(w)
        C[:, offset .+ axes(w.coeffs, 2)] .+= w.coeffs
    end
    return FourierSpline(W, C, Val(:owned))
end
Base.:-(u::FourierSpline, v::FourierSpline) = u + (-v)

# With first index contiguous in Julia's column-major layout, a mode pair
# contributes a single elementwise product across all spline nodes.
function _convolve(u, v, N)
    A, B = u.coeffs, v.coeffs
    C = zeros(promote_type(eltype(A), eltype(B)), size(A, 1), _ncols(N))
    for k in modes(u)
        for l in max(-bandwidth(v), -N-k):min(bandwidth(v), N-k)
            j, h = _column(u, k), _column(v, l)
            @views C[:, k+l+N+1] .+= A[:, j] .* B[:, h]
        end
    end
    return FourierSpline(u.V, C, Val(:owned))
end

function Base.:*(u::FourierSpline, v::FourierSpline)
    W = _common_space(u.V, v.V, degree(u.V) + degree(v.V))
    return _convolve(resample(u, W), resample(v, W), bandwidth(u) + bandwidth(v))
end

function projected_product(u::FourierSpline, v::FourierSpline;
                           bandwidth::Integer=max(FourierSplines.bandwidth(u), FourierSplines.bandwidth(v)))
    u.V == v.V || throw(DimensionMismatch("nodal product requires equal spline spaces"))
    0 <= bandwidth <= FourierSplines.bandwidth(u) + FourierSplines.bandwidth(v) ||
        throw(ArgumentError("bandwidth outside the support of the product"))
    return _convolve(u, v, Int(bandwidth))
end
