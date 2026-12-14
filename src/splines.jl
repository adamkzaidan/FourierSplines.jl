"""
    SplineSpace(breakpoints; degree=1)

Continuous piecewise polynomials of degree at most `degree` on a closed interval.
Breakpoints must be strictly increasing. Each element uses the Chebyshev–Lobatto
nodes, sharing endpoints with its neighbors. Mesh arithmetic uses Float64.
"""
struct SplineSpace
    mesh::Vector{Float64}
    grid::Vector{Float64}
    reference::Vector{Float64}

    function SplineSpace(breakpoints::AbstractVector{<:Real}; degree::Integer=1)
        m = Vector{Float64}(breakpoints)
        length(m) >= 2 || throw(ArgumentError("need at least two breakpoints"))
        all(isfinite, m) && all(h -> isfinite(h) && h > 0, diff(m)) ||
            throw(ArgumentError("breakpoints must be finite and strictly increasing"))
        # A signed zero is the same breakpoint for both ordering and mesh unions.
        replace!(m, -0.0 => 0.0)
        degree > 0 || throw(ArgumentError("degree must be positive"))
        p = Int(degree)
        # Use symmetry so the reference endpoints and midpoint are exact.
        ξ = [(1 - cospi(j / p)) / 2 for j in 0:p]
        x = Vector{Float64}(undef, Base.checked_add(1, Base.checked_mul(p, length(m) - 1)))
        x[1] = first(m)
        for e in 1:(length(m) - 1)
            for j in 1:(p - 1)
                x[(e - 1) * p + j + 1] = muladd(m[e+1] - m[e], ξ[j+1], m[e])
            end
            x[e * p + 1] = m[e+1]
        end
        all(>(0), diff(x)) || throw(ArgumentError("nodes coincide at Float64 precision"))
        new(m, x, ξ)
    end
end

"""Return a copy of the global interpolation nodes, in increasing order."""
nodes(V::SplineSpace) = copy(V.grid)

"""Return a copy of the element boundaries (including both endpoints)."""
breaks(V::SplineSpace) = copy(V.mesh)

"""Return the polynomial degree on each element."""
degree(V::SplineSpace) = length(V.reference) - 1

"""Return the number of independent spline coefficients."""
dimension(V::SplineSpace) = length(V.grid)

Base.:(==)(V::SplineSpace, W::SplineSpace) = degree(V) == degree(W) && V.mesh == W.mesh

function _same_domain(V, W)
    first(V.mesh) == first(W.mesh) && last(V.mesh) == last(W.mesh) ||
        throw(DimensionMismatch("interval endpoints must agree"))
end

function _common_space(V, W, p)
    _same_domain(V, W)
    mesh = V.mesh == W.mesh ? V.mesh : sort!(union(V.mesh, W.mesh))
    return SplineSpace(mesh; degree=p)
end

"""
    Spline(V, c)

Continuous spline with values `c` at `nodes(V)`. Call `s(t)` to evaluate.
Values outside the closed domain throw a DomainError.
"""
struct Spline{T<:Number}
    V::SplineSpace
    coeffs::Vector{T}
    function Spline(V::SplineSpace, c::AbstractVector{T}) where {T<:Number}
        length(c) == dimension(V) || throw(DimensionMismatch("need one value per node"))
        isconcretetype(T) || throw(ArgumentError("use a concrete numeric coefficient type"))
        new{T}(V, Vector{T}(c))
    end
end

"""Return the spline space in the nonperiodic coordinate."""
space(s::Spline) = s.V

"""Return a copy of the nodal vector or nodal-by-Fourier-mode matrix."""
coefficients(s::Spline) = copy(s.coeffs)

Base.getindex(s::Spline, i::Integer) = s.coeffs[i]
Base.zeros(T::Type{<:Number}, V::SplineSpace) = Spline(V, zeros(T, dimension(V)))
Base.ones(T::Type{<:Number}, V::SplineSpace) = Spline(V, ones(T, dimension(V)))

# Scale the barycentric formula by x - ξ[q], with q the nearest node.
# Every ratio stays bounded and differentiating this form avoids singular
# terms even at the interpolation nodes.
function _basis(ξ, x, derivative)
    q = clamp(searchsortedlast(ξ, x), 1, length(ξ))
    if q < length(ξ) && x - ξ[q] > ξ[q+1] - x
        q += 1
    end
    b = similar(ξ)
    db = derivative ? similar(ξ) : b
    total = slope = 0.0
    for j in eachindex(ξ)
        λ = (isodd(j) ? 1.0 : -1.0) * (j == 1 || j == length(ξ) ? 0.5 : 1.0)
        b[j] = j == q ? λ : λ * (x - ξ[q]) / (x - ξ[j])
        total += b[j]
        if derivative
            db[j] = j == q ? 0.0 : λ * (ξ[q] - ξ[j]) / (x - ξ[j])^2
            slope += db[j]
        end
    end
    b ./= total
    if derivative
        @. b = (db - b * slope) / total
    end
    return b
end

# At a shared endpoint choose the element on its right, except at the last knot.
function _stencil(V, t, derivative)
    first(V.mesh) <= t <= last(V.mesh) || throw(DomainError(t, "outside the spline domain"))
    e = min(searchsortedlast(V.mesh, t; lt=(<)), length(V.mesh) - 1)
    k = (e - 1) * degree(V) + 1
    h = V.mesh[e+1] - V.mesh[e]
    x = (Float64(t) - V.mesh[e]) / h
    # An exactly supplied physical node may not round-trip through the affine map.
    j = searchsortedfirst(V.grid, t; lt=(<))
    if V.grid[j] == t
        x = V.reference[j-k+1]
    end
    # Closed forms avoid allocating a weight vector for the two common cases.
    if degree(V) == 1
        return k, derivative ? (-1 / h, 1 / h) : (1 - x, x)
    elseif degree(V) == 2
        derivative && return k, ((4x - 3) / h, (4 - 8x) / h, (4x - 1) / h)
        return k, ((1 - x) * (1 - 2x), 4x * (1 - x), x * (2x - 1))
    end
    b = _basis(V.reference, x, derivative)
    derivative && (b ./= h)
    return k, b
end

function _evaluate(c, k, b)
    v = b[1] * c[k]
    for j in 2:length(b)
        v += b[j] * c[k+j-1]
    end
    return v
end

function (s::Spline)(t::Real)
    k, b = _stencil(s.V, t, false)
    return _evaluate(s.coeffs, k, b)
end

"""
    dt(s, t)
    dt(u, θ, t)

Evaluate the piecewise derivative in the spline variable. Take the right
derivative at interior knots and the left derivative at the final endpoint.
"""
function dt(s::Spline, t::Real)
    k, b = _stencil(s.V, t, true)
    return _evaluate(s.coeffs, k, b)
end

"""
    interpolate(f, V)
    interpolate(f, V, N; samples=2N+1)

Interpolate `f(t)` at the nodes of `V`. With bandwidth `N`, sample `f(θ,t)`
at equispaced phases in [0,1) and retain modes `-N:N` of the discrete Fourier
transform. Oversampling reduces aliasing but does not guarantee its absence.
"""
interpolate(f, V::SplineSpace) = Spline(V, map(f, V.grid))

"""Interpolate onto another mesh or degree on the same interval, preserving Fourier modes."""
function resample(s::Spline, W::SplineSpace)
    _same_domain(s.V, W)
    return s.V == W ? s : interpolate(s, W)
end

Base.:*(a::Number, s::Spline) = Spline(s.V, a .* s.coeffs)
Base.:*(s::Spline, a::Number) = a * s
Base.:/(s::Spline, a::Number) = Spline(s.V, s.coeffs ./ a)
Base.:-(s::Spline) = Spline(s.V, -s.coeffs)

function Base.:+(s::Spline, r::Spline)
    W = s.V == r.V ? s.V : _common_space(s.V, r.V, max(degree(s.V), degree(r.V)))
    return Spline(W, resample(s, W).coeffs + resample(r, W).coeffs)
end
Base.:-(s::Spline, r::Spline) = s + (-r)

function Base.:*(s::Spline, r::Spline)
    W = _common_space(s.V, r.V, degree(s.V) + degree(r.V))
    return Spline(W, resample(s, W).coeffs .* resample(r, W).coeffs)
end

"""
    projected_product(s, r)
    projected_product(u, v; bandwidth=max(bandwidth(u), bandwidth(v)))

Interpolate the product at the original nodes of a shared spline space.
For Fourier series, compute the requested modes of the full linear convolution.
Use `project(u * v, space(u))` for an L² projection in the spline variable.
"""
function projected_product(s::Spline, r::Spline)
    s.V == r.V || throw(DimensionMismatch("nodal product requires equal spline spaces"))
    return Spline(s.V, s.coeffs .* r.coeffs)
end
