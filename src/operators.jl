"""
    SplineOperator(V, W, A)

A linear map from `V` to `W` with nodal matrix `A`. Application to a
Fourier spline acts independently on all modes. The adjoint `L'` and
`opnorm(L)` use the continuous L² metric, while `Matrix(L)` exposes
coordinates. Backslash solves square systems only.
The adjoint uses a sparse mass solve with Float64 or ComplexF64 data.
"""
struct SplineOperator{M<:AbstractMatrix}
    domain::SplineSpace
    codomain::SplineSpace
    matrix::M
    function SplineOperator(V::SplineSpace, W::SplineSpace, A::AbstractMatrix{<:Number})
        size(A) == (dimension(W), dimension(V)) ||
            throw(DimensionMismatch("expected codomain × domain matrix"))
        data = copy(A)
        new{typeof(data)}(V, W, data)
    end
end

Base.Matrix(L::SplineOperator) = Matrix(L.matrix)
Base.size(L::SplineOperator) = size(L.matrix)
Base.size(L::SplineOperator, i::Integer) = size(L.matrix, i)
Base.zeros(T::Type{<:Number}, V::SplineSpace, W::SplineSpace) =
    SplineOperator(V, W, zeros(T, dimension(W), dimension(V)))
Base.ones(T::Type{<:Number}, V::SplineSpace, W::SplineSpace) =
    SplineOperator(V, W, ones(T, dimension(W), dimension(V)))

function Base.:+(L::SplineOperator, R::SplineOperator)
    L.domain == R.domain && L.codomain == R.codomain ||
        throw(DimensionMismatch("operators must have the same domain and codomain"))
    return SplineOperator(L.domain, L.codomain, L.matrix + R.matrix)
end
Base.:-(L::SplineOperator) = SplineOperator(L.domain, L.codomain, -L.matrix)
Base.:-(L::SplineOperator, R::SplineOperator) = L + (-R)
Base.:*(a::Number, L::SplineOperator) = SplineOperator(L.domain, L.codomain, a * L.matrix)
Base.:*(L::SplineOperator, a::Number) = a * L

function Base.:*(L::SplineOperator, R::SplineOperator)
    L.domain == R.codomain || throw(DimensionMismatch("incompatible composition"))
    return SplineOperator(R.domain, L.codomain, L.matrix * R.matrix)
end

function _apply(L, u)
    L.domain == u.V || throw(DimensionMismatch("input must lie in the operator domain"))
    return L.matrix * u.coeffs
end
Base.:*(L::SplineOperator, s::Spline) = Spline(L.codomain, _apply(L, s))
Base.:*(L::SplineOperator, u::FourierSpline) = FourierSpline(L.codomain, _apply(L, u))

function _solve(L, u)
    L.codomain == u.V || throw(DimensionMismatch("data must lie in the operator codomain"))
    size(L, 1) == size(L, 2) || throw(DimensionMismatch("solve requires a square operator"))
    return L.matrix \ u.coeffs
end
Base.:(\)(L::SplineOperator, s::Spline) = Spline(L.domain, _solve(L, s))
Base.:(\)(L::SplineOperator, u::FourierSpline) = FourierSpline(L.domain, _solve(L, u))

function Base.adjoint(L::SplineOperator)
    # For c* M_V A† d = (A c)* M_W d, solve M_V A† = A* M_W.
    rhs = Matrix(adjoint(L.matrix) * mass_matrix(L.codomain))
    return SplineOperator(L.codomain, L.domain, _mass_solve(L.domain, rhs))
end

function LinearAlgebra.opnorm(L::SplineOperator, p::Real=2)
    p == 2 || throw(ArgumentError("only the induced L² norm is supported"))
    R = cholesky(Symmetric(Matrix(mass_matrix(L.domain)))).U
    S = cholesky(Symmetric(Matrix(mass_matrix(L.codomain)))).U
    return opnorm((S * Matrix(L)) / R, 2)
end
