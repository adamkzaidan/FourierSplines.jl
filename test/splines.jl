@testset "Shape, endpoints, traces and defensive copies" begin
    for bad in (Float64[], [1.], [0, 0], [1, 0], [1, Inf], [NaN, 1.])
        @test_throws ArgumentError SplineSpace(bad)
    end
    @test_throws ArgumentError SplineSpace(1:4; degree=0)
    @test_throws ArgumentError SplineSpace([1., nextfloat(1.)]; degree=2)
    m = [-0.0, 0.2, 0.5, 1.0]
    V = SplineSpace(m)
    c = [1, 4, 1, -3]
    s = Spline(V, c)
    @test degree(V) == 1 && dimension(V) == 4
    @test s.(m) == c
    @test s(-0.0) == s(0) == 1
    @test s(0.1) ≈ 2.5
    @test dt(s, 0) ≈ 15 && dt(s, prevfloat(0.2)) ≈ 15
    @test dt(s, 0.2) ≈ -10 && dt(s, 1) ≈ -8
    @test dt(s, 0.5) ≈ -8
    @test_throws DimensionMismatch Spline(V, c[1:3])
    for t in (prevfloat(0.0), nextfloat(1.), Inf, NaN)
        @test_throws DomainError s(t)
        @test_throws DomainError dt(s, t)
    end
    m[2] = c[1] = nodes(V)[1] = coefficients(s)[1] = 17
    @test nodes(V) == [0, 0.2, 0.5, 1.]
    @test s[1] == 1
    @test (@inferred s(0.1)) ≈ 2.5
    @test (@inferred dt(s, 0.1)) ≈ 15
end

@testset "Lobatto polynomial reproduction and differentiation" begin
    for p in (1, 2, 3, 5, 10)
        V = SplineSpace([-1, -0.2, 0.4, 1]; degree=p)
        @test dimension(V) == 3p + 1
        @test degree(V) == p
        f(t) = (1 + 2im) * t^p - t
        df(t) = (1 + 2im) * p * t^(p-1) - 1
        s = interpolate(f, V)
        probes = [nodes(V); range(-1, 1; length=53); nextfloat(-0.2); prevfloat(0.4)]
        @test s.(nodes(V)) == coefficients(s)
        @test maximum(abs.(s.(probes) - f.(probes))) < 2e-14
        @test maximum(abs.(dt.(Ref(s), probes) - df.(probes))) < 2e-12
        @test integrate(s) ≈ (iseven(p) ? 2(1 + 2im) / (p + 1) : 0) atol=1e-13
    end
end

@testset "Nodal interpolation, exact product and orthogonal projection" begin
    V = SplineSpace([0, 1])
    s = interpolate(identity, V)
    exact = s * s
    nodal = projected_product(s, s)
    best = project(exact, V)
    @test degree(space(exact)) == 2
    @test exact(0.5) ≈ 0.25
    @test nodal(0.5) ≈ 0.5
    @test coefficients(nodal) == coefficients(resample(exact, V))
    # Solving the two exact moment equations for t² yields t - 1/6.
    @test coefficients(best) ≈ [-1/6, 5/6]
    @test norm(exact - best)^2 ≈ 1/180
    @test norm(exact - nodal)^2 ≈ 1/30
    @test integrate(exact) ≈ 1/3
    @test Matrix(mass_matrix(V)) ≈ [2 1; 1 2] ./ 6
    @test Matrix(mass_matrix(space(exact))) ≈ [4 2 -1; 2 16 2; -1 2 4] ./ 30
    @test integrate(ones(Float64, V)) ≈ 1
    @test iszero(norm(zeros(Float64, V)))
    @test norm(1e200 * s) ≈ 1e200 / sqrt(3)
    @test norm(1e-200 * s) ≈ 1e-200 / sqrt(3)

    W = SplineSpace([0, 0.4, 1]; degree=2)
    Z = SplineSpace([0, 0.2, 0.6, 1]; degree=3)
    a = interpolate(t -> complex(abs(t - 0.4), t^2), W)
    b = interpolate(t -> t^3 - max(t - 0.2, 0), Z)
    p = a * b
    @test degree(space(p)) == 5 && breaks(space(p)) == [0., 0.2, 0.4, 0.6, 1.]
    t = range(0, 1; length=29)
    @test p.(t) ≈ a.(t) .* b.(t)
    @test (2a - b / 3).(t) ≈ 2a.(t) .- b.(t) ./ 3
    @test mass_matrix(Z) isa SparseMatrixCSC
    @test isposdef(mass_matrix(Z))
    residual = a - project(a, Z)
    @test abs(dot(residual, b)) < 1e-13
    @test norm(a)^2 ≈ norm(residual)^2 + norm(project(a, Z))^2
    @test_throws DimensionMismatch projected_product(a, b)
    @test_throws DimensionMismatch project(s, SplineSpace([0, 2]))
    @test_throws DimensionMismatch s * Spline(SplineSpace([0, 2]), [1, 2])
    @test coefficients(project(Spline(V, ComplexF32[1+im, 1-im]), W)) ≈
          1 .+ im .* (1 .- 2 .* nodes(W))
    @test_throws ArgumentError project(Spline(V, BigFloat[1, 2]), W)
end

@testset "Interpolation convergence under h-refinement" begin
    # For t^(p+1), the interpolation error on each cell is the monic
    # nodal polynomial. Halving h scales its sup norm by 2^(-(p+1)).
    for p in 1:3
        errors = map([4, 8, 16]) do m
            V = SplineSpace(range(0, 1; length=m+1); degree=p)
            s = interpolate(t -> t^(p+1), V)
            maximum(abs(s(x) - x^(p+1)) for x in range(0, 1; length=64m+1))
        end
        @test errors[1:2] ./ errors[2:3] ≈ fill(2^(p+1), 2) rtol=1e-8
    end
end
