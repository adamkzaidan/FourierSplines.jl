@testset "Signed indexing, synthesis and conjugate symmetry" begin
    V = SplineSpace([-1, 0, 1])
    C = [complex(i, 3k) for i in 1:3, k in -2:2]
    u = FourierSpline(V, C)
    C[1,1] = 0
    @test u[1,-2] == 1 - 6im && u[3,2] == 3 + 6im
    @test u[:,0](0.5) ≈ 2.5
    @test modes(u) == -2:2 && bandwidth(u) == 2
    @test isrealvalued(u)
    @test !isrealvalued(im * u)
    @test !isrealvalued(FourierSpline(V, fill(1im, 3, 1)))
    @test_throws ArgumentError isrealvalued(u; atol=-1)
    @test_throws BoundsError u[0,1]
    @test_throws BoundsError u[1,-3]
    @test_throws BoundsError u[:,3]
    @test_throws DimensionMismatch FourierSpline(V, zeros(3, 2))
    @test_throws DimensionMismatch FourierSpline(V, zeros(2, 3))
    @test_throws ArgumentError truncate_modes(u, -1)
    @test_throws ArgumentError truncate_modes(u, 3)
    @test_throws DomainError u(NaN, 1)
    @test_throws DomainError u(0, 2)
    @test u(0.37, 0.2) ≈ u(-1.63)(0.2)
    @test (@inferred u(0.37, 0.2)) ≈ u(0.37)(0.2)
    @test (@inferred dt(u, 0.37, 0.2)) ≈ dt(u(0.37), 0.2)
    @test coefficients(truncate_modes(u, 0)) == coefficients(u)[:,3:3]
    @test norm(dtheta(truncate_modes(u, 0))) == 0
end

@testset "Analysis, calculus and Parseval" begin
    V = SplineSpace([0., 0.3, 1.]; degree=2)
    f(θ,t) = t^2 * cispi(-4θ) + 3im * (1 + t) * cispi(2θ) + t
    u = interpolate(f, V, 2)
    @test !isrealvalued(u)
    @test coefficients(u[:,-2]) ≈ nodes(V).^2
    @test coefficients(u[:,1]) ≈ 3im .* (1 .+ nodes(V))
    @test norm(u[:,2]) < 1e-14
    @test integrate(u) ≈ 0.5
    @test norm(u)^2 ≈ 1/5 + 9 * (7/3) + 1/3
    @test norm(u - truncate_modes(u, 1))^2 ≈ 1/5
    @test dot(u, truncate_modes(u, 1)) ≈ 9 * (7/3) + 1/3
    @test dot(u, 1im * u) ≈ im * norm(u)^2
    for θ in (0, 0.28, -2.18), t in (0, 0.07, 0.3, 1)
        @test u(θ,t) ≈ f(θ,t) atol=1e-13
        @test dt(u,θ,t) ≈ 2t * cispi(-4θ) + 3im * cispi(2θ) + 1 atol=1e-12
        @test dtheta(u)(θ,t) ≈ -4π*im*t^2 * cispi(-4θ) - 6π*(1+t)*cispi(2θ) atol=1e-12
        @test integrate_t(u, θ) ≈ cispi(-4θ)/3 + 4.5im * cispi(2θ) + 0.5
    end
    @test_throws ArgumentError interpolate(f, V, 2; samples=4)
    @test_throws ArgumentError interpolate(f, V, -1)
    @test interpolate((θ,t) -> t, V, 0)(0.4, 0.7) ≈ 0.7
    g(θ,t) = cispi(6θ) * t
    @test interpolate(g, V, 2)[:,-2](1) ≈ 1
    @test norm(interpolate(g, V, 2; samples=7)) < 1e-14
end

@testset "Linear convolution, common refinement and Galerkin projection" begin
    V = SplineSpace([0, 0.3, 1])
    W = SplineSpace([0, 0.5, 1]; degree=2)
    a = interpolate((θ,t) -> (t + im) * cispi(4θ) + t, V, 2)
    b = interpolate((θ,t) -> t^2 * cospi(2θ), W, 1)
    p = a * b
    @test bandwidth(p) == 3 && degree(space(p)) == 3
    @test p[:,3](0.37) ≈ (0.37 + im) * 0.37^2 / 2
    @test norm(p[:,-3]) < 1e-14 && norm(p[:,0]) < 1e-14
    @test (a + b)(0.1, 0.44) ≈ a(0.1, 0.44) + b(0.1, 0.44)
    @test (b - 2a)(0.1, 0.44) ≈ b(0.1, 0.44) - 2a(0.1, 0.44)
    @test (p / 3)(0.09, 0.39) ≈ a(0.09, 0.39) * b(0.09, 0.39) / 3
    @test norm(dtheta(p) - (dtheta(a) * b + a * dtheta(b))) < 1e-12
    @test abs(dot(p - project(p, V), a)) < 1e-13
    @test norm(p - project(p, W)) ≤ norm(p - resample(p, W))
    @test_throws DimensionMismatch projected_product(a, b)
    c = resample(b, V)
    @test_throws ArgumentError projected_product(a, c; bandwidth=4)
    for N in 0:3
        z = projected_product(a, c; bandwidth=N)
        @test coefficients(z) ≈ coefficients(resample(truncate_modes(a * c, N), V)) atol=1e-14
    end
end

@testset "Analytic Fourier tail" begin
    V = SplineSpace([0, 1])
    # The two-sided coefficients ρ^|k| give the Poisson kernel on a circle.
    ρ = 0.6
    for N in (0, 2, 6, 10)
        u = FourierSpline(V, [ρ^abs(k) for t in nodes(V), k in -N:N])
        @test abs((1+ρ)/(1-ρ) - u(0,0.34)) ≈ 2ρ^(N+1) / (1-ρ)
        @test norm(u)^2 ≈ 1 + 2ρ^2 * (1-ρ^(2N)) / (1-ρ^2)
    end
end
