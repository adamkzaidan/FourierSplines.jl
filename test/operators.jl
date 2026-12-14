@testset "Coordinate maps and continuous L² adjoints" begin
    V = SplineSpace([0, 0.3, 1])
    W = SplineSpace([-1, 0, 1]; degree=2)
    A = [complex(i-j, 2i+j) / 7 for i in 1:5, j in 1:3]
    L = SplineOperator(V, W, A)
    @test size(L) == (5, 3)
    @test Matrix(zeros(Float64, V, W)) == zeros(5, 3)
    @test Matrix(ones(Float64, V, W)) == ones(5, 3)
    @test Matrix(L + L - L) ≈ A
    @test Matrix(L * 3) ≈ 3A
    @test Matrix(L') ≈ mass_matrix(V) \ Matrix(A' * mass_matrix(W))
    @test !isapprox(Matrix(L'), A')
    @test Matrix((L')') ≈ A
    @test Matrix(L' * L) ≈ Matrix(L') * A
    @test opnorm(L)^2 ≈ maximum(real, eigvals(Matrix(L' * L)))
    @test opnorm(L') ≈ opnorm(L)
    x = Spline(V, ComplexF64[1+im, 4, -2im])
    y = interpolate(t -> t^2 - 2im*t, W)
    @test coefficients(L * x) ≈ A * coefficients(x)
    @test dot(L * x, y) ≈ dot(x, L' * y)
    @test norm(L * x) ≤ opnorm(L) * norm(x) + 1e-12

    Z = SplineSpace([0, 0.6, 1])
    B = SplineOperator(V, Z, sparse([2. 1 0; 0 3 -1; 0 0 2]))
    u = interpolate((θ,t) -> (1 + t) * cispi(2θ), V, 1)
    @test coefficients(B \ (B * x)) ≈ coefficients(x)
    @test coefficients(B \ (B * u)) ≈ coefficients(u)
    @test_throws DimensionMismatch SplineOperator(V, W, zeros(3, 5))
    @test_throws DimensionMismatch B * B
    @test_throws DimensionMismatch B * (B * x)
    @test_throws DimensionMismatch L + B
    @test_throws DimensionMismatch L \ y
    @test_throws DimensionMismatch B \ x
    @test_throws ArgumentError opnorm(L, 1)
    @test_throws ArgumentError adjoint(SplineOperator(V, W, Complex{BigFloat}.(A)))
end
