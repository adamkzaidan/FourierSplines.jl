# Run from the checkout with julia --project=. examples/harmonic.jl
# Can we resolve the rapid decay of a boundary peak without a fine mesh everywhere?
using FourierSplines
using LinearAlgebra
using Printf

include("support/profile_plot.jl")

# On the periodic half-strip the k-th harmonic of the Poisson kernel decays as
# exp(-2π |k| t). A positive offset δ gives smooth, sharply peaked boundary data.
function poisson(θ, t, δ)
    q = exp(-2π * (t + δ))
    (1 - q^2) / (1 - 2q * cospi(2θ) + q^2)
end

function harmonic(elements, p, grading, N, δ)
    mesh = range(0, 1; length=elements+1) .^ grading
    V = SplineSpace(mesh; degree=p)
    FourierSpline(V, [exp(-2π * abs(k) * (t + δ)) for t in nodes(V), k in -N:N])
end

# Energy of both signs of every omitted mode, integrated on 0 ≤ t ≤ 1.
# Summing positive terms avoids subtracting two nearly equal total energies.
function tail_energy(N, δ)
    a = exp(-4π * δ)
    total = 0.0
    k = N + 1
    while true
        term = a^k * (-expm1(-4π * k)) / (2π * k)
        total += term
        # Geometric majorant for all terms after this one.
        term * a / (1 - a) ≤ eps(total) && return total
        k += 1
    end
end

# Parseval separates Fourier truncation and spline interpolation exactly.
# Integrate only the retained-mode error numerically, using an independent
# Gauss–Legendre rule on each element. Compare two orders in the driver below.
function relative_error(u, δ; order=32)
    j = 1:order-1
    ξ, Z = eigen(SymTridiagonal(zeros(order), j ./ sqrt.(4 .* j.^2 .- 1)))
    weights = 2 .* abs2.(Z[1, :])
    mesh = breaks(space(u))
    err2 = tail_energy(bandwidth(u), δ)
    # Coefficients at ±k are identical here and the mean is represented exactly.
    for k in 1:bandwidth(u)
        s = u[:, k]
        for i in 1:length(mesh)-1
            h = (mesh[i+1] - mesh[i]) / 2
            for l in eachindex(ξ)
                t = mesh[i] + h * (1 + ξ[l])
                err2 += 2h * weights[l] * abs2(s(t) - exp(-2π * k * (t + δ)))
            end
        end
    end
    sqrt(err2 / (1 + tail_energy(0, δ)))
end

function main()
    δ, N = 0.03, 96
    counts = [8, 16, 32, 64, 128, 256]
    designs = [(1, 1), (2, 1), (2, 2)]
    errors = zeros(length(counts), length(designs))
    discrepancy = 0.0
    println("p  grading  elements  nodes     relative L²     rate")
    for (j, (p, grading)) in enumerate(designs)
        for (i, m) in enumerate(counts)
            u = harmonic(m, p, grading, N, δ)
            e = errors[i, j] = relative_error(u, δ)
            discrepancy = max(discrepancy, abs(relative_error(u, δ; order=16) / e - 1))
            rate = i == 1 ? " — " : @sprintf("%.3f", log2(errors[i-1, j] / e))
            @printf("%d  %7d  %8d  %5d     %.6e   %s\n", p, grading, m, dimension(space(u)), e, rate)
        end
    end
    @printf("Largest relative change from 16 to 32 Gauss points per cell: %.3e\n", discrepancy)
    @printf("Grading gain at 64 elements, p=2: %.2f×\n", errors[4,2] / errors[4,3])
    @assert discrepancy < 1e-7
    @assert errors[end,3] < errors[end,2] < errors[end,1]

    # At fixed spline resolution, increasing bandwidth eventually ceases to help.
    u = harmonic(64, 2, 2, N, δ)
    @assert isrealvalued(u) && isapprox(integrate(u), 1; atol=1e-12)
    println(" N      relative tail    relative total")
    for n in (2, 4, 8, 16, 32, 48, 64, 96)
        tail = sqrt(tail_energy(n, δ) / (1 + tail_energy(0, δ)))
        e = relative_error(truncate_modes(u, n), δ)
        @printf("%2d      %.6e     %.6e\n", n, tail, e)
    end

    # An independent pointwise check uses the rational closed form.
    θ, t = 0.023, 0.014
    @printf("Off-grid value at (%.3f,%.3f): %.8f, reference %.8f\n",
            θ, t, real(u(θ, t)), poisson(θ, t, δ))
    @assert isapprox(u(θ, t), poisson(θ, t, δ); rtol=5e-5)

    uniform = harmonic(first(counts), 2, 1, N, δ)
    graded = harmonic(first(counts), 2, 2, N, δ)
    path = joinpath(@__DIR__, "..", "docs", "harmonic.svg")
    write_profile(path, t -> poisson(0, t, δ), uniform, graded, counts, errors, δ)
end

main()
