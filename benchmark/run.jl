# Run from the repository root, with Julia 1.11 or later.
# julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
# julia --project=benchmark --threads=1 benchmark/run.jl
using LinearAlgebra
using Printf
using FourierSplines
using BenchmarkTools
using FFTW
using Profile

# Comparison kernel only. Same grid, same bandwidth N, ComplexF64 inputs.
# Columns 1:2N+1 hold modes -N:N. Their linear convolution has support
# -2N:2N and must fit before we take the central 2N+1 columns.
function fft_kernel(V, N)
    L = nextprod((2, 3, 5), 4N+1)
    X = zeros(ComplexF64, dimension(V), L)
    Y = similar(X)
    forward_x = plan_fft!(X, 2; flags=FFTW.ESTIMATE)
    forward_y = plan_fft!(Y, 2; flags=FFTW.ESTIMATE)
    backward = plan_ifft!(X, 2; flags=FFTW.ESTIMATE)
    function multiply(u, v)
        # Read the same stored matrices as the direct kernel. The public
        # coefficients accessor would allocate two unnecessary copies.
        fill!(X, 0)
        fill!(Y, 0)
        X[:, 1:2N+1] .= u.coeffs
        Y[:, 1:2N+1] .= v.coeffs
        forward_x * X
        forward_y * Y
        X .*= Y
        backward * X
        # FourierSpline copies the cropped coefficients before scratch reuse.
        FourierSpline(V, view(X, :, N+1:3N+1))
    end
    return multiply, sizeof(X) + sizeof(Y)
end

# Translation in phase forces complex coefficients. The two fields have
# different decay lengths, the largest high modes near the lower boundary.
function field(V, N, shift, decay)
    C = [cispi(2k * shift) * exp(-abs(k) * (decay + t))
         for t in nodes(V), k in -N:N]
    FourierSpline(V, C)
end

function report(f, label)
    f()
    trial = @benchmark $f() samples=101 seconds=0.6 evals=1
    m = median(trial)
    @printf("  %-12s %11.2f μs %11d B %6d allocs (%3d samples)\n",
            label, m.time / 1000, m.memory, m.allocs, length(trial))
end

function run_case(m, N)
    V = SplineSpace(range(0, 1; length=m+1); degree=2)
    u, v = field(V, N, 0.13, 0.01), field(V, N, -0.03, 0.025)
    fast, workspace = fft_kernel(V, N)
    C = coefficients(projected_product(u, v))
    err = norm(C - coefficients(fast(u, v))) / norm(C)
    reference = truncate_modes(resample(u * v, V), N)
    @assert isapprox(C, coefficients(reference); rtol=1e-12)
    @assert err < 1e-12
    @printf("elements=%d, nodes=%d, N=%d, FFT scratch=%d B, relative error=%.3e\n",
            m, dimension(V), N, workspace, err)
    report(() -> projected_product(u, v), "nodal")
    report(() -> fast(u, v), "nodal FFT")
    # This last row solves a different problem, retaining twice the polynomial
    # degree and twice the bandwidth. It has no FFT counterpart here.
    report(() -> u * v, "enlarged")
end

function profile_convolution()
    V = SplineSpace(range(0, 1; length=33); degree=2)
    u = field(V, 128, 0.0625, 0.01)
    projected_product(u, u)
    Profile.clear()
    @profile for _ in 1:350
        projected_product(u, u)
    end
    Profile.print(format=:flat, sortedby=:count, mincount=4)
end

function spline_case(m)
    V = SplineSpace(range(0, 1; length=m+1); degree=2)
    s = interpolate(t -> sinpi(3t), V)
    xs = range(0.001, 0.999; length=1000)
    println("elements=$m, nodes=$(dimension(V))")
    report(() -> sum(s, xs), "1000 points")
    report(() -> mass_matrix(V), "mass matrix")
end

function main()
    BLAS.set_num_threads(1)
    FFTW.set_num_threads(1)
    println("Julia ", VERSION, ", FFTW.jl ", pkgversion(FFTW),
            ", BenchmarkTools ", pkgversion(BenchmarkTools))
    println(Sys.cpu_info()[1].model, " / ", Sys.KERNEL, " / Julia threads ",
            Threads.nthreads(), " / BLAS and FFTW threads 1")
    "--profile" in ARGS && return profile_convolution()
    for N in (4, 8, 16, 32, 64, 128, 256)
        run_case(32, N)
    end
    for m in (8, 128, 512)
        run_case(m, 16)
    end
    for m in (32, 512, 4096)
        spline_case(m)
    end
end

main()
