module FourierSplines

using LinearAlgebra
using SparseArrays

export SplineSpace, Spline, FourierSpline, SplineOperator
export nodes, breaks, degree, dimension, coefficients, space, modes, bandwidth
export interpolate, resample, project, truncate_modes, projected_product
export dt, dtheta, integrate, integrate_t, isrealvalued, mass_matrix

include("splines.jl")
include("fourier.jl")
include("projection.jl")
include("operators.jl")

end
