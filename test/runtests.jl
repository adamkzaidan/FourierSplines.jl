using FourierSplines
using LinearAlgebra
using SparseArrays
using Test

@testset "FourierSplines.jl" begin
    @test isempty(detect_ambiguities(FourierSplines; recursive=true))
    include("splines.jl")
    include("fourier.jl")
    include("operators.jl")
end
