# This file runs only code under version control in the local checkout.
using FourierSplines
using Markdown
using REPL  # Loads Julia's Markdown renderer for docstrings in script mode.

function check_examples(path)
    source = replace(read(path, String), "\r\n" => "\n")
    blocks = collect(eachmatch(r"^```julia\n(.*?)^```"ms, source))
    isempty(blocks) && error("No examples in $path")
    for (i, block) in enumerate(blocks)
        # Each example must work even if read in isolation.
        Base.include_string(Module(), String(block.captures[1]), "$path (block $i)")
    end
    println("Checked $(length(blocks)) Julia blocks in $(basename(path))")
end

function reference(io)
    groups = [
        "Spaces and fields" => [:SplineSpace, :Spline, :FourierSpline, :space, :breaks,
                               :nodes, :degree, :dimension, :coefficients, :modes, :bandwidth],
        "Approximation" => [:interpolate, :resample, :truncate_modes, :project,
                            :projected_product, :isrealvalued],
        "Calculus and operators" => [:dt, :dtheta, :integrate, :integrate_t,
                                    :mass_matrix, :SplineOperator],
    ]
    listed = reduce(vcat, last.(groups))
    Set(listed) == setdiff(Set(names(FourierSplines)), [:FourierSplines]) ||
        error("Update the API groups after changing the exports")

    println(io, "# FourierSplines API\n")
    println(io, "Generated from package docstrings by [make.jl](make.jl). ",
            "See the [mathematical guide](methods.md) for arithmetic, ",
            "inner products and worked examples.")
    for (title, syms) in groups
        println(io, "\n## $title")
        for sym in syms
            doc = Base.Docs.doc(Base.Docs.Binding(FourierSplines, sym))
            body = rstrip(sprint(show, MIME("text/markdown"), doc))
            # Julia 1.10 renders the leading signature without a language tag.
            body = replace(body, r"^```\n" => "```julia\n")
            occursin("No documentation found", body) && error("Missing docstring for $sym")
            println(io, "\n### `$sym`\n\n$body")
        end
    end
end

check_examples(joinpath(@__DIR__, "..", "README.md"))
check_examples(joinpath(@__DIR__, "methods.md"))
write(joinpath(@__DIR__, "api.md"), sprint(reference))
