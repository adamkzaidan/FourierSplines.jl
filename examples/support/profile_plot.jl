# Minimal SVG writer for the two panels in harmonic.jl. All paths and markers
# are computed from the fields and error table passed in by the experiment.
function write_profile(path, reference, uniform, graded, counts, errors, δ)
    open(path, "w") do io
        ink, muted, grid = "#16283E", "#506072", "#DCE3EB"
        blue, rust, teal = "#4B5CA8", "#C45024", "#008373"
        emit(s) = println(io, s)
        emit("""<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="500" viewBox="0 0 1120 500">
<title>Harmonic extension of a narrow boundary peak</title>
<desc>Left, a cross section with $(first(counts)) quadratic elements. Right, relative L² error as the number of elements doubles. Grading reduces error near the peak.</desc>
<rect width="1120" height="500" fill="#FFFFFF"/>
<g font-family="Arial, sans-serif" fill="$ink">""")

        function label(x, y, text; size=16, color=muted, anchor="start", weight=400)
            emit("""<text x="$x" y="$y" font-size="$size" fill="$color" text-anchor="$anchor" font-weight="$weight">$text</text>""")
        end
        function line(x1, y1, x2, y2; color=grid, width=1, dash="none")
            emit("""<path d="M$x1 $y1 L$x2 $y2" fill="none" stroke="$color" stroke-width="$width" stroke-dasharray="$dash"/>""")
        end
        function curve(xs, ys, color; width=3, dash="none")
            points = join((@sprintf("%.2f,%.2f", x, y) for (x, y) in zip(xs, ys)), " ")
            emit("""<polyline points="$points" stroke="$color" fill="none" stroke-width="$width" stroke-linejoin="round" stroke-dasharray="$dash"/>""")
        end
        function marker(x, y, color)
            # As for the paths, suppress subpixel roundoff across machines.
            x, y = round(x; digits=2), round(y; digits=2)
            if color == rust
                emit("""<rect x="$(x-4)" y="$(y-4)" width="8" height="8" fill="white" stroke="$color" stroke-width="2.5"/>""")
            else
                emit("""<circle cx="$x" cy="$y" r="4.5" fill="white" stroke="$color" stroke-width="2.5"/>""")
            end
        end
        label(48, 42, "Harmonic extension of a narrow boundary peak"; size=26, color=ink, weight=700)
        label(48, 72, "Poisson kernel   /   offset δ = $δ   /   $(length(modes(uniform))) Fourier modes")
        for (x, color, name) in ((52, ink, "Analytic"), (239, blue, "Uniform linear"),
                               (495, rust, "Uniform quadratic"), (803, teal, "Graded quadratic"))
            line(x, 110, x+38, 110; color, width=3, dash=color == ink ? "5 4" : "none")
            color == ink || marker(x+19, 110, color)
            label(x+49, 116, name; color=ink)
        end

        top, bottom = 185, 419
        label(48, 161, "Peak profile at θ = 0, $(first(counts)) elements"; size=19, color=ink, weight=700)
        label(597, 161, "Relative L² error on the strip"; size=19, color=ink, weight=700)
        xleft(t) = 78 + 424 * t / 0.25
        yleft(y) = bottom - (bottom - top) * y / 12
        for y in 0:2:12
            line(78, yleft(y), 502, yleft(y))
            label(64, yleft(y)+5, y; anchor="end")
        end
        for t in 0:0.05:0.25
            line(xleft(t), top, xleft(t), bottom)
            label(xleft(t), bottom+25, @sprintf("%.2f", t); anchor="middle")
        end
        label(290, 478, "Distance t from the boundary"; anchor="middle", color=ink)
        ts = range(0, 0.25; length=251)
        for (u, color) in ((uniform, rust), (graded, teal))
            slice = u(0.0)
            curve(xleft.(ts), [yleft(real(slice(t))) for t in ts], color; width=3.5)
            for t in nodes(space(u))
                0 ≤ t ≤ 0.25 && marker(xleft(t), yleft(real(slice(t))), color)
            end
        end
        curve(xleft.(ts), yleft.(reference.(ts)), ink; width=2, dash="5 4")

        # Log coordinates make successive doublings and error ratios comparable.
        low, high = floor(Int, log10(minimum(errors))), ceil(Int, log10(maximum(errors)))
        xright(m) = 648 + 418 * log2(m / first(counts)) / log2(last(counts) / first(counts))
        yright(e) = bottom - (bottom - top) * (log10(e) - low) / (high - low)
        for j in low:high
            y = yright(10.0^j)
            line(648, y, 1066, y)
            label(637, y+5, "1e$j"; anchor="end")
        end
        for m in counts
            x = xright(m)
            line(x, top, x, bottom)
            label(x, bottom+25, m; anchor="middle")
        end
        for (j, color) in enumerate((blue, rust, teal))
            curve(xright.(counts), yright.(errors[:, j]), color)
            for (m, e) in zip(counts, errors[:, j])
                marker(xright(m), yright(e), color)
            end
        end
        label(857, 478, "Number of spline elements"; anchor="middle", color=ink)
        emit("</g></svg>")
    end
end
