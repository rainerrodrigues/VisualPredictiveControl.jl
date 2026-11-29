# Hard safety invariants checked on a predicted (or executed) trajectory.
# The cost only *penalises* FOV exits and saturation; this check is what tells
# you whether a given plan actually satisfies them.

"""
    SafetyReport

Result of [`verify_trajectory`](@ref):

* `safe` — all invariants hold;
* `rotor_ok` — every rotor thrust lies in `[rotor_min, rotor_max]`;
* `fov_ok` — the target stays at least `fov_margin_px` inside the image;
* `depth_ok` — the target stays at least `min_depth` in front of the camera;
* `finite_ok` — no NaN/Inf in states or inputs;
* `min_margin_px` — smallest distance of the target to the image border (px,
  negative when outside);
* `rotor_range` — `(min, max)` rotor thrust over the horizon;
* `first_violation` — first stage index (1-based) that violates anything, 0 if none;
* `messages` — human-readable violations.
"""
struct SafetyReport
    safe::Bool
    rotor_ok::Bool
    fov_ok::Bool
    depth_ok::Bool
    finite_ok::Bool
    min_margin_px::Float64
    rotor_range::Tuple{Float64, Float64}
    first_violation::Int
    messages::Vector{String}
end

function Base.show(io::IO, ::MIME"text/plain", r::SafetyReport)
    println(io, "SafetyReport: ", r.safe ? "SAFE" : "UNSAFE (first violation at stage $(r.first_violation))")
    @printf(io, "  rotors %s  range [%.3f, %.3f] N\n", r.rotor_ok ? "ok " : "BAD", r.rotor_range...)
    @printf(io, "  FOV    %s  min margin %.1f px\n", r.fov_ok ? "ok " : "BAD", r.min_margin_px)
    println(io, "  depth  ", r.depth_ok ? "ok" : "BAD")
    print(io, "  finite ", r.finite_ok ? "ok" : "BAD")
    for m in first(r.messages, 5)
        print(io, "\n  - ", m)
    end
    length(r.messages) > 5 && print(io, "\n  … ", length(r.messages) - 5, " more")
end

"""
    verify_trajectory(prob, x0, us; tol=1e-9) -> SafetyReport
    verify_trajectory(prob, x0, U::Vector{<:Real}) -> SafetyReport

Roll the body inputs `us` (or rotor thrusts `U`) out from `x0` and check the
hard invariants: rotor thrusts within saturation (recovered through the
inverse allocation, so any controller's output can be checked), target inside
the image with `prob.fov_margin_px` to spare and in front of the camera at
every predicted state.
"""
verify_trajectory(prob::VPCProblem, x0::StaticVector{13}, U::AbstractVector{<:Real}; kw...) =
    verify_trajectory(prob, x0, controls(prob, U); kw...)

function verify_trajectory(prob::VPCProblem, x0::StaticVector{13}, us::AbstractVector{<:StaticVector{4}}; tol=1e-9)
    q, cam = prob.quad, prob.cam
    msgs = String[]
    rotor_ok = fov_ok = depth_ok = finite_ok = true
    first_bad = 0
    fmin, fmax = Inf, -Inf
    margin = Inf
    x = SVector{13, Float64}(x0)
    flag!(k) = (first_bad == 0 && (first_bad = k))
    for (k, u) in enumerate(us)
        f = rotor_thrusts(SVector{4, Float64}(u), q)
        fmin = min(fmin, minimum(f)); fmax = max(fmax, maximum(f))
        if any(fi -> fi < q.rotor_min - tol || fi > q.rotor_max + tol, f)
            rotor_ok = false; flag!(k)
            push!(msgs, @sprintf("stage %d: rotor thrusts %s outside [%.3f, %.3f] N", k,
                                 string(round.(f; digits=3)), q.rotor_min, q.rotor_max))
        end
        x = rk4(x, u, q, prob.dt)
        if !all(isfinite, x) || !all(isfinite, u)
            finite_ok = false; flag!(k)
            push!(msgs, "stage $k: non-finite state or input")
            break
        end
        s, _, z = project(x, prob.target, cam; min_depth=prob.min_depth)
        if z < prob.min_depth
            depth_ok = false; flag!(k)
            push!(msgs, @sprintf("stage %d: target depth %.3f m < %.3f m", k, z, prob.min_depth))
            margin = min(margin, -Inf)
            continue
        end
        px = to_pixels(cam, s)
        mk = min(px[1], cam.width - px[1], px[2], cam.height - px[2])
        margin = min(margin, mk)
        if mk < prob.fov_margin_px
            fov_ok = false; flag!(k)
            push!(msgs, @sprintf("stage %d: target at (%.1f, %.1f) px, %.1f px from border (< %.1f)", k,
                                 px[1], px[2], mk, prob.fov_margin_px))
        end
    end
    safe = rotor_ok && fov_ok && depth_ok && finite_ok
    return SafetyReport(safe, rotor_ok, fov_ok, depth_ok, finite_ok, margin, (fmin, fmax), first_bad, msgs)
end
