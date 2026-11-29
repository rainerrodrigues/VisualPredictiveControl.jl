# Receding-horizon controller and a closed-loop simulator.

"""
    VPCController(prob; options=SolverOptions(), verify=true)

Receding-horizon VPC controller. Each [`control!`](@ref) call shifts the
previous plan, re-optimises from the measured state and (with `verify`)
checks the predicted trajectory with [`verify_trajectory`](@ref).
"""
mutable struct VPCController{S <: VPCSolver}
    solver::S
    verify::Bool
    initialized::Bool
end

VPCController(prob::VPCProblem; options::SolverOptions=SolverOptions(), verify::Bool=true) =
    VPCController(VPCSolver(prob; options), verify, false)

problem(c::VPCController) = problem(c.solver)

"""
    control!(ctrl, x) -> (u, info)

Body input `u = [c, τx, τy, τz]` to apply now, and
`info = (; cost, iterations, converged, time, report)` where `report` is the
[`SafetyReport`](@ref) of the predicted plan (or `nothing`).
"""
function control!(c::VPCController, x::StaticVector{13})
    s = c.solver
    c.initialized ? warm_start!(s) : (c.initialized = true)
    res = solve!(s, x)
    us = plan_controls(s)
    report = c.verify ? verify_trajectory(problem(s), x, us) : nothing
    return us[1], (; res..., report)
end

const NO_WIND = (t, x) -> SVector(0.0, 0.0, 0.0)

"""
    simulate(ctrl, x0; duration=5.0, substeps=4, plant=problem(ctrl).quad,
             disturbance=(t, x) -> 0, σ_p=0, σ_v=0, σ_ω=0, outlier_prob=0,
             outlier_scale=2.0, filter=nothing, rng=Random.default_rng()) -> NamedTuple

Closed-loop simulation at the MPC rate `prob.dt`; the plant is integrated
with `substeps` RK4 steps per control period and may differ from the model
(`plant`). `disturbance(t, x)` returns an external world acceleration (wind).

The controller sees a noisy state: Gaussian noise `σ_p`, `σ_v`, `σ_ω` on
position, velocity and rates, plus spikes of size `outlier_scale` (times a
standard normal) with probability `outlier_prob` per channel and step. A
[`HampelFilter`](@ref) with 9 channels passed as `filter` cleans
`[p; v; ω]` before each MPC tick, gating each measurement against the model's
one-step prediction from the previous cleaned estimate and applied input.

Returns `(; t, X, U, pixels, pixel_velocity, depth, solve_time, iterations,
safe, cost, rejected)` with true (noise-free) states and image measurements.
"""
function simulate(ctrl::VPCController, x0::StaticVector{13}; duration::Real=5.0, substeps::Integer=4,
                  plant::QuadrotorParams=problem(ctrl).quad, disturbance=NO_WIND, σ_p::Real=0.0, σ_v::Real=0.0,
                  σ_ω::Real=0.0, outlier_prob::Real=0.0, outlier_scale::Real=2.0,
                  filter::Union{Nothing, HampelFilter}=nothing, rng::AbstractRNG=Random.default_rng())
    prob = problem(ctrl)
    dt, cam = prob.dt, prob.cam
    N = round(Int, duration / dt)
    h = dt / substeps
    x = SVector{13, Float64}(x0)
    t = Float64[]; X = [x]; U = SVector{4, Float64}[]
    pixels = SVector{2, Float64}[]; pixvel = SVector{2, Float64}[]; depth = Float64[]
    stime = Float64[]; iters = Int[]; safe = Bool[]; costs = Float64[]
    xpred = nothing
    σ = vcat(SVector(σ_p, σ_p, σ_p), SVector(σ_v, σ_v, σ_v), SVector(σ_ω, σ_ω, σ_ω))
    for k in 0:(N - 1)
        tk = k * dt
        # what the camera sees now (true state)
        s, sd, z = project(x, prob.target, cam; min_depth=prob.min_depth)
        push!(t, tk); push!(pixels, to_pixels(cam, s)); push!(pixvel, SVector(cam.fx * sd[1], cam.fy * sd[2]))
        push!(depth, z)
        # measured state
        y = vcat(position(x), velocity(x), body_rates(x))
        y = y + σ .* randn(rng, SVector{9, Float64})
        if outlier_prob > 0
            spikes = map(_ -> rand(rng) < outlier_prob ? outlier_scale * randn(rng) : 0.0, SVector{9}(1:9))
            y = y + spikes
        end
        if filter !== nothing
            # innovation gating against the model prediction from the last estimate
            y = if xpred === nothing
                SVector{9, Float64}(update!(filter, y))
            else
                SVector{9, Float64}(update!(filter, y, vcat(position(xpred), velocity(xpred), body_rates(xpred))))
            end
        end
        xm = vcat(y[SVector(1, 2, 3, 4, 5, 6)], attitude(x), y[SVector(7, 8, 9)])
        u, info = control!(ctrl, xm)
        xpred = rk4(xm, u, prob.quad, dt)
        push!(U, u); push!(stime, info.time); push!(iters, info.iterations); push!(costs, info.cost)
        push!(safe, info.report === nothing ? true : info.report.safe)
        for j in 1:substeps
            x = rk4(x, u, plant, h, SVector{3, Float64}(disturbance(tk + (j - 1) * h, x)))
        end
        push!(X, x)
    end
    return (; t, X, U, pixels, pixel_velocity=pixvel, depth, solve_time=stime, iterations=iters, safe,
            cost=costs, rejected=filter === nothing ? 0 : filter.rejected)
end

"""
    tracking_metrics(prob, log) -> NamedTuple

Summary of a [`simulate`](@ref) log: mean / max pixel error to `s_ref`, RMS
and peak pixel speed (px/s), final distance to the goal (m), smallest margin
to the image border (px), fraction of ticks whose plan verified safe, and
mean / max solve time (s).
"""
function tracking_metrics(prob::VPCProblem, log)
    ref = to_pixels(prob.cam, prob.s_ref)
    err = [norm(p - ref) for p in log.pixels]
    spd = [norm(v) for v in log.pixel_velocity]
    W, H = prob.cam.width, prob.cam.height
    margin = minimum(min(p[1], W - p[1], p[2], H - p[2]) for p in log.pixels)
    return (; mean_pixel_error=mean(err), max_pixel_error=maximum(err), rms_pixel_speed=sqrt(mean(abs2, spd)),
            peak_pixel_speed=maximum(spd), final_goal_error=norm(position(log.X[end]) - prob.goal),
            min_margin_px=margin, safe_fraction=mean(log.safe), mean_solve_time=mean(log.solve_time),
            max_solve_time=maximum(log.solve_time))
end
