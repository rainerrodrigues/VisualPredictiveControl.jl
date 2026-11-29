# Coupled perception–action optimal control problem, written as a nonlinear
# least-squares objective J(U) = ½ Σ_k ‖ρ_k(x_k, f_k)‖² over the rotor thrusts
# of the horizon, with x_k = Φ(x_{k-1}, f_k) the RK4 step.
#
# Decision variables are rotor thrusts f ∈ [f_min, f_max]⁴ per stage, so rotor
# saturation is a plain box constraint; the body input is u = A f.

"""
    VPCWeights(; vis=10, blur=0.5, act=0.1, pos=5, vel=1, rate=0.1,
               fov=1e4, depth=1e4, terminal=10)

Weights of the stage cost

    w_vis‖s − s_ref‖² + w_blur‖ṡ‖² + w_act‖(f − f_hover)/f_hover‖²
      + w_pos‖p − p_goal‖² + w_vel‖v‖² + w_rate‖ω‖² + B_FOV(s) + B_depth(z)

where `s` are normalised image coordinates of the target and `ṡ` their
velocity. `B_FOV` is a steep one-sided quadratic that starts `barrier_px`
pixels inside the safety margin (weight `fov`), `B_depth` keeps the target
in front of the camera (weight `depth`). `terminal` multiplies the state
terms (pos, vel, rate) at the last stage. All weights must be positive for
the sensitivity tools (they enter as `√w`); use a tiny value to switch a term
off.
"""
struct VPCWeights{T <: Real}
    vis::T
    blur::T
    act::T
    pos::T
    vel::T
    rate::T
    fov::T
    depth::T
    terminal::T
end

function VPCWeights(; vis=10.0, blur=0.5, act=0.1, pos=5.0, vel=1.0, rate=0.1, fov=1e4, depth=1e4, terminal=10.0)
    T = float(promote_type(typeof.((vis, blur, act, pos, vel, rate, fov, depth, terminal))...))
    any(<(0), (vis, blur, act, pos, vel, rate, fov, depth, terminal)) && throw(ArgumentError("weights must be ≥ 0"))
    return VPCWeights{T}(vis, blur, act, pos, vel, rate, fov, depth, terminal)
end

_scalar(::VPCWeights{T}) where {T} = T

"""
    VPCProblem(quad, cam; target, goal, target_velocity=0, ext_accel=0,
               weights=VPCWeights(), dt=0.05, horizon=20, s_ref=(0,0),
               fov_margin_px=20, barrier_px=60, min_depth=0.3)

A Visual Predictive Control problem: steer the quadrotor `quad` towards the
waypoint `goal` while keeping the world point `target` near `s_ref`
(normalised image coordinates, default the principal point) of `cam`.

* `target_velocity` — the target moves as `target + target_velocity · t`
  over the horizon (`target` is its position now);
* `ext_accel` — external world acceleration in the prediction model (wind,
  model error), e.g. from a [`DisturbanceObserver`](@ref);
* `dt`, `horizon` — discretisation step (s) and number of stages;
* `fov_margin_px` — hard margin to the image border that
  [`verify_trajectory`](@ref) enforces;
* `barrier_px` — width of the soft zone inside that margin where the FOV
  barrier ramps up;
* `min_depth` — minimum optical depth of the target (m).

Fields may carry different number types (e.g. `ForwardDiff.Dual` weights),
which is what [`solution_sensitivity`](@ref) relies on.
"""
struct VPCProblem{Q <: QuadrotorParams, C <: PinholeCamera, W <: VPCWeights, V <: SVector{3}, S <: SVector{2}, T <: Real}
    quad::Q
    cam::C
    weights::W
    target::V
    target_velocity::V
    goal::V
    ext_accel::V
    s_ref::S
    dt::T
    horizon::Int
    fov_margin_px::T
    barrier_px::T
    min_depth::T
end

function VPCProblem(quad::QuadrotorParams, cam::PinholeCamera; target, goal, target_velocity=(0.0, 0.0, 0.0),
                    ext_accel=(0.0, 0.0, 0.0), weights::VPCWeights=VPCWeights(), dt=0.05, horizon::Integer=20,
                    s_ref=(0.0, 0.0), fov_margin_px=20.0, barrier_px=60.0, min_depth=0.3)
    horizon ≥ 1 || throw(ArgumentError("horizon must be ≥ 1"))
    dt > 0 || throw(ArgumentError("dt must be positive"))
    2(fov_margin_px + barrier_px) < min(cam.width, cam.height) ||
        throw(ArgumentError("fov_margin_px + barrier_px leaves no free image area"))
    Tv = float(promote_type(eltype(target), eltype(goal), eltype(target_velocity), eltype(ext_accel)))
    T = float(promote_type(typeof(dt), typeof(fov_margin_px), typeof(barrier_px), typeof(min_depth)))
    v3(a) = SVector{3, Tv}(a...)
    return VPCProblem(quad, cam, weights, v3(target), v3(target_velocity), v3(goal), v3(ext_accel),
                      SVector{2}(float.(s_ref)...), T(dt), Int(horizon), T(fov_margin_px), T(barrier_px),
                      T(min_depth))
end

_scalar(p::VPCProblem) = promote_type(_scalar(p.quad), _scalar(p.cam), _scalar(p.weights), eltype(p.target),
                                      eltype(p.s_ref), typeof(p.dt))

"""
    remake(prob; kwargs...) -> VPCProblem

Copy of `prob` with some fields replaced (e.g. `remake(prob; goal=SVector(1,2,3))`).
"""
function remake(p::VPCProblem; quad=p.quad, cam=p.cam, weights=p.weights, target=p.target,
                target_velocity=p.target_velocity, goal=p.goal, ext_accel=p.ext_accel, s_ref=p.s_ref, dt=p.dt,
                horizon=p.horizon, fov_margin_px=p.fov_margin_px, barrier_px=p.barrier_px, min_depth=p.min_depth)
    return VPCProblem(quad, cam; target, target_velocity, goal, ext_accel, weights, s_ref, dt, horizon,
                      fov_margin_px, barrier_px, min_depth)
end

const NR_STAGE = 22   # residuals per stage: vis 2, blur 2, fov 4, depth 1, pos 3, vel 3, rate 3, act 4

"Number of residuals of the least-squares objective."
num_residuals(p::VPCProblem) = NR_STAGE * p.horizon
num_variables(p::VPCProblem) = 4 * p.horizon

"Box bounds `(lo, hi)` of the rotor-thrust decision variables."
variable_bounds(p::VPCProblem) = (p.quad.rotor_min, p.quad.rotor_max)

"Target position at time `t` (s) from now."
target_position(p::VPCProblem, t) = p.target + p.target_velocity * t

# normalised-coordinate limits where the FOV barrier becomes active
function _barrier_box(p::VPCProblem)
    c = p.cam
    m = p.fov_margin_px + p.barrier_px
    return ((m - c.cx) / c.fx, (c.width - m - c.cx) / c.fx, (m - c.cy) / c.fy, (c.height - m - c.cy) / c.fy)
end

@inline _rotors(U::AbstractVector, k::Integer) = @inbounds SVector(U[4k - 3], U[4k - 2], U[4k - 1], U[4k])

"One prediction step `x_k = Φ(x_{k-1}, f_k)` of the model (rotor thrusts `f`)."
@inline step_model(p::VPCProblem, x::StaticVector{13}, f::StaticVector{4}) =
    rk4(x, allocation_matrix(p.quad) * f, p.quad, p.dt, p.ext_accel)

"""
    stage_residual(prob, x, f, k) -> SVector{22}

Residual `ρ_k` of stage `k` (1-based) for the state `x = x_k` reached by
applying rotor thrusts `f = f_k`. Generic in the element types.
"""
@inline function stage_residual(p::VPCProblem, x::StaticVector{13}, f::StaticVector{4}, k::Integer)
    w = p.weights
    o = zero(promote_type(eltype(x), eltype(f), _scalar(p)))
    umin, umax, vmin, vmax = _barrier_box(p)
    fh = hover_rotor_thrust(p.quad)
    tk = k == p.horizon ? w.terminal : one(w.terminal)
    s, sd, z = project(x, target_position(p, k * p.dt), p.cam, p.target_velocity; min_depth=p.min_depth)
    sp = sqrt(w.pos * tk); sv = sqrt(w.vel * tk); sr = sqrt(w.rate * tk)
    svis, sblur, sact, sfov = sqrt(w.vis), sqrt(w.blur), sqrt(w.act), sqrt(w.fov)
    e = position(x) - p.goal
    v = velocity(x)
    ω = body_rates(x)
    a = (f .- fh) / fh
    return SVector(svis * (s[1] - p.s_ref[1]), svis * (s[2] - p.s_ref[2]),
                   sblur * sd[1], sblur * sd[2],
                   sfov * max(o, umin - s[1]), sfov * max(o, s[1] - umax),
                   sfov * max(o, vmin - s[2]), sfov * max(o, s[2] - vmax),
                   sqrt(w.depth) * max(o, p.min_depth - z),
                   sp * e[1], sp * e[2], sp * e[3],
                   sv * v[1], sv * v[2], sv * v[3],
                   sr * ω[1], sr * ω[2], sr * ω[3],
                   sact * a[1], sact * a[2], sact * a[3], sact * a[4])
end

"""
    residuals!(r, U, prob, x0) -> r

Fill `r` (length [`num_residuals`](@ref)) with the stacked residual vector of
the VPC objective for the rotor-thrust sequence `U` (length `4H`) from state
`x0`. Generic in the element type of `r`, `U` and the problem.
"""
function residuals!(r::AbstractVector, U::AbstractVector, prob::VPCProblem, x0::StaticVector{13})
    H = prob.horizon
    length(U) == 4H || throw(DimensionMismatch("U must have length 4·horizon = $(4H)"))
    length(r) == NR_STAGE * H || throw(DimensionMismatch("r must have length $(NR_STAGE * H)"))
    x = SVector{13, eltype(r)}(x0)
    for k in 1:H
        f = _rotors(U, k)
        x = step_model(prob, x, f)
        ρ = stage_residual(prob, x, f, k)
        @inbounds for j in 1:NR_STAGE
            r[NR_STAGE * (k - 1) + j] = ρ[j]
        end
    end
    return r
end

"""
    cost(U, prob, x0) -> J

Objective `J = ½‖r(U)‖²`, computed without allocating. Differentiable in `U`
and in any problem field.
"""
function cost(U::AbstractVector, prob::VPCProblem, x0::StaticVector{13})
    T = promote_type(eltype(U), _scalar(prob), eltype(x0))
    length(U) == 4prob.horizon || throw(DimensionMismatch("U must have length 4·horizon = $(4prob.horizon)"))
    x = SVector{13, T}(x0)
    J = zero(T)
    for k in 1:prob.horizon
        f = _rotors(U, k)
        x = step_model(prob, x, f)
        J += sum(abs2, stage_residual(prob, x, f, k))
    end
    return J / 2
end

"Body inputs `u_k = A f_k` of a rotor-thrust sequence."
controls(prob::VPCProblem, U::AbstractVector) =
    [allocation_matrix(prob.quad) * _rotors(U, k) for k in 1:(length(U) ÷ 4)]

"""
    rollout(prob, x0, U) -> Vector{SVector{13}}

States `x_0 … x_H` predicted by the model (including `ext_accel`) under the
rotor-thrust sequence `U` or a vector of body inputs `SVector{4}`.
"""
rollout(prob::VPCProblem, x0::StaticVector{13}, U::AbstractVector{<:Real}) = rollout(prob, x0, controls(prob, U))

function rollout(prob::VPCProblem, x0::StaticVector{13}, us::AbstractVector{<:StaticVector{4}})
    xs = [x0]
    for u in us
        push!(xs, rk4(xs[end], u, prob.quad, prob.dt, prob.ext_accel))
    end
    return xs
end
