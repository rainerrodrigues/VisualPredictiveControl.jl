# Coupled perception–action optimal control problem, written as a nonlinear
# least-squares objective J(U) = ½‖r(U)‖² over the rotor thrusts of the horizon.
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
    VPCProblem(quad, cam; target, goal, weights=VPCWeights(), dt=0.05, horizon=20,
               s_ref=(0,0), fov_margin_px=20, barrier_px=60, min_depth=0.3)

A Visual Predictive Control problem: steer the quadrotor `quad` towards the
waypoint `goal` while keeping the static world point `target` near `s_ref`
(normalised image coordinates, default the principal point) of `cam`.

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
    goal::V
    s_ref::S
    dt::T
    horizon::Int
    fov_margin_px::T
    barrier_px::T
    min_depth::T
end

function VPCProblem(quad::QuadrotorParams, cam::PinholeCamera; target, goal, weights::VPCWeights=VPCWeights(),
                    dt=0.05, horizon::Integer=20, s_ref=(0.0, 0.0), fov_margin_px=20.0, barrier_px=60.0,
                    min_depth=0.3)
    horizon ≥ 1 || throw(ArgumentError("horizon must be ≥ 1"))
    dt > 0 || throw(ArgumentError("dt must be positive"))
    2(fov_margin_px + barrier_px) < min(cam.width, cam.height) ||
        throw(ArgumentError("fov_margin_px + barrier_px leaves no free image area"))
    Tv = float(promote_type(eltype(target), eltype(goal)))
    T = float(promote_type(typeof(dt), typeof(fov_margin_px), typeof(barrier_px), typeof(min_depth)))
    return VPCProblem(quad, cam, weights, SVector{3, Tv}(target...), SVector{3, Tv}(goal...),
                      SVector{2}(float.(s_ref)...), T(dt), Int(horizon), T(fov_margin_px), T(barrier_px),
                      T(min_depth))
end

_scalar(p::VPCProblem) = promote_type(_scalar(p.quad), _scalar(p.cam), _scalar(p.weights), eltype(p.target),
                                      eltype(p.s_ref), typeof(p.dt))

"""
    remake(prob; kwargs...) -> VPCProblem

Copy of `prob` with some fields replaced (e.g. `remake(prob; goal=SVector(1,2,3))`).
"""
function remake(p::VPCProblem; quad=p.quad, cam=p.cam, weights=p.weights, target=p.target, goal=p.goal,
              s_ref=p.s_ref, dt=p.dt, horizon=p.horizon, fov_margin_px=p.fov_margin_px, barrier_px=p.barrier_px,
              min_depth=p.min_depth)
    return VPCProblem(quad, cam; target, goal, weights, s_ref, dt, horizon, fov_margin_px, barrier_px, min_depth)
end

const NR_STAGE = 22   # residuals per stage: vis 2, blur 2, fov 4, depth 1, pos 3, vel 3, rate 3, act 4

"Number of residuals of the least-squares objective."
num_residuals(p::VPCProblem) = NR_STAGE * p.horizon
num_variables(p::VPCProblem) = 4 * p.horizon

"Box bounds `(lo, hi)` of the rotor-thrust decision variables."
variable_bounds(p::VPCProblem) = (p.quad.rotor_min, p.quad.rotor_max)

# normalised-coordinate limits where the FOV barrier becomes active
function _barrier_box(p::VPCProblem)
    c = p.cam
    m = p.fov_margin_px + p.barrier_px
    return ((m - c.cx) / c.fx, (c.width - m - c.cx) / c.fx, (m - c.cy) / c.fy, (c.height - m - c.cy) / c.fy)
end

@inline _rotors(U::AbstractVector, k::Integer) = SVector(U[4k - 3], U[4k - 2], U[4k - 1], U[4k])

@inline function _put!(r, i, v::StaticVector{N}) where {N}
    @inbounds for j in 1:N
        r[i + j] = v[j]
    end
    return i + N
end

"""
    residuals!(r, U, prob, x0) -> r

Fill `r` (length [`num_residuals`](@ref)) with the residual vector of the
VPC objective for the rotor-thrust sequence `U` (length `4H`) from state `x0`.
Generic in the element type of `r`, `U` and the problem.
"""
function residuals!(r::AbstractVector, U::AbstractVector, prob::VPCProblem, x0::StaticVector{13})
    T = eltype(r)
    H = prob.horizon
    length(U) == 4H || throw(DimensionMismatch("U must have length 4·horizon = $(4H)"))
    length(r) == NR_STAGE * H || throw(DimensionMismatch("r must have length $(NR_STAGE * H)"))
    w = prob.weights
    A = allocation_matrix(prob.quad)
    fh = hover_rotor_thrust(prob.quad)
    umin, umax, vmin, vmax = _barrier_box(prob)
    svis, sblur, sact = sqrt(w.vis), sqrt(w.blur), sqrt(w.act)
    sfov, sdep = sqrt(w.fov), sqrt(w.depth)
    o = zero(T)
    x = SVector{13, T}(x0)
    i = 0
    for k in 1:H
        f = _rotors(U, k)
        x = rk4(x, A * f, prob.quad, prob.dt)
        tk = k == H ? w.terminal : one(w.terminal)
        s, sd, z = project(x, prob.target, prob.cam; min_depth=prob.min_depth)
        i = _put!(r, i, svis * (s - prob.s_ref))
        i = _put!(r, i, sblur * sd)
        i = _put!(r, i, sfov * SVector(max(o, umin - s[1]), max(o, s[1] - umax),
                                       max(o, vmin - s[2]), max(o, s[2] - vmax)))
        i = _put!(r, i, sdep * SVector(max(o, prob.min_depth - z)))
        i = _put!(r, i, sqrt(w.pos * tk) * (position(x) - prob.goal))
        i = _put!(r, i, sqrt(w.vel * tk) * velocity(x))
        i = _put!(r, i, sqrt(w.rate * tk) * body_rates(x))
        i = _put!(r, i, sact * (f .- fh) / fh)
    end
    return r
end

"""
    cost(U, prob, x0) -> J

Objective `J = ½‖r(U)‖²`. Differentiable in `U` and in any problem field.
"""
function cost(U::AbstractVector, prob::VPCProblem, x0::StaticVector{13})
    T = promote_type(eltype(U), _scalar(prob), eltype(x0))
    r = residuals!(Vector{T}(undef, num_residuals(prob)), U, prob, x0)
    return sum(abs2, r) / 2
end

"Body inputs `u_k = A f_k` of a rotor-thrust sequence."
controls(prob::VPCProblem, U::AbstractVector) =
    [allocation_matrix(prob.quad) * _rotors(U, k) for k in 1:(length(U) ÷ 4)]

"""
    rollout(prob, x0, U) -> Vector{SVector{13}}

States `x_0 … x_H` under the rotor-thrust sequence `U` (or a vector of body
inputs `SVector{4}`).
"""
rollout(prob::VPCProblem, x0::StaticVector{13}, U::AbstractVector{<:Real}) = rollout(prob, x0, controls(prob, U))

function rollout(prob::VPCProblem, x0::StaticVector{13}, us::AbstractVector{<:StaticVector{4}})
    xs = [x0]
    for u in us
        push!(xs, rk4(xs[end], u, prob.quad, prob.dt))
    end
    return xs
end
