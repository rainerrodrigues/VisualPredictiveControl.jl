# Structured Gauss–Newton / Levenberg–Marquardt with box constraints.
#
# Each iteration linearises every stage with small static forward-mode
# Jacobians,
#
#     δx_k = A_k δx_{k-1} + B_k δf_k,      ρ_k ≈ ρ̄_k + C_k δx_k + D_k δf_k,
#
# where D_k = (√w_act / f_hover)·[0; I] is constant: the control-effort rows
# are the only residuals that depend on f, and they don't depend on x, so
# C_kᵀD_k = 0. Only C_kᵀC_k, C_kᵀρ_k and D_kᵀρ_k are stored.
#
# and solves the Gauss–Newton subproblem with a backward Riccati recursion,
# which gives the same step as factorising the condensed JᵀJ but costs O(H)
# instead of O(H³) and allocates nothing. Levenberg damping is applied to each
# stage's input Hessian; a rejected step only repeats the cheap backward pass.
# The step is projected onto the rotor-thrust box.

"""
    SolverOptions(; max_iters=15, tol=1e-6, rtol=1e-5, λ0=1e-3, time_budget=Inf)

Solver settings. It stops when the projected-gradient norm drops below
`tol`, the relative cost decrease falls below `rtol`, after `max_iters`
iterations, or once `time_budget` seconds have passed (checked between
iterations, so real-time loops can bound the latency). `max_iters=1` gives a
real-time-iteration scheme.
"""
Base.@kwdef struct SolverOptions
    max_iters::Int = 15
    tol::Float64 = 1e-6
    rtol::Float64 = 1e-5
    λ0::Float64 = 1e-3
    λ_min::Float64 = 1e-9
    λ_max::Float64 = 1e9
    time_budget::Float64 = Inf
end

const SM13 = SMatrix{13, 13, Float64, 169}
const SM13x4 = SMatrix{13, 4, Float64, 52}
const SM4x13 = SMatrix{4, 13, Float64, 52}
const SM4 = SMatrix{4, 4, Float64, 16}
const IX = SVector{13}(1:13)
const IF = SVector{4}(14:17)
const I_ACT = SVector{4}(NR_STAGE - 3:NR_STAGE)    # control-effort rows of ρ_k

"""
    VPCSolver(prob; options=SolverOptions(), U0=hover)

Preallocated solver for `prob`. The decision vector `solver.U` holds the rotor
thrusts of the horizon and is warm-started between calls. `solve!` does not
allocate.
"""
mutable struct VPCSolver{P <: VPCProblem}
    prob_ref::Base.RefValue{P}
    U::Vector{Float64}
    Ut::Vector{Float64}
    g::Vector{Float64}
    X::Vector{SVector{13, Float64}}       # x_0 … x_H at U
    A::Vector{SM13}
    B::Vector{SM13x4}
    CtC::Vector{SM13}
    Ctρ::Vector{SVector{13, Float64}}
    Dtρ::Vector{SVector{4, Float64}}
    K::Vector{SM4x13}
    kff::Vector{SVector{4, Float64}}
    options::SolverOptions
    λ::Float64
end

function VPCSolver(prob::VPCProblem; options::SolverOptions=SolverOptions(), U0=nothing)
    _scalar(prob) === Float64 || throw(ArgumentError("VPCSolver needs a Float64 problem"))
    H, n = prob.horizon, num_variables(prob)
    U = U0 === nothing ? fill(hover_rotor_thrust(prob.quad), n) : collect(Float64, U0)
    length(U) == n || throw(DimensionMismatch("U0 must have length $n"))
    z(T) = zeros(T, H)
    return VPCSolver(Ref(prob), U, similar(U), zeros(n), zeros(SVector{13, Float64}, H + 1), z(SM13), z(SM13x4),
                     z(SM13), z(SVector{13, Float64}), z(SVector{4, Float64}), z(SM4x13), z(SVector{4, Float64}),
                     options, options.λ0)
end

"The problem the solver currently optimises."
problem(s::VPCSolver) = s.prob_ref[]

"""
    set_problem!(solver, prob)

Swap in a modified problem of the same type and horizon (new goal, target,
weights, wind estimate, …) without reallocating; the warm start is kept.
"""
function set_problem!(s::VPCSolver{P}, prob::P) where {P}
    prob.horizon == problem(s).horizon || throw(ArgumentError("horizon cannot change"))
    s.prob_ref[] = prob
    return s
end

"""
    warm_start!(solver)

Shift the plan one stage forward (receding horizon); the last stage repeats.
"""
function warm_start!(s::VPCSolver)
    n = length(s.U)
    copyto!(s.U, 1, s.U, 5, n - 4)
    return s
end

"Body inputs of the current plan."
plan_controls(s::VPCSolver) = controls(problem(s), s.U)

"Body input of the first stage of the current plan."
first_control(s::VPCSolver) = allocation_matrix(problem(s).quad) * _rotors(s.U, 1)

# Value and Jacobian of a static-vector function. ForwardDiff's StaticArrays
# path seeds all N partials in one pass and extracts an SMatrix without
# allocating; one extra primal call for the value is cheaper than unpacking it
# from the duals.
@inline _value_jacobian(f::F, z::SVector) where {F} = (f(z), ForwardDiff.jacobian(f, z))

# ∂ρ_act/∂f: the control-effort residual is √w_act (f − f_hover)/f_hover
_act_scale(prob::VPCProblem) = sqrt(prob.weights.act) / hover_rotor_thrust(prob.quad)

# linearise all stages at s.U from x0; returns the cost
function _linearize!(s::VPCSolver, prob::VPCProblem, x0::SVector{13, Float64})
    x = x0
    s.X[1] = x
    c = 0.0
    @inbounds for k in 1:prob.horizon
        f = _rotors(s.U, k)
        xf = vcat(x, f)
        xn, Jd = _value_jacobian(z -> step_model(prob, z[IX], z[IF]), xf)
        ρ, C = _value_jacobian(z -> stage_residual(prob, z, f, k), xn)
        s.A[k] = Jd[:, IX]; s.B[k] = Jd[:, IF]
        s.CtC[k] = C' * C
        s.Ctρ[k] = C' * ρ
        s.Dtρ[k] = _act_scale(prob) * ρ[I_ACT]
        c += sum(abs2, ρ)
        x = xn
        s.X[k + 1] = x
    end
    return c / 2
end

# backward pass: gradient g = Jᵀr (adjoint recursion) and, if `riccati`, the
# damped Gauss–Newton feedback/feedforward gains. Returns false if the damped
# input Hessian could not be inverted.
function _backward!(s::VPCSolver, prob::VPCProblem, λ::Float64; gradient::Bool)
    P = zero(SM13)
    p = zero(SVector{13, Float64})
    μn = zero(SVector{13, Float64})          # A_{k+1}ᵀ μ_{k+1}
    DtD = SM4(_act_scale(prob)^2 * I)
    @inbounds for k in prob.horizon:-1:1
        A, B, Ctρ, Dtρ = s.A[k], s.B[k], s.Ctρ[k], s.Dtρ[k]
        if gradient
            μ = Ctρ + μn
            gk = Dtρ + B' * μ
            for j in 1:4
                s.g[4(k - 1) + j] = gk[j]
            end
            μn = A' * μ
        end
        S = s.CtC[k] + P
        sv = Ctρ + p
        SB = S * B
        Quu = B' * SB + DtD
        Quu = (Quu + Quu') / 2
        Qux = SB' * A
        Qxx = A' * (S * A)
        qu = B' * sv + Dtρ
        qx = A' * sv
        Qd = Quu + λ * SM4(Diagonal(diag(Quu) .+ 1e-6))
        Qinv = inv(Qd)
        all(isfinite, Qinv) || return false
        K = -(Qinv * Qux)
        kf = -(Qinv * qu)
        s.K[k] = K
        s.kff[k] = kf
        P = Qxx + K' * Quu * K + K' * Qux + Qux' * K
        P = (P + P') / 2
        p = qx + K' * (Quu * kf) + K' * qu + Qux' * kf
    end
    return true
end

# forward pass of the linear model: candidate s.Ut = clamp(U + δf)
function _forward!(s::VPCSolver, H::Int, lo::Float64, hi::Float64)
    δx = zero(SVector{13, Float64})
    @inbounds for k in 1:H
        f = _rotors(s.U, k)
        ft = clamp.(f + s.kff[k] + s.K[k] * δx, lo, hi)
        for j in 1:4
            s.Ut[4(k - 1) + j] = ft[j]
        end
        δx = s.A[k] * δx + s.B[k] * (ft - f)
    end
    return s
end

"""
    solve!(solver, x0) -> NamedTuple

Optimise the rotor-thrust plan from state `x0`, starting from `solver.U`.
Returns `(; cost, iterations, converged, time)`; the plan is in `solver.U`
and the predicted states in `solver.X`.
"""
function solve!(s::VPCSolver, x0::StaticVector{13})
    t0 = time_ns()
    opt = s.options
    prob = problem(s)
    H = prob.horizon
    x0 = SVector{13, Float64}(x0)
    lo, hi = variable_bounds(prob)
    U = s.U
    clamp!(U, lo, hi)
    s.λ = max(s.λ, opt.λ0)
    c = _linearize!(s, prob, x0)
    converged = false
    iters = 0
    for it in 1:opt.max_iters
        iters = it
        accepted = false
        rel = 0.0
        first = true
        while s.λ ≤ opt.λ_max
            ok = _backward!(s, prob, s.λ; gradient=first)
            if first
                first = false
                pg = 0.0
                @inbounds for i in eachindex(U)
                    pg = max(pg, abs(clamp(U[i] - s.g[i], lo, hi) - U[i]))
                end
                if pg < opt.tol
                    converged = true
                    break
                end
            end
            if ok
                _forward!(s, H, lo, hi)
                ct = cost(s.Ut, prob, x0)
                if isfinite(ct) && ct < c
                    rel = (c - ct) / max(c, eps())
                    copyto!(U, s.Ut)
                    s.λ = max(s.λ / 3, opt.λ_min)
                    accepted = true
                    break
                end
            end
            s.λ *= 4
        end
        converged && break
        if accepted
            c = _linearize!(s, prob, x0)
        else
            s.λ = min(s.λ, opt.λ_max)
            converged = true                 # no descent possible at any damping
            break
        end
        if rel < opt.rtol
            converged = true
            break
        end
        (time_ns() - t0) * 1e-9 ≥ opt.time_budget && break
    end
    return (; cost=c, iterations=iters, converged, time=(time_ns() - t0) * 1e-9)
end
