# Box-constrained Levenberg–Marquardt on the stacked residual vector, with the
# Jacobian from forward-mode AD through the whole RK4 rollout.

"""
    SolverOptions(; max_iters=15, tol=1e-6, rtol=1e-5, λ0=1e-3)

Levenberg–Marquardt settings. The solver stops when the projected gradient
norm drops below `tol`, the relative cost decrease falls below `rtol`, or
after `max_iters` iterations (the real-time budget).
"""
Base.@kwdef struct SolverOptions
    max_iters::Int = 15
    tol::Float64 = 1e-6
    rtol::Float64 = 1e-5
    λ0::Float64 = 1e-3
    λ_min::Float64 = 1e-9
    λ_max::Float64 = 1e9
end

mutable struct VPCSolver{P <: VPCProblem, F, CFG}
    prob_ref::Base.RefValue{P}
    f!::F
    x0::Base.RefValue{SVector{13, Float64}}
    U::Vector{Float64}
    r::Vector{Float64}
    J::Matrix{Float64}
    JtJ::Matrix{Float64}
    g::Vector{Float64}
    Ut::Vector{Float64}
    rt::Vector{Float64}
    cfg::CFG
    options::SolverOptions
    λ::Float64
end

"""
    VPCSolver(prob; options=SolverOptions(), U0=hover)

Preallocated solver for `prob`. The decision vector `solver.U` holds the rotor
thrusts of the horizon and is warm-started between calls.
"""
function VPCSolver(prob::VPCProblem; options::SolverOptions=SolverOptions(), U0=nothing)
    _scalar(prob) === Float64 || throw(ArgumentError("VPCSolver needs a Float64 problem"))
    n, m = num_variables(prob), num_residuals(prob)
    x0 = Ref(quad_state(SVector(0.0, 0.0, 0.0)))
    pref = Ref(prob)
    f! = (r, U) -> residuals!(r, U, pref[], x0[])
    U = U0 === nothing ? fill(hover_rotor_thrust(prob.quad), n) : collect(Float64, U0)
    r = zeros(m)
    cfg = ForwardDiff.JacobianConfig(f!, r, U)
    return VPCSolver(pref, f!, x0, U, r, zeros(m, n), zeros(n, n), zeros(n), similar(U), similar(r), cfg,
                     options, options.λ0)
end

"""
    warm_start!(solver)

Shift the plan one stage forward (receding horizon); the last stage repeats.
"""
function warm_start!(s::VPCSolver)
    U = s.U
    n = length(U)
    copyto!(U, 1, U, 5, n - 4)
    return s
end

"""
    solve!(solver, x0) -> NamedTuple

Optimise the rotor-thrust plan from state `x0`, starting from `solver.U`.
Returns `(; cost, iterations, converged, time)`; the plan is in `solver.U`.
"""
function solve!(s::VPCSolver, x0::StaticVector{13})
    t0 = time_ns()
    opt = s.options
    s.x0[] = SVector{13, Float64}(x0)
    lo, hi = variable_bounds(problem(s))
    U, r, J, g, JtJ, Ut, rt = s.U, s.r, s.J, s.g, s.JtJ, s.Ut, s.rt
    clamp!(U, lo, hi)
    s.λ = max(s.λ, opt.λ0)
    s.f!(r, U)
    c = dot(r, r) / 2
    converged = false
    iters = 0
    for it in 1:opt.max_iters
        iters = it
        ForwardDiff.jacobian!(J, s.f!, r, U, s.cfg)
        mul!(g, J', r)
        # projected-gradient optimality
        pg = zero(c)
        @inbounds for i in eachindex(U)
            pg = max(pg, abs(clamp(U[i] - g[i], lo, hi) - U[i]))
        end
        if pg < opt.tol
            converged = true
            break
        end
        mul!(JtJ, J', J)
        accepted = false
        rel = zero(c)
        for _ in 1:12
            M = copy(JtJ)
            @inbounds for i in axes(M, 1)
                M[i, i] += s.λ * (JtJ[i, i] + 1e-6)
            end
            F = cholesky!(Symmetric(M); check=false)
            if issuccess(F)
                Ut .= U .- (F \ g)
                clamp!(Ut, lo, hi)
                s.f!(rt, Ut)
                ct = dot(rt, rt) / 2
                if isfinite(ct) && ct < c
                    rel = (c - ct) / max(c, eps())
                    copyto!(U, Ut); copyto!(r, rt); c = ct
                    s.λ = max(s.λ / 3, opt.λ_min)
                    accepted = true
                    break
                end
            end
            s.λ = min(s.λ * 4, opt.λ_max)
        end
        if !accepted || rel < opt.rtol
            converged = !accepted || rel < opt.rtol
            break
        end
    end
    return (; cost=c, iterations=iters, converged, time=(time_ns() - t0) * 1e-9)
end

"Body inputs of the current plan."
plan_controls(s::VPCSolver) = controls(problem(s), s.U)

"The problem the solver currently optimises."
problem(s::VPCSolver) = s.prob_ref[]

"""
    set_problem!(solver, prob)

Swap in a modified problem of the same type and horizon (new goal, target,
weights, …) without reallocating; the warm start is kept.
"""
function set_problem!(s::VPCSolver{P}, prob::P) where {P}
    prob.horizon == problem(s).horizon || throw(ArgumentError("horizon cannot change"))
    s.prob_ref[] = prob
    return s
end
