# Differentiable MPC: derivatives of the cost and of the optimal plan with
# respect to problem parameters θ (weights, camera extrinsics, mass, goal, …).

"""
    parameter_gradient(build, θ, x0, U) -> ∇θ J

Gradient of the objective at a fixed plan `U` with respect to the parameters
`θ`, where `build(θ)` returns a [`VPCProblem`](@ref). `build` must be generic
in the element type of `θ` (e.g. `θ -> VPCProblem(quad, PinholeCamera(tilt=θ[1]); …)`).
"""
parameter_gradient(build, θ::AbstractVector, x0::StaticVector{13}, U::AbstractVector) =
    ForwardDiff.gradient(θv -> cost(U, build(θv), x0), θ)

"""
    solution_sensitivity(build, θ, x0, U; active_tol=1e-7) -> Matrix

Jacobian `∂U*/∂θ` (size `4H × length(θ)`) of the optimal rotor-thrust plan
`U = U*(θ)` by implicit differentiation of the stationarity condition
`∇_U J(U*, θ) = 0`:

    ∂U*_F/∂θ = −(∇²_{UU} J)_{FF}⁻¹ (∇²_{Uθ} J)_F

on the free set `F` (variables not at a rotor bound); saturated variables get
zero sensitivity. `chunk` is the inner forward-mode chunk size. `U` must be a converged solution of `build(θ)` (solve it to
a tight tolerance first). Sensitivities of the body inputs follow from
`u_k = A f_k`.

This is what lets you tune perception/control parameters end to end: for a
loss `L(U*)`, `dL/dθ = (∂U*/∂θ)' ∇L`.
"""
function solution_sensitivity(build, θ::AbstractVector, x0::StaticVector{13}, U::AbstractVector; active_tol=1e-7,
                              chunk::Integer=4)
    prob = build(θ)
    lo, hi = ForwardDiff.value.(variable_bounds(prob))
    # Nested duals: keep the chunks small, wide nested duals over the 13-state
    # RK4 make compile times explode while saving little run time.
    function gradU(Uv, θv)
        f = Uu -> cost(Uu, build(θv), x0)
        return ForwardDiff.gradient(f, Uv, ForwardDiff.GradientConfig(f, Uv, ForwardDiff.Chunk{chunk}()))
    end
    gu = Uv -> gradU(Uv, θ)
    gθ = θv -> gradU(U, θv)
    Huu = ForwardDiff.jacobian(gu, U, ForwardDiff.JacobianConfig(gu, U, ForwardDiff.Chunk{1}()))
    Huθ = ForwardDiff.jacobian(gθ, θ, ForwardDiff.JacobianConfig(gθ, θ, ForwardDiff.Chunk{1}()))
    free = findall(u -> lo + active_tol < u < hi - active_tol, U)
    S = zeros(length(U), length(θ))
    if !isempty(free)
        S[free, :] = -(Symmetric(Huu[free, free]) \ Huθ[free, :])
    end
    return S
end
