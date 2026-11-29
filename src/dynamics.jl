# Rigid-body quadrotor: world frame z-up, body frame x forward / y left / z up,
# thrust along body +z. Controls u = [c, τx, τy, τz] (N, N·m).

"""
    QuadrotorParams(; mass=0.75, gravity=9.81, inertia=(2.5e-3, 2.5e-3, 4.3e-3),
                    arm_length=0.15, yaw_coeff=0.016, rotor_min=0.0,
                    thrust_to_weight=2.5, rotor_max=thrust_to_weight*mass*gravity/4)

Quadrotor in X configuration. `inertia` is the diagonal of the body inertia
(kg·m²), `arm_length` the hub-to-rotor distance (m), `yaw_coeff` the rotor
drag-torque-to-thrust ratio (m), and `rotor_min`/`rotor_max` the per-rotor
thrust saturation (N).
"""
struct QuadrotorParams{T <: Real}
    mass::T
    gravity::T
    inertia::SVector{3, T}
    arm_length::T
    yaw_coeff::T
    rotor_min::T
    rotor_max::T
end

function QuadrotorParams(; mass=0.75, gravity=9.81, inertia=(2.5e-3, 2.5e-3, 4.3e-3), arm_length=0.15,
                         yaw_coeff=0.016, rotor_min=0.0, thrust_to_weight=2.5,
                         rotor_max=thrust_to_weight * mass * gravity / 4)
    T = float(promote_type(typeof(mass), typeof(gravity), eltype(inertia), typeof(arm_length),
                           typeof(yaw_coeff), typeof(rotor_min), typeof(rotor_max)))
    rotor_max > rotor_min || throw(ArgumentError("rotor_max must exceed rotor_min"))
    4rotor_max > mass * gravity || throw(ArgumentError("rotors cannot lift the vehicle (4·rotor_max ≤ m·g)"))
    return QuadrotorParams{T}(mass, gravity, SVector{3, T}(inertia...), arm_length, yaw_coeff, rotor_min, rotor_max)
end

_scalar(::QuadrotorParams{T}) where {T} = T

"""
    allocation_matrix(p) -> SMatrix{4,4}

Map from rotor thrusts `f` to `u = [c, τx, τy, τz]`. Rotor order: front-right,
rear-left, front-left, rear-right; rotors 1–2 and 3–4 spin in opposite
directions.
"""
function allocation_matrix(p::QuadrotorParams)
    a = p.arm_length / sqrt(2)
    κ = p.yaw_coeff
    o = one(a)
    return @SMatrix [o o o o;
                     -a a a -a;
                     -a a -a a;
                     κ κ -κ -κ]
end

"Rotor thrusts that produce `u` (inverse allocation)."
rotor_thrusts(u::StaticVector{4}, p::QuadrotorParams) = allocation_matrix(p) \ u

"Per-rotor thrust at hover."
hover_rotor_thrust(p::QuadrotorParams) = p.mass * p.gravity / 4

"Hover input `[m·g, 0, 0, 0]`."
hover_input(p::QuadrotorParams) = SVector(p.mass * p.gravity, zero(p.mass), zero(p.mass), zero(p.mass))

"""
    dynamics(x, u, p, a_ext=0) -> ẋ

Continuous-time 6-DoF dynamics. `a_ext` is an optional external world-frame
acceleration (wind gusts, model error) used by the simulator.
"""
@inline function dynamics(x::StaticVector{13}, u::StaticVector{4}, p::QuadrotorParams,
                          a_ext::StaticVector{3}=SVector(0.0, 0.0, 0.0))
    v = velocity(x)
    q = attitude(x)
    ω = body_rates(x)
    R = quat_to_rotmat(q)
    acc = R[:, 3] * (u[1] / p.mass) + a_ext - SVector(zero(p.gravity), zero(p.gravity), p.gravity)
    qd = quat_mul(q, SVector(zero(eltype(ω)), ω[1], ω[2], ω[3])) / 2
    J = p.inertia
    τ = SVector(u[2], u[3], u[4])
    ωd = (τ - cross(ω, J .* ω)) ./ J
    return vcat(v, acc, qd, ωd)
end

@inline function _normalize_quat(x::StaticVector{13})
    q = attitude(x)
    return vcat(x[SVector(1, 2, 3, 4, 5, 6)], q / norm(q), body_rates(x))
end

"""
    rk4(x, u, p, dt, a_ext=0) -> x⁺

One fixed-step RK4 step with zero-order-hold input; the quaternion is
renormalised afterwards. Allocation-free and generic in the element type.
"""
@inline function rk4(x::StaticVector{13}, u::StaticVector{4}, p::QuadrotorParams, dt::Real,
                     a_ext::StaticVector{3}=SVector(0.0, 0.0, 0.0))
    k1 = dynamics(x, u, p, a_ext)
    k2 = dynamics(x + (dt / 2) * k1, u, p, a_ext)
    k3 = dynamics(x + (dt / 2) * k2, u, p, a_ext)
    k4 = dynamics(x + dt * k3, u, p, a_ext)
    return _normalize_quat(x + (dt / 6) * (k1 + 2k2 + 2k3 + k4))
end
