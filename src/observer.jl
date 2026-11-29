# Disturbance (wind / model-error) estimation for offset-free tracking.

"""
    DisturbanceObserver(; gain=0.2, limit=5.0)

Integral estimate of an unmodelled external world acceleration (steady wind,
mass or thrust-coefficient error). Each tick, the gap between the measured
velocity and the model's one-step prediction (which already contains the
current estimate) is integrated:

    â ← â + gain · (v_measured − v_predicted) / dt,    ‖â‖ ≤ limit.

Feed `â` back into the model through the problem's `ext_accel` (see
[`simulate`](@ref) with `observer=`); the MPC then compensates the
disturbance and steady wind no longer leaves a position offset. `gain ∈ (0, 1]`
trades convergence speed against noise.
"""
mutable struct DisturbanceObserver
    estimate::SVector{3, Float64}
    gain::Float64
    limit::Float64
end

function DisturbanceObserver(; gain::Real=0.2, limit::Real=5.0, estimate=SVector(0.0, 0.0, 0.0))
    0 < gain ≤ 1 || throw(ArgumentError("gain must lie in (0, 1]"))
    limit > 0 || throw(ArgumentError("limit must be positive"))
    return DisturbanceObserver(SVector{3, Float64}(estimate...), gain, limit)
end

"""
    update!(observer, v_measured, v_predicted, dt) -> estimate

Integrate one velocity innovation and return the new acceleration estimate.
"""
function update!(o::DisturbanceObserver, v_meas::AbstractVector, v_pred::AbstractVector, dt::Real)
    a = o.estimate + o.gain * (SVector{3, Float64}(v_meas) - SVector{3, Float64}(v_pred)) / dt
    n = norm(a)
    o.estimate = n > o.limit ? a * (o.limit / n) : a
    return o.estimate
end

"Reset the estimate to zero."
reset_observer!(o::DisturbanceObserver) = (o.estimate = SVector(0.0, 0.0, 0.0); o)
