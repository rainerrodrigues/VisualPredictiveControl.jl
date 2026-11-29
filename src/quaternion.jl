# Unit quaternions q = [w, x, y, z] (Hamilton convention, scalar first).
# `quat_to_rotmat(q)` is R_WB: it maps body-frame vectors into the world frame.

"Hamilton product `p ⊗ q`."
@inline function quat_mul(p::StaticVector{4}, q::StaticVector{4})
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return SVector(pw * qw - px * qx - py * qy - pz * qz,
                   pw * qx + px * qw + py * qz - pz * qy,
                   pw * qy - px * qz + py * qw + pz * qx,
                   pw * qz + px * qy - py * qx + pz * qw)
end

"Rotation matrix R_WB of the unit quaternion `q` (body → world)."
@inline function quat_to_rotmat(q::StaticVector{4})
    w, x, y, z = q
    return SMatrix{3, 3}(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
                         2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
                         2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
end

"Quaternion of a rotation by `θ` about `axis` (normalised internally)."
function quat_from_axis_angle(axis::AbstractVector, θ::Real)
    a = SVector{3}(axis) / norm(axis)
    s, c = sincos(θ / 2)
    return SVector(c, s * a[1], s * a[2], s * a[3])
end

"Quaternion of a pure yaw `ψ` about world z."
quat_from_yaw(ψ::Real) = quat_from_axis_angle(SVector(0, 0, 1), ψ)

# ---------------------------------------------------------------------------
# 13-dimensional state x = [p; v; q; ω]

const IDX_P = SVector(1, 2, 3)
const IDX_V = SVector(4, 5, 6)
const IDX_Q = SVector(7, 8, 9, 10)
const IDX_W = SVector(11, 12, 13)

"""
    quad_state(p, v=0, q=identity, ω=0) -> SVector{13}

Stack position `p` (world), velocity `v` (world), attitude quaternion `q`
(R_WB) and body angular rates `ω` into a state vector.
"""
function quad_state(p, v=SVector(0.0, 0.0, 0.0), q=SVector(1.0, 0.0, 0.0, 0.0), ω=SVector(0.0, 0.0, 0.0))
    return vcat(SVector{3}(p), SVector{3}(v), SVector{4}(q), SVector{3}(ω))
end

position(x::StaticVector{13}) = x[IDX_P]
velocity(x::StaticVector{13}) = x[IDX_V]
attitude(x::StaticVector{13}) = x[IDX_Q]
body_rates(x::StaticVector{13}) = x[IDX_W]
