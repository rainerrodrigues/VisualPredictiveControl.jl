# Pinhole camera rigidly mounted on the body. The optical frame follows the
# OpenCV convention: z along the optical axis, x right, y down.

# body (x fwd, y left, z up) → optical frame of a forward-looking camera
const B_TO_CV = @SMatrix [0.0 -1.0 0.0;
                          0.0 0.0 -1.0;
                          1.0 0.0 0.0]

"""
    PinholeCamera(; fx=320, fy=320, cx=320, cy=240, width=640, height=480,
                  tilt=0.0, p_BC=(0.08, 0.0, 0.02))

Forward-looking pinhole camera. `tilt` pitches the optical axis up (rad);
`p_BC` is the camera centre in the body frame (m). For other mountings use the
positional constructor `PinholeCamera(fx, fy, cx, cy, width, height, R_CB, p_BC)`
where `R_CB` maps body vectors into the optical frame.
"""
struct PinholeCamera{T <: Real}
    fx::T
    fy::T
    cx::T
    cy::T
    width::Int
    height::Int
    R_CB::SMatrix{3, 3, T, 9}
    p_BC::SVector{3, T}
end

function PinholeCamera(fx, fy, cx, cy, width::Integer, height::Integer, R_CB::AbstractMatrix, p_BC)
    T = float(promote_type(typeof(fx), typeof(fy), typeof(cx), typeof(cy), eltype(R_CB), eltype(p_BC)))
    return PinholeCamera{T}(fx, fy, cx, cy, width, height, SMatrix{3, 3, T}(R_CB), SVector{3, T}(p_BC...))
end

function PinholeCamera(; fx=320.0, fy=320.0, cx=320.0, cy=240.0, width=640, height=480, tilt=0.0,
                       p_BC=(0.08, 0.0, 0.02))
    s, c = sincos(tilt)
    Ry = @SMatrix [c 0 -s; 0 1 0; s 0 c]     # rotation by −tilt about body y (nose up)
    R_CB = B_TO_CV * Ry'
    return PinholeCamera(fx, fy, cx, cy, width, height, R_CB, p_BC)
end

_scalar(::PinholeCamera{T}) where {T} = T

"Horizontal and vertical field of view (rad) of the camera."
field_of_view(c::PinholeCamera) = (2atan(c.width / (2c.fx)), 2atan(c.height / (2c.fy)))

"Normalised image coordinates → pixels."
to_pixels(c::PinholeCamera, s::StaticVector{2}) = SVector(c.fx * s[1] + c.cx, c.fy * s[2] + c.cy)
"Pixels → normalised image coordinates."
to_normalized(c::PinholeCamera, px::AbstractVector) = SVector((px[1] - c.cx) / c.fx, (px[2] - c.cy) / c.fy)

"""
    camera_point(x, p_target, cam, v_target=0) -> (p_C, ṗ_C)

Target position in the optical frame and its time derivative for a world
point moving with velocity `v_target`, given the vehicle state `x`:

    p_B = R_BW (p_f − p),  ṗ_B = −ω × p_B + R_BW (v_f − v),
    p_C = R_CB (p_B − p_BC),  ṗ_C = R_CB ṗ_B.
"""
@inline function camera_point(x::StaticVector{13}, pf::StaticVector{3}, cam::PinholeCamera,
                              vf::StaticVector{3}=SVector(0.0, 0.0, 0.0))
    R_WB = quat_to_rotmat(attitude(x))
    pB = R_WB' * (pf - position(x))
    pBd = -cross(body_rates(x), pB) + R_WB' * (vf - velocity(x))
    return cam.R_CB * (pB - cam.p_BC), cam.R_CB * pBd
end

"""
    project(x, p_target, cam, v_target=0; min_depth=1e-3) -> (s, ṡ, depth)

Normalised image coordinates `s = [x_C/z_C, y_C/z_C]` of the target, their
analytic time derivative `ṡ` (the image-plane velocity that causes motion
blur) and the optical depth `z_C`. The depth used for division is clamped at
`min_depth` so the map stays finite when the target is behind the camera.
"""
@inline function project(x::StaticVector{13}, pf::StaticVector{3}, cam::PinholeCamera,
                         vf::StaticVector{3}=SVector(0.0, 0.0, 0.0); min_depth=1e-3)
    pC, pCd = camera_point(x, pf, cam, vf)
    z = pC[3]
    zs = max(z, oftype(z, min_depth))
    s = SVector(pC[1] / zs, pC[2] / zs)
    sd = SVector((pCd[1] - s[1] * pCd[3]) / zs, (pCd[2] - s[2] * pCd[3]) / zs)
    return s, sd, z
end
