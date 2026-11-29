module VisualPredictiveControlSpatialRenderExt

using VisualPredictiveControl
using VisualPredictiveControl: VPCProblem, PinholeCamera, position, attitude, quat_to_rotmat
using StaticArrays
import SpatialRender
using SpatialRender: Vec3f, Vec4f, Polyline, LineLayer, PointCloud, Scene, add!

_v3f(p) = Vec3f(Float32(p[1]), Float32(p[2]), Float32(p[3]))

# image corners → world points at optical depth d for the camera at state x
function _frustum_polylines(x, cam::PinholeCamera, d, color)
    R_WB = quat_to_rotmat(attitude(x))
    p = position(x)
    toW(pC) = p + R_WB * (cam.p_BC + cam.R_CB' * pC)
    apex = toW(SVector(0.0, 0.0, 0.0))
    corners = [toW(SVector((u - cam.cx) / cam.fx * d, (v - cam.cy) / cam.fy * d, d))
               for (u, v) in ((0, 0), (cam.width, 0), (cam.width, cam.height), (0, cam.height))]
    lines = [Polyline([_v3f(apex), _v3f(c)], color) for c in corners]
    push!(lines, Polyline([_v3f(c) for c in (corners..., corners[1])], color))
    return lines
end

function VisualPredictiveControl.trajectory_scene(prob::VPCProblem, X::AbstractVector; plan=nothing,
                                                  frustum_every::Integer=10, frustum_depth::Real=1.0)
    scene = Scene()
    traj = Polyline([_v3f(position(x)) for x in X], Vec4f(0.20, 0.55, 0.95, 1))
    add!(scene, LineLayer([traj]; name="trajectory", width=3.0))
    if plan !== nothing
        add!(scene, LineLayer([Polyline([_v3f(position(x)) for x in plan], Vec4f(0.95, 0.60, 0.15, 1))];
                              name="plan", width=2.0))
    end
    fr = Polyline[]
    for k in 1:max(frustum_every, 1):length(X)
        append!(fr, _frustum_polylines(X[k], prob.cam, frustum_depth, Vec4f(0.6, 0.6, 0.65, 0.8)))
    end
    isempty(fr) || add!(scene, LineLayer(fr; name="frustums", width=1.0))
    add!(scene, PointCloud([_v3f(prob.target)]; rgb=[(0xe0, 0x30, 0x30)], name="target", point_size=12.0))
    add!(scene, PointCloud([_v3f(prob.goal)]; rgb=[(0x30, 0xc0, 0x50)], name="goal", point_size=10.0))
    return scene
end

end
