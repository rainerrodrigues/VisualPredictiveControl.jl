"""
    VisualPredictiveControl

Perception-aware model predictive control for quadrotors, closed directly in
the image plane. The 6-DoF dynamics, camera projection and cost are plain
generic Julia functions over `StaticArrays`, so the whole horizon rollout is
differentiable with `ForwardDiff` — both for the solver's Jacobians and for
sensitivities of the optimal plan with respect to model or cost parameters.
"""
module VisualPredictiveControl

using LinearAlgebra
using Printf
using Random
using StaticArrays
using Statistics
import ForwardDiff

include("quaternion.jl")
include("dynamics.jl")
include("camera.jl")
include("problem.jl")
include("solver.jl")
include("verify.jl")
include("filter.jl")
include("observer.jl")
include("closedloop.jl")
include("sensitivity.jl")
include("extensions.jl")
include("precompile.jl")

# quaternions & state
export quat_mul, quat_to_rotmat, quat_from_axis_angle, quat_from_yaw,
       quad_state
# dynamics
export QuadrotorParams, allocation_matrix, rotor_thrusts, hover_rotor_thrust, hover_input,
       dynamics, rk4
# camera
export PinholeCamera, camera_point, project, to_pixels, to_normalized, field_of_view
# problem & solver
export VPCWeights, VPCProblem, residuals!, stage_residual, step_model, cost, rollout, controls, num_residuals,
       target_position, remake, SolverOptions, VPCSolver, solve!, warm_start!, plan_controls, first_control,
       set_problem!
# safety
export SafetyReport, verify_trajectory
# telemetry hygiene
export HampelFilter, update!, reset_filter!, DisturbanceObserver, reset_observer!
# closed loop
export VPCController, control!, simulate, tracking_metrics
# differentiable MPC
export solution_sensitivity, parameter_gradient
# extensions
export trajectory_scene, clean_telemetry_log

end
