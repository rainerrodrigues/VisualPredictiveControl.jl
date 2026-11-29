# VisualPredictiveControl.jl

Perception-aware model predictive control for quadrotors, closed directly in
the image plane. The controller flies to a waypoint while keeping a target
near the principal point of an onboard camera. The image-plane velocity
penalty keeps the target from smearing across the image (motion blur).

Detector → estimator → controller pipelines ignore how the vehicle's own
motion degrades perception: a quadrotor translates by tilting, and tilting
swings a rigidly mounted camera away from the target. VPC puts the image-plane
projection inside the receding-horizon cost, in the spirit of PAMPC (Falanga
et al., IROS 2018). Instead of ACADO code generation, everything here is plain
generic Julia: 6-DoF dynamics, camera model and cost are allocation-free
`StaticArrays` functions, and forward-mode AD gives both the solver's stage
Jacobians and sensitivities of the optimal plan with respect to any model or
cost parameter (differentiable MPC).

## Installation

```julia
using Pkg
Pkg.add("VisualPredictiveControl")
```

Julia 1.10 or newer.

## What's inside

| Piece | API |
|---|---|
| 13-state quadrotor (`p, v, q, ω`), X-frame rotor allocation, RK4 | `QuadrotorParams`, `dynamics`, `rk4`, `allocation_matrix` |
| Pinhole camera with body extrinsics; analytic image velocity `ṡ` | `PinholeCamera`, `project`, `camera_point` |
| Coupled perception–action least-squares objective, static or moving target | `VPCWeights`, `VPCProblem`, `stage_residual`, `cost` |
| Structured Gauss–Newton/Levenberg–Marquardt: per-stage AD linearisation + Riccati recursion, O(H), allocation-free; rotor thrusts as decision variables, so rotor saturation is a hard box constraint | `VPCSolver`, `solve!`, `SolverOptions` |
| Receding-horizon controller and closed-loop simulator (model mismatch, wind, noisy/spiky estimates, moving target) | `VPCController`, `control!`, `simulate`, `tracking_metrics` |
| Hard-invariant check of any predicted trajectory | `verify_trajectory` → `SafetyReport` |
| Streaming outlier gating of telemetry before each tick | `HampelFilter`, `update!` |
| Wind / model-error estimation for offset-free tracking | `DisturbanceObserver` |
| Implicit-function sensitivities `∂U*/∂θ` and `∇θ J` | `solution_sensitivity`, `parameter_gradient` |
| SpatialRender scene: trajectory, plan, frustums, target | `trajectory_scene` (extension) |
| KaosCleaner offline log cleaning | `clean_telemetry_log` (extension) |

### Cost

Over a horizon of `H` steps, with `s` the target's normalised image
coordinates:

```
J = Σ_k  w_vis‖s_k − s_ref‖² + w_blur‖ṡ_k‖² + w_act‖(f_k − f_hover)/f_hover‖²
       + w_pos‖p_k − p_goal‖² + w_vel‖v_k‖² + w_rate‖ω_k‖²
       + B_FOV(s_k) + B_depth(z_k)
```

`ṡ` is the exact derivative of the projection along the dynamics
(`ṗ_B = −ω × p_B + R_BWᵀ (v_target − v)`), not a finite difference. `B_FOV`
is a steep one-sided quadratic that starts `barrier_px` pixels inside the hard
margin. A target with `target_velocity` is predicted to move linearly over the
horizon. The model can include an external acceleration `ext_accel` (wind),
typically from a `DisturbanceObserver`.

The barrier is soft, so it cannot *guarantee* the target stays in view.
`verify_trajectory` is the guarantee: it rolls out a plan, from this
controller or any other, and checks that the rotor thrusts (recovered through
the inverse allocation) are within saturation, that the target is at least
`fov_margin_px` inside the image and in front of the camera at every step, and
that everything is finite. `control!` returns this report with each plan.

## Quick start

```julia
using VisualPredictiveControl, StaticArrays

quad = QuadrotorParams()                               # 0.75 kg, T/W 2.5
cam  = PinholeCamera(fx=320, fy=320, cx=320, cy=240, width=640, height=480)
prob = VPCProblem(quad, cam; target=SVector(6.0, 0, 1), goal=SVector(2.0, 3, 1.5),
                  weights=VPCWeights(vis=10, blur=2), dt=0.05, horizon=20)

ctrl = VPCController(prob)
u, info = control!(ctrl, quad_state(SVector(0.0, 0, 1)))   # u = [thrust, τx, τy, τz]
info.report                                                # SafetyReport of the plan

log = simulate(ctrl, quad_state(SVector(0.0, 0, 1)); duration=5.0)
tracking_metrics(prob, log)
```

## Solver and performance

The objective is `½ Σ_k ‖ρ_k(x_k, f_k)‖²`. Each iteration linearises every
stage with small static forward-mode Jacobians (dynamics step `∂x_k/∂(x, f)`
and residual `∂ρ_k/∂x`) and computes the Gauss–Newton step with a backward
Riccati recursion. That is the same step as factorising the condensed `JᵀJ`
(the tests check this to 1e-8), but it costs O(H) instead of O(H³) and needs
no heap memory. A rejected Levenberg–Marquardt step only repeats the cheap
backward pass. The gradient for the convergence test comes from the same
pass. `SolverOptions(time_budget=…)` bounds the latency per call, and
`max_iters=1` gives a real-time-iteration scheme.

`benchmark/bench.jl` (one machine, Julia 1.13):

| horizon H | decision vars | solver iteration | closed-loop tick (mean / max) | allocations per `solve!` |
|---:|---:|---:|---:|---:|
| 10 | 40 | 118 µs | 0.38 / 1.6 ms | 0 bytes |
| 20 | 80 | 300 µs | 0.6 / 3.3 ms | 0 bytes |
| 40 | 160 | 480 µs | 1.0 / 6.7 ms | 0 bytes |

Compared with the first release's dense-Jacobian solver at H = 20: 4× faster
per closed-loop tick and 13× less worst-case latency (no garbage-collection
pauses), with memory per tick down from 1.4 MB to 656 bytes (the safety
report). At H = 40 the speed-up is 7.5×. A precompile workload brings time to
first `control!` from 14 s to 0.1 s.

## The perception–action trade-off

`examples/track_target.jl` flies the scenario above for 5 s. The MPC runs at
20 Hz with a 1 s horizon (80 decision variables, 440 residuals). Results:

| w_vis | w_blur | mean err [px] | max err [px] | peak ṡ [px/s] | goal err [m] | solve [ms] |
|---:|---:|---:|---:|---:|---:|---:|
| ≈0 | ≈0 | 148.1 | 199.9 | 2314 | 0.000 | 0.78 |
| 10 | ≈0 | 39.4 | 196.0 | 2205 | 0.036 | 0.59 |
| 10 | 0.5 | 37.4 | 133.0 | 1146 | 0.037 | 0.46 |
| 10 | 2 | 37.0 | 91.4 | 756 | 0.036 | 0.48 |
| 50 | 2 | 30.4 | 88.3 | 738 | 0.124 | 0.66 |

The perception weight mostly buys centring through yaw (3.8× lower mean
error). The blur weight cuts peak image speed 2.9×. Pushing perception
further starts to cost waypoint accuracy. In every run the target stayed
inside the FOV margin and every plan verified safe.

### Telemetry hygiene

`simulate` can corrupt the state estimate with Gaussian noise plus outlier
spikes. A `HampelFilter` passed as `filter` gates each measurement against the
model's one-step prediction from the last cleaned estimate and the applied
input (innovation gating). Outliers are replaced by the prediction. A burst
longer than `max_consecutive` is accepted as a real change, so the filter
cannot lock onto a stale state. With 3 % spikes per channel and a wind gust,
over 8 seeds (Julia 1.13; other versions draw different random streams):

```
raw           goal error per seed [m]: 0.38 0.29 0.28 0.42 0.34 0.34 31.26 2.14   verified-safe ticks: 94 %
Hampel-gated  goal error per seed [m]: 0.36 0.36 0.36 0.36 0.36 0.37 0.36 0.36   verified-safe ticks: 100 %
```

The remaining 0.36 m is the steady-state offset from the constant wind, which
the disturbance observer removes.

### Wind and model error

A `DisturbanceObserver` passed to `simulate` integrates the gap between
measured and predicted velocity into an estimate of the external
acceleration. That estimate goes into the model as `ext_accel` every tick:

```
no observer  goal error 0.363 m   wind estimate [0.0, 0.0, 0.0]
observer     goal error 0.003 m   wind estimate [-1.0, 0.5, 0.0]
```

The observer also absorbs model error. With an unmodelled 20 % heavier plant,
the 6 s goal error drops from 0.12 m to 0.04 m. Together with the Hampel
filter it holds the goal to under 5 cm under noise, spikes and wind (tested on
several seeds).

### Moving targets

With `target_velocity` set, the target's motion enters both the predicted
image position and its image velocity. For a target crossing the view at
1 m/s while the vehicle holds position, the mean image error is 8.8 px with
the perception terms and 54.1 px without them.

## Differentiable MPC

`build(θ)` maps parameters to a problem. Problem fields may hold
`ForwardDiff.Dual`s, so anything can be a parameter: camera tilt, weights,
mass, goal.

```julia
build(θ) = VPCProblem(quad, PinholeCamera(tilt=θ[2]); target=SVector(4.0, 0, 1.2),
                      goal=SVector(0.5, θ[1], 1.0), horizon=8)
s = VPCSolver(build(θ); options=SolverOptions(max_iters=300, tol=1e-11, rtol=0))
solve!(s, x0)
S = solution_sensitivity(build, θ, x0, s.U)    # ∂U*/∂θ, 32 × 2
```

`solution_sensitivity` differentiates the stationarity condition
`∇_U J(U*, θ) = 0` implicitly on the free (unsaturated) set. The tests check
it against finite differences of re-solved problems. For a downstream loss
`L(U*)`, `dL/dθ = S' ∇L`.

## Extensions

* **SpatialRender.jl**: `trajectory_scene(prob, log.X; plan, frustum_every)`
  builds a `SpatialRender.Scene` (trajectory, predicted plan, camera frustums,
  target, goal) for `open_viewer` or `render_offscreen`. SpatialRender is an
  OpenGL renderer, so it is used for visualisation. The differentiable
  projection lives in this package, where it is generic over number types.
* **KaosCleaner.jl**: `clean_telemetry_log(path; columns, time_column, …)`
  cleans recorded flight logs (Hampel/MAD/IQR outliers, imputation,
  resampling) before offline tuning. KaosCleaner's filter is centred, so it is
  non-causal. For the live loop use `HampelFilter`.

## Conventions

World frame z-up, gravity −z. Body frame x forward, y left, z up; thrust along
body +z. Quaternions are `[w, x, y, z]` with `R_WB`. The camera optical frame
follows OpenCV (z along the optical axis, x right, y down). The default
camera looks forward, mounted at `p_BC = (0.08, 0, 0.02)` m. Rotor order:
front-right, rear-left, front-left, rear-right.

## Limitations

* Target position and velocity are assumed known (from an external
  estimator), and its motion is predicted at constant velocity.
* Single target point, no occlusion modelling (cf. PA-MPPI).
* Without a model prediction, `HampelFilter` extrapolates a line through the
  last few accepted samples. On signals whose curvature per sample is as large
  as the noise it raises false alarms on about 1 % of samples, replacing them
  with values up to ~15σ off. Pass a model prediction where you have one.
* Soft FOV barrier. Hard satisfaction is checked by `verify_trajectory`, not
  enforced by the solver.

## References

1. D. Falanga, P. Foehn, P. Lu, D. Scaramuzza. *PAMPC: Perception-Aware Model Predictive Control for Quadrotors.* IROS 2018. arXiv:1804.04811
2. *PA-MPPI: Perception-Aware Model Predictive Path Integral Control.* 2025. arXiv:2509.14978
3. *An End-to-End Self-Supervised Learning with Differentiable MPC for UAVs.* 2025. arXiv:2504.13088
4. B. Amos, I. Jimenez, J. Sacks, B. Boots, J. Z. Kolter. *Differentiable MPC for End-to-end Planning and Control.* NeurIPS 2018.
