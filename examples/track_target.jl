# Perception vs. action: fly to a waypoint while keeping a target in view.
#
#   julia --project=examples examples/track_target.jl      (after `Pkg.develop(path=".")` there)
#   julia --project=. examples/track_target.jl
#
# The quadrotor starts hovering at (0, 0, 1) looking along +x at a target at
# (6, 0, 1) and has to reach (2, 3, 1.5). Translating needs roll and pitch,
# which swing the rigidly mounted camera; the perception weight decides how
# hard the controller works (mostly through yaw) to keep the target centred,
# the blur weight how fast the target may move across the image.

using VisualPredictiveControl
using StaticArrays, Printf, Random

quad = QuadrotorParams()                       # 0.75 kg, thrust-to-weight 2.5
cam = PinholeCamera(fx=320, fy=320, cx=320, cy=240, width=640, height=480)
base = VPCProblem(quad, cam; target=SVector(6.0, 0.0, 1.0), goal=SVector(2.0, 3.0, 1.5),
                  dt=0.05, horizon=20, fov_margin_px=20, barrier_px=60)
x0 = quad_state(SVector(0.0, 0.0, 1.0))

println("Perception–action trade-off (5 s flights, MPC at 20 Hz, horizon 1 s)\n")
@printf("%8s %8s | %10s %10s %10s %10s %9s %8s\n", "w_vis", "w_blur", "mean err", "max err", "peak ṡ", "rms ṡ",
        "goal err", "solve")
@printf("%8s %8s | %10s %10s %10s %10s %9s %8s\n", "", "", "[px]", "[px]", "[px/s]", "[px/s]", "[m]", "[ms]")
for (wv, wb) in ((1e-6, 1e-6), (1.0, 1e-6), (10.0, 1e-6), (10.0, 0.5), (10.0, 2.0), (50.0, 2.0))
    prob = remake(base; weights=VPCWeights(vis=wv, blur=wb))
    log = simulate(VPCController(prob), x0; duration=5.0)
    m = tracking_metrics(prob, log)
    @printf("%8.2g %8.2g | %10.1f %10.1f %10.0f %10.0f %9.3f %8.2f\n", wv, wb, m.mean_pixel_error,
            m.max_pixel_error, m.peak_pixel_speed, m.rms_pixel_speed, m.final_goal_error, 1e3m.mean_solve_time)
end

# Telemetry hygiene: noisy state estimate with outlier spikes and a wind gust.
println("\nSpiky state estimate (3 % outliers per channel) + wind gust after 2 s")
wind = (t, x) -> t < 2 ? SVector(0.0, 0.0, 0.0) : SVector(-1.0, 0.5, 0.0)
noise = (; duration=5.0, σ_p=0.005, σ_v=0.01, σ_ω=0.01, outlier_prob=0.03, outlier_scale=1.5, disturbance=wind)
for (name, filt) in (("raw", nothing), ("Hampel-gated", :hampel))
    errs = Float64[]; safe = Float64[]
    for seed in 1:8
        f = filt === nothing ? nothing : HampelFilter(9; min_scale=0.02)
        log = simulate(VPCController(base), x0; noise..., filter=f, rng=MersenneTwister(seed))
        m = tracking_metrics(base, log)
        push!(errs, m.final_goal_error); push!(safe, m.safe_fraction)
    end
    @printf("  %-13s goal error per seed [m]: %s   verified-safe ticks: %.0f %%\n", name,
            join((@sprintf("%.2f", e) for e in errs), " "), 100sum(safe) / length(safe))
end

# Offset-free tracking: estimate the wind and feed it into the model.
println("\nSteady wind (−1.0, 0.5, 0) m/s² after 2 s, 6 s flight")
for (name, obs) in (("no observer", nothing), ("observer", DisturbanceObserver()))
    log = simulate(VPCController(base), x0; duration=6.0, disturbance=wind, observer=obs)
    m = tracking_metrics(base, log)
    @printf("  %-12s goal error %.3f m   wind estimate %s\n", name, m.final_goal_error,
            string(round.(log.disturbance_estimate[end]; digits=2)))
end

# A target crossing the view at 1 m/s while the vehicle holds its position.
println("\nMoving target (1 m/s across the view), vehicle holding position")
moving = VPCProblem(quad, cam; target=SVector(6.0, -2.0, 1.0), target_velocity=SVector(0.0, 1.0, 0.0),
                    goal=SVector(0.0, 0.0, 1.0), horizon=20)
for (name, w) in (("no perception terms", VPCWeights(vis=1e-6, blur=1e-6)), ("VPC", VPCWeights()))
    prob = remake(moving; weights=w)
    m = tracking_metrics(prob, simulate(VPCController(prob), x0; duration=4.0))
    @printf("  %-20s mean error %5.1f px   max error %5.1f px\n", name, m.mean_pixel_error, m.max_pixel_error)
end

# Safety check of one plan
ctrl = VPCController(base)
u, info = control!(ctrl, x0)
println("\nFirst plan from hover:")
show(stdout, MIME"text/plain"(), info.report)
println()
