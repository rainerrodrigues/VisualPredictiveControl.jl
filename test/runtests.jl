using VisualPredictiveControl
using VisualPredictiveControl: position, velocity, attitude, body_rates, num_variables
using StaticArrays, LinearAlgebra, Random, Test
import ForwardDiff

const quad = QuadrotorParams()
const cam = PinholeCamera()
const x_hover = quad_state(SVector(0.0, 0.0, 1.0))

@testset "VisualPredictiveControl" begin

@testset "quaternions & dynamics" begin
    q = quat_from_axis_angle(SVector(0.3, -1.0, 0.5), 0.8)
    R = quat_to_rotmat(q)
    @test R' * R ≈ I atol = 1e-12
    @test det(R) ≈ 1
    @test quat_to_rotmat(quat_mul(q, q)) ≈ R * R
    @test quat_to_rotmat(quat_from_yaw(π / 2)) * SVector(1, 0, 0) ≈ SVector(0, 1, 0) atol = 1e-12

    @test norm(dynamics(x_hover, hover_input(quad), quad)) < 1e-12
    xd = dynamics(x_hover, SVector(0.0, 0, 0, 0), quad)
    @test xd[6] ≈ -quad.gravity

    A = allocation_matrix(quad)
    @test rank(A) == 4
    u = SVector(8.0, 0.05, -0.02, 0.01)
    @test A * rotor_thrusts(u, quad) ≈ u
    @test rotor_thrusts(hover_input(quad), quad) ≈ fill(hover_rotor_thrust(quad), 4)
    # positive roll torque from the left rotors, positive pitch torque lifts the rear
    x1 = rk4(x_hover, hover_input(quad) + SVector(0, 0.01, 0, 0), quad, 0.1)
    @test body_rates(x1)[1] > 0

    x = quad_state(SVector(0.0, 0, 1), SVector(1.0, 0, 0), q, SVector(1.0, -2.0, 3.0))
    for _ in 1:100
        x = rk4(x, SVector(7.0, 0.01, 0.0, -0.01), quad, 0.01)
    end
    @test norm(attitude(x)) ≈ 1
    step(x) = rk4(x, hover_input(quad), quad, 0.01)
    step(x)
    @test (@allocated step(x)) == 0
    @test_throws ArgumentError QuadrotorParams(rotor_max=1.0)
end

@testset "camera projection" begin
    s, sd, z = project(x_hover, SVector(5.0, 0.0, 1.02), cam)   # straight ahead of the camera
    @test norm(s) < 1e-12 && norm(sd) < 1e-12
    @test z ≈ 5.0 - cam.p_BC[1]
    s, _, _ = project(x_hover, SVector(5.0, 1.0, 1.02), cam)    # left in world → left in image (u < cx)
    @test s[1] < 0 && to_pixels(cam, s)[1] < cam.cx
    s, _, _ = project(x_hover, SVector(5.0, 0.0, 2.0), cam)     # up in world → up in image (v < cy)
    @test s[2] < 0
    @test to_normalized(cam, to_pixels(cam, SVector(0.1, -0.2))) ≈ SVector(0.1, -0.2)
    tilted = PinholeCamera(tilt=deg2rad(20), p_BC=(0.0, 0.0, 0.0))
    s, _, _ = project(x_hover, SVector(5.0, 0.0, 1.0 + 5tan(deg2rad(20))), tilted)
    @test norm(s) < 1e-12
    @test all(field_of_view(cam) .≈ (2atan(1.0), 2atan(0.75)))

    # analytic image velocity matches finite differences along the dynamics
    x = quad_state(SVector(0.0, 0, 1), SVector(0.5, -0.3, 0.2), quat_from_axis_angle(SVector(0.2, 1, 0.3), 0.3),
                   SVector(0.4, -0.2, 0.7))
    pf = SVector(5.0, 1.0, 1.5)
    s, sd, _ = project(x, pf, cam)
    h = 1e-6
    sp, _, _ = project(rk4(x, hover_input(quad), quad, h), pf, cam)
    sm, _, _ = project(rk4(x, hover_input(quad), quad, -h), pf, cam)
    @test sd ≈ (sp - sm) / 2h rtol = 1e-6
end

prob0 = VPCProblem(quad, cam; target=SVector(6.0, 0.0, 1.0), goal=SVector(2.0, 3.0, 1.5), horizon=12)

@testset "differentiable objective" begin
    U = hover_rotor_thrust(quad) .+ 0.2 .* sin.(1:num_variables(prob0))
    f(U) = residuals!(similar(U, num_residuals(prob0)), U, prob0, x_hover)
    J = ForwardDiff.jacobian(f, U)
    h = 1e-6
    Jfd = reduce(hcat, [(f(U + h * e) - f(U - h * e)) / 2h for e in eachcol(Matrix(1.0I, length(U), length(U)))])
    @test J ≈ Jfd rtol = 1e-5 atol = 1e-6
    @test cost(U, prob0, x_hover) ≈ sum(abs2, f(U)) / 2
    # gradient through the camera mounting (perception parameter)
    g = ForwardDiff.derivative(t -> cost(U, remake(prob0; cam=PinholeCamera(tilt=t)), x_hover), 0.1)
    gfd = (cost(U, remake(prob0; cam=PinholeCamera(tilt=0.1 + h)), x_hover) -
           cost(U, remake(prob0; cam=PinholeCamera(tilt=0.1 - h)), x_hover)) / 2h
    @test g ≈ gfd rtol = 1e-5
end

@testset "solver" begin
    # already at the goal with the target centred: hover is optimal
    p = VPCProblem(quad, cam; target=SVector(5.0, 0.0, 1.02), goal=position(x_hover))
    s = VPCSolver(p)
    res = solve!(s, x_hover)
    @test res.cost < 1e-10
    @test s.U ≈ fill(hover_rotor_thrust(quad), length(s.U)) atol = 1e-6

    s = VPCSolver(prob0; options=SolverOptions(max_iters=50))
    c0 = cost(s.U, prob0, x_hover)
    res = solve!(s, x_hover)
    @test res.cost < 0.8c0
    @test all(quad.rotor_min .<= s.U .<= quad.rotor_max)
    @test verify_trajectory(prob0, x_hover, s.U).safe

    # receding-horizon shift and problem swap
    U = copy(s.U)
    warm_start!(s)
    @test s.U[1:end-4] == U[5:end]
    set_problem!(s, remake(prob0; goal=SVector(0.0, 0.0, 2.0)))
    @test VisualPredictiveControl.problem(s).goal == SVector(0.0, 0.0, 2.0)
    @test_throws ArgumentError set_problem!(s, remake(prob0; horizon=5))
end

@testset "safety verification" begin
    p = VPCProblem(quad, cam; target=SVector(5.0, 0.0, 1.02), goal=position(x_hover), horizon=20)
    hover = fill(hover_input(quad), p.horizon)
    r = verify_trajectory(p, x_hover, hover)
    @test r.safe && r.first_violation == 0
    @test r.min_margin_px ≈ 240 atol = 1
    show(IOBuffer(), MIME"text/plain"(), r)

    over = copy(hover); over[3] = SVector(4quad.rotor_max + 1, 0, 0, 0)
    r = verify_trajectory(p, x_hover, over)
    @test !r.safe && !r.rotor_ok && r.first_violation == 3

    spin = fill(hover_input(quad) + SVector(0, 0, 0, 0.05), p.horizon)     # yaw away from the target
    r = verify_trajectory(p, x_hover, spin)
    @test !r.fov_ok && r.first_violation > 1 && r.min_margin_px < p.fov_margin_px

    behind = remake(p; target=SVector(-5.0, 0.0, 1.0))
    @test !verify_trajectory(behind, x_hover, hover).depth_ok
end

@testset "Hampel filter" begin
    f = HampelFilter(2; min_scale=0.01)
    rng = MersenneTwister(1)
    clean = [SVector(sin(0.1k), 0.0) + 0.01 .* randn(rng, SVector{2}) for k in 1:200]
    outs = [update!(f, c) for c in clean]
    @test f.rejected ≤ 10                                     # few false alarms on clean data
    @test maximum(norm.(outs .- clean)) < 0.06                # and those are replaced by close values
    reset_filter!(f)
    noisy = copy(clean); noisy[20] = noisy[20] + SVector(5.0, 0.0); noisy[30] = SVector(NaN, noisy[30][2])
    outs = [update!(f, c) for c in noisy]
    @test abs(outs[20][1] - clean[20][1]) < 0.3
    @test isfinite(outs[30][1])
    @test f.rejected ≥ 2
    @test_throws DimensionMismatch update!(f, [1.0])
    # a burst longer than max_consecutive is accepted as a real step change
    g = HampelFilter(1; min_scale=0.01)
    ys = [update!(g, [k < 20 ? 0.0 : 1.0])[1] for k in 1:30]
    @test ys[20:21] == [0.0, 0.0] && all(==(1.0), ys[22:end])
end

@testset "closed loop & perception–action trade-off" begin
    x0 = quad_state(SVector(0.0, 0.0, 1.0))
    run(w) = (p = remake(prob0; horizon=20, weights=w); log = simulate(VPCController(p), x0; duration=5.0);
              (log, tracking_metrics(p, log)))
    _, blind = run(VPCWeights(vis=1e-6, blur=1e-6))
    _, aware = run(VPCWeights(vis=10.0, blur=1e-6))
    log, smooth = run(VPCWeights(vis=10.0, blur=2.0))
    for m in (blind, aware, smooth)
        @test m.final_goal_error < 0.1
        @test m.min_margin_px > prob0.fov_margin_px
        @test m.safe_fraction == 1
    end
    @test aware.mean_pixel_error < 0.5blind.mean_pixel_error      # perception term centres the target
    @test smooth.peak_pixel_speed < 0.7aware.peak_pixel_speed     # blur term slows the image motion
    @test length(log.t) == 100 && length(log.X) == 101

    # noisy, spiky state estimate cleaned by the streaming filter, plus a wind gust
    p = remake(prob0; horizon=20)
    wind = (t, x) -> t < 2 ? SVector(0.0, 0.0, 0.0) : SVector(-1.0, 0.5, 0.0)
    kw = (; duration=5.0, σ_p=0.005, σ_v=0.01, σ_ω=0.01, outlier_prob=0.03, outlier_scale=1.5, disturbance=wind)
    raw = tracking_metrics(p, simulate(VPCController(p), x0; kw..., rng=MersenneTwister(7)))
    flog = simulate(VPCController(p), x0; kw..., rng=MersenneTwister(7), filter=HampelFilter(9; min_scale=0.02))
    filt = tracking_metrics(p, flog)
    @test flog.rejected > 10
    @test raw.final_goal_error > 1                    # spikes destabilise the unfiltered loop …
    @test filt.final_goal_error < 0.5                 # … the filtered one holds (offset from steady wind)
    @test filt.safe_fraction == 1
    @test filt.min_margin_px > p.fov_margin_px
end

@testset "differentiable MPC sensitivities" begin
    x0 = quad_state(SVector(0.0, 0.0, 1.0))
    build(θ) = VPCProblem(quad, PinholeCamera(tilt=θ[2]); target=SVector(4.0, 0.0, 1.2),
                          goal=SVector(0.5, θ[1], 1.0), horizon=8, weights=VPCWeights(act=1.0))
    tight = SolverOptions(max_iters=300, tol=1e-11, rtol=0.0)
    solveθ(θ) = (s = VPCSolver(build(θ); options=tight); solve!(s, x0); copy(s.U))
    θ = [0.3, 0.1]
    U = solveθ(θ)
    @test all(quad.rotor_min + 1e-3 .< U .< quad.rotor_max - 1e-3)   # interior: IFT applies everywhere
    S = solution_sensitivity(build, θ, x0, U)
    h = 1e-4
    for j in 1:2
        e = zeros(2); e[j] = h
        Sfd = (solveθ(θ + e) - solveθ(θ - e)) / 2h
        @test S[:, j] ≈ Sfd rtol = 2e-3 atol = 1e-5
    end
    g = parameter_gradient(build, θ, x0, U)
    gfd = [(cost(U, build(θ + h * e), x0) - cost(U, build(θ - h * e), x0)) / 2h for e in ([1.0, 0], [0, 1.0])]
    @test g ≈ gfd rtol = 1e-5
end

@testset "SpatialRender extension" begin
    import SpatialRender
    p = remake(prob0; horizon=10)
    log = simulate(VPCController(p), x_hover; duration=1.0)
    scene = trajectory_scene(p, log.X; plan=rollout(p, log.X[end], fill(hover_input(quad), 10)), frustum_every=5)
    @test scene isa SpatialRender.Scene
    names = [l.name for l in SpatialRender.layers(scene)]
    @test names == ["trajectory", "plan", "frustums", "target", "goal"]
end

@testset "KaosCleaner extension" begin
    import KaosCleaner
    mktempdir() do dir
        path = joinpath(dir, "log.csv")
        open(path, "w") do io
            println(io, "t,u_px,v_px")
            for k in 1:60
                u = 320 + 20sin(0.1k) + (k == 30 ? 400 : 0)
                println(io, 0.01k, ",", u, ",", 240 + 10cos(0.1k))
            end
        end
        df = clean_telemetry_log(path; columns=["u_px", "v_px"], time_column="t", epoch_unit="s")
        @test abs(df[30, "u_px"] - (320 + 20sin(3.0))) < 5
        @test df[10, "v_px"] ≈ 240 + 10cos(1.0)
    end
end

@testset "Aqua" begin
    import Aqua
    Aqua.test_all(VisualPredictiveControl)
end

end
