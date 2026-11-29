# Solver and closed-loop performance benchmark.
#   julia --project benchmark/bench.jl
using VisualPredictiveControl, StaticArrays, Printf, Statistics
const VPC = VisualPredictiveControl

quad = QuadrotorParams(); cam = PinholeCamera()
x0 = quad_state(SVector(0.0, 0.0, 1.0))

function bench(H)
    prob = VPCProblem(quad, cam; target=SVector(6.0, 0, 1), goal=SVector(2.0, 3, 1.5), horizon=H)
    s = VPCSolver(prob; options=SolverOptions(max_iters=1))
    solve!(s, x0)                                         # compile
    U0 = copy(s.U)
    # one LM iteration (Jacobian + factorisation + line search), from the same start
    t = Float64[]; a = 0
    for _ in 1:200
        copyto!(s.U, U0); s.λ = 1e-3
        a = @allocated solve!(s, x0)
        push!(t, @elapsed (copyto!(s.U, U0); solve!(s, x0)))
    end
    # closed loop: per-tick time and allocations
    ctrl = VPCController(prob)
    log = simulate(ctrl, x0; duration=5.0)
    ctrl = VPCController(prob); control!(ctrl, x0)
    ta = @allocated control!(ctrl, log.X[10])
    @printf("H=%3d  n=%3d | LM iteration: median %7.1f µs, %8d bytes | closed loop: mean %6.2f ms/tick, max %6.2f ms, %8d bytes/tick, %.1f iters\n",
            H, 4H, 1e6median(t), a, 1e3mean(log.solve_time[2:end]), 1e3maximum(log.solve_time[2:end]), ta, mean(log.iterations))
end

for H in (10, 20, 40)
    bench(H)
end
