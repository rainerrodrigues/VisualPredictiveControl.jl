# Compile the common path (problem setup, solve, verification, closed loop
# with filter and observer) at precompile time instead of on first use.
using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    quad = QuadrotorParams()
    cam = PinholeCamera()
    x0 = quad_state(SVector(0.0, 0.0, 1.0))
    @compile_workload begin
        prob = VPCProblem(quad, cam; target=SVector(6.0, 0.0, 1.0), goal=SVector(1.0, 1.0, 1.2), horizon=10)
        ctrl = VPCController(prob; options=SolverOptions(max_iters=3))
        control!(ctrl, x0)
        simulate(ctrl, x0; duration=0.2, filter=HampelFilter(9; min_scale=0.02), observer=DisturbanceObserver())
        cost(ctrl.solver.U, prob, x0)
    end
end
