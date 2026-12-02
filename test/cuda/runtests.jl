# The CUDA probe on a GPU box, in the daemon's stacked environments: CUDACore from the tree's, WarmDaemon from its own.
# Run from the repository root in a job granted a GPU:
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/cuda -e 'using Pkg; Pkg.instantiate()'
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/cuda -t2 test/cuda/runtests.jl
using Test
using CUDACore: CUDACore, @cuda, CuArray, functional
using WarmDaemon: WarmDaemon as W

functional() || error("CUDA is not functional here; run this file in a job granted a GPU")

"""Store through a device pointer no allocation holds: an illegal address, which leaves a sticky error in the context."""
function store_out_of_bounds()::Nothing
    pointer = reinterpret(Core.LLVMPtr{Float32, 1}, UInt(16))
    unsafe_store!(pointer, 1.0f0)
    return nothing
end

@testset "the CUDA probe passes a healthy context and restarts a broken one" begin
    extension = Base.get_extension(W, :WarmDaemonCUDAExt)
    @test !isnothing(extension)
    @test W.DEVICE_PROBES == Function[extension.context_problem]
    # No run has made a context yet, and the probe makes none.
    @test extension.context_problem() === nothing
    @test !any(device -> CUDACore.isactive(CUDACore.CuPrimaryContext(device)), CUDACore.devices())
    @test sum(CuArray(Float32[1, 2, 3])) == 6
    @test extension.context_problem() === nothing
    @test W.restart_reason(mktempdir(), W.DEVICE_PROBES) |> startswith("Revise tracks no package file")
    # A real fault last: the context stays broken for the rest of the process.
    @cuda store_out_of_bounds()
    problem = extension.context_problem()
    @test startswith(problem, "CUDA device 0 failed a synchronization, so its context is broken:\n")
    @test occursin("ILLEGAL_ADDRESS", problem)
    # The driver log in each reason carries its own timestamps, so compare only the head.
    @test startswith(W.restart_reason(mktempdir(), W.DEVICE_PROBES), "CUDA device 0 failed a synchronization")
end
