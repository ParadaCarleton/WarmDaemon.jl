# The CUDA probe on a GPU box, in the daemon's stacked environments: CUDACore from the tree's, WarmDaemon from its own.
# Run from the repository root in a job granted a GPU:
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/cuda -e 'using Pkg; Pkg.instantiate()'
# JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=test/cuda -t2 test/cuda/runtests.jl
using Test
using CUDACore: CUDACore, @cuda, CuArray, functional
using WarmDaemon: WarmDaemon as W

functional() || error("CUDA is not functional here; run this file in a job granted a GPU")

"""Fill the device array `out` with `number`."""
function fill_all!(out::AbstractVector{Scalar}, number::Scalar)::Nothing where {Scalar <: Real}
    out[CUDACore.threadIdx().x] = number
    return nothing
end

@testset "the CUDA probe makes no context" begin
    @test Base.get_extension(W, :WarmDaemonCUDAExt).context_problem() === nothing
    @test !any(device -> CUDACore.isactive(CUDACore.CuPrimaryContext(device)), CUDACore.devices())
end

@testset "an item's kernel is listed, then compiled ahead of the launch" begin
    number = 1.0f0
    out = CuArray(fill(zero(number), 4))
    """Launch the fill kernel on every element of `out`."""
    launch(number::Real)::Nothing = (@cuda threads = length(out) fill_all!(out, number); nothing)
    Base.ScopedValues.with(() -> launch(number), W.Kernels.ITEM => "fills")
    @test only(W.Kernels.USES).seconds > 0
    W.Kernels.record!(Set(["fills"]))
    @test Array(out) == fill(number, length(out))
    kernel = only(W.Kernels.LISTED["fills"])
    @test occursin("fill_all!", kernel.callee)
    # This process holds the kernel, so there is nothing to compile.
    @test W.Kernels.finish!(W.Kernels.compile_ahead(["fills"])) == 0
    # A changed method drops the compiled kernel. The launch then compiles nothing itself.
    @eval function fill_all!(out::AbstractVector{Scalar}, number::Scalar)::Nothing where {Scalar <: Real}
        out[CUDACore.threadIdx().x] = 2 * number
        return nothing
    end
    @test W.Kernels.finish!(Base.invokelatest(W.Kernels.compile_ahead, ["fills"])) == 1
    compiled = CUDACore.compile_stats.compile_count[]
    Base.invokelatest(launch, number)
    @test Array(out) == fill(2 * number, length(out))
    @test CUDACore.compile_stats.compile_count[] == compiled
end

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
    @test sum(CuArray(Float32[1, 2, 3])) == 6
    @test extension.context_problem() === nothing
    @test W.device_problem(W.DEVICE_PROBES) === nothing
    # A real fault last: the context stays broken for the rest of the process.
    @cuda store_out_of_bounds()
    problem = extension.context_problem()
    @test startswith(problem, "CUDA device 0 failed a synchronization, so its context is broken:\n")
    @test occursin("ILLEGAL_ADDRESS", problem)
    # The driver log in each reason carries its own timestamps, so compare only the head.
    @test startswith(W.device_problem(W.DEVICE_PROBES), "CUDA device 0 failed a synchronization")
end
