module UsageTests

using Base.StackTraces: StackFrame
using Profile: Profile
using Test
using WarmDaemon: WarmDaemon as W

const U = W.Usage
const TREE = "/box/tree"

"""A stack frame of `name` in `file`."""
frame(name::Symbol, file::AbstractString; from_c::Bool = false)::StackFrame = StackFrame(name, Symbol(file), 1, nothing, from_c, false, 0)

@testset "a thread's stack gives its state and the file of its work" begin
    own, package = frame(:solve, "$TREE/src/solve.jl"), frame(:mul!, "/depot/LinearAlgebra/src/matmul.jl")
    scheduler, stopped = frame(:multiq_deletemin, "./partr.jl"), frame(:ijl_safepoint_wait_gc, "safepoint.c"; from_c = true)
    device = frame(:synchronize, "/depot/packages/CUDACore/ab1/lib/synchronization.jl")
    state(frames::Vararg{StackFrame}; asleep::Bool = false)::NamedTuple = U.thread_state(frames, asleep, TREE)
    @test state(own) == (; state = :work, file = "src/solve.jl")
    @test state(package, own).file == "src/solve.jl"
    @test state(frame(:other, "$TREE-old/src/solve.jl")).state === :other
    @test state(frame(:other, "$TREE/test/solve.jl")).file == "test/solve.jl"
    @test state(own; asleep = true).state === :idle
    # A task that waits runs the scheduler on top of its own stack.
    @test state(scheduler, own).state === :idle
    @test state(stopped, own).state === :collector
    @test state(device, own).state === :cuda
    @test state(device, scheduler, own).state === :idle
    @test state(device, scheduler, stopped, own).state === :collector
    @test state(package).state === :other
    @test state().state === :other
    # The frames below the tree's innermost one say who called it, not what it does.
    @test state(own, device).state === :work
end

@testset "the report turns samples into threads" begin
    lines = U.thread_lines(Dict(:work => 30, :idle => 10), Dict("a.jl" => 20, "b.jl" => 10), 8)
    @test lines == [
        "threads (mean of 8, 40 samples): working 6.0, in CUDA calls or waits 0.0, stopped for the collector 0.0, idle 2.0, other 0.0",
        "work by file: a.jl 4.0, b.jl 2.0",
    ]
    @test only(U.thread_lines(Dict{Symbol, Int}(), Dict{String, Int}(), 8)) == "threads: no default-thread samples"
    @test U.gpu_line("50\n100\nNaN\n-1\n101\n") == "GPU: mean box-wide device utilization 75% (2 device samples)"
    @test isnothing(U.gpu_line("NVIDIA-SMI has failed\n"))
end

@testset "the report uses the change in cumulative compile time" begin
    before = U.counters()
    after = merge(before, (; compile_ns = before.compile_ns + 2 * 10^9))
    @test occursin("compiling 2.0 s summed over threads", U.counter_line(before, after))
end

@testset "rounding preserves the range of the input type" begin
    number = big"1e350"
    @test parse(BigFloat, U.tenths(number)) ≈ number
end

@testset "a run without a GPU reservation skips the GPU meter" begin
    mktempdir() do directory
        executable = joinpath(directory, "nvidia-smi")
        write(executable, "#!/bin/sh\nprintf '100\\n'\n")
        chmod(executable, 0o755)
        output = joinpath(directory, "gpu.log")
        withenv("PATH" => directory, "HQ_RESOURCE_REQUEST_gpus" => nothing) do
            @test Sys.which("nvidia-smi") == executable
            @test isnothing(U.start_gpu_meter(output))
            @test !ispath(output)
        end
    end
end

@testset "a broken GPU meter does not stop a script" begin
    mktempdir() do directory
        executable = joinpath(directory, "nvidia-smi")
        write(executable, "#!$directory/missing-interpreter\n")
        chmod(executable, 0o755)
        saved, log = W.JOURNAL[], IOBuffer()
        W.JOURNAL[] = log
        try
            withenv("PATH" => directory, "HQ_RESOURCE_REQUEST_gpus" => "1") do
                @test Sys.which("nvidia-smi") == executable
                @test U.reported(() -> 7, IOBuffer(), @__DIR__; sample = true) == 7
            end
            @test occursin("cannot start the GPU meter", String(take!(log)))
        finally
            W.JOURNAL[] = saved
        end
    end
end

"""Keep the calling thread busy for `seconds`."""
function spin(seconds::Real)::Float64
    total, stop = 0.0, time() + seconds
    while time() < stop
        total += sin(total)
    end
    return total
end

@testset "a run reports its use, also when it throws, and leaves the profiler as it was" begin
    settings, output = Profile.init(), IOBuffer()
    # On a default thread, as the daemon runs its jobs: the report leaves the interactive threads out.
    @test U.reported(() -> fetch(Threads.@spawn :default (spin(1.5); 7)), output, @__DIR__; sample = true) == 7
    text = String(take!(output))
    @test all(startswith("WARMD-USE "), eachline(IOBuffer(text)))
    wall = match(r"wall ([0-9.]+) s, collector", text)
    @test !isnothing(wall) && parse(Float64, only(wall)) >= 1.5
    working = match(r"working ([0-9.]+)", text)
    @test !isnothing(working) && 0.5 < parse(Float64, only(working)) < 1.5
    @test occursin("work by file: usage_tests.jl", text)
    @test Profile.init() == settings
    @test !Profile.is_running()
    @test_throws ErrorException("broken script") U.reported(() -> error("broken script"), output, @__DIR__; sample = true)
    @test occursin("WARMD-USE wall", String(take!(output)))
    @test !Profile.is_running()
end

@testset "a script that uses the profiler keeps it" begin
    output, own = IOBuffer(), Ref(0)
    U.reported(function ()
        # Regression: Julia 1.14 throws here while another sampler runs.
        Profile.init(; n = 10^7, delay = 0.01)
        Profile.clear()
        Profile.@profile spin(0.5)
        own[] = length(Profile.fetch())
    end, output, @__DIR__; sample = false)
    @test own[] > 0
    @test occursin("not sampled, since the script uses the profiler", String(take!(output)))
end

@testset "the daemon finds a profiler in a script and in the files it includes" begin
    mktempdir() do directory
        source(name::AbstractString, text::AbstractString)::String = (path = joinpath(directory, name); write(path, text); path)
        source("deep.jl", "using Profile: Profile\n")
        source("middle.jl", "include(\"deep.jl\")\ninclude(\"outer.jl\")\n")
        @test U.uses_profiler(source("outer.jl", "include(\"middle.jl\")\n"))
        # Regression: the scan missed a path that `joinpath` builds.
        joined = source("joined.jl", "include(joinpath(@__DIR__, \"..\", \"$(basename(directory))\", \"deep.jl\"))\n")
        @test U.uses_profiler(joined)
        @test !U.samples_threads(joined)
        # Regression: the scan read a string in the comment after the call as part of the path.
        @test U.uses_profiler(source("commented.jl", "include(\"deep.jl\") # \"load helpers\"\n"))
        @test U.uses_profiler(source("called.jl", "f() = Profile.@profile 1 + 1\n"))
        @test !U.uses_profiler(source("remark.jl", "# Profile this later\n1 + 1\n"))
        @test !U.uses_profiler(source("broken.jl", "f(\n"))
        plain = source("other.jl", "1 + 1\n")
        @test withenv(() -> U.samples_threads(plain), "WARMD_SAMPLE" => nothing)
        @test !withenv(() -> U.samples_threads(plain), "WARMD_SAMPLE" => "no")
        @test_throws ArgumentError withenv(() -> U.samples_threads(plain), "WARMD_SAMPLE" => "off")
        @test !U.uses_profiler(source("plain.jl", "include(\"missing.jl\")\ninclude(joinpath(\"a\", \"b.jl\"))\nProfiles = 1\n"))
    end
end

@testset "a script runs when its report file cannot open" begin
    saved, log = W.JOURNAL[], IOBuffer()
    W.JOURNAL[] = log
    try
        path = joinpath(@__DIR__, "missing-directory", "usage")
        @test U.with_report(report -> U.reported(() -> 7, report, @__DIR__; sample = false), path) == 7
        @test occursin("cannot open the usage report", String(take!(log)))
    finally
        W.JOURNAL[] = saved
    end
end

@testset "a report that cannot be written preserves the script exit code" begin
    output = Pipe()
    Base.link_pipe!(output)
    close(output)
    saved, log = W.JOURNAL[], IOBuffer()
    W.JOURNAL[] = log
    try
        @test U.reported(() -> 7, output, @__DIR__; sample = true) == 7
        @test_throws W.DaemonMode.SystemExit(7) U.reported(() -> throw(W.DaemonMode.SystemExit(7)), output, @__DIR__; sample = true)
        @test occursin("cannot write the usage report", String(take!(log)))
    finally
        W.JOURNAL[] = saved
    end
end

end
