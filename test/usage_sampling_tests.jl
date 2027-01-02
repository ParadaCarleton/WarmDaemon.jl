module UsageSamplingTests

using Test
using WarmDaemon: Usage

@testset "sampling follows the platform default and the explicit setting" begin
    mktemp() do plain, script
        write(script, "1 + 1\n")
        flush(script)
        @test withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => nothing) == !Sys.isapple()
        @test withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => "yes")
        @test !withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => "no")
        @test_throws ArgumentError withenv(() -> Usage.samples_threads(plain), "WARMD_SAMPLE" => "off")
    end
end

@testset "the daemon finds a profiler in a script and in the files it includes" begin
    mktempdir() do directory
        """Write `text` to the fixture file `name` and return its path."""
        function source(name::AbstractString, text::AbstractString)::String
            path = joinpath(directory, name)
            write(path, text)
            return path
        end
        source("deep.jl", "using Profile: Profile\n")
        source("middle.jl", "include(\"deep.jl\")\ninclude(\"outer.jl\")\n")
        @test Usage.uses_profiler(source("outer.jl", "include(\"middle.jl\")\n"))
        # Regression: the scan missed a path that `joinpath` builds.
        joined = source("joined.jl", "include(joinpath(@__DIR__, \"..\", \"$(basename(directory))\", \"deep.jl\"))\n")
        @test Usage.uses_profiler(joined)
        @test !withenv(() -> Usage.samples_threads(joined), "WARMD_SAMPLE" => "yes")
        # Regression: the scan read a string in the comment after the call as part of the path.
        @test Usage.uses_profiler(source("commented.jl", "include(\"deep.jl\") # \"load helpers\"\n"))
        @test Usage.uses_profiler(source("called.jl", "f() = Profile.@profile 1 + 1\n"))
        @test !Usage.uses_profiler(source("remark.jl", "# Profile this later\n1 + 1\n"))
        @test !Usage.uses_profiler(source("broken.jl", "f(\n"))
        @test !Usage.uses_profiler(source("plain.jl", "include(\"missing.jl\")\ninclude(joinpath(\"a\", \"b.jl\"))\nProfiles = 1\n"))
    end
end

const FOLDED_LINE = r"^[^ ].* \d+$"

"""Allocate a vector in a named frame."""
@noinline fresh_vector(count::Integer)::AbstractVector = Vector{typeof(count)}(undef, count)

@testset "a stopped sampler leaves its buffer before the caller frees it" begin
    # A sampler that still writes kills the process with signal 11.
    script = """
    using Profile: Profile
    using WarmDaemon: UnwindCache
    "Give the profiler a recursive stack to sample."
    function nested_work(depth::Integer)::Real
        return iszero(depth) ? sum(rand(200)) : nested_work(depth - 1) + 1.0e-9
    end
    running = Threads.Atomic{Bool}(true)
    sampled = Ref(false)
    busy = [Threads.@spawn(while running[]; nested_work(60); end) for _ in 2:Threads.nthreads()]
    for round in 1:200
        Profile.init(; n = 40_000_000, delay = 0.0005)
        Profile.start_timer()
        stop_at = time() + 0.004 + 0.002 * rand()
        while time() < stop_at
            nested_work(20)
        end
        sampled[] |= Profile.len_data() > 0
        UnwindCache.stop_sampler()
        Profile.init(; n = 10_000_000, delay = 0.001)
        println("round ", round)
    end
    running[] = false
    foreach(wait, busy)
    sampled[] || error("the profiler wrote no samples in 200 rounds")
    println("every sampler ended")
    """
    report = IOBuffer()
    julia = `$(Base.julia_cmd()) --startup-file=no --threads=4 --project=$(Base.active_project())`
    ran = run(pipeline(ignorestatus(`$julia -e $script`); stdout = report, stderr = report))
    text = String(take!(report))
    @test success(ran) && occursin("every sampler ended", text) || (print(text); false)
end

@testset "a suite profile writes flamegraph stacks and frees both samplers" begin
    own = Usage.sources(@__DIR__, nothing, nothing)
    mktempdir() do directory
        settings = Usage.Profile.init()
        Base.donotdelete(fresh_vector(1000))
        finish = Usage.start_suite_profile(own, directory, "items"; bytes_per_sample = 1)
        Base.donotdelete(fresh_vector(1000))
        lines = finish()
        @test !Usage.Profile.is_running()
        @test Usage.Profile.init() == settings
        @test isempty(Usage.Profile.Allocs.fetch().allocs)
        kinds = Usage.ALLOC_PROFILE_STATE() == C_NULL ? ("time",) : ("time", "allocations")
        for kind in kinds
            rows = readlines(joinpath(directory, "items-$kind.folded"))
            @test all(contains(FOLDED_LINE), rows)
            kind == "allocations" && @test any(contains("fresh_vector"), rows)
        end
        if Usage.ALLOC_PROFILE_STATE() == C_NULL
            @test !isfile(joinpath(directory, "items-allocations.folded"))
            @test "allocations: unavailable on this Julia build" in lines
        else
            @test any(startswith("allocated under project functions"), lines)
        end
        # A second profile starts: the first left nothing on.
        @test !isempty(Usage.start_suite_profile(own, directory, "items")())
    end
end

@testset "a report that cannot be written stops the samplers and fails nothing" begin
    mktemp() do file, _
        finish = Usage.start_suite_profile(Usage.Source[], joinpath(file, "below"), "items")
        @test finish() == ["profile: the report failed; read the daemon log"]
        @test !Usage.Profile.is_running()
    end
end

if Sys.islinux()
    @testset "a full journal leaves a profile write failure advisory" begin
        previous = Usage.JOURNAL[]
        full = open("/dev/full", "w")
        try
            Usage.JOURNAL[] = full
            mktemp() do file, _
                finish = Usage.start_suite_profile(Usage.Source[], joinpath(file, "below"), "items")
                @test finish() == ["profile: the report failed; read the daemon log"]
                @test !Usage.Profile.is_running()
                @test isempty(Usage.Profile.Allocs.fetch().allocs)
            end
        finally
            Usage.JOURNAL[] = previous
            try
                close(full)
            catch problem
                problem isa SystemError || rethrow()
            end
        end
    end
end

@testset "suite sampling leaves an active profiler alone" begin
    previous_words, previous_delay = Usage.Profile.init()
    Usage.Profile.init(; n = 1_000_000, delay = 5)
    Usage.Profile.start_timer()
    try
        mktempdir() do directory
            @test Usage.start_suite_profile(Usage.Source[], directory, "items")() ==
                  ["profile: skipped while the time profiler is in use"]
            @test Usage.Profile.is_running()
            @test isempty(readdir(directory))
        end
    finally
        Usage.Profile.stop_timer()
        Usage.Profile.clear()
        Usage.Profile.init(; n = previous_words, delay = previous_delay)
    end
end

@testset "a time sampler startup failure stops allocation sampling" begin
    """Fail startup after setting a deterministic allocation sampling rate."""
    function unavailable(own::Usage.Sources)::Union{}
        Usage.ALLOC_PROFILE_STATE() == C_NULL || Usage.Profile.Allocs.start(; sample_rate = 1)
        error("the time sampler could not start")
    end
    mktempdir() do directory
        finish = Usage.start_suite_profile(Usage.Source[], directory, "items"; start_time = unavailable)
        @test finish() == ["profile: the report failed; read the daemon log"]
        Base.donotdelete(zeros(1000))
        @test isempty(Usage.Profile.Allocs.fetch().allocs)
    end
end

@testset "suite profiling leaves an active allocation sampler alone" begin
    state = Usage.ALLOC_PROFILE_STATE()
    if state != C_NULL
        Usage.Profile.Allocs.start(; sample_rate = 1)
        try
            mktempdir() do directory
                lines = Usage.start_suite_profile(Usage.Source[], directory, "items")()
                @test "allocations: the allocation profiler is in use" in lines
                @test ccall(state, Cint, ()) != 0
                @test !isfile(joinpath(directory, "items-allocations.folded"))
            end
        finally
            Usage.Profile.Allocs.stop()
            Usage.Profile.Allocs.clear()
        end
    end
end

@testset "a stack starts at the item's body, and a frame's name holds no separator" begin
    """Make a frame at a named function in a fixture file."""
    frame(name::AbstractString, file::AbstractString = "/tree/a;b.jl")::Base.StackTraces.StackFrame =
        Base.StackTraces.StackFrame(Symbol(name), Symbol(file), 1)
    own = [Usage.Source("/tree", "")]
    folded = Usage.Folded()
    Usage.fold!(folded, frame.(["inner", "macro expansion", "", "__body__", "run_item"]), 3, own)
    Usage.fold!(folded, frame.(["inner", "__body__", "run_item"]), 4, own)
    @test folded == Dict("__body__ (a,b.jl);inner (a,b.jl)" => 7)
    Usage.fold!(folded, [frame("run", "/tree/cpu/helpers.jl")], 3, own)
    Usage.fold!(folded, [frame("run", "/tree/gpu/helpers.jl")], 4, own)
    @test folded["run (cpu/helpers.jl)"] == 3
    @test folded["run (gpu/helpers.jl)"] == 4
end

@testset "the time graph and thread report decode the same default-thread samples" begin
    own = [Usage.Source("/tree", "")]
    thread = first(Threads.threadpooltids(:default))
    other_thread = maximum(Threads.threadpooltids(:default)) + 1
    data = UInt[11, thread, 1, 1, 1, 0, 0,
                11, other_thread, 1, 1, 1, 0, 0,
                11, thread, 1, 1, 2, 0, 0]
    lookup = Dict(UInt(11) => [Base.StackTraces.StackFrame(:solve, Symbol("/tree/src/solve.jl"), 1)])
    ticks = Usage.thread_ticks(data, lookup, own)
    samples = [sample for tick in ticks for sample in tick.samples]
    @test [sample.state for sample in samples] == [:work, :idle]
    @test last(samples).stack === nothing
    @test Usage.folded_time(data, lookup, own, ticks) == Dict("solve (src/solve.jl)" => 1_000_000)

    different = UInt[11, thread, 1, 10, 1, 0, 0,
                     12, thread, 1, 20, 1, 0, 0,
                     11, thread, 1, 60, 1, 0, 0]
    lookup[UInt(12)] = [Base.StackTraces.StackFrame(:other, Symbol("/tree/src/solve.jl"), 1)]
    weighted_ticks = Usage.thread_ticks(different, lookup, own)
    @test Usage.folded_time(different, lookup, own, weighted_ticks) ==
          Dict("solve (src/solve.jl)" => 1_500_000, "other (src/solve.jl)" => 1_500_000)
end

"""Make a sampled allocation of `size` bytes under the function `name`, which stands for `count` allocations."""
function sampled(name::Symbol, size::Integer, count::Real)::NamedTuple
    library = Base.StackTraces.StackFrame(:allocate, Symbol("/dependency/memory.jl"), 1)
    return (; stacktrace = [library, Base.StackTraces.StackFrame(name, Symbol("/tree/input.jl"), 1)], size, count)
end

@testset "the allocation report credits project callers, and only sampled bytes are in doubt" begin
    own = [Usage.Source("/tree", "")]
    gib = 2^30
    # Two arrays that the sampler always keeps, and four samples that each stand for 1 GiB of small objects.
    allocations = [fill(sampled(:parse, gib, 1), 2); fill(sampled(:build, 64, gib / 64), 4)]
    @test Usage.allocation_line(allocations, own) ==
          "allocated under project functions (6 samples): build (input.jl) 4.0 ± 2.0 GiB, parse (input.jl) 2.0 ± 0.0 GiB"
    @test Usage.folded_bytes(allocations, own) ==
          Dict("parse (input.jl);allocate (/dependency/memory.jl)" => 2gib, "build (input.jl);allocate (/dependency/memory.jl)" => 4gib)
end

if Usage.ALLOC_PROFILE_STATE() != C_NULL
    @testset "the sampler's estimate meets the bytes of small and large allocations" begin
        small, large, bytes_per_sample = 200_000, 20, 2^17
        made = small * sizeof(Float64) * 64 + large * sizeof(Float64) * 2^17
        Usage.Profile.Allocs.clear()
        Usage.Profile.Allocs.start(; bytes_per_sample)
        try
            foreach(_ -> Base.donotdelete(fresh_vector(64)), 1:small)
            foreach(_ -> Base.donotdelete(fresh_vector(2^17)), 1:large)
        finally
            Usage.Profile.Allocs.stop()
        end
        own = Usage.sources(@__DIR__, nothing, nothing)
        allocations = filter(sample -> any(frame -> frame.func === :fresh_vector, sample.stacktrace), Usage.Profile.Allocs.fetch().allocs)
        Usage.Profile.Allocs.clear()
        # About 800 samples of the small vectors: a standard error of 3.5% of their bytes.
        @test isapprox(sum(Usage.estimated_bytes, allocations), made; rtol = 0.2)
        @test contains(Usage.allocation_line(allocations, own), "fresh_vector")
    end
end

@testset "profiles go to a job's `out` folder, else to the state directory" begin
    mktempdir() do directory
        cd(directory) do
            @test Usage.profile_directory("/state") == "/state/profile"
            mkdir("out")
            @test Usage.profile_directory("/state") == "/state/profile"
            touch(".boxrun-files")
            expected = joinpath(pwd(), "out", "profile")
            @test Usage.profile_directory("/state") == expected
            mkdir("nested")
            cd("nested") do
                mkdir("out")
                @test Usage.profile_directory("/state") == expected
            end
        end
    end
end

@testset "publishing a folded profile replaces a link without writing through it" begin
    mktempdir() do directory
        original = joinpath(directory, "saved.folded")
        path = joinpath(directory, "AllItems-time.folded")
        write(original, "old 5\n")
        symlink(original, path)
        Usage.write_folded(path, Dict("new" => 2))
        @test read(original, String) == "old 5\n"
        @test read(path, String) == "new 2\n"
        @test !islink(path)
    end
end

end
