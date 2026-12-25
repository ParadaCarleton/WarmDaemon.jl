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

"""A vector of 8,000 bytes. Without inlining, the compiler cannot drop an unused one."""
@noinline fresh_vector()::Vector{Int} = Vector{Int}(undef, 1000)

"""Allocate vectors on every default thread for `seconds`, and return how many."""
function allocate_for(seconds::Real)::Int
    deadline = time() + seconds
    tasks = map(1:Threads.nthreads(:default)) do _
        Threads.@spawn :default begin
            count = 0
            while time() < deadline
                count += length(fresh_vector()) ÷ 1000
            end
            count
        end
    end
    return sum(fetch, tasks)
end

@testset "a suite profile writes flamegraph stacks and frees both samplers" begin
    own = Usage.sources(@__DIR__, nothing, nothing)
    mktempdir() do directory
        settings = Usage.Profile.init()
        finish = Usage.start_suite_profile(own, directory, "items")
        count = allocate_for(2)
        lines = finish()
        @test !Usage.Profile.is_running()
        @test Usage.Profile.init() == settings
        @test isempty(Usage.Profile.Allocs.fetch().allocs)
        for kind in ("time", "allocations")
            rows = readlines(joinpath(directory, "items-$kind.folded"))
            @test any(contains("allocate_for"), rows)
            @test all(contains(FOLDED_LINE), rows)
        end
        # The estimate counts every vector of 8,000 bytes: within 5 standard errors of the bytes allocated.
        found = match(r"fresh_vector \(\S+\) ([\d.]+) ± ([\d.]+) GiB", join(lines, '\n'))
        @test abs(parse(Float64, found[1]) - 8000 * count / 2^30) < 5 * parse(Float64, found[2]) + 0.5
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
        Usage.Profile.Allocs.start(; sample_rate = 1)
        error("the time sampler could not start")
    end
    mktempdir() do directory
        finish = Usage.start_suite_profile(Usage.Source[], directory, "items"; start_time = unavailable)
        @test finish() == ["profile: the report failed; read the daemon log"]
        Base.donotdelete(zeros(1000))
        @test isempty(Usage.Profile.Allocs.fetch().allocs)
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

@testset "the error of an estimate grows with the size of single samples" begin
    many = Usage.AllocationShare(fill(10, 100), 0.5)
    one = Usage.AllocationShare([1000], 0.5)
    @test many.bytes == one.bytes == 2000
    @test many.error ≈ sqrt(20_000)
    @test one.error ≈ sqrt(2_000_000)
    @test Usage.AllocationShare([1000], 1).error == 0
    @test_throws ArgumentError Usage.AllocationShare([1000], 0)
end

@testset "the allocation report credits project callers of library code" begin
    library = Base.StackTraces.StackFrame(:allocate, Symbol("/dependency/memory.jl"), 1)
    project = Base.StackTraces.StackFrame(:parse, Symbol("/tree/input.jl"), 1)
    allocation = (; stacktrace = [library, project], size = 2^30)
    report = Usage.allocation_line([allocation], [Usage.Source("/tree", "")], 1)
    @test report == "allocated under project functions (1 samples): parse (input.jl) 1.0 ± 0.0 GiB"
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
