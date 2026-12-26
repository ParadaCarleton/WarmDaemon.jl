module UnwindCacheTests

using Base.Libc: Libdl
using Profile: Profile
using Test
using WarmDaemon: JOURNAL
using WarmDaemon: UnwindCache

@testset "use the cache symbols from Julia's own runtime" begin
    if Sys.islinux() && Sys.ARCH in (:x86_64, :aarch64, :i686)
        cache = UnwindCache.cache_api()
        stem = Sys.ARCH === :i686 ? "x86" : string(Sys.ARCH)
        path = ccall(:jl_get_libjulia_internal_path, Cstring, ())
        resize = Libdl.dlopen(unsafe_string(path)) do runtime
            @test isnothing(UnwindCache.cache_api(runtime, :no_such_architecture))
            Libdl.dlsym(runtime, "_UL$(stem)_set_cache_size"; throw_error = false)
        end
        if isnothing(resize)
            @test isnothing(cache)
        else
            @test cache.resize == resize
            # A library loaded by another dependency can have the same basename.
            path = Libdl.dlpath("libunwind.so.8")
            mktempdir() do directory
                copy_path = cp(path, joinpath(directory, "libunwind.so.8"); follow_symlinks = true)
                Libdl.dlopen(copy_path) do duplicate
                    @test Libdl.dlsym(duplicate, "_UL$(stem)_set_cache_size") != cache.resize
                    @test UnwindCache.cache_api() == cache
                end
            end
        end
    elseif !Sys.islinux()
        @test isnothing(UnwindCache.cache_api())
    end
end

@testset "a failed profiler timer reports the fault and lets startup continue" begin
    if Sys.islinux()
        Profile.clear()
        previous_journal = JOURNAL[]
        report = IOBuffer()
        try
            JOURNAL[] = report
            @test UnwindCache.prime_profiler!(() -> error("cannot create the timer for profiling")) === nothing
            @test occursin("could not warm the profiler's unwind cache: cannot create the timer", String(take!(report)))
        finally
            JOURNAL[] = previous_journal
        end
    end
end

@testset "cache warm-up leaves an active profiler alone" begin
    if Sys.islinux()
        words, delay = Profile.init()
        Profile.init(; n = words, delay = 60.0)
        Profile.start_timer()
        try
            @test UnwindCache.prime_profiler!(() -> throw(ArgumentError("timer already running"))) === nothing
            @test Profile.is_running()
        finally
            Profile.stop_timer()
            Profile.init(; n = words, delay)
        end
    end
end

"""Build a stack of `depth` named callers for a backtrace. Count each caller after the deepest call returns."""
function deep_stack(depth::Integer)::NamedTuple
    bottom = gensym("bottom")
    entry = @eval $bottom() = (backtrace(), 0)
    callers = [gensym("unwind_caller") for _ in 1:depth]
    for caller in callers
        entry = @eval @noinline function $caller()
            trace, traversed = $entry()
            return (trace, traversed + 1)
        end
    end
    return (; entry, callers)
end

@testset "grown caches preserve deep backtraces on the root and default workers" begin
    if Sys.islinux()
        UnwindCache.grow!()
        (; entry, callers) = deep_stack(400)
        trace, traversed = Base.invokelatest(entry)
        @test traversed == length(callers)
        @test [frame.func for frame in stacktrace(trace) if frame.func in callers] == callers

        worker_ids = Threads.threadpooltids(:default)
        traces = Vector{typeof(trace)}(undef, length(worker_ids))
        Threads.@threads :static for _ in worker_ids
            index = Threads.threadid() - first(worker_ids) + 1
            traces[index], _ = Base.invokelatest(entry)
        end
        for worker_trace in traces
            @test [frame.func for frame in stacktrace(worker_trace) if frame.func in callers] == callers
        end
    end
end

"""
A program that grows the cache once and prints how much longer a frame of a stack of 400 calls takes than one of 80.
A miss searches every compiled function, so the 3,000 functions make a frame that misses take about 30 times as long.
"""
const DEEP_AGAINST_SHALLOW = """
    using WarmDaemon: UnwindCache
    function seconds_per_frame(depth::Integer)::Float64
        bottom = gensym("bottom")
        entry = @eval \$bottom() = (backtrace(); minimum(@elapsed(backtrace()) for _ in 1:50))
        for _ in 1:depth
            caller = gensym("caller")
            entry = @eval @noinline \$caller() = \$entry() + 0.0
        end
        return Base.invokelatest(entry) / depth
    end
    foreach(index -> Base.invokelatest(@eval(\$(gensym())(x) = x + \$index), 1), 1:3000)
    UnwindCache.grow!()
    print(seconds_per_frame(400) / seconds_per_frame(80))
    """

# Regression: libunwind reset the size to 128 at a cache's first use, reported success, and deep stacks stayed slow.
# The daemon grows the cache once, and a second call would hide a first one that failed: so a fresh process.
@testset "one call grows the cache past the default 128 addresses" begin
    if !isnothing(UnwindCache.cache_api())
        command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --threads=2 -e $DEEP_AGAINST_SHALLOW`
        @test parse(Float64, readchomp(command)) < 8
    end
end

end
