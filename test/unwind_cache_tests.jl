module UnwindCacheTests

using Base.Libc: Libdl
using Profile: Profile
using Test
using WarmDaemon: JOURNAL
using WarmDaemon: UnwindCache

@testset "use the cache symbols from Julia's own runtime" begin
    if Sys.islinux() && Sys.ARCH in (:x86_64, :aarch64, :i686)
        cache = UnwindCache.cache_api()
        @test cache isa UnwindCache.CacheAPI
        path = ccall(:jl_get_libjulia_internal_path, Cstring, ())
        Libdl.dlopen(unsafe_string(path)) do runtime
            @test isnothing(UnwindCache.cache_api(runtime, :no_such_architecture))
        end
        # A library loaded by another dependency can have the same basename.
        stem = Sys.ARCH === :i686 ? "x86" : string(Sys.ARCH)
        path = Libdl.dlpath("libunwind.so.8")
        mktempdir() do directory
            copy_path = cp(path, joinpath(directory, "libunwind.so.8"); follow_symlinks = true)
            Libdl.dlopen(copy_path) do duplicate
                @test Libdl.dlsym(duplicate, "_UL$(stem)_set_cache_size") != cache.resize
                @test UnwindCache.cache_api() == cache
            end
        end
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

"""Seconds that one read of the stack takes below `depth` different functions, on the calling thread."""
function seconds_at(depth::Int)::Float64
    name = gensym("bottom")
    @eval $name() = (UnwindCache.seconds_per_stack(5); minimum(UnwindCache.seconds_per_stack(20) for _ in 1:5))
    for _ in 1:depth
        caller = gensym("caller")
        @eval @noinline $caller() = $name() + 0.0
        name = caller
    end
    return Base.invokelatest(Base.invokelatest(getglobal, @__MODULE__, name))
end

# Every miss searches the functions compiled so far, so a few more make a miss cost clearly more than a hit.
foreach(index -> Base.invokelatest(@eval($(gensym())(x) = x + $index), 1), 1:3000)

@testset "a stack deeper than libunwind's default cache reads as fast per call as a shallow one" begin
    UnwindCache.grow!()
    if Sys.islinux()
        per_call(depth) = seconds_at(depth) / depth
        @test per_call(400) < 5 * per_call(80)
        # A thread of the pool has its own cache.
        @test fetch(Threads.@spawn(per_call(400))) < 5 * per_call(80)
    end
end

end
