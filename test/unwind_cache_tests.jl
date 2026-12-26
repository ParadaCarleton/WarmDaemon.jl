module UnwindCacheTests

using Test
using WarmDaemon: UnwindCache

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
