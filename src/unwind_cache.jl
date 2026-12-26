"""
A larger cache for the library that reads stacks (libunwind, Linux).

Every thread that reads stacks keeps the unwind rules of 128 code addresses. A deeper stack drops each rule before its
next use, and a missing rule costs a search of every function compiled in this process. In a daemon with 9,000 more
functions, one stack of 400 calls took 11 ms, against 0.02 ms for 100 calls. Test suites nest deeper than 128 calls.
"""
module UnwindCache

using Base.Libc: Libdl
using Profile: Profile

const LOG2_ENTRIES = 13
const ARCHITECTURE = Sys.ARCH === :x86_64 ? "x86_64" : "aarch64"  # as libunwind spells it in its symbols

"""Julia's libunwind, or `nothing` where Julia reads stacks another way."""
function library()::Union{Nothing, Ptr{Cvoid}}
    Sys.islinux() || return nothing
    loaded = filter(contains("libunwind.so"), Libdl.dllist())
    length(loaded) == 1 || error("expected one libunwind in this process, found $loaded")
    return Libdl.dlopen(only(loaded))
end

"""Read this thread's stack `count` times and return the seconds of one read."""
seconds_per_stack(count::Int)::Float64 =
    @elapsed(foreach(_ -> ccall(:jl_backtrace_from_here, Any, (Cint, Cint), false, 0), 1:count)) / count

function set_size!(unwinder::Ptr{Cvoid}, entries::Int)::Nothing
    space = unsafe_load(Ptr{Ptr{Cvoid}}(Libdl.dlsym(unwinder, "_UL$(ARCHITECTURE)_local_addr_space")))
    status = ccall(Libdl.dlsym(unwinder, "_UL$(ARCHITECTURE)_set_cache_size"), Cint, (Ptr{Cvoid}, Csize_t, Cint), space, entries, 0)
    iszero(status) || error("libunwind refused a cache of $entries entries: status $status")
    return nothing
end

"""
Give the threads that exist now caches of `2^LOG2_ENTRIES` addresses. Call it before the first job, from the root task.

libunwind 1.8.3 resets a cache to 128 entries at its first use, whatever size was set. So every thread uses its cache
once first, the profiler's own thread included, and the size is set twice: the first call only creates the shared cache.
"""
function grow!()::Nothing
    unwinder = library()
    isnothing(unwinder) && return nothing
    seconds_per_stack(1)
    Threads.@threads :static for _ in 1:Threads.nthreads()
        seconds_per_stack(1)
    end
    Profile.start_timer()
    sampled = try
        timedwait(() -> Profile.len_data() > 0, 10; pollint = 0.01)
    finally
        Profile.stop_timer()
        Profile.clear()
    end
    sampled === :ok || error("the profiler took no sample in 10 s")
    set_size!(unwinder, 2^(LOG2_ENTRIES - 1))
    set_size!(unwinder, 2^LOG2_ENTRIES)
    return nothing
end

end
