"""
A larger cache for the library that reads stacks (libunwind, Linux).

Every thread that reads stacks keeps the unwind rules of 128 code addresses. A deeper stack drops each rule before its
next use, and a missing rule costs a search of every function compiled in this process. In a daemon with 9,000 more
functions, one stack of 400 calls took 11 ms, against 0.02 ms for 100 calls. Test suites nest deeper than 128 calls.
"""
module UnwindCache

using Base.Libc: Libdl
using Profile: Profile
using ..WarmDaemon: journal_or_drop

const LOG2_ENTRIES = 13
const CacheAPI = @NamedTuple{space::Ptr{Cvoid}, resize::Ptr{Cvoid}}

"""Resolve the local cache API for `architecture` from the library's dependencies."""
function cache_api(handle::Ptr, architecture::Symbol)::Union{Nothing, CacheAPI}
    suffix = architecture === :i686 ? "x86" : string(architecture)
    space_symbol = Libdl.dlsym(handle, "_UL$(suffix)_local_addr_space"; throw_error = false)
    resize = Libdl.dlsym(handle, "_UL$(suffix)_set_cache_size"; throw_error = false)
    (isnothing(space_symbol) || space_symbol == C_NULL || isnothing(resize) || resize == C_NULL) && return nothing
    space = unsafe_load(Ptr{Ptr{Cvoid}}(space_symbol))
    return space == C_NULL ? nothing : (; space, resize)
end

"""Find the cache API in the unwinder loaded by Julia."""
function cache_api()::Union{Nothing, CacheAPI}
    Sys.islinux() || return nothing
    path = ccall(:jl_get_libjulia_internal_path, Cstring, ())
    path == C_NULL && return nothing
    # Look in Julia's dependencies. Other loaded libraries can use a different unwinder.
    handle = Libdl.dlopen(unsafe_string(path), Libdl.RTLD_LAZY | Libdl.RTLD_NOLOAD; throw_error = false)
    isnothing(handle) && return nothing
    try
        return cache_api(handle, Sys.ARCH)
    finally
        Libdl.dlclose(handle)
    end
end

"""Read this thread's stack `count` times and return the seconds of one read."""
seconds_per_stack(count::Int)::Float64 =
    @elapsed(foreach(_ -> ccall(:jl_backtrace_from_here, Any, (Cint, Cint), false, 0), 1:count)) / count

"""Set the cache size to `entries`. Report a refusal from libunwind."""
function set_size!(cache::CacheAPI, entries::Integer)::Nothing
    status = ccall(cache.resize, Cint, (Ptr{Cvoid}, Csize_t, Cint), cache.space, entries, 0)
    iszero(status) || error("libunwind refused a cache of $entries entries: status $status")
    return nothing
end

"""Take one sample to initialize the listener's cache. Leave an existing profile alone."""
function prime_profiler!(start_timer::F = Profile.start_timer)::Nothing where {F <: Function}
    (Profile.is_running() || Profile.len_data() > 0) && return nothing
    try
        start_timer()
    catch problem
        problem isa ErrorException || rethrow()
        journal_or_drop("warmd: could not warm the profiler's unwind cache: ", sprint(showerror, problem))
        return nothing
    end
    try
        sampled = timedwait(() -> Profile.len_data() > 0, 10; pollint = 0.01)
        sampled === :ok || journal_or_drop("warmd: could not warm the profiler's unwind cache: no sample in 10 s")
    finally
        Profile.stop_timer()
        Profile.clear()
    end
    return nothing
end

"""
Give the threads that exist now caches of `2^LOG2_ENTRIES` addresses. Call it before the first job, from the root task.

libunwind 1.8.3 resets a cache to 128 entries at its first use, whatever size was set. So every thread uses its cache
once first, the profiler's own thread included, and the size is set twice: the first call only creates the shared cache.
"""
function grow!()::Nothing
    cache = cache_api()
    if isnothing(cache)
        Sys.islinux() && journal_or_drop("warmd: Julia's unwinder has no local cache API")
        return nothing
    end
    seconds_per_stack(1)
    Threads.@threads :static for _ in 1:Threads.nthreads()
        seconds_per_stack(1)
    end
    prime_profiler!()
    if Profile.is_running()
        journal_or_drop("warmd: kept the current unwind cache while the profiler was running")
        return nothing
    end
    set_size!(cache, 2^(LOG2_ENTRIES - 1))
    set_size!(cache, 2^LOG2_ENTRIES)
    return nothing
end

end
