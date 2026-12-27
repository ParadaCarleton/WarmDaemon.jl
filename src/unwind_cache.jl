"""
Increase the libunwind cache on supported Linux builds.

Julia's bundled libunwind keeps 128 unwind rules per thread by default.
A stack with more distinct addresses can evict those rules on every walk.
Each miss can search the functions compiled in the process.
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

"""Set the cache size to `entries`. Report a refusal from libunwind."""
function set_size!(cache::CacheAPI, entries::Integer)::Nothing
    status = ccall(cache.resize, Cint, (Ptr{Cvoid}, Csize_t, Cint), cache.space, entries, 0)
    iszero(status) || error("libunwind refused a cache of $entries entries: status $status")
    return nothing
end

"""Seconds that a stopped sampler gets to leave its last sample. It writes the stack of one thread at most."""
const LAST_SAMPLE_SECONDS = 0.05

"""
Stop the profiler's timer, and give its last sample time to end.
`Profile.stop_timer` returns during that sample. `Profile.init` then frees the buffer under the sampler, and the process
ends with signal 11 in `do_profile`. The wait makes that rare. Only Julia can rule it out, since it does not tell when the
sampler is done.
"""
function stop_sampler()::Nothing
    Profile.stop_timer()
    Libc.systemsleep(LAST_SAMPLE_SECONDS)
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
        stop_sampler()
        Profile.clear()
    end
    return nothing
end

"""
Call from the root task before the first job.
Warm the root thread, default workers and profiler listener before resizing.

Libunwind 1.8.3 initializes a cold cache at 128 entries.
The first resize initializes the shared cache.
The second resize sets the target of `2^LOG2_ENTRIES` entries.
"""
function grow!()::Nothing
    cache = cache_api()
    if isnothing(cache)
        Sys.islinux() && journal_or_drop("warmd: Julia's unwinder has no local cache API")
        return nothing
    end
    backtrace()
    Threads.@threads :static for _ in 1:Threads.nthreads()
        backtrace()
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
