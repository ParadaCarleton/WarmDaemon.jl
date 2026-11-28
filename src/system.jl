"""The daemon's own stderr, for its log. A run points fds 1 and 2 at its client's socket, which can close under it."""
const JOURNAL = Ref{IO}()

"""Leave at once, skipping `atexit` hooks and finalizers, which can hang a process that served many runs."""
function hard_exit(code::Integer)::Union{}
    # During a run stdout and stderr are the client's socket, and flushing a closed one throws; the exit goes on.
    for stream in (JOURNAL[], stdout, stderr)
        try flush(stream) catch end
    end
    ccall(:_exit, Union{}, (Cint,), code)
end

"""CUDACore, which owns CUDA.jl's memory pool."""
const CUDACORE_ID = Base.PkgId(Base.UUID("bd0ed864-bdfe-4181-a5ed-ce625a5fdea2"), "CUDACore")

"""
Return the GPU memory CUDA.jl's pool caches to the device. The pool never trims itself (release threshold `typemax`), so a
daemon would keep each run's peak. Only devices whose context a run created are touched: a CPU run creates none.
"""
function release_gpu_memory()::Nothing
    cuda = get(Base.loaded_modules, CUDACORE_ID, nothing)
    (isnothing(cuda) || !Base.invokelatest(cuda.functional)) && return nothing
    Base.invokelatest() do
        for device in cuda.devices()
            cuda.isactive(cuda.CuPrimaryContext(device)) || continue
            cuda.device!(device)
            cuda.reclaim()  # a full collection first, so finalized arrays reach the pool before the trim
        end
    end
    return nothing
end

"""
Give the heap a run left back to the OS: a full collection, CUDA.jl's pool, then glibc's free lists. One daemon idled at
10.4 GiB with 1.1 GiB live; a collection alone kept 10.3 GiB, the trim left 7.0 GiB, and the next run was as fast.
"""
function release_memory()::Nothing
    GC.gc(true)
    release_gpu_memory()
    Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0)
    return nothing
end

"""This process's cgroup directory under `/sys/fs/cgroup` (cgroup v2)."""
cgroup_dir()::String = "/sys/fs/cgroup" * last(split(readchomp("/proc/self/cgroup"), "::"; limit = 2))

"""
Give this process normal CPU priority: clear its cgroup's `cpu.idle` and set each thread's nice value to 0. The unit
starts the daemon at idle CPU weight and the loop at nice 19 where `RLIMIT_NICE` allows the renice, for its start. Throws when `RLIMIT_NICE` forbids the renice.
"""
function normal_priority!()::Nothing
    idle = joinpath(cgroup_dir(), "cpu.idle")
    isfile(idle) && readchomp(idle) != "0" && write(idle, "0")
    for task in readdir("/proc/self/task")
        # PRIO_PROCESS (0) with a thread id sets that thread's nice value on Linux.
        ccall(:setpriority, Cint, (Cint, Cuint, Cint), 0, parse(Cuint, task), 0) == 0 || error("renice of thread $task failed: $(Libc.strerror())")
    end
    return nothing
end

"""CPU seconds (user and system) this process used, from `getrusage`; its `struct rusage` layout is Linux's."""
function process_cpu_seconds()::Float64
    Sys.islinux() || error("process_cpu_seconds reads Linux's struct rusage")
    usage = zeros(Int64, 18)  # two timevals, then 14 longs
    ccall(:getrusage, Cint, (Cint, Ptr{Int64}), 0, usage) == 0 || error("getrusage failed: $(Libc.strerror())")
    return usage[1] + usage[2] / 1.0e6 + usage[3] + usage[4] / 1.0e6
end

"""Seconds all tasks of this process's cgroup stalled on memory (PSI `full`); `nothing` where Linux lacks PSI."""
function memory_stall_seconds()::Union{Float64, Nothing}
    path = joinpath(cgroup_dir(), "memory.pressure")
    isfile(path) || return nothing
    return parse(Int, match(r"^full .*total=(\d+)$"m, read(path, String))[1]) / 1.0e6
end
