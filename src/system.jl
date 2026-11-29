"""The daemon's own stderr, for its log. A run points fds 1 and 2 at its client's socket, which can close under it."""
const JOURNAL = Ref{IO}()

"""Write `parts` as one line of the daemon log, stamped with the local time, and flush it: a test or a reader may look next."""
journal(parts...)::Nothing = (println(JOURNAL[], Libc.strftime("%F %T ", time()), parts...); flush(JOURNAL[]))

"""
Leave at once, skipping `atexit` hooks and finalizers, which can hang a process that served many runs. Child processes,
such as the precompile of a load whose client left, die first: they would run on outside any job.
"""
function hard_exit(code::Integer)::Union{}
    try
        kill_children()
    catch problem
        journal("warmd: could not kill the child processes: ", sprint(showerror, problem))
    end
    # During a run stdout and stderr are the client's socket, and flushing a closed one throws; the exit goes on.
    for stream in (JOURNAL[], stdout, stderr)
        try flush(stream) catch end
    end
    ccall(:_exit, Union{}, (Cint,), code)
end

"""Kill each child process of this one: Linux lists them per thread that started them."""
function kill_children()::Nothing
    for thread in readdir("/proc/self/task"), child in split(read("/proc/self/task/$thread/children", String))
        ccall(:kill, Cint, (Cint, Cint), parse(Cint, child), 9)  # 9 is SIGKILL
    end
    return nothing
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

"""CPU seconds (user and system) this process used, from `getrusage`; its `struct rusage` layout is Linux's."""
function process_cpu_seconds()::Float64
    Sys.islinux() || error("process_cpu_seconds reads Linux's struct rusage")
    usage = zeros(Int64, 18)  # two timevals, then 14 longs
    ccall(:getrusage, Cint, (Cint, Ptr{Int64}), 0, usage) == 0 || error("getrusage failed: $(Libc.strerror())")
    return usage[1] + usage[2] / 1.0e6 + usage[3] + usage[4] / 1.0e6
end
