"""The daemon's own stderr, for its log. A run points fds 1 and 2 at its client's socket, which can close under it."""
const JOURNAL = Ref{IO}()

"""Format Unix seconds as local time in `HH:MM:SS`."""
clock_text(seconds::Real)::String = Libc.strftime("%H:%M:%S", seconds)

"""Read the runner's TOML table. Warn and use an empty table if the file is unreadable."""
function read_runner_table(path::AbstractString)::Dict{String, Any}
    isfile(path) || return Dict{String, Any}()
    try
        return TOML.parsefile(path)
    catch problem
        problem isa Union{TOML.ParserError, SystemError, Base.IOError} || rethrow()
        @warn "a file of the test runner is unreadable" path exception = (problem, catch_backtrace())
        return Dict{String, Any}()
    end
end

"""Replace the runner's TOML table at `path` in one rename. Warn on filesystem errors."""
function replace_runner_table(path::AbstractString, table::AbstractDict{String})::Nothing
    try
        mktemp(dirname(path)) do partial, stream
            contents = sprint(io -> TOML.print(io, table; sorted = true))
            write(stream, contents) == ncodeunits(contents) || throw(Base.IOError("short write", Base.UV_EIO))
            close(stream)
            Base.rename(partial, path)
        end
    catch problem
        problem isa Union{SystemError, Base.IOError} || rethrow()
        @warn "could not save a file of the test runner" path exception = (problem, catch_backtrace())
    end
    return nothing
end

"""Write `parts` as one line of the daemon log, stamped with the local time, and flush it: a test or a reader may look next."""
journal(parts...)::Nothing = (println(JOURNAL[], Libc.strftime("%F %T ", time()), parts...); flush(JOURNAL[]))

"""The last profile report could not reach the journal. Only the profile listener changes this flag."""
const MISSED_PROFILE_REPORT = Ref(false)

"""
Write the profile report that a SIGUSR1 (Linux) or SIGINFO (macOS) asks for, per thread and task, to the journal.
Report a failed write when a later profile can reach the journal.
"""
function report_stacks()::Nothing
    buffer = IOBuffer()
    output = IOContext(buffer, :displaysize => (24, 80))
    with_logger(ConsoleLogger(output)) do
        Profile.print(output; groupby = [:thread, :task])
    end
    report = take!(buffer)
    stream = JOURNAL[]
    try
        if MISSED_PROFILE_REPORT[]
            journal("warmd: could not write an earlier profile report")
            MISSED_PROFILE_REPORT[] = false
        end
        journal("warmd: profile report on request:")
        write(stream, report) == length(report) || throw(Base.IOError("short profile report write", Base.UV_EIO))
        flush(stream)
    catch problem
        problem isa Union{SystemError, Base.IOError} || rethrow()
        MISSED_PROFILE_REPORT[] = true
    end
    return nothing
end

"""
Leave at once, skipping `atexit` hooks and finalizers, which can hang a process that served many runs. Child processes,
such as the precompile of a load whose client left, die first: they would run on outside any job.
"""
function hard_exit(code::Integer)::Union{}
    lock(INSTALLER_LAUNCH)  # a launch in progress ends first; its installer is a child by then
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

"""
The process ids of the children of process `parent`: Linux lists them per thread that started them, macOS through
`pgrep -P`. A process that has ended has none.
"""
function child_pids(parent::Integer = getpid())::Vector{String}
    if !Sys.islinux()
        listing = IOBuffer()
        done = run(pipeline(ignorestatus(`pgrep -P $parent`); stdout = listing))
        done.exitcode in (0, 1) || error("pgrep exited $(done.exitcode), so the children are unknown")  # 1: none
        return split(String(take!(listing)))
    end
    try
        return [child for thread in readdir("/proc/$parent/task") for child in split(read("/proc/$parent/task/$thread/children", String))]
    catch problem
        (problem isa Union{SystemError, Base.IOError} && parent != getpid()) || rethrow()
        return String[]
    end
end

"""The processes below process `parent`, each parent before its children."""
function descendant_pids(parent::Integer = getpid())::Vector{Int}
    children = parse.(Int, child_pids(parent))
    return reduce(vcat, map(descendant_pids, children); init = children)
end

"""Whether no thread of process `pid` runs: each is stopped or has ended."""
function halted(pid::Integer)::Bool
    # The state is the letter after the name, which stands in parentheses and can hold any character.
    state(stat::AbstractString)::Char = stat[nextind(stat, findlast(')', stat), 2)]
    if !Sys.islinux()
        return startswith(strip(read(ignorestatus(`ps -o state= -p $pid`), String)), r"[TZ]|$")
    end
    try
        return all(thread -> state(read("/proc/$pid/task/$thread/stat", String)) in "TtZXx", readdir("/proc/$pid/task"))
    catch problem
        problem isa Union{SystemError, Base.IOError} || rethrow()
        return !ispath("/proc/$pid")
    end
end

"""
Kill every process below this one; `descendants` lists them. Each stops first, so it starts no child of its own. A stop
can arrive during a fork, so the scan repeats until all have halted and two scans in a row show nothing new.
A failed listing still kills the processes found before it.
"""
function kill_children(descendants::Function = descendant_pids)::Nothing
    signal(pid::Integer, number::Integer)::Cint = ccall(:kill, Cint, (Cint, Cint), pid, number)
    stopped, quiet_scans = Set{Int}(), 0
    try
        for _ in 1:100
            still = all(halted, stopped)  # before the listing: a halted process starts nothing after it
            fresh = setdiff(descendants(), stopped)
            quiet_scans = still && isempty(fresh) ? quiet_scans + 1 : 0
            quiet_scans == 2 && break
            foreach(pid -> signal(pid, Sys.isapple() ? 17 : 19), fresh)  # SIGSTOP
            union!(stopped, fresh)
            Libc.systemsleep(0.005)  # no other task of this process runs meanwhile
        end
    finally
        foreach(pid -> signal(pid, 9), stopped)  # SIGKILL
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

"""Give glibc's free lists back to the OS. A collection may start meanwhile: a trim touches no Julia object."""
function trim_heap()::Nothing
    Sys.islinux() && @ccall gc_safe = true malloc_trim(0::Csize_t)::Cint
    return nothing
end

"""
Give the heap a run left back to the OS: a full collection, CUDA.jl's pool, then glibc's free lists. One daemon idled at
10.4 GiB with 1.1 GiB live; a collection alone kept 10.3 GiB, the trim left 7.0 GiB, and the next run was as fast.
"""
function release_memory()::Nothing
    GC.gc(true)
    release_gpu_memory()
    trim_heap()
    return nothing
end

"""
CPU seconds (user and system) this process used, from `getrusage`. Linux and macOS lay `struct rusage` out alike: two
timevals, then 14 longs. macOS's `tv_usec` is 32 bits wide, so the mask drops its padding.
"""
function process_cpu_seconds()::Float64
    Sys.islinux() || Sys.isapple() || error("process_cpu_seconds reads the struct rusage of Linux and macOS")
    usage = zeros(Int64, 18)
    ccall(:getrusage, Cint, (Cint, Ptr{Int64}), 0, usage) == 0 || error("getrusage failed: $(Libc.strerror())")
    return usage[1] + (usage[2] & 0xffffffff) / 1.0e6 + usage[3] + (usage[4] & 0xffffffff) / 1.0e6
end
