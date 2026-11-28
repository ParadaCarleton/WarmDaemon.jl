"""What the daemon's start failed to do, with the effect on runs; every client run prints each line."""
const START_FAULTS = String[]

"""Load each package of the environments `envs` except the `skipped`; return a problem line for each load that threw."""
function preload(envs::Vector{String}, skipped::Vector{String})::Vector{String}
    problems = String[]
    for env in envs, (name, uuid) in TOML.parsefile(joinpath(env, "Project.toml"))["deps"]
        name in skipped && continue
        try
            Base.require(Base.PkgId(Base.UUID(uuid), name))
        catch problem
            @error "preload failed" name exception = (problem, catch_backtrace())
            push!(problems, "package $name failed to load: $(first(sprint(showerror, problem), 2000))")
        end
    end
    return problems
end

"""A problem line for each extension that failed to load. Base logs the error, goes on without it, and never retries it."""
function extension_problems()::Vector{String}
    failed = @lock Base.require_lock copy(Base.EXT_DORMITORY_FAILED)
    return ["extension $(extension.id.name) of $(extension.parentid.name) failed to load; the daemon log has the error" for extension in failed]
end

"""Fail the start unless `problems` is empty: write them to `problem_file`, which the start's fault quotes, and throw."""
function refuse_start(problems::Vector{String}, problem_file::AbstractString)::Nothing
    isempty(problems) && return nothing
    write(problem_file, join(problems, "\n"))
    error("the daemon does not serve:\n" * join(problems, "\n"))
end

"""Take the exclusive lock on the open file `lock`; closing the file releases it."""
function flock_exclusive(lock::IOStream)::Nothing
    # 2 is LOCK_EX.
    ccall(:flock, Cint, (Cint, Cint), reinterpret(Cint, fd(lock)), Cint(2)) == 0 || error("flock failed: $(Libc.strerror())")
    return nothing
end

"""
Load what the daemon keeps warm, under the sync lock (a client syncs the tree only under it): the tree's package, the
packages of the preload environments but the GPU packages, then the startup code in `Main`. Revise loaded first, with
this package, so it tracks them all; the run's Revise gate needs the tree's package tracked. A GPU package loads at the first run that needs it, and the daemon keeps it.
"""
function load!()::Nothing
    lock = open(ENV["WARMD_SYNC_LOCK"], "a")
    flock_exclusive(lock)
    settings = SETTINGS[] = read_settings(ENV["WARMD_TREE"])
    load_durations!(ENV["WARMD_DURATIONS"])
    # A failure here fails the start: no run can serve without the package.
    Base.require(Base.PkgId(Base.UUID(TOML.parsefile(joinpath(settings.package, "Project.toml"))["uuid"]), settings.package_name))
    problems = preload(settings.preload, settings.gpu_packages)
    try
        include_string(Main, settings.startup, "warmd.toml startup")
    catch problem
        push!(problems, "the startup code failed: $(first(sprint(showerror, problem), 2000))")
    end
    settings.suite isa ItemSuite && make_skip_module!()
    # A run on a daemon without a package or an extension would differ from a cold run unseen.
    refuse_start([problems; extension_problems()], ENV["WARMD_START_PROBLEM"])
    # The lock kept the tree as the loads read it; the first gate compares each tracked file against these stamps.
    record_stamps!(settings.tree)
    close(lock)
    try
        normal_priority!()
    catch problem
        push!(START_FAULTS, "the daemon kept its start-up CPU priority, so this run's CPU use may read low: $(sprint(showerror, problem))")
        @error "the daemon keeps its start-up priority, so client runs compete with other work" exception = (problem, catch_backtrace())
    end
    return nothing
end

"""The request wrapper that DaemonMode runs for every client request."""
const WRAPPER = joinpath(dirname(@__DIR__), "src", "wrapper.jl")

"""Write the status file the client reads: hashes, pid, threads, supervision and the wrapper path."""
function write_status(path::AbstractString)::Nothing
    status = Dict("hash" => ENV["WARMD_HASH"], "code_hash" => ENV["WARMD_CODE_HASH"], "pid" => getpid(),
                  "threads" => Threads.nthreads(), "supervised" => ENV["WARMD_SUPERVISED"] == "1", "wrapper" => WRAPPER)
    open(io -> TOML.print(io, status), path * ".partial", "w")
    mv(path * ".partial", path; force = true)
    return nothing
end

"""Serve requests on the Unix socket until a client sends DaemonMode's end request, then exit 0."""
function serve()::Union{}
    socket = ENV["WARMD_SOCKET"]
    write_status(ENV["WARMD_STATUS"])
    println("warmd ready: hash $(ENV["WARMD_HASH"]) pid $(getpid()) threads $(Threads.nthreads()) socket $socket")
    flush(stdout)
    # The gate revises on its own terms, so DaemonMode gets no reviser.
    DaemonMode.serve_sync(socket, false, DaemonMode.noreviser; print_stack = true)
    hard_exit(0)
end
