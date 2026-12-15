"""The first reply line when the run goes on."""
const ACK_MARK = "\x1eWARMD-ACK"
"""The first reply line when the daemon exits for a cold restart; the reason follows."""
const REVISE_MARK = "\x1eWARMD-REVISE"

"""A client's request: run a script, or the suite, with the client's environment and arguments."""
struct Request
    kind::Symbol
    environment::Dict{String, String}
    script::String
    args::Vector{String}
end

"""
The request in the wrapper's `ARGS`: the kind (`run` or `test`), the count of environment entries, the
`KEY=VALUE` entries, the script (empty for `test`), then the script's arguments.
"""
function parse_request(args::AbstractVector{<:AbstractString})::Request
    start = firstindex(args)
    kind = Symbol(args[start])
    kind in (:run, :test) || error("warmd: unknown request kind $(repr(args[start]))")
    count = parse(Int, args[start + 1])
    script = start + 2 + count
    entries = args[(start + 2):(script - 1)]
    all(contains('='), entries) || error("warmd: an environment entry lacks '='")
    environment = Dict(String(key) => String(value) for (key, value) in (split(entry, '='; limit = 2) for entry in entries))
    return Request(kind, environment, args[script], args[(script + 1):end])
end

"""
The exit code of `job`. A script's `exit(code)` throws DaemonMode's `SystemExit`; another error prints with its
backtrace, in the latest world (its `showerror` methods may be newer than the daemon's), and gives 1.
"""
function job_exit_code(job::Task)::Int
    try
        return fetch(job)::Int
    catch problem
        problem isa TaskFailedException || rethrow()
        thrown = DaemonMode.script_exception(job.exception)
        thrown isa DaemonMode.SystemExit && return thrown.code
        Base.invokelatest(Base.display_error, stderr, Base.current_exceptions(job))
        return 1
    end
end

"""
Run `request` in `script_module`: the script (a path from the tree root, or absolute), or the tree's suite. The cwd is
the client's job directory. Returns the exit code.
"""
function perform(request::Request, script_module::Module)::Int
    request.kind === :test && return run_tests(SETTINGS[].suite, request.args, script_module)
    script = joinpath(SETTINGS[].tree, request.script)
    Core.eval(Base, :(PROGRAM_FILE = $script))
    Base.include(script_module, script)
    return 0
end

"""
End the children this process started after `before` (`child_pids()` as of the run's start) and that still run: a
`run(command; wait = false)` the script never waited for. Send SIGTERM, and SIGKILL to those alive after `grace` seconds.
Return how many it ended. A process that left its parent (a daemonized one) escapes.
"""
function end_leftover_children!(before::Vector{String}; grace::Real = 2)::Int
    leftover = parse.(Int, setdiff(child_pids(), before))
    alive(pid::Int)::Bool = ccall(:kill, Cint, (Cint, Cint), pid, 0) == 0
    foreach(pid -> ccall(:kill, Cint, (Cint, Cint), pid, Base.SIGTERM), leftover)
    deadline = time() + grace
    while time() < deadline && any(alive, leftover)
        sleep(0.05)
    end
    foreach(pid -> ccall(:kill, Cint, (Cint, Cint), pid, Base.SIGKILL), filter(alive, leftover))
    return length(leftover)
end

"""
End the process when the client leaves while `busy`, as during a load or a job: no API stops a running task, and nobody
reads its output.
"""
function watch_client(client::IO, busy::Threads.Atomic{Bool})::Task
    return @async begin
        try
            eof(client)
        catch
            # DaemonMode closed the connection after the reply.
        end
        busy[] && (journal("warmd: the client left a running job; exiting"); hard_exit(4))
    end
end

"""Set the arguments the script reads: its module's `ARGS`, which DaemonMode defines, and `Base.ARGS`."""
function set_arguments!(script_module::Module, args::Vector{String})::Nothing
    for bound in (getglobal(script_module, :ARGS)::Vector{String}, Base.ARGS)
        empty!(bound)
        append!(bound, args)
    end
    return nothing
end

"""
Serve one request and return its exit code.
Load the tree for the first request.
Apply pending edits for later requests and fail when Revise cannot apply them.
Send `REVISE_MARK` and restart if a device fails, a loaded dependency changes or an earlier revision threw mid-evaluation.
Run the job on a default thread with the client's environment, under the collector governor.
End leftover child processes and release memory before DaemonMode sends the exit code.
Fail the request if the job leaves an extension failed.
"""
function run_request(script_module::Module, args::AbstractVector{<:AbstractString})::Int
    request = parse_request(args)
    loaded = !isnothing(SETTINGS[])
    restart = loaded ? device_problem(DEVICE_PROBES) : nothing
    # Before the first load too: the start loaded warmd's dependencies.
    isnothing(restart) && (restart = dependency_problem(INSTALLED_SOURCES, Revise.manifest_file()))
    isnothing(restart) && (restart = HALF_REVISED[])
    if !isnothing(restart)
        print(stdout, REVISE_MARK, "\n", restart, "\n")
        journal("warmd: restarting cold: ", restart)
        hard_exit(3)
    end
    println(stdout, ACK_MARK)
    # DaemonMode points stdout at the client's socket for the run.
    client = stdout
    client isa Base.LibuvStream || error("warmd: stdout is a $(typeof(client)), not the client's socket")
    busy = Threads.Atomic{Bool}(true)
    watch_client(client, busy)
    # The load reads the daemon's environment: a client's would set what every later run's packages saw at their start.
    loaded || load_for_first_run()
    problem = loaded ? apply_edits(SETTINGS[].tree) : nothing
    if !isnothing(problem)
        println(stderr, "warmd: the run fails: ", problem)
        flush(stderr)
        busy[] = false
        return 1
    end
    saved, program, failed_before = copy(ENV), Base.PROGRAM_FILE, extension_problems()
    active_project = Base.ACTIVE_PROJECT[]
    children_before, ended = child_pids(), 0
    code = try
        merge!(ENV, request.environment)
        set_arguments!(script_module, request.args)
        Governor.governed() do
            job_exit_code(Threads.@spawn :default perform(request, script_module))
        end
    finally
        busy[] = false
        ended = end_leftover_children!(children_before)
        set_arguments!(script_module, String[])
        Core.eval(Base, :(PROGRAM_FILE = $program))
        foreach(key -> delete!(ENV, key), setdiff(keys(ENV), keys(saved)))
        merge!(ENV, saved)
        Base.ACTIVE_PROJECT[] == active_project || Base.set_active_project(active_project)
        release_memory()
    end
    ended > 0 && println(stderr, "warmd: ended ", ended, " process(es) the run left running")
    # The next request retries any extension that failed during this job.
    failed = setdiff(extension_problems(), failed_before)
    foreach(problem -> println(stderr, "warmd: the run fails: ", problem), failed)
    isempty(failed) || code != 0 || (code = 1)
    flush(stdout)
    flush(stderr)
    return code
end
