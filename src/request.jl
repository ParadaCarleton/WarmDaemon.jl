"""The first reply line when the run goes on."""
const ACK_MARK = "\x1eWARMD-ACK"
"""The first reply line when the daemon exits for a cold restart; the reason follows."""
const REVISE_MARK = "\x1eWARMD-REVISE"

"""
Time allowed for the job to end and the daemon to become quiet after the client disconnects.
If the wait expires, the daemon exits. The next job still pays for a cold start.
Only the job's main task receives an interrupt.
"""
const INTERRUPT_SECONDS = 300.0
"""
Time before the supervisor kills a daemon still serving a departed client.
Allow one more minute for the daemon to enforce its own limit.
"""
const KILL_SECONDS = INTERRUPT_SECONDS + 60
"""The job file: the supervisor reads it to find the client of the request the daemon serves. Set by `serve`."""
const JOB_PATH = Ref{Union{Nothing, String}}(nothing)
"""Cores of CPU time per second that a daemon with no job left uses at most (an idle one uses about 0.003)."""
const QUIET_CORES = 0.25
"""The exit code of a job that its departed client interrupted: the shell's code for SIGINT."""
const INTERRUPTED_CODE = 130
"""Whether the client of the running request left. Set by `watch_client`, cleared at the start of each request."""
const CLIENT_LEFT = Threads.Atomic{Bool}(false)
"""When the client left, from the monotonic clock."""
const LEFT_AT = Ref(UInt64(0))
"""The task of the running job, or `nothing` outside a job: during a load, or between requests."""
const JOB = Ref{Union{Task, Nothing}}(nothing)

"""The identity and lease of a client that supports watchdog cleanup."""
struct RequestClient
    pid::Int
    lease::String
end

"""A client's request: run a script or the suite with the client's environment and arguments."""
struct Request
    kind::Symbol
    client::Union{Nothing, RequestClient}
    environment::Dict{String, String}
    script::String
    args::Vector{String}
end

"""
Read the kind, environment entries, script and arguments. Take watchdog metadata from reserved environment entries.
Older clients omit both entries.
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
    pid_text = pop!(environment, "WARMD_CLIENT_PID", nothing)
    lease = pop!(environment, "WARMD_CLIENT_LEASE", nothing)
    client = if isnothing(pid_text) && isnothing(lease)
        nothing
    else
        pid = isnothing(pid_text) ? nothing : tryparse(Int, pid_text)
        (isnothing(pid) || pid <= 0) && error("warmd: bad client pid")
        (isnothing(lease) || !occursin(r"\A[0-9a-f]{32}\z", lease)) && error("warmd: bad client lease")
        RequestClient(pid, lease)
    end
    return Request(kind, client, environment, args[script], args[(script + 1):end])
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
        if CLIENT_LEFT[]  # nobody reads the reply, and its stream is closed
            journal_or_drop("warmd: the job ended after its client left: ", Base.invokelatest(sprint, showerror, thrown))
            return thrown isa InterruptException ? INTERRUPTED_CODE : 1
        end
        Base.invokelatest(Base.display_error, stderr, Base.current_exceptions(job))
        return 1
    end
end

"""
Run `work()` for `script` while one task compiles the GPU kernels that earlier runs of `script` launched.
The lists name types of the device packages, so load those first; the script would load them itself.
Save the kernels that `work` launches, also when it fails or is interrupted. Only a run that ends well shortens the list.
"""
function with_kernels_ahead(work::F, script::String, gpu_packages::AbstractVector{<:AbstractString})::Any where {F}
    ahead, passed = nothing, Set{String}()
    try
        if Kernels.has_kernels(script) && !job_without_gpu()
            foreach(Base.require, filter(!isnothing, Base.identify_package.(gpu_packages)))
            ahead = Base.invokelatest(Kernels.compile_ahead, [script])
        end
        result = Base.ScopedValues.with(work, Kernels.ITEM => script)
        push!(passed, script)
        return result
    finally
        Kernels.stop!(ahead)
        built = Kernels.finish!(ahead)
        waits = Base.invokelatest(Kernels.slow_launches)
        Base.invokelatest(Kernels.record!, passed)
        # The stream of a client that left is closed.
        if !CLIENT_LEFT[]
            built > 0 && println("WARMD-KERNELS compiled $built GPU kernels ahead of the script")
            foreach(println, waits)
        end
    end
end

"""
Run `request` in `script_module`: the script (a path from the tree root, or absolute), or the tree's suite. The cwd is
the client's job directory. A script's run ends with its usage report (`Usage`), which the client prints. The journal takes the
report of a client that left. Returns the exit code.
"""
function perform(request::Request, script_module::Module)::Int
    request.kind === :test && return run_tests(SETTINGS[].suite, request.args, script_module)
    script = joinpath(SETTINGS[].tree, request.script)
    Core.eval(Base, :(PROGRAM_FILE = $script))
    path = Usage.REPORT_PATH[]::String
    try
        Usage.with_report(path) do report
            own = Usage.sources(SETTINGS[].tree, Base.active_project(), script)
            Usage.reported(report, own; sample = Usage.samples_threads(script)) do
                with_kernels_ahead(() -> Base.include(script_module, script), request.script, SETTINGS[].gpu_packages)
            end
        end
    finally
        CLIENT_LEFT[] && isfile(path) && journal_or_drop("warmd: usage of the stopped job ", request.script, ":\n", read(path, String))
    end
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
Try to send `InterruptException` to a job with a nonempty queue field.
Return true if the job is done or the scheduler accepted the exception.
The scheduler throws an error for a job that woke or ended since the check of its queue.
"""
function interrupt_job!(job::Union{Task, Nothing})::Bool
    job isa Task || return false
    istaskdone(job) && return true
    job.queue === nothing && return false
    try
        schedule(job, InterruptException(); error = true)
    catch problem
        problem isa ErrorException || rethrow()
        return istaskdone(job)
    end
    return true
end

"""
Check for one window below `cores` CPU seconds per second.
Require the entire window to fit within `seconds` of the monotonic start time.
"""
function await_quiet(since::Integer; seconds::Real = INTERRUPT_SECONDS, cores::Real = QUIET_CORES, window::Real = 1.0)::Bool
    while true
        started = time_ns()
        (started - since) / 1e9 + window < seconds || return false
        cpu_before = process_cpu_seconds()
        sleep(window)
        finished = time_ns()
        (finished - since) / 1e9 < seconds || return false
        (process_cpu_seconds() - cpu_before) / ((finished - started) / 1e9) < cores && return true
    end
end

"""Check for client EOF or a connection reset. Propagate other read failures."""
function client_disconnected(client::IO)::Bool
    try
        return eof(client)
    catch problem
        problem isa EOFError && return true
        problem isa Base.IOError && problem.code == Base.UV_ECONNRESET && return true
        rethrow()
    end
end

"""
Poll for a waiting job and interrupt it.
Return true if the interrupt was sent, the job finished, or the request ended.
Stop polling `seconds` after `since`, from the monotonic clock.
"""
function interrupt_when_waiting!(current_job::JobReader, busy::Threads.Atomic{Bool}, since::Integer;
                                 seconds::Real = INTERRUPT_SECONDS)::Bool where {JobReader <: Function}
    while busy[]
        (time_ns() - since) / 1e9 < seconds || return false
        interrupt_job!(current_job()) && return true
        sleep(0.01)
    end
    return true
end

"""Write the reason for retiring an abandoned request and exit with code 4."""
function exit_abandoned_request(reason::AbstractString)::Union{}
    try
        journal("warmd: ", reason)
    finally
        hard_exit(4)
    end
end

"""Wait for leftover Julia tasks to become quiet before serving another client."""
function await_abandoned_quiet!()::Nothing
    if CLIENT_LEFT[] && !await_quiet(LEFT_AT[])
        exit_abandoned_request("the job left work running that did not end in $INTERRUPT_SECONDS s; exiting")
    end
    return nothing
end

"""
Wait for the client to disconnect.
Exit the daemon if the request still loads the tree.
For a busy request, look for a waiting job to interrupt.
Allow `INTERRUPT_SECONDS` for the request to end and clean up.
Exit the daemon if that takes too long.
"""
function watch_client(client::IO, busy::Threads.Atomic{Bool}, loading::Threads.Atomic{Bool})::Task
    return @async begin
        disconnected = try
            client_disconnected(client)
        catch problem
            busy[] || return
            exit_abandoned_request("the client monitor failed; exiting: $(sprint(showerror, problem))")
        end
        disconnected && busy[] || return
        since = time_ns()
        LEFT_AT[] = since
        CLIENT_LEFT[] = true
        loading[] && exit_abandoned_request("the client left during the load; exiting")
        journal_or_drop("warmd: the client left a running job; interrupting it")
        interrupted = try
            interrupt_when_waiting!(() -> JOB[], busy, since)
        catch problem
            exit_abandoned_request("could not interrupt the job; exiting: $(sprint(showerror, problem))")
        end
        remaining = INTERRUPT_SECONDS - (time_ns() - since) / 1e9
        ended = !busy[] || (remaining > 0 && timedwait(() -> !busy[], remaining) === :ok)
        if !interrupted || !ended
            exit_abandoned_request("the job did not end and leave the daemon quiet in $INTERRUPT_SECONDS s; exiting")
        end
        journal_or_drop("warmd: the job ended; the daemon stays")
    end
end

"""
Return `work()`, with the job file naming `client_pid`, its `lease`, and `KILL_SECONDS` meanwhile. The supervisor kills
the daemon once that client has been gone that long and the file remains.
"""
function with_job_file(work::Function, path::AbstractString, client_pid::Integer, lease::AbstractString)::Int
    open(io -> TOML.print(io, Dict("client_pid" => client_pid, "lease" => lease, "kill_seconds" => KILL_SECONDS)), path * ".partial", "w")
    mv(path * ".partial", path; force = true)
    try
        return work()
    finally
        rm(path; force = true)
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

"""Size from which the daemon names a constant or typed global that keeps its value after the run."""
const KEPT_GLOBAL_BYTES = 64 * 2^20

"""A global that keeps its value after the run: a constant, or a typed global that cannot hold `nothing`."""
const KeptBinding = @NamedTuple{name::Symbol, value::Any}

"""The name of a kept global and the size of the objects reachable from it."""
const KeptGlobal = @NamedTuple{name::Symbol, bytes::Int}

"""
Set the globals of `script_module` and its submodules to `nothing`, and return the globals that keep their value.
Julia frees no module (julia#48711): `Base` and `Core` keep every module that uses them, and a method keeps its module.
So a run's globals stay in the daemon unless they are cleared.
Call it in the latest world (`Base.invokelatest`): the run's globals are newer than the request.
"""
function clear_globals!(script_module::Module)::Vector{KeptBinding}
    kept = KeptBinding[]
    clear_owned_globals!(kept, script_module, "")
    return kept
end

"""Clear globals owned by `script_module`. Use `prefix` for the names of kept values."""
function clear_owned_globals!(kept::AbstractVector{KeptBinding}, script_module::Module,
                              prefix::AbstractString)::Nothing
    for name in names(script_module; all = true)
        # `eval` and `include` hold the module itself.
        (name in (:eval, :include) || !isdefinedglobal(script_module, name)) && continue
        Base.binding_module(script_module, name) === script_module || continue
        if !isconst(script_module, name) && Nothing <: Core.get_binding_type(script_module, name)
            setglobal!(script_module, name, nothing)
            continue
        end
        value = getglobal(script_module, name)
        if value isa Module
            if value !== script_module && parentmodule(value) === script_module && nameof(value) === name
                clear_owned_globals!(kept, value, string(prefix, name, '.'))
            end
        elseif !(value isa Type)
            push!(kept, (; name = Symbol(prefix, name), value))
        end
    end
    return nothing
end

"""
The globals of `kept` that reach `floor` bytes or more, with their sizes.
Call it after the release: the size walk allocates a table of every object it reaches.
"""
function large_globals(kept::AbstractVector{KeptBinding}, floor::Integer)::Vector{KeptGlobal}
    measured = KeptGlobal[(; binding.name, bytes = Base.summarysize(binding.value; exclude = Union{Module, DataType, Core.TypeName, Core.MethodInstance}))
                          for binding in kept]
    return filter(global_info -> global_info.bytes >= floor, measured)
end

"""Describe a retained binding and the approximate size of its reachable objects."""
function kept_global_line(global_info::KeptGlobal)::String
    mib = round(Int, global_info.bytes / 2^20)
    return "warmd: the run leaves constant or typed global `$(global_info.name)` ($mib MiB reachable). Use a plain global to clear that binding after the run."
end

"""
Serve one request and return its exit code.
Load the tree for the first request.
Apply pending edits for later requests and fail when Revise cannot apply them.
Send `REVISE_MARK` and restart if a device fails, a loaded dependency changes or an earlier revision threw mid-evaluation.
Turn off a compile trace left on (`stop_left_trace!`); restart if its pipe stops answering.
Name the client in the job file until the request ends (`with_job_file`).
Run the job on a default thread with the client's environment, under the collector governor.
End leftover child processes, delete the methods the run gave to other modules (`delete_lent_methods!`), clear the run's globals
(`clear_globals!`) and release memory before DaemonMode sends the exit code.
Fail the request if the job leaves an extension failed.
"""
function run_request(script_module::Module, args::AbstractVector{<:AbstractString})::Int
    request = parse_request(args)
    client = request.client
    isnothing(client) && return serve_request(request, script_module)
    return with_job_file(JOB_PATH[]::String, client.pid, client.lease) do
        serve_request(request, script_module)
    end
end

"""Check whether the separate client process still holds this request's lease."""
function client_holds_lease(path::AbstractString, token::AbstractString)::Bool
    lease = try
        open(path, "r")
    catch problem
        problem isa SystemError && problem.errnum == Libc.ENOENT && return false
        rethrow()
    end
    try
        read(lease, String) == token || return false
        # LOCK_SH | LOCK_NB. A matching lease is active while its exclusive lock blocks us.
        ccall(:flock, Cint, (Cint, Cint), reinterpret(Cint, fd(lease)), Cint(1 | 4)) == 0 && return false
        errno = Libc.errno()
        errno == Libc.EAGAIN && return true
        throw(SystemError("checking client lease", errno))
    finally
        close(lease)
    end
end

"""Lock the tree before acknowledging the request, and keep it locked until cleanup ends."""
function serve_request(request::Request, script_module::Module)::Int
    return open(ENV["WARMD_SYNC_LOCK"], "a") do sync_lock
        flock_exclusive(sync_lock)
        client = request.client
        if !isnothing(client) && !client_holds_lease(joinpath(dirname(JOB_PATH[]::String), "client.lease"), client.lease)
            return INTERRUPTED_CODE
        end
        run_on_tree(request, script_module)
    end
end

"""Load or revise the locked tree, run the request, and clean up before returning."""
function run_on_tree(request::Request, script_module::Module)::Int
    loaded = !isnothing(SETTINGS[])
    restart = RESTART_REASON[]
    isnothing(restart) && loaded && (restart = device_problem(DEVICE_PROBES))
    # Before the first load too: the start loaded warmd's dependencies.
    isnothing(restart) && (restart = dependency_problem(INSTALLED_SOURCES, Revise.manifest_file()))
    isnothing(restart) && (restart = preference_problem())
    isnothing(restart) && (restart = stop_left_trace!())
    isnothing(restart) && loaded && (restart = Governor.kept_memory_problem())
    if !isnothing(restart)
        # A closed client or a full journal must not keep this daemon alive.
        try
            print(stdout, REVISE_MARK, "\n", restart, "\n")
            journal("warmd: restarting cold: ", restart)
        finally
            hard_exit(3)
        end
    end
    println(stdout, ACK_MARK)
    # DaemonMode points stdout at the client's socket for the run.
    client = stdout
    client isa Base.LibuvStream || error("warmd: stdout is a $(typeof(client)), not the client's socket")
    busy, loading = Threads.Atomic{Bool}(true), Threads.Atomic{Bool}(!loaded)
    CLIENT_LEFT[] = false
    watch_client(client, busy, loading)
    # The load reads the daemon's environment: a client's would set what every later run's packages saw at their start.
    loaded || load_for_first_run()
    loading[] = false
    children_before = child_pids()  # before the edits, whose code can start a process too
    problem = if loaded
        settings_problem = reread_test_settings!(SETTINGS[])
        isnothing(settings_problem) ? apply_edits(SETTINGS[].tree) : settings_problem
    end
    if CLIENT_LEFT[] || !isnothing(problem)
        try
            end_leftover_children!(children_before)
            await_abandoned_quiet!()
        catch failure
            CLIENT_LEFT[] || rethrow()
            exit_abandoned_request("cleanup after the client left failed; exiting: $(Base.invokelatest(sprint, showerror, failure))")
        finally
            busy[] = false
        end
        if CLIENT_LEFT[]
            isnothing(problem) || journal_or_drop("warmd: the abandoned request failed before the job: ", problem)
            return INTERRUPTED_CODE
        end
        println(stderr, "warmd: the run fails: ", problem)
        flush(stderr)
        return 1
    end
    saved, program, failed_before = copy(ENV), Base.PROGRAM_FILE, extension_problems()
    active_project = Base.ACTIVE_PROJECT[]
    ended, kept = 0, KeptGlobal[]
    script_run = ScriptRun(script_module)
    # Test items keep their modules for the next run, and so their methods.
    keeps_methods = request.kind === :test && SETTINGS[].suite isa ItemSuite
    code = try
        # The GPU-lane decision depends on which HyperQueue variables the client omits.
        for key in ("HQ_JOB_ID", "HQ_RESOURCE_REQUEST_gpus")
            haskey(request.environment, key) || delete!(ENV, key)
        end
        merge!(ENV, request.environment)
        set_arguments!(script_module, request.args)
        Governor.governed() do
            JOB[] = Base.ScopedValues.with(SCRIPT_RUN => script_run) do
                Threads.@spawn :default begin
                    CLIENT_LEFT[] ? INTERRUPTED_CODE : perform(request, script_module)
                end
            end
            job_exit_code(JOB[])
        end
    finally
        JOB[] = nothing
        # A client that stays gets no exit for its own end; one that left keeps the daemon busy until it is clean.
        CLIENT_LEFT[] || (busy[] = false)
        try
            # First, so that a run that breaks a later step still loses its methods.
            unclear = keeps_methods ? nothing : Base.invokelatest(delete_lent_methods!, script_run)
            isnothing(unclear) || (RESTART_REASON[] = unclear)
            ended = end_leftover_children!(children_before)
            set_arguments!(script_module, String[])
            Core.eval(Base, :(PROGRAM_FILE = $program))
            foreach(key -> delete!(ENV, key), setdiff(keys(ENV), keys(saved)))
            merge!(ENV, saved)
            Base.ACTIVE_PROJECT[] == active_project || Base.set_active_project(active_project)
            bindings = Base.invokelatest(clear_globals!, script_module)
            release_memory()
            kept = Base.invokelatest(large_globals, bindings, KEPT_GLOBAL_BYTES)
            await_abandoned_quiet!()
        catch problem
            CLIENT_LEFT[] || rethrow()
            exit_abandoned_request("cleanup after the client left failed; exiting: $(Base.invokelatest(sprint, showerror, problem))")
        finally
            busy[] = false
        end
    end
    # The next request retries any extension that failed during this job.
    failed = setdiff(extension_problems(), failed_before)
    isempty(failed) || code != 0 || (code = 1)
    if CLIENT_LEFT[]
        ended > 0 && journal("warmd: ended ", ended, " process(es) the run left running")
        foreach(global_info -> journal(kept_global_line(global_info)), kept)
        foreach(problem -> journal("warmd: the run fails: ", problem), failed)
        return code
    end
    ended > 0 && println(stderr, "warmd: ended ", ended, " process(es) the run left running")
    foreach(global_info -> println(stderr, kept_global_line(global_info)), kept)
    foreach(problem -> println(stderr, "warmd: the run fails: ", problem), failed)
    flush(stdout)
    flush(stderr)
    return code
end
