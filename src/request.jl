"""The first argument of every request; a client of another version gets an error that names both."""
const PROTOCOL = "warmd-1"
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
The request in the wrapper's `ARGS`: the protocol, the kind (`run` or `test`), the count of environment entries, the
`KEY=VALUE` entries, the script (empty for `test`), then the script's arguments.
"""
function parse_request(args::Vector{String})::Request
    (length(args) >= 4 && args[1] == PROTOCOL) || error("warmd: a request of another protocol ($(repr(first(args, 1)))); this daemon speaks $PROTOCOL")
    kind = Symbol(args[2])
    kind in (:run, :test) || error("warmd: unknown request kind $(repr(args[2]))")
    count = parse(Int, args[3])
    entries = args[4:(3 + count)]
    all(contains('='), entries) || error("warmd: an environment entry lacks '='")
    environment = Dict(String(key) => String(value) for (key, value) in (split(entry, '='; limit = 2) for entry in entries))
    return Request(kind, environment, args[4 + count], args[(5 + count):end])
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
    isfile(script) || (println(stderr, "warmd: no script $script"); return 66)
    Core.eval(Base, :(PROGRAM_FILE = $script))
    Base.include(script_module, script)
    return 0
end

"""End the process when the client leaves while `job` runs: no API stops a running task, and nobody reads its output."""
function watch_client(client::IO, job::Task)::Task
    return @async begin
        try
            eof(client)
        catch
            # DaemonMode closed the connection after the reply.
        end
        istaskdone(job) || (println(JOURNAL[], "warmd: the client left a running job; exiting"); hard_exit(4))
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
Serve one request from the wrapper that DaemonMode runs in `script_module`; return its exit code. Revise first: a
failure sends `REVISE_MARK` and exits for a cold restart. The job runs on a default thread with the client's environment;
memory goes back to the OS before DaemonMode sends the exit code. A job that leaves an extension failed fails.
"""
function run_request(script_module::Module, args::Vector{String})::Int
    request = parse_request(args)
    verdict = revise_gate(SETTINGS[].tree)
    if !isnothing(verdict.restart)
        print(stdout, REVISE_MARK, "\n", verdict.restart, "\n")
        println(JOURNAL[], "warmd: revision failed; restarting cold: ", verdict.restart)
        hard_exit(3)
    end
    println(stdout, ACK_MARK)
    isempty(verdict.dropped) || println(stderr, "warmd: rebuilt the cached test modules, which named types Revise replaced:\n  ", join(first(verdict.dropped, 5), "\n  "))
    foreach(fault -> println(stderr, "warmd: ", fault), START_FAULTS)
    # DaemonMode points stdout at the client's socket for the run.
    client = stdout
    client isa Base.LibuvStream || error("warmd: stdout is a $(typeof(client)), not the client's socket")
    saved, program, failed_before = copy(ENV), Base.PROGRAM_FILE, extension_problems()
    code = try
        merge!(ENV, request.environment)
        set_arguments!(script_module, request.args)
        job = Threads.@spawn :default perform(request, script_module)
        watch_client(client, job)
        job_exit_code(job)
    finally
        set_arguments!(script_module, String[])
        Core.eval(Base, :(PROGRAM_FILE = $program))
        foreach(key -> delete!(ENV, key), setdiff(keys(ENV), keys(saved)))
        merge!(ENV, saved)
        release_memory()
    end
    # A package the job loaded triggered the extension, so the job ran without it; the next gate restarts the daemon.
    failed = setdiff(extension_problems(), failed_before)
    foreach(problem -> println(stderr, "warmd: the run fails: ", problem), failed)
    isempty(failed) || code != 0 || (code = 1)
    flush(stdout)
    flush(stderr)
    return code
end
