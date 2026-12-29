using Base.ScopedValues: with
using DaemonMode: DaemonMode
using Supposition: Data, @check

const CLIENT_LEASE = repeat("a", 32)

@testset "a request parses into its kind, client, environment, script and arguments" begin
    fields = ["run", "4", "A=1", "B=x=y", "WARMD_CLIENT_PID=41", "WARMD_CLIENT_LEASE=$CLIENT_LEASE", "s.jl", "a", ""]
    for args in (fields, view(SubString.(fields), :))
        request = W.parse_request(args)
        @test request.kind === :run
        @test request.client.pid == 41
        @test request.client.lease == CLIENT_LEASE
        @test request.environment == Dict("A" => "1", "B" => "x=y")
        @test request.script == "s.jl"
        @test request.args == ["a", ""]
    end
    old_request = W.parse_request(["test", "0", "", "a_tests.jl"])
    @test isnothing(old_request.client) && old_request.args == ["a_tests.jl"]
    @test_throws "unknown request kind" W.parse_request(["exec", "0", "s.jl"])
    @test_throws "lacks '='" W.parse_request(["run", "1", "A", "s.jl"])
    @test_throws "bad client pid" W.parse_request(["run", "2", "WARMD_CLIENT_PID=0", "WARMD_CLIENT_LEASE=$CLIENT_LEASE", "s.jl"])
    @test_throws "bad client lease" W.parse_request(["run", "1", "WARMD_CLIENT_PID=41", "s.jl"])
end

@testset "the job file names the client until the request ends" begin
    path = tempname()
    expected = Dict("client_pid" => 41, "lease" => CLIENT_LEASE, "kill_seconds" => W.KILL_SECONDS)
    @test W.with_job_file(() -> W.TOML.parsefile(path) == expected ? 7 : 0, path, 41, CLIENT_LEASE) == 7
    @test !ispath(path) && !ispath(path * ".partial")
    @test_throws "asked to fail" W.with_job_file(() -> error("asked to fail"), path, 41, CLIENT_LEASE)
    @test !ispath(path)
    @test W.INTERRUPT_SECONDS == 300
    @test W.KILL_SECONDS == W.INTERRUPT_SECONDS + 60
end

@testset "any request survives its argument list" begin
    keys = Data.Text(Data.Characters(); min_len = 1, max_len = 8) |> Data.filter(key -> !occursin('=', key))
    texts = Data.Text(Data.Characters(); max_len = 8)
    @check max_examples = 300 function round_trip(environment = Data.Vectors(Data.Pairs(keys, texts); max_size = 4), script = texts, args = Data.Vectors(texts; max_size = 4))
        entries = Dict(environment)
        request = W.parse_request(["run", string(length(entries)), ["$key=$value" for (key, value) in entries]..., script, args...])
        request.environment == entries && request.script == script && request.args == args
    end
end

@testset "a job's exit code" begin
    @test W.job_exit_code(Threads.@spawn 0) == 0
    @test W.job_exit_code(Threads.@spawn throw(DaemonMode.SystemExit(3))) == 3
    @test W.job_exit_code(Threads.@spawn throw(LoadError("s.jl", 1, DaemonMode.SystemExit(4)))) == 4
    path = tempname()
    code = open(io -> redirect_stderr(() -> W.job_exit_code(Threads.@spawn error("asked to fail")), io), path, "w")
    @test code == 1
    @test occursin("asked to fail", read(path, String))
end

"""Use one worker until the test releases it or ten seconds pass."""
function spin_for_interrupt_test(stop::Threads.Atomic{Bool})::Nothing
    started = time_ns()
    while !stop[] && time_ns() - started < 10_000_000_000
        GC.safepoint()
    end
    return nothing
end

@testset "a job that waits takes an interrupt; one that computes does not" begin
    waiting = Threads.@spawn take!(Channel{Int}(0))
    @test timedwait(() -> waiting.queue !== nothing, 10) === :ok
    @test W.interrupt_job!(waiting)
    @test timedwait(() -> istaskdone(waiting), 10) === :ok
    @test istaskfailed(waiting) && waiting.result isa InterruptException
    @test W.interrupt_job!(waiting)  # an ended job needs none
    @test !W.interrupt_job!(nothing)  # a load has no job
    if Threads.nthreads() > 1
        stop = Threads.Atomic{Bool}(false)
        computing = Threads.@spawn spin_for_interrupt_test(stop)
        try
            @test timedwait(() -> istaskstarted(computing), 5) === :ok
            @test !W.interrupt_job!(computing)
        finally
            stop[] = true
            wait(computing)
        end
    end
end

@testset "a job that computes takes the interrupt when it next waits" begin
    if Threads.nthreads() > 1
        stop, busy = Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(true)
        # A `Condition` rejects a job that wakes on another thread than it slept on. A timer takes any thread.
        job = Threads.@spawn (spin_for_interrupt_test(stop); sleep(60))
        @test timedwait(() -> istaskstarted(job), 5) === :ok
        @test !W.interrupt_when_waiting!(() -> job, busy, time_ns(); seconds = 0.2)
        polls = Threads.Atomic{Int}(0)
        interrupt = Threads.@spawn W.interrupt_when_waiting!(() -> (Threads.atomic_add!(polls, 1); job), busy, time_ns(); seconds = 10)
        @test timedwait(() -> polls[] > 0, 5; pollint = 0.001) === :ok
        stop[] = true
        @test fetch(interrupt)
        @test timedwait(() -> istaskdone(job), 10) === :ok && job.result isa InterruptException
    end
    # A request without a job yet, and one that ends by itself.
    @test !W.interrupt_when_waiting!(() -> nothing, Threads.Atomic{Bool}(true), time_ns(); seconds = 0.05)
    @test W.interrupt_when_waiting!(() -> nothing, Threads.Atomic{Bool}(false), time_ns(); seconds = 0.05)
    disconnected = time_ns() - UInt64(2_000_000_000)
    @test !W.interrupt_when_waiting!(() -> error("expired monitor polled the job"),
                                     Threads.Atomic{Bool}(true), disconnected; seconds = 1)
end

@testset "interrupts that land as a job wakes leave the scheduler intact" begin
    # The check of the wait queue and the `schedule` are two steps; a timer that fires between them is the race.
    for _ in 1:300
        job = Threads.@spawn begin
            try
                sleep(rand() / 100)
            catch problem
                problem isa InterruptException || rethrow()
            end
            0
        end
        sleep(rand() / 100)
        try
            W.interrupt_job!(job)
        catch problem
            @test occursin("not runnable", sprint(showerror, problem))  # the scheduler refused the second wakeup
        end
        @test timedwait(() -> istaskdone(job), 10) === :ok
        @test fetch(job) == 0
    end
end

@testset "a job that its departed client interrupted ends silently with code 130" begin
    saved, log = W.JOURNAL[], IOBuffer()
    W.JOURNAL[] = log
    W.CLIENT_LEFT[] = true
    try
        waiting = Threads.@spawn take!(Channel{Int}(0))
        @test timedwait(() -> waiting.queue !== nothing, 10) === :ok
        @test W.interrupt_job!(waiting)
        errors = tempname()
        code = open(io -> redirect_stderr(() -> W.job_exit_code(waiting), io), errors, "w")
        @test code == W.INTERRUPTED_CODE == 130
        @test isempty(read(errors, String))
        @test occursin("the job ended after its client left: InterruptException", String(take!(log)))
        @test W.job_exit_code(Threads.@spawn throw(DaemonMode.SystemExit(3))) == 3
        @test W.job_exit_code(Threads.@spawn error("cleanup failed")) == 1
        @test occursin("the job ended after its client left: cleanup failed", String(take!(log)))
    finally
        W.CLIENT_LEFT[] = false
        W.JOURNAL[] = saved
    end
end

@testset "a full journal does not prevent the monitor from interrupting a job" begin
    if Sys.islinux()
        saved_journal, saved_job, left_at, client_left = W.JOURNAL[], W.JOB[], W.LEFT_AT[], W.CLIENT_LEFT[]
        full = open("/dev/full", "w")
        waiting = Threads.@spawn take!(Channel{Int}(0))
        busy = Threads.Atomic{Bool}(true)
        monitor = nothing
        try
            @test timedwait(() -> waiting.queue !== nothing, 10) === :ok
            W.JOURNAL[], W.JOB[] = full, waiting
            try
                monitor = W.watch_client(IOBuffer(), busy, Threads.Atomic{Bool}(false))
                @test timedwait(() -> istaskdone(waiting), 5) === :ok
                @test istaskfailed(waiting) && W.job_exit_code(waiting) == W.INTERRUPTED_CODE
            finally
                busy[] = false
                isnothing(monitor) || wait(monitor)
            end
        finally
            W.JOURNAL[], W.JOB[], W.LEFT_AT[] = saved_journal, saved_job, left_at
            W.CLIENT_LEFT[] = client_left
            W.interrupt_job!(waiting)
            try
                close(full)
            catch problem
                problem isa SystemError || rethrow()
            end
        end
    end
end

@testset "the daemon is quiet when no task computes, and not while one does" begin
    @test W.await_quiet(time_ns(); seconds = 30, window = 0.5)
    if Threads.nthreads() > 1
        stop = Threads.Atomic{Bool}(false)
        computing = Threads.@spawn spin_for_interrupt_test(stop)
        try
            @test timedwait(() -> istaskstarted(computing), 5) === :ok
            @test !W.await_quiet(time_ns(); seconds = 1, window = 0.5)
        finally
            stop[] = true
            wait(computing)
        end
    end
    @test W.await_quiet(time_ns(); seconds = 30, window = 0.5)
end

@testset "a quiet sample needs enough time before the cancellation deadline" begin
    @test !W.await_quiet(time_ns(); seconds = 0, window = 0.1)
    @test !W.await_quiet(time_ns(); seconds = 0.05, window = 0.1)
end

struct FailedClientRead{Problem <: Exception} <: IO
    problem::Problem
end

Base.eof(io::FailedClientRead) = throw(io.problem)

@testset "a client disconnect is distinct from another monitor failure" begin
    @test W.client_disconnected(IOBuffer())
    @test !W.client_disconnected(IOBuffer("message"))
    @test W.client_disconnected(FailedClientRead(Base.IOError("reset", Base.UV_ECONNRESET)))
    @test_throws ErrorException W.client_disconnected(FailedClientRead(ErrorException("monitor failed")))
end

@testset "the client's environment and arguments leave with the run" begin
    # `run_request` needs a client socket; this checks the restore that wraps every run.
    script_module = Module(:Script)
    Core.eval(script_module, :(ARGS = String[]))
    W.set_arguments!(script_module, ["a", "b"])
    @test getglobal(script_module, :ARGS) == ["a", "b"] && Base.ARGS == ["a", "b"]
    W.set_arguments!(script_module, String[])
    @test isempty(getglobal(script_module, :ARGS)) && isempty(Base.ARGS)
end

@testset "a run's plain globals are freed; its constants and typed globals stay and are measured" begin
    script_module = Module()
    # A method keeps its module alive, as in most scripts.
    held = Base.include_string(script_module, """
        plain = zeros(2^17)
        typed::AbstractVector = zeros(2^17)
        nullable::Union{Nothing, AbstractVector} = zeros(2^17)
        const constant = zeros(2^17)
        total() = sum(plain)
        WeakRef(plain)
        """)
    kept = Base.invokelatest(W.clear_globals!, script_module)
    GC.gc(true)
    @test held.value === nothing
    @test isnothing(Base.invokelatest(getglobal, script_module, :plain))
    @test isnothing(Base.invokelatest(getglobal, script_module, :nullable))
    @test Set(global_info.name for global_info in W.large_globals(kept, 2^20)) == Set([:typed, :constant])
    @test W.kept_global_line((name = :constant, bytes = 72 * 2^20)) ==
          "warmd: the run leaves constant or typed global `constant` (72 MiB reachable). Use a plain global to clear that binding after the run."
end

@testset "clearing the run leaves re-exported globals in their owning module" begin
    source = Module()
    shared = Ref(1)
    Core.eval(source, :(shared = $shared))
    script_module = Module()
    Core.eval(script_module, :(const Source = $source))
    Base.include_string(script_module, "import .Source: shared\nexport shared\nlocal_data = Ref(2)\n")
    @test :shared in Base.invokelatest(names, script_module; all = true)
    @test isempty(Base.invokelatest(W.clear_globals!, script_module))
    @test Base.invokelatest(getglobal, source, :shared) === shared
    @test Base.invokelatest(getglobal, script_module, :shared) === shared
    @test isnothing(Base.invokelatest(getglobal, script_module, :local_data))
end

@testset "clearing a run reaches its submodules and leaves external modules alone" begin
    script_module = Module()
    external = Module()
    Core.eval(external, :(cache = Ref(1)))
    Core.eval(script_module, :(const External = $external))
    held = Base.include_string(script_module, """
        module Nested
        cache = zeros(2^17)
        const retained = zeros(2^17)
        end
        const Alias = Nested
        WeakRef(Nested.cache)
        """)
    kept = Base.invokelatest(W.clear_globals!, script_module)
    GC.gc(true)
    @test held.value === nothing
    @test Base.invokelatest(getglobal, external, :cache)[] == 1
    @test count(global_info -> global_info.name === Symbol("Nested.retained"), kept) == 1
end

@testset "a run's methods for other modules end with the run; its own functions stay" begin
    @test W.described_type(Type{String}) === String
    @test W.described_type(Base.unwrap_unionall(Type{T} where {T<:AbstractVector})) isa TypeVar
    package = Core.eval(Main, :(module Lender
        plain(x) = "package"
        caller(x) = plain(x)
        keyword(x; scale = 1) = x * scale
        evaluated(x) = "package"
        patched(x) = "package"
        deleted(x) = "package"
        twice(x) = "package"
        struct Point; a::Int; end
        struct Box{T}; a::T; end
    end))
    script_module = Module()
    isdefined(script_module, :include) || Core.eval(script_module, :(include(path) = Base.include($script_module, path)))
    called = (name::Symbol, arguments::Any...; keywords...) ->
        Base.invokelatest(getglobal(package, name), arguments...; keywords...)
    @test !applicable(called, "caller", 1)
    @test called(:caller, 1) == "package"
    script_run = W.ScriptRun(script_module)
    mktempdir() do folder
        script, stand_in = joinpath(folder, "script.jl"), joinpath(folder, "stand_in.jl")
        patch, late = joinpath(folder, "patch.jl"), joinpath(folder, "late.jl")
        write(stand_in, "@eval Main.Lender evaluated(x) = \"run\"\n")
        write(patch, "patched(x) = \"run\"\n")
        write(late, "loaded() = 1\n")
        write(script, """
            include("stand_in.jl")
            import Main.Lender
            require(path) = Base.include(Lender, path)  # the loader's name
            require("$patch")
            Lender.plain(x) = "run"
            Lender.keyword(x; scale = 5) = -x * scale
            Lender.twice(x) = "first"
            Lender.twice(x) = "second"
            Lender.deleted(x) = "run"
            Base.delete_method(which(Lender.deleted, (Int,)))
            Lender.Point(text::String) = Lender.Point(length(text))
            Lender.Box{T}(::Nothing) where {T} = Lender.Box{T}(zero(T))
            Core.kwcall(::NamedTuple{(:warmd_probe,)}) = :raw_keyword
            struct Mine end
            own(x; scale = 2) = x * scale
            (::Mine)(x) = x
            (::Union{Mine, Lender.Point})() = :run
            """)
        with(() -> fetch(Threads.@spawn Base.include(script_module, script)), W.SCRIPT_RUN => script_run)
        Base.include(script_module, late)  # outside the scope
        @test script_run.files.value == Set(Symbol.([script, stand_in, patch]))
    end
    @test [called(name, 1) for name in (:caller, :evaluated, :patched, :twice, :deleted)] == ["run", "run", "run", "second", "package"]
    @test Base.invokelatest(() -> package.Point(1)()) === :run
    @test Base.invokelatest(Core.kwcall, (warmd_probe = true,)) === :raw_keyword
    @test called(:keyword, 1) == -5 && called(:keyword, 1; scale = 2) == -2 && called(:Point, "abc").a == 3
    @test all(isempty, W.given_methods(W.ScriptRun(script_module)))
    # Regression: a rule compiled against a run's method outlived the method.
    seen = String[]
    """Record the caller's result after cleanup."""
    function see_caller()::Nothing
        push!(seen, package.caller(1))
        return nothing
    end
    previous_hooks = copy(W.CODE_CHANGE_HOOKS)
    push!(W.CODE_CHANGE_HOOKS, see_caller)
    try
        @test Base.invokelatest(W.delete_lent_methods!, script_run) === nothing
        @test seen == ["package"]
        @test Base.invokelatest(W.delete_lent_methods!, W.ScriptRun(Module(:Idle))) === nothing
        @test length(seen) == 1  # a run that gave no method changes no code
    finally
        filter!(Base.Fix2(!==, see_caller), W.CODE_CHANGE_HOOKS)
    end
    @test W.CODE_CHANGE_HOOKS == previous_hooks
    @test all(called(name, 1) == "package" for name in (:caller, :evaluated, :patched, :twice, :deleted))
    @test called(:keyword, 1) == 1 && called(:keyword, 1; scale = 2) == 2
    @test_throws MethodError called(:Point, "abc")
    @test_throws MethodError Base.invokelatest(() -> package.Point(1)())
    @test_throws MethodError Base.invokelatest(Core.kwcall, (warmd_probe = true,))
    @test_throws MethodError Base.invokelatest(package.Box{Int}, nothing)
    @test Base.invokelatest(() -> script_module.own(1; scale = 3)) == 3 && Base.invokelatest(() -> script_module.Mine()(4)) == 4
end

@testset "other code keeps the methods that it evaluates during a run; a file that the script includes too restarts the daemon" begin
    folder, script_module, third = mktempdir(), Module(), Module(:Third)
    script = joinpath(folder, "script.jl")
    # `Late` comes from its image and `Raw`, which has no UUID, from its source files. `beside` includes a file outside `src`.
    files = (Late = (:baked, :started, :spawned, :called_back, :on_call, :outside), Raw = (:raw,), Fresh = ())
    for (package, project, head, body) in (
            (:Late, "name = \"Late\"\nuuid = \"5e3f6f0a-2f7d-4a52-9a2a-0d8f3b1c9e11\"\n", "", """
                include("../baked.jl")
                beside(name, target = Late) = Base.include(target, joinpath(dirname(@__DIR__), "\$name.jl"))
                module Inner end
                function __init__()
                    beside("started")
                    wait(Threads.@spawn beside("spawned"))
                    push!(Base.package_callbacks, _ -> beside("called_back"))
                end
                """),
            (:Fresh, "name = \"Fresh\"\nuuid = \"0f8c3a52-6d1e-4b7a-8a35-2c9d7e4b1f60\"\n", "", "const callback = let scale = 2; x::Int -> scale * x end"),
            (:Raw, "", "__precompile__(false)", """
                include("../raw.jl")
                import Test
                checked(xs) = Test.@test all(x > 0 for x in xs)  # its closure has no file of this package
                macro stand_in(callee) :(\$(esc(callee))() = :run) end
                """))
        mkpath(joinpath(folder, "$package", "src"))
        isempty(project) || write(joinpath(folder, "$package", "Project.toml"), project)
        write(joinpath(folder, "$package", "src", "$package.jl"), "$head\nmodule $package\n$body\nend\n")
        foreach(name -> write(joinpath(folder, "$package", "$name.jl"), "$name() = :package\n"), files[package])
    end
    isdefined(script_module, :include) || Core.eval(script_module, :(include(path) = Base.include($script_module, path)))
    Core.eval(script_module, :(const Third = $third))
    foreach(name -> write(joinpath(folder, "Late", "$name.jl"), "$name() = :included\n"), ("first", "hook", "inner", "plain"))
    function finished_run(code::String)
        write(script, code)
        script_run = W.ScriptRun(script_module)
        with(() -> Base.include(script_module, script), W.SCRIPT_RUN => script_run)
        return script_run
    end
    push!(LOAD_PATH, folder)
    callbacks = copy(Base.package_callbacks)
    try
        script_run = finished_run("using Late, Raw\nLate.beside(\"on_call\")\nLate.beside(\"hook\", Third)\n")
        @test all(isempty, W.given_methods(script_run))
        @test Base.invokelatest(W.delete_lent_methods!, script_run) === nothing
        late = Base.invokelatest(getglobal, script_module, :Late)
        # Between two runs, code includes files into a package, its submodule and a module of no package.
        Base.invokelatest(late.beside, "outside")
        for (target, name) in ((late.Inner, "inner"), (third, "plain"))
            Base.include(target, joinpath(folder, "Late", "$name.jl"))
        end
        for (package, names) in pairs(files), name in names
            @test Base.invokelatest(Base.invokelatest(getglobal, Base.invokelatest(getglobal, script_module, package), name)) === :package
        end
        # A later run includes files of an image, of a package that the first run loaded, and of calls in and after the first run.
        for (package, shared) in (("Late", ["baked.jl"]), ("Late", ["src/Late.jl", "baked.jl", "spawned.jl", "started.jl"]),
                                  ("Raw", ["src/Raw.jl", "raw.jl"]), ("Late", ["on_call.jl"]), ("Late", ["outside.jl"]),
                                  ("Late", ["hook.jl"]), ("Late", ["inner.jl"]), ("Late", ["plain.jl"]))
            script_run = finished_run("Base.include(Third, \"$package/$(first(shared))\")")
            paths = joinpath.(folder, package, shared)
            @test W.shared_files(script_run) == Set(Symbol.(paths))
            @test occursin(join(sort(paths), ", "), Base.invokelatest(W.delete_lent_methods!, script_run))
        end
        @test Base.invokelatest(Base.invokelatest(getglobal, third, :on_call)) === :package  # nothing deleted
        # A package's include is the run's first act: no method raised the world age before it.
        script_run = finished_run("Late.beside(\"first\")")
        @test all(isempty, W.given_methods(script_run))
        # A run's file evaluates a method into a package; a macro of a package defines one in the run's module.
        for (code, name) in (("@eval Late started() = :run", :started), ("Raw.@stand_in Late.spawned", :spawned))
            script_run, replaced = finished_run(code), Base.invokelatest(getglobal, late, name)
            @test Base.invokelatest(replaced) === :run
            @test Base.invokelatest(W.delete_lent_methods!, script_run) === nothing
            @test Base.invokelatest(replaced) === :package
        end
        # A text can come from the script or from a package, also under the name of a package's file and in a new module.
        for (code, name) in (("Base.include_string(Late, \"baked() = :text\")", "baked"),
                             ("Base.include_string(Raw, \"raw() = :text\", joinpath(dirname(dirname(pathof(Raw))), \"raw.jl\"))", "raw"))
            script_run = finished_run(code)
            unknown = only(W.given_methods(script_run).unknown)
            @test unknown.name === Symbol(name)
            @test occursin("the script or a package defined $name()", Base.invokelatest(W.delete_lent_methods!, script_run))
            @test Base.invokelatest(Base.invokelatest(getglobal, unknown.module, unknown.name)) === :text
        end
        persistent = Core.eval(Main, :(module PersistentSetup; read_setting() = :original; end))
        script_run = finished_run("Base.include_string(Main.PersistentSetup, \"read_setting() = :override\")")
        unknown = only(W.given_methods(script_run).unknown)
        @test unknown.module === persistent && unknown.name === :read_setting
        @test occursin("read_setting()", Base.invokelatest(W.delete_lent_methods!, script_run))
        # A run loads a package from its image and gives a method to the closure in it.
        script_run = finished_run("using Fresh\nBase.include_string(Fresh, \"(::typeof(callback))() = :text\")")
        fresh = Base.invokelatest(getglobal, script_module, :Fresh)
        @test only(W.given_methods(script_run).unknown).sig === Tuple{typeof(Base.invokelatest(getglobal, fresh, :callback))}
    finally
        copy!(Base.package_callbacks, callbacks)
        pop!(LOAD_PATH)
    end
end

@testset "a method from warmd's own extension is not the run's" begin
    # A run that loads CUDA.jl first also loads warmd's extension, which adds a method to CUDACore.
    package = Core.eval(Main, :(module Linking; struct Linker end; end))
    script_run = W.ScriptRun(Module())
    define(file::String) = Base.include_string(package, "(::Linker)() = :linked", file)
    define(joinpath(pkgdir(W), "ext", "WarmDaemonCUDAExt.jl"))
    @test all(isempty, W.given_methods(script_run))
    @test Base.invokelatest(W.delete_lent_methods!, script_run) === nothing
    @test Base.invokelatest(Base.invokelatest(package.Linker)) === :linked
    define(joinpath(mktempdir(), "ext", "WarmDaemonCUDAExt.jl"))
    @test length(W.given_methods(script_run).unknown) == 1
end

@testset "a run's method goes also when a newer method hides it" begin
    package = Core.eval(Main, :(module Hiding; hidden() = "package"; end))
    script_run = W.ScriptRun(Module())
    Core.eval(script_run.script_module, :($package.hidden() = "run"))
    other = joinpath(mktempdir(), "other.jl")
    write(other, "hidden() = \"newer\"\n")
    Base.include(package, other)  # outside the run
    newer = which(package.hidden, ())
    Base.invokelatest(W.delete_lent_methods!, script_run)
    @test Base.invokelatest(package.hidden) == "newer"
    Base.delete_method(newer)
    @test Base.invokelatest(package.hidden) == "package"
end

@testset "a run's leftover child processes end with the run" begin
    before = W.child_pids()
    polite = run(`sleep 60`; wait = false)
    @test string(getpid(polite)) in W.child_pids()
    @test W.end_leftover_children!(before; grace = 5) == 1
    wait(polite)
    @test polite.termsignal == Base.SIGTERM
    stubborn = run(`sh -c 'trap "" TERM; exec sleep 60'`; wait = false)
    sleep(0.5)  # the shell sets its trap before the signal comes
    @test W.end_leftover_children!(before; grace = 0.3) == 1
    wait(stubborn)
    @test stubborn.termsignal == Base.SIGKILL
    @test W.end_leftover_children!(before) == 0
end
