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
    @test W.KILL_SECONDS > W.INTERRUPT_SECONDS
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
    waiting = Threads.@spawn wait(Condition())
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
        waiting = Threads.@spawn wait(Condition())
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
    files, world = W.run_files(script_module), Base.get_world_counter()
    mktempdir() do folder
        script, stand_in = joinpath(folder, "script.jl"), joinpath(folder, "stand_in.jl")
        write(stand_in, "@eval Main.Lender evaluated(x) = \"run\"\n")
        write(script, """
            include("stand_in.jl")
            import Main.Lender
            Lender.plain(x) = "run"
            Lender.keyword(x; scale = 5) = -x * scale
            Lender.twice(x) = "first"
            Lender.twice(x) = "second"
            Lender.Point(text::String) = Lender.Point(length(text))
            Lender.Box{T}(::Nothing) where {T} = Lender.Box{T}(zero(T))
            Core.kwcall(::NamedTuple{(:warmd_probe,)}) = :raw_keyword
            struct Mine end
            own(x; scale = 2) = x * scale
            (::Mine)(x) = x
            (::Union{Mine, Lender.Point})() = :run
            """)
        W.with_run_files(() -> Base.include(script_module, script), files)
        @test W.run_paths(files) == Set(Symbol.([script, stand_in]))
    end
    @test [called(name, 1) for name in (:caller, :evaluated, :twice)] == ["run", "run", "second"]
    @test Base.invokelatest(() -> package.Point(1)()) === :run
    @test Base.invokelatest(Core.kwcall, (warmd_probe = true,)) === :raw_keyword
    @test called(:keyword, 1) == -5 && called(:keyword, 1; scale = 2) == -2 && called(:Point, "abc").a == 3
    Base.invokelatest(W.delete_lent_methods!, script_module, W.run_paths(files), world)
    @test [called(name, 1) for name in (:caller, :evaluated, :twice)] == ["package", "package", "package"]
    @test called(:keyword, 1) == 1 && called(:keyword, 1; scale = 2) == 2
    @test_throws MethodError called(:Point, "abc")
    @test_throws MethodError Base.invokelatest(() -> package.Point(1)())
    @test_throws MethodError Base.invokelatest(Core.kwcall, (warmd_probe = true,))
    @test_throws MethodError Base.invokelatest(package.Box{Int}, nothing)
    @test Base.invokelatest(() -> script_module.own(1; scale = 3)) == 3 && Base.invokelatest(() -> script_module.Mine()(4)) == 4
    recorders = length(Base.include_callbacks)
    @test_throws "asked to fail" W.with_run_files(() -> error("asked to fail"), files)
    @test length(Base.include_callbacks) == recorders
end

@testset "include recording follows child tasks of the request scope" begin
    script_module = Module()
    left = Core.eval(script_module, :(module Left end))
    right = Core.eval(script_module, :(module Right end))
    files = W.run_files(script_module)
    mktempdir() do folder
        local_paths = [joinpath(folder, "left.jl"), joinpath(folder, "right.jl")]
        unscoped_path = joinpath(folder, "unscoped.jl")
        foreach(path -> write(path, "1 + 1\n"), [local_paths; unscoped_path])
        started = Base.Event()
        outside = Threads.@spawn begin
            wait(started)
            Base.include(script_module, unscoped_path)
        end
        W.with_run_files(files) do
            notify(started)
            @sync begin
                Threads.@spawn Base.include(left, local_paths[1])
                Threads.@spawn Base.include(right, local_paths[2])
                wait(outside)
            end
        end
        @test W.run_paths(files) == Set(Symbol.(local_paths))
    end
end

@testset "a package loaded during a run keeps the methods it adds to other packages" begin
    world = Base.get_world_counter()
    package = Core.eval(Main, :(module Late; struct Token end; Base.length(::Token) = 7; end))
    Base.invokelatest(W.delete_lent_methods!, Module(), Set{Symbol}(), world)
    @test Base.invokelatest(() -> length(package.Token())) == 7
end

@testset "cleanup deletes shadowed run methods and skips disabled methods" begin
    package = Core.eval(Main, :(module ShadowedLender
        value() = :package
        gone() = :package
    end))
    script_module = Module()
    world = Base.get_world_counter()
    Core.eval(script_module, :(import Main.ShadowedLender))
    Core.eval(script_module, :(ShadowedLender.value() = :run))
    Core.eval(script_module, :(ShadowedLender.gone() = :run))
    Base.delete_method(which(package.gone, ()))
    Core.eval(package, :(value() = :replacement))
    replacement = which(package.value, ())
    Base.invokelatest(W.delete_lent_methods!, script_module, Set{Symbol}(), world)
    @test Base.invokelatest(package.value) === :replacement
    @test Base.invokelatest(package.gone) === :package
    Base.delete_method(replacement)
    @test Base.invokelatest(package.value) === :package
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
