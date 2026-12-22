using WarmDaemon: WarmDaemon as W

# A child process, so that nothing but `using WarmDaemon` can have loaded `Profile`.
const SIGNAL_CHILD = """
using WarmDaemon
@assert WarmDaemon.Profile.peek_report[] === WarmDaemon.Profile._peek_report "import replaced the profile callback"
world = Base.get_world_counter()
println(stderr, "warmd-profile-ready")
readline()
println(stderr, "\\nwarmd-profile-world-delta: ", Base.get_world_counter() - world)
"""

@testset "a profile signal holds the world" begin
    # The first profile signal could load `Profile` and move the world age during a suite.
    if Sys.islinux() || Sys.isapple()
        errors = Pipe()
        command = `$(Base.julia_cmd()) --startup-file=no --threads=2,1 --project=$(Base.active_project()) -e $SIGNAL_CHILD`
        command = addenv(command, "JULIA_PROFILE_PEEK_HEAP_SNAPSHOT" => "false")
        child = open(pipeline(command; stderr = errors), "w")
        watchdog = Timer(_ -> kill(child, Base.SIGKILL), 300)
        try
            closewrite(errors)
            ready = "warmd-profile-ready\n"
            @test endswith(readuntil(errors, ready; keep = true), ready)
            profile_signal = Sys.isapple() ? "INFO" : "USR1"
            run(`kill -s $profile_signal $(getpid(child))`)
            report = readuntil(errors, "Total snapshots"; keep = true)
            @test endswith(report, "Total snapshots")
            println(child)
            @test occursin(r"(?m)^warmd-profile-world-delta: 0$", read(errors, String))
            @test success(child)
        finally
            close(watchdog)
            try
                kill(child, Base.SIGKILL)
                wait(child)
            finally
                close(child)
                close(errors)
            end
        end
    end
end

@testset "a marker between compiler writes does not split or hide a trace record" begin
    journal, previous = IOBuffer(), W.JOURNAL[]
    marker = W.PROBE_MARK * "12"
    record = "#= 0.1 ms =# precompile(Tuple{typeof(example), Int64})"
    input = IOBuffer("#= 0.1 ms =# precompile(" * marker * "\nTuple{typeof(example), Int64})\n")
    answers = Channel{String}(2)
    try
        W.JOURNAL[] = journal
        W.read_trace(input, answers)
        @test isready(answers) && take!(answers) == marker
        @test occursin("warmd: compile trace: " * record, String(take!(journal)))
    finally
        W.JOURNAL[] = previous
    end
end

@testset "a failed journal write drops trace lines and the reader drains the pipe to its end" begin
    # Linux's /dev/full fails each write with ENOSPC, as a full disk does. macOS has no such device.
    if Sys.islinux()
        previous, seen = W.JOURNAL[], W.TRACE_SEEN[]
        full = open("/dev/full", "w")
        input = IOBuffer("#= 0.1 ms =# precompile(Tuple{typeof(first_example), Int64})\n#= 0.1 ms =# precompile(Tuple{typeof(second_example), Int64})\n")
        try
            W.JOURNAL[] = full
            W.TRACE_SEEN[] = false
            @test_throws SystemError W.journal("warmd: a line the full journal refuses")
            @test W.read_trace(input, Channel{String}(2)) === nothing
            @test eof(input) && W.TRACE_SEEN[]
        finally
            W.JOURNAL[], W.TRACE_SEEN[] = previous, seen
            # The close flushes the refused lines again, so it fails too.
            try
                close(full)
            catch problem
                problem isa SystemError || rethrow()
            end
        end
    end
end

@testset "a full compile trace pipe cannot block the probe past its timeout" begin
    pipe = Pipe()
    Base.link_pipe!(pipe; reader_supports_async = true, writer_supports_async = true)
    trace = W.CompileTrace(pipe.in, Channel{String}(Inf))
    # No reader drains this pipe. Keep the write queued ahead of the marker.
    filler = @async try
        write(pipe.in, zeros(UInt8, 4 * 1024 * 1024))
    catch problem
        problem isa Base.IOError || rethrow()
    end
    yield()
    probe = @async W.probe_recorded(trace, 1; timeout = 0.05)
    try
        @test !istaskdone(filler)
        @test timedwait(() -> istaskdone(probe), 2.0) === :ok
        @test istaskdone(probe) && fetch(probe) === nothing
    finally
        close(pipe.out)
        close(pipe.in)
        wait(filler)
    end
end

# A child process: the runtime binds its compile trace once per process.
const TRACE_CHILD = """
using WarmDaemon: WarmDaemon as W
using Profile: Profile
outer_stderr = stderr
fetch(Threads.@spawn :default W.own_compile_trace!())
@assert stderr === outer_stderr
# fd 2 is the daemon's own stderr again: these lines reach it, not the trace pipe. The second skips Julia's streams.
println(stderr, "warmd-trace-fd2-restored")
native = "warmd-trace-native-fd2\n"
ccall(:write, Cssize_t, (Cint, Ptr{UInt8}, Csize_t), 2, native, sizeof(native))
# With no trace line since the bind, a request only drains the pipe: it compiles no probe.
probes() = count(Returns(true), Base.specializations(only(methods(W.compile_trace_probe))))
before = probes()
println("warmd-trace-quiet-request: ", W.stop_left_trace!() === nothing && probes() == before)
# While a peek's profile runs, a request leaves the counter alone and keeps the cleanup for a later request.
Profile.init(; n = 100_000, delay = 0.1)
Profile.set_peek_duration(0.1)
W.TRACE_SEEN[] = true
Profile.start_timer()
println("warmd-trace-peek-waits: ", W.stop_left_trace!() === nothing && W.TRACE_SEEN[] && probes() == before)
Profile.stop_timer()
W.TRACE_SEEN[] = false
# A run's client socket is `stderr` while the profile signal turns the trace on, as under DaemonMode.
client = Pipe()
Base.link_pipe!(client; reader_supports_async = true, writer_supports_async = true)
stream = cglobal(:jl_uv_stderr, Ptr{Cvoid})
outer = unsafe_load(stream)
unsafe_store!(stream, client.in.handle)
# The usage sampler holds the profiler for the whole run.
Profile.start_timer()
run(`kill -s \$(Sys.isapple() ? "INFO" : "USR1") \$(getpid())`)
signaled = timedwait(() -> W.compile_trace_on() === true, 120)
Profile.stop_timer()
@eval during_run(x::Int) = x + 1
Base.invokelatest(during_run, 1)
unsafe_store!(stream, outer)
close(client.in)
received = read(client.out, String)
close(client.out)
GC.gc()
@eval after_run(x::Int) = x + 2
Base.invokelatest(after_run, 1)
println("warmd-trace-signaled: ", signaled)
println("warmd-trace-client-clean: ", !occursin("precompile(", received))
println("warmd-trace-stopped: ", W.stop_left_trace!() === nothing)
println("warmd-trace-off: ", W.compile_trace_on() === false)
"""

@testset "a profile signal during a sampled run sends the compile trace to the journal, never to a client" begin
    # Regression: the runtime kept the trace on the signaled run's client socket, so a later trace line failed with EBADF,
    # and aborted the daemon once the socket's memory was used again. The sampler kept the trace on for every later run.
    if Sys.islinux() || Sys.isapple()
        output, errors = Pipe(), Pipe()
        command = `$(Base.julia_cmd()) --startup-file=no --threads=2,1 --project=$(Base.active_project()) -e $TRACE_CHILD`
        child = run(pipeline(addenv(command, "JULIA_PROFILE_PEEK_HEAP_SNAPSHOT" => "false"); stdout = output, stderr = errors); wait = false)
        watchdog = Timer(_ -> kill(child, Base.SIGKILL), 300)
        try
            closewrite(output)
            closewrite(errors)
            # Read both at once: the thread dump can fill one pipe while the other waits.
            said, journal = fetch.(((@async read(output, String)), (@async read(errors, String))))
            wait(child)
            @test success(child)
            @test occursin("warmd-trace-signaled: ok", said)
            @test occursin("warmd-trace-client-clean: true", said)
            @test occursin("warmd-trace-stopped: true", said)
            @test occursin("warmd-trace-off: true", said)
            # The journal is the child's stderr here.
            @test occursin(r"warmd: compile trace: .*during_run", journal)
            @test occursin(r"warmd: compile trace: .*after_run", journal)
            @test occursin("warmd-trace-quiet-request: true", said)
            @test occursin("warmd-trace-peek-waits: true", said)
            @test occursin("the profiler still runs between requests", journal)
            @test occursin(r"(?m)^warmd-trace-fd2-restored$", journal)
            @test occursin(r"(?m)^warmd-trace-native-fd2$", journal)
            @test occursin("turned off a compile trace left on 1 time(s)", journal)
            @test !occursin("jl_uv_writecb", journal)
        finally
            close(watchdog)
            kill(child, Base.SIGKILL)
        end
    end
end

@testset "an empty profile warns in the daemon journal" begin
    W.Profile.init()  # a signal's own sampling allocates the buffer; without it `print` throws
    W.Profile.clear()
    saved, journal_buffer, client_log = W.JOURNAL[], IOBuffer(), IOBuffer()
    W.JOURNAL[] = journal_buffer
    try
        W.with_logger(W.ConsoleLogger(client_log)) do
            W.report_stacks()
        end
        @test occursin("no samples collected", String(take!(journal_buffer)))
        @test isempty(take!(client_log))
    finally
        W.JOURNAL[] = saved
    end
end

struct UnavailableProfileJournal <: IO end

Base.unsafe_write(::UnavailableProfileJournal, ::Ptr{UInt8}, ::UInt) =
    throw(Base.IOError("injected journal failure", Base.UV_EIO))

@testset "a failed profile report stays off the client and is reported after journal recovery" begin
    saved, client_log = W.JOURNAL[], IOBuffer()
    missed = W.MISSED_PROFILE_REPORT[]
    try
        W.JOURNAL[] = UnavailableProfileJournal()
        W.with_logger(W.ConsoleLogger(client_log)) do
            W.report_stacks()
        end
        @test isempty(take!(client_log))
        recovered = IOBuffer()
        W.JOURNAL[] = recovered
        W.report_stacks()
        text = String(take!(recovered))
        @test occursin("warmd: could not write an earlier profile report", text)
        @test occursin("warmd: profile report on request:", text)
        @test !W.MISSED_PROFILE_REPORT[]
    finally
        W.JOURNAL[] = saved
        W.MISSED_PROFILE_REPORT[] = missed
    end
end

@testset "a profile report goes to the journal, not to the client's stderr" begin
    saved, journal_buffer = W.JOURNAL[], IOBuffer()
    W.JOURNAL[] = journal_buffer
    waiting, finish = Base.Event(), Base.Event()
    worker = Threads.@spawn (notify(waiting); wait(finish))
    try
        wait(waiting)
        mktemp() do _, client_stderr
            redirect_stderr(client_stderr) do
                W.Profile.@profile sleep(0.2)
                withenv("COLUMNS" => "unknown", "LINES" => "") do
                    W.report_stacks()
                end
            end
            flush(client_stderr)
            seekstart(client_stderr)
            @test isempty(read(client_stderr, String))
        end
        text = String(take!(journal_buffer))
        @test occursin("warmd: profile report on request:", text)
        @test occursin("Total snapshots", text)
    finally
        W.JOURNAL[] = saved
        notify(finish)
        wait(worker)
    end
end
