module UsageTests

using Base.StackTraces: StackFrame
using Profile: Profile
using Test
using WarmDaemon: WarmDaemon as W

const U = W.Usage
const TREE = "/box/tree"
const OWN = [U.Source(TREE, "")]
const HERE = U.sources(@__DIR__, nothing, nothing)

"""A stack frame of `name` in `file`."""
frame(name::Symbol, file::AbstractString; from_c::Bool = false)::StackFrame = StackFrame(name, Symbol(file), 1, nothing, from_c, false, 0)

@testset "a thread's stack gives its state and the file of its work" begin
    own, package = frame(:solve, "$TREE/src/solve.jl"), frame(:mul!, "/depot/LinearAlgebra/src/matmul.jl")
    scheduler, stopped = frame(:multiq_deletemin, "./partr.jl"), frame(:ijl_safepoint_wait_gc, "safepoint.c"; from_c = true)
    device = frame(:synchronize, "/depot/packages/CUDACore/ab1/lib/synchronization.jl")
    state(frames::Vararg{StackFrame}; asleep::Bool = false)::NamedTuple = U.thread_state(frames, asleep, OWN)
    @test state(own) == (; state = :work, file = "src/solve.jl")
    @test state(package, own).file == "src/solve.jl"
    @test state(frame(:other, "$TREE-old/src/solve.jl")).state === :other
    @test state(frame(:other, "$TREE/test/solve.jl")).file == "test/solve.jl"
    @test state(own; asleep = true).state === :idle
    # A task that waits runs the scheduler on top of its own stack.
    @test state(scheduler, own).state === :idle
    @test state(stopped, own).state === :collector
    @test state(device, own).state === :cuda
    @test state(device, scheduler, own).state === :idle
    @test state(device, scheduler, stopped, own).state === :collector
    @test state(package).state === :other
    @test state().state === :other
    # The frames below the tree's innermost one say who called it, not what it does.
    @test state(own, device).state === :work
end

@testset "one profile stack supplies both file and function attribution" begin
    thread = first(Threads.threadpooltids(:default))
    data = UInt[11, thread, 1, 1, 1, 0, 0]
    lookup = Dict(UInt(11) => [frame(:solve, "$TREE/src/solve.jl")])
    counts = U.thread_counts(data, lookup, view(OWN, :))
    @test counts.files == Dict("src/solve.jl" => 1)
    @test only(only(counts.ticks).stacks) == [U.FunctionKey("solve", "src/solve.jl")]
end

@testset "the report turns samples into threads" begin
    lines = U.thread_lines(Dict(:work => 30, :idle => 10), Dict("a.jl" => 20, "b.jl" => 10), 8)
    @test lines == [
        "threads (mean of 8, 40 samples): working 6.0, in CUDA calls or waits 0.0, stopped for the collector 0.0, idle 2.0, other 0.0",
        "work by file: a.jl 4.0, b.jl 2.0",
    ]
    @test only(U.thread_lines(Dict{Symbol, Int}(), Dict{String, Int}(), 8)) == "threads: no default-thread samples"
    @test U.gpu_line("0, 50\n0, 100\n0, NaN\n0, -1\n0, 101\n") == "GPU: mean box-wide device utilization 75% (2 device samples)"
    @test U.gpu_line("0, 0\n0, 0\n0, 90\n0, 0\n") == "GPU: mean box-wide device utilization 22% (4 device samples), idle in 3 of them, longest idle streak on one device (samples): 2"
    @test U.gpu_line("0, 0\n1, 0\n0, N/A\n1, 10\n0, 0\n1, 0\n") == "GPU: mean box-wide device utilization 2% (5 device samples), idle in 4 of them, longest idle streak on one device (samples): 1"
    @test isnothing(U.gpu_line("NVIDIA-SMI has failed\n"))
end

@testset "the report uses the change in cumulative compile time" begin
    before = U.counters()
    after = merge(before, (; compile_ns = before.compile_ns + 2 * 10^9))
    @test occursin("compiling 2.0 s summed over threads", U.counter_line(before, after))
end

@testset "rounding preserves the range of the input type" begin
    number = big"1e350"
    @test parse(BigFloat, U.tenths(number)) ≈ number
end

@testset "a run without a GPU reservation skips the GPU meter" begin
    mktempdir() do directory
        executable = joinpath(directory, "nvidia-smi")
        write(executable, "#!/bin/sh\nprintf '100\\n'\n")
        chmod(executable, 0o755)
        output = joinpath(directory, "gpu.log")
        withenv("PATH" => directory, "HQ_RESOURCE_REQUEST_gpus" => nothing) do
            @test Sys.which("nvidia-smi") == executable
            @test isnothing(U.start_gpu_meter(output))
            @test !ispath(output)
        end
    end
end

@testset "a broken GPU meter does not stop a script" begin
    mktempdir() do directory
        executable = joinpath(directory, "nvidia-smi")
        write(executable, "#!$directory/missing-interpreter\n")
        chmod(executable, 0o755)
        saved, log = W.JOURNAL[], IOBuffer()
        W.JOURNAL[] = log
        try
            withenv("PATH" => directory, "HQ_RESOURCE_REQUEST_gpus" => "1") do
                @test Sys.which("nvidia-smi") == executable
                @test U.reported(() -> 7, IOBuffer(), HERE; sample = true) == 7
            end
            @test occursin("cannot start the GPU meter", String(take!(log)))
        finally
            W.JOURNAL[] = saved
        end
    end
end

"""Keep the calling thread busy for `seconds`."""
function spin(seconds::Real)::Float64
    total, stop = 0.0, time() + seconds
    while time() < stop
        total += sin(total)
    end
    return total
end

@testset "a run reports its use, also when it throws, and leaves the profiler as it was" begin
    settings, output = Profile.init(), IOBuffer()
    # On a default thread, as the daemon runs its jobs: the report leaves the interactive threads out.
    @test U.reported(() -> fetch(Threads.@spawn :default (spin(1.5); 7)), output, HERE; sample = true) == 7
    text = String(take!(output))
    @test all(startswith("WARMD-USE "), eachline(IOBuffer(text)))
    wall = match(r"wall ([0-9.]+) s, collector", text)
    @test !isnothing(wall) && parse(Float64, only(wall)) >= 1.5
    working = match(r"working ([0-9.]+)", text)
    @test !isnothing(working) && 0.5 < parse(Float64, only(working)) < 1.5
    @test occursin("work by file: usage_tests.jl", text)
    @test Profile.init() == settings
    @test !Profile.is_running()
    @test_throws ErrorException("broken script") U.reported(() -> error("broken script"), output, HERE; sample = true)
    @test occursin("WARMD-USE wall", String(take!(output)))
    @test !Profile.is_running()
end

"""Busy step that the programs below share."""
busy_search(seconds::Real)::Float64 = spin(seconds)
serial_searches()::Nothing = foreach(_ -> fetch(Threads.@spawn busy_search(0.3)), 1:8)
parallel_searches()::Nothing = @sync for _ in 1:Threads.nthreads(:default)
    Threads.@spawn spin(3.0)
end
reader(inbox::Channel{Item})::Item where {Item} = take!(inbox)
function blocked_step()::Nothing
    inbox = Channel{Int}(0)
    readers = [Threads.@spawn reader(inbox) for _ in 1:3]
    spin(2.5)
    foreach(number -> put!(inbox, number), 1:3)
    foreach(wait, readers)
    return nothing
end
function pinned_step()::Nothing
    @sync for _ in 1:3
        @async spin(0.5)
    end
end

"""The lines of the report of a run of `program` on a default thread."""
function report_of(program::Program, own::U.Sources)::Vector{String} where {Program}
    output = IOBuffer()
    U.reported(() -> fetch(Threads.@spawn :default program()), output, own; sample = true)
    return split(chomp(String(take!(output))), '\n')
end

@testset "a call chain reads outermost first, although waiting stacks start at different heights" begin
    key(name::AbstractString)::U.FunctionKey = W.Usage.FunctionKey(name, "a.jl")
    # The running stack is `searches > search`. The waiting stack is `program > searches`.
    stacks = [[key("search"), key("searches")], [key("searches"), key("program")]]
    sets, calls = W.Usage.incidence([(1, stacks[1]), (1, stacks[2])])
    @test W.Usage.label(only(W.Usage.grouped(sets, calls))) == "program > searches > search (a.jl)"
end

@testset "a grouped chain reports the innermost function's samples" begin
    outer = U.FunctionKey("outer", "step.jl")
    inner = U.FunctionKey("inner", "step.jl")
    stacks = [fill([inner, outer], 19); [[outer]]]
    sets, calls = U.incidence(enumerate(stacks))
    group = only(U.grouped(sets, calls))
    @test group.functions == [outer, inner]
    @test group.samples == BitSet(1:19)
end

@testset "functions in different files with the same basename stay separate" begin
    source = U.own_functions((frame(:solve, "$TREE/src/solve.jl"),), OWN)
    helper = U.own_functions((frame(:solve, "$TREE/test/solve.jl"),), OWN)
    sets, calls = U.incidence(enumerate([source, helper]))
    @test Set(U.label.(U.grouped(sets, calls))) == Set(["solve (src/solve.jl)", "solve (test/solve.jl)"])
end

@testset "serial steps count only the samples with at least half of threads idle" begin
    work = [[U.FunctionKey("mixed", "mixed.jl")]]
    moments = [fill(U.Moment(2, work), 6); fill(U.Moment(1, work), 4)]
    @test only(U.serial_lines(view(moments, :), 2)) == "serial step: mixed (mixed.jl) held 40% of the run with 1.0 of 2 threads busy"
end

@testset "the most common wait uses the sampling weights" begin
    stack = [U.FunctionKey("receive", "comm.jl")]
    tasks = [U.TaskTick(1, 1.0, fill(U.BlockedTask(:channel, stack), 2), 0),
             U.TaskTick(2, 4.0, [U.BlockedTask(:lock, stack)], 0)]
    @test U.waiting_line(tasks) == "waiting tasks (mean): receive (comm.jl) 3.0 on lock"
end

@testset "decoded waiting stacks preserve the wait reason and function" begin
    raw = U.RawTaskTick(1, 1.0, [(; id = UInt(1), stack = 1)], 0)
    samples = U.TaskSamples([raw], Dict(UInt[42] => 1))
    lookup(word::Unsigned)::Vector{StackFrame} = [frame(:take!, "/julia/base/channels.jl"), frame(:receive, "$TREE/comm.jl")]
    blocked = only(only(U.task_ticks(samples, U.ThreadTick[], OWN, lookup)).blocked)
    @test blocked.wait === :channel
    @test blocked.functions == [U.FunctionKey("receive", "comm.jl")]
end

@testset "a run names its serial step, not its parallel one, and what its tasks wait in" begin
    lines = report_of(HERE) do
        serial_searches()
        parallel_searches()
        blocked_step()
        pinned_step()
    end
    found(start::AbstractString)::Vector{String} = filter(startswith("WARMD-USE " * start), lines)
    functions = only(found("functions"))
    @test occursin("serial_searches", functions) && occursin("parallel_searches", functions) && occursin("usage_tests.jl", functions)
    if Threads.nthreads(:default) > 1 && Threads.nthreads(:interactive) > 0
        serial = join(found("serial step"), "\n")
        @test occursin("serial_searches", serial)
        @test occursin("blocked_step", serial)
        @test !occursin("busy_search > serial_searches", serial) && !occursin("reader > blocked_step", serial)
        @test !occursin("parallel_searches", serial)
        waiting = only(found("waiting tasks"))
        @test occursin(r"reader \(usage_tests.jl\) [0-9.]+ on channel", waiting)
        @test !isempty(found("queued"))
    end
end

sleeper()::Nothing = sleep(30.0)
locker(guard::ReentrantLock)::Nothing = lock(() -> nothing, guard)
listener(signal::Base.Event)::Nothing = wait(signal)
joiner(other::Task)::Nothing = wait(other)

"""Give every default thread another task, so that none still holds a waiting one."""
move_threads_on()::Nothing = @sync for _ in 1:4 * Threads.nthreads(:default)
    Threads.@spawn spin(0.02)
end

@testset "a waiting task says what it waits on, and reading it leaves it able to run" begin
    @test U.knows_task_layout()
    guard, signal, inbox, pause = ReentrantLock(), Base.Event(), Channel{Int}(0), Base.Event()
    lock(guard)
    held = Threads.@spawn wait(pause)
    tasks = Dict(
        :lock => Threads.@spawn(locker(guard)), :event => Threads.@spawn(listener(signal)),
        :channel => Threads.@spawn(reader(inbox)), :task => Threads.@spawn(joiner(held)),
        :sleep => Threads.@spawn(sleeper()),
    )
    sticky = @async listener(signal)
    try
        sleep(0.2)
        queues = [Base.workqueue_for(tid).queue for tid in 1:Threads.maxthreadid()]
        buffer = Vector{UInt}(undef, U.STACK_WORDS)
        for (kind, task) in tasks
            @test U.waits(task, queues)
            # A pool of one thread is never read: nothing to check there.
            Threads.nthreads(:default) > 1 || continue
            words = nothing
            for _ in 1:50
                move_threads_on()
                words = U.waiting_words!(buffer, task)
                isnothing(words) || break
            end
            @test !isnothing(words)
            frames = reduce(vcat, map(word -> Base.StackTraces.lookup(Ptr{Cvoid}(word)), words))
            @test (kind, U.wait_kind(frames, HERE)) == (kind, kind)
            @test Threads.threadid(task) == 0
        end
        @test isnothing(U.waiting_words!(buffer, sticky))
        @test !U.waits(current_task(), queues)
    finally
        unlock(guard)
        notify(signal)
        notify(pause)
        put!(inbox, 1)
        schedule(tasks[:sleep], InterruptException(); error = true)
    end
    foreach(kind -> @test(timedwait(() -> istaskdone(tasks[kind]), 10.0) === :ok), keys(tasks))
    wait(sticky)
end

# Regression: the sampler suspended the thread of a sticky task beside the thread profiler, and the process hung.
@testset "sampling tasks beside the thread profiler neither hangs nor breaks them" begin
    function churn()::Int
        stop, done = time() + 10, Threads.Atomic{Int}(0)
        inbox = Channel{Int}(4)
        services = [Threads.@spawn(foreach(_ -> spin(1.0e-4), inbox)) for _ in 1:4]
        while time() < stop
            @sync for _ in 1:20
                Threads.@spawn (yield(); put!(inbox, 1); Threads.atomic_add!(done, 1))
                @async (sleep(1.0e-3 * rand()); yield())
            end
        end
        close(inbox)
        foreach(wait, services)
        return done[]
    end
    U.with_report(tempname()) do output
        U.reported(output, HERE; sample = true) do
            worker = Threads.@spawn :default churn()
            samples, buffer = U.TaskSamples(U.RawTaskTick[], Dict{Vector{UInt}, Int}()), Vector{UInt}(undef, U.STACK_WORDS)
            # Far faster than the report samples, to meet the profiler's ticks often.
            while !istaskdone(worker)
                Threads.nthreads(:interactive) > 0 && fetch(Threads.@spawn :interactive U.sample_tasks!(samples, buffer))
                yield()
            end
            @test fetch(worker) > 0
        end
    end
end

function threaded_step()::Nothing
    Threads.@threads for _ in 1:Threads.nthreads(:default)
        spin(1.0)
    end
end

@testset "a @threads loop counts as the function that holds it" begin
    lines = report_of(threaded_step, HERE)
    functions = only(filter(startswith("WARMD-USE functions"), lines))
    @test occursin("@threads loop", functions) && !occursin("threadsfor", functions) && !occursin("macro expansion", functions)
    # The loop runs in tasks of its own, so only the waiting caller names the function around it.
    Threads.nthreads(:interactive) > 0 && @test occursin("threaded_step", only(filter(startswith("WARMD-USE waiting"), lines)))
end

@testset "a run without an interactive thread says that it sampled no tasks" begin
    lines = U.step_lines([U.ThreadTick(1, 1, [U.Stack()], Dict{UInt, U.BlockedTask}())], "no interactive thread", HERE, 8)
    @test lines == ["waiting tasks: not sampled, no interactive thread"]
end

@testset "task samples stop when the thread sampler stops" begin
    @test !Profile.is_running()
    samples = U.TaskSamples(U.RawTaskTick[], Dict{Vector{UInt}, Int}())
    U.sample_tasks!(samples, Vector{UInt}(undef, U.STACK_WORDS))
    @test isempty(samples.ticks)
end

@testset "a closure and a keyword body count as the function that holds them" begin
    @test U.function_name(Symbol("#outer##0#outer##1")) == "outer"
    @test U.function_name(Symbol("#solve#12")) == "solve"
    @test U.function_name(Symbol("#kw##solve")) == "solve"
    @test U.function_name(Symbol("#3#4")) == "anonymous function"
    @test U.function_name(:threadsfor_fun) == "@threads loop"
    @test U.function_name(Symbol("#threadsfor_fun##0")) == "@threads loop"
    @test U.function_name(:solve) == "solve"
end

@testset "the report follows the project that runs, without configuration" begin
    mktempdir() do directory
        root = realpath(directory)
        write_file(name::AbstractString, text::AbstractString)::String = (path = joinpath(root, name); mkpath(dirname(path)); write(path, text); path)
        # A toy project whose tree holds the app, with a package that it develops from outside the tree.
        pantry = write_file("pantry/src/Pantry.jl", "weigh(spin, seconds) = spin(seconds)\n")
        project = write_file("kitchen/Project.toml", "name = \"Kitchen\"\nuuid = \"11111111-2222-3333-4444-555555555555\"\n")
        manifest = write_file("kitchen/Manifest.toml", "manifest_format = \"2.0\"\n\n[[deps.Pantry]]\npath = \"../pantry\"\nuuid = \"66666666-7777-8888-9999-000000000000\"\n")
        app = write_file("kitchen/src/Kitchen.jl", "bake(weigh, spin) = weigh(spin, 1.0)\n")
        own = U.sources(joinpath(root, "kitchen"), project, app)
        @test U.own_file(frame(:bake, app), own) == "src/Kitchen.jl"
        @test U.own_file(frame(:weigh, pantry), own) == "pantry/src/Pantry.jl"
        @test isnothing(U.own_file(frame(:mul!, "/depot/LinearAlgebra/src/matmul.jl"), own))
        pushfirst!(Base.DEPOT_PATH, root)
        try
            @test U.own_file(frame(:weigh, pantry), U.sources(joinpath(root, "kitchen"), project, app)) == "pantry/src/Pantry.jl"
        finally
            popfirst!(Base.DEPOT_PATH)
        end
        kitchen = Module(:KitchenRun)
        Base.include(kitchen, pantry)
        Base.include(kitchen, app)
        lines = report_of(() -> Base.invokelatest(() -> Base.invokelatest(kitchen.bake, kitchen.weigh, spin)), own)
        functions = only(filter(startswith("WARMD-USE functions"), lines))
        @test occursin("bake > weigh (pantry/src/Pantry.jl)", functions)

        write(manifest, "[[Pantry]]\npath = \"../pantry\"\nuuid = \"66666666-7777-8888-9999-000000000000\"\n")
        @test U.own_file(frame(:weigh, pantry), U.sources(joinpath(root, "kitchen"), project, app)) == "pantry/src/Pantry.jl"

        # A plain script outside every package: its own file is the project.
        script = write_file("loose/script.jl", "1 + 1\n")
        loose = U.sources(joinpath(root, "kitchen"), nothing, script)
        @test U.own_file(frame(:main, script), loose) == "script.jl"
        @test isnothing(U.own_file(frame(:main, joinpath(root, "loose/other.jl")), loose))
    end
end

@testset "a script that uses the profiler keeps it" begin
    output, own = IOBuffer(), Ref(0)
    U.reported(function ()
        # Regression: Julia 1.14 throws here while another sampler runs.
        Profile.init(; n = 10^7, delay = 0.01)
        Profile.clear()
        Profile.@profile spin(0.5)
        own[] = length(Profile.fetch())
    end, output, HERE; sample = false)
    @test own[] > 0
    @test occursin("not sampled, since the script uses the profiler", String(take!(output)))
end

@testset "the daemon finds a profiler in a script and in the files it includes" begin
    mktempdir() do directory
        source(name::AbstractString, text::AbstractString)::String = (path = joinpath(directory, name); write(path, text); path)
        source("deep.jl", "using Profile: Profile\n")
        source("middle.jl", "include(\"deep.jl\")\ninclude(\"outer.jl\")\n")
        @test U.uses_profiler(source("outer.jl", "include(\"middle.jl\")\n"))
        # Regression: the scan missed a path that `joinpath` builds.
        joined = source("joined.jl", "include(joinpath(@__DIR__, \"..\", \"$(basename(directory))\", \"deep.jl\"))\n")
        @test U.uses_profiler(joined)
        @test !U.samples_threads(joined)
        # Regression: the scan read a string in the comment after the call as part of the path.
        @test U.uses_profiler(source("commented.jl", "include(\"deep.jl\") # \"load helpers\"\n"))
        @test U.uses_profiler(source("called.jl", "f() = Profile.@profile 1 + 1\n"))
        @test !U.uses_profiler(source("remark.jl", "# Profile this later\n1 + 1\n"))
        @test !U.uses_profiler(source("broken.jl", "f(\n"))
        plain = source("other.jl", "1 + 1\n")
        @test withenv(() -> U.samples_threads(plain), "WARMD_SAMPLE" => nothing)
        @test !withenv(() -> U.samples_threads(plain), "WARMD_SAMPLE" => "no")
        @test_throws ArgumentError withenv(() -> U.samples_threads(plain), "WARMD_SAMPLE" => "off")
        @test !U.uses_profiler(source("plain.jl", "include(\"missing.jl\")\ninclude(joinpath(\"a\", \"b.jl\"))\nProfiles = 1\n"))
    end
end

@testset "a script runs when its report file cannot open" begin
    saved, log = W.JOURNAL[], IOBuffer()
    W.JOURNAL[] = log
    try
        path = joinpath(@__DIR__, "missing-directory", "usage")
        @test U.with_report(report -> U.reported(() -> 7, report, HERE; sample = false), path) == 7
        @test occursin("cannot open the usage report", String(take!(log)))
    finally
        W.JOURNAL[] = saved
    end
end

@testset "a report that cannot be written preserves the script exit code" begin
    output = Pipe()
    Base.link_pipe!(output)
    close(output)
    saved, log = W.JOURNAL[], IOBuffer()
    W.JOURNAL[] = log
    try
        @test U.reported(() -> 7, output, HERE; sample = true) == 7
        @test_throws W.DaemonMode.SystemExit(7) U.reported(() -> throw(W.DaemonMode.SystemExit(7)), output, HERE; sample = true)
        @test occursin("cannot write the usage report", String(take!(log)))
    finally
        W.JOURNAL[] = saved
    end
end

end
