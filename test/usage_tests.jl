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
    @test state(own) == (; state = :work, place = "src/solve.jl")
    @test state(package, own).place == "src/solve.jl"
    @test state(frame(:other, "$TREE-old/src/solve.jl")).state === :other
    @test state(frame(:other, "$TREE/test/solve.jl")).place == "test/solve.jl"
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

@testset "a thread that spins for a lock waits, and the report names who asked for the lock" begin
    # Regression: 7.8 of 22 threads spun for one lock, and the report counted them as working in its caller.
    spin = [frame(:clock_gettime, "libc.so.6"; from_c = true), frame(:lock_in_place, "lock.jl"), frame(:slowlock, "lock.jl"), frame(:lock, "lock.jl")]
    own, package = frame(Symbol("#compile#3"), "$TREE/src/solve.jl"), frame(:load, "/depot/packages/Other/ab1/src/cache.jl")
    state(frames::Vararg{StackFrame})::NamedTuple = U.thread_state(frames, false, OWN)
    caller(frames::Vararg{StackFrame})::String = U.lock_caller(frames, OWN)
    @test state(spin..., own) == (; state = :lock, place = nothing)
    @test caller(spin..., own) == "compile (src/solve.jl)"
    @test caller(spin..., frame(Symbol("macro expansion"), "lock.jl"), package, own) == "load (/depot/packages/Other/ab1/src/cache.jl)"
    @test caller(spin..., frame(:ijl_apply_generic, "gf.c"; from_c = true), own) == "compile (src/solve.jl)"
    @test caller(spin..., frame(:lock, "$TREE/src/cache.jl"), own) == "lock (src/cache.jl)"
    @test caller(spin..., frame(:acquire, "$TREE/src/lock.jl"), own) == "acquire (src/lock.jl)"
    @test caller(spin...) == "unknown caller"
    @test state(frame(:multiq_deletemin, "./partr.jl"), spin..., own).state === :idle
    @test state(frame(:ijl_safepoint_wait_gc, "safepoint.c"; from_c = true), spin..., own).state === :collector
    @test state(frame(:lock, "lock.jl"), own).state === :work  # a free lock is taken at once
    @test state(frame(:slowlock, "/depot/packages/Other/ab1/src/lock.jl"), own).state === :work
    @test state(frame(:slowlock, "lock.jl"; from_c = true), own).state === :work
    @test caller(frame(:slowlock, "/depot/packages/Other/ab1/src/slow.jl"), spin..., own) == "compile (src/solve.jl)"
    thread = first(Threads.threadpooltids(:default))
    lookup = Dict(UInt(11) => [spin; own])
    ticks = U.thread_ticks(UInt[11, thread, 1, 1, 1, 0, 0], lookup, view(OWN, :))
    lines = U.thread_lines(ticks, 4)
    @test startswith(first(lines), "threads (mean of 4, 1 samples): working 0.0, contending for a lock 4.0,")
    @test last(lines) == "lock waits by caller: compile (src/solve.jl) 4.0"
    @test isempty(U.step_lines(ticks, 1))
    another = frame(:load, "/depot/packages/Else/cd2/src/cache.jl")
    waits = [U.ThreadSample(:lock, caller(spin..., dependency, own), nothing) for dependency in (package, another)]
    callers = last(U.thread_lines([U.ThreadTick(1, waits)], 2))
    @test occursin("load (/depot/packages/Other/ab1/src/cache.jl) 1.0", callers)
    @test occursin("load (/depot/packages/Else/cd2/src/cache.jl) 1.0", callers)
    mixed = [U.ThreadSample(:work, "solve.jl", [U.FunctionKey("solve", "solve.jl")]); waits]
    @test only(U.serial_lines([U.ThreadTick(1, mixed)], 3)) ==
          "serial step: solve (solve.jl) held 100% of the run with 1.0 of 3 threads busy"
end

@testset "classifying a lock sample alone reads the stack once" begin
    visited = Ref(0)
    frames = ((visited[] += 1; sampled) for sampled in (frame(:slowlock, "lock.jl"), frame(:solve, "$TREE/src/solve.jl")))
    @test U.thread_state(frames, false, OWN).state === :lock
    @test visited[] == 2
end

@testset "one profile stack supplies both file and function attribution" begin
    thread = first(Threads.threadpooltids(:default))
    data = UInt[11, thread, 1, 1, 1, 0, 0]
    lookup = Dict(UInt(11) => [frame(:solve, "$TREE/src/solve.jl")])
    sample = only(only(U.thread_ticks(data, lookup, view(OWN, :))).samples)
    @test sample.place == "src/solve.jl"
    @test sample.stack == [U.FunctionKey("solve", "src/solve.jl")]
end

@testset "a report names each file and function once, as it does without the saved names" begin
    named = U.NamedSources(OWN)
    solve, package = frame(:var"#solve##0", "$TREE/src/solve.jl"), frame(:mul!, "/depot/LinearAlgebra/src/matmul.jl")
    native = frame(:solve, "$TREE/src/solve.jl"; from_c = true)
    for stack in ((solve,), (package, solve), (native, package), (native, solve)), _ in 1:2
        @test U.own_functions(stack, named) == U.own_functions(stack, OWN)
        @test U.own_file.(stack, Ref(named)) == U.own_file.(stack, Ref(OWN))
    end
    @test named.files == Dict(solve.file => "src/solve.jl", package.file => nothing)
    @test named.functions == Dict(solve.func => "solve")
end

@testset "equal stacks merge into one with their summed weight" begin
    left, right = [U.FunctionKey("left", "a.jl")], [U.FunctionKey("right", "a.jl")]
    merged = U.distinct(U.Stack[left, right, copy(left)], [1.0, 2.0, 4.0])
    @test merged.stacks == [left, right]
    @test merged.weights ≈ [5.0, 2.0]
    @test merged.numbers == [[1, 3], [2]]
    @test isempty(U.distinct(U.Stack[], Float64[]).stacks)
end

"""A tick of `weight` with a thread in `file` for each of the `stacks`, and `idle` idle threads."""
tick(stacks::AbstractVector{U.Stack}; weight::Real = 1.0, idle::Integer = 0, file::AbstractString = "a.jl")::U.ThreadTick =
    U.ThreadTick(weight, [[U.ThreadSample(:work, file, stack) for stack in stacks]; fill(U.ThreadSample(:idle, nothing, nothing), idle)])

@testset "a tick counts for the time between its neighbors, so slow sweeps do not hide their threads" begin
    # Regression: threads stopped for the collector unwind fast, so their many short ticks read as 41% of a run instead of 23%.
    @test U.tick_weights(UInt[10, 20, 60]) ≈ [5, 25, 20] .* (3 / 50)
    @test U.tick_weights(UInt[7]) ≈ [1.0]
    @test isempty(U.tick_weights(UInt64[]))
    # A return to the first clock's epoch can create a large forward jump too.
    @test U.tick_weights(UInt64[100, 110, 1, 2, 120]) ≈ ones(5)
    thread = first(Threads.threadpooltids(:default))
    """Encode a sample at `address` with the given cycle `clock`."""
    block(address::Integer, clock::Integer)::Vector{UInt} = UInt[address, thread, 1, clock, 1, 0, 0]
    lookup = Dict(UInt(11) => [frame(:solve, "$TREE/src/solve.jl")], UInt(12) => [frame(:ijl_safepoint_wait_gc, "safepoint.c"; from_c = true)])
    # Two working sweeps of 30 cycles, then four stopped ones of 10.
    data = reduce(vcat, block.([11, 11, 12, 12, 12, 12], [100, 130, 160, 170, 180, 190]))
    line = first(U.thread_lines(U.thread_ticks(data, lookup, view(OWN, :)), 90))
    @test startswith(line, "threads (mean of 90, 6 samples): working 45.0,")
    @test occursin("stopped for the collector 45.0,", line)
end

@testset "the report turns samples into threads" begin
    lines = U.thread_lines([fill(tick([U.Stack()]; idle = 0), 20); fill(tick([U.Stack()]; idle = 1, file = "b.jl"), 10)], 8)
    @test lines == [
        "threads (mean of 8, 40 samples): working 6.0, contending for a lock 0.0, in CUDA calls or waits 0.0, stopped for the collector 0.0, idle 2.0, other 0.0",
        "work by file: a.jl 4.0, b.jl 2.0",
    ]
    @test only(U.thread_lines(U.ThreadTick[], 8)) == "threads: no default-thread samples"
    shared_name = "cache.jl"
    mixed = [U.ThreadSample(:lock, "b (lock.jl)", nothing), U.ThreadSample(:lock, shared_name, nothing),
             U.ThreadSample(:work, shared_name, U.Stack())]
    @test U.thread_lines([U.ThreadTick(UInt(1), mixed)], 3)[2:end] ==
          ["work by file: cache.jl 1.0", "lock waits by caller: cache.jl 1.0, b (lock.jl) 1.0"]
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
reader(inbox::AbstractChannel{<:Integer})::Integer = take!(inbox)
function blocked_step()::Nothing
    inbox = Channel{Int}(0)
    readers = [Threads.@spawn reader(inbox) for _ in 1:3]
    spin(2.5)
    foreach(number -> put!(inbox, number), 1:3)
    foreach(wait, readers)
    return nothing
end
"""The lines of the report of a run of `program` on a default thread."""
function report_of(program::Program, own::U.Sources)::Vector{String} where {Program}
    output = IOBuffer()
    U.reported(() -> fetch(Threads.@spawn :default program()), output, own; sample = true)
    return split(chomp(String(take!(output))), '\n')
end

@testset "a call chain reads outermost first, although stacks start at different heights" begin
    key(name::AbstractString)::U.FunctionKey = U.FunctionKey(name, "a.jl")
    stacks = [[key("search"), key("searches")], [key("searches"), key("program")], [key("search"), key("program")]]
    weights = [1]
    sets, calls = U.incidence([(1, stack) for stack in stacks], weights)
    @test U.label(only(U.grouped(sets, calls, weights))) == "program > searches > search (a.jl)"
end

@testset "a grouped chain reports the innermost function's samples" begin
    outer = U.FunctionKey("outer", "step.jl")
    inner = U.FunctionKey("inner", "step.jl")
    stacks = [fill([inner, outer], 19); [[outer]]]
    weights = ones(Int, length(stacks))
    sets, calls = U.incidence(enumerate(stacks), weights)
    group = only(U.grouped(sets, calls, weights))
    @test group.functions == [outer, inner]
    @test group.samples == BitSet(1:19)
end

@testset "functions in different files with the same basename stay separate" begin
    source = U.own_functions((frame(:solve, "$TREE/src/solve.jl"),), OWN)
    helper = U.own_functions((frame(:solve, "$TREE/test/solve.jl"),), OWN)
    weights = [1, 1]
    sets, calls = U.incidence(enumerate([source, helper]), weights)
    @test Set(U.label.(U.grouped(sets, calls, weights))) == Set(["solve (src/solve.jl)", "solve (test/solve.jl)"])
end

@testset "an anonymous function counts as the named function outside it" begin
    solve, wrapper = frame(:solve, "$TREE/src/solve.jl"), frame(Symbol("#3#4"), "$TREE/src/threads.jl")
    @test U.own_functions((wrapper, solve), OWN) == [U.FunctionKey("solve", "src/solve.jl")]
    @test only(U.own_functions((wrapper,), OWN)).name == "anonymous function"
    # A closure that a script calls directly keeps its own entry beside the script's.
    script = frame(Symbol("top-level scope"), "$TREE/src/threads.jl")
    @test [key.name for key in U.own_functions((wrapper, script), OWN)] == ["anonymous function", "top-level"]
    @test [key.name for key in U.own_functions((wrapper, solve, script), OWN)] == ["solve", "top-level"]
end

@testset "the report ranks functions by their own code beside the threads inside" begin
    inner, outer = U.FunctionKey("inner", "a.jl"), U.FunctionKey("outer", "a.jl")
    ticks = [fill(tick([[inner, outer], [outer]]), 3); tick([[inner, outer]])]
    @test U.function_lines(ticks) == ["functions (mean threads inside): outer (a.jl) 1.8, inner (a.jl) 1.0", "own code (mean threads): inner (a.jl) 1.0, outer (a.jl) 0.8"]
    @test isempty(U.function_lines([tick(U.Stack[]; idle = 1)]))
    slow = [tick([[inner]]; weight = 3.0f0), tick([[outer]]; weight = 1.0f0)]
    @test first(slow).weight isa Float32
    @test first(U.function_lines(slow)) == "functions (mean threads inside): inner (a.jl) 0.8, outer (a.jl) 0.2"
    @test isempty(U.function_lines([tick([[inner]]; weight = 0), tick(U.Stack[]; idle = 1)]))
    slow_outer = [fill(tick([[inner, outer]]; idle = 1), 20); tick([[outer]]; weight = 80, idle = 1)]
    @test first(U.function_lines(slow_outer)) == "functions (mean threads inside): outer (a.jl) 1.0, inner (a.jl) 0.2"
    @test Set(U.serial_lines(slow_outer, 2)) ==
          Set(["serial step: outer (a.jl) held 80% of the run with 1.0 of 2 threads busy",
               "serial step: inner (a.jl) held 20% of the run with 1.0 of 2 threads busy"])
end

@testset "serial steps count only the samples with at least half of threads idle" begin
    work = U.Stack([U.FunctionKey("mixed", "mixed.jl")])
    ticks = [fill(tick([work, U.Stack()]), 6); fill(tick([work]; idle = 1), 4)]
    weighted = [fill(tick([work, U.Stack()]), 6); fill(tick([work]; weight = 1.5, idle = 1), 4)]
    @test only(U.serial_lines(weighted, 2)) == "serial step: mixed (mixed.jl) held 50% of the run with 1.0 of 2 threads busy"
    @test only(U.serial_lines(view(ticks, :), 2)) == "serial step: mixed (mixed.jl) held 40% of the run with 1.0 of 2 threads busy"
    @test isempty(U.serial_lines([tick([work, work]), tick([work]; weight = 3)], 2))
end

@testset "two steps that overlap are both reported" begin
    key(name::AbstractString)::U.FunctionKey = U.FunctionKey(name, "a.jl")
    # Regression: one step erased the moments that it shared with another. Each step here runs the same helper.
    left, right = [key("helper"), key("left")], [key("helper"), key("right")]
    ticks = [fill(tick([left]; idle = 7), 4); fill(tick([left, right]; idle = 6), 6); fill(tick([right]; idle = 7), 4)]
    @test Set(U.serial_lines(ticks, 8)) == Set("serial step: $name (a.jl) held 71% of the run with 1.6 of 8 threads busy" for name in ("left", "right"))
    together = fill(tick([left, right]; idle = 6), 10)
    @test Set(U.serial_lines(together, 8)) == Set("serial step: $name (a.jl) held 100% of the run with 2.0 of 8 threads busy" for name in ("left", "right"))
end

@testset "a run names its serial step, not its parallel one" begin
    lines = report_of(HERE) do
        serial_searches()
        parallel_searches()
        blocked_step()
    end
    found(start::AbstractString)::Vector{String} = filter(startswith("WARMD-USE " * start), lines)
    functions = only(found("functions"))
    @test occursin("serial_searches", functions) && occursin("parallel_searches", functions) && occursin("usage_tests.jl", functions)
    if Threads.nthreads(:default) > 1 && Threads.nthreads(:interactive) > 0
        serial = join(found("serial step"), "\n")
        @test occursin("serial_searches", serial)
        @test occursin("blocked_step", serial)
        @test !occursin("busy_search > serial_searches", serial)
        @test !occursin("parallel_searches", serial)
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
    @test occursin("WARMD-USE threads: usage sampling disabled", String(take!(output)))
end

@testset "a plain script can skip usage sampling" begin
    mktemp() do path, script
        write(script, "1 + 1\n")
        flush(script)
        output = IOBuffer()
        result = withenv("WARMD_SAMPLE" => "no") do
            U.reported(() -> Base.include(Module(), path), output, HERE; sample = U.samples_threads(path))
        end
        @test result == 2
        text = String(take!(output))
        @test occursin("WARMD-USE wall ", text)
        @test occursin("WARMD-USE threads: usage sampling disabled", text)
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
