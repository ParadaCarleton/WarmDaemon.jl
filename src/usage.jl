"""
Report how each `warmd run` used the box, so that no script has to measure it.
A slow sampling profiler (`DELAY`) splits the default threads' time into idle, collector, CUDA and work, by file and
function (`steps.jl`). A second sampler (`task_samples.jl`) reads the stacks of the tasks that wait.
Julia threads without a task spin, so the box's CPU use counts them as busy; this report counts them as idle.
Exact counters give the collector's seconds, the wait for threads to stop, compile seconds and allocated bytes.
"""
module Usage

using Base.StackTraces: StackFrame
using Profile: Profile
using TOML: TOML
using Random: shuffle!

using ..WarmDaemon: JOURNAL, journal

const DELAY = 0.1  # seconds between samples: each one stops every thread for a moment, so a fast profiler would slow the run it measures
const BUFFER_WORDS = 40_000_000  # an hour of samples of 32 threads with stacks of about 30 frames
const TOP_FILES = 6
const NVIDIA_SMI = ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi")  # WSL keeps it off the PATH

"""The file of the last run's report, set by the daemon before it serves. The client prints it, so the script's own output stays as the script wrote it."""
const REPORT_PATH = Ref{Union{Nothing, String}}(nothing)

"""The string literals in the expression `part`, in order."""
literals(part::Any)::Vector{String} = part isa String ? [part] : part isa Expr ? reduce(vcat, map(literals, part.args); init = String[]) : String[]

"""Whether `part` names `Profile`. Add the literal path of each `include` call in it to `included`."""
function names_profiler!(included::Vector{String}, part::Any)::Bool
    part === :Profile && return true
    part isa QuoteNode && return part.value === :Profile
    part isa Expr || return false
    if part.head === :call && first(part.args) === :include
        names = literals(part)
        isempty(names) || push!(included, joinpath(names...))
    end
    return any(argument -> names_profiler!(included, argument), part.args)
end

"""
Whether the script at `path`, or a file it includes, names `Profile`. Join the string literals of each `include` call, as in
`include(joinpath(@__DIR__, "a.jl"))`; a path that the script computes otherwise is missed.
Julia has one profiler per process, and Julia 1.14 refuses `Profile.init` while it runs.
"""
function uses_profiler(path::AbstractString, seen::Set{String} = Set{String}())::Bool
    source = abspath(path)
    (source in seen || !isfile(source)) && return false
    push!(seen, source)
    included = String[]
    names_profiler!(included, Meta.parseall(read(source, String); filename = source)) && return true
    return any(file -> uses_profiler(joinpath(dirname(source), file), seen), included)
end

"""Whether to sample the threads of a run of the script at `path`. `WARMD_SAMPLE=no` leaves the profiler to a script that `uses_profiler` misses."""
function samples_threads(path::AbstractString)::Bool
    choice = get(ENV, "WARMD_SAMPLE", "yes")
    choice in ("yes", "no") || throw(ArgumentError("WARMD_SAMPLE must be yes or no, got $choice"))
    return choice == "yes" && !uses_profiler(path)
end

"""`work(report)` with the report file at `path` open for writing. Without that file, journal the reason and discard the report: the script still runs."""
function with_report(work::F, path::AbstractString)::Any where {F}
    report = try
        open(path, "w")
    catch problem
        problem isa SystemError || rethrow()
        journal("warmd: cannot open the usage report: ", Base.invokelatest(sprint, showerror, problem))
        devnull
    end
    try
        return work(report)
    finally
        close(report)
    end
end

"""Functions of Julia's scheduler that run while a thread looks for a task."""
const SCHEDULER = (:multiq_deletemin, :multiq_check_empty, :yield_os_thread, :trypoptask, :poptask, :jl_task_get_next, :ijl_task_get_next)

"""Functions in which a thread waits for a collection to end."""
const STOPPED = (:jl_safepoint_wait_gc, :ijl_safepoint_wait_gc)

"""`number` with one decimal."""
tenths(number::Real)::String = string(round(float(number); digits = 1))

"""A directory, or one file, of the code of the project that runs, and the prefix of its files' names in the report."""
struct Source
    path::String
    prefix::String
end

"""The code of the project that runs."""
const Sources = AbstractVector{Source}

"""`path` as given and with its links resolved, as frames can name it either way."""
spellings(path::AbstractString)::Vector{String} = unique!([abspath(path), ispath(path) ? realpath(path) : abspath(path)])

"""Whether `path` is `directory` or lies below it."""
below(path::AbstractString, directory::AbstractString)::Bool =
    path == directory || startswith(path, endswith(directory, '/') ? directory : directory * '/')

"""
The directories of the packages that the project at `project` takes by path: those in its manifest, and its own when it
is a package. A project without a manifest, or with a broken one, gives none.
"""
function path_packages(project::AbstractString)::Vector{String}
    isfile(project) || return String[]
    found = String[]
    try
        haskey(TOML.parsefile(project), "uuid") && push!(found, dirname(abspath(project)))
        manifest = Base.project_file_manifest_path(project)
        (isnothing(manifest) || !isfile(manifest)) && return found
        for entries in values(get(TOML.parsefile(manifest), "deps", Dict{String, Any}())), entry in entries
            haskey(entry, "path") && push!(found, abspath(dirname(manifest), entry["path"]))
        end
    catch problem
        problem isa Union{Base.TOML.ParserError, SystemError} || rethrow()
        journal("warmd: cannot read the project's packages: ", Base.invokelatest(sprint, showerror, problem))
    end
    return found
end

"""
The code of a run: the directory `tree`, the packages that `project` takes by path from elsewhere, and `script` when
it lies outside `tree`. Julia's own depots and this package do not count, unless they are in `tree`.
"""
function sources(tree::AbstractString, project::Union{Nothing, AbstractString}, script::Union{Nothing, AbstractString})::Vector{Source}
    roots = spellings(tree)
    found = [Source(path, "") for path in roots]
    outside(path::AbstractString)::Bool = !any(root -> below(path, root), roots)
    skipped = [Base.DEPOT_PATH; dirname(@__DIR__)]
    packages = isnothing(project) ? String[] : path_packages(project)
    for package in packages, path in spellings(package)
        outside(path) && !any(directory -> below(path, directory), skipped) && push!(found, Source(path, basename(path) * "/"))
    end
    isnothing(script) || foreach(path -> outside(path) && push!(found, Source(path, basename(path))), spellings(script))
    return found
end

"""The name in the report of the file of `frame` when it is Julia code of `own`, else `nothing`."""
function own_file(frame::StackFrame, own::Sources)::Union{Nothing, String}
    frame.from_c && return nothing
    file = string(frame.file)
    for source in own
        below(file, source.path) || continue
        file == source.path && return isempty(source.prefix) ? nothing : source.prefix
        return source.prefix * relpath(file, source.path)
    end
    return nothing
end

"""Whether `frame` is Julia code of CUDA.jl."""
in_cuda(frame::StackFrame)::Bool = !frame.from_c && occursin(r"[/\\]CUDA(Core|)[/\\]", string(frame.file))

"""
The state of a thread whose stack is `frames`, innermost first, with the source file of its work, or `nothing`.
A task that waits runs the scheduler on top of its own stack, so read the frames above the tree's innermost one first.
"""
function thread_state(frames::Frames, asleep::Bool, own::Sources)::@NamedTuple{state::Symbol, file::Union{Nothing, String}} where {Frames}
    asleep && return (; state = :idle, file = nothing)
    idle, cuda, owner = false, false, nothing
    for frame in frames
        owner = own_file(frame, own)
        isnothing(owner) || break
        frame.func in STOPPED && return (; state = :collector, file = nothing)
        idle |= frame.func in SCHEDULER
        cuda |= in_cuda(frame)
    end
    idle && return (; state = :idle, file = nothing)
    cuda && return (; state = :cuda, file = nothing)
    isnothing(owner) && return (; state = :other, file = nothing)
    return (; state = :work, file = owner)
end

include("steps.jl")
include("task_samples.jl")

"""
The samples of the default threads in each state, of the working ones by source file, and each tick of the sampler.
`data` and `lookup` come from `Profile.retrieve`. A tick ends when a thread comes a second time.
"""
function thread_counts(data::AbstractVector{<:Unsigned}, lookup::AbstractDict, own::Sources)::NamedTuple
    states, files, first_word = Dict{Symbol, Int}(), Dict{String, Int}(), firstindex(data)
    pool = Threads.threadpooltids(:default)
    ticks, seen, stacks, busy, last_end = ThreadTick[], Set{Int}(), Stack[], 0, 0
    parked = Dict{UInt, BlockedTask}()
    function close_tick!()::Nothing
        isempty(seen) || push!(ticks, ThreadTick(last_end, busy, copy(stacks), copy(parked)))
        empty!(parked)
        empty!(seen)
        empty!(stacks)
        busy = 0
        return nothing
    end
    for index in eachindex(data)
        Profile.is_block_end(data, index) || continue
        words = view(data, first_word:(index - Profile.nmeta - 2))
        first_word = index + 1
        thread = Int(data[index - Profile.META_OFFSET_THREADID])
        thread in seen && close_tick!()
        push!(seen, thread)
        last_end = index
        thread in pool || continue
        frames = Iterators.flatten(get(lookup, word, ()) for word in words)
        (; state, file) = thread_state(frames, data[index - Profile.META_OFFSET_SLEEPSTATE] == 2, own)
        states[state] = get(states, state, 0) + 1
        isnothing(file) || (files[file] = get(files, file, 0) + 1)
        if state === :idle
            functions = own_functions(frames, own)
            id = UInt(data[index - Profile.META_OFFSET_TASKID])
            isempty(functions) || (parked[id] = BlockedTask(wait_kind(frames, own), functions))
            continue
        end
        busy += 1
        push!(stacks, own_functions(frames, own))
    end
    close_tick!()
    return (; states, files, ticks)
end

"""Lines that give the mean number of the `threads` default threads in each state, and the files with the most work."""
function thread_lines(states::AbstractDict{Symbol, <:Integer}, files::AbstractDict{String, <:Integer}, threads::Integer)::Vector{String}
    samples = sum(values(states); init = 0)
    samples == 0 && return ["threads: no default-thread samples"]
    mean_threads(count::Integer)::String = tenths(threads * count / samples)
    part(label::AbstractString, state::Symbol)::String = "$label $(mean_threads(get(states, state, 0)))"
    line = "threads (mean of $threads, $samples samples): " * join([
        part("working", :work), part("in CUDA calls or waits", :cuda), part("stopped for the collector", :collector),
        part("idle", :idle), part("other", :other),
    ], ", ")
    isempty(files) && return [line]
    busiest = first(sort!(collect(files); by = last, rev = true), TOP_FILES)
    return [line, "work by file: " * join(["$file $(mean_threads(count))" for (file, count) in busiest], ", ")]
end

"""Report GPU readings from `text`. Each line gives a device index and utilization percentage."""
function gpu_line(text::AbstractString)::Union{Nothing, String}
    total, samples, idle, longest = 0, 0, 0, 0
    stretches = Dict{Int, Int}()
    for line in eachsplit(text, '\n')
        fields = split(line, ','; limit = 2)
        length(fields) == 2 || continue
        index_text, utilization_text = fields
        device = tryparse(Int, index_text)
        isnothing(device) && continue
        reading = tryparse(Int, utilization_text)
        stretch = reading === 0 ? get(stretches, device, 0) + 1 : 0
        stretches[device] = stretch
        (isnothing(reading) || !(0 <= reading <= 100)) && continue
        total += reading
        samples += 1
        idle += reading == 0
        longest = max(longest, stretch)
    end
    samples == 0 && return nothing
    line = "GPU: mean box-wide device utilization $(round(Int, total / samples))% ($samples device samples)"
    idle == 0 && return line
    return "$line, idle in $idle of them, longest idle streak on one device (samples): $longest"
end

"""
Start logging utilization of the box's NVIDIA GPUs to `output` once a second.
Return `nothing` if the meter is unavailable. Log failures to start it.
"""
function start_gpu_meter(output::AbstractString)::Union{Nothing, Base.Process}
    haskey(ENV, "HQ_RESOURCE_REQUEST_gpus") || return nothing
    program = findfirst(name -> !isnothing(Sys.which(name)), NVIDIA_SMI)
    isnothing(program) && return nothing
    command = `$(NVIDIA_SMI[program]) --query-gpu=index,utilization.gpu --format=csv,noheader,nounits -l 1`
    try
        return run(pipeline(command; stdout = output, stderr = JOURNAL[]); wait = false)
    catch problem
        problem isa Union{Base.IOError, SystemError} || rethrow()
        journal("warmd: cannot start the GPU meter: ", Base.invokelatest(sprint, showerror, problem))
        return nothing
    end
end

"""The line of exact counters between two readings of `counters`."""
function counter_line(before::NamedTuple, after::NamedTuple)::String
    collector = Base.GC_Diff(after.collector, before.collector)
    seconds(nanoseconds::Real)::String = "$(tenths(nanoseconds / 1.0e9)) s"
    return join([
        "wall $(seconds(after.clock - before.clock))",
        "collector $(seconds(collector.total_time)) in $(collector.pause) pauses",
        "waiting for threads to stop $(seconds(after.collector.total_time_to_safepoint - before.collector.total_time_to_safepoint))",
        "compiling $(seconds(after.compile_ns - before.compile_ns)) summed over threads",
        "allocated $(tenths(collector.allocd / 2^30)) GiB",
    ], ", ")
end

"""Read the clock, collector counters and cumulative compile time."""
function counters()::NamedTuple
    wall_ns, collector = time_ns(), Base.gc_num()
    compile_ns, _ = Base.cumulative_compile_time_ns()
    return (; clock = wall_ns, collector, compile_ns)
end

"""The lines about functions, serial steps and waiting tasks. `samples` is the reason when the tasks have no samples."""
function step_lines(ticks::AbstractVector{ThreadTick}, samples::Union{TaskSamples, String}, own::Sources, threads::Integer)::Vector{String}
    isempty(ticks) && return String[]
    cache = Dict{UInt, Vector{StackFrame}}()
    lookup!(word::UInt)::Vector{StackFrame} = get!(() -> Base.StackTraces.lookup(Ptr{Cvoid}(word)), cache, word)
    tasks = samples isa TaskSamples ? task_ticks(samples, ticks, own, lookup!) : TaskTick[]
    lines = [function_line(ticks); serial_lines(moments(ticks, tasks), threads); waiting_line(tasks); queued_line(ticks, tasks, threads)]
    samples isa String && push!(lines, "waiting tasks: not sampled, $samples")
    return String[line for line in lines if !isnothing(line)]
end

"""
Start the slow sampler. Return a function that stops it, restores the profiler settings and returns the report's thread lines.
A script that reached the profiler anyway keeps its own samples, and the lines say so.
"""
function start_samples(own::Sources)::Function
    previous_words, previous_delay = Profile.init()
    Profile.init(; n = BUFFER_WORDS, delay = DELAY)
    sample_words, sample_delay = Profile.init()
    Profile.clear()
    Profile.start_timer()
    finish_tasks = start_task_samples()
    function finish()::Vector{String}
        task_samples = finish_tasks()
        full = Profile.is_buffer_full()  # Julia stops the timer when the buffer fills
        current_words, current_delay = Profile.init()
        ours = current_words == sample_words && current_delay == sample_delay && (full || Profile.is_running())
        Profile.stop_timer()
        lines = full ? ["threads and tasks: the sample buffer filled, so the samples miss the end of the run"] : String[]
        if ours
            data, lookup = Profile.retrieve()
            (; states, files, ticks) = thread_counts(data, lookup, own)
            append!(lines, thread_lines(states, files, Threads.nthreads(:default)))
            append!(lines, step_lines(ticks, task_samples, own, Threads.nthreads(:default)))
            Profile.clear()
        else
            lines = ["threads: not sampled, since the script used the profiler"]
        end
        Profile.init(; n = previous_words, delay = previous_delay)
        return lines
    end
    return finish
end

"""
    reported(work, output, own; sample)

Return `work()`, and write its usage report to `output` when it ends, also when it throws.
Pass `sample = false` for a script that runs `Profile` itself (`uses_profiler`): the profiler stays the script's, and the report has no thread lines.
"""
function reported(work::F, output::IO, own::Sources; sample::Bool)::Any where {F}
    gpu_log = tempname()
    finish_samples = sample ? start_samples(own) : () -> ["threads: not sampled, since the script uses the profiler"]
    Base.cumulative_compile_timing(true)
    meter, before = start_gpu_meter(gpu_log), counters()
    try
        return work()
    finally
        after = counters()
        thread_report = try
            finish_samples()
        catch problem
            problem isa InterruptException && rethrow()
            journal("warmd: the usage report failed: ", Base.invokelatest(sprint, showerror, problem, catch_backtrace()))
            ["threads: the report failed; read the daemon log"]
        end
        Base.cumulative_compile_timing(false)
        isnothing(meter) || (kill(meter); wait(meter))
        lines = [counter_line(before, after)]
        gpu = isfile(gpu_log) ? gpu_line(read(gpu_log, String)) : nothing
        isnothing(meter) || push!(lines, something(gpu, "GPU: no device samples"))
        append!(lines, thread_report)
        rm(gpu_log; force = true)
        try
            foreach(line -> println(output, "WARMD-USE ", line), lines)
            flush(output)
        catch problem
            problem isa Union{Base.IOError, SystemError} || rethrow()
            journal("warmd: cannot write the usage report: ", Base.invokelatest(sprint, showerror, problem))
        end
    end
end

end
