"""
Report how each `warmd run` used the box, so that no script has to measure it.
A slow sampling profiler (`DELAY`) splits the default threads' time into idle, collector, CUDA and work.
Julia threads without a task spin, so the box's CPU use counts them as busy; this report counts them as idle.
Exact counters give the collector's seconds, the wait for threads to stop, compile seconds and allocated bytes.
"""
module Usage

using Base.StackTraces: StackFrame
using Profile: Profile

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

"""Whether `frame` is Julia code below the directory `tree`."""
function in_tree(frame::StackFrame, tree::AbstractString)::Bool
    frame.from_c && return false
    file = string(frame.file)
    length_in_bytes = ncodeunits(tree)
    return startswith(file, tree) && ncodeunits(file) > length_in_bytes &&
           (endswith(tree, '/') || codeunit(file, length_in_bytes + 1) == UInt8('/'))
end

"""Whether `frame` is Julia code of CUDA.jl."""
in_cuda(frame::StackFrame)::Bool = !frame.from_c && occursin(r"[/\\]CUDA(Core|)[/\\]", string(frame.file))

"""
The state of a thread whose stack is `frames`, innermost first, with the source file of its work, or `nothing`.
A task that waits runs the scheduler on top of its own stack, so read the frames above the tree's innermost one first.
"""
function thread_state(frames::Frames, asleep::Bool, tree::AbstractString)::@NamedTuple{state::Symbol, file::Union{Nothing, String}} where {Frames}
    asleep && return (; state = :idle, file = nothing)
    idle, cuda, owner = false, false, nothing
    for frame in frames
        if in_tree(frame, tree)
            owner = frame
            break
        end
        frame.func in STOPPED && return (; state = :collector, file = nothing)
        idle |= frame.func in SCHEDULER
        cuda |= in_cuda(frame)
    end
    idle && return (; state = :idle, file = nothing)
    cuda && return (; state = :cuda, file = nothing)
    isnothing(owner) && return (; state = :other, file = nothing)
    return (; state = :work, file = relpath(string(owner.file), tree))
end

"""The samples of the default threads in each state, and of the working ones by source file. `data` and `lookup` come from `Profile.retrieve`."""
function thread_counts(data::AbstractVector{<:Unsigned}, lookup::AbstractDict, tree::AbstractString)::NamedTuple
    states, files, first_word = Dict{Symbol, Int}(), Dict{String, Int}(), firstindex(data)
    pool = Threads.threadpooltids(:default)
    for index in eachindex(data)
        Profile.is_block_end(data, index) || continue
        words = view(data, first_word:(index - Profile.nmeta - 2))
        first_word = index + 1
        Int(data[index - Profile.META_OFFSET_THREADID]) in pool || continue
        frames = Iterators.flatten(get(lookup, word, ()) for word in words)
        (; state, file) = thread_state(frames, data[index - Profile.META_OFFSET_SLEEPSTATE] == 2, tree)
        states[state] = get(states, state, 0) + 1
        isnothing(file) || (files[file] = get(files, file, 0) + 1)
    end
    return (; states, files)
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

"""The mean of `nvidia-smi`'s GPU readings in `text`, one percentage per line, as a line of the report, or `nothing` without readings."""
function gpu_line(text::AbstractString)::Union{Nothing, String}
    total, samples = 0, 0
    for line in eachsplit(text, '\n')
        reading = tryparse(Int, line)
        isnothing(reading) && continue
        0 <= reading <= 100 || continue
        total += reading
        samples += 1
    end
    samples == 0 && return nothing
    return "GPU: mean box-wide device utilization $(round(Int, total / samples))% ($samples device samples)"
end

"""
Start logging utilization of the box's NVIDIA GPUs to `output` once a second.
Return `nothing` if the meter is unavailable. Log failures to start it.
"""
function start_gpu_meter(output::AbstractString)::Union{Nothing, Base.Process}
    haskey(ENV, "HQ_RESOURCE_REQUEST_gpus") || return nothing
    program = findfirst(name -> !isnothing(Sys.which(name)), NVIDIA_SMI)
    isnothing(program) && return nothing
    command = `$(NVIDIA_SMI[program]) --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 1`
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

"""
Start the slow sampler. Return a function that stops it, restores the profiler settings and returns the report's thread lines.
A script that reached the profiler anyway keeps its own samples, and the lines say so.
"""
function start_samples(tree::AbstractString)::Function
    previous_words, previous_delay = Profile.init()
    Profile.init(; n = BUFFER_WORDS, delay = DELAY)
    sample_words, sample_delay = Profile.init()
    Profile.clear()
    Profile.start_timer()
    function finish()::Vector{String}
        full = Profile.is_buffer_full()  # Julia stops the timer when the buffer fills
        current_words, current_delay = Profile.init()
        own = current_words == sample_words && current_delay == sample_delay && (full || Profile.is_running())
        Profile.stop_timer()
        lines = full ? ["threads: the sample buffer filled, so the samples miss the end of the run"] : String[]
        if own
            data, lookup = Profile.retrieve()
            (; states, files) = thread_counts(data, lookup, tree)
            append!(lines, thread_lines(states, files, Threads.nthreads(:default)))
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
    reported(work, output, tree; sample)

Return `work()`, and write its usage report to `output` when it ends, also when it throws.
Pass `sample = false` for a script that runs `Profile` itself (`uses_profiler`): the profiler stays the script's, and the report has no thread lines.
"""
function reported(work::F, output::IO, tree::AbstractString; sample::Bool)::Any where {F}
    gpu_log = tempname()
    finish_samples = sample ? start_samples(tree) : () -> ["threads: not sampled, since the script uses the profiler"]
    Base.cumulative_compile_timing(true)
    meter, before = start_gpu_meter(gpu_log), counters()
    try
        return work()
    finally
        after = counters()
        thread_report = finish_samples()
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
