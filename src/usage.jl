"""
Report how each `warmd run` used the box, so that no script has to measure it.
A slow sampling profiler (`DELAY`) splits the default threads' time into idle, collector, CUDA and work, by file and
function (`steps.jl`).
Julia threads without a task spin, so the box's CPU use counts them as busy; this report counts them as idle.
Exact counters give the collector's seconds, the wait for threads to stop, compile seconds and allocated bytes.
"""
module Usage

using Base.StackTraces: StackFrame
using Profile: Profile
using TOML: TOML

using ..WarmDaemon: JOURNAL, Pkg, UnwindCache, journal, journal_or_drop

"""
Seconds between samples: each one stops every thread for a moment, so a fast profiler would slow the run it measures.
macOS unwinds a stack far more slowly (libunwind's `findFDE` scans its table once per frame). At 0.1 s on macdev, the profiler
thread was busy in 77% of its samples, and each Julia thread waits while its stack unwinds.
"""
const DELAY = Sys.isapple() ? 1.0 : 0.1

"""
The `WARMD_SAMPLE` choice when it is unset: `no` on macOS. Apple's unwinder scans a table of every compiled function, so a
sample costs more as a warm daemon compiles more. At 1 s, the profiler of a macdev run still kept a third of a core busy.
"""
const DEFAULT_SAMPLE = Sys.isapple() ? "no" : "yes"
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

"""
Whether `WARMD_SAMPLE` asks for samples. `no` leaves the profiler to a script that `uses_profiler` misses; `yes` samples
on macOS (`DEFAULT_SAMPLE`).
"""
function sampling_chosen()::Bool
    choice = get(ENV, "WARMD_SAMPLE", DEFAULT_SAMPLE)
    choice in ("yes", "no") || throw(ArgumentError("WARMD_SAMPLE must be yes or no, got $choice"))
    return choice == "yes"
end

"""Whether to sample the threads of a run of the script at `path`."""
samples_threads(path::AbstractString)::Bool = sampling_chosen() && !uses_profiler(path)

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

"""The slow path of Base's `ReentrantLock`, which can spin or park the task."""
const LOCK_WAIT = :slowlock

"""Whether Julia's Base lock implementation owns this frame."""
function base_lock_frame(frame::StackFrame)::Bool
    frame.from_c && return false
    file = string(frame.file)
    basename(file) == "lock.jl" || return false
    info = frame.linfo
    info isa Core.CodeInstance && (info = info.def)
    info isa Core.MethodInstance && (info = info.def)
    info isa Method && return info.module === Base
    return file in ("lock.jl", "./lock.jl", string(which(lock, (ReentrantLock,)).file))
end

"""Whether this frame is the slow path of Base's `ReentrantLock`."""
is_lock_wait(frame::StackFrame)::Bool = frame.func === LOCK_WAIT && base_lock_frame(frame)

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
        for entry in values(Pkg.Types.read_manifest(manifest).deps)
            isnothing(entry.path) || push!(found, abspath(dirname(manifest), entry.path))
        end
    catch problem
        problem isa Union{Base.TOML.ParserError, Pkg.Types.PkgError, SystemError} || rethrow()
        journal("warmd: cannot read the project's packages: ", Base.invokelatest(sprint, showerror, problem))
    end
    return found
end

"""
Include `tree`, the path packages of `project`, and `script`.
Exclude WarmDaemon's own package directory outside `tree`.
"""
function sources(tree::AbstractString, project::Union{Nothing, AbstractString}, script::Union{Nothing, AbstractString})::Vector{Source}
    roots = spellings(tree)
    found = [Source(path, "") for path in roots]
    outside(path::AbstractString)::Bool = !any(root -> below(path, root), roots)
    warmd_package = spellings(dirname(@__DIR__))
    packages = isnothing(project) ? String[] : path_packages(project)
    for package in packages, path in spellings(package)
        outside(path) && !any(directory -> below(path, directory), warmd_package) && push!(found, Source(path, basename(path) * "/"))
    end
    isnothing(script) || foreach(path -> outside(path) && push!(found, Source(path, basename(path))), spellings(script))
    return found
end

"""
`sources` with the names that a report gives to the files and functions of its frames, each worked out once.
A long run has a few thousand of them in millions of frames. One task reads and fills the names.
"""
struct NamedSources{Own <: Sources} <: AbstractVector{Source}
    sources::Own
    files::Dict{Symbol, Union{Nothing, String}}
    functions::Dict{Symbol, String}
end
NamedSources(own::Sources) = NamedSources(own, Dict{Symbol, Union{Nothing, String}}(), Dict{Symbol, String}())
Base.size(own::NamedSources) = size(own.sources)
Base.getindex(own::NamedSources, index::Int) = own.sources[index]

own_file(frame::StackFrame, own::NamedSources)::Union{Nothing, String} =
    frame.from_c ? nothing : get!(() -> own_file(frame, own.sources), own.files, frame.file)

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

"""The function that asked for the lock on the stack `frames`, innermost first, with its file."""
function lock_caller(frames::Frames, own::Sources)::String where {Frames}
    outside = Iterators.drop(Iterators.dropwhile(!is_lock_wait, frames), 1)
    for frame in outside
        (frame.from_c || frame.func in (Symbol(""), Symbol("macro expansion")) || base_lock_frame(frame)) && continue
        return "$(function_name(frame.func)) ($(something(own_file(frame, own), string(frame.file))))"
    end
    return "unknown caller"
end

"""
Classify the stack `frames`, innermost first. Return a source file for project work.
A task that waits runs the scheduler on top of its own stack.
Read the frames above the tree's innermost frame first.
"""
function thread_state(frames::Frames, asleep::Bool, own::Sources)::@NamedTuple{state::Symbol, place::Union{Nothing, String}} where {Frames}
    asleep && return (; state = :idle, place = nothing)
    idle, locked, cuda, owner = false, false, false, nothing
    for frame in frames
        owner = own_file(frame, own)
        isnothing(owner) || break
        frame.func in STOPPED && return (; state = :collector, place = nothing)
        idle |= frame.func in SCHEDULER
        locked |= is_lock_wait(frame)
        cuda |= in_cuda(frame)
    end
    idle && return (; state = :idle, place = nothing)
    locked && return (; state = :lock, place = nothing)
    cuda && return (; state = :cuda, place = nothing)
    isnothing(owner) && return (; state = :other, place = nothing)
    return (; state = :work, place = owner)
end

include("steps.jl")

"""
Visit each profile block with its thread, sleep flag, and frames.
Pass its cycle clock and sweep number too. A repeated thread starts the next sweep.
"""
function each_profile_sample(visit::Visit, data::AbstractVector{<:Unsigned}, lookup::AbstractDict)::Nothing where {Visit}
    first_word, sweep, seen = firstindex(data), 0, Set{Int}()
    for index in eachindex(data)
        Profile.is_block_end(data, index) || continue
        words = view(data, first_word:(index - Profile.nmeta - 2))
        first_word = index + 1
        thread = Int(data[index - Profile.META_OFFSET_THREADID])
        if isempty(seen) || thread in seen
            empty!(seen)
            sweep += 1
        end
        push!(seen, thread)
        asleep = data[index - Profile.META_OFFSET_SLEEPSTATE] == 2
        frames = Iterators.flatten(get(lookup, word, ()) for word in words)
        visit(thread, asleep, frames, data[index - Profile.META_OFFSET_CPUCYCLECLOCK], sweep)
    end
    return nothing
end

"""
Use half of each neighboring clock gap as the sweep's time weight.
Normalize the weights to a mean of one.
Use equal weights if the clock runs backward or all gaps are zero.
A sweep can take longer when working threads have deeper stacks.
"""
function tick_weights(clocks::AbstractVector{Clock})::Vector{typeof(float(zero(Clock)))} where {Clock <: Unsigned}
    zero_weight = float(zero(Clock))
    weights = fill(zero_weight, length(clocks))
    issorted(clocks) || return fill!(weights, one(zero_weight))
    for (index, (earlier, later)) in enumerate(zip(clocks, Iterators.drop(clocks, 1)))
        half_gap = float(later - earlier) / 2
        weights[index] += half_gap
        weights[index + 1] += half_gap
    end
    total = sum(weights)
    iszero(total) && return fill!(weights, one(zero_weight))
    weights .*= length(clocks) / total
    return weights
end

"""
Collect weighted sweeps from `data` and `lookup` returned by `Profile.retrieve`.
Keep the samples from default threads.
"""
function thread_ticks(data::AbstractVector{<:Unsigned}, lookup::AbstractDict, own::Sources)::Vector{<:ThreadTick}
    pool, own = Threads.threadpooltids(:default), NamedSources(own)
    clocks, samples = eltype(data)[], Vector{ThreadSample}[]
    each_profile_sample(data, lookup) do thread, asleep, frames, clock, sweep
        if sweep > length(clocks)
            push!(clocks, clock)
            push!(samples, ThreadSample[])
        end
        thread in pool || return
        (; state, place) = thread_state(frames, asleep, own)
        state === :lock && (place = lock_caller(frames, own))
        push!(last(samples), ThreadSample(state, place, state in (:idle, :lock) ? nothing : own_functions(frames, own)))
    end
    return ThreadTick.(tick_weights(clocks), samples)
end

"""
Lines that give the mean number of the `threads` default threads in each state, the files with the most work, and the
functions that waited most for a lock.
"""
function thread_lines(ticks::AbstractVector{<:ThreadTick}, threads::Integer)::Vector{String}
    isempty(ticks) && return ["threads: no default-thread samples"]
    zero_weight = zero(first(ticks).weight)
    states = Dict{Symbol, typeof(zero_weight)}()
    places = Dict{@NamedTuple{state::Symbol, place::String}, typeof(zero_weight)}()
    for tick in ticks, sample in tick.samples
        states[sample.state] = get(states, sample.state, zero_weight) + tick.weight
        isnothing(sample.place) && continue
        key = (; sample.state, sample.place)
        places[key] = get(places, key, zero_weight) + tick.weight
    end
    total = sum(values(states); init = zero_weight)
    total == 0 && return ["threads: no default-thread samples"]
    mean_threads(weight::Real)::String = tenths(threads * weight / total)
    part(label::AbstractString, state::Symbol)::String = "$label $(mean_threads(get(states, state, zero_weight)))"
    line = "threads (mean of $threads, $(sum(tick -> length(tick.samples), ticks)) samples): " * join([
        part("working", :work), part("contending for a lock", :lock), part("in CUDA calls or waits", :cuda), part("stopped for the collector", :collector),
        part("idle", :idle), part("other", :other),
    ], ", ")
    lines = [line]
    for section in ((; title = "work by file", state = :work), (; title = "lock waits by caller", state = :lock))
        found = [(; key.place, weight) for (key, weight) in places if key.state === section.state]
        most = first(sort!(found; by = entry -> (entry.weight, entry.place), rev = true), TOP_FILES)
        isempty(most) || push!(lines, "$(section.title): " * join(["$(entry.place) $(mean_threads(entry.weight))" for entry in most], ", "))
    end
    return lines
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

"""
Start the sampler with `delay` seconds between samples.
Return a function that stops the sampler and restores its settings.
That function passes the raw samples and weighted ticks to its argument.
Return the report's thread lines from that function.
A script that reached the profiler anyway keeps its own samples, and the lines say so.
"""
function start_samples(own::Sources, delay::Real)::Function
    previous_words, previous_delay = Profile.init()
    Profile.init(; n = BUFFER_WORDS, delay)
    sample_words, sample_delay = Profile.init()
    try
        Profile.clear()
        Profile.start_timer()
    catch
        Profile.is_running() || Profile.init(; n = previous_words, delay = previous_delay)
        rethrow()
    end
    function finish(read_samples::Read)::Vector{String} where {Read}
        full = Profile.is_buffer_full()  # Julia stops the timer when the buffer fills
        current_words, current_delay = Profile.init()
        ours = current_words == sample_words && current_delay == sample_delay && (full || Profile.is_running())
        UnwindCache.stop_sampler()
        try
            lines = full ? ["threads: the sample buffer filled, so the samples miss the end of the run"] : String[]
            if ours
                data, lookup = Profile.retrieve()
                ticks = thread_ticks(data, lookup, own)
                read_samples(data, lookup, ticks)
                append!(lines, thread_lines(ticks, Threads.nthreads(:default)))
                append!(lines, step_lines(ticks, Threads.nthreads(:default)))
            else
                lines = ["threads: not sampled, since the script used the profiler"]
            end
            return lines
        finally
            ours && Profile.clear()
            Profile.init(; n = previous_words, delay = previous_delay)
        end
    end
    return finish
end

"""
    reported(work, output, own; sample)

Return `work()`, and write its usage report to `output` when it ends, also when it throws.
Pass `sample = false` to leave the profiler available to the script.
"""
function reported(work::F, output::IO, own::Sources; sample::Bool)::Any where {F}
    gpu_log = tempname()
    finish_samples = sample ? start_samples(own, DELAY) : Returns(["threads: usage sampling disabled"])
    Base.cumulative_compile_timing(true)
    meter, before = start_gpu_meter(gpu_log), counters()
    try
        return work()
    finally
        after = counters()
        thread_report = try
            finish_samples(Returns(nothing))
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

include("suite_profile.jl")

end
