# Sample the tasks from a task on the interactive thread pool. Included in `Usage`.
#
# A stack read must never suspend a thread. `jl_record_backtrace` suspends the thread of a task that another thread
# holds, and beside the thread profiler that deadlocks the process (lock order: loader lock against signal lock).
# So the sampler first claims a task, which is possible only when no thread holds it. A waiting task that a thread
# still holds is usually that idle thread's last one, and the thread profiler records its stack.
#
# Julia's wall-time profiler (`Profile.@profile_walltime`) cannot serve here. It samples one random task at each tick,
# and Julia has one profiler, so it would replace the thread sampler.

const MAX_UNWOUND = 64  # waiting tasks read at each tick; more are sampled at random and weighted
const STACK_WORDS = 1024

"""The result of `jl_record_backtrace`: the words it wrote, and the thread that ran the task."""
struct Backtrace
    words::Csize_t
    thread::Cint
end

"""The field of `task` that names the thread that holds it, or -1. Julia keeps it right after the fields that it shows."""
tid_field(task::Task)::Ptr{Int16} =
    Ptr{Int16}(pointer_from_objref(task) + fieldoffset(Task, fieldcount(Task)) + sizeof(Int))

"""Take the free task `task` for the calling thread, so that no thread runs it. Return false when a thread holds it."""
claim(task::Task)::Bool =
    Threads.threadid(task) == 0 && @ccall(jl_set_task_tid(task::Any, (Threads.threadid() - 1)::Cint)::Cint) == 1

"""Give back a task that `claim` took."""
function release(task::Task)::Nothing
    GC.@preserve task unsafe_store!(tid_field(task), Int16(-1), :release)
    return nothing
end

"""Whether `tid_field` is where this Julia keeps a task's thread. `release` writes there, so try it on a spare task."""
function knows_task_layout()::Bool
    spare = Task(() -> nothing)
    GC.@preserve spare begin
        unsafe_load(tid_field(spare)) == -1 && claim(spare) || return false
        unsafe_load(tid_field(spare)) == Threads.threadid() - 1 || return false
        release(spare)
    end
    return Threads.threadid(spare) == 0
end

"""
The words of the stack of the waiting task `task`, or `nothing` when a read would not be safe: a sticky task stays with
its thread, and Julia's scheduler waits for a claimed task only in a pool of two threads or more.
"""
function waiting_words!(buffer::DenseVector{UInt}, task::Task)::Union{Nothing, Vector{UInt}}
    pool = Threads.threadpool(task)
    (task.sticky || pool === :foreign || Threads.threadpoolsize(pool) < 2) && return nothing
    claim(task) || return nothing
    try
        istaskdone(task) && return nothing
        result = @ccall jl_record_backtrace(task::Any, buffer::Ptr{UInt}, length(buffer)::Csize_t, 0::Cint)::Backtrace
        return buffer[1:Int(result.words)]
    finally
        release(task)
    end
end

"""
Whether `task` waits on something. A task in a condition, a channel, a lock, a timer or another task has a queue; a
running task has none, and a task that is ready to run sits in a work queue (`queues`).
"""
function waits(task::Task, queues::AbstractVector)::Bool
    queue = task.queue
    return queue !== nothing && !istaskdone(task) && !any(work -> work === queue, queues)
end

"""The stacks read at each tick, each distinct stack once. Stack 0 is one that the sampler could not read."""
struct RawTaskTick
    offset::Int
    weight::Float64
    blocked::Vector{@NamedTuple{id::UInt, stack::Int}}
    queued::Int
end

"""The task samples of one run."""
struct TaskSamples
    ticks::Vector{RawTaskTick}
    stacks::Dict{Vector{UInt}, Int}
end

"""The number of tasks in the work queues of the default threads."""
function queued_tasks()::Int
    total = 0
    for tid in Threads.threadpooltids(:default)
        work = Base.workqueue_for(tid)
        lock(work.lock)
        try
            task = work.queue.head
            while task isa Task
                total += 1
                task = task.next
            end
        finally
            unlock(work.lock)
        end
    end
    return total
end

"""Add one sample of all tasks to `samples`."""
function sample_tasks!(samples::TaskSamples, buffer::DenseVector{UInt})::Nothing
    offset = Profile.len_data()
    Profile.is_running() || return nothing
    queued = queued_tasks()
    queues = [Base.workqueue_for(tid).queue for tid in 1:Threads.maxthreadid()]
    tasks = filter!(task -> task !== current_task() && waits(task, queues), Task[task for task in @ccall(jl_live_tasks()::Vector{Any})])
    total = length(tasks)
    total > MAX_UNWOUND && (tasks = shuffle!(tasks)[1:MAX_UNWOUND])
    blocked = map(tasks) do task
        words = waiting_words!(buffer, task)
        stack = isnothing(words) ? 0 : get!(samples.stacks, words, length(samples.stacks) + 1)
        (; id = UInt(pointer_from_objref(task)), stack)
    end
    push!(samples.ticks, RawTaskTick(offset, total > MAX_UNWOUND ? total / MAX_UNWOUND : 1.0, blocked, queued))
    return nothing
end

"""
Sample the tasks every `DELAY` seconds on the interactive threads. Return a function that stops the sampler and returns
its samples, or the reason there are none.
"""
function start_task_samples()::Function
    Threads.nthreads(:interactive) > 0 || return () -> "no interactive thread"
    # The script has not started yet, so nothing here may throw into it.
    known = try
        knows_task_layout()
    catch problem
        problem isa InterruptException && rethrow()
        journal("warmd: cannot try the task layout: ", Base.invokelatest(sprint, showerror, problem))
        false
    end
    known || return () -> "this Julia lays tasks out otherwise"
    timer = Timer(DELAY; interval = DELAY)
    sampler = Threads.@spawn :interactive begin
        samples, buffer = TaskSamples(RawTaskTick[], Dict{Vector{UInt}, Int}()), Vector{UInt}(undef, STACK_WORDS)
        while isopen(timer) && Profile.is_running()
            try
                wait(timer)
            catch problem
                problem isa EOFError || rethrow()  # `close` wakes the wait with this
                break
            end
            sample_tasks!(samples, buffer)
        end
        samples
    end
    return function ()
        close(timer)
        try
            return fetch(sampler)
        catch problem
            problem isa TaskFailedException || rethrow()
            journal("warmd: the task sampler failed: ", Base.invokelatest(sprint, showerror, problem))
            return "the sampler failed; read the daemon log"
        end
    end
end

precompile(sample_tasks!, (TaskSamples, Vector{UInt}))

"""What the task that waits with the stack `frames`, innermost first, waits on."""
function wait_kind(frames::Frames, own::Sources)::Symbol where {Frames}
    found = :other
    for frame in frames
        isnothing(own_file(frame, own)) || break
        in_cuda(frame) && return :GPU
        found === :other || continue
        file = basename(string(frame.file))
        found = file == "channels.jl" ? :channel :
            file == "asyncevent.jl" ? :sleep :
            file == "lock.jl" ? (frame.func === :wait ? :event : :lock) :
            file == "task.jl" && frame.func in (:_wait, :sync_end, :_wait_multiple, :waitall, :fetch) ? :task :
            file in ("stream.jl", "process.jl", "filesystem.jl") ? :IO : :other
    end
    return found
end

"""
The task samples with their stacks looked up. A task that the sampler could not read gets the stack that the thread
sample beside it saw, if an idle thread holds it. Tasks outside the project's code drop out.
"""
function task_ticks(samples::TaskSamples, ticks::AbstractVector{ThreadTick}, own::Sources, lookup!::Lookup)::Vector{TaskTick} where {Lookup}
    stacks = Dict{Int, Tuple{Symbol, Stack}}()
    for (words, number) in samples.stacks
        frames = Iterators.flatten(lookup!(word) for word in words)
        stacks[number] = (wait_kind(frames, own), own_functions(frames, own))
    end
    return map(samples.ticks) do tick
        parked = isempty(ticks) ? Dict{UInt, BlockedTask}() : beside(ticks, tick.offset).parked
        blocked = BlockedTask[]
        for (; id, stack) in tick.blocked
            found = stack == 0 ? get(parked, id, nothing) : BlockedTask(stacks[stack]...)
            isnothing(found) || isempty(found.functions) || push!(blocked, found)
        end
        TaskTick(tick.offset, tick.weight, blocked, tick.queued)
    end
end
