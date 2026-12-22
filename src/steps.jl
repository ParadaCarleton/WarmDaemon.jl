# Turn thread and task samples into the report's lines about functions. Included in `Usage`.

"""Identify a project function by its name and project-relative file."""
struct FunctionKey
    name::String
    file::String
end

"""The project's functions on one stack, innermost first, each once."""
const Stack = Vector{FunctionKey}

"""A task that waited: what it waited on, and its stack."""
struct BlockedTask
    wait::Symbol
    functions::Stack
end

"""
One sample of all default threads: its end in the profile buffer, the threads that were not idle, their stacks, and the
waiting tasks that idle threads held.
"""
struct ThreadTick
    offset::Int
    busy::Int
    stacks::Vector{Stack}
    parked::Dict{UInt, BlockedTask}
end

"""
One sample of the tasks: the length of the profile buffer at that moment, the tasks that waited, the number each stands
for, and the sticky tasks that were queued on a default thread.
"""
struct TaskTick
    offset::Int
    weight::Float64
    blocked::Vector{BlockedTask}
    queued::Int
end

const TOP_FUNCTIONS = 6
const TOP_SERIAL = 3
const TOP_WAITING = 4
const SERIAL_SHARE = 0.2  # the least share of the run that makes a serial step worth a line
const SAME_GROUP = 0.95  # functions whose samples overlap this much share one entry
const QUEUED_SHARE = 0.05  # the least share of the run with a queued task beside an idle thread that makes a line

"""The name of the function `func`: a closure and a keyword body count as the function that holds them."""
function function_name(func::Symbol)::String
    text = string(func)
    occursin("threadsfor_fun", text) && return "@threads loop"
    startswith(text, '#') || return text
    holder = match(r"^#+(?:kw#+)?([^#]+)", text)
    (isnothing(holder) || all(isdigit, holder[1])) && return "anonymous function"
    return String(holder[1])
end

"""The functions of `own` on the stack `frames`, innermost first, each once."""
function own_functions(frames::Frames, own::Sources)::Stack where {Frames}
    found = Stack()
    for frame in frames
        # An inlined macro body has a frame of its own beside the frame of the function that holds it.
        frame.func === Symbol("macro expansion") && continue
        file = own_file(frame, own)
        isnothing(file) && continue
        key = FunctionKey(frame.func === Symbol("top-level scope") ? "top-level" : function_name(frame.func), file)
        key in found || push!(found, key)
    end
    return found
end

"""Counts of the stacks on which the first function was outside the second."""
const Calls = Dict{Tuple{FunctionKey, FunctionKey}, Int}

"""The samples in which each function was on a stack, and which function was outside which. `samples` pairs a sample's number with a stack."""
function incidence(samples::Samples)::Tuple{Dict{FunctionKey, BitSet}, Calls} where {Samples}
    sets, calls = Dict{FunctionKey, BitSet}(), Calls()
    for (number, stack) in samples
        for (position, key) in enumerate(stack)
            push!(get!(BitSet, sets, key), number)
            # A stack is innermost first.
            for inner in view(stack, 1:position - 1)
                calls[(key, inner)] = get(calls, (key, inner), 0) + 1
            end
        end
    end
    return sets, calls
end

"""Functions whose samples are nearly the same, outermost first, and the samples of the innermost one."""
struct Group
    functions::Stack
    samples::BitSet
end

"""`sets` as groups, the largest first."""
function grouped(sets::AbstractDict{FunctionKey, BitSet}, calls::AbstractDict{Tuple{FunctionKey, FunctionKey}, Int})::Vector{Group}
    groups = Group[]
    order = sort!(collect(keys(sets)); by = key -> (-length(sets[key]), key.name, key.file))
    for key in order
        samples = sets[key]
        found = findfirst(groups) do group
            common = length(intersect(group.samples, samples))
            common >= SAME_GROUP * (length(group.samples) + length(samples) - common)
        end
        isnothing(found) ? push!(groups, Group([key], samples)) : push!(groups[found].functions, key)
    end
    # Waiting stacks start at different heights, so depths do not compare. The calls seen between two functions do.
    called(group::Group, outer::FunctionKey)::Int = count(inner -> get(calls, (outer, inner), 0) > get(calls, (inner, outer), 0), group.functions)
    return map(groups) do group
        ordered = sort(group.functions; by = key -> called(group, key), rev = true)
        Group(ordered, sets[last(ordered)])
    end
end

"""A group's name: `outer > inner (file)`. A long chain keeps its outermost function and its two innermost."""
function label(group::Group)::String
    named = filter(key -> key.name != "top-level" && key.name != "anonymous function", group.functions)
    isempty(named) && (named = group.functions)
    names = [key.name for key in named]
    length(names) > 3 && (names = [first(names), "…", names[end - 1], names[end]])
    return "$(join(names, " > ")) ($(last(named).file))"
end

"""The line that gives the mean threads inside each function, and in its own code where that differs."""
function function_line(ticks::AbstractVector{ThreadTick})::Union{Nothing, String}
    stacks = [stack for tick in ticks for stack in tick.stacks]
    sets, calls = incidence(enumerate(stacks))
    isempty(sets) && return nothing
    own = Dict{FunctionKey, Int}()
    foreach(stack -> isempty(stack) || (own[first(stack)] = get(own, first(stack), 0) + 1), stacks)
    mean(count::Integer)::String = tenths(count / length(ticks))
    entries = map(Iterators.take(grouped(sets, calls), TOP_FUNCTIONS)) do group
        inside, alone = mean(length(group.samples)), mean(get(own, last(group.functions), 0))
        "$(label(group)) $inside" * (alone == inside || alone == "0.0" ? "" : " (own $alone)")
    end
    return "functions (mean threads inside): " * join(entries, ", ")
end

"""Where `tick`, or the offset itself, lies in the profile buffer."""
buffer_offset(tick::ThreadTick)::Int = tick.offset
buffer_offset(offset::Integer)::Integer = offset

"""The thread sample that the task sample at `offset` words of the profile buffer goes with: the first that ends after it."""
beside(ticks::AbstractVector{ThreadTick}, offset::Integer)::ThreadTick = ticks[min(searchsortedfirst(ticks, offset; by = buffer_offset), end)]

"""One moment of the run: the busy default threads, and the stacks of the running and the waiting tasks."""
struct Moment
    busy::Int
    stacks::Vector{Stack}
end

"""The moments of the run: one per task sample, or one per thread sample without task samples."""
function moments(ticks::AbstractVector{ThreadTick}, tasks::AbstractVector{TaskTick})::Vector{Moment}
    isempty(tasks) && return [Moment(tick.busy, tick.stacks) for tick in ticks]
    return map(tasks) do sample
        tick = beside(ticks, sample.offset)
        Moment(tick.busy, vcat(tick.stacks, [task.functions for task in sample.blocked]))
    end
end

"""
Lines that name the steps that held at least `SERIAL_SHARE` of the run while at least half of the `threads` default
threads were idle, the most idle thread-time first. Inner steps go first, and an outer step counts only the rest.
"""
function serial_lines(observed::AbstractVector{Moment}, threads::Integer)::Vector{String}
    (threads < 2 || isempty(observed)) && return String[]
    sets, calls = incidence((number, stack) for (number, moment) in enumerate(observed) if moment.busy <= threads ÷ 2 for stack in moment.stacks)
    busy(samples::BitSet)::Float64 = sum(number -> observed[number].busy, samples; init = 0) / length(samples)
    explained, steps = BitSet(), Group[]
    for group in sort!(grouped(sets, calls); by = group -> length(group.samples))
        rest = setdiff(group.samples, explained)
        length(rest) >= SERIAL_SHARE * length(observed) || continue
        push!(steps, Group(group.functions, rest))
        union!(explained, rest)
    end
    sort!(steps; by = step -> length(step.samples) * (threads - busy(step.samples)), rev = true)
    return map(Iterators.take(steps, TOP_SERIAL)) do step
        share = round(Int, 100 * length(step.samples) / length(observed))
        "serial step: $(label(step)) held $share% of the run with $(tenths(busy(step.samples))) of $threads threads busy"
    end
end

"""The line that gives the mean number of tasks that waited inside each function, and on what."""
function waiting_line(tasks::AbstractVector{TaskTick})::Union{Nothing, String}
    isempty(tasks) && return nothing
    entries = [(; sample.weight, task) for sample in tasks for task in sample.blocked]
    sets, calls = incidence((number, entry.task.functions) for (number, entry) in enumerate(entries))
    isempty(sets) && return nothing
    count(group::Group)::Real = sum(number -> entries[number].weight, group.samples) / length(tasks)
    shown = Iterators.take(filter(group -> count(group) >= 0.1, sort!(grouped(sets, calls); by = count, rev = true)), TOP_WAITING)
    parts = map(shown) do group
        kinds = Dict{Symbol, typeof(first(tasks).weight)}()
        for number in group.samples
            (; weight, task) = entries[number]
            kinds[task.wait] = get(kinds, task.wait, zero(weight)) + weight
        end
        "$(label(group)) $(tenths(count(group))) on $(argmax(kind -> kinds[kind], keys(kinds)))"
    end
    isempty(parts) && return nothing
    return "waiting tasks (mean): " * join(parts, ", ")
end

"""The line about sticky tasks that were queued while a default thread was idle."""
function queued_line(ticks::AbstractVector{ThreadTick}, tasks::AbstractVector{TaskTick}, threads::Integer)::Union{Nothing, String}
    (isempty(tasks) || isempty(ticks)) && return nothing
    held = count(sample -> sample.queued > 0 && beside(ticks, sample.offset).busy < threads, tasks)
    held >= QUEUED_SHARE * length(tasks) || return nothing
    return "queued: sticky tasks (@async) waited for a busy thread while another was idle, $(round(Int, 100 * held / length(tasks)))% of the run"
end
