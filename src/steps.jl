# Turn thread samples into the report's lines about functions. Included in `Usage`.

"""Identify a project function by its name and project-relative file."""
struct FunctionKey
    name::String
    file::String
end

"""The project's functions on one stack, innermost first, each once."""
const Stack = Vector{FunctionKey}

"""One sample of all default threads: the number that were not idle, and their stacks."""
struct ThreadTick
    busy::Int
    stacks::Vector{Stack}
end

const TOP_FUNCTIONS = 6
const TOP_SERIAL = 3
const SERIAL_SHARE = 0.2  # the least share of the run that makes a serial step worth a line
const SAME_GROUP = 0.95  # functions whose samples overlap this much share one entry

"""The name of the function `func`: a closure and a keyword body count as the function that holds them."""
function function_name(func::Symbol)::String
    text = string(func)
    occursin("threadsfor_fun", text) && return "@threads loop"
    startswith(text, '#') || return text
    holder = match(r"^#+(?:kw#+)?([^#]+)", text)
    (isnothing(holder) || all(isdigit, holder[1])) && return "anonymous function"
    return String(holder[1])
end

"""
The functions of `own` on the stack `frames`, innermost first, each once.
An anonymous function has no name to search for, so its time goes to the named function outside it. It stays where the stack has no named one but the script's top level.
"""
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
    named = filter(key -> key.name != "anonymous function", found)
    return all(key -> key.name == "top-level", named) ? found : named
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
    # Stacks of spawned tasks start at different heights, so depths do not compare. The calls seen between two functions do.
    called(group::Group, outer::FunctionKey)::Int = count(inner -> get(calls, (outer, inner), 0) > get(calls, (inner, outer), 0), group.functions)
    return map(groups) do group
        ordered = sort(group.functions; by = key -> called(group, key), rev = true)
        Group(ordered, sets[last(ordered)])
    end
end

"""A group's name: `outer > inner (file)`. A long chain keeps its outermost function and its two innermost."""
function label(group::Group)::String
    named = filter(key -> key.name != "top-level", group.functions)
    isempty(named) && (named = group.functions)
    names = [key.name for key in named]
    length(names) > 3 && (names = [first(names), "…", names[end - 1], names[end]])
    return "$(join(names, " > ")) ($(last(named).file))"
end

"""The lines that give the mean threads inside each function, and in the functions' own code: the innermost function of each stack."""
function function_lines(ticks::AbstractVector{ThreadTick})::Vector{String}
    stacks = [stack for tick in ticks for stack in tick.stacks if !isempty(stack)]
    isempty(stacks) && return String[]
    mean(count::Integer)::String = tenths(count / length(ticks))
    sets, calls = incidence(enumerate(stacks))
    inside = ["$(label(group)) $(mean(length(group.samples)))" for group in Iterators.take(grouped(sets, calls), TOP_FUNCTIONS)]
    own = Dict{FunctionKey, Int}()
    foreach(stack -> own[first(stack)] = get(own, first(stack), 0) + 1, stacks)
    order = sort!(collect(keys(own)); by = key -> (-own[key], key.name, key.file))
    alone = ["$(key.name) ($(key.file)) $(mean(own[key]))" for key in Iterators.take(order, TOP_FUNCTIONS)]
    return ["functions (mean threads inside): " * join(inside, ", "), "own code (mean threads): " * join(alone, ", ")]
end

"""
Lines that name the steps that held at least `SERIAL_SHARE` of the run while at least half of the `threads` default
threads were idle, the most idle thread-time first. Each stack of each tick is one sample here, so only a caller and its
callee share samples, and two steps that overlap both count the moments that they share.
Smaller steps go first, and a step counts only the stacks that no reported step holds.
"""
function serial_lines(ticks::AbstractVector{ThreadTick}, threads::Integer)::Vector{String}
    (threads < 2 || isempty(ticks)) && return String[]
    stacks = [(; moment, stack) for (moment, tick) in enumerate(ticks) if tick.busy <= threads ÷ 2 for stack in tick.stacks]
    sets, calls = incidence((number, occurrence.stack) for (number, occurrence) in enumerate(stacks))
    busy(moments::BitSet)::Float64 = sum(moment -> ticks[moment].busy, moments; init = 0) / length(moments)
    claimed, steps = BitSet(), Group[]
    for group in sort!(grouped(sets, calls); by = group -> length(group.samples))
        rest = BitSet(stacks[number].moment for number in group.samples if number ∉ claimed)
        length(rest) >= SERIAL_SHARE * length(ticks) || continue
        push!(steps, Group(group.functions, rest))
        union!(claimed, group.samples)
    end
    sort!(steps; by = step -> length(step.samples) * (threads - busy(step.samples)), rev = true)
    return map(Iterators.take(steps, TOP_SERIAL)) do step
        share = round(Int, 100 * length(step.samples) / length(ticks))
        "serial step: $(label(step)) held $share% of the run with $(tenths(busy(step.samples))) of $threads threads busy"
    end
end

"""The lines about functions and serial steps."""
step_lines(ticks::AbstractVector{ThreadTick}, threads::Integer)::Vector{String} =
    [function_lines(ticks); serial_lines(ticks, threads)]
