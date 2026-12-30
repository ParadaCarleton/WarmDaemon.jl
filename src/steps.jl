# Turn thread samples into the report's lines about functions. Included in `Usage`.

"""Identify a project function by its name and project-relative file."""
struct FunctionKey
    name::String
    file::String
end

"""The project's functions on one stack, innermost first, each once."""
const Stack = Vector{FunctionKey}

"""State, place, and project stack of a default thread. An idle thread and one that waits for a lock have no stack."""
struct ThreadSample
    state::Symbol
    place::Union{Nothing, String}
    stack::Union{Nothing, Stack}
end

"""Default-thread samples from one sweep, with its time weight from `tick_weights`."""
struct ThreadTick{Weight <: Real}
    weight::Weight
    samples::Vector{ThreadSample}
end

"""Whether the thread was busy after excluding idle samples and lock contention."""
is_busy(sample::ThreadSample)::Bool = !isnothing(sample.stack)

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

"""The name of the function `func` in a report on `own`."""
function_name(func::Symbol, ::Sources)::String = function_name(func)
function_name(func::Symbol, own::NamedSources)::String = get!(() -> function_name(func), own.functions, func)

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
        key = FunctionKey(frame.func === Symbol("top-level scope") ? "top-level" : function_name(frame.func, own), file)
        key in found || push!(found, key)
    end
    named = filter(key -> key.name != "anonymous function", found)
    return all(key -> key.name == "top-level", named) ? found : named
end

"""Weights of the stacks on which the first function was outside the second."""
const Calls{Weight} = Dict{Tuple{FunctionKey, FunctionKey}, Weight}

"""
Map each function to the stacks that contain it.
Sum the weights for each pair of outer and inner functions.
"""
function incidence(samples::Samples, weights::AbstractVector{Weight})::Tuple{Dict{FunctionKey, BitSet}, Calls{Weight}} where {Samples, Weight <: Real}
    sets, calls = Dict{FunctionKey, BitSet}(), Calls{Weight}()
    for (number, stack) in samples
        weight = weights[number]
        iszero(weight) && continue
        for (position, key) in enumerate(stack)
            push!(get!(BitSet, sets, key), number)
            # A stack is innermost first.
            for inner in view(stack, 1:position - 1)
                calls[(key, inner)] = get(calls, (key, inner), zero(weight)) + weight
            end
        end
    end
    return sets, calls
end

"""The distinct stacks of `stacks` in order, the summed weight of each, and the numbers of its samples."""
function distinct(stacks::AbstractVector{Stack}, weights::AbstractVector{Weight})::@NamedTuple{stacks::Vector{Stack}, weights::Vector{Weight}, numbers::Vector{Vector{Int}}} where {Weight <: Real}
    places, found = Dict{Stack, Int}(), (; stacks = Stack[], weights = Weight[], numbers = Vector{Int}[])
    for (number, stack) in enumerate(stacks)
        place = get!(places, stack) do
            push!(found.stacks, stack)
            push!(found.weights, zero(Weight))
            push!(found.numbers, Int[])
            length(found.stacks)
        end
        found.weights[place] += weights[number]
        push!(found.numbers[place], number)
    end
    return found
end

"""The summed weight of the samples numbered `numbers`."""
function weight_of(numbers::AbstractSet{<:Integer}, weights::AbstractVector{Weight})::Weight where {Weight <: Real}
    return sum(number -> weights[number], numbers; init = zero(Weight))
end

"""Functions whose samples are nearly the same, outermost first, and the samples of the innermost one."""
struct Group
    functions::Stack
    samples::BitSet
end

"""`sets` as groups, the largest first."""
function grouped(sets::AbstractDict{FunctionKey, BitSet}, calls::AbstractDict{Tuple{FunctionKey, FunctionKey}, <:Real},
                 weights::AbstractVector{<:Real})::Vector{Group}
    groups = Group[]
    totals = Dict(key => weight_of(samples, weights) for (key, samples) in sets)
    order = sort!(collect(keys(sets)); by = key -> (-totals[key], key.name, key.file))
    for key in order
        samples = sets[key]
        found = findfirst(groups) do group
            common = weight_of(intersect(group.samples, samples), weights)
            common >= SAME_GROUP * (totals[first(group.functions)] + totals[key] - common)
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

"""
Report the mean thread count inside each function.
Credit each stack to its innermost function for the own-code line.
"""
function function_lines(ticks::AbstractVector{<:ThreadTick})::Vector{String}
    samples = [(; tick.weight, stack = sample.stack::Stack) for tick in ticks for sample in tick.samples
               if !iszero(tick.weight) && is_busy(sample) && !isempty(sample.stack)]
    isempty(samples) && return String[]
    (; stacks, weights) = distinct([sample.stack for sample in samples], [sample.weight for sample in samples])
    duration = sum(tick -> tick.weight, ticks)
    mean(weight::Real)::String = tenths(weight / duration)
    inside(group::Group)::eltype(weights) = weight_of(group.samples, weights)
    groups = sort!(grouped(incidence(enumerate(stacks), weights)..., weights); by = inside, rev = true)
    own = Dict{FunctionKey, eltype(weights)}()
    foreach((stack, weight) -> own[first(stack)] = get(own, first(stack), zero(weight)) + weight, stacks, weights)
    order = sort!(collect(keys(own)); by = key -> (-own[key], key.name, key.file))
    shown = ["$(label(group)) $(mean(inside(group)))" for group in Iterators.take(groups, TOP_FUNCTIONS)]
    alone = ["$(key.name) ($(key.file)) $(mean(own[key]))" for key in Iterators.take(order, TOP_FUNCTIONS)]
    return ["functions (mean threads inside): " * join(shown, ", "), "own code (mean threads): " * join(alone, ", ")]
end

"""
Report steps that held at least `SERIAL_SHARE` of the run with at most half of the `threads` default threads busy.
Order them by the most non-busy thread-time.
Count each stack of a tick as one sample, so only a caller and its callee share samples.
Count a smaller step before a larger step that shares its stacks.
"""
function serial_lines(ticks::AbstractVector{<:ThreadTick}, threads::Integer)::Vector{String}
    (threads < 2 || isempty(ticks)) && return String[]
    weights = [tick.weight for tick in ticks]
    active = [count(is_busy, tick.samples) for tick in ticks]
    duration = sum(weights)
    iszero(duration) && return String[]
    stacks = [(; moment, stack = sample.stack::Stack) for (moment, tick) in enumerate(ticks)
              if length(tick.samples) == threads && active[moment] <= threads ÷ 2 for sample in tick.samples
              if is_busy(sample) && !isempty(sample.stack)]
    unique_stacks = distinct([occurrence.stack for occurrence in stacks], [weights[occurrence.moment] for occurrence in stacks])
    stack_weights = unique_stacks.weights
    sets, calls = incidence(enumerate(unique_stacks.stacks), stack_weights)
    held(moments::BitSet)::eltype(weights) = weight_of(moments, weights)
    busy(moments::BitSet)::Real =
        sum(moment -> weights[moment] * active[moment], moments; init = zero(duration)) / held(moments)
    claimed, steps = BitSet(), Group[]
    for group in sort!(grouped(sets, calls, stack_weights); by = group -> weight_of(group.samples, stack_weights))
        rest = BitSet(stacks[number].moment for place in group.samples if place ∉ claimed for number in unique_stacks.numbers[place])
        held(rest) >= SERIAL_SHARE * duration || continue
        push!(steps, Group(group.functions, rest))
        union!(claimed, group.samples)
    end
    sort!(steps; by = step -> held(step.samples) * (threads - busy(step.samples)), rev = true)
    return map(Iterators.take(steps, TOP_SERIAL)) do step
        share = round(Int, 100 * held(step.samples) / duration)
        "serial step: $(label(step)) held $share% of the run with $(tenths(busy(step.samples))) of $threads threads busy"
    end
end

"""The lines about functions and serial steps."""
step_lines(ticks::AbstractVector{<:ThreadTick}, threads::Integer)::Vector{String} =
    [function_lines(ticks); serial_lines(ticks, threads)]
