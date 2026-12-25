# Profile a test suite's items by time and by allocated bytes. Included in `Usage`.

"""
The share of allocations that the allocation sampler keeps. It adds about 7 ns to each allocation.
A suite allocates billions of objects, and each kept one holds its stack until the report.
"""
const ALLOCATION_RATE = 1.0e-5

"""Folded stacks, outermost function first and joined by `;`, with the weight of each: the text format that flamegraph viewers read."""
const Folded = Dict{String, Int}

"""Label `frame` with its function and source path. Replace separators used by the folded format."""
function flame_name(frame::StackFrame, own::Sources)::String
    file = something(own_file(frame, own), string(frame.file))
    return replace("$(function_name(frame.func)) ($file)", ';' => ',', '\n' => ' ')
end

"""
Add `weight` to the stack `frames`, innermost first.
A stack that passes through an item starts at the item's body, so that the runner's own frames do not hide it.
"""
function fold!(folded::AbstractDict{<:AbstractString, <:Integer}, frames::Frames, weight::Integer, own::Sources)::Nothing where {Frames}
    names = String[]
    for frame in frames
        # An inlined macro body has a frame of its own beside the frame of the function that holds it.
        frame.func in (Symbol(""), Symbol("macro expansion")) && continue
        push!(names, flame_name(frame, own))
        frame.func === :__body__ && break
    end
    isempty(names) && return nothing
    key = join(Iterators.reverse(names), ';')
    folded[key] = get(folded, key, 0) + weight
    return nothing
end

"""The stacks of the default threads that were not idle, each weighted by its samples. `data` and `lookup` come from `Profile.retrieve`."""
function folded_time(data::AbstractVector{<:Unsigned}, lookup::AbstractDict, own::Sources)::Folded
    folded, first_word, pool = Folded(), firstindex(data), Threads.threadpooltids(:default)
    for index in eachindex(data)
        Profile.is_block_end(data, index) || continue
        words = view(data, first_word:(index - Profile.nmeta - 2))
        first_word = index + 1
        Int(data[index - Profile.META_OFFSET_THREADID]) in pool || continue
        frames = Iterators.flatten(get(lookup, word, ()) for word in words)
        thread_state(frames, data[index - Profile.META_OFFSET_SLEEPSTATE] == 2, own).state === :idle && continue
        fold!(folded, frames, 1, own)
    end
    return folded
end

"""The estimated bytes of a function's allocations, with the standard error of the estimate and the number of samples behind it."""
struct AllocationShare
    bytes::Float64
    error::Float64
    samples::Int
end

"""
The share of allocations whose sizes in the sample are `sizes`.
The sampler keeps each allocation with one chance, whatever its size, so a few large ones can decide the bytes. The error shows it.
"""
function AllocationShare(sizes::AbstractVector{<:Integer}, rate::Real)::AllocationShare
    0 < rate <= 1 || throw(ArgumentError("the allocation sample rate must be in (0, 1]"))
    squares = sum(abs2 ∘ float, sizes; init = 0.0)
    return AllocationShare(sum(sizes; init = 0) / rate, sqrt((1 - rate) * squares) / rate, length(sizes))
end

"""Rank sampled allocation bytes by their innermost project function."""
function allocation_line(allocations::Allocations, own::Sources, rate::Real)::String where {Allocations}
    sizes = Dict{FunctionKey, Vector{Int}}()
    for allocation in allocations
        stack = own_functions(allocation.stacktrace, own)
        isempty(stack) || push!(get!(Vector{Int}, sizes, first(stack)), allocation.size)
    end
    isempty(sizes) && return "allocations: no sample in the project's code"
    shares = sort!([key => AllocationShare(kept, rate) for (key, kept) in sizes]; by = entry -> last(entry).bytes, rev = true)
    gib(bytes::Real)::String = tenths(bytes / 2^30)
    parts = ["$(key.name) ($(key.file)) $(gib(share.bytes)) ± $(gib(share.error)) GiB" for (key, share) in Iterators.take(shares, TOP_FUNCTIONS)]
    return "allocated under project functions ($(length(allocations)) samples): " * join(parts, ", ")
end

"""The stacks of the sampled `allocations`, each weighted by its bytes."""
function folded_bytes(allocations::Allocations, own::Sources)::Folded where {Allocations}
    folded = Folded()
    foreach(allocation -> fold!(folded, allocation.stacktrace, allocation.size, own), allocations)
    return folded
end

"""Replace `path` with a complete folded profile."""
function write_folded(path::AbstractString, folded::AbstractDict{<:AbstractString, <:Integer})::Nothing
    mktemp(dirname(path)) do partial, stream
        foreach(((stack, weight),) -> println(stream, stack, ' ', weight), sort!(collect(folded); by = last, rev = true))
        close(stream)
        Base.rename(partial, path)
    end
    return nothing
end

"""
Find `out/profile` at the nearest boxrun job root.
Use `profile` in the daemon's state directory outside a boxrun job.
"""
function profile_directory(state::AbstractString)::String
    directory = pwd()
    while true
        isfile(joinpath(directory, ".boxrun-files")) && return joinpath(directory, "out", "profile")
        parent = dirname(directory)
        parent == directory && return joinpath(state, "profile")
        directory = parent
    end
end

"""Log a profiler failure and return its advisory report line."""
function suite_profile_failed(problem::Exception, trace::AbstractVector)::Vector{String}
    problem isa InterruptException && rethrow()
    journal_or_drop("warmd: the suite's profile failed: ", Base.invokelatest(sprint, showerror, problem, trace))
    return ["profile: the report failed; read the daemon log"]
end

"""
Start both samplers. Return a function that stops them, writes `directory/NAME-time.folded` and `directory/NAME-allocations.folded`,
and returns the report's lines. A failure of the report goes to the journal and never fails the suite.
"""
function start_suite_profile(own::Sources, directory::AbstractString, name::AbstractString;
                             rate::Real = ALLOCATION_RATE, start_time::StartTime = start_samples)::Function where {StartTime}
    Profile.is_running() && return Returns(["profile: skipped while the time profiler is in use"])
    finish_time = try
        Profile.Allocs.clear()
        Profile.Allocs.start(; sample_rate = rate)
        start_time(own)
    catch problem
        Profile.Allocs.stop()
        Profile.Allocs.clear()
        return Returns(suite_profile_failed(problem, catch_backtrace()))
    end
    function finish()::Vector{String}
        Profile.Allocs.stop()
        try
            # First, so that no failure leaves the time sampler on.
            lines = finish_time() do data, lookup
                mkpath(directory)
                write_folded(joinpath(directory, "$name-time.folded"), folded_time(data, lookup, own))
            end
            allocations = Profile.Allocs.fetch().allocs
            write_folded(joinpath(directory, "$name-allocations.folded"), folded_bytes(allocations, own))
            return [lines; allocation_line(allocations, own, rate); "flamegraphs: $(joinpath(directory, name))-{time,allocations}.folded"]
        catch problem
            return suite_profile_failed(problem, catch_backtrace())
        finally
            Profile.Allocs.clear()
        end
    end
    return finish
end
