# Profile a test suite's items by time and by allocated bytes. Included in `Usage`.

"""
The allocation sampler keeps an allocation with probability `min(1, size / BYTES_PER_SAMPLE)`, so 1 TiB gives about 4,000 samples.
Each kept one costs about 12 ms on a deep stack, since a thread's first read of a stack searches every compiled function.
"""
const BYTES_PER_SAMPLE = 2^28

"""Seconds between two time samples of a suite. It runs for minutes, so it needs fewer samples a second than a script."""
const SUITE_DELAY = 1.0

"""
Find the allocation profiler's running-state API, or return `C_NULL` on a Julia that cannot sample allocations by size.
A sampler that keeps each allocation with the same probability lets a few large arrays decide the report.
"""
const ALLOC_PROFILE_STATE = OncePerProcess{Ptr{Cvoid}}() do
    by_size = hasmethod(Profile.Allocs.start, Tuple{}, (:bytes_per_sample,))
    return by_size ? cglobal(:jl_alloc_profile_is_running, Cvoid) : C_NULL
end

"""Map semicolon-separated stacks to their weights. List the outermost function first."""
const Folded = Dict{String, Int}

"""Label `frame` with its function and source path. Replace separators used by the folded format."""
function flame_name(frame::Frame, own::Sources)::String where {Frame}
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

"""Weight stacks in millionths of a mean sweep, using the thread report's `ticks`."""
function folded_time(data::AbstractVector{<:Unsigned}, lookup::AbstractDict, own::Sources,
                     ticks::AbstractVector{<:ThreadTick})::Dict{String, Int64}
    folded, pool = Dict{String, Int64}(), Threads.threadpooltids(:default)
    weights = [round(Int64, tick.weight * 1_000_000) for tick in ticks]
    each_profile_sample(data, lookup) do thread, asleep, frames, _, sweep
        thread in pool || return
        weight = weights[sweep]
        iszero(weight) && return
        thread_state(frames, asleep, own).state === :idle && return
        fold!(folded, frames, weight, own)
    end
    return folded
end

"""The bytes that a sampled `allocation` stands for."""
estimated_bytes(allocation::Allocation) where {Allocation} = allocation.count * allocation.size

"""
Rank the estimated bytes of the sampled `allocations` by their innermost project function, each with its standard error.
An allocation that the sampler keeps with probability 1 stands for itself alone and adds no error.
"""
function allocation_line(allocations::Allocations, own::Sources)::String where {Allocations}
    none = (; bytes = 0.0, variance = 0.0)
    shares = Dict{FunctionKey, typeof(none)}()
    for allocation in allocations
        stack = own_functions(allocation.stacktrace, own)
        isempty(stack) && continue
        share, bytes = get(shares, first(stack), none), estimated_bytes(allocation)
        shares[first(stack)] = (; bytes = share.bytes + bytes, variance = share.variance + (1 - 1 / allocation.count) * abs2(bytes))
    end
    isempty(shares) && return "allocations: no sample in the project's code"
    ranked = sort!(collect(shares); by = entry -> last(entry).bytes, rev = true)
    gib(bytes::Real)::String = tenths(bytes / 2^30)
    parts = ["$(key.name) ($(key.file)) $(gib(share.bytes)) ± $(gib(sqrt(share.variance))) GiB" for (key, share) in Iterators.take(ranked, TOP_FUNCTIONS)]
    return "allocated under project functions ($(length(allocations)) samples): " * join(parts, ", ")
end

"""The stacks of the sampled `allocations`, each weighted by the bytes that it stands for."""
function folded_bytes(allocations::Allocations, own::Sources)::Folded where {Allocations}
    folded = Folded()
    foreach(allocation -> fold!(folded, allocation.stacktrace, round(Int, estimated_bytes(allocation)), own), allocations)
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
Start both samplers.
Return a function that stops both samplers and writes the folded time and allocation profiles.
Return the report lines from that function. Report profile failures in the journal.
"""
function start_suite_profile(own::Sources, directory::AbstractString, name::AbstractString;
                             bytes_per_sample::Real = BYTES_PER_SAMPLE, start_time::StartTime = own -> start_samples(own, SUITE_DELAY))::Function where {StartTime}
    Profile.is_running() && return Returns(["profile: skipped while the time profiler is in use"])
    state = ALLOC_PROFILE_STATE()
    sample_allocations = state != C_NULL && ccall(state, Cint, ()) == 0
    finish_time = try
        if sample_allocations
            Profile.Allocs.clear()
            Profile.Allocs.start(; bytes_per_sample)
        end
        start_time(own)
    catch problem
        if sample_allocations
            Profile.Allocs.stop()
            Profile.Allocs.clear()
        end
        return Returns(suite_profile_failed(problem, catch_backtrace()))
    end
    function finish()::Vector{String}
        sample_allocations && Profile.Allocs.stop()
        try
            # First, so that no failure leaves the time sampler on.
            lines = finish_time() do data, lookup, ticks
                mkpath(directory)
                write_folded(joinpath(directory, "$name-time.folded"), folded_time(data, lookup, own, ticks))
            end
            if !sample_allocations
                reason = state == C_NULL ? "unavailable on this Julia build" : "the allocation profiler is in use"
                return [lines; "allocations: $reason"; "flamegraph: $(joinpath(directory, "$name-time.folded"))"]
            end
            allocations = Profile.Allocs.fetch().allocs
            write_folded(joinpath(directory, "$name-allocations.folded"), folded_bytes(allocations, own))
            return [lines; allocation_line(allocations, own); "flamegraphs: $(joinpath(directory, name))-{time,allocations}.folded"]
        catch problem
            return suite_profile_failed(problem, catch_backtrace())
        finally
            sample_allocations && Profile.Allocs.clear()
        end
    end
    return finish
end
