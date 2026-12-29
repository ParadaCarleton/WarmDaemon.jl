"""
Record and persist item durations between daemon runs.
Use those durations to order items from longest to shortest.
"""
module TestOrder

using ..WarmDaemon: read_runner_table, replace_runner_table

public DURATIONS, PATH, load!, save, record!, observed, longest_first!

"""Seconds of each item's last run, by item name."""
const DURATIONS = Dict{String, Float64}()

"""Names with a timing measured in this process."""
const OBSERVED = Set{String}()

"""The file that keeps `DURATIONS` between runs. `nothing` keeps them in memory only."""
const PATH = Ref{Union{Nothing, String}}(nothing)

"""
Set `PATH` to `path`.
Load durations for names that lack an in-memory entry and return the number loaded.
Warn if the file cannot be read.
"""
function load!(path::AbstractString)::Int
    PATH[] = String(path)
    added = 0
    for (name, seconds) in read_runner_table(path)
        seconds isa Real && isfinite(seconds) && seconds >= 0 && !haskey(DURATIONS, name) || continue
        DURATIONS[name] = Float64(seconds)
        added += 1
    end
    return added
end

"""Save the durations. An unsaved file keeps the timings in memory."""
save()::Nothing = isnothing(PATH[]) ? nothing : replace_runner_table(PATH[], DURATIONS)

"""Record that item `name` took `seconds`."""
function record!(name::AbstractString, seconds::Real)::Nothing
    DURATIONS[String(name)] = Float64(seconds)
    push!(OBSERVED, name)
    return nothing
end

"""Return the locally measured duration of `name`, or `nothing`."""
observed(name::AbstractString)::Union{Nothing, Float64} = name in OBSERVED ? get(DURATIONS, name, nothing) : nothing

"""Sort `items` in place, longest first by their recorded seconds, with unrecorded items first. `name_of` gives an item's name."""
function longest_first!(items::AbstractVector, name_of::Name)::typeof(items) where {Name}
    return sort!(items; by = item -> -get(DURATIONS, name_of(item), Inf))
end

end
