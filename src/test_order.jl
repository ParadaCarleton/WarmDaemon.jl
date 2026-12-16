"""
Item durations and the order they give.
`DURATIONS` holds each item's seconds from its last run. `longest_first!` sorts items by them. `PATH` names the file that keeps them
between daemon runs. This module knows no other part of WarmDaemon.
"""
module TestOrder

using TOML: TOML

public DURATIONS, PATH, load!, save, record!, longest_first!

"""Seconds of each item's last run, by item name."""
const DURATIONS = Dict{String, Float64}()

"""The file that keeps `DURATIONS` between runs. `nothing` keeps them in memory only."""
const PATH = Ref{Union{Nothing, String}}(nothing)

"""
Set `PATH` to `path` and add the durations the file holds for names `DURATIONS` lacks. Return how many it added.
The file only speeds up the order. An unreadable file adds nothing, with a warning, and the next `save` replaces it.
"""
function load!(path::AbstractString)::Int
    PATH[] = String(path)
    isfile(path) || return 0
    stored = try
        TOML.parsefile(path)
    catch problem
        problem isa TOML.ParserError || rethrow()
        @warn "item durations file is unreadable; its order starts empty" path problem
        return 0
    end
    added = 0
    for (name, seconds) in stored
        seconds isa Real && isfinite(seconds) && seconds >= 0 && !haskey(DURATIONS, name) || continue
        DURATIONS[name] = Float64(seconds)
        added += 1
    end
    return added
end

"""Write `DURATIONS` to `PATH`, whole and in one rename. Do nothing when `PATH` is `nothing`."""
function save()::Nothing
    path = PATH[]
    isnothing(path) && return nothing
    partial = path * ".partial"
    open(io -> TOML.print(io, DURATIONS; sorted = true), partial, "w")
    mv(partial, path; force = true)
    return nothing
end

"""Record that item `name` took `seconds`."""
function record!(name::AbstractString, seconds::Real)::Nothing
    DURATIONS[String(name)] = Float64(seconds)
    return nothing
end

"""Sort `items` in place, longest first by their recorded seconds, with unrecorded items first. `name_of` gives an item's name."""
function longest_first!(items::AbstractVector, name_of::Function)::typeof(items)
    return sort!(items; by = item -> -get(DURATIONS, name_of(item), Inf))
end

end
