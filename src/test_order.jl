"""
Item durations and the order they give.
`DURATIONS` holds each item's seconds from its last run. `longest_first!` sorts items by them. `PATH` names the file that keeps them
between daemon runs. This module knows no other part of WarmDaemon.
"""
module TestOrder

using TOML: TOML

public DURATIONS, PATH, load!, save, record!, observed, longest_first!

"""Seconds of each item's last run, by item name."""
const DURATIONS = Dict{String, Float64}()

"""Names with a timing measured in this process."""
const OBSERVED = Set{String}()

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
        problem isa Union{TOML.ParserError, SystemError, Base.IOError} || rethrow()
        @warn "item durations file is unreadable" path exception = (problem, catch_backtrace())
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

"""Replace the durations file in one rename. Warn on filesystem errors and keep timings in memory."""
function save()::Nothing
    path = PATH[]
    isnothing(path) && return nothing
    try
        mktemp(dirname(path)) do partial, stream
            contents = sprint(io -> TOML.print(io, DURATIONS; sorted = true))
            write(stream, contents) == ncodeunits(contents) || throw(Base.IOError("short item durations write", Base.UV_EIO))
            close(stream)
            Base.rename(partial, path)
        end
    catch problem
        problem isa Union{SystemError, Base.IOError} || rethrow()
        @warn "could not save item durations" path exception = (problem, catch_backtrace())
    end
    return nothing
end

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
