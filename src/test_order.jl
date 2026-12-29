"""
Record and persist item durations between daemon runs.
Use those durations to order items from longest to shortest.
"""
module TestOrder

using TOML: TOML

public DURATIONS, PATH, load!, save, record!, observed, longest_first!, read_table, replace_table

"""Seconds of each item's last run, by item name."""
const DURATIONS = Dict{String, Float64}()

"""Names with a timing measured in this process."""
const OBSERVED = Set{String}()

"""The file that keeps `DURATIONS` between runs. `nothing` keeps them in memory only."""
const PATH = Ref{Union{Nothing, String}}(nothing)

"""Read the TOML file at `path`. Warn about an unreadable file, and return an empty table for it or for no file."""
function read_table(path::AbstractString)::Dict{String, Any}
    isfile(path) || return Dict{String, Any}()
    try
        return TOML.parsefile(path)
    catch problem
        problem isa Union{TOML.ParserError, SystemError, Base.IOError} || rethrow()
        @warn "a file of the test runner is unreadable" path exception = (problem, catch_backtrace())
        return Dict{String, Any}()
    end
end

"""
Set `PATH` to `path`.
Load durations for names that lack an in-memory entry and return the number loaded.
Warn if the file cannot be read.
"""
function load!(path::AbstractString)::Int
    PATH[] = String(path)
    added = 0
    for (name, seconds) in read_table(path)
        seconds isa Real && isfinite(seconds) && seconds >= 0 && !haskey(DURATIONS, name) || continue
        DURATIONS[name] = Float64(seconds)
        added += 1
    end
    return added
end

"""Replace the TOML file at `path` with `table` in one rename. Warn on filesystem errors."""
function replace_table(path::AbstractString, table::AbstractDict{String})::Nothing
    try
        mktemp(dirname(path)) do partial, stream
            contents = sprint(io -> TOML.print(io, table; sorted = true))
            write(stream, contents) == ncodeunits(contents) || throw(Base.IOError("short write", Base.UV_EIO))
            close(stream)
            Base.rename(partial, path)
        end
    catch problem
        problem isa Union{SystemError, Base.IOError} || rethrow()
        @warn "could not save a file of the test runner" path exception = (problem, catch_backtrace())
    end
    return nothing
end

"""Save the durations. An unsaved file keeps the timings in memory."""
save()::Nothing = isnothing(PATH[]) ? nothing : replace_table(PATH[], DURATIONS)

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
