"""
Revise's record of each tree package with each file it includes: the record, the path from the package root, and the
full path. Revise keeps a deleted file until a revision drops its `include`.
"""
function tracked_files(tree::AbstractString)::Vector{Tuple{Revise.PkgData, String, String}}
    return @lock Revise.revise_lock [(data, file, joinpath(Revise.basedir(data), file)) for data in values(Revise.pkgdatas)
                                     if startswith(Revise.basedir(data), tree) for file in Revise.srcfiles(data)]
end

"""The full paths of the files the tree's packages include."""
loaded_sources(tree::AbstractString)::Vector{String} = [full for (_, _, full) in tracked_files(tree)]

"""A file's inode, modification time and size; zeros for a missing file. A sync replaces a changed file, so all change."""
function file_stamp(path::AbstractString)::Tuple{UInt64, Float64, Int64}
    info = stat(path)
    return (info.inode, info.mtime, info.size)
end

"""Each tracked file's stamp, taken before Revise last read it: a file replaced after its stamp differs at the next gate."""
const READ_STAMPS = Dict{String, Tuple{UInt64, Float64, Int64}}()

"""Record the stamps of the tree's tracked files. `load!` calls it under the sync lock, so no sync falls between load and stamp."""
function record_stamps!(tree::AbstractString)::Nothing
    empty!(READ_STAMPS)
    foreach(full -> READ_STAMPS[full] = file_stamp(full), loaded_sources(tree))
    return nothing
end

"""
Stamp each tracked file, and queue for revision each one whose stamp differs from `READ_STAMPS` or has none; return their
count. The stamps replace `READ_STAMPS` before Revise reads, so a replacement after them queues again at the next gate
and revises to no change. Revise's file watcher queues the same files, at a time nothing bounds.
"""
function stamp_and_queue!(tree::AbstractString)::Int
    tracked = [(data, file, full, file_stamp(full)) for (data, file, full) in tracked_files(tree)]
    changed = [(data, file) for (data, file, full, stamp) in tracked if get(READ_STAMPS, full, nothing) != stamp]
    empty!(READ_STAMPS)
    foreach(((_, _, full, stamp),) -> READ_STAMPS[full] = stamp, tracked)
    @lock Revise.revise_lock union!(Revise.revision_queue, changed)
    return length(changed)
end

"""
The verdict of `revise_gate`: why the daemon must restart cold (`nothing` when it can serve), and the stale references
that made it rebuild the runner's cached modules (empty when it kept them).
"""
const Verdict = @NamedTuple{restart::Union{Nothing, String}, dropped::Vector{String}}

"""
Apply pending edits to the tree; Revise's log records go to the journal. The client reads the reply's first line as
warmd's mark, so a warning sent to the client before it would break the reply (a file that leaves the package warns).
"""
revise_gate(tree::AbstractString)::Verdict = with_logger(() -> gate_verdict(tree), ConsoleLogger(JOURNAL[]))

"""
The verdict on `tree`'s pending edits. A run goes on when Revise applied every edit and no tree package names a replaced
type. Stale types only in the runner's cached setup and item modules drop those modules, which the run builds again.
"""
function gate_verdict(tree::AbstractString)::Verdict
    keep(restart::String) = (; restart, dropped = String[])
    sources = loaded_sources(tree)
    isempty(sources) && return keep("Revise tracks no package file under $tree, so a file that left the package would go unseen")
    stamp_and_queue!(tree)
    world = Base.get_world_counter()
    try
        Revise.revise(; throw = true)
    catch problem
        return keep(sprint(showerror, problem, catch_backtrace()))
    end
    isempty(Revise.queue_errors) || return keep("Revise queue errors: $(join(keys(Revise.queue_errors), ", "))")
    # Revise deletes the methods of a file deleted or no longer included. KernelAbstractions' `@kernel` guards its
    # launch methods with `if !@isdefined(name)`, so the file coming back would not restore them.
    dropped_files = setdiff(sources, filter(isfile, loaded_sources(tree)))
    isempty(dropped_files) || return keep("Source files left the package; one added back would lose guarded methods:\n" * join(sort!(dropped_files), "\n"))
    failed = extension_problems()
    isempty(failed) || return keep("A cold start loads each failed extension again, or fails:\n" * join(failed, "\n"))
    Base.get_world_counter() == world && return (; restart = nothing, dropped = String[])  # the scan takes seconds; stale types arise only from a redefinition
    scan(roots::Vector{Module})::Union{Vector{String}, String} = try
        Base.invokelatest(stale_references, roots)
    catch problem
        "Stale-type scan failed: " * sprint(showerror, problem, catch_backtrace())
    end
    in_tree = scan(tree_modules(tree))
    in_tree isa String && return keep(in_tree)
    isempty(in_tree) || return keep("Revise left stale types in the tree's packages:\n" * join(first(in_tree, 20), "\n"))
    in_cache = scan(cached_modules())
    in_cache isa String && return keep(in_cache)
    isempty(in_cache) || drop_cached_modules!()
    return (; restart = nothing, dropped = in_cache)
end
