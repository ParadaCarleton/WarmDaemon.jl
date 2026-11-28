"""Files the tree's packages include, from Revise; it keeps a deleted file until a revision drops its `include`."""
function loaded_sources(tree::AbstractString)::Vector{String}
    return @lock Revise.revise_lock [joinpath(Revise.basedir(data), file) for data in values(Revise.pkgdatas)
                                     if startswith(Revise.basedir(data), tree) for file in Revise.srcfiles(data)]
end

"""
The verdict of `revise_gate`: why the daemon must restart cold (`nothing` when it can serve), and the stale references
that made it rebuild the runner's cached modules (empty when it kept them).
"""
const Verdict = @NamedTuple{restart::Union{Nothing, String}, dropped::Vector{String}}

"""
Apply pending edits to the tree. A run goes on when Revise applied every edit and no tree package names a replaced
type. Stale types only in the runner's cached setup and item modules drop those modules, which the run builds again.
"""
function revise_gate(tree::AbstractString)::Verdict
    keep(restart::String) = (; restart, dropped = String[])
    sleep(0.5)  # lets the file watcher deliver rsync's events
    sources = loaded_sources(tree)
    isempty(sources) && return keep("Revise tracks no package file under $tree, so a file that left the package would go unseen")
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
    failed = failed_extensions(tree_modules(tree))
    isempty(failed) || return keep("Extensions failed to load; a cold start loads them again (the daemon log has the error): " * join(failed, ", "))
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
