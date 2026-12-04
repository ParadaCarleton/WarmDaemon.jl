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

"""Binding expressions in the source read at load or at the previous gate."""
const READ_BINDINGS = Dict{String, Set{Tuple{Tuple{Vararg{Symbol}}, Revise.RelocatableExpr}}}()

"""Record the stamps of the tree's tracked files. `load!` calls it under the sync lock, so no sync falls between load and stamp."""
function record_stamps!(tree::AbstractString)::Nothing
    empty!(READ_STAMPS)
    foreach(full -> READ_STAMPS[full] = file_stamp(full), loaded_sources(tree))
    empty!(READ_BINDINGS)
    foreach(full -> READ_BINDINGS[full] = source_bindings(full), keys(READ_STAMPS))
    return nothing
end

"""Collect binding expressions with their enclosing module names."""
function collect_bindings!(bindings::Set{Tuple{Tuple{Vararg{Symbol}}, Revise.RelocatableExpr}}, expression::Any, modules::Tuple{Vararg{Symbol}})::Nothing
    expression isa Expr || return nothing
    if expression.head === :module
        collect_bindings!(bindings, expression.args[3], (modules..., expression.args[2]))
    elseif expression.head in (:toplevel, :block)
        foreach(part -> collect_bindings!(bindings, part, modules), expression.args)
    elseif changes_binding(expression)
        push!(bindings, (modules, Revise.RelocatableExpr(expression)))
    end
    return nothing
end

"""Parse the binding expressions in a source file without evaluating them."""
function source_bindings(path::AbstractString)::Set{Tuple{Tuple{Vararg{Symbol}}, Revise.RelocatableExpr}}
    bindings = Set{Tuple{Tuple{Vararg{Symbol}}, Revise.RelocatableExpr}}()
    collect_bindings!(bindings, Meta.parseall(read(path, String); filename = path), ())
    return bindings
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

"""Whether a tracked expression can change a top-level binding."""
function changes_binding(expression::Any)::Bool
    expression isa Expr || return false
    expression.head in (:function, :macro, :struct, :abstract, :primitive, :quote, :->) && return false
    expression.head === :const && return true
    expression.head in (:(+=), :(-=), :(*=), :(/=), :(÷=), :(%=), :(^=), :(&=), :(|=), :(⊻=), :(<<=), :(>>=), :(>>>=)) && return true
    if expression.head === :(=)
        lhs = expression.args[1]
        while lhs isa Expr && lhs.head in (:where, :(::))
            lhs = lhs.args[1]
        end
        return !(lhs isa Expr && lhs.head === :call)
    end
    if expression.head === :macrocall
        macro_name = expression.args[1]
        macro_name = macro_name isa GlobalRef ? macro_name.name : macro_name
        macro_name in (Symbol("@doc"), Symbol("@inline"), Symbol("@noinline")) || return true
        return any(changes_binding, expression.args[2:end])
    end
    expression.head in (:block, :toplevel, :if, :global, :let, :for, :while, :try) || return false
    return any(changes_binding, expression.args)
end

"""Snapshot binding expressions from Revise's tracked files under `tree`."""
function tracked_bindings(tree::AbstractString)::Set{Tuple{String, Module, Revise.RelocatableExpr}}
    return @lock Revise.revise_lock Set((joinpath(Revise.basedir(data), file), mod, expression)
        for data in values(Revise.pkgdatas) if startswith(Revise.basedir(data), tree)
        for (file, info) in zip(Revise.srcfiles(data), data.fileinfos)
        for (mod, expressions) in info.mod_exs_infos for expression in keys(expressions)
        if changes_binding(expression.ex))
end

"""
Each type alias bound in the tree's packages: a type whose own name differs from its binding, such as a
`NamedTuple` alias. Revise rebinds an edited alias, but methods whose text is unchanged keep the old type.
"""
function type_aliases(tree::AbstractString)::Dict{Tuple{Module, Symbol}, Type}
    modules = Base.IdSet{Module}()
    foreach(mod -> nested_modules!(modules, mod), tree_modules(tree))
    aliases = Dict{Tuple{Module, Symbol}, Type}()
    for mod in modules, symbol in names(mod; all = true)
        (isdefined(mod, symbol) && !Base.isdeprecated(mod, symbol)) || continue
        bound = getglobal(mod, symbol)
        bound isa Type || continue
        unwrapped = Base.unwrap_unionall(bound)
        (unwrapped isa DataType && unwrapped.name.module === mod && unwrapped.name.name === symbol) && continue
        aliases[(mod, symbol)] = bound
    end
    return aliases
end

"""The aliases in `before` that now name another type or no longer exist. Call through `invokelatest`."""
function rebound_aliases(before::Dict{Tuple{Module, Symbol}, Type})::Vector{String}
    moved = ["$mod.$symbol" for ((mod, symbol), type) in before
             if !(isdefined(mod, symbol) && (bound = getglobal(mod, symbol)) isa Type && bound == type)]
    return sort!(moved)
end

"""
Apply pending edits to the tree and return why the daemon must restart cold, or `nothing`; Revise's log records go to the journal. The client reads the reply's first line as
warmd's mark, so a warning sent to the client before it would break the reply (a file that leaves the package warns).
"""
revise_gate(tree::AbstractString)::Union{Nothing, String} = with_logger(() -> gate_verdict(tree), ConsoleLogger(JOURNAL[]))

"""
Why `tree`'s pending edits need a cold restart, or `nothing`. A run goes on when Revise applied every edit and neither
a tree package nor a cached setup or item module of the runner names a replaced type or a rebound alias.
"""
function gate_verdict(tree::AbstractString)::Union{Nothing, String}
    sources = loaded_sources(tree)
    isempty(sources) && return "Revise tracks no package file under $tree, so a file that left the package would go unseen"
    stamp_and_queue!(tree)
    aliases = Base.invokelatest(type_aliases, tree)
    world = Base.get_world_counter()
    isempty(Revise.queue_errors) || return "Revise queue errors: $(join(keys(Revise.queue_errors), ", "))"
    try
        bindings = tracked_bindings(tree)
        current = Dict(file => source_bindings(file) for file in sources if isfile(file))
        Revise.revise(; throw = true)
        isempty(Revise.queue_errors) || return "Revise queue errors: $(join(keys(Revise.queue_errors), ", "))"
        changed = [file for (file, expressions) in current if haskey(READ_BINDINGS, file) && READ_BINDINGS[file] != expressions]
        append!(changed, [file for (file, _, _) in symdiff(bindings, tracked_bindings(tree)) if !haskey(READ_BINDINGS, file)])
        empty!(READ_BINDINGS)
        merge!(READ_BINDINGS, current)
        isempty(changed) || return "Revise changed a top-level binding in " * join(sort!(unique!(changed)), ", ")
    catch problem
        return "Revise or binding scan failed: " * sprint(showerror, problem, catch_backtrace())
    end
    # Revise deletes the methods of a file deleted or no longer included. KernelAbstractions' `@kernel` guards its
    # launch methods with `if !@isdefined(name)`, so the file coming back would not restore them.
    dropped_files = setdiff(sources, filter(isfile, loaded_sources(tree)))
    isempty(dropped_files) || return "Source files left the package; one added back would lose guarded methods:\n" * join(sort!(dropped_files), "\n")
    failed = extension_problems()
    isempty(failed) || return "A cold start loads each failed extension again, or fails:\n" * join(failed, "\n")
    rebound = Base.invokelatest(rebound_aliases, aliases)
    isempty(rebound) || return "Revise rebound type aliases, and methods that name them keep the old types:\n" * join(rebound, "\n")
    Base.get_world_counter() == world && return nothing  # the scan takes seconds; stale types arise only from a redefinition
    stale = try
        Base.invokelatest() do
            vcat(stale_references([tree_modules(tree); cached_modules()]), stale_tracked_methods(tree))
        end
    catch problem
        return "Stale-type scan failed: " * sprint(showerror, problem, catch_backtrace())
    end
    return isempty(stale) ? nothing : "Revise left stale types in the tree's packages or the cached test modules:\n" * join(first(stale, 20), "\n")
end

"""
Device probes: each returns why its device cannot serve the next run, or `nothing`. A package extension adds the probe
of its device library when that library loads, so the core depends on none.
"""
const DEVICE_PROBES = Function[]

"""
Why the daemon must restart cold before the next run, or `nothing`: the first problem a probe of `probes` reports, else
the Revise gate's verdict. A probe that throws reports its error.
"""
function restart_reason(tree::AbstractString, probes::Vector{Function})::Union{Nothing, String}
    for probe in probes
        problem = try
            Base.invokelatest(probe)::Union{Nothing, String}
        catch thrown
            "A device probe threw:\n" * sprint(showerror, thrown, catch_backtrace())
        end
        isnothing(problem) || return problem
    end
    return revise_gate(tree)
end
