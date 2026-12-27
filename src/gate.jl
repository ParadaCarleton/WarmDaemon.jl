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

const StampedSource = @NamedTuple{data::Revise.PkgData, file::String, full::String, stamp::Tuple{UInt64, Float64, Int64}}

"""Snapshot each source and its stamp before any revision reads it."""
function source_stamps(tree::AbstractString)::Vector{StampedSource}
    return [(; data, file, full, stamp = file_stamp(full)) for (data, file, full) in tracked_files(tree)]
end

"""Select sources that differ from the last recorded stamps."""
function changed_sources(sources::AbstractVector{StampedSource})::Vector{StampedSource}
    return filter(source -> get(READ_STAMPS, source.full, nothing) != source.stamp, sources)
end

"""
Store the snapshot and queue its changed files. Return the number of queued files.
A replacement after the snapshot can queue again at the next gate.
"""
function stamp_and_queue!(sources::AbstractVector{StampedSource}, changed::AbstractVector{StampedSource})::Int
    empty!(READ_STAMPS)
    foreach(source -> READ_STAMPS[source.full] = source.stamp, sources)
    @lock Revise.revise_lock union!(Revise.revision_queue, ((source.data, source.file) for source in changed))
    return length(changed)
end

"""Find the literal file in a call to `include` or `Base.include(@__MODULE__, ...)`."""
function included_file(statement::Expr, path::AbstractString)::Union{Nothing, String}
    Meta.isexpr(statement, :call) && length(statement.args) >= 2 || return nothing
    filename = last(statement.args)
    filename isa String || return nothing
    caller = first(statement.args)
    if length(statement.args) == 2 && caller === :include
        return normpath(joinpath(dirname(path), filename))
    end
    length(statement.args) == 3 && Meta.isexpr(caller, :., 2) || return nothing
    caller.args[1] === :Base && caller.args[2] === QuoteNode(:include) || return nothing
    target = statement.args[2]
    Meta.isexpr(target, :macrocall, 2) && target.args[1] === Symbol("@__MODULE__") || return nothing
    return normpath(joinpath(dirname(path), filename))
end

"""The object that `name` refers to in `mod`: a symbol, a global reference or a dotted path. `nothing` if none exists yet."""
named_object(name::Any, mod::Module)::Any = nothing
named_object(name::Symbol, mod::Module)::Any = isdefined(mod, name) ? getglobal(mod, name) : nothing
named_object(name::GlobalRef, mod::Module)::Any = named_object(name.name, name.mod)
function named_object(name::Expr, mod::Module)::Any
    Meta.isexpr(name, :., 2) && name.args[2] isa QuoteNode || return nothing
    owner = named_object(name.args[1], mod)
    return owner isa Module ? named_object(name.args[2].value, owner) : nothing
end

"""
Macros of Julia whose expansion only rewrites code. `@enum` and `@static` are absent, since they evaluate their arguments,
and so is every macro of a package: its expansion can keep state, or the same edit can change it.
"""
const REWRITING_MACROS = Set{Function}(getglobal(owner, Symbol("@", name)) for (owner, names) in (
    Base => (:NamedTuple, :__DIR__, :__FILE__, :__LINE__, :__MODULE__, :__dot__, :assert, :async, :big_str, :boundscheck,
             :cmd, :debug, :elapsed, :error, :eval, :fastmath, :generated, :inbounds, :info, :inline, :invokelatest,
             :isdefined, :kwdef, :lazy_str, :lock, :noinline, :nospecialize, :propagate_inbounds, :r_str, :raw_str, :show,
             :simd, :something, :sync, :time, :timed, :v_str, :view, :views, :warn),
    Base.GC => (:preserve,), Threads => (:spawn, :threads)) for name in names)

"""Detect a macro call that the syntax check leaves to Revise: any macro outside `REWRITING_MACROS`."""
has_other_macro(statement::Any, mod::Module)::Bool = false
function has_other_macro(statement::Expr, mod::Module)::Bool
    if statement.head === :macrocall
        named_object(first(statement.args), mod) in REWRITING_MACROS || return true
    end
    return any(part -> has_other_macro(part, mod), statement.args)
end

"""
The loaded module that `module name` inside `mod` defines again, or `nothing` for a new one.
The package's own declaration stands outside `root`, in a module that need not hold its name.
"""
function loaded_module(name::Symbol, mod::Union{Module, Nothing}, root::Module)::Union{Module, Nothing}
    isnothing(mod) && return nothing
    name === nameof(root) && Base.moduleroot(mod) !== root && return root
    child = named_object(name, mod)
    return child isa Module ? child : nothing
end

"""
Add syntax errors in `path` to `problems`. Its code belongs to `mod` in package `root`.
Find only parse errors when `mod` is `nothing`: a new module can give any name a new meaning.
Follow literal includes to unvisited files. Leave every macro outside `REWRITING_MACROS` to Revise.
"""
function check_file!(problems::AbstractVector{String}, checked::AbstractSet{String},
                     path::AbstractString, mod::Union{Module, Nothing}, root::Module)::Nothing
    (path in checked || !isfile(path)) && return nothing
    push!(checked, path)
    function visit(statement::Any, mod::Union{Module, Nothing}, line::Integer)::Nothing
        statement isa Expr || return nothing
        if Meta.isexpr(statement, (:error, :incomplete))
            push!(problems, "$path: $(sprint(showerror, first(statement.args)))")
        elseif Meta.isexpr(statement, (:toplevel, :block))
            for part in statement.args
                if part isa LineNumberNode
                    line = part.line
                else
                    visit(part, mod, line)
                end
            end
        elseif Meta.isexpr(statement, :module)
            visit(statement.args[end], loaded_module(statement.args[end - 1], mod, root), line)
        elseif Meta.isexpr(statement, :macrocall) && first(statement.args) == GlobalRef(Core, Symbol("@doc"))
            source = statement.args[2]
            visit(last(statement.args), mod, source isa LineNumberNode ? source.line : line)
        else
            file = included_file(statement, path)
            isnothing(file) || return check_file!(problems, checked, file, mod, root)
            (isnothing(mod) || has_other_macro(statement, mod)) && return nothing
            lowered = Meta.lower(mod, statement)
            Meta.isexpr(lowered, :error) && push!(problems, "$path:$line: $(first(lowered.args))")
        end
        return nothing
    end
    visit(Meta.parseall(read(path, String); filename = path), mod, 1)
    return nothing
end

"""
Find parse errors, and errors lowering the statements whose macros are all in `REWRITING_MACROS`.
Check only changed sources and their new includes.
"""
function syntax_problems(sources::AbstractVector{StampedSource}, changed::AbstractVector{StampedSource})::Vector{String}
    problems = String[]
    isempty(changed) && return problems
    checked = Set{String}(source.full for source in sources)
    foreach(source -> delete!(checked, source.full), changed)
    for source in changed
        modules = keys(Revise.fileinfo(source.data, source.file).mod_exs_infos)
        root = Base.root_module(source.data.info.id)
        check_file!(problems, checked, source.full, isempty(modules) ? root : first(modules), root)
    end
    return problems
end

"""Contents of the tree's Project and Manifest files at the last install."""
const INSTALLED = String[]

"""The source of each package in the manifest at the last install, and of each loaded package that it lacks."""
const INSTALLED_SOURCES = Dict{Base.PkgId, String}()

"""The preferences of each package at the last check, and of each loaded package that the manifest lacks since then."""
const INSTALLED_PREFERENCES = Dict{Base.PkgId, Dict{String, Any}}()

environment_files(tree::AbstractString)::Vector{String} =
    joinpath.(tree, TOML.parsefile(joinpath(tree, "warmd.toml"))["hashed"])

"""
Each package of `manifest` with its source: the tree hash of a registry or git package, the path of a path package, and
an empty string for a standard library.
"""
function package_sources(manifest::AbstractString)::Dict{Base.PkgId, String}
    listed = Base.get_deps(TOML.parsefile(manifest))
    return Dict{Base.PkgId, String}(Base.PkgId(Base.UUID(entry["uuid"]), name) => get(entry, "git-tree-sha1", get(entry, "path", ""))
                                    for (name, entries) in listed for entry in entries)
end

"""Record the environment of `tree` as the installed one. A loaded package that it lacks keeps the source it came from."""
function record_environment!(tree::AbstractString)::Nothing
    copy!(INSTALLED, read.(environment_files(tree), String))
    sources = package_sources(Revise.manifest_file())
    keep_loaded_sources!(INSTALLED_SOURCES, sources)
    keep_loaded_preferences!(INSTALLED_PREFERENCES, package_preferences(keys(sources)), keys(sources))
    return nothing
end

"""Replace the entries of `installed` by `current`, but keep those of loaded packages that `current` lacks."""
function keep_loaded_sources!(installed::AbstractDict{Base.PkgId, <:AbstractString},
                              current::AbstractDict{Base.PkgId, <:AbstractString})::Nothing
    filter!(((id, _),) -> Base.root_module_exists(id), installed)
    merge!(installed, current)
    return nothing
end

"""
The preferences of each package in `listed` that has some, as Julia looks them up: by the package's UUID in each project.
A merged lookup of all names would let an entry that Julia ignores hide the one it reads.
"""
function package_preferences(listed::AbstractSet{Base.PkgId})::Dict{Base.PkgId, Dict{String, Any}}
    named = keys(Base.get_preferences())
    found = Dict{Base.PkgId, Dict{String, Any}}(id => Base.get_preferences(id.uuid) for id in listed if id.name in named)
    return filter!(!isempty ∘ last, found)
end

"""Replace `installed` by the preferences `current`, but keep those of loaded packages that are not `listed` in the manifest."""
function keep_loaded_preferences!(installed::AbstractDict{Base.PkgId}, current::AbstractDict{Base.PkgId}, listed::AbstractSet{Base.PkgId})::Nothing
    filter!(((id, _),) -> id ∉ listed && Base.root_module_exists(id), installed)
    merge!(installed, current)
    return nothing
end

"""
Return the reason this process cannot follow the preferences `current`, or record them and return `nothing`.
A package reads its preferences when it compiles or loads, so a loaded one with other preferences needs a restart.
"""
function follow_preferences!(installed::AbstractDict{Base.PkgId}, current::AbstractDict{Base.PkgId}, listed::AbstractSet{Base.PkgId})::Union{Nothing, String}
    moved = sort!([id.name for id in listed if Base.root_module_exists(id) && get(installed, id, nothing) != get(current, id, nothing)])
    isempty(moved) || return "preferences of loaded packages changed: " * join(moved, ", ")
    keep_loaded_preferences!(installed, current, listed)
    return nothing
end

"""Compare the tree's preferences with those that the loaded packages read."""
function preference_problem()::Union{Nothing, String}
    listed = keys(package_sources(Revise.manifest_file()))
    return follow_preferences!(INSTALLED_PREFERENCES, package_preferences(listed), listed)
end

"""Check whether Revise still tracks a missing file on disk for a dropped package."""
function missing_dropped_source(id::Base.PkgId)::Bool
    paths = @lock Revise.revise_lock begin
        data = get(Revise.pkgdatas, id, nothing)
        isnothing(data) && return false
        [joinpath(Revise.basedir(data), file) for file in Revise.srcfiles(data) if !Revise.is_requires_file(file)]
    end
    return any(path -> !isfile(path), paths)
end

"""Check whether an extension of a package in `entry` could use a dropped trigger."""
function has_dropped_trigger(entry::Pkg.Types.PackageEntry, dropped::AbstractSet{Base.PkgId})::Bool
    for names in values(entry.exts), name in (names isa AbstractString ? (names,) : names)
        uuid = get(entry.weakdeps, name, get(entry.deps, name, nothing))
        isnothing(uuid) && continue
        Base.PkgId(uuid, name) in dropped && return true
    end
    return false
end

"""Return true if Julia can use a dropped package for an existing or future extension."""
function extension_uses_dropped_package(dropped::AbstractSet{Base.PkgId}, manifest::AbstractString)::Bool
    primed = @lock Base.require_lock any(triggers -> any(in(dropped), triggers), values(Base.EXT_PRIMED))
    return primed || any(entry -> has_dropped_trigger(entry, dropped), values(Pkg.Types.read_manifest(String(manifest)).deps))
end

"""
Return the reason this process cannot follow `manifest`.
Restart for a loaded package with a new source.
Restart if Revise still tracks a missing file of a dropped package.
Restart if an extension can use a dropped package.
"""
function dependency_problem(installed::AbstractDict, manifest::Union{Nothing, AbstractString})::Union{Nothing, String}
    (isnothing(manifest) || !isfile(manifest)) && return "the active manifest is missing and needs to be resolved again"
    current = package_sources(manifest)
    moved = sort!([id.name for (id, source) in current if get(installed, id, nothing) != source && Base.root_module_exists(id)])
    isempty(moved) || return "loaded dependencies changed: " * join(moved, ", ")
    dropped = Set{Base.PkgId}(id for id in keys(installed) if !haskey(current, id) && Base.root_module_exists(id))
    isempty(dropped) && return nothing
    missing = sort!([id.name for id in dropped if missing_dropped_source(id)])
    isempty(missing) || return "dropped dependencies have missing source files: " * join(missing, ", ")
    extension_uses_dropped_package(dropped, manifest) && return "an extension can use a dropped dependency"
    return nothing
end

"""
Install the active workspace in a Julia without the daemon's system image.
Send Pkg's output to `io`.
Apply Pkg's automatic precompilation policy to the installed workspace.
"""
function install_environment!(io::IO)::Nothing
    instantiate_project!(Base.active_project(), io)
    Pkg._auto_precompile(Pkg.Types.Context(; io); workspace = true, already_instantiated = true)
    return nothing
end

"""
Install the environment after a Project or Manifest file of `tree` changed; return whether it installed. Each loaded
package keeps its source here: `dependency_problem` restarts the process for one that moved.
"""
function follow_environment!(tree::AbstractString)::Bool
    read.(environment_files(tree), String) == INSTALLED && return false
    install_environment!(JOURNAL[])
    record_environment!(tree)
    return true
end

"""A problem line for each extension that failed to load."""
function extension_problems()::Vector{String}
    failed = @lock Base.require_lock copy(Base.EXT_DORMITORY_FAILED)
    return ["extension $(extension.id.name) of $(extension.parentid.name) failed to load" for extension in failed]
end

"""Extensions whose `__init__` threw and has not run clean since, with their problem lines."""
const UNPROVEN = Dict{Base.PkgId, @NamedTuple{problem::String, modules::Vector{Module}}}()

"""
Retry the failed extensions; return a problem line for each still broken. An extension whose module already loaded had a
throwing `__init__`: Julia's retry skips it, so warmd runs it. Any other retried extension runs its own `__init__`.
Before Julia 1.14 such an extension stays failed until you restart the daemon.
"""
function retried_extension_problems()::Vector{String}
    @lock Base.require_lock for extension in Base.EXT_DORMITORY_FAILED
        modules = copy(get(Base.loaded_precompiles, extension.id, Module[]))  # loaded images
        Base.root_module_exists(extension.id) && push!(modules, Base.root_module(extension.id))  # loaded from source
        isempty(modules) || (UNPROVEN[extension.id] =
            (; problem = "extension $(extension.id.name) of $(extension.parentid.name) failed to load; " *
            "if a fixed source does not take, restart the daemon by hand", modules))
    end
    # Julia 1.13 can segfault when it retries an extension that has already loaded code.
    VERSION < v"1.14-" && !isempty(UNPROVEN) ||
        Base.retry_load_extensions()
    filter!(UNPROVEN) do (id, failed)
        VERSION >= v"1.14-" && Base.root_module_exists(id) || return true
        extension = Base.root_module(id)
        extension in failed.modules || return false  # a fresh image: Julia ran its `__init__`
        try
            Base.invokelatest(() -> isdefined(extension, :__init__) && extension.__init__())
            false
        catch problem
            @error "warmd: `__init__` of $(id.name) threw again" exception = (problem, catch_backtrace())
            true
        end
    end
    return sort!(union((failed.problem for failed in values(UNPROVEN)), extension_problems()))
end

"""Whether this daemon has applied an edit to the tree's sources."""
const REVISED = Ref(false)

"""
Each file's stamp from when a run loaded its package. The next gate queues such a file, since a sync can fall between the
load and the stamp; these stamps only tell whether that is an edit.
"""
const LOAD_STAMPS = Dict{String, Tuple{UInt64, Float64, Int64}}()

"""Record the stamps of the files that Revise tracks for the package `id`, which has just loaded."""
function record_load_stamps!(id::Base.PkgId)::Nothing
    @lock Revise.revise_lock begin
        data = get(Revise.pkgdatas, id, nothing)
        isnothing(data) && return nothing
        for full in joinpath.(Revise.basedir(data), Revise.srcfiles(data))
            LOAD_STAMPS[full] = file_stamp(full)
        end
    end
    return nothing
end

"""Whether `source` differs from what the daemon read, at the last gate or when a run loaded its package."""
edited_since_read(source::StampedSource)::Bool =
    get(READ_STAMPS, source.full, get(LOAD_STAMPS, source.full, nothing)) != source.stamp

"""Reason to restart before the next request: a failed revision, or a run whose methods cannot be told from a package's."""
const RESTART_REASON = Ref{Union{Nothing, String}}(nothing)

"""Apply queued revisions. Report deferred errors and mark a failed pass that may have changed definitions."""
function revise_pending!()::Union{Nothing, String}
    previous_errors = @lock Revise.revise_lock begin
        isempty(Revise.queue_errors) ? nothing : copy(Revise.queue_errors)
    end
    world = Base.get_world_counter()
    try
        Revise.revise(; throw = true)
    catch problem
        if problem isa Revise.ReviseEvalException || Base.get_world_counter() != world
            RESTART_REASON[] = "a revision failed after it began applying edits"
        end
        rethrow()
    end
    failures = @lock Revise.revise_lock if !isempty(Revise.queue_errors)
        [(; file = joinpath(Revise.basedir(data), file), problem = first(details))
         for ((data, file), details) in Revise.queue_errors
         if isnothing(previous_errors) || get(previous_errors, (data, file), nothing) !== details]
    end
    (isnothing(failures) || isempty(failures)) && return nothing
    RESTART_REASON[] = "a revision failed after it began applying edits"
    return "Revise failed:\n" * join(sort!(["$(failure.file): $(sprint(showerror, failure.problem))" for failure in failures]), "\n")
end

"""
Check changed sources before applying revisions.
Install a changed environment and apply the edits in `tree`.
Return the reason to fail the run, or `nothing` on success.
Discard cached setups after a revision.
Call `CODE_CHANGE_HOOKS` after a code change.
Send Revise's log records to the journal.
"""
function apply_edits(tree::AbstractString)::Union{Nothing, String}
    Revise.active[] || return "Revise is inactive. Enable it before running warmd."
    with_logger(ConsoleLogger(JOURNAL[])) do
        try
            sources = source_stamps(tree)
            edited = changed_sources(sources)
            broken = syntax_problems(sources, edited)
            isempty(broken) || return "Syntax errors, so no edit was applied:\n" * join(broken, "\n")
            world = Base.get_world_counter()
            REVISED[] |= any(edited_since_read, edited)
            changed = stamp_and_queue!(sources, edited) > 0
            changed |= follow_environment!(tree)
            REVISED[] && hold_extensions!(tree)  # first: Revise retries Julia's failed extensions
            problem = revise_pending!()
            if isnothing(problem)
                deferred = @lock Revise.revise_lock [joinpath(Revise.basedir(data), file)
                    for (data, file) in Revise.revision_queue if haskey(Revise.missing_file_times, (data, file))]
                if isempty(deferred)
                    failed = retried_extension_problems()
                    load_held_extensions!()
                    failed = sort!(union(failed, extension_problems()))
                    problem = isempty(failed) ? nothing : join(failed, "\n")
                else
                    problem = "Revise deferred missing source files:\n" * join(sort!(deferred), "\n")
                end
            end
            changed |= Base.get_world_counter() != world
            (changed || !isnothing(problem)) && forget_setups!()
            changed && announce_code_change!()
            return problem
        catch problem
            forget_setups!()
            "Revise failed:\n" * sprint(showerror, problem, catch_backtrace())
        finally
            flush(JOURNAL[])
        end
    end
end

"""
Store the zero-argument functions to call after a code change.
Register library cache resets here from package extensions.
"""
const CODE_CHANGE_HOOKS = Function[]

"""Call the code change hooks in the latest world. Retire the daemon if a hook fails."""
function announce_code_change!()::Nothing
    try
        foreach(Base.invokelatest, CODE_CHANGE_HOOKS)
    catch
        isnothing(RESTART_REASON[]) && (RESTART_REASON[] = "a code change hook failed")
        rethrow()
    end
    return nothing
end

"""
Device probes: each returns why its device cannot serve the next run, or `nothing`. A package extension adds the probe
of its device library when that library loads, so the core depends on none.
"""
const DEVICE_PROBES = Function[]

"""
Why the daemon's device cannot serve the next run, or `nothing`: the first problem a probe of `probes` reports. A probe
that throws reports its error.
"""
function device_problem(probes::AbstractVector{<:Function})::Union{Nothing, AbstractString}
    for probe in probes
        problem = try
            Base.invokelatest(probe)::Union{Nothing, AbstractString}
        catch thrown
            "A device probe threw:\n" * sprint(showerror, thrown, catch_backtrace())
        end
        isnothing(problem) || return problem
    end
    return nothing
end
