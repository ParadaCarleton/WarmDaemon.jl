"""
Extensions that depend on the tree's packages and wait for a trigger or a retry after an edit.
Julia compiles an extension in a worker against the package's cache file, which holds the code from before the edits.
So warmd takes these extensions from Julia and loads them from source, against the package as it is now.
"""
const HELD_EXTENSIONS = Base.ExtensionId[]

"""Whether the package `id` lies below `tree`."""
function in_tree(id::Base.PkgId, tree::AbstractString)::Bool
    root = Base.maybe_root_module(id)
    folder = isnothing(root) ? nothing : pkgdir(root)
    return !isnothing(folder) && isdir(folder) && startswith(realpath(folder), joinpath(realpath(tree), ""))
end

"""
Hold waiting extensions and failed extensions with no loaded module. Register the tree's newly declared extensions first,
since Revise would register one after its edits and load it in a worker.
Keep registered failures in Julia's list for warmd's initializer check.
"""
function hold_extensions!(tree::AbstractString)::Nothing
    packages = @lock Revise.revise_lock collect(keys(Revise.pkgdatas))
    @lock Base.require_lock foreach(Base.insert_extension_triggers, filter(id -> in_tree(id, tree), packages))
    @lock Base.require_lock for waiting in [collect(values(Base.EXT_DORMITORY)); [Base.EXT_DORMITORY_FAILED]]
        union!(HELD_EXTENSIONS, filter(waiting) do extension
            !Base.root_module_exists(extension.id) && any(
                dependency -> in_tree(dependency, tree), Base.EXT_PRIMED[extension.id])
        end)
        filter!(!in(HELD_EXTENSIONS), waiting)
    end
    return nothing
end

"""The loads from source under way, and Julia's option from before the first of them. Guarded by `Base.require_lock`."""
const SOURCE_LOADS = Ref((; running = 0, compiled_modules = Int8(0)))

"""
Run `load` while Julia loads each package from source, without the cache of compiled packages. The caller holds
`Base.require_lock`. Julia drops that lock while it evaluates a package, so loads can overlap: the last one to end
restores the option.
"""
function from_source(load::Function)::Any
    Base.assert_havelock(Base.require_lock)
    field = Base.fieldindex(Base.JLOptions, :use_compiled_modules)
    option = Ptr{Int8}(cglobal(:jl_options)) + fieldoffset(Base.JLOptions, field)
    (; running, compiled_modules) = SOURCE_LOADS[]
    SOURCE_LOADS[] = (; running = running + 1, compiled_modules = running == 0 ? unsafe_load(option) : compiled_modules)
    unsafe_store!(option, 0)
    try
        return load()
    finally
        (; running, compiled_modules) = SOURCE_LOADS[]
        SOURCE_LOADS[] = (; running = running - 1, compiled_modules)
        running == 1 && unsafe_store!(option, compiled_modules)
    end
end

"""
Undo a failed load of the package `id`, which began at `world` with the packages `earlier` loaded: delete its methods, and
Revise's records of its files. With those records Revise would track each file twice after a later load, and delete each
edited method twice.
A method that it evaluated into an earlier package carries one of its files. A package that loaded since can include the same
file, so its methods stay.
"""
function forget_failed_load!(id::Base.PkgId, world::UInt, earlier::Set{Base.PkgId})::Nothing
    package(mod::Module)::Base.PkgId = Base.PkgId(Base.moduleroot(mod))
    main_file = get(Base.pkgorigins, id, Base.PkgOrigin()).path  # Julia includes it from outside the package
    own_record((mod, file)::Tuple{Module, String})::Bool = package(mod) == id || file == main_file
    files = @lock Revise.revise_lock begin
        records = filter(own_record, Revise.included_files)
        filter!(!own_record, Revise.included_files)
        Set{Symbol}(Symbol(file) for (_, file) in records)
    end
    partial = Method[]
    Base.visit(Core.methodtable) do method
        owner = package(method.module)
        own = owner == id || (method.file in files && owner in earlier)
        method.primary_world > world && own && push!(partial, method)
        return
    end
    foreach(delete_enabled_method, partial)
    return nothing
end

"""Load each held extension whose triggers are loaded. One that fails joins Julia's failed extensions."""
function load_held_extensions!()::Nothing
    @lock Base.require_lock begin
        ready = filter(HELD_EXTENSIONS) do extension
            all(Base.EXT_PRIMED[extension.id]) do trigger
                Base.root_module_exists(trigger) && !haskey(Base.package_locks, trigger)
            end
        end
        filter!(!in(ready), HELD_EXTENSIONS)
        for extension in sort!(ready; by = extension -> extension.n_total_triggers)
            world, earlier = Base.get_world_counter(), Set(keys(Base.loaded_modules))
            loaded = from_source(() -> Base.run_extension_callbacks(extension))
            loaded && continue
            push!(Base.EXT_DORMITORY_FAILED, extension)
            Base.invokelatest(forget_failed_load!, extension.id, world, earlier)
        end
    end
    return nothing
end

"""Julia calls this after each package that it loads: the package can be the last trigger of a held extension."""
function note_loaded_package(id::Base.PkgId)::Nothing
    record_load_stamps!(id)
    return load_held_extensions!()
end
