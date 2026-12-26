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
Hold waiting extensions and failed extensions with no loaded module.
Keep registered failures in Julia's list for warmd's initializer check.
"""
function hold_extensions!(tree::AbstractString)::Nothing
    @lock Base.require_lock for waiting in [collect(values(Base.EXT_DORMITORY)); [Base.EXT_DORMITORY_FAILED]]
        union!(HELD_EXTENSIONS, filter(waiting) do extension
            !Base.root_module_exists(extension.id) && any(
                dependency -> in_tree(dependency, tree), Base.EXT_PRIMED[extension.id])
        end)
        filter!(!in(HELD_EXTENSIONS), waiting)
    end
    return nothing
end

"""Run `load` while Julia loads each package from source, without the cache of compiled packages."""
function from_source(load::Function)::Any
    field = Base.fieldindex(Base.JLOptions, :use_compiled_modules)
    option = Ptr{fieldtype(Base.JLOptions, field)}(cglobal(:jl_options)) + fieldoffset(Base.JLOptions, field)
    previous = unsafe_load(option)
    unsafe_store!(option, 0)
    try
        return load()
    finally
        unsafe_store!(option, previous)
    end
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
            loaded = from_source(() -> Base.run_extension_callbacks(extension))
            loaded && continue
            push!(Base.EXT_DORMITORY_FAILED, extension)
            # Else Revise tracks each file twice after a later load, and deletes each edited method twice.
            Revise.remove_from_included_files(Symbol(extension.id.name))
        end
    end
    return nothing
end

"""Julia calls this after each package that it loads: the package can be the last trigger of a held extension."""
note_loaded_package(::Base.PkgId)::Nothing = load_held_extensions!()
