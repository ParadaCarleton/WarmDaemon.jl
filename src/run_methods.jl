"""Whether `candidate` is `script_module` or a submodule of it."""
function in_run(candidate::Module, script_module::Module)::Bool
    while candidate !== script_module
        parent = parentmodule(candidate)
        parent === candidate && return false
        candidate = parent
    end
    return true
end

"""The module that owns the function or type that a method with signature `signature` belongs to."""
function callee_module(signature::Type)::Module
    parameters = Base.unwrap_unionall(signature).parameters
    # A method with keywords has a second method, `kwcall(keywords, f, arguments...)`.
    return owner_module(parameters[1] === typeof(Core.kwcall) ? parameters[3] : parameters[1])
end

"""The type `T` that a `Type{T}` in a signature describes, or its type variable."""
described_type(@nospecialize(type::Type)) = @static VERSION >= v"1.14-" ? Base.type_parameter(type) : only(type.parameters)

owner_module(bound::TypeVar)::Module = owner_module(bound.ub)
function owner_module(@nospecialize(type::Type))::Module
    unwrapped = Base.unwrap_unionall(type)
    unwrapped isa Union && return owner_module(unwrapped.a)
    Base.isType(unwrapped) && return owner_module(described_type(unwrapped))
    return unwrapped isa DataType ? parentmodule(unwrapped) : Core
end

"""Return `run()`. Add to `files` the path of each file that `script_module` or a submodule includes meanwhile."""
function with_run_files(run::Function, files::Set{Symbol}, script_module::Module)
    note = (into::Module, path::AbstractString) -> (in_run(into, script_module) && push!(files, Symbol(path)); nothing)
    push!(Base.include_callbacks, note)
    try
        return run()
    finally
        filter!(callback -> callback !== note, Base.include_callbacks)
    end
end

"""
The methods newer than world age `world` that a run gave to functions and types of other modules, newest first. Their code
stands in `script_module` or a submodule, or in one of `files` (`@eval Package f() = 1`).
"""
function lent_methods(script_module::Module, files::AbstractSet{Symbol}, world::UInt)::Vector{Method}
    lent = Method[]
    Base.visit(Core.methodtable) do method
        method.primary_world > world && (in_run(method.module, script_module) || method.file in files) &&
            !in_run(callee_module(method.sig), script_module) && push!(lent, method)
    end
    return sort!(lent; by = method -> method.primary_world, rev = true)
end

"""
Delete the methods a run gave to other modules (`lent_methods`). Julia then calls the methods they replaced again, so a
script's stand-in for a package's function ends with its run. A method the run itself replaced or deleted is no longer
the one its signature finds; the newest-first order brings the replaced ones back, and deletes them in turn.
Call it in the latest world (`Base.invokelatest`): the methods are newer than the request.
"""
function delete_lent_methods!(script_module::Module, files::AbstractSet{Symbol}, world::UInt)::Nothing
    for method in lent_methods(script_module, files, world)
        found = Base._which(method.sig; raise = false)
        !isnothing(found) && found.method === method && Base.delete_method(method)
    end
    return nothing
end
