"""Whether `candidate` is `script_module` or a submodule of it."""
function in_run(candidate::Module, script_module::Module)::Bool
    while candidate !== script_module
        parent = parentmodule(candidate)
        parent === candidate && return false
        candidate = parent
    end
    return true
end

"""Check whether every callee of `signature` belongs to this run."""
function callee_in_run(signature::Type, script_module::Module)::Bool
    parameters = Base.unwrap_unionall(signature).parameters
    # A method with keywords has a second method, `kwcall(keywords, f, arguments...)`.
    callee = parameters[1]
    if callee === typeof(Core.kwcall) && length(parameters) >= 3
        callee = parameters[3]
    end
    return callee isa Union{Type, TypeVar} && type_in_run(callee, script_module)
end

"""Return the type or type variable `T` described by `Type{T}`."""
function described_type(@nospecialize(type::Type))::Union{Type, TypeVar}
    return @static VERSION >= v"1.14-" ? Base.type_parameter(type) : only(type.parameters)
end

"""Check whether all types allowed by a callee signature belong to this run."""
type_in_run(bound::TypeVar, script_module::Module)::Bool = type_in_run(bound.ub, script_module)
function type_in_run(@nospecialize(type::Type), script_module::Module)::Bool
    unwrapped = Base.unwrap_unionall(type)
    if unwrapped isa Union
        return type_in_run(unwrapped.a, script_module) && type_in_run(unwrapped.b, script_module)
    end
    Base.isType(unwrapped) && return type_in_run(described_type(unwrapped), script_module)
    return unwrapped isa DataType && in_run(parentmodule(unwrapped), script_module)
end

"""The files that the run under way includes."""
const RUN_FILES = Base.Lockable(Set{Symbol}())

"""Whether `path` lies in the source folder of the package that `candidate` belongs to."""
function own_source(candidate::Module, path::AbstractString)::Bool
    entry = pathof(Base.moduleroot(candidate))
    return !isnothing(entry) && startswith(path, joinpath(dirname(entry), ""))
end

"""`Base.include_callbacks` entry: note `path` in `RUN_FILES`."""
note_run_include(::Module, path::AbstractString)::Nothing = (@lock RUN_FILES push!(RUN_FILES[], Symbol(path)); nothing)

"""
The methods newer than world age `world` that a run gave to functions and types of other modules, newest first. Their code
stands in `script_module` or a submodule, or in one of `files` (`@eval Package f() = 1`, `Base.include(Package, file)`).
A package that loads during the run keeps the methods of its own source files.
"""
function lent_methods(script_module::Module, files::AbstractSet{Symbol}, world::UInt)::Vector{Method}
    lent = Method[]
    Base.visit(Core.methodtable) do method
        method.primary_world > world || return
        from_run = in_run(method.module, script_module) || method.file in files && !own_source(method.module, String(method.file))
        from_run && !callee_in_run(method.sig, script_module) && push!(lent, method)
        return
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
