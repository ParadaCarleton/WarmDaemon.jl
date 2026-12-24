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

"""
One run of a script: its module, the world age before it, and each include under it. `includes` maps the module a file
goes into and the file to whether the run includes it there; `false` stands for a package that includes its own file.
"""
struct ScriptRun
    script_module::Module
    world::UInt
    includes::Base.Lockable{Dict{Tuple{Module, Symbol}, Bool}, ReentrantLock}
end
ScriptRun(script_module::Module) = ScriptRun(script_module, Base.get_world_counter(), Base.Lockable(Dict{Tuple{Module, Symbol}, Bool}()))

"""The files that `script_run` includes, into any module."""
run_files(script_run::ScriptRun)::Set{Symbol} = @lock script_run.includes Set(path for ((_, path), by_run) in script_run.includes[] if by_run)

"""The run that the current task belongs to; `nothing` outside a script's run."""
const SCRIPT_RUN = Base.ScopedValues.ScopedValue{Union{Nothing, ScriptRun}}(nothing)

"""The file whose code calls `include`: the first past this one on the stack. Base's own files have relative paths."""
function including_file()::Union{Nothing, Symbol}
    frames = stacktrace()
    caller = findfirst(frame -> frame.file !== Symbol(@__FILE__) && isabspath(String(frame.file)), frames)
    return isnothing(caller) ? nothing : frames[caller].file
end

"""
`Base.include_callbacks` entry: note the include in the current run. The run includes a file that goes into the run's
module, or that a file of the run includes. Any other include is a package's, whenever it happens.
"""
function note_include(target::Module, path::AbstractString)::Nothing
    script_run = SCRIPT_RUN[]
    isnothing(script_run) && return nothing
    by_run = in_run(target, script_run.script_module) || including_file() in run_files(script_run)
    @lock script_run.includes script_run.includes[][(target, Symbol(path))] = by_run
    return nothing
end

"""Whether `path` lies in the source folder of the package that `candidate` belongs to."""
function own_source(candidate::Module, path::AbstractString)::Bool
    entry = pathof(Base.moduleroot(candidate))
    return !isnothing(entry) && startswith(path, joinpath(dirname(entry), ""))
end

"""
The methods that `script_run` gave to functions and types of other modules. Their code stands in the run's module or a
submodule, or in one of its files (`@eval Package f() = 1`, `Base.include(Package, file)`).
A package keeps the methods of its own source files and of each file that it includes into itself.
"""
function lent_methods(script_run::ScriptRun)::Vector{Method}
    script_module, files, lent = script_run.script_module, run_files(script_run), Method[]
    by_packages = @lock script_run.includes [key for (key, by_run) in script_run.includes[] if !by_run]
    package_own(method::Method)::Bool = own_source(method.module, String(method.file)) ||
        any(((target, path),) -> path === method.file && in_run(method.module, target), by_packages)
    Base.visit(Core.methodtable) do method
        method.primary_world > script_run.world || return
        from_run = in_run(method.module, script_module) || method.file in files && !package_own(method)
        from_run && !callee_in_run(method.sig, script_module) && push!(lent, method)
        return
    end
    return lent
end

"""
Delete the methods that `script_run` gave to other modules (`lent_methods`), also those that a newer method hides. Julia
then calls the methods they replaced again, so a script's stand-in for a package's function ends with its run.
Call it in the latest world (`Base.invokelatest`): the methods are newer than the request.
"""
function delete_lent_methods!(script_run::ScriptRun)::Nothing
    for method in lent_methods(script_run)
        try
            Base.delete_method(method)
        catch problem
            # The run itself deleted this one.
            problem isa ErrorException && occursin("already disabled", problem.msg) || rethrow()
        end
    end
    return nothing
end
