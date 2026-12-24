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

"""One include during a run: the module that the file goes into, the file, the world age before it, and whether the run did it."""
struct RunInclude
    target::Module
    path::Symbol
    world::UInt
    by_run::Bool
end

"""One run of a script: its module, the world age before it, and the includes under it in their order."""
struct ScriptRun
    script_module::Module
    world::UInt
    includes::Base.Lockable{Vector{RunInclude}, ReentrantLock}
end
ScriptRun(script_module::Module) = ScriptRun(script_module, Base.get_world_counter(), Base.Lockable(RunInclude[]))

"""Whether the run did the last of `includes`."""
run_did_last(includes::Vector{RunInclude})::Bool = !isempty(includes) && last(includes).by_run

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
module, or that a file of the run includes. Any other include is a package's, whenever it happens. Julia loads a
package's main file into `Base.__toplevel__`.
"""
function note_run_include(target::Module, path::AbstractString)::Nothing
    script_run = SCRIPT_RUN[]
    isnothing(script_run) && return nothing
    caller = including_file()
    @lock script_run.includes begin
        includes = script_run.includes[]
        by_run = target !== Base.__toplevel__ &&
            (in_run(target, script_run.script_module) || run_did_last(filter(noted -> noted.path === caller, includes)))
        push!(includes, RunInclude(target, Symbol(path), Base.get_world_counter(), by_run))
    end
    return nothing
end

"""
Whether the run evaluated `method`: it did the last include of the file into the method's module before `method`. Without
such an include (`@eval Package f() = 1`), the file's last include into any module counts.
The methods of a package image are the package's.
"""
function run_evaluated(method::Method, includes::Vector{RunInclude})::Bool
    ccall(:jl_object_in_image, UInt8, (Any,), method) == 0 || return false
    earlier = filter(noted -> noted.path === method.file && noted.world < method.primary_world, includes)
    into_module = filter(noted -> in_run(method.module, noted.target), earlier)
    return run_did_last(isempty(into_module) ? earlier : into_module)
end

"""
The methods that `script_run` gave to functions and types of other modules. Their code stands in the run's module or a
submodule, or in one of its files (`@eval Package f() = 1`, `Base.include(Package, file)`).
A package keeps each method that it evaluated itself, also from a file that the run includes too.
"""
function lent_methods(script_run::ScriptRun)::Vector{Method}
    script_module, includes, lent = script_run.script_module, @lock(script_run.includes, copy(script_run.includes[])), Method[]
    Base.visit(Core.methodtable) do method
        method.primary_world > script_run.world || return
        from_run = in_run(method.module, script_module) || run_evaluated(method, includes)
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
