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

"""One run of a script: its module, the world age before it, and the files that it includes."""
struct ScriptRun
    script_module::Module
    world::UInt
    files::Base.Lockable{Set{Symbol}, ReentrantLock}
end
ScriptRun(script_module::Module) = ScriptRun(script_module, Base.get_world_counter(), Base.Lockable(Set{Symbol}()))

"""The files that packages included into themselves since the daemon started. A package image's includes are absent."""
const PACKAGE_FILES = Base.Lockable(Set{Symbol}())

"""The run that the current task belongs to; `nothing` outside a script's run."""
const SCRIPT_RUN = Base.ScopedValues.ScopedValue{Union{Nothing, ScriptRun}}(nothing)

"""The file whose code calls `include`: the first past this one on the stack. Base's own files have relative paths."""
function including_file()::Union{Nothing, Symbol}
    frames = stacktrace()
    caller = findfirst(frame -> frame.file !== Symbol(@__FILE__) && isabspath(String(frame.file)), frames)
    return isnothing(caller) ? nothing : frames[caller].file
end

"""Whether `target` belongs to a package. Julia loads a package's main file into `Base.__toplevel__`, whose root is `Base`."""
in_package(target::Module)::Bool = Base.moduleroot(target) !== Main

"""
`Base.include_callbacks` entry: note the file. The current run includes a file that goes into the run's module, or that a
file of the run includes. Any other include into a package is the package's, whenever it happens.
"""
function note_run_include(target::Module, path::AbstractString)::Nothing
    script_run = SCRIPT_RUN[]
    if !isnothing(script_run) && target !== Base.__toplevel__
        caller = including_file()
        by_run = @lock script_run.files in_run(target, script_run.script_module) || caller in script_run.files[]
        by_run && return @lock script_run.files (push!(script_run.files[], Symbol(path)); nothing)
    end
    in_package(target) && @lock PACKAGE_FILES push!(PACKAGE_FILES[], Symbol(path))
    return nothing
end

"""Whether `method` comes from a package or system image."""
in_image(method::Method)::Bool = ccall(:jl_object_in_image, UInt8, (Any,), method) != 0

"""
The methods that `script_run` gave to functions and types of other modules. Their code stands in the run's module or a
submodule, or in one of its files (`@eval Package f() = 1`, `Base.include(Package, file)`).
"""
function lent_methods(script_run::ScriptRun)::Vector{Method}
    script_module, files, lent = script_run.script_module, @lock(script_run.files, copy(script_run.files[])), Method[]
    Base.visit(Core.methodtable) do method
        method.primary_world > script_run.world || return
        from_run = in_run(method.module, script_module) || method.file in files
        from_run && !callee_in_run(method.sig, script_module) && push!(lent, method)
        return
    end
    return lent
end

"""The files that both `script_run` and a package include. A method of such a file can be either's."""
function shared_files(script_run::ScriptRun)::Set{Symbol}
    files = @lock script_run.files copy(script_run.files[])
    shared = @lock PACKAGE_FILES intersect(files, PACKAGE_FILES[])
    Base.visit(Core.methodtable) do method
        method.file in files && in_image(method) && push!(shared, method.file)
        return
    end
    return shared
end

"""
Delete the methods that `script_run` gave to other modules (`lent_methods`), also those that a newer method hides. Julia
then calls the methods they replaced again, so a script's stand-in for a package's function ends with its run.
If the run and a package share a file, delete nothing and return the reason to restart the daemon.
Call it in the latest world (`Base.invokelatest`): the methods are newer than the request.
"""
function delete_lent_methods!(script_run::ScriptRun)::Union{Nothing, String}
    shared = shared_files(script_run)
    isempty(shared) || return "a script and a package both include $(join(sort!(collect(shared)), ", ")), so its methods can be either's"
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
