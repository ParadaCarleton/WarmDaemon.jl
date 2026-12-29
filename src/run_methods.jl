"""Check whether `candidate` is in `roots` or is a submodule of one of them."""
function in_run(candidate::Module, roots::Union{Tuple{Module}, AbstractSet{Module}})::Bool
    while !(candidate in roots)
        parent = parentmodule(candidate)
        parent === candidate && return false
        candidate = parent
    end
    return true
end

"""Check whether `candidate` is `root` or one of its submodules."""
in_run(candidate::Module, root::Module)::Bool = in_run(candidate, (root,))

"""The callee's type in a method's `signature`. A method with keywords has a second method, `kwcall(keywords, f, arguments...)`."""
function callee_type(signature::Type)::Any
    parameters = Base.unwrap_unionall(signature).parameters
    return parameters[1] === typeof(Core.kwcall) && length(parameters) >= 3 ? parameters[3] : parameters[1]
end

"""Check whether every callee of `signature` belongs to this run."""
function callee_in_run(signature::Type, modules::AbstractSet{Module})::Bool
    callee = callee_type(signature)
    return callee isa Union{Type, TypeVar} && type_in_run(callee, modules)
end

"""Whether `method` is the first of a closure. A new closure's method replaces no other."""
function starts_closure(method::Method)::Bool
    callee = callee_type(method.sig)
    unwrapped = Base.unwrap_unionall(callee)
    unwrapped isa DataType && count('#', String(nameof(unwrapped))) > 1 || return false  # `#f` is the type of function `f`
    return isempty(Base._methods_by_ftype(Tuple{callee, Vararg}, nothing, -1, method.primary_world - 1))
end

"""Return the type or type variable `T` described by `Type{T}`."""
function described_type(@nospecialize(type::Type))::Union{Type, TypeVar}
    return @static VERSION >= v"1.14-" ? Base.type_parameter(type) : only(type.parameters)
end

"""Check whether all types allowed by a callee signature belong to this run."""
type_in_run(bound::TypeVar, modules::AbstractSet{Module})::Bool = type_in_run(bound.ub, modules)
function type_in_run(@nospecialize(type::Type), modules::AbstractSet{Module})::Bool
    unwrapped = Base.unwrap_unionall(type)
    if unwrapped isa Union
        return type_in_run(unwrapped.a, modules) && type_in_run(unwrapped.b, modules)
    end
    Base.isType(unwrapped) && return type_in_run(described_type(unwrapped), modules)
    return unwrapped isa DataType && in_run(parentmodule(unwrapped), modules)
end

"""The world age before a run, plus the run's modules and files."""
struct ScriptRun
    script_module::Module
    world::UInt
    files::Base.Lockable{Set{Symbol}, ReentrantLock}
    modules::Base.Lockable{Set{Module}, ReentrantLock}
end

"""Start a method record for `script_module` at the current world age."""
function ScriptRun(script_module::Module)
    return ScriptRun(script_module, Base.get_world_counter(), Base.Lockable(Set{Symbol}()), Base.Lockable(Set([script_module])))
end

"""
The files that packages and other code outside a run included since the daemon started, each with the world age before its
latest include. A package image's includes are absent.
"""
const OTHER_FILES = Base.Lockable(Dict{Symbol, UInt}())

"""The run that the current task belongs to; `nothing` outside a run."""
const SCRIPT_RUN = Base.ScopedValues.ScopedValue{Union{Nothing, ScriptRun}}(nothing)

"""Record a setup or item module the runner created during this request."""
function note_run_module!(mod::Module)::Nothing
    script_run = SCRIPT_RUN[]
    isnothing(script_run) || @lock script_run.modules push!(script_run.modules[], mod)
    return nothing
end

"""Count `files` as files of the current run."""
function add_run_files!(files::AbstractVector{<:AbstractString})::Nothing
    script_run = SCRIPT_RUN[]
    isnothing(script_run) || @lock script_run.files union!(script_run.files[], Symbol.(files))
    return nothing
end

"""The file whose code calls `include`: the first on the stack that is not warmd's. Base's own files have relative paths."""
function including_file()::Union{Nothing, Symbol}
    files = [String(frame.file) for frame in stacktrace()]
    caller = findfirst(file -> isabspath(file) && !startswith(file, joinpath(@__DIR__, "")), files)
    return isnothing(caller) ? nothing : Symbol(files[caller])
end

"""
`Base.include_callbacks` entry: note the file. The current run includes a file that goes into the run's module, or that a
file of the run includes. Any other include is not the run's, whenever it happens: Julia loads a package's main file into
`Base.__toplevel__`, and a package can include a file into any module.
"""
function note_run_include(target::Module, path::AbstractString)::Nothing
    script_run = SCRIPT_RUN[]
    if !isnothing(script_run) && target !== Base.__toplevel__
        caller = including_file()
        by_run = @lock script_run.files in_run(target, script_run.script_module) || caller in script_run.files[]
        by_run && return add_run_files!([path])
    end
    @lock OTHER_FILES OTHER_FILES[][Symbol(path)] = Base.get_world_counter()
    return nothing
end

"""Whether `method` comes from a package or system image."""
in_image(method::Method)::Bool = ccall(:jl_object_in_image, UInt8, (Any,), method) != 0

"""
The methods that warmd's extensions added to other packages.
A run that is the first to load such a package also loads the extension.
"""
const OWN_METHODS = Base.Lockable(Set{Method}())

"""Record that an extension of warmd added the method for `signature`."""
function note_own_method!(signature::Type)::Nothing
    method = Base.invokelatest(which, signature)::Method
    @lock OWN_METHODS push!(OWN_METHODS[], method)
    return nothing
end

"""
Classify new methods on functions and types outside the run's modules.
A lent method belongs to the script module or comes from one of the run's files.
Package images, files included by other code during the run and `OWN_METHODS` explain methods from outside the run.
A closure's first method can carry the macro's filename or no filename.
An unexplained method is unknown, for example from `include_string` into a persistent module.
Text evaluated under a filename included by a package in the same run can escape classification.
"""
function given_methods(script_run::ScriptRun)::@NamedTuple{lent::Vector{Method}, unknown::Vector{Method}}
    script_module, lent, unknown = script_run.script_module, Method[], Method[]
    files, others = @lock(script_run.files, copy(script_run.files[])), @lock(OTHER_FILES, copy(OTHER_FILES[]))
    modules, own = @lock(script_run.modules, copy(script_run.modules[])), @lock(OWN_METHODS, copy(OWN_METHODS[]))
    Base.visit(Core.methodtable) do method
        method.primary_world > script_run.world && !callee_in_run(method.sig, modules) || return
        if in_run(method.module, script_module) || method.file in files
            push!(lent, method)
        elseif !(get(others, method.file, UInt(0)) >= script_run.world || in_image(method) || method in own || starts_closure(method))
            push!(unknown, method)
        end
        return
    end
    return (; lent, unknown)
end

"""The files that both `script_run` and other code include. A method of such a file can be either's."""
function shared_files(script_run::ScriptRun)::Set{Symbol}
    files = @lock script_run.files copy(script_run.files[])
    shared = @lock OTHER_FILES intersect(files, keys(OTHER_FILES[]))
    Base.visit(Core.methodtable) do method
        method.file in files && in_image(method) && push!(shared, method.file)
        return
    end
    return shared
end

"""Delete `method`, unless the code that defined it has deleted it."""
function delete_enabled_method(method::Method)::Nothing
    try
        Base.delete_method(method)
    catch problem
        problem isa ErrorException && occursin("already disabled", problem.msg) || rethrow()
    end
    return nothing
end

"""
Delete the methods that `script_run` gave to other modules, including shadowed methods.
Julia can call the original methods again after cleanup.
Call `CODE_CHANGE_HOOKS` after a deletion.
Return the reason to restart the daemon if method ownership is ambiguous.
Call this function with `Base.invokelatest` to see methods defined during the request.
"""
function delete_lent_methods!(script_run::ScriptRun)::Union{Nothing, String}
    shared = shared_files(script_run)
    isempty(shared) || return "a script and other code both include $(join(sort!(collect(shared)), ", ")), so its methods can be either's"
    (; lent, unknown) = given_methods(script_run)
    isempty(unknown) || return "the script or a package defined $(first(unknown)), and warmd cannot tell which"
    foreach(delete_enabled_method, lent)
    isempty(lent) || announce_code_change!()
    return nothing
end
