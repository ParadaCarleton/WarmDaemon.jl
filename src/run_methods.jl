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

"""The request module and its include paths. Protect the paths with `lock`."""
const RunFiles = @NamedTuple{script_module::Module, paths::Set{Symbol}, lock::ReentrantLock}
const RUN_FILES = Base.ScopedValues.ScopedValue{Union{Nothing, RunFiles}}(nothing)

"""Create the include record for `script_module`."""
run_files(script_module::Module)::RunFiles = (; script_module, paths = Set{Symbol}(), lock = ReentrantLock())

"""Record files included in the run module by a task in the request scope."""
function note_run_include(into::Module, path::AbstractString)::Nothing
    files = RUN_FILES[]
    if files !== nothing && in_run(into, files.script_module)
        Base.@lock files.lock push!(files.paths, Symbol(path))
    end
    return nothing
end

"""Return `run()`. When `files` is set, record includes in this scope and its child tasks."""
function with_run_files(run::Run, files::Union{Nothing, RunFiles}) where {Run}
    files === nothing && return run()
    return Base.ScopedValues.with(run, RUN_FILES => files)
end

"""Return a snapshot of the paths recorded for this request."""
run_paths(files::RunFiles)::Set{Symbol} = Base.@lock files.lock copy(files.paths)

"""Collect enabled methods defined by a run for functions or types of other modules."""
struct LentMethods{Paths<:AbstractSet{Symbol}}
    script_module::Module
    files::Paths
    world::UInt
    methods::Vector{Method}
end

"""
Visit the table entries so a newer definition cannot hide an enabled method.
Julia sets a finite `max_world` when it disables an entry.
"""
function Base.visit(lent::LentMethods, entry::Core.TypeMapEntry)::Nothing
    while true
        if (@atomic :monotonic entry.max_world) == typemax(UInt)
            method = entry.func::Method
            if method.primary_world > lent.world &&
                (in_run(method.module, lent.script_module) || method.file in lent.files) &&
                !callee_in_run(method.sig, lent.script_module)
                push!(lent.methods, method)
            end
        end
        next = @atomic :monotonic entry.next
        next === nothing && return nothing
        entry = next::Core.TypeMapEntry
    end
end

"""
Delete enabled methods a run gave to other modules, including methods hidden by newer definitions.
Collect the methods before deletion because deleting a method changes the table.
"""
function delete_lent_methods!(script_module::Module, files::AbstractSet{Symbol}, world::UInt)::Nothing
    lent = LentMethods(script_module, files, world, Method[])
    Base.visit(lent, Core.methodtable)
    foreach(Base.delete_method, lent.methods)
    return nothing
end
