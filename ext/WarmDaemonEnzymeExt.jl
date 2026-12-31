"""
End Enzyme's derivatives of replaced code after a code change.
A derivative can outlive the code it was compiled from. It then returns slopes of the old code without an error.
"""
module WarmDaemonEnzymeExt

using Enzyme: Enzyme
using WarmDaemon: WarmDaemon, journal

const Code = Core.CodeInstance
const OPEN_WORLD = typemax(UInt)

"""The world of the last search. An open derivative was right in it, or was compiled after it."""
const SEARCHED_WORLD = Ref{UInt}(0)

"""Register the search for outlived derivatives as a code change hook."""
function __init__()::Nothing
    SEARCHED_WORLD[] = Base.get_world_counter()
    push!(WarmDaemon.CODE_CHANGE_HOOKS, end_outlived_derivatives!)
    return nothing
end

"""
End each outlived derivative and every caller of it, so the next call compiles it again.
Report them in the journal: Julia or Enzyme missed the change of the code below each one.
Call this function in the newest world, while no other task compiles.
"""
function end_outlived_derivatives!()::Nothing
    outlived = outlived_derivatives(SEARCHED_WORLD[])
    last_world = Base.get_world_counter() - 1
    foreach(derivative -> ccall(:jl_invalidate_code_instance, Cvoid, (Any, UInt), derivative, last_world), outlived)
    isempty(outlived) || journal("warmd: ended $(length(outlived)) derivatives that outlived their code, of ",
        join(sort!(unique!(map(differentiated, outlived))), ", "))
    SEARCHED_WORLD[] = Base.get_world_counter()
    return nothing
end

"""
Return the derivatives that hold in the newest world although code below them has ended, or a call has changed since the world `searched`.
Julia ends the code below a derivative after each change, so the search checks the calls of the derivatives alone.
"""
function outlived_derivatives(searched::UInt)::Vector{Code}
    derivatives = open_derivatives()
    callers = callers_below(derivatives)
    ended = Code[code for code in keys(callers) if code.max_world != OPEN_WORLD]
    dispatch_worlds = IdDict{Type, UInt}()
    append!(ended, filter(code -> any(edge -> has_changed(edge, max(searched, code.min_world), dispatch_worlds), code.edges), derivatives))
    reached = Base.IdSet{Code}()
    while !isempty(ended)
        code = pop!(ended)
        code in reached && continue
        push!(reached, code)
        append!(ended, callers[code])
    end
    return filter(in(reached), derivatives)
end

"""
Check whether the code of `edge` has ended, or whether a call of it has met another method since `world`.
The replacement of a method ends the callers of its code and leaves that code open.
`dispatch_worlds` keeps the answers of `dispatch_world`.
"""
has_changed(edge::Code, world::UInt, dispatch_worlds::IdDict{Type, UInt})::Bool =
    edge.max_world != OPEN_WORLD || has_changed(Base.get_ci_mi(edge), world, dispatch_worlds)
has_changed(edge::Core.MethodInstance, world::UInt, dispatch_worlds::IdDict{Type, UInt})::Bool =
    edge.def isa Method && has_changed(edge.specTypes, world, dispatch_worlds)
has_changed(edge::Type, world::UInt, dispatch_worlds::IdDict{Type, UInt})::Bool = get!(() -> dispatch_world(edge), dispatch_worlds, edge) > world
has_changed(@nospecialize(_), ::UInt, ::IdDict{Type, UInt})::Bool = false

"""Return the first world from which a call of `signature` meets the methods that it meets now."""
function dispatch_world(@nospecialize(signature::Type))::UInt
    first_world, last_world = Ref(typemin(UInt)), Ref(OPEN_WORLD)
    Base._methods_by_ftype(signature, nothing, -1, Base.get_world_counter(), true, first_world, last_world, Ref{Int32}(0))
    return first_world[]
end

"""Return the code that Enzyme's generated entry points hold for the newest world."""
function open_derivatives()::Vector{Code}
    derivatives = Code[]
    for name in (:thunk, :deferred_id_codegen, :primal_return_type), method in methods(getglobal(Enzyme.Compiler, name))
        for instance in Base.specializations(method)
            isnothing(instance) || append!(derivatives, Iterators.filter(code -> code.max_world == OPEN_WORLD, code_instances(instance)))
        end
    end
    return derivatives
end

"""Return all Enzyme code that `derivatives` reach through their edges, each with its direct callers."""
function callers_below(derivatives::Vector{Code})::IdDict{Code, Vector{Code}}
    callers = IdDict{Code, Vector{Code}}(derivative => Code[] for derivative in derivatives)
    waiting = copy(derivatives)
    while !isempty(waiting)
        caller = pop!(waiting)
        for edge in caller.edges, source in enzyme_sources(edge, caller.min_world)
            haskey(callers, source) || push!(waiting, source)
            push!(get!(Vector{Code}, callers, source), caller)
        end
    end
    return callers
end

"""Return Enzyme's code that `edge` stands for in a caller compiled in `world`."""
enzyme_sources(edge::Code, ::UInt)::Vector{Code} = is_enzyme_code(edge) ? [edge] : Code[]
enzyme_sources(edge::Core.MethodInstance, world::UInt)::Vector{Code} =
    filter(code -> is_enzyme_code(code) && code.min_world <= world <= code.max_world, code_instances(edge))
enzyme_sources(@nospecialize(_), ::UInt)::Vector{Code} = Code[]

is_enzyme_code(code::Code)::Bool = code.owner isa Enzyme.Compiler.EnzymeCacheToken

"""Return the compiled code of `instance` for every world and compiler."""
function code_instances(instance::Core.MethodInstance)::Vector{Code}
    found = Code[]
    code = isdefined(instance, :cache) ? instance.cache : nothing
    while !isnothing(code)
        push!(found, code)
        code = isdefined(code, :next) ? code.next : nothing
    end
    return found
end

"""Return the name of the function that `derivative` differentiates."""
function differentiated(derivative::Code)::String
    signature = Base.unwrap_unionall(Base.get_ci_mi(derivative).specTypes)
    # `thunk` takes `Type{Const{typeof(f)}}` after a marker, and the other two entry points as their first or second argument.
    for argument in signature.parameters
        annotated = Base.isType(argument) ? argument.parameters[1] : continue
        annotated isa DataType && annotated <: Enzyme.Annotation && return string(nameof(eltype(annotated)))
    end
    return "an unnamed function"
end

end
