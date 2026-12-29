"""
Compile the GPU kernels of a run's items at its start, on one task beside the CPU items.
The extension of a device library reports each kernel at its first launch and compiles a kernel without launching it.
The list of each item's kernels stands beside the item durations, so a fresh daemon knows them.
"""
module Kernels

using Base.ScopedValues: ScopedValue
using ..WarmDaemon: read_runner_table, replace_runner_table

public ITEM, COMPILER, compile_ahead, discard_uses!, finish!, load!, note_use!, record!, stop!

"""A kernel as Julia text: the type of its function, the type of its arguments and its compiler options."""
const Kernel = @NamedTuple{callee::String, arguments::String, options::String}

"""The first launch of a kernel by `item`, before it becomes text."""
const Use = @NamedTuple{item::String, callee::Type, arguments::Type, options::NamedTuple}

"""The item that the current task runs, or `nothing`."""
const ITEM = ScopedValue{Union{Nothing, String}}(nothing)

"""
Returns `compile(callee, arguments, options)::Bool` for a working device, or `nothing`. A device extension sets it.
`compile` returns whether the process lacked the kernel.
"""
const COMPILER = Ref{Function}(Returns(nothing))

"""The kernels of each item."""
const LISTED = Dict{String, Vector{Kernel}}()

"""Launches that `record!` has not read."""
const USES = Use[]

"""Kernels compiled ahead that no item has launched since."""
const UNUSED = Set{Kernel}()

"""Whether a failed precompile removed entries from the saved lists."""
const DIRTY = Ref(false)

"""Protects `LISTED`, `USES`, `UNUSED` and `DIRTY`."""
const LOCK = ReentrantLock()

"""The file that keeps `LISTED` between daemons. `nothing` keeps it in memory only."""
const PATH = Ref{Union{Nothing, String}}(nothing)

"""Set `PATH` to `path` and read the lists of the items that have none in memory."""
function load!(path::AbstractString)::Nothing
    PATH[] = String(path)
    for (item, entries) in read_runner_table(path)
        entries isa AbstractVector && !haskey(LISTED, item) || continue
        kernels = Kernel[]
        for entry in entries
            entry isa AbstractDict || continue
            callee, arguments, options = get(entry, "callee", nothing), get(entry, "arguments", nothing), get(entry, "options", nothing)
            all(part -> part isa AbstractString, (callee, arguments, options)) || continue
            push!(kernels, (; callee, arguments, options))
        end
        LISTED[item] = kernels
    end
    return nothing
end

"""Note that the current item launches a kernel for the first time. A launch outside an item has no list to join."""
function note_use!(callee::Type, arguments::Type, options::NamedTuple)::Nothing
    item = ITEM[]
    isnothing(item) || @lock LOCK push!(USES, (; item, callee, arguments, options))
    return nothing
end

"""Clear launches when the suite cannot record them."""
function discard_uses!()::Nothing
    @lock LOCK empty!(USES)
    return nothing
end

"""Resolve a bare name in the loaded packages or in Base."""
function read_value(name::Symbol, packages::AbstractDict{Symbol, Module})::Any
    return haskey(packages, name) ? packages[name] : getglobal(Base, name)
end

"""Read a literal value without evaluating code."""
function read_value(literal::Any, ::AbstractDict{Symbol, Module})::Any
    literal isa Union{Number, AbstractString, Char} && return literal
    literal isa QuoteNode && literal.value isa Symbol && return literal.value
    throw(ArgumentError("unsupported kernel literal: $(repr(literal))"))
end

"""Read the named fields of a kernel tuple."""
function read_fields(fields::AbstractVector, separator::Symbol, packages::AbstractDict{Symbol, Module})::NamedTuple
    all(field -> Meta.isexpr(field, separator, 2) && first(field.args) isa Symbol, fields) ||
        throw(ArgumentError("invalid kernel tuple fields"))
    names = Tuple(first(field.args) for field in fields)
    return NamedTuple{names}(Tuple(read_value(last(field.args), packages) for field in fields))
end

"""Read a kernel type or option expression as data."""
function read_value(node::Expr, packages::AbstractDict{Symbol, Module})::Any
    if Meta.isexpr(node, :., 2) && last(node.args) isa QuoteNode && last(node.args).value isa Symbol
        owner = read_value(first(node.args), packages)
        owner isa Module || throw(ArgumentError("a qualified kernel name needs a module"))
        return getglobal(owner, last(node.args).value)
    elseif node.head === :curly && !isempty(node.args)
        return Core.apply_type((read_value(part, packages) for part in node.args)...)
    elseif node.head === :tuple
        any(part -> Meta.isexpr(part, :(=)), node.args) && return read_fields(node.args, :(=), packages)
        return Tuple(read_value(part, packages) for part in node.args)
    elseif Meta.isexpr(node, :call, 2) && first(node.args) === :typeof
        return typeof(read_value(last(node.args), packages))
    elseif Meta.isexpr(node, :call, 1) && first(node.args) === :NamedTuple
        return (;)
    elseif Meta.isexpr(node, :macrocall, 3) && first(node.args) === Symbol("@NamedTuple") && Meta.isexpr(last(node.args), :braces)
        fields = read_fields(last(node.args).args, :(::), packages)
        return NamedTuple{keys(fields), Tuple{values(fields)...}}
    end
    throw(ArgumentError("unsupported kernel expression: $(repr(node))"))
end

"""Resolve kernel metadata without executing it."""
function read_part(text::AbstractString)::Any
    packages = @lock Base.require_lock Dict{Symbol, Module}(Symbol(id.name) => package for (id, package) in Base.loaded_modules)
    packages[:Main] = Main
    return read_value(Meta.parse(text), packages)
end

"""`part` as text, or `nothing` if the text does not read back, as for a type that a test item defines."""
function written(part::Any)::Union{Nothing, String}
    text = repr(part; context = :module => Core)
    try
        return isequal(read_part(text), part) ? text : nothing
    catch problem
        problem isa Union{ArgumentError, UndefVarError, TypeError, Meta.ParseError} || rethrow()
        return nothing
    end
end

"""A task that compiles kernels until `stopping`, and returns how many it compiled."""
struct Ahead
    task::Task
    stopping::Threads.Atomic{Bool}
end

"""
Compile `kernel`, and return whether the process lacked it.
Drop a kernel that no longer reads or compiles from every list. An item that still launches it lists it again.
"""
function compile_listed!(compile::Function, kernel::Kernel)::Bool
    try
        lacked = compile(read_part(kernel.callee), read_part(kernel.arguments), read_part(kernel.options))::Bool
        lacked && @lock LOCK push!(UNUSED, kernel)
        return lacked
    catch problem
        problem isa InterruptException && rethrow()
        @warn "could not compile a listed kernel" kernel exception = (problem, catch_backtrace())
        @lock LOCK begin
            foreach(kernels -> filter!(!=(kernel), kernels), values(LISTED))
            DIRTY[] = true
        end
        return false
    end
end

"""Start to compile the listed kernels of `items`, in their order. Return `nothing` without a device or a kernel."""
function compile_ahead(items::AbstractVector{<:AbstractString})::Union{Nothing, Ahead}
    isempty(items) && return nothing
    kernels = @lock LOCK unique!(Kernel[kernel for item in items for kernel in get(LISTED, item, Kernel[])])
    isempty(kernels) && return nothing
    compile = Base.invokelatest(COMPILER[])::Union{Nothing, Function}
    isnothing(compile) && return nothing
    stopping = Threads.Atomic{Bool}(false)
    world = Base.get_world_counter()
    task = Threads.@spawn count(kernel -> !stopping[] && Base.invoke_in_world(world, compile_listed!, compile, kernel), kernels)
    return Ahead(task, stopping)
end

"""Let the compile in progress be the last one."""
stop!(::Nothing)::Nothing = nothing
function stop!(ahead::Ahead)::Nothing
    ahead.stopping[] = true
    return nothing
end

"""Wait until `ahead` ends, and return the number of kernels that it compiled."""
finish!(::Nothing)::Int = 0
finish!(ahead::Ahead)::Int = fetch(ahead.task)

"""
Add the kernels that items launched to their lists, and save the lists.
Drop each kernel that was compiled ahead for an item in `passed` and that no item launched.
"""
function record!(passed::AbstractSet{<:AbstractString})::Nothing
    @lock LOCK begin
        changed = DIRTY[] || !isempty(USES)
        for use in USES
            callee, arguments, options = written(use.callee), written(use.arguments), written(use.options)
            (isnothing(callee) || isnothing(arguments) || isnothing(options)) && continue
            kernel = (; callee, arguments, options)
            delete!(UNUSED, kernel)
            kernels = get!(Vector{Kernel}, LISTED, use.item)
            kernel in kernels || push!(kernels, kernel)
        end
        empty!(USES)
        for item in passed
            kernels = get(LISTED, item, Kernel[])
            isdisjoint(kernels, UNUSED) && continue
            filter!(!in(UNUSED), kernels)
            changed = true
        end
        changed && !isnothing(PATH[]) &&
            replace_runner_table(PATH[], Dict(item => [Dict(String(key) => part for (key, part) in pairs(kernel)) for kernel in kernels]
                                      for (item, kernels) in LISTED if !isempty(kernels)))
        DIRTY[] = false
    end
    return nothing
end

end
