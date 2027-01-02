"""
Compile the GPU kernels of a run's items at its start, on one task beside the CPU items. A script counts as one item.
The extension of a device library reports each kernel at its first launch and compiles a kernel without launching it.
The list of each item's kernels stands beside the item durations, so a fresh daemon knows them.
"""
module Kernels

using Base.ScopedValues: ScopedValue
using ..WarmDaemon: read_runner_table, replace_runner_table

public ITEM, COMPILER, compile_ahead, discard_uses!, finish!, has_kernels, load!, note_use!, record!, slow_launches, stop!

"""A kernel as Julia text: the type of its function, the type of its arguments and its compiler options."""
const Kernel = @NamedTuple{callee::String, arguments::String, options::String}

"""The first launch of a kernel by `item`, before it becomes text, and the seconds that the launch waited for the kernel."""
const Use = @NamedTuple{item::String, callee::Type, arguments::Type, options::NamedTuple, seconds::Float64}

"""A first launch that waited this long is reported. Linking a kernel that was compiled ahead takes milliseconds."""
const SLOW_LAUNCH_SECONDS = 1.0

"""The slowest launches that the report names for each item."""
const NAMED_LAUNCHES = 3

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

"""
Passing runs in a row without a launch after which an item's list drops a kernel.
An item that draws its work at random launches some kernels in few of its runs, and a large one takes a minute to compile.
"""
const KEPT_RUNS = 10

"""The passing runs in a row in which an item left a kernel of its list unlaunched, if any."""
const MISSES = Dict{Tuple{String, Kernel}, Int}()

"""Whether a failed precompile removed entries from the saved lists."""
const DIRTY = Ref(false)

"""Protects `LISTED`, `USES`, `UNUSED`, `MISSES` and `DIRTY`."""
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
            kernel = (; callee, arguments, options)
            push!(kernels, kernel)
            misses = get(entry, "misses", nothing)
            misses isa Int && (MISSES[(item, kernel)] = misses)
        end
        LISTED[item] = kernels
    end
    return nothing
end

"""
Note that the current item launches a kernel for the first time, after `seconds` of waiting for it.
A launch outside an item has no list to join.
"""
function note_use!(callee::Type, arguments::Type, options::NamedTuple, seconds::Real)::Nothing
    item = ITEM[]
    isnothing(item) || @lock LOCK push!(USES, (; item, callee, arguments, options, seconds = Float64(seconds)))
    return nothing
end

"""The name of a function or a callable type without its module and parameters, from the text of its type."""
function bare(text::AbstractString)::String
    name = startswith(text, "typeof(") ? chopsuffix(chopprefix(text, "typeof("), ")") : first(split(text, '{'))
    return last(split(name, '.'))
end

"""The kernel of `use` for a reader: its function, then the functions and `Val` sizes among its arguments."""
function label(use::Use)::String
    parts = (match.match for match in eachmatch(r"typeof\([^()]*\)|\bVal\{[^{}]*\}", repr(use.arguments)))
    return "$(bare(repr(use.callee)))($(join((startswith(part, "typeof") ? bare(part) : part for part in parts), ", ")))"
end

"""A line for each item whose first launches waited for kernels that were not compiled ahead. Read it before `record!`."""
function slow_launches()::Vector{String}
    slow = @lock LOCK filter(use -> use.seconds >= SLOW_LAUNCH_SECONDS, USES)
    return map(unique(use.item for use in slow)) do item
        launches = sort!(filter(use -> use.item == item, slow); by = use -> use.seconds, rev = true)
        named = join(("$(label(use)) $(round(use.seconds; digits = 1)) s" for use in first(launches, NAMED_LAUNCHES)), ", ")
        rest = length(launches) > NAMED_LAUNCHES ? ", and $(length(launches) - NAMED_LAUNCHES) more" : ""
        count = length(launches) == 1 ? "1 kernel" : "$(length(launches)) kernels"
        "WARMD-KERNELS \"$item\" waited $(round(sum(use -> use.seconds, launches); digits = 1)) s for $count at first launch: $named$rest"
    end
end

"""Clear launches when the suite cannot record them."""
function discard_uses!()::Nothing
    @lock LOCK empty!(USES)
    return nothing
end

"""The object of a qualified name. Each part before the last one names a module, and the first is a loaded package."""
qualified(name::Symbol, packages::AbstractDict{Symbol, Module})::Module = packages[name]
qualified(name::Expr, packages::AbstractDict{Symbol, Module})::Any =
    getglobal(qualified(first(name.args), packages)::Module, last(name.args).value::Symbol)

"""Put its object in place of each qualified name in `node`."""
rooted(node::Any, ::AbstractDict{Symbol, Module})::Any = node
rooted(node::Expr, packages::AbstractDict{Symbol, Module})::Union{Expr, QuoteNode} =
    node.head === :. ? QuoteNode(qualified(node, packages)) : Expr(node.head, (rooted(each, packages) for each in node.args)...)

"""Whether `node` only names types and literal options: it runs no function but `typeof` and assigns nothing."""
names_data(::Any)::Bool = true
function names_data(node::Expr)::Bool
    # A dot before a tuple is a broadcast call; a qualified name has a quoted symbol there.
    plain = (node.head === :. && first(node.args) isa Union{Symbol, Expr} && last(node.args) isa QuoteNode) ||
            node.head in (:curly, :tuple, :parameters, :braces, :(::), :where, :(<:)) ||
            (Meta.isexpr(node, :call, 2) && first(node.args) === :typeof) || node == :(NamedTuple()) ||
            (node.head === :macrocall && first(node.args) === Symbol("@NamedTuple"))
    parts = node.head === :tuple ? Any[Meta.isexpr(part, :(=)) ? last(part.args) : part for part in node.args] : node.args
    return plain && all(names_data, parts)
end

"""The object that `text` names. It evaluates in `Base` and defines nothing, so the world age stands still."""
function read_part(text::AbstractString)::Any
    packages = @lock Base.require_lock Dict{Symbol, Module}(Symbol(id.name) => package for (id, package) in Base.loaded_modules)
    packages[:Main] = Main
    node = Meta.parse(text)
    names_data(node) || throw(ArgumentError("a kernel's text does more than name types: $text"))
    return Core.eval(Base, rooted(node, packages))
end

"""`part` as text, or `nothing` if the text does not read back, as for a type that a test item defines."""
function written(part::Any)::Union{Nothing, String}
    text = repr(part; context = :module => Core)
    try
        return isequal(read_part(text), part) ? text : nothing
    catch problem
        problem isa InterruptException && rethrow()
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
        println("WARMD-KERNELS dropped $(kernel.callee): $(first(split(sprint(showerror, problem), '\n')))")
        @lock LOCK begin
            foreach(kernels -> filter!(!=(kernel), kernels), values(LISTED))
            filter!(miss -> last(first(miss)) != kernel, MISSES)
            DIRTY[] = true
        end
        return false
    end
end

"""Whether an earlier run of `item` launched a kernel."""
has_kernels(item::AbstractString)::Bool = @lock LOCK !isempty(get(LISTED, item, Kernel[]))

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

"""Count one more passing run of `item` without `kernel`, and return whether its list keeps the kernel."""
function keeps_unused!(item::AbstractString, kernel::Kernel)::Bool
    misses = get(MISSES, (item, kernel), 0) + 1
    misses < KEPT_RUNS && return (MISSES[(item, kernel)] = misses; true)
    delete!(MISSES, (item, kernel))
    return false
end

"""`kernel` of the list of `item` as the saved file holds it."""
function saved(item::AbstractString, kernel::Kernel)::Dict{String, Union{String, Int}}
    entry = Dict{String, Union{String, Int}}(String(key) => part for (key, part) in pairs(kernel))
    haskey(MISSES, (item, kernel)) && (entry["misses"] = MISSES[(item, kernel)])
    return entry
end

"""
Add the kernels that items launched to their lists, and save the lists.
Drop each kernel that was compiled ahead for an item in `passed` and that no item launched in `KEPT_RUNS` such runs in a row.
"""
function record!(passed::AbstractSet{<:AbstractString})::Nothing
    @lock LOCK begin
        changed = DIRTY[] || !isempty(USES)
        for use in USES
            callee, arguments, options = written(use.callee), written(use.arguments), written(use.options)
            (isnothing(callee) || isnothing(arguments) || isnothing(options)) && continue
            kernel = (; callee, arguments, options)
            delete!(UNUSED, kernel)
            delete!(MISSES, (use.item, kernel))
            kernels = get!(Vector{Kernel}, LISTED, use.item)
            kernel in kernels || push!(kernels, kernel)
        end
        empty!(USES)
        for item in passed
            kernels = get(LISTED, item, Kernel[])
            isdisjoint(kernels, UNUSED) && continue
            filter!(kernel -> kernel ∉ UNUSED || keeps_unused!(item, kernel), kernels)
            changed = true
        end
        changed && !isnothing(PATH[]) &&
            replace_runner_table(PATH[], Dict(item => [saved(item, kernel) for kernel in kernels] for (item, kernels) in LISTED if !isempty(kernels)))
        DIRTY[] = false
    end
    return nothing
end

end
