#=
Test runner for `@testitem` suites. ReTestItems evaluates every @testitem body in a fresh module, so each run recompiles
its closures. This runner keeps one module per item (keyed by item and setup source hashes) and defines the body as the
function `__body__` there once. Later runs call it, so a warm process compiles each body once.
Hoisted into the module: using, import, include calls, struct, abstract and primitive types, macros, modules and methods
that extend a qualified or imported name (such a method cannot read the body's locals). Other methods stay local closures.
Everything else becomes the body of `__body__`; its `const x = ...` is a local `x = ...`.
=#

"""A `@testitem`: its name, file, setup names, tags, skip expression and body."""
struct Item
    name::String
    file::String
    setups::Vector{Symbol}
    tags::Vector{Symbol}
    skip::Any
    body::Expr
end

"""The built module of an item, and the setup modules that its code binds."""
struct BuiltItem
    mod::Module
    setups::Vector{Module}
end

"""Built items by item name and source hash."""
const MODULES = Dict{String, BuiltItem}()
"""A setup module that `Main` binds: its source hash, and the setup modules that it uses."""
struct BuiltSetup
    source_hash::UInt
    uses::Vector{Module}
end

"""Built setups by name."""
const SETUPS = Dict{Symbol, BuiltSetup}()
"""Compile share threshold for shared item seconds in the CPU-use window."""
const COLD_COMPILE_SHARE = 0.1
"""A run is cold only above this many compile seconds: each run compiles milliseconds, a share of short items' seconds."""
const COLD_COMPILE_SECONDS = 0.1

"""The client fails a run after this many silent seconds, times the longest recorded item: a hung item prints nothing."""
const STALL_FACTOR = 3
"""The least stall bound in seconds: a cold item compiles for about 10 min on one thread."""
const STALL_FLOOR_SECONDS = 900
const HOISTED_HEADS = (:using, :import, :struct, :abstract, :primitive, :macro, :module)

"""Check if compilation exceeds both cold thresholds."""
compiled_cold(compile_seconds::Real, item_seconds::Real)::Bool =
    compile_seconds > max(COLD_COMPILE_SHARE * item_seconds, COLD_COMPILE_SECONDS)

"""The function name of method signature `target` (a symbol, or an `Expr` for a qualified name), or `nothing`."""
function signature_name(target::Any)::Any
    Meta.isexpr(target, (:where, :(::))) && return signature_name(target.args[1])
    return Meta.isexpr(target, :call) ? target.args[1] : nothing
end

"""The names `import M: a, b` statements among `statements` bring in; only those can be extended."""
function imported_names(statements::Vector{Any})::Set{Symbol}
    imports = filter(statement -> Meta.isexpr(statement, :import), statements)
    return Set(last(path.args) for statement in imports if Meta.isexpr(statement.args[1], :(:)) for path in statement.args[1].args[2:end])
end

"""Check whether `node` supplies text and a definition to `macro_name`. Julia parses a docstring as `Core.@doc`."""
function is_docstring(node::Expr, macro_name::Union{GlobalRef, Symbol} = GlobalRef(Core, Symbol("@doc")))::Bool
    return Meta.isexpr(node, :macrocall, 4) && first(node.args) == macro_name
end

"""
Whether `statement` must live at module level: a type, an `include`, or a method that extends a qualified or imported name.
An included name defined inside `__body__` would be newer than the body's world age, so the body could not see it.
"""
function hoistable(statement::Any, imported::Set{Symbol})::Bool
    statement isa Expr || return false
    statement.head in HOISTED_HEADS && return true
    Meta.isexpr(statement, :call) && statement.args[1] === :include && return true
    if statement.head in (:function, :(=))
        name = signature_name(statement.args[1])
        return name isa Expr || name in imported
    end
    return is_docstring(statement) && hoistable(last(statement.args), imported)
end

"""The name of a `module ... end` expression: next to last, as Julia 1.14 may put a syntax version first."""
setup_name(module_expression::Expr)::Symbol = module_expression.args[end - 1]

"""The `@testitem`s and `@testsetup` modules (name => module expression) defined in `files`."""
function discover(files::AbstractVector{<:AbstractString})::Tuple{Vector{Item}, Dict{Symbol, Expr}}
    items, setups = Item[], Dict{Symbol, Expr}()
    for file in files, statement in Meta.parseall(read(file, String); filename = file).args
        Meta.isexpr(statement, (:error, :incomplete)) && error("cannot parse $file:\n$(sprint(showerror, first(statement.args)))")
        Meta.isexpr(statement, :macrocall) || continue
        macro_name, arguments = statement.args[1], filter(!Base.Fix2(isa, LineNumberNode), statement.args[2:end])
        if macro_name === Symbol("@testsetup")
            setups[setup_name(arguments[1])] = arguments[1]
        elseif macro_name === Symbol("@testitem")
            keywords = Dict(argument.args[1] => argument.args[2] for argument in arguments[2:(end - 1)])
            unsupported = setdiff(keys(keywords), [:setup, :tags, :skip])
            isempty(unsupported) || error("warmd runner does not support $(join(unsupported, ", ")) on $(arguments[1]) in $file")
            tags = map(tag -> tag isa QuoteNode ? tag.value : error("warmd runner needs literal tags like :alone on $(arguments[1]) in $file"), get(keywords, :tags, Expr(:vect)).args)
            push!(items, Item(arguments[1], file, Symbol.(get(keywords, :setup, Expr(:vect)).args), tags, get(keywords, :skip, false), arguments[end]))
        end
    end
    # Item modules, durations and the order all go by item name.
    files_of = Dict{String, Vector{String}}()
    for item in items
        push!(get!(Vector{String}, files_of, item.name), item.file)
    end
    repeated = [name => files for (name, files) in files_of if length(files) > 1]
    isempty(repeated) || error("two @testitems share a name: " * join(("$(repr(name)) in $(join(unique(files), ", "))" for (name, files) in sort!(repeated; by = first)), "; "))
    return items, setups
end

"""Content hashes of the files each cached build included, by item key or `setup NAME`. Revise tracks none of them."""
const INCLUDES = Dict{String, Dict{String, UInt}}()
"""The files the build under way included, with their content hashes; `nothing` outside a build."""
const RECORDING = Ref{Union{Nothing, Dict{String, UInt}}}(nothing)

"""`Base.include_callbacks` entry: note `path` and its content hash for the build under way."""
function note_include(::Module, path::AbstractString)::Nothing
    isnothing(RECORDING[]) || (RECORDING[][path] = hash(read(path)))
    return nothing
end

"""Run `build` and return the files it included, with their content hashes. An enclosing build gets them too."""
function recorded_includes(build::Function)::Dict{String, UInt}
    outer = RECORDING[]
    RECORDING[] = Dict{String, UInt}()
    try
        build()
        return RECORDING[]
    finally
        isnothing(outer) || merge!(outer, RECORDING[])
        RECORDING[] = outer
    end
end

"""Whether each file of `files` still holds the content it had at the build."""
unchanged(files::Dict{String, UInt})::Bool = all(isfile(path) && hash(read(path)) == digest for (path, digest) in files)

"""Return the first name under `Main` in an import from a module `depth` levels below `Main`."""
function setup_import_root(path::Any, depth::Integer)::Union{Nothing, Symbol}
    path isa Expr && !isempty(path.args) || return nothing
    path.head in (:(:), :as) && return setup_import_root(first(path.args), depth)
    path.head === :. || return nothing
    if first(path.args) === :Main
        root = get(path.args, 2, nothing)
    else
        index = findfirst(!=(:.), path.args)
        index == depth + 2 || return nothing
        root = path.args[index]
    end
    return root isa Symbol ? root : nothing
end

"""Add imports of known setups. Track the scope of relative imports in nested modules."""
function used_setups!(used::AbstractVector{Symbol}, code::Any, names::AbstractSet{Symbol}, depth::Integer)::Nothing
    code isa Expr || return nothing
    code.head in (:quote, :inert) && return nothing
    if code.head in (:using, :import)
        for path in code.args
            if Meta.isexpr(path, :(:)) && Meta.isexpr(first(path.args), :., 1) && only(first(path.args).args) === :Main
                for imported in Iterators.drop(path.args, 1)
                    root = import_root(imported)
                    root in names && push!(used, root)
                end
            else
                root = setup_import_root(path, depth)
                root in names && push!(used, root)
            end
        end
    elseif code.head === :module
        used_setups!(used, last(code.args), names, depth + 1)
    else
        foreach(part -> used_setups!(used, part, names, depth), code.args)
    end
    return nothing
end

"""Return the setups among `names` imported by the setup module `code`."""
function used_setups(code::Expr, names::AbstractSet{Symbol})::Vector{Symbol}
    used = Symbol[]
    used_setups!(used, code, names, 0)
    return unique!(used)
end

"""Return the setup names listed by an item or reached through its setups' imports."""
function reachable_setups(item::Item, setups::AbstractDict{Symbol, <:Expr})::Set{Symbol}
    pending = copy(item.setups)
    reached = Set{Symbol}()
    while !isempty(pending)
        name = pop!(pending)
        name in reached && continue
        push!(reached, name)
        haskey(setups, name) && append!(pending, used_setups(setups[name], keys(setups)))
    end
    return reached
end

"""
The persistent module of setup `name`, evaluated in `Main` again when its source, a file it includes or a setup it uses changed.
"""
function setup_module(name::Symbol, setups::AbstractDict{Symbol, <:Expr}, loading::AbstractVector{Symbol} = Symbol[])::Module
    haskey(setups, name) || error("no @testsetup named $name")
    name in loading && error("cyclic @testsetup dependency: $(join([loading; name], " -> "))")
    push!(loading, name)
    uses = try
        [setup_module(used, setups, loading) for used in used_setups(setups[name], keys(setups)) if used !== name]
    finally
        pop!(loading)
    end
    source_hash, record = hash(setups[name]), "setup $name"
    current = haskey(SETUPS, name) && SETUPS[name].source_hash == source_hash && SETUPS[name].uses == uses && unchanged(INCLUDES[record])
    if !current
        INCLUDES[record] = recorded_includes() do
            Core.eval(Main, setups[name])
            note_run_module!(Base.invokelatest(getfield, Main, name))
        end
        SETUPS[name] = BuiltSetup(source_hash, uses)
    end
    return Base.invokelatest(getfield, Main, name)
end

"""
`expression` with each docstring replaced by the definition it documents, outside quoted code; `@doc x` queries stay. A docstring in an item
adds its module's docs table, a global, when it runs, which moves the world age; the table also keeps old item modules.
"""
function without_docstrings(expression::Any)::Any
    (expression isa Expr && expression.head !== :quote) || return expression
    if is_docstring(expression) || is_docstring(expression, Symbol("@doc"))
        return without_docstrings(last(expression.args))
    end
    return Expr(expression.head, map(without_docstrings, expression.args)...)
end

"""The module of `item` with `__body__` defined, built again when its source, its setups or a file it includes changed."""
function item_module(item::Item, setups::Dict{Symbol, Expr})::Module
    modules = [setup_module(name, setups) for name in item.setups]
    key = string(item.name, ":", hash(item.body))
    # Modules of one name share a hash, so the setups are compared and kept out of the key.
    haskey(MODULES, key) && MODULES[key].setups == modules && unchanged(INCLUDES[key]) && return MODULES[key].mod
    mod = Module(:WarmItem)
    note_run_module!(mod)
    included = recorded_includes(() -> build_item!(mod, item))
    for old in [each for each in keys(MODULES) if startswith(each, item.name * ":")]
        delete!(MODULES, old)
        delete!(INCLUDES, old)
    end
    INCLUDES[key] = included
    MODULES[key] = BuiltItem(mod, modules)
    return mod
end

"""Define in `mod` what `item` needs: `eval`, `include`, its `using`s and hoisted code, then `__body__`."""
function build_item!(mod::Module, item::Item)::Nothing
    # Before Julia 1.14, `Module` lacks the `eval` and `include` that `module ... end` and ReTestItems' item modules define.
    isdefinedglobal(mod, :eval) || Core.eval(mod, :(eval(expression) = Core.eval($mod, expression)))
    isdefinedglobal(mod, :include) || Core.eval(mod, :(include(path::AbstractString) = Base.include($mod, path)))
    Core.eval(mod, :(using Test, $(Symbol(SETTINGS[].package_name))))
    for setup in item.setups
        Core.eval(mod, Expr(:using, Expr(:., :Main, setup)))
    end
    body, imported, line = Any[], imported_names(item.body.args), LineNumberNode(1, Symbol(item.file))
    for statement in item.body.args
        statement isa LineNumberNode && (line = statement)
        # Hoisted code (modules, imports, method extensions) runs here at build time, so it keeps its docstrings.
        if hoistable(statement, imported)
            Core.eval(mod, Expr(:toplevel, line, statement))  # with its line, so that the stack names the item's file
        elseif Meta.isexpr(statement, :const)
            push!(body, without_docstrings(statement.args[1]))
        else
            push!(body, without_docstrings(statement))
        end
    end
    # Without `quote`, which would give the function this file: the stack names the item's file.
    Core.eval(mod, Expr(:function, :(__body__()::Nothing), Expr(:block, body..., :(return nothing))))
    return nothing
end

"""Drop every cached setup and item module, so the next run builds them against the current code."""
function forget_setups!()::Nothing
    empty!(SETUPS)
    empty!(MODULES)
    empty!(INCLUDES)
    return nothing
end

"""Where `skip` expressions run. One module for every item: each new module binding raises the world age, which makes AD recompile its rules."""
const SKIP_MODULE = Ref{Union{Nothing, Module}}(nothing)

"""Make `SKIP_MODULE` for the tree's package; `load!` calls it once the package can load."""
function make_skip_module!()::Nothing
    SKIP_MODULE[] = Module(:WarmSkip)
    Core.eval(SKIP_MODULE[], :(using Test, $(Symbol(SETTINGS[].package_name))))
    return nothing
end

"""Return the absolute package name in an import path, or `nothing` for a relative path."""
function import_root(path::Any)::Union{Nothing, Symbol}
    path isa Symbol && return path === :. ? nothing : path
    path isa Expr && !isempty(path.args) || return nothing
    if path.head in (:(:), :as)
        return import_root(first(path.args))
    end
    path.head === :. || return nothing
    root = first(path.args)
    return root isa Symbol && root !== :. ? root : nothing
end

"""Check for GPU package imports in the item and its setups."""
function needs_gpu(item::Item, setups::AbstractDict{Symbol, <:Expr}, gpu_packages::AbstractSet{Symbol})::Bool
    isempty(gpu_packages) && return false
    function loads(node::Any)::Bool
        node isa Expr || return false
        if node.head in (:using, :import)
            return any(path -> import_root(path) in gpu_packages, node.args)
        end
        return any(loads, node.args)
    end
    return loads(item.body) || any(name -> loads(get(setups, name, nothing)), reachable_setups(item, setups))
end

"""Symbols whose items run alone: they read process-wide allocation or time counters, or change process-wide state."""
const ALONE_SYMBOLS = Set(Symbol.(["@allocated", "@allocations", "@elapsed", "@timed", "@time", "@timev", "set_num_threads", "redirect_stdout", "redirect_stderr", "cd", "ENV", "withenv", "Profile", "@profile"]))

"""Recognize plain or Base-qualified lookups of a literal environment key."""
function environment_lookup(node::Expr)::Bool
    node.head === :call && length(node.args) in (3, 4) && node.args[2] === :ENV && node.args[3] isa String || return false
    name = length(node.args) == 3 ? :haskey : :get
    callee = first(node.args)
    return callee === name || (Meta.isexpr(callee, :., 2) && first(callee.args) === :Base && last(callee.args) === QuoteNode(name))
end

"""Check whether a binding declaration contains an environment lookup name."""
function names_environment_lookup(node::Any)::Bool
    node isa Symbol && return node in (:Base, :get, :haskey, :getindex)
    node isa QuoteNode && return names_environment_lookup(node.value)
    node isa Expr && !isempty(node.args) || return false
    node.head in (:(=), :kw, :(::)) && return names_environment_lookup(first(node.args))
    return any(names_environment_lookup, node.args)
end

"""Check for visible bindings or methods that can change the meaning of an environment read."""
function may_shadow_environment_read(node::Any)::Bool
    node isa Expr && !isempty(node.args) || return false
    if node.head in (:using, :import, :local, :global, :const, :abstract, :primitive)
        names_environment_lookup(node) && return true
    elseif node.head in (:(=), :function, :(->))
        names_environment_lookup(first(node.args)) && return true
    elseif node.head === :module
        names_environment_lookup(setup_name(node)) && return true
    elseif node.head === :struct
        any(names_environment_lookup, @view node.args[1:(end - 1)]) && return true
    elseif node.head === :try && length(node.args) >= 2
        names_environment_lookup(node.args[2]) && return true
    end
    return any(may_shadow_environment_read, node.args)
end

"""
Find a serial-only symbol. Ignore the environment operand of a recognized read when allowed.
A macro can rewrite a read, so allow none inside a macro call other than a docstring.
"""
function uses_alone_symbol(node::Any, allow_reads::Bool, saw_read::Ref{Bool})::Bool
    node isa Symbol && return node in ALONE_SYMBOLS
    node isa QuoteNode && return uses_alone_symbol(node.value, false, saw_read)
    node isa Expr && !isempty(node.args) || return false
    allow_reads &= node.head ∉ (:macrocall, :quote, :inert) || is_docstring(node)
    first_child = firstindex(node.args)
    if allow_reads
        if Meta.isexpr(node, :ref, 2) && first(node.args) === :ENV && last(node.args) isa String
            saw_read[] = true
            first_child += 1
        elseif environment_lookup(node)
            saw_read[] = true
            first_child += 2
        elseif endswith(String(node.head), "=")
            uses_alone_symbol(first(node.args), false, saw_read) && return true
            first_child += 1
        end
    end
    return any(child -> uses_alone_symbol(child, allow_reads, saw_read), @view node.args[first_child:end])
end

"""Check for a serial-only tag or operation in the item and its setups."""
function runs_alone(item::Item, setups::AbstractDict{Symbol, <:Expr})::Bool
    :alone in item.tags && return true
    code = Iterators.flatten(((item.body,), (get(setups, name, nothing) for name in reachable_setups(item, setups))))
    saw_read = Ref(false)
    any(node -> uses_alone_symbol(node, true, saw_read), code) && return true
    return saw_read[] && any(may_shadow_environment_read, code)
end

"""An item with its fresh testset, its body (`nothing` when the item skips or its build failed) and whether it skips."""
const Prepared = @NamedTuple{item::Item, testset::DefaultTestSet, body::Union{Nothing, Function}, skipped::Bool}

"""Record `problem`, thrown by `item` outside a `@test`, in `testset`."""
function record_error!(testset::DefaultTestSet, item::Item, problem::Exception)::Nothing
    problem isa InterruptException && rethrow()
    Test.record(testset, Test.Error(:nontest_error, Test.Expr(:tuple), problem, Base.current_exceptions(), LineNumberNode(1, Symbol(item.file))))
    return nothing
end

"""Evaluate `item`'s skip expression and build its persistent module; a build error goes into its testset."""
function prepare(item::Item, setups::Dict{Symbol, Expr})::Prepared
    testset, body, skipped = DefaultTestSet(item.name), nothing, false
    try
        skipped = Core.eval(SKIP_MODULE[], item.skip)::Bool
        skipped || (body = Base.invokelatest(getfield, item_module(item, setups), :__body__))
    catch problem
        record_error!(testset, item, problem)
    end
    return (; item, testset, body, skipped)
end

"""Run `prepared`'s body into its testset, the task RNG seeded by the item's name; returns the testset."""
function run_item(prepared::Prepared)::DefaultTestSet
    isnothing(prepared.body) && return prepared.testset
    Test.@with_testset prepared.testset begin
        try
            Random.seed!(hash(prepared.item.name))  # the same stream whatever ran before or beside the item
            Base.invokelatest(prepared.body)
        catch problem
            record_error!(prepared.testset, prepared.item, problem)
        end
    end
    return prepared.testset
end

"""Whether every test of `testset` passed or is marked broken."""
function all_passed(testset::DefaultTestSet)::Bool
    counts = Test.get_test_counts(testset)
    return counts.fails + counts.errors + counts.cumulative_fails + counts.cumulative_errors == 0
end

"""Keep the suite's testsets, the outcome of each item, progress counts, and measured seconds. Protect updates with `lock`."""
struct Progress
    results::DefaultTestSet
    outcomes::Union{Nothing, Vector{Skips.Outcome}}
    finished::Base.RefValue{Int}
    total::Int
    seconds::Base.RefValue{Float64}
    lock::ReentrantLock
end

const ItemTiming = @NamedTuple{started::Float64, stopped::Float64}

"""
Write the DONE record and its newline together so other items cannot split the record.
Use `clock` for the item's completion time in `HH:MM:SS` format.
"""
function write_done(output::IO, finished::Integer, total::Integer, name::AbstractString;
                    clock::AbstractString, seconds::Real)::Nothing
    write(output, "$clock DONE ($finished/$total) $(round(seconds; digits = 1)) secs $name\n")
    return nothing
end

"""Run `prepared`. Record its duration and testset. Print its line and return its timing."""
function run_recorded!(progress::Progress, prepared::Prepared)::ItemTiming
    started = time()
    testset = Base.ScopedValues.with(() -> run_item(prepared), Kernels.ITEM => prepared.item.name)
    stopped = time()
    seconds = stopped - started
    clock = clock_text(stopped)
    Base.@lock progress.lock begin
        if !isnothing(prepared.body)
            TestOrder.record!(prepared.item.name, seconds)
            progress.seconds[] += seconds
        end
        if !isnothing(progress.outcomes) && !prepared.skipped
            push!(progress.outcomes, (; prepared.item.name, prepared.body, seconds, passed = all_passed(testset)))
        end
        Test.record(progress.results, testset)
        progress.finished[] += 1
        write_done(stdout, progress.finished[], progress.total, prepared.item.name; clock, seconds)
    end
    return (; started, stopped)
end

const SharedEnd = @NamedTuple{wall::Float64, cpu::Float64, compile_ns::UInt64}

"""Read the wall, process CPU, and compile counters at the end of the CPU-use window."""
shared_end_counters()::SharedEnd = (; wall = time(), cpu = process_cpu_seconds(), compile_ns = Base.cumulative_compile_time_ns()[1])

"""Return the seconds of `timing` before `cutoff`."""
seconds_before(timing::ItemTiming, cutoff::Real)::Float64 = max(0, min(timing.stopped, cutoff) - timing.started)

"""
Return `outcomes` without the body of each item that reaches a setup that it does not list.
The map reads an item's setups from its list, so such an item stays out of the map and always runs.
"""
function mappable(outcomes::Union{Nothing, AbstractVector{Skips.Outcome}}, items::AbstractVector{Item}, setups::AbstractDict{Symbol, <:Expr})::Union{Nothing, Vector{Skips.Outcome}}
    isnothing(outcomes) && return nothing
    unlisted = Set(item.name for item in items if !issubset(reachable_setups(item, setups), item.setups))
    return [outcome.name in unlisted ? merge(outcome, (; body = nothing)) : outcome for outcome in outcomes]
end

"""
Run an item only if admissions are still open when its task starts.
Close admissions when the item throws.
"""
function run_claimed!(progress::Progress, each::Prepared, stopping::Threads.Atomic{Bool})::Union{Nothing, ItemTiming}
    stopping[] && return nothing
    try
        return run_recorded!(progress, each)
    catch
        stopping[] = true
        rethrow()
    end
end

"""Run a shared item. Read the CPU-use counters before its task wakes the worker if this is the last item."""
function run_shared_item!(progress::Progress, each::Prepared, stopping::Threads.Atomic{Bool},
                          left::Threads.Atomic{Int}, ended::Ref{SharedEnd})::Union{Nothing, ItemTiming}
    timing = run_claimed!(progress, each, stopping)
    if !isnothing(timing) && Threads.atomic_sub!(left, 1) == 1
        ended[] = shared_end_counters()
    end
    return timing
end

"""Start a task for a runnable item. Record skipped items and preparation failures on the worker."""
function start_shared_item!(progress::Progress, each::Prepared, stopping::Threads.Atomic{Bool},
                            left::Threads.Atomic{Int}, ended::Ref{SharedEnd})::Union{Task, Nothing, ItemTiming}
    isnothing(each.body) && return run_shared_item!(progress, each, stopping, left, ended)
    return Threads.@spawn run_shared_item!(progress, each, stopping, left, ended)
end

"""The files with an item that ended in this process. The code that their items share is compiled."""
const COMPILED_FILES = Set{String}()

"""
The shared items that wait for a worker, in priority order.
`compiling` holds each file whose first item in this process runs now. Protect all fields and `COMPILED_FILES` with `lock`.
"""
struct ItemQueue
    waiting::Vector{Prepared}
    compiling::Set{String}
    lock::ReentrantLock
end
ItemQueue(items::AbstractVector{Prepared})::ItemQueue = ItemQueue(copy(items), Set{String}(), ReentrantLock())

"""
Take the first waiting item whose file is not in `compiling`, or the first waiting item if each file is.
Items of one file need the same functions. While one item compiles them, the others would hold their threads and wait.
Return `nothing` if no item waits.
"""
function take_item!(queue::ItemQueue)::Union{Nothing, Prepared}
    return @lock queue.lock begin
        isempty(queue.waiting) && return nothing
        place = findfirst(each -> each.item.file ∉ queue.compiling, queue.waiting)
        each = popat!(queue.waiting, something(place, firstindex(queue.waiting)))
        # An item without a body runs nothing, so it compiles nothing for the others.
        isnothing(each.body) || each.item.file in COMPILED_FILES || push!(queue.compiling, each.item.file)
        each
    end
end

"""Note that `each` ended, so that the other items of its file can run side by side."""
function release_file!(queue::ItemQueue, each::Prepared)::Nothing
    isnothing(each.body) && return nothing
    @lock queue.lock begin
        push!(COMPILED_FILES, each.item.file)
        delete!(queue.compiling, each.item.file)
    end
    return nothing
end

"""
Start one worker per available thread and take shared items in the order of `take_item!`.
Use one worker for a nonempty GPU lane, then let it take shared CPU items.
Stop assigning work after an interrupt or worker failure.
Return counters and item seconds through the end of the shared CPU items.
"""
function run_together!(progress::Progress, lane::AbstractVector{Prepared}, shared::AbstractVector{Prepared})::@NamedTuple{ended::SharedEnd, item_seconds::Float64}
    queue = ItemQueue(shared)
    stopping = Threads.Atomic{Bool}(false)
    left, ended = Threads.Atomic{Int}(length(shared)), Ref(shared_end_counters())
    lane_timings = ItemTiming[]
    """Run the GPU lane in one task to preserve the order of work on its task-local GPU stream."""
    function run_lane()::Nothing
        for each in lane
            timing = run_claimed!(progress, each, stopping)
            isnothing(timing) && break
            push!(lane_timings, timing)
        end
        return nothing
    end
    """
    Run shared items until none is left or a worker stops the run.
    Give each CPU item its own task to keep `@async` inside one item from pinning later items.
    """
    function take_shared()::Float64
        seconds = 0.0
        while !stopping[]
            each = take_item!(queue)
            (isnothing(each) || stopping[]) && break
            started = start_shared_item!(progress, each, stopping, left, ended)
            timing = started isa Task ? fetch(started)::Union{Nothing, ItemTiming} : started
            release_file!(queue, each)
            isnothing(timing) && break
            seconds += timing.stopped - timing.started
        end
        return seconds
    end
    # A GPU item can pin the lane's task to its thread, so another task takes the shared items after the lane.
    lane_worker = isempty(lane) ? Task[] : [Threads.@spawn (wait(Threads.@spawn run_lane()); take_shared())]
    workers = [lane_worker; [Threads.@spawn(take_shared()) for _ in 1:min(Threads.nthreads() - length(lane_worker), length(shared))]]
    try
        foreach(wait, workers)
    catch
        stopping[] = true
        for worker in workers
            try
                wait(worker)
            catch problem
                problem isa TaskFailedException || rethrow()
            end
        end
        rethrow()
    end
    cutoff = ended[].wall
    item_seconds = sum(fetch, workers; init = 0.0) + sum(timing -> seconds_before(timing, cutoff), lane_timings; init = 0.0)
    return (; ended = ended[], item_seconds)
end

"""
Run an `:alone` item in its own task, and wait for that task.
`@async` pins the task that calls it to its thread. A pinned task never resumes while an item keeps that thread busy.
Send an interrupt of the caller on to the item, and let the item end first.
"""
function run_alone_item!(progress::Progress, each::Prepared)::ItemTiming
    item = Threads.@spawn run_recorded!(progress, each)
    try
        return fetch(item)
    catch problem
        problem isa InterruptException || rethrow()
        try
            # The scheduler takes an exception for a waiting task only.
            while !interrupt_job!(item)
                sleep(0.01)
            end
        finally
            wait(item; throw = false)
        end
        rethrow()
    end
end

"""
Start one task per body of `items` that compiles it on a default thread.
A waiting task of normal priority usually goes first; a compile that has started keeps its thread.
A task that starts after `stopping` is set compiles nothing.
"""
function compile_bodies(items::AbstractVector{Prepared}, stopping::Threads.Atomic{Bool})::Vector{Task}
    return map(filter(each -> !isnothing(each.body), items)) do each
        task = Task(() -> (stopping[] || precompile(each.body, ()); nothing))
        task.sticky = false
        # A plain `Task` takes its caller's pool, and an interactive caller's pool has one thread.
        Threads._spawn_set_thrpool(task, :default)
        task.priority = 1  # the scheduler takes the lowest number first
        return schedule(task)
    end
end

"""A suite's `start_profile` that profiles nothing."""
no_profile()::Returns = Returns(())

"""Whether the job reserved CPUs without a GPU through HyperQueue."""
job_without_gpu()::Bool = haskey(ENV, "HQ_JOB_ID") && !haskey(ENV, "HQ_RESOURCE_REQUEST_gpus")

"""Select all test items, only CPU items, or only GPU items."""
@enum ItemSelection AllItems CpuItems GpuItems

"""
Build all items in `files` before they run to hold the world age steady during concurrent execution.
Run shared CPU items in order of longest previous duration first.
Run shared GPU items in a serial lane on one thread when `gpu_lane` is true.
Run alone items in series after the shared items, with CPU items first.
Use `selection` to run all items, CPU items, or GPU items.
Use `chosen` to skip covered items with no selection reason.
Fail when all selected items skip and report their skip reasons.
Print the suite summary.
Return its pass status, CPU use and warmth.
Return each item's outcome when `collect_outcomes` is true and the shared items held the world age.
Measure CPU use and warmth through the end of the shared CPU items.
Return `nothing` for CPU use when no shared CPU item ran.
Call `start_profile` before the shared items start.
Call its returned function after the shared items end to stop profiling and get the report lines.
Compile the listed kernels of the GPU items on one task from the start of the shared items.
Compile the bodies of the `:alone` items beside the shared items.
Run the `:alone` items after profiling and those tasks stop.
Mark a measured run cold when compile time exceeds both `COLD_COMPILE_SECONDS` and `COLD_COMPILE_SHARE` of measured item time.
"""
function run_suite(files::AbstractVector{<:AbstractString}; setup_files::AbstractVector{<:AbstractString},
                   gpu_packages::AbstractVector{<:AbstractString}, selection::ItemSelection, chosen::Union{Nothing, Skips.Selection},
                   start_profile::StartProfile, collect_outcomes::Bool = false,
                   gpu_lane::Bool = true)::NamedTuple where {StartProfile}
    # Measure from discovery on: the serial build counts against the CPU-use gate.
    Base.cumulative_compile_timing(true)
    compile_start, wall_start, cpu_start = Base.cumulative_compile_time_ns()[1], time(), process_cpu_seconds()
    found, _ = discover(files)
    outcomes = collect_outcomes ? Skips.Outcome[] : nothing
    isempty(found) && selection !== GpuItems && error("no @testitem in $(join(files, ", "))")
    _, setups = discover(union(setup_files, files))
    gpu_names = gpu_lane || selection !== AllItems ? Set(Symbol.(gpu_packages)) : Set{Symbol}()
    gpu_required = Set(item.name for item in found if needs_gpu(item, setups, gpu_names))
    items = selection === AllItems ? found : filter(item -> (item.name in gpu_required) == (selection === GpuItems), found)
    if isempty(items)
        selection === GpuItems || error("every @testitem in $(join(files, ", ")) loads a GPU package, and this run leaves GPU items out")
        println("WARMD-SUITE FAILED: no @testitem in $(join(files, ", ")) loads a GPU package")
        return (; passed = false, cpu_use = nothing, warm = false, outcomes, skipped_by_map = false)
    end
    skipped_by_map = false
    if !isnothing(chosen)
        total = length(items)
        skipped = skippable_items(chosen)
        items = filter(item -> item.name ∉ skipped, items)
        skipped_by_map = length(items) < total
        println("WARMD-SKIPS $(total - length(items)) of $total items skipped: no change since the box's map reaches them; `warmd test --all` runs them")
        isempty(items) && return (; passed = true, cpu_use = nothing, warm = false, outcomes, skipped_by_map)
    end
    TestOrder.longest_first!(items, item -> item.name)
    prepared = [cd(() -> prepare(item, setups), ".") for item in items]
    reasons = ["skip = $(each.item.skip)" for each in prepared if each.skipped]
    known = [TestOrder.observed(each.item.name) for each in prepared if !isnothing(each.body)]
    # The client reads this line and fails the run after that many seconds without output (`bin/warmd` `stream`).
    if !isempty(known) && all(!isnothing, known)
        println("WARMD-STALL-BOUND $(round(Int, max(STALL_FLOOR_SECONDS, STALL_FACTOR * maximum(known))))")
    end
    foreach(reason -> println("WARMD-SKIP $(count(==(reason), reasons)) of $(length(items)) items: $reason"), unique(reasons))
    isolated = Set{String}(each.item.name for each in prepared if runs_alone(each.item, setups))
    """Use the GPU lane only for scheduling. Item selection has already finished."""
    on_gpu(item::Item)::Bool = gpu_lane && item.name in gpu_required
    """Find the items for one lane with the requested isolation."""
    kind(gpu::Bool, alone::Bool)::Vector{Prepared} =
        filter(each -> on_gpu(each.item) == gpu && (each.item.name in isolated) == alone, prepared)
    progress = Progress(DefaultTestSet(SETTINGS[].package_name), outcomes, Ref(0), length(items), Ref(0.0), ReentrantLock())
    world = Base.get_world_counter()
    shared = kind(false, false)
    gpu_shared, gpu_alone = kind(true, false), kind(true, true)
    alone = [kind(false, true); gpu_alone]
    ahead = Kernels.compile_ahead(String[each.item.name for each in [gpu_shared; gpu_alone] if !isnothing(each.body)])
    stop_bodies = Threads.Atomic{Bool}(false)
    bodies = Task[]
    local window, world_held
    profile_lines = String[]
    try
        finish_profile = start_profile()
        try
            append!(bodies, compile_bodies(alone, stop_bodies))
            window = run_together!(progress, gpu_shared, shared)
            world_held = Base.get_world_counter() == world  # `:alone` items may define methods
        finally
            append!(profile_lines, finish_profile())
        end
        # The `:alone` items read process-wide counters, so no compile may run beside them.
        isempty(gpu_alone) && Kernels.stop!(ahead)
        built = Kernels.finish!(ahead)
        ahead = nothing
        # An item whose body does not compile reports the error itself when it runs.
        foreach(body -> wait(body; throw = false), bodies)
        built > 0 && println("WARMD-KERNELS compiled $built GPU kernels ahead of their items")
        foreach(each -> cd(() -> run_alone_item!(progress, each), "."), alone)
        passed = Set{String}(each.item.name for each in prepared if !isnothing(each.body) && all_passed(each.testset))
        Base.invokelatest(Kernels.record!, passed)
    finally
        try
            stop_bodies[] = true
            Kernels.stop!(ahead)
            foreach(body -> wait(body; throw = false), bodies)
            Kernels.finish!(ahead)
        finally
            Kernels.discard_uses!()
            TestOrder.save()
        end
    end
    shared_compile_seconds = (window.ended.compile_ns - compile_start) / 1.0e9
    # The CPU-use gate ends with the last shared item; a lane that runs on keeps one thread busy while the device works.
    cpu_wall, cpu_seconds = window.ended.wall - wall_start, window.ended.cpu - cpu_start
    measured_cpu = cpu_wall > 0 && window.item_seconds > 0 && any(each -> !isnothing(each.body), shared)
    cpu_use = measured_cpu ? cpu_seconds / (cpu_wall * Threads.nthreads()) : nothing
    wall = time() - wall_start
    try
        Test.finish(progress.results)  # prints the summary at depth 0 and throws on a failure
    catch problem
        problem isa TestSetException || rethrow()
    end
    # Counted: inside a caller's `@testset`, `Test.finish` gives the failures to that testset and returns.
    passed = all_passed(progress.results)
    world_held || println("WARMD-WORLD FAILED: an item moved the world age while items ran beside it; give it `tags = [:alone]`")
    passed &= world_held
    # A run of only skipped items tests nothing; it passed silently when GPU items ran without their variable.
    ran_none = length(reasons) == length(items)
    ran_none && println("WARMD-SUITE FAILED: every selected item skipped, so the run tested nothing")
    passed &= !ran_none
    compile_seconds = (Base.cumulative_compile_time_ns()[1] - compile_start) / 1.0e9
    item_seconds = progress.seconds[]
    # Warmth qualifies `cpu_use`, so it covers the same items: an `:alone` item may idle on purpose.
    shared_seconds = window.item_seconds
    warm = measured_cpu && !compiled_cold(shared_compile_seconds, shared_seconds)
    gpu = count(each -> on_gpu(each.item), prepared)
    println("WARMD-SUITE wall $(round(wall; digits = 1)) s, item-s $(round(item_seconds; digits = 1)), compile $(round(compile_seconds; digits = 1)) s, $(length(alone)) of $(length(items)) items alone, $gpu on the GPU")
    if isnothing(cpu_use)
        println("WARMD-CPU use unavailable: no shared CPU items ran")
    else
        println("WARMD-CPU use $(round(cpu_use; digits = 3)): $(round(cpu_seconds; digits = 1)) cpu-s over $(round(cpu_wall; digits = 1)) s on $(Threads.nthreads()) threads, $(warm ? "warm" : "cold") run: compile $(round(100 * shared_compile_seconds / shared_seconds; digits = 1))% of shared item-s ($(round(shared_seconds; digits = 1)) s; cold above $(round(Int, 100 * COLD_COMPILE_SHARE))% and $COLD_COMPILE_SECONDS compile-s)")
    end
    foreach(line -> println("WARMD-USE ", line), profile_lines)
    println("WARMD-MEM daemon peak RSS $(round(Sys.maxrss() / 2^30; digits = 1)) GiB")
    return (; passed, cpu_use, warm, outcomes = world_held ? mappable(progress.outcomes, items, setups) : nothing, skipped_by_map)
end

"""Return sorted, absolute test and setup candidate paths under `suite.dir`."""
function suite_files(suite::ItemSuite)::NamedTuple
    setup_files = String[]
    for (root, _, names) in walkdir(suite.dir), name in names
        any(suffix -> endswith(name, suffix), [suite.test_suffixes; suite.setup_suffixes]) && push!(setup_files, joinpath(root, name))
    end
    sort!(setup_files)
    test_files = filter(file -> any(suffix -> endswith(file, suffix), suite.test_suffixes), setup_files)
    return (; test_files, setup_files)
end

"""The `warmd test` option for GPU items."""
const GPU_ONLY = "--gpu-only"

"""The `warmd test` option that skips no item."""
const EVERY_ITEM = "--all"

"""The `warmd test` option that runs the whole suite and writes its map into the folder that follows."""
const WRITE_MAP = "--write-map"

"""The arguments of `warmd test`. `map_folder` is the folder that gets the map, or `nothing`."""
struct TestRequest
    names::Vector{String}
    gpu_only::Bool
    every_item::Bool
    map_folder::Union{Nothing, String}
end

"""Read the arguments of `warmd test`; return the usage problem as text."""
function test_request(args::AbstractVector{<:AbstractString})::Union{TestRequest, String}
    names, gpu_only, every_item, map_folder = String[], false, false, nothing
    remaining = Iterators.Stateful(args)
    for argument in remaining
        if argument == GPU_ONLY
            gpu_only = true
        elseif argument == EVERY_ITEM
            every_item = true
        elseif argument == WRITE_MAP
            isnothing(map_folder) || return "$WRITE_MAP takes one folder"
            isempty(remaining) && return "$WRITE_MAP needs a folder"
            folder = popfirst!(remaining)
            (isempty(folder) || startswith(folder, "--")) && return "$WRITE_MAP needs a folder"
            map_folder = String(folder)
        else
            startswith(argument, "--") && return "unknown option $argument"
            push!(names, argument)
        end
    end
    !isnothing(map_folder) && (gpu_only || !isempty(names)) && return "$WRITE_MAP runs the whole suite, so it takes neither $GPU_ONLY nor files"
    return TestRequest(names, gpu_only, every_item, map_folder)
end

"""The files that `Skips` works on in this daemon; `serve` sets them, and a run outside a daemon skips no item."""
const SKIP_STORE = Ref{Union{Nothing, Skips.Store}}(nothing)

"""Select items against the box's map and print the rules."""
function chosen_items()::Union{Nothing, Skips.Selection}
    chosen = Skips.select(SKIP_STORE[])
    if isnothing(chosen)
        println("WARMD-SKIPS none: this box has no map for this Julia build on its platform with this runner")
        return nothing
    end
    print_selection_rules(chosen)
    return chosen
end

"""Print the most frequent reasons for keeping items."""
function print_selection_rules(chosen::Skips.Selection)::Nothing
    counts = Dict{String, Int}()
    for (_, rule) in chosen.reasons
        counts[rule] = get(counts, rule, 0) + 1
    end
    rules = sort!(collect(keys(counts)); by = rule -> (-counts[rule], rule))
    for rule in Iterators.take(rules, 8)
        println("WARMD-SKIPS keeps $(counts[rule]): $rule")
    end
    length(rules) > 8 && println("WARMD-SKIPS keeps more by $(length(rules) - 8) other rules")
    return nothing
end

"""Skip only covered items with no selection reason."""
skippable_items(chosen::Skips.Selection)::Set{String} = setdiff(chosen.covered, first.(chosen.reasons))

"""
Write the map of the whole run `finished`, which started at the world age `world`, into `folder`.
Then name each failed item that the box's present map would have skipped.
"""
function record_map(folder::AbstractString, paths::Skips.Paths, finished::NamedTuple, previous::Union{Nothing, Skips.Selection}, commit::AbstractString, world::UInt)::Nothing
    setups = Module[Base.invokelatest(getglobal, Main, name) for name in keys(SETUPS)]
    package = Base.loaded_modules[Base.PkgId(Base.UUID(TOML.parsefile(joinpath(SETTINGS[].package, "Project.toml"))["uuid"]), SETTINGS[].package_name)]
    seconds = @elapsed Skips.write_map(SKIP_STORE[], folder, paths, package, setups, finished.outcomes, commit, world)
    println("WARMD-SKIPS wrote the map of $(count(outcome -> outcome.passed && !isnothing(outcome.body), finished.outcomes)) passed items in $(round(seconds; digits = 1)) s")
    isnothing(previous) && return nothing
    skipped = skippable_items(previous)
    missed = [outcome.name for outcome in finished.outcomes if !outcome.passed && outcome.name in skipped]
    foreach(name -> println("WARMD-SKIPS MISSED: $name failed, and a run without $EVERY_ITEM would have skipped it"), missed)
    println("WARMD-SKIPS a run without $EVERY_ITEM would have skipped $(count(outcome -> outcome.name in skipped, finished.outcomes)) of $(length(finished.outcomes)) items, $(length(missed)) of them failed")
    return nothing
end

"""
Read the named test files relative to the tree root.
Use the whole suite when `args` names no files.
Apply the map's selection when the options and settings enable it.
With `GPU_ONLY`, run the GPU items once.
Rerun CPU items after a cold measurement of a full suite with a `cpu_use_floor`.
Warn when the warm measurement falls below the floor or both measurements are cold.
Return a failed exit code when either run fails.
"""
function run_tests(suite::ItemSuite, args::AbstractVector{<:AbstractString}, ::Module)::Int
    request = test_request(args)
    if request isa String
        println(stderr, "warmd: ", request)
        return 64
    end
    map_folder = isnothing(request.map_folder) ? nothing : abspath(request.map_folder)
    skipping = !isnothing(suite.skip_paths) && !isnothing(SKIP_STORE[])
    if !isnothing(map_folder) && !skipping
        println(stderr, "warmd: $WRITE_MAP needs test.skip_sources in warmd.toml, and a daemon")
        return 64
    end
    gpu_lane = request.gpu_only || !job_without_gpu()
    (; test_files, setup_files) = suite_files(suite)
    files = isempty(request.names) ? test_files : normpath.(joinpath.(SETTINGS[].tree, request.names))
    add_run_files!([setup_files; files])
    covered_files = isempty(request.names) || issubset(files, test_files)
    chosen = skipping && !request.every_item && isnothing(map_folder) && covered_files ? chosen_items() : nothing
    profile = if Usage.sampling_chosen()
        own = Usage.sources(SETTINGS[].tree, Base.active_project(), nothing)
        state = dirname(something(Usage.REPORT_PATH[], joinpath(tempdir(), "usage")))
        directory = Usage.profile_directory(state)
        selection -> () -> Usage.start_suite_profile(own, directory, string(selection))
    else
        Returns(no_profile)
    end
    """Run the selected items. Measure all items again when they share the CPU lane."""
    function run_once(selection::ItemSelection)::NamedTuple
        selected = gpu_lane ? selection : AllItems
        return run_suite(files; setup_files, SETTINGS[].gpu_packages, selection = selected, chosen, start_profile = profile(selection),
                         collect_outcomes = !isnothing(map_folder), gpu_lane)
    end
    request.gpu_only && return run_once(GpuItems).passed ? 0 : 1
    if !isnothing(map_folder)
        previous = request.every_item ? nothing : chosen_items()
        commit = Skips.snapshot!(SKIP_STORE[])
        world = Base.get_world_counter()
        finished = run_once(AllItems)
        if isnothing(finished.outcomes)
            println("WARMD-SKIPS no map written: a shared item moved the world age")
            return 1
        end
        if !isempty(extension_problems())
            println("WARMD-SKIPS no map written: a package extension failed to load")
            return 1
        end
        record_map(map_folder, suite.skip_paths, finished, previous, commit, world)
        return finished.passed ? 0 : 1
    end
    return run_with_cpu_floor(run_once, isempty(request.names) ? suite.cpu_use_floor : nothing)
end

"""Run the suite and report advisory CPU use when `floor` is set. Return the exit code."""
function run_with_cpu_floor(run_once::Run, floor::Union{Nothing, Real})::Int where {Run}
    first_run = run_once(AllItems)
    (isnothing(floor) || isnothing(first_run.cpu_use) || first_run.skipped_by_map) && return first_run.passed ? 0 : 1
    if first_run.warm
        measured_run = first_run
    else
        println("WARMD-RERUN the first run compiled cold; rerunning CPU items to measure warm CPU use")
        measured_run = run_once(CpuItems)
    end
    if isnothing(measured_run.cpu_use)
        return first_run.passed && measured_run.passed ? 0 : 1
    elseif !measured_run.warm
        println("WARMD-CPU WARNING: the rerun compiled cold too, so no warm run measured CPU use")
    elseif measured_run.cpu_use >= floor
        println("WARMD-CPU passed: use at least $floor")
    else
        println("WARMD-CPU WARNING: use under $floor of the box's threads; run more items at once or parallelize the longest")
    end
    return first_run.passed && measured_run.passed ? 0 : 1
end

"""
Run `suite.entry` in `script_module` inside one outer testset.
Reject the options of test items before running the script.
Return a failed exit code when the testsets record no test.
"""
function run_tests(suite::ScriptSuite, names::AbstractVector{<:AbstractString}, script_module::Module)::Int
    if !isdisjoint(names, (GPU_ONLY, EVERY_ITEM, WRITE_MAP))
        println(stderr, "warmd: $GPU_ONLY, $EVERY_ITEM and $WRITE_MAP require test.mode = \"testitems\"")
        return 64
    end
    Core.eval(Base, :(PROGRAM_FILE = $(suite.entry)))
    results = try
        Test.@testset "$(SETTINGS[].package_name)" begin
            Base.include(script_module, suite.entry)
        end
    catch problem
        problem isa TestSetException || rethrow()
        return 1
    end
    counts = Test.get_test_counts(results)
    total = counts.passes + counts.fails + counts.errors + counts.broken + counts.cumulative_passes + counts.cumulative_fails + counts.cumulative_errors + counts.cumulative_broken
    total == 0 && (println("WARMD-SUITE FAILED: the run recorded no test"); return 1)
    return 0
end
