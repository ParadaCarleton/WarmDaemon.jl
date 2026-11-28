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

"""Item modules by item name and source hash; `drop_cached_modules!` empties it."""
const MODULES = Dict{String, Module}()
"""Source hash of each setup module `Main` binds; `drop_cached_modules!` empties it."""
const SETUP_HASHES = Dict{Symbol, UInt}()
"""Seconds of each item's last run, so the longest items start first; `DURATIONS_FILE` keeps them across restarts."""
const DURATIONS = Dict{String, Float64}()
"""The file in the daemon's state directory that keeps `DURATIONS`; `load_durations!` sets it at start."""
const DURATIONS_FILE = Ref{String}()
"""A run is cold when its compile seconds exceed this share of its item seconds (one job: warm 1.3%, cold 49%)."""
const COLD_COMPILE_SHARE = 0.1
const HOISTED_HEADS = (:using, :import, :struct, :abstract, :primitive, :macro, :module)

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
    return statement.head === :macrocall && statement.args[1] == GlobalRef(Core, Symbol("@doc")) && hoistable(last(statement.args), imported)
end

"""The `@testitem`s and `@testsetup` modules (name => module expression) defined in `files`."""
function discover(files::Vector{String})::Tuple{Vector{Item}, Dict{Symbol, Expr}}
    items, setups = Item[], Dict{Symbol, Expr}()
    for file in files, statement in Meta.parseall(read(file, String); filename = file).args
        Meta.isexpr(statement, :macrocall) || continue
        macro_name, arguments = statement.args[1], filter(!Base.Fix2(isa, LineNumberNode), statement.args[2:end])
        if macro_name === Symbol("@testsetup")
            setups[arguments[1].args[2]] = arguments[1]
        elseif macro_name === Symbol("@testitem")
            keywords = Dict(argument.args[1] => argument.args[2] for argument in arguments[2:(end - 1)])
            unsupported = setdiff(keys(keywords), [:setup, :tags, :skip])
            isempty(unsupported) || error("warmd runner does not support $(join(unsupported, ", ")) on $(arguments[1]) in $file")
            tags = map(tag -> tag isa QuoteNode ? tag.value : error("warmd runner needs literal tags like :alone on $(arguments[1]) in $file"), get(keywords, :tags, Expr(:vect)).args)
            push!(items, Item(arguments[1], file, Symbol.(get(keywords, :setup, Expr(:vect)).args), tags, get(keywords, :skip, false), arguments[end]))
        end
    end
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

"""
The persistent module of setup `name`, evaluated in `Main` again when its source or a file it includes changed, or the
cache was dropped.
"""
function setup_module(name::Symbol, setups::Dict{Symbol, Expr})::Module
    haskey(setups, name) || error("no @testsetup named $name")
    source_hash, record = hash(setups[name]), "setup $name"
    current = get(SETUP_HASHES, name, nothing) == source_hash && unchanged(INCLUDES[record])
    current || (INCLUDES[record] = recorded_includes(() -> Core.eval(Main, setups[name])); SETUP_HASHES[name] = source_hash)
    return Base.invokelatest(getfield, Main, name)
end

"""
`expression` with each docstring replaced by the definition it documents, outside quoted code; `@doc x` queries stay. A docstring in an item
adds its module's docs table, a global, when it runs, which moves the world age; the table also keeps old item modules.
"""
function without_docstrings(expression::Any)::Any
    (expression isa Expr && expression.head !== :quote) || return expression
    # A docstring is `@doc` with a line, its text and its definition; a query has no text.
    documented = expression.head === :macrocall && expression.args[1] in (GlobalRef(Core, Symbol("@doc")), Symbol("@doc")) && length(expression.args) == 4
    return documented ? without_docstrings(expression.args[end]) : Expr(expression.head, map(without_docstrings, expression.args)...)
end

"""The module of `item` with `__body__` defined, built again when its source, its setups or a file it includes changed."""
function item_module(item::Item, setups::Dict{Symbol, Expr})::Module
    foreach(name -> setup_module(name, setups), item.setups)  # evaluates changed setups before the body's `using`
    # A rebuilt setup is a new module, so its included files are in the key.
    key = string(item.name, ":", hash((item.body, [(hash(setups[name]), INCLUDES["setup $name"]) for name in item.setups])))
    haskey(MODULES, key) && unchanged(INCLUDES[key]) && return MODULES[key]
    mod = Module(:WarmItem)
    included = recorded_includes(() -> build_item!(mod, item))
    for old in [each for each in keys(MODULES) if startswith(each, item.name * ":")]
        delete!(MODULES, old)
        delete!(INCLUDES, old)
    end
    INCLUDES[key] = included
    return MODULES[key] = mod
end

"""Define in `mod` what `item` needs: `eval`, `include`, its `using`s and hoisted code, then `__body__`."""
function build_item!(mod::Module, item::Item)::Nothing
    # `Module` lacks the `eval` and `include` that `module ... end` and ReTestItems' item modules define.
    Core.eval(mod, :(eval(expression) = Core.eval($mod, expression)))
    Core.eval(mod, :(include(path::AbstractString) = Base.include($mod, path)))
    Core.eval(mod, :(using Test, $(Symbol(SETTINGS[].package_name))))
    for setup in item.setups
        Core.eval(mod, Expr(:using, Expr(:., :Main, setup)))
    end
    body, imported = Any[], imported_names(item.body.args)
    for statement in item.body.args
        # Hoisted code (modules, imports, method extensions) runs here at build time, so it keeps its docstrings.
        if hoistable(statement, imported)
            Core.eval(mod, statement)
        elseif Meta.isexpr(statement, :const)
            push!(body, without_docstrings(statement.args[1]))
        else
            push!(body, without_docstrings(statement))
        end
    end
    Core.eval(mod, :(function __body__()::Nothing
        $(body...)
        return nothing
    end))
    return nothing
end

"""The setup and item modules the runner keeps between runs."""
function cached_modules()::Vector{Module}
    setups = [getglobal(Main, name) for name in keys(SETUP_HASHES) if isdefinedglobal(Main, name)]
    return vcat(setups, collect(values(MODULES)))
end

"""Forget every cached setup and item module, so the next run builds them again from source."""
function drop_cached_modules!()::Nothing
    empty!(MODULES)
    empty!(SETUP_HASHES)
    empty!(INCLUDES)
    return nothing
end

"""Where `skip` expressions run. One module for every item: each new module binding raises the world age, which makes AD recompile its rules."""
const SKIP_MODULE = Ref{Module}()

"""Make `SKIP_MODULE` for the tree's package; `load!` calls it once the package can load."""
function make_skip_module!()::Nothing
    SKIP_MODULE[] = Module(:WarmSkip)
    Core.eval(SKIP_MODULE[], :(using Test, $(Symbol(SETTINGS[].package_name))))
    return nothing
end

"""Every symbol in `node`."""
symbols_in(node::Any)::Vector{Symbol} = node isa Symbol ? [node] : node isa QuoteNode ? symbols_in(node.value) : node isa Expr ? reduce(vcat, symbols_in.(node.args); init = Symbol[]) : Symbol[]

"""Whether `item`'s body names one of `gpu_packages` in a `using` or `import`."""
function needs_gpu(item::Item, gpu_packages::Vector{String})::Bool
    loads(node::Any)::Bool = node isa Expr && (node.head in (:using, :import) ? any(in(Symbol.(gpu_packages)), symbols_in(node)) : any(loads, node.args))
    return loads(item.body)
end

"""Symbols whose items run alone: they read process-wide allocation or time counters, or change process-wide state."""
const ALONE_SYMBOLS = Set(Symbol.(["@allocated", "@allocations", "@elapsed", "@timed", "@time", "@timev", "set_num_threads", "redirect_stdout", "redirect_stderr", "ENV", "withenv"]))

"""Whether `item` must run with no other item beside it: a `:alone` tag, or an `ALONE_SYMBOLS` name in its body or setups."""
function runs_alone(item::Item, setups::Dict{Symbol, Expr})::Bool
    code = Expr(:block, item.body, (get(setups, name, nothing) for name in item.setups)...)
    return :alone in item.tags || any(in(ALONE_SYMBOLS), symbols_in(code))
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

"""Why `item` skips: the GPU variable its `skip` reads, when unset, else the `skip` expression."""
function skip_reason(item::Item, gpu_env::Union{Nothing, String})::String
    !isnothing(gpu_env) && occursin(gpu_env, string(item.skip)) && !haskey(ENV, gpu_env) && return "$gpu_env unset: pass --gpu"
    return "skip = $(item.skip)"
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

"""Totals of one `run_suite` call: the items' testsets, how many finished, and the lock for both."""
struct Progress
    results::DefaultTestSet
    finished::Base.RefValue{Int}
    total::Int
    lock::ReentrantLock
end

"""
Set `DURATIONS_FILE` to `path` and read into `DURATIONS` what an earlier daemon saved there. Without the file, a fresh
daemon runs items in file order until each has a duration.
"""
function load_durations!(path::AbstractString)::Nothing
    DURATIONS_FILE[] = path
    isfile(path) && merge!(DURATIONS, TOML.parsefile(path))
    return nothing
end

"""Write `DURATIONS` to `DURATIONS_FILE`, swapped in whole."""
function save_durations()::Nothing
    path = DURATIONS_FILE[]
    open(io -> TOML.print(io, DURATIONS; sorted = true), path * ".partial", "w")
    mv(path * ".partial", path; force = true)
    return nothing
end

"""Run `prepared`, record its duration and testset, and print its line."""
function run_recorded!(progress::Progress, prepared::Prepared)::Nothing
    started = time()
    testset = run_item(prepared)
    seconds = time() - started
    Base.@lock progress.lock begin
        DURATIONS[prepared.item.name] = seconds
        Test.record(progress.results, testset)
        progress.finished[] += 1
        println("DONE ($(progress.finished[])/$(progress.total)) $(round(seconds; digits = 1)) secs $(prepared.item.name)")
    end
    return nothing
end

"""
Run `prepared` on one worker task per thread, each taking the longest item left. After an interrupt or a failed worker,
the rest take no new item; the client ends the process when it leaves during the run.
"""
function run_together!(progress::Progress, prepared::Vector{Prepared})::Nothing
    queue, stopping = Channel{Prepared}(length(prepared)), Threads.Atomic{Bool}(false)
    foreach(each -> put!(queue, each), prepared)
    close(queue)
    take_items() = for each in queue
        stopping[] && return
        run_recorded!(progress, each)
    end
    workers = [Threads.@spawn(take_items()) for _ in 1:min(Threads.nthreads(), length(prepared))]
    try
        foreach(wait, workers)
    catch
        stopping[] = true
        foreach(worker -> try wait(worker) catch end, workers)  # the first failure is rethrown below
        rethrow()
    end
    return nothing
end

"""Every module of the loaded packages and the item modules, with their submodules."""
function all_modules()::Set{Module}
    found, pending = Set{Module}(), Module[Base.loaded_modules_array(); collect(values(MODULES))]
    while !isempty(pending)
        mod = pop!(pending)
        mod in found && continue
        push!(found, mod)
        for name in names(mod; all = true)
            isdefinedglobal(mod, name) && (child = getglobal(mod, name)) isa Module && parentmodule(child) === mod && push!(pending, child)
        end
    end
    return found
end

"""
Methods and global bindings defined in worlds `from + 1` to `to`, at most ten of each, to name the item that defined
them. A new `const` or global moves the world age as a new method does. Call it in the latest world: `names` sees only
the caller's world.
"""
function defined_between(from::Integer, to::Integer)::Vector{String}
    # Every item module prints as `Main.WarmItem`; name it by its item.
    items = IdDict{Module, String}(mod => first(rsplit(key, ':'; limit = 2)) for (key, mod) in MODULES)
    label(mod::Module, name::Symbol)::String = haskey(items, mod) ? "$name in item \"$(items[mod])\"" : "$mod.$name"
    methods = Dict{Tuple{Module, Symbol}, String}()  # (module, name) => its first method
    Base.visit(Core.methodtable) do method
        method isa Method && from < method.primary_world <= to &&
            get!(methods, (method.module, method.name), "method $(label(method.module, method.name)) $(method.file):$(method.line)")
    end
    bindings = String[]
    for mod in all_modules(), name in names(mod; all = true)
        # A new function's method already names it and its `#name` type; other `#` names (gensyms) stay.
        haskey(methods, (mod, Symbol(lstrip(String(name), '#')))) && continue
        binding = convert(Core.Binding, GlobalRef(mod, name))
        partition = isdefined(binding, :partitions) ? binding.partitions : nothing
        while partition isa Core.BindingPartition
            from < partition.min_world <= to && (push!(bindings, "binding $(label(mod, name))"); break)
            partition = isdefined(partition, :next) ? partition.next : nothing
        end
    end
    return [first(sort!(collect(values(methods))), 10); first(sort!(bindings), 10)]
end

"""
Run the items of `files` in this process, longest previous duration first: CPU items on every thread at once, then
`runs_alone` items, then GPU items, one at a time. A run whose items all skip fails, naming each skip reason. Every item is
built first: a method defined while items run beside each other moves the world age under their cached AD interpreters.
Prints a summary; returns whether all passed at any testset depth, the process CPU use as a share of its threads over the CPU items, and
whether the run was warm: it compiled for at most `COLD_COMPILE_SHARE` of its item seconds.
"""
function run_suite(files::Vector{String}; setup_files::Vector{String}, suite::ItemSuite, gpu_packages::Vector{String})::@NamedTuple{passed::Bool, cpu_use::Float64, warm::Bool}
    # Measure from discovery on: the serial build counts against the CPU-use gate.
    Base.cumulative_compile_timing(true)
    compile_start, wall_start, cpu_start = Base.cumulative_compile_time_ns()[1], time(), process_cpu_seconds()
    gc_start, stall_start = Base.gc_time_ns(), memory_stall_seconds()
    items, _ = discover(files)
    isempty(items) && error("no @testitem in $(join(files, ", "))")
    _, setups = discover(setup_files)
    sort!(items; by = item -> -get(DURATIONS, item.name, Inf))
    on_gpu(item::Item)::Bool = needs_gpu(item, gpu_packages)
    alone_item(item::Item)::Bool = on_gpu(item) || runs_alone(item, setups)
    prepared = [prepare(item, setups) for item in items]
    reasons = [skip_reason(each.item, suite.gpu_env) for each in prepared if each.skipped]
    foreach(reason -> println("WARMD-SKIP $(count(==(reason), reasons)) of $(length(items)) items: $reason"), unique(reasons))
    gpu = filter(each -> on_gpu(each.item), prepared)
    alone = filter(each -> !on_gpu(each.item) && runs_alone(each.item, setups), prepared)
    progress = Progress(DefaultTestSet(SETTINGS[].package_name), Ref(0), length(items), ReentrantLock())
    world = Base.get_world_counter()
    run_together!(progress, filter(each -> !alone_item(each.item), prepared))
    world_after = Base.get_world_counter()  # `:alone` items may define methods; only the shared run counts
    world_held = world_after == world
    foreach(each -> run_recorded!(progress, each), alone)
    # The CPU-use gate covers the CPU items; GPU items keep one thread busy while the device works.
    cpu_wall, cpu_seconds = time() - wall_start, process_cpu_seconds() - cpu_start
    cpu_use = cpu_seconds / (cpu_wall * Threads.nthreads())
    foreach(each -> run_recorded!(progress, each), gpu)
    wall = time() - wall_start
    save_durations()
    gc_seconds, stall_end = (Base.gc_time_ns() - gc_start) / 1.0e9, memory_stall_seconds()
    try
        Test.finish(progress.results)  # prints the summary at depth 0 and throws on a failure
    catch problem
        problem isa TestSetException || rethrow()
    end
    # Counted: inside a caller's `@testset`, `Test.finish` gives the failures to that testset and returns.
    counts = Test.get_test_counts(progress.results)
    passed = counts.fails + counts.errors + counts.cumulative_fails + counts.cumulative_errors == 0
    world_held || println("WARMD-WORLD FAILED: an item moved the world age while items ran beside it; give it `tags = [:alone]`. New definitions:\n  ", join(Base.invokelatest(defined_between, world, world_after), "\n  "))
    passed &= world_held
    # A run of only skipped items tests nothing; it passed silently when GPU items ran without --gpu.
    ran_none = length(reasons) == length(items)
    ran_none && println("WARMD-SUITE FAILED: every selected item skipped, so the run tested nothing")
    passed &= !ran_none
    compile_seconds = (Base.cumulative_compile_time_ns()[1] - compile_start) / 1.0e9
    item_seconds = sum(DURATIONS[item.name] for item in items)
    warm = compile_seconds <= COLD_COMPILE_SHARE * item_seconds
    println("WARMD-SUITE wall $(round(wall; digits = 1)) s, item-s $(round(item_seconds; digits = 1)), compile $(round(compile_seconds; digits = 1)) s, $(length(alone)) of $(length(items)) items alone, $(length(gpu)) on the GPU")
    println("WARMD-CPU use $(round(cpu_use; digits = 3)): $(round(cpu_seconds; digits = 1)) cpu-s over $(round(cpu_wall; digits = 1)) s on $(Threads.nthreads()) threads, $(warm ? "warm" : "cold") run: compile $(round(100 * compile_seconds / item_seconds; digits = 1))% of item-s (cold above $(round(Int, 100 * COLD_COMPILE_SHARE))%)")
    stall = isnothing(stall_end) ? "unknown (no PSI)" : "$(round(stall_end - stall_start; digits = 1)) s"
    println("WARMD-MEM gc $(round(gc_seconds; digits = 1)) s, memory stall $stall, daemon peak RSS $(round(Sys.maxrss() / 2^30; digits = 1)) GiB")
    for item in sort(items; by = item -> -DURATIONS[item.name])[1:min(10, end)]
        println("WARMD-TOP $(round(DURATIONS[item.name]; digits = 1)) $(alone_item(item) ? "alone " : "")$(item.name)")
    end
    return (; passed, cpu_use, warm)
end

"""Test and setup files under `suite.dir`, as absolute paths in the tree, sorted. The cwd is the job directory."""
function suite_files(suite::ItemSuite)::Vector{String}
    found = String[]
    for (root, _, names) in walkdir(suite.dir), name in names
        any(suffix -> endswith(name, suffix), [suite.test_suffixes; suite.setup_suffixes]) && push!(found, joinpath(root, name))
    end
    return sort!(found)
end

"""
Run the whole suite, or the test files `names` (paths from the tree root), and return the exit code. A warm whole-suite
run below `cpu_use_floor` of the box's threads fails; a cold run (compile over `COLD_COMPILE_SHARE` of its item seconds) is
not gated, since the daemon should warm itself before it serves.
"""
function run_tests(suite::ItemSuite, names::Vector{String}, ::Module)::Int
    all_files = suite_files(suite)
    files = isempty(names) ? filter(file -> any(suffix -> endswith(file, suffix), suite.test_suffixes), all_files) : joinpath.(SETTINGS[].tree, names)
    outcome = run_suite(files; setup_files = all_files, suite, SETTINGS[].gpu_packages)
    floor = suite.cpu_use_floor
    gated = isempty(names) && outcome.warm && !isnothing(floor)
    busy = !gated || outcome.cpu_use >= floor
    gated && println("WARMD-CPU ", busy ? "passed: use at least $floor" : "FAILED: use under $floor of the box's threads; run more items at once or parallelize the longest")
    return outcome.passed && busy ? 0 : 1
end

"""
Run `suite.entry` in `script_module` with the test files `names` as its `ARGS`, inside one outer testset, and return the
exit code. A run whose testsets record no test fails.
"""
function run_tests(suite::ScriptSuite, names::Vector{String}, script_module::Module)::Int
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
