"""Write and load a package under `tree`. Return its source file and module."""
function load_gate_package(tree::AbstractString, name::AbstractString, contents::AbstractString = "module $name\nanswer() = 1\nend\n")::Tuple{AbstractString, Module}
    mkpath(joinpath(tree, name, "src"))
    write(joinpath(tree, name, "Project.toml"), "name = \"$name\"\nuuid = \"$(Base.UUID(rand(UInt128)))\"\nversion = \"0.1.0\"\n")
    source = joinpath(tree, name, "src", "$name.jl")
    write(source, contents)
    write(joinpath(tree, "warmd.toml"), "hashed = []\n")
    tree in LOAD_PATH || push!(LOAD_PATH, tree)
    return source, Base.require(Main, Symbol(name))
end

"""Replace `path` as rsync does: write a new file beside it, then rename it over the old one."""
function replace_file(path::String, text::String)::Nothing
    write(path * ".new", text)
    mv(path * ".new", path; force = true)
    return nothing
end

@testset "overlapping loads from source leave compiled modules on" begin
    compiled() = Base.JLOptions().use_compiled_modules
    before = compiled()
    started, ended = [Base.Event() for _ in 1:2], [Base.Event() for _ in 1:2]
    # As Julia does while it evaluates a package, each load drops the lock.
    loads = [Threads.@spawn @lock Base.require_lock W.from_source() do
        unlock(Base.require_lock)
        notify(started[number])
        wait(ended[number])
        lock(Base.require_lock)
        compiled()
    end for number in 1:2]
    foreach(wait, started)
    for number in 1:2
        @test compiled() == 0
        notify(ended[number])
        @test fetch(loads[number]) == 0
    end
    @test compiled() == before
end

@testset "an extension declared by an edit is held before Revise can load it" begin
    tree = mktempdir()
    _, parent = load_gate_package(tree, "GateDeclaringParent")
    _, trigger = load_gate_package(tree, "GateDeclaredTrigger")
    parent_id, trigger_id = Base.PkgId(parent), Base.PkgId(trigger)
    @test all(id -> haskey(W.Revise.pkgdatas, id), (parent_id, trigger_id))
    open(joinpath(tree, "GateDeclaringParent", "Project.toml"), "a") do io
        println(io, "[weakdeps]\nGateDeclaredTrigger = \"$(trigger_id.uuid)\"\n[extensions]\nGateDeclaredExt = \"GateDeclaredTrigger\"")
    end
    try
        W.hold_extensions!(tree)
        @test [extension.id.name for extension in W.HELD_EXTENSIONS] == ["GateDeclaredExt"]
        @test !any(extension -> extension.id.name == "GateDeclaredExt", Iterators.flatten(values(Base.EXT_DORMITORY)))
    finally
        empty!(W.HELD_EXTENSIONS)
        filter!(!=(tree), LOAD_PATH)
    end
end

@testset "a package that a run loads counts as edited only after an edit" begin
    tree = mktempdir()
    source, package = load_gate_package(tree, "GateLoadedInRun")
    W.record_load_stamps!(Base.PkgId(package))
    @test !any(W.edited_since_read, W.source_stamps(tree))
    replace_file(source, "module GateLoadedInRun\nanswer() = 2\nend\n")
    @test any(W.edited_since_read, W.source_stamps(tree))
    filter!(!=(tree), LOAD_PATH)
end

@testset "undoing a failed load spares each file that another package includes" begin
    helpers = [joinpath(mktempdir(), "helper$number.jl") for number in 1:2]
    failed, loading, loaded = (Base.PkgId(Base.UUID(rand(UInt128)), "GateSharedExt") for _ in 1:3)
    files = Dict(id => joinpath(mktempdir(), "GateSharedExt.jl") for id in (failed, loading, loaded))
    world = Base.get_world_counter()
    extensions = Dict(map((failed, loading, loaded)) do id
        identify(uuid::NTuple{2, UInt64}) = ccall(:jl_set_module_uuid, Cvoid, (Any, NTuple{2, UInt64}), Base.__toplevel__, uuid)
        identify(convert(NTuple{2, UInt64}, id.uuid))  # as Julia's loader names a package's module
        try
            id => Core.eval(Base.__toplevel__, :(module GateSharedExt end))
        finally
            identify((UInt64(0), UInt64(0)))
        end
    end)
    record(mod::Module, file::AbstractString) = @lock W.Revise.revise_lock push!(W.Revise.included_files, (mod, file))
    # The failed load shares one helper with a package that still loads, and one with a package that Revise already tracks.
    for (id, shared) in (failed => helpers, loading => helpers[1:1], loaded => helpers[2:2])
        Base.pkgorigins[id] = Base.PkgOrigin(files[id], nothing, nothing)
        for (number, helper) in enumerate(shared)
            Base.include_string(extensions[id], "helper$number() = 1", helper)
            id == loaded || record(extensions[id], helper)
        end
    end
    record(Base.__toplevel__, files[loading])
    record(Base.__toplevel__, files[failed])
    @lock W.Revise.revise_lock W.Revise.pkgdatas[loaded] = W.Revise.PkgData(loaded, dirname(helpers[2]))
    push!(W.Revise.pkgdatas[loaded].info.files, basename(helpers[2]))
    # It also evaluates a method into another package from its main file.
    Base.include_string(extensions[loading], "level(x) = 1", files[failed])
    named(id::Base.PkgId, name::Symbol)::Bool = Base.invokelatest(() -> isdefined(extensions[id], name) && !isempty(methods(getfield(extensions[id], name))))
    try
        Base.invokelatest(W.forget_failed_load!, failed, world)
        @test !named(failed, :helper1) && !named(failed, :helper2) && !named(loading, :level)
        @test named(loading, :helper1) && named(loaded, :helper1)
        recorded = @lock W.Revise.revise_lock copy(W.Revise.included_files)
        @test (extensions[loading], helpers[1]) in recorded && files[loading] in last.(recorded)
        @test files[failed] ∉ last.(recorded) && extensions[failed] ∉ first.(recorded)
        delete!(Base.pkgorigins, loading)
        @test isnothing(Base.invokelatest(W.forget_failed_load!, loading, world))  # Julia found no file for it
    finally
        @lock W.Revise.revise_lock begin
            delete!(W.Revise.pkgdatas, loaded)
            filter!(((_, file),) -> file ∉ (files[loading], helpers...), W.Revise.included_files)
        end
        for id in (failed, loading, loaded)
            delete!(Base.pkgorigins, id)
            Base.unreference_module(id)
        end
    end
end

@testset "a held extension does not hide a registered initializer failure" begin
    tree = mktempdir()
    _, parent = load_gate_package(tree, "GateInitParent")
    _, extension = load_gate_package(tree, "GateInitExtension")
    extension_id, parent_id = Base.PkgId(extension), Base.PkgId(parent)
    failed = Base.ExtensionId(extension_id, parent_id, 1, 0)
    @lock Base.require_lock try
        Base.EXT_PRIMED[extension_id] = [parent_id]
        push!(Base.EXT_DORMITORY_FAILED, failed)
        W.hold_extensions!(tree)
        @test failed in Base.EXT_DORMITORY_FAILED
        @test failed ∉ W.HELD_EXTENSIONS
    finally
        delete!(Base.EXT_PRIMED, extension_id)
        filter!(!=(failed), Base.EXT_DORMITORY_FAILED)
        filter!(!=(failed), W.HELD_EXTENSIONS)
        filter!(!=(tree), LOAD_PATH)
    end
end

@testset "an extension of an outside package can depend on a revised tree package" begin
    tree, outside = mktempdir(), mktempdir()
    _, trigger = load_gate_package(tree, "GateTreeTrigger")
    _, parent = load_gate_package(outside, "GateOutsideParent")
    trigger_id, parent_id = Base.PkgId(trigger), Base.PkgId(parent)
    unloaded = Base.PkgId(Base.UUID(rand(UInt128)), "GateUnloadedTrigger")
    extension_id = Base.PkgId(Base.UUID(rand(UInt128)), "GateOutsideExtension")
    pending = Base.ExtensionId(extension_id, parent_id, 3, 1)
    @lock Base.require_lock begin
        Base.EXT_PRIMED[extension_id] = [parent_id, trigger_id, unloaded]
        Base.EXT_DORMITORY[unloaded] = [pending]
        try
            W.hold_extensions!(tree)
            @test pending in W.HELD_EXTENSIONS
            @test isempty(Base.EXT_DORMITORY[unloaded])
        finally
            delete!(Base.EXT_PRIMED, pending.id)
            delete!(Base.EXT_DORMITORY, unloaded)
            filter!(!=(pending), W.HELD_EXTENSIONS)
            filter!(path -> path != tree && path != outside, LOAD_PATH)
        end
    end
end

@testset "a removed package folder does not break extension discovery" begin
    tree = mktempdir()
    _, package = load_gate_package(tree, "GateRemovedExtensionParent")
    id = Base.PkgId(package)
    folder = joinpath(tree, "GateRemovedExtensionParent")
    @test W.in_tree(id, tree)
    @lock W.Revise.revise_lock begin
        mv(folder, folder * ".moved")
        try
            @test !W.in_tree(id, tree)
        finally
            mv(folder * ".moved", folder)
            filter!(!=(tree), LOAD_PATH)
        end
    end
end

@testset "a file stamp changes when a sync replaces the file" begin
    path = joinpath(mktempdir(), "file.jl")
    write(path, "answer() = 1\n")
    before = W.file_stamp(path)
    replace_file(path, "answer() = 2\n")
    @test W.file_stamp(path) != before
    @test W.file_stamp(path * ".missing") == (0, 0.0, 0)
end

@testset "the gate applies an edit that Revise's file watcher has not queued" begin
    # Regression: the gate slept 0.5 s and hoped the watcher had queued the sync's edits by then.
    tree = mktempdir()
    source, gate_module = load_gate_package(tree, "GateEdit")
    W.record_stamps!(tree)
    # The watcher queues under Revise's lock, so holding it leaves the edit to the gate alone.
    restart = @lock W.Revise.revise_lock begin
        replace_file(source, "module GateEdit\nanswer() = 2\nend\n")
        W.apply_edits(tree)
    end
    @test restart === nothing
    @test Base.invokelatest(gate_module.answer) == 2
    @test isempty(W.changed_sources(W.source_stamps(tree)))
end

@testset "the gate's stamps come before Revise reads, so a later replacement queues at the next gate" begin
    # A stamp taken after the read would record a replacement that lands between them, and its edit would never apply.
    tree = mktempdir()
    source, _ = load_gate_package(tree, "GateOrder")
    W.record_stamps!(tree)
    @lock W.Revise.revise_lock begin
        replace_file(source, "module GateOrder\nanswer() = 2\nend\n")
        snapshot = W.source_stamps(tree)
        edited = W.changed_sources(snapshot)
        checked_stamp = W.file_stamp(source)
        @test isempty(W.syntax_problems(snapshot, edited))
        replace_file(source, "module GateOrder\nanswer() = 3\nend\n")
        @test W.stamp_and_queue!(snapshot, edited) == 1
        @test W.READ_STAMPS[source] == checked_stamp
        @test length(W.changed_sources(W.source_stamps(tree))) == 1
    end
    @test W.apply_edits(tree) === nothing
end

@testset "the gate revises a package that loaded after its stamps were recorded" begin
    # A run may load a tree package the start did not; its files have no stamp until the next gate.
    tree = mktempdir()
    load_gate_package(tree, "GateKnown")
    W.record_stamps!(tree)
    source, late_module = load_gate_package(tree, "GateLate")
    restart = @lock W.Revise.revise_lock begin
        replace_file(source, "module GateLate\nanswer() = 3\nend\n")
        W.apply_edits(tree)
    end
    @test restart === nothing
    @test Base.invokelatest(late_module.answer) == 3
end

@testset "an edit to a struct and a constant applies in the running session" begin
    tree = mktempdir()
    text(fields::AbstractString, width::Integer)::AbstractString = "module GateTypes\nconst WIDTH = $width\nconst BLOCKS = WIDTH * 2\nstruct Point\n$fields\nend\nend\n"
    source, gate_module = load_gate_package(tree, "GateTypes", SubString(text("x::Int", 32)))
    W.record_stamps!(tree)
    problem = @lock W.Revise.revise_lock begin
        replace_file(source, text("x::Int\ny::Int", 64))
        W.apply_edits(tree)
    end
    @test problem === nothing
    @test Base.invokelatest(() -> (gate_module.BLOCKS, fieldnames(gate_module.Point))) == (128, (:x, :y))
end

@testset "a deleted method can return after a lookup of its source failed" begin
    tree = mktempdir()
    original = """
    module ReturningMethod
    "The price of `input`."
    price(input::Integer)::Integer = input + 1
    share(input::Integer)::Integer = input
    end
    """
    tracking = W.Revise.CodeTracking
    source, loaded = load_gate_package(tree, "ReturningMethod", original)
    W.record_stamps!(tree)
    @lock W.Revise.revise_lock begin
        method = only(methods(loaded.price))
        replace_file(source, "module ReturningMethod\nshare(input::Integer)::Integer = input\nend\n")
        @test isnothing(W.apply_edits(tree))
        @test isempty(Base.invokelatest(methods, loaded.price))
        @test_logs (:warn, r"was not found") match_mode = :any tracking.whereis(method)
        @test get(tracking.method_info, tracking.MethodInfoKey(method), nothing) === missing
        replace_file(source, original)
        @test isnothing(W.apply_edits(tree))
        @test Base.invokelatest(loaded.price, 1) == 2
        share = only(Base.invokelatest(methods, loaded.share))
        @test last(tracking.whereis(share)) == 4
    end
end

"""Build package source with the requested fields and constructor arguments."""
function alias_fixture_source(fields::AbstractString, arguments::Tuple{Scalar, Vararg{Scalar}})::String where {Scalar <: Real}
    return """
    module GateFieldAlias
    struct Settings{T<:Real}
    $fields
    end
    start() = Settings($(join(repr.(arguments), ", ")))
    const Reading{T} = @NamedTuple{settings::Settings{T}, weight::T}
    struct Readings
        rows::Matrix{Reading{$Scalar}}
    end
    readings() = Readings(fill((; settings = start(), weight = one($Scalar)), 1, 1))
    struct Race{T<:Real}
        settings::Settings{T}
    end
    const Slopes = @NamedTuple{race::Race{$Scalar}, stayed::BitVector}
    struct Roots
        slopes::Union{Nothing, Slopes}
    end
    roots() = Roots((; race = Race(start()), stayed = trues(2)))
    end
    """
end

"""Return the settings fields reached through each alias."""
function alias_settings_fields(loaded::Module)::NamedTuple
    return (;
        rows = fieldnames(typeof(only(loaded.readings().rows).settings)),
        roots = fieldnames(typeof(loaded.roots().slopes.race.settings)),
    )
end

@testset "a struct field follows a redefined struct through an alias, there and back" begin
    tree = mktempdir()
    narrow = alias_fixture_source("    scale::T", (1.0f0,))
    wide = alias_fixture_source("    scale::T\n    shift::T", (1.0f0, 2.0f0))
    source, loaded = load_gate_package(tree, "GateFieldAlias", narrow)
    W.record_stamps!(tree)
    @test Base.invokelatest(alias_settings_fields, loaded) == (; rows = (:scale,), roots = (:scale,))
    wide_case = (; version = wide, fields = (:scale, :shift))
    narrow_case = (; version = narrow, fields = (:scale,))
    for (; version, fields) in (wide_case, narrow_case, wide_case)
        problem = @lock W.Revise.revise_lock begin
            replace_file(source, version)
            W.apply_edits(tree)
        end
        @test problem === nothing
        @test Base.invokelatest(alias_settings_fields, loaded) == (; rows = fields, roots = fields)
    end
end

@testset "a changed type alias moves an unchanged method signature" begin
    tree = mktempdir()
    original = """
    module GateMethodSignature
    const Shape = Tuple{Integer}
    dimensions(shape::Shape) = length(shape)
    end
    """
    source, gate_module = load_gate_package(tree, "GateMethodSignature", original)
    W.record_stamps!(tree)
    @test Base.invokelatest(gate_module.dimensions, (1,)) == 1
    problem = @lock W.Revise.revise_lock begin
        replace_file(source, replace(original, "Tuple{Integer}" => "Tuple{Integer, Integer}"))
        W.apply_edits(tree)
    end
    @test problem === nothing
    @test Base.invokelatest(gate_module.dimensions, (1, 2)) == 2
    @test !Base.invokelatest(applicable, gate_module.dimensions, (1,))
end

@testset "editing methods and a struct retires the old signatures" begin
    tree = mktempdir()
    original = """
    module GateStaleMethods
    struct Part{Amount<:Integer}
        amount::Amount
    end
    struct Parcel
        part::Part
    end
    total(parcel::Parcel) = parcel.part.amount
    total(base::Integer; parcel::Union{Parcel, Nothing}) = base + (isnothing(parcel) ? 0 : parcel.part.amount)
    end
    """
    source, gate_module = load_gate_package(tree, "GateStaleMethods", original)
    W.record_stamps!(tree)
    previous = Base.invokelatest(() -> gate_module.Parcel(gate_module.Part(2)))
    @test Base.invokelatest(gate_module.total, previous) == 2
    @test Base.invokelatest(gate_module.total, 1; parcel = previous) == 3

    revised = replace(original,
        "    amount::Amount\n" => "    amount::Amount\n    extra::Amount\n",
        "= parcel.part.amount" => "= 10 + parcel.part.amount",
        "= base + (" => "= 10base + (")
    problem = @lock W.Revise.revise_lock begin
        replace_file(source, revised)
        W.apply_edits(tree)
    end
    @test problem === nothing
    current = Base.invokelatest(() -> gate_module.Parcel(gate_module.Part(2, 0)))
    @test Base.invokelatest(gate_module.total, current) == 12
    @test Base.invokelatest(gate_module.total, 1; parcel = current) == 12
    @test_throws MethodError Base.invokelatest(gate_module.total, previous)
end

@testset "the gate binds new methods and structs to the final type generation" begin
    tree = mktempdir()
    original = """
    module GateSupersededTypes
    struct Draws
        count::Int
    end
    struct Points
        draws::Draws
    end
    struct Problem
        draws::Draws
        points::Points
    end
    end
    """
    try
        source, gate_module = load_gate_package(tree, "GateSupersededTypes", original)
        W.record_stamps!(tree)
        revised = replace(original,
            "struct Draws\n" => "abstract type AbstractDraws end\nstruct Draws <: AbstractDraws\n",
            "struct Problem\n" => "abstract type AbstractProblem end\nstruct Problem <: AbstractProblem\n",
        )
        revised = replace(revised, r"end\n$" => """
        struct Round
            problem::Problem
        end
        count_draws(problem::Problem) = problem.draws.count
        end
        """)
        problem = @lock W.Revise.revise_lock begin
            replace_file(source, revised)
            W.apply_edits(tree)
        end
        @test problem === nothing
        @test Base.invokelatest(() -> fieldtype(gate_module.Round, :problem) === gate_module.Problem)
        @test Base.invokelatest(() -> begin
            draws = gate_module.Draws(2)
            current = gate_module.Problem(draws, gate_module.Points(draws))
            gate_module.Round(current).problem === current && gate_module.count_draws(current) == 2
        end)
        @test Base.invokelatest(() -> length(methods(gate_module.count_draws))) == 1
    finally
        filter!(!=(tree), LOAD_PATH)
    end
end

"""
Load package `name` with `answer() = 1` and `other() = 1` in separate files.
Return the file paths and the loaded module.
"""
function load_two_files(tree::AbstractString, name::AbstractString)::Tuple{String, String, Module}
    mkpath(joinpath(tree, name, "src"))
    second = joinpath(tree, name, "src", "second.jl")
    write(second, "other() = 1\n")
    source, gate_module = load_gate_package(tree, name, "module $name\nanswer() = 1\ninclude(\"second.jl\")\nend\n")
    W.record_stamps!(tree)
    return source, second, gate_module
end

# Regression: Revise deleted the old method before the new one failed to lower, and the daemon restarted cold.
@testset "a syntax error applies no edit of any file, and the daemon stays: $kind" for (kind, bad) in (
        "parsing" => "answer( = 2", "lowering" => "answer() = (1 = 2)", "statement" => "true = 1",
        "documented" => "\"\"\"Return the answer.\"\"\"\nanswer() = (1 = 2)",
        "macro" => "answer() = (@inbounds [1][1]; Threads.@spawn(1); Base.@inline sin(1.0); 1 = 2)",
        "keywords" => "answer() = ((; a, b=c) = (; a = 1); a)")
    tree = mktempdir()
    name = "GateSyntax" * uppercasefirst(kind)
    source, second, gate_module = load_two_files(tree, name)
    @test first(run_items("@testitem \"before the syntax error\" begin\n    @test true\nend\n")).passed
    broken = @lock W.Revise.revise_lock begin
        replace_file(second, "other() = 2\n")
        replace_file(source, "module $name\n$bad\ninclude(\"second.jl\")\nend\n")
        W.apply_edits(tree)
    end
    @test startswith(broken, "Syntax errors")
    @test occursin("$name.jl:2", broken)
    @test W.RESTART_REASON[] === nothing
    @test !isempty(W.MODULES)
    @test Base.invokelatest(gate_module.answer) == 1
    @test Base.invokelatest(gate_module.other) == 1
    replace_file(source, "module $name\nanswer() = 3\ninclude(\"second.jl\")\nend\n")
    @test W.apply_edits(tree) === nothing
    @test Base.invokelatest(gate_module.answer) == 3
    @test Base.invokelatest(gate_module.other) == 2
end

@testset "the syntax check reads a new file included by $form" for (form, statement) in (
        "Direct" => "include(\"third.jl\")",
        "Block" => "begin\ninclude(\"third.jl\")\nend",
        "Qualified" => "Base.include(@__MODULE__, \"third.jl\")")
    tree = mktempdir()
    name = "GateNewFile" * form
    source, _, gate_module = load_two_files(tree, name)
    third = joinpath(dirname(source), "third.jl")
    broken = @lock W.Revise.revise_lock begin
        write(third, "third() = (1 = 2)\n")
        replace_file(source, "module $name\nanswer() = 2\ninclude(\"second.jl\")\n$statement\nend\n")
        W.apply_edits(tree)
    end
    @test occursin("third.jl:1", broken)
    @test W.RESTART_REASON[] === nothing
    @test Base.invokelatest(gate_module.answer) == 1
    replace_file(third, "third() = 3\n")
    @test W.apply_edits(tree) === nothing
    @test Base.invokelatest(() -> gate_module.third()) == 3
end

@testset "an edit of a macro and its uses passes the syntax check" begin
    tree = mktempdir()
    source, second, gate_module = load_two_files(tree, "GateMacro")
    # The first version of the macro turns the new use into a syntax error.
    replace_file(source, "module GateMacro\nmacro made(x)\n    :(1 = \$x)\nend\nanswer() = 1\ninclude(\"second.jl\")\nend\n")
    @test W.apply_edits(tree) === nothing
    @lock W.Revise.revise_lock begin
        replace_file(source, "module GateMacro\nmacro made(x)\n    x\nend\nanswer() = 1\ninclude(\"second.jl\")\nend\n")
        replace_file(second, "other() = @made 5\n")
        @test W.apply_edits(tree) === nothing
    end
    @test Base.invokelatest(gate_module.other) == 5
end

@testset "syntax preflight rejects a bad edit without expanding macros" begin
    tree = mktempdir()
    name = "GateMacroEffect"
    original = """
    module $name
    const EXPANSIONS = Ref(0)
    macro count_expansion(ex)
        EXPANSIONS[] += 1
        esc(ex)
    end
    answer() = 1
    end
    """
    evaluated = "@enum Kind first_kind = (EXPANSIONS[] += 1)\n@static (EXPANSIONS[] += 1) > 0 ? 1 : 2\n"
    source, gate_module = load_gate_package(tree, name, original)
    W.record_stamps!(tree)
    proposed = replace(original, "answer() = 1" => "answer() = @count_expansion 2\n$(evaluated)other() = (1 = 2)")
    broken = @lock W.Revise.revise_lock begin
        replace_file(source, proposed)
        W.apply_edits(tree)
    end
    @test startswith(broken, "Syntax errors")
    @test Base.invokelatest(() -> gate_module.EXPANSIONS[]) == 0
    @test Base.invokelatest(gate_module.answer) == 1
    @test W.RESTART_REASON[] === nothing
    replace_file(source, original)
    @test W.apply_edits(tree) === nothing
end

@testset "a new module whose own macro has the name of Julia's passes the syntax check: $kind" for (kind, opening, path, closing) in (
        ("Plain", "", "Inner", ""), ("Nested", "module Outer\n", "Outer.GateBareNested", "end\n"))
    tree = mktempdir()
    name = "GateBare" * kind
    source, gate_module = load_gate_package(tree, name)
    W.record_stamps!(tree)
    inner = "baremodule $(last(split(path, '.')))\nmacro inbounds(ex)\n    7\nend\nseven() = @inbounds (1 = 2)\nend\n"
    replace_file(source, "module $name\nanswer() = $path.seven()\n$opening$inner$(closing)end\n")
    @test W.apply_edits(tree) === nothing
    @test Base.invokelatest(gate_module.answer) == 7
end

@testset "a macro of Julia that needs a constant from the same edit passes the syntax check" begin
    tree = mktempdir()
    source, gate_module = load_gate_package(tree, "GateEnum")
    W.record_stamps!(tree)
    replace_file(source, "module GateEnum\nconst FIRST = 7\n@enum Kind first_kind = FIRST\nanswer() = Int(first_kind)\nend\n")
    @test W.apply_edits(tree) === nothing
    @test Base.invokelatest(gate_module.answer) == 7
end

@testset "a revision that throws while it evaluates code marks the daemon half-revised" begin
    tree = mktempdir()
    source, _ = load_gate_package(tree, "GateHalf")
    good = read(source, String)
    W.record_stamps!(tree)
    @lock W.Revise.revise_lock begin
        try
            replace_file(source, "module GateHalf\nusing NotADependencyOfGateHalf\nend\n")
            @test startswith(W.apply_edits(tree), "Revise failed:")
            @test W.RESTART_REASON[] isa String
        finally
            replace_file(source, good)
            W.RESTART_REASON[] = nothing
            @test W.apply_edits(tree) === nothing
        end
    end
end

@testset "a deferred error re-evaluating a dependent constant fails the revision" begin
    tree = mktempdir()
    original = "module GateDeferred\nconst INPUT = 1\nconst ANSWER = Int(INPUT)\nanswer() = ANSWER\nend\n"
    source, gate_module = load_gate_package(tree, "GateDeferred", original)
    W.record_stamps!(tree)
    @lock W.Revise.revise_lock begin
        try
            replace_file(source, replace(original, "INPUT = 1" => "INPUT = \"one\""))
            broken = W.apply_edits(tree)
            @test startswith(broken, "Revise failed:")
            @test occursin("GateDeferred.jl", broken)
            @test Base.invokelatest(() -> gate_module.INPUT) == "one"
            @test W.RESTART_REASON[] isa String
        finally
            replace_file(source, replace(original, "INPUT = 1" => "INPUT = 2"))
            W.RESTART_REASON[] = nothing
            @test W.apply_edits(tree) === nothing
            @test Base.invokelatest(gate_module.answer) == 2
        end
    end
end

@testset "an inactive Revise cannot approve a request" begin
    tree = mktempdir()
    source, _ = load_gate_package(tree, "GateInactive")
    W.record_stamps!(tree)
    was_active = W.Revise.active[]
    try
        W.Revise.active[] = false
        replace_file(source, "module GateInactive\nanswer() = 2\nend\n")
        @test startswith(W.apply_edits(tree), "Revise is inactive")
    finally
        W.Revise.active[] = was_active
    end
    @test W.apply_edits(tree) === nothing
end

@testset "a request fails while Revise defers a missing source file" begin
    tree = mktempdir()
    source, _ = load_gate_package(tree, "GateMissing")
    W.record_stamps!(tree)
    @lock W.Revise.revise_lock begin
        saved = source * ".saved"
        mv(source, saved)
        try
            @test startswith(W.apply_edits(tree), "Revise deferred missing source files:")
        finally
            mv(saved, source)
        end
    end
    @test W.apply_edits(tree) === nothing
end

@testset "only a loaded package with a new source asks for a restart" begin
    loaded = Base.PkgId(W.TOML)
    unloaded = Base.PkgId(Base.UUID(rand(UInt128)), "Absent")
    manifest = tempname()
    """Format a manifest entry for `id` with the given source line."""
    entry(id::Base.PkgId, line::AbstractString)::String = "[[deps.$(id.name)]]\n$line\nuuid = \"$(id.uuid)\"\n"
    """Write the manifest with the supplied package sources."""
    write_manifest(pairs::Pair{Base.PkgId, <:AbstractString}...)::Int =
        write(manifest, "manifest_format = \"2.0\"\n" * join((entry(id, line) for (id, line) in pairs)))
    write_manifest(loaded => "git-tree-sha1 = \"a\"", unloaded => "path = \"one\"")
    installed = W.package_sources(manifest)
    @test W.dependency_problem(installed, manifest) === nothing
    write_manifest(loaded => "git-tree-sha1 = \"a\"", unloaded => SubString("path = \"two\""))
    @test W.dependency_problem(installed, manifest) === nothing
    write_manifest(loaded => "git-tree-sha1 = \"b\"")
    @test W.dependency_problem(installed, manifest) == "loaded dependencies changed: TOML"
    write_manifest(loaded => "path = \"dev\"")
    @test W.dependency_problem(installed, manifest) == "loaded dependencies changed: TOML"
    write_manifest()
    @test isempty(W.package_sources(manifest))
    # Regression: jobs of a branch with one more package and jobs of the others restarted the daemon in turn.
    @test W.dependency_problem(installed, manifest) === nothing
    W.keep_loaded_sources!(installed, W.package_sources(manifest))
    @test installed == Dict(loaded => "a")
    W.keep_loaded_sources!(installed, Dict(unloaded => SubString("dev")))
    @test installed == Dict(loaded => "a", unloaded => "dev")
    write_manifest(loaded => "git-tree-sha1 = \"a\"")
    @test W.dependency_problem(installed, manifest) === nothing
    write_manifest(loaded => "git-tree-sha1 = \"b\"")
    @test W.dependency_problem(installed, manifest) == "loaded dependencies changed: TOML"
    write(manifest, "[[TOML]]\nuuid = \"$(loaded.uuid)\"\ngit-tree-sha1 = \"a\"\n")
    @test W.dependency_problem(installed, manifest) === nothing
    write(manifest, "[[TOML]]\nuuid = \"$(loaded.uuid)\"\ngit-tree-sha1 = \"b\"\n")
    @test W.dependency_problem(installed, manifest) == "loaded dependencies changed: TOML"
end

@testset "changed preferences of a loaded and listed package ask for a restart" begin
    loaded, absent = Base.PkgId(W.TOML), Base.PkgId(Base.UUID(rand(UInt128)), "Absent")
    kind(id::Base.PkgId, name::String)::Dict{Base.PkgId, Dict{String, Any}} = Dict(id => Dict{String, Any}("kind" => name))
    none, listed, unlisted = empty(kind(loaded, "")), Set([loaded, absent]), Set([absent])
    changed = "preferences of loaded packages changed: TOML"
    installed = copy(none)
    @test W.follow_preferences!(installed, kind(absent, "slow"), listed) === nothing
    @test W.follow_preferences!(installed, kind(loaded, "fast"), listed) == changed
    @test installed == kind(absent, "slow")
    copy!(installed, kind(loaded, "fast"))
    @test W.follow_preferences!(installed, kind(loaded, "fast"), listed) === nothing
    @test W.follow_preferences!(installed, none, listed) == changed
    # A tree without the package keeps the daemon. The preferences that the package loaded with stay on record.
    @test W.follow_preferences!(installed, none, unlisted) === nothing
    @test installed == kind(loaded, "fast")
    @test W.follow_preferences!(installed, kind(loaded, "slow"), listed) == changed
end

@testset "an entry that Julia ignores hides no preference" begin
    id, folders = Base.PkgId(Base.UUID(rand(UInt128)), "Dep"), [mktempdir() for _ in 1:2]
    write(joinpath(folders[1], "Project.toml"), "[deps]\n")
    write(joinpath(folders[1], "LocalPreferences.toml"), "[Dep]\nkind = \"stale\"\n")
    """Give the package this preference in the second project, the only one that lists it."""
    choose(kind::String)::Int = write(joinpath(folders[2], "Project.toml"), "[deps]\nDep = \"$(id.uuid)\"\n[preferences.Dep]\nkind = \"$kind\"\n")
    previous = copy(LOAD_PATH)
    project = Base.active_project()
    try
        copy!(LOAD_PATH, ["@", folders[2]])
        Base.set_active_project(joinpath(folders[1], "Project.toml"))
        for kind in ("fast", "slow")
            choose(kind)
            @test W.package_preferences(Set([id])) == Dict(id => Dict("kind" => kind))
        end
        @test isempty(W.package_preferences(Set([Base.PkgId(Base.UUID(rand(UInt128)), "Dep")])))
    finally
        copy!(LOAD_PATH, previous)
        Base.set_active_project(project)
    end
end

@testset "a dropped dependency with deleted tracked files requires a restart" begin
    tree = mktempdir()
    source, package = load_gate_package(tree, "GateDropped")
    id = Base.PkgId(package)
    manifest = joinpath(tree, "Manifest.toml")
    write(manifest, "manifest_format = \"2.0\"\n")
    installed = Dict(id => "GateDropped")
    trigger = Base.PkgId(W.TOML)
    W.Revise.add_require(source, package, string(trigger.uuid), trigger.name, :(begin end))
    @test @lock W.Revise.revise_lock any(W.Revise.is_requires_file, W.Revise.srcfiles(W.Revise.pkgdatas[id]))
    @test W.dependency_problem(installed, manifest) === nothing
    @lock W.Revise.revise_lock begin
        @test haskey(W.Revise.pkgdatas, id)
        saved = source * ".saved"
        mv(source, saved)
        try
            @test W.dependency_problem(installed, manifest) == "dropped dependencies have missing source files: GateDropped"
        finally
            mv(saved, source)
        end
    end
end

@testset "the gate calls the code change hooks after an edit, and only then" begin
    # Regression: Mooncake kept a rule whose pullback called an edited function, so a gradient ran the old code.
    tree = mktempdir()
    source, gate_module = load_gate_package(tree, "GateHook")
    W.record_stamps!(tree)
    seen = Int[]
    """Record the answer in the hook's world."""
    function see_answer()::Nothing
        push!(seen, gate_module.answer())
        return nothing
    end
    push!(W.CODE_CHANGE_HOOKS, see_answer)
    try
        @test W.apply_edits(tree) === nothing
        @test isempty(seen)
        replace_file(source, "module GateHook\nanswer() = 2\nend\n")
        @test W.apply_edits(tree) === nothing
        @test seen == [2]  # the hook sees the new code
    finally
        filter!(Base.Fix2(!==, see_answer), W.CODE_CHANGE_HOOKS)
    end
    # Without Mooncake loaded, the core registers no hook.
    @test isempty(W.CODE_CHANGE_HOOKS)
end

@testset "the gate calls the hooks for a revised dependency outside the tree" begin
    tree, dependency = mktempdir(), mktempdir()
    write(joinpath(tree, "warmd.toml"), "hashed = []\n")
    source, gate_module = load_gate_package(dependency, "GateExternalHook")
    W.record_stamps!(tree)
    seen = Int[]
    """Read the dependency after Revise applies the change."""
    function see_answer()::Nothing
        push!(seen, gate_module.answer())
        return nothing
    end
    push!(W.CODE_CHANGE_HOOKS, see_answer)
    try
        @lock W.Revise.revise_lock begin
            @test isempty(W.source_stamps(tree))
            data, file, _ = only(W.tracked_files(dependency))
            replace_file(source, "module GateExternalHook\nanswer() = 2\nend\n")
            push!(W.Revise.revision_queue, (data, file))
            @test W.apply_edits(tree) === nothing
        end
        @test seen == [2]
    finally
        filter!(Base.Fix2(!==, see_answer), W.CODE_CHANGE_HOOKS)
    end
end

@testset "a failed code change hook retires the daemon" begin
    tree = mktempdir()
    source, gate_module = load_gate_package(tree, "GateFailedHook")
    W.record_stamps!(tree)
    previous_restart = W.RESTART_REASON[]
    """Simulate a cache invalidator that leaves its cache intact."""
    failed_hook()::Union{} = error("cache invalidation failed")
    pushfirst!(W.CODE_CHANGE_HOOKS, failed_hook)
    try
        W.RESTART_REASON[] = nothing
        replace_file(source, "module GateFailedHook\nanswer() = 2\nend\n")
        @test occursin("cache invalidation failed", W.apply_edits(tree))
        @test Base.invokelatest(gate_module.answer) == 2
        @test W.RESTART_REASON[] == "a code change hook failed"
    finally
        filter!(Base.Fix2(!==, failed_hook), W.CODE_CHANGE_HOOKS)
        W.RESTART_REASON[] = previous_restart
    end
end

@testset "a device probe reports its problem" begin
    # Regression: a daemon whose CUDA context held a sticky error (code 999) failed the next job at its first CUDA call.
    @test W.device_problem(Function[() -> nothing, () -> "context broken"]) == "context broken"
    @test W.device_problem(view([() -> nothing], :)) === nothing
    thrown = W.device_problem(Function[() -> error("probe exploded")])
    @test startswith(thrown, "A device probe threw:\n") && occursin("probe exploded", thrown)
    # A probe must answer a reason or `nothing`; any other answer is a broken probe, reported as such.
    @test startswith(W.device_problem(Function[() -> 1]), "A device probe threw:\nTypeError")
    # Without CUDACore loaded, the core registers no probe.
    @test isempty(W.DEVICE_PROBES)
end

@testset "a process with its own system image installs without it" begin
    # Regression: an image loads each package that it holds, and an artifact selector fails when its own package is loaded.
    # Julia resolves a symbolic link to its image, so a hard link beside the depot stands in for another image.
    mktempdir(first(DEPOT_PATH)) do directory
        image = joinpath(directory, "image." * Base.Libc.Libdl.dlext)
        stock = realpath(unsafe_string(Base.JLOptions().image_file))
        # Some Julia builds keep the image's heap in a second file.
        for ending in filter(ending -> isfile(stock * ending), ["", ".ji"])
            try
                hardlink(stock * ending, image * ending)
            catch problem
                problem isa Base.IOError || rethrow()
                cp(stock * ending, image * ending)  # another filesystem
            end
        end
        package = joinpath(directory, "Selecting")
        mkpath(joinpath(package, "src"))
        mkpath(joinpath(package, ".pkg"))
        write(joinpath(package, "Project.toml"), "name = \"Selecting\"\nuuid = \"0b8c4b9e-6f4e-4d6a-9a77-3f1d2c5e8a11\"\nversion = \"0.1.0\"\n")
        compiled = joinpath(directory, "compiled")
        write(joinpath(package, "src", "Selecting.jl"), "module Selecting\nwrite($(repr(compiled)), \"compiled\")\nend\n")
        write(joinpath(package, "Artifacts.toml"), "")
        seen = joinpath(directory, "seen")
        context = joinpath(directory, "context")
        write(joinpath(package, ".pkg", "select_artifacts.jl"), """
        open($(repr(seen)); append = true) do io
            println(io, unsafe_string(Base.JLOptions().image_file))
        end
        open($(repr(context)), "w") do io
            println(io, first(DEPOT_PATH))
            println(io, ENV["JULIA_PKG_OFFLINE"])
            println(io, ENV["JULIA_NUM_THREADS"])
        end
        """)
        project = joinpath(directory, "Project.toml")
        # Only a member of the workspace needs the package: Julia 1.14 installs just the active project by default.
        write(project, "[workspace]\nprojects = [\"member\"]\n")
        write(joinpath(mkpath(joinpath(directory, "member")), "Project.toml"),
              "[deps]\nSelecting = \"0b8c4b9e-6f4e-4d6a-9a77-3f1d2c5e8a11\"\n\n[sources]\nSelecting = {path = \"../Selecting\"}\n")
        """Run `code` on Julia with `flags` in the project; return its images' names, one for each selector run."""
        function images(flags::Cmd, code::AbstractString)::Vector{String}
            rm(seen; force = true)
            load_path = join(["@", dirname(@__DIR__), "@stdlib"], Sys.iswindows() ? ';' : ':')
            run(addenv(`$(joinpath(Sys.BINDIR, Base.julia_exename())) $flags --threads=2 --startup-file=no --project=$project -e $code`,
                       "JULIA_LOAD_PATH" => load_path, "JULIA_PKG_PRECOMPILE_AUTO" => "0",
                       "JULIA_PKG_OFFLINE" => "false", "JULIA_NUM_THREADS" => "8"))
            return basename.(readlines(seen))
        end
        images(``, "using Pkg; Pkg.resolve(io = devnull)")
        @test basename(image) in images(`--sysimage=$image`, "using Pkg; Pkg.instantiate(workspace = true, io = devnull)")
        helper = repr(joinpath(dirname(@__DIR__), "src", "instantiate.jl"))
        bootstrap = images(`--sysimage=$image`, "using Pkg; include($helper); instantiate_project!(Base.active_project(), devnull)")
        @test !isempty(bootstrap) && basename(image) ∉ bootstrap
        depot = mkpath(joinpath(directory, "depot"))
        installed = images(`--sysimage=$image`, """
            using Pkg, WarmDaemon
            pushfirst!(DEPOT_PATH, $(repr(depot)))
            Pkg.offline(true)
            WarmDaemon.install_environment!(devnull)
            """)
        @test !isempty(installed) && basename(image) ∉ installed
        @test readlines(context) == [depot, "true", "2"]
        @test !isfile(compiled)
    end
end

@testset "the exit kills the processes below a child too" begin
    # Regression: the installer's artifact selector would have run on after the client left.
    alive(pid::Integer)::Bool = ccall(:kill, Cint, (Cint, Cint), pid, 0) == 0
    """Start a shell with a process below it; return both."""
    function family()::Tuple{Base.Process, Int}
        parent = run(`sh -c "sleep 300 & wait"`; wait = false)
        @test timedwait(() -> !isempty(W.child_pids(getpid(parent))), 30) === :ok
        return parent, parse(Int, only(W.child_pids(getpid(parent))))
    end
    ended(parent::Base.Process, below::Integer)::Bool = timedwait(() -> !alive(below) && process_exited(parent), 30) === :ok

    parent, below = family()
    @test alive(below) && below in W.descendant_pids()
    @test !W.halted(below)
    ccall(:kill, Cint, (Cint, Cint), below, Sys.isapple() ? 17 : 19)  # SIGSTOP
    @test timedwait(() -> W.halted(below), 30) === :ok
    W.kill_children()
    @test ended(parent, below)
    @test isempty(W.child_pids(below)) && W.halted(below)

    # A scan that misses a process, as after a fork that a stop did not catch, and a later one that shows it.
    parent, below = family()
    scans = 0
    W.kill_children(() -> (scans += 1; scans < 3 ? [getpid(parent)] : [getpid(parent), below]))
    @test ended(parent, below)

    # A listing that fails leaves no stopped process behind.
    parent, below = family()
    listings = Channel{Vector{Int}}(1)
    put!(listings, [getpid(parent), below])
    close(listings)
    @test_throws InvalidStateException W.kill_children(() -> take!(listings))
    @test ended(parent, below)
end

@testset "no installer outlives the exit" begin
    mktempdir() do directory
        # The artifact selector of the project's package runs in the installer's own processes, so it records each start.
        project, mark = joinpath(directory, "Project.toml"), joinpath(directory, "started")
        package = joinpath(directory, "Selecting")
        mkpath(joinpath(package, "src"))
        mkpath(joinpath(package, ".pkg"))
        write(joinpath(package, "Project.toml"), "name = \"Selecting\"\nuuid = \"0b8c4b9e-6f4e-4d6a-9a77-3f1d2c5e8a11\"\nversion = \"0.1.0\"\n")
        write(joinpath(package, "src", "Selecting.jl"), "module Selecting end\n")
        write(joinpath(package, "Artifacts.toml"), "")
        write(joinpath(package, ".pkg", "select_artifacts.jl"), "write($(repr(mark)), \"started\")\n")
        write(project, "[deps]\nSelecting = \"0b8c4b9e-6f4e-4d6a-9a77-3f1d2c5e8a11\"\n\n[sources]\nSelecting = {path = \"Selecting\"}\n")
        """Julia in `environment`. `Pkg.test` hides the standard library, which a daemon's load path has."""
        julia(environment::AbstractString)::Cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --threads=2 --project=$environment`,
                                                         "JULIA_LOAD_PATH" => join(("@", "@stdlib"), Sys.iswindows() ? ';' : ':'))
        run(`$(julia(directory)) -e "using Pkg; Pkg.resolve(io = devnull)"`)
        """Run `code` in a process that has loaded warmd; return its exit code and output."""
        function finished(code::AbstractString)::@NamedTuple{exitcode::Int, output::String}
            output = IOBuffer()
            process = run(pipeline(ignorestatus(`$(julia(dirname(@__DIR__))) -e $("using WarmDaemon\n" * code)`); stdout = output, stderr = devnull))
            return (; process.exitcode, output = String(take!(output)))
        end
        rm(mark; force = true)
        install = "WarmDaemon.instantiate_project!($(repr(project)), devnull)"
        @test finished(install).exitcode == 0
        @test isfile(mark)  # an installer that starts leaves the mark
        rm(mark)

        # The last scan is over when another task asks for an install.
        late = """
            WarmDaemon.eval(:(kill_children() = (Threads.@spawn(instantiate_project!($(repr(project)), devnull)); sleep(4))))
            Base.invokelatest(WarmDaemon.hard_exit, 7)
            """
        @test finished(late).exitcode == 7
        @test !isfile(mark)

        # A launch holds the lock when the exit begins. The exit waits for it, then ends what it launched.
        launching = """
            held = Channel{Nothing}(1)
            Threads.@spawn @lock WarmDaemon.INSTALLER_LAUNCH begin
                put!(held, nothing)
                sleep(3)
                println(getpid(run(`sleep 300`; wait = false)))
                flush(stdout)
            end
            take!(held)
            WarmDaemon.hard_exit(7)
            """
        ended = finished(launching)
        @test ended.exitcode == 7
        launched = parse(Int, ended.output)
        @test timedwait(() -> ccall(:kill, Cint, (Cint, Cint), launched, 0) != 0, 30) === :ok
    end
end
