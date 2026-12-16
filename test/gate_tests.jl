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
    @test W.stamp_and_queue!(tree) == 0
end

@testset "the gate's stamps come before Revise reads, so a later replacement queues at the next gate" begin
    # A stamp taken after the read would record a replacement that lands between them, and its edit would never apply.
    tree = mktempdir()
    source, _ = load_gate_package(tree, "GateOrder")
    W.record_stamps!(tree)
    stamped = @lock W.Revise.revise_lock begin
        replace_file(source, "module GateOrder\nanswer() = 2\nend\n")
        W.stamp_and_queue!(tree)
    end
    @test stamped == 1 && W.READ_STAMPS[source] == W.file_stamp(source)
    replace_file(source, "module GateOrder\nanswer() = 3\nend\n")
    @test W.stamp_and_queue!(tree) == 1
    W.Revise.revise(; throw = true)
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
    mktempdir() do tree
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
end

@testset "an edit Revise cannot apply fails the run and applies once fixed" begin
    tree = mktempdir()
    source, gate_module = load_gate_package(tree, "GateBroken")
    W.record_stamps!(tree)
    @test first(run_items("@testitem \"before failed revision\" begin\n    @test true\nend\n")).passed
    @test !isempty(W.MODULES)
    broken = @lock W.Revise.revise_lock begin
        replace_file(source, "module GateBroken\nanswer( = 2\nend\n")
        W.apply_edits(tree)
    end
    @test startswith(broken, "Revise failed:")
    @test isempty(W.MODULES)
    @test W.HALF_REVISED[] === nothing  # a parse error changes no definition
    replace_file(source, "module GateBroken\nanswer() = 3\nend\n")
    @test W.apply_edits(tree) === nothing
    @test Base.invokelatest(gate_module.answer) == 3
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
            @test W.HALF_REVISED[] isa String
        finally
            replace_file(source, good)
            W.HALF_REVISED[] = nothing
            @test W.apply_edits(tree) === nothing
        end
    end
end

@testset "a lowering error after method deletion marks the daemon half-revised" begin
    tree = mktempdir()
    source, gate_module = load_gate_package(tree, "GateLowering")
    answer = Base.invokelatest(getproperty, gate_module, :answer)
    W.record_stamps!(tree)
    @lock W.Revise.revise_lock begin
        try
            replace_file(source, "module GateLowering\nanswer() = (1 = 2)\nend\n")
            broken = W.apply_edits(tree)
            @test startswith(broken, "Revise failed:")
            @test occursin("lowering returned an exception", broken)
            @test_throws MethodError Base.invokelatest(answer)
            @test W.HALF_REVISED[] isa String
        finally
            replace_file(source, "module GateLowering\nanswer() = 2\nend\n")
            W.HALF_REVISED[] = nothing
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
            @test W.HALF_REVISED[] isa String
        finally
            replace_file(source, replace(original, "INPUT = 1" => "INPUT = 2"))
            W.HALF_REVISED[] = nothing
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
    entry(id::Base.PkgId, line::String)::String = "[[deps.$(id.name)]]\n$line\nuuid = \"$(id.uuid)\"\n"
    write_manifest(pairs::Pair{Base.PkgId, String}...)::Int = write(manifest, "manifest_format = \"2.0\"\n" * join((entry(id, line) for (id, line) in pairs)))
    write_manifest(loaded => "git-tree-sha1 = \"a\"", unloaded => "path = \"one\"")
    installed = W.package_sources(manifest)
    @test W.dependency_problem(installed, manifest) === nothing
    write_manifest(loaded => "git-tree-sha1 = \"a\"", unloaded => "path = \"two\"")
    @test W.dependency_problem(installed, manifest) === nothing
    write_manifest(loaded => "git-tree-sha1 = \"b\"")
    @test W.dependency_problem(installed, manifest) == "loaded dependencies changed: TOML"
    write_manifest(loaded => "path = \"dev\"")
    @test W.dependency_problem(installed, manifest) == "loaded dependencies changed: TOML"
    write_manifest()
    @test isempty(W.package_sources(manifest))
    @test W.dependency_problem(installed, manifest) == "loaded dependencies changed: TOML"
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
