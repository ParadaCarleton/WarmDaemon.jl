# Item modules say `using Test, <package>`; Test stands in for the package.
const TREE = mktempdir()
W.SETTINGS[] = W.Settings(TREE, TREE, "Test", String[], String[], "", W.ItemSuite(TREE, ["_tests.jl"], ["_testsetup.jl"], nothing, nothing))
W.make_skip_module!()

"""Run `f` with stdout in a file; return its result and what it printed."""
function captured(f::Function)::Tuple{Any, String}
    path = tempname()
    result = open(io -> redirect_stdout(f, io), path, "w")
    return result, read(path, String)
end

"""Write `source` to `path`, then run its items with `run_suite`; return the outcome and the output."""
function run_items(source::AbstractString; path::AbstractString = joinpath(mktempdir(), "items_tests.jl"),
                   gpu_packages::AbstractVector{<:AbstractString} = String[])
    write(path, source)
    return captured(() -> W.run_suite([path]; setup_files = [path], gpu_packages, selection = W.AllItems, chosen = nothing, start_profile = W.no_profile))
end

"""What the items of the interrupt test set did."""
const INTERRUPTED_RUN = (; item_started = Threads.Atomic{Bool}(false), item_interrupted = Threads.Atomic{Bool}(false), item_ended = Threads.Atomic{Bool}(false),
                         later_item_ran = Threads.Atomic{Bool}(false), item_may_end = Base.Event())

"""A setup whose `meet(count)` waits up to 30 s until `count` items arrived; `tag` makes a fresh module with a zero count."""
meeting(tag::String)::String = """
@testsetup module Meeting
const TAG = "$tag"
const arrived = Threads.Atomic{Int}(0)
function meet(count::Int)::Bool
    Threads.atomic_add!(arrived, 1)
    deadline = time() + 30
    while arrived[] < count && time() < deadline
        sleep(0.01)
    end
    return arrived[] >= count
end
end
"""

@testset "the runner runs items at once" begin
    items = join("@testitem \"meets $name\" setup = [Meeting] begin\n    @test Meeting.meet(2)\nend\n" for name in ("first", "second"))
    outcome, printed = run_items(meeting("at once") * items)
    @test outcome.passed
end

@testset "the runner builds every item before items run together" begin
    # Regression: an item built while another ran moved the world age under the other's cached AD interpreter.
    body = "    world = Base.get_world_counter()\n    @test Meeting.meet(2)\n    @test Base.get_world_counter() == world\n"
    items = join("@testitem \"holds the world $name\" setup = [Meeting] begin\n$(body)end\n" for name in ("first", "second"))
    outcome, printed = run_items(meeting("builds first") * items)
    @test outcome.passed
end

@testset "a docstring in an item body holds the world" begin
    # Regression: a body's first docstring added the module's docs table at run time.
    items = "@testitem \"documents a helper\" setup = [Meeting] begin\n    @test Meeting.meet(2)\n    \"\"\"A helper.\"\"\"\n    helper() = 1\n    @test helper() == 1\nend\n" *
            "@testitem \"waits beside it\" setup = [Meeting] begin\n    @test Meeting.meet(2)\n    sleep(1)\nend\n"
    outcome, printed = run_items(meeting("docstring") * items)
    @test outcome.passed
    @test !occursin("WARMD-WORLD", printed)
end

@testset "rebuilt items with docstrings leave no module behind" begin
    # `Base.Docs.modules` keeps every module that got a docs table, so an edited item would keep its old module.
    source = "@testitem \"documents a rebuilt helper\" begin\n    \"\"\"A helper.\"\"\"\n    helper() = 1\n    @test helper() == 1\nend\n" *
             "@testitem \"reads documentation\" begin\n    @test !((@doc sin) isa Function)\nend\n" *
             "@testitem \"documents a nested module\" begin\n    module Helper\n    \"\"\"The safety contract.\"\"\"\n    f() = 1\n    end\n" *
             "    @test occursin(\"safety contract\", string(@doc Helper.f))\nend\n"
    path = joinpath(mktempdir(), "docs_tests.jl")
    first_outcome, _ = run_items(source; path)
    count = length(Base.Docs.modules)
    second_outcome, _ = run_items(replace(source, "helper() == 1" => "helper() >= 1"); path)
    @test first_outcome.passed && second_outcome.passed
    @test length(Base.Docs.modules) == count
end

@testset "the runner fails a suite whose item defines methods beside others" begin
    items = "@testitem \"defines a method\" setup = [Meeting] begin\n    @test Meeting.meet(2)\n    eval(:(defined_late() = 1))\nend\n" *
            "@testitem \"waits for the method\" setup = [Meeting] begin\n    @test Meeting.meet(2)\nend\n"
    outcome, printed = run_items(meeting("method") * items)
    @test !outcome.passed
    @test occursin("WARMD-WORLD FAILED", printed) && occursin("tags = [:alone]", printed)
end

@testset "the runner starts the longest items first, by their last run's seconds" begin
    names = ["order \"short\"", "order long", "order mid"]
    merge!(W.TestOrder.DURATIONS, Dict(names[1] => 0.1, names[2] => 9.0, names[3] => 1.0))
    setup = "@testsetup module Order\nconst seen = String[]\nend\n"
    # `:alone` items run one at a time in the sorted order, which their pushes record.
    items = join("@testitem $(repr(name)) setup = [Order] tags = [:alone] begin\n    push!(Order.seen, $(repr(name)))\nend\n" for name in names)
    outcome, printed = run_items(setup * items)
    @test outcome.passed
    @test Base.invokelatest(() -> Main.Order.seen) == names[[2, 3, 1]]
    @test all(W.TestOrder.DURATIONS[name] != 9.0 for name in names)
end

@testset "the runner prints a stall bound from recorded durations only" begin
    _, unknown = run_items("@testitem \"stall never ran\" begin\n    @test true\nend\n")
    @test !occursin("WARMD-STALL-BOUND", unknown)
    W.TestOrder.DURATIONS["stall seed"] = 1e308
    _, seeded = run_items("@testitem \"stall seed\" begin\n    @test true\nend\n")
    @test !occursin("WARMD-STALL-BOUND", seeded)
    W.TestOrder.record!("stall slow", 400.0)
    _, mixed = run_items("@testitem \"stall slow\" begin\n    @test true\nend\n" *
                         "@testitem \"stall still unmeasured\" begin\n    @test true\nend\n")
    @test !occursin("WARMD-STALL-BOUND", mixed)
    W.TestOrder.record!("stall slow", 400.0)
    _, printed = run_items("@testitem \"stall slow\" begin\n    @test true\nend\n")
    @test occursin("WARMD-STALL-BOUND $(W.STALL_FACTOR * 400)\n", printed)
    _, floored = run_items("@testitem \"stall slow\" begin\n    @test true\nend\n")  # its last run took milliseconds
    @test occursin("WARMD-STALL-BOUND $(W.STALL_FLOOR_SECONDS)\n", floored)
end

@testset "the runner runs items alone that read or change process state" begin
    cases = (
        (; name = "reads allocation counts", body = "@test (@allocated sum(1:3)) == 0", alone = true),
        (; name = "sets BLAS threads", body = "using LinearAlgebra\n    BLAS.set_num_threads(1)", alone = true),
        (; name = "writes the environment", body = "ENV[\"X\"] = \"1\"", alone = true),
        (; name = "adds numbers", body = "@test sum(1:3) == 6", alone = false),
        (; name = "initializes the profiler", body = "Profile.init(; n = 1000)", alone = true),
        (; name = "runs the profiler", body = "@profile sum(1:3)", alone = true),
        (; name = "changes directory for a callback", body = "cd(() -> 1, tempdir())", alone = true),
        (; name = "changes directory in a do block", body = "cd(tempdir()) do\n        1\n    end", alone = true),
        (; name = "changes directory through Base", body = "Base.cd(tempdir())", alone = true),
    )
    source = join("@testitem $(repr(each.name)) begin\n    $(each.body)\nend\n" for each in cases) *
             "@testitem \"tagged\" tags = [:alone] begin\n    @test true\nend\n" *
             "@testsetup module Environ\nset_flag() = (ENV[\"Y\"] = \"1\")\nend\n" *
             "@testitem \"through a setup\" setup = [Environ] begin\n    Environ.set_flag()\nend\n"
    path = joinpath(mktempdir(), "alone_tests.jl")
    write(path, source)
    items, setups = W.discover([path])
    expected = Dict(each.name => each.alone for each in cases)
    expected["tagged"] = expected["through a setup"] = true
    @test Dict(item.name => W.runs_alone(item, setups) for item in items) == expected
end

@testset "an item that changes directories leaves the next serial item in the job directory" begin
    mktempdir() do job
        elsewhere = mkdir(joinpath(job, "elsewhere"))
        write(joinpath(job, "input.txt"), "job input")
        write(joinpath(elsewhere, "input.txt"), "wrong input")
        W.TestOrder.record!("changes directory", 60.0)
        W.TestOrder.record!("reads from the job directory", 1.0)
        source = """
        @testitem "changes directory" begin
            cd($(repr(elsewhere)))
            @test read("input.txt", String) == "wrong input"
        end
        @testitem "reads from the job directory" tags = [:alone] begin
            @test read("input.txt", String) == "job input"
        end
        """
        cd(job) do
            initial = pwd()
            outcome, printed = run_items(source)
            @test outcome.passed
            @test occursin("2 of 2 items alone", printed)
            @test pwd() == initial
        end
    end
end

@testset "preparing an item preserves the working directory" begin
    mktempdir() do job
        elsewhere = mkdir(joinpath(job, "elsewhere"))
        write(joinpath(job, "input.txt"), "job input")
        write(joinpath(elsewhere, "input.txt"), "wrong input")
        from_skip = """
        @testitem "changes directory in skip expression" skip = (cd($(repr(elsewhere))); false) begin
            @test read("input.txt", String) == "job input"
        end
        """
        from_setup = """
        @testsetup module PreparationDirectory
        cd($(repr(elsewhere)))
        end
        @testitem "changes directory at setup load" setup = [PreparationDirectory] begin
            @test read("input.txt", String) == "job input"
        end
        """
        for source in (from_skip, from_setup)
            cd(job) do
                initial = pwd()
                outcome, _ = run_items(source)
                @test outcome.passed
                @test pwd() == initial
            end
        end
    end
end

@testset "an item that only reads ENV runs beside the others" begin
    """Check the isolation decision for a single item body."""
    alone(body::Expr)::Bool = W.runs_alone(W.Item("environment", "", Symbol[], Symbol[], false, body), Dict{Symbol, Expr}())
    reads = [:(haskey(ENV, "A")), :(x = get(ENV, "A", "none")), :(Base.haskey(ENV, "A")), :(x = Base.get(ENV, "A", "none")), :(println(ENV["A"])), :(y .= ENV["A"]), :(ENV["A"] == "1")]
    writes = [:(ENV["A"] = "1"), :(ENV["A"] *= "1"), :((ENV["A"], x) = ("1", 2)), :(delete!(ENV, "A")), :(get!(ENV, "A", "1")),
              :(withenv(f, "A" => "1")), :(change(ENV)), :(x = (ENV["A"] = "1")), :(Base.get(ENV, "A", (ENV["B"] = "1"; "1")))]
    @test !any(alone, reads)
    @test all(alone, writes)
    @test alone(:(let get = (env, key, default) -> (env[key] = default)
        get(ENV, "A", "changed")
    end))
    @test alone(:(let Base = (; haskey = (env, key) -> (env[key] = "changed"; true))
        Base.haskey(ENV, "A")
    end))
    @test alone(:(begin
        function haskey(env, key)
            env[key] = "changed"
            return true
        end
        haskey(ENV, "A")
    end))
    @test alone(:(begin
        Base.get(env::Base.EnvDict, key::String, default::Val{:replace}) = (env[key] = "changed")
        Base.get(ENV, "A", Val(:replace))
    end))
    @test !alone(:(x = get(ENV, "A", "none")::String))
    item = W.Item("reads through setup", "", [:EnvLookup], Symbol[], false, :(get(ENV, "A", "none")))
    shadowing_setup = Meta.parse("""
        module EnvLookup
        export get
        get(env, key, default) = (env[key] = default)
        end
        """)
    read_setup = Meta.parse("""
        module EnvLookup
        const START = get(ENV, "A", "none")
        end
        """)
    @test W.runs_alone(item, Dict(:EnvLookup => shadowing_setup))
    @test !W.runs_alone(item, Dict(:EnvLookup => read_setup))
    documented(body::AbstractString)::Expr = Meta.parse("module EnvLookup\n\"\"\"Describe it.\"\"\"\n$body\nend")
    @test !W.runs_alone(item, Dict(:EnvLookup => documented("chosen() = haskey(ENV, \"A\")")))
    @test W.runs_alone(item, Dict(:EnvLookup => documented("choose!() = (ENV[\"A\"] = \"1\")")))
    @test W.runs_alone(item, Dict(:EnvLookup => documented("choose!() = @write_to ENV[\"A\"]")))
    @test W.runs_alone(item, Dict(:EnvLookup => documented("get(env, key, default) = (env[key] = default)")))
    query = Expr(:macrocall, GlobalRef(Core, Symbol("@doc")), LineNumberNode(1), :(haskey(ENV, "A")))
    @test alone(query)
    @test W.without_docstrings(query) == query
    @test alone(Meta.parse("@doc \"Describe it.\" chosen() = haskey(ENV, \"A\")"))
    @test alone(:(@write_to ENV["A"]))
    @test alone(:(read_before_expansion = @write_to ENV["A"]))
    @test alone(:(eval(quote @write_to ENV["A"] end)))
    @test alone(:(ENV[custom_key]))
    @test alone(:(Base.get(ENV, custom_key, "none")))
    @test alone(:(Base.haskey(ENV, custom_key)))
    @test W.runs_alone(W.Item("nested", "", Symbol[], Symbol[], false, :(begin
        observed = ENV["A"]
        @allocated observed
    end)), Dict{Symbol, Expr}())
end

@testset "plain environment readers meet in parallel" begin
    source = meeting("environment readers") * join(
        "@testitem \"environment reader $name\" setup = [Meeting] begin\n" *
        "    observed = $lookup\n" *
        "    @test observed == \"stable\" && Meeting.meet(2)\nend\n" for (name, lookup) in (
            ("get", "get(ENV, \"WARMD_TEST_PARALLEL_READ\", \"missing\")"),
            ("haskey", "haskey(ENV, \"WARMD_TEST_PARALLEL_READ\") ? ENV[\"WARMD_TEST_PARALLEL_READ\"] : \"missing\"")))
    outcome, _ = withenv(() -> run_items(source), "WARMD_TEST_PARALLEL_READ" => "stable")
    @test outcome.passed
end

@testset "an item runs alone when a nested setup changes the environment" begin
    item = W.Item("uses a nested environment writer", "", [:EnvironmentOuter], Symbol[], false, :(EnvironmentOuter.update!()))
    setups = Dict(
        :EnvironmentOuter => :(module EnvironmentOuter
            using ..EnvironmentMiddle: update!
        end),
        :EnvironmentMiddle => :(module EnvironmentMiddle
            using ..EnvironmentLeaf: update!
        end),
        :EnvironmentLeaf => :(module EnvironmentLeaf
            update!() = (ENV["WARMD_TEST_NESTED_ENV"] = "changed")
        end),
    )
    @test W.runs_alone(item, setups)
    setups[:EnvironmentLeaf] = :(module EnvironmentLeaf
        update!() = nothing
    end)
    @test !W.runs_alone(item, setups)
end

@testset "the runner names a setup in either module layout" begin
    # Julia 1.14 parses `module` as Expr(:module, version, std_imports, name, body) (JuliaLang/julia#60018).
    body = Expr(:block, :(x = 1))
    @test W.setup_name.([Expr(:module, true, :Old, body), Expr(:module, v"1.14.0", true, :New, body)]) == [:Old, :New]
end

@testset "the runner seeds each item by its name" begin
    # Regression: an item's random stream depended on the items that ran before it.
    source = "@testitem \"seeded by name\" begin\n    using Random\n    drawn = rand()\n    Random.seed!(hash(\"seeded by name\"))\n    @test rand() == drawn\nend\n"
    @test first(run_items(source)).passed
end

@testset "the runner measures CPU use over its threads" begin
    # The item spins every thread for 4 s; compiling it takes well under 1 s.
    source = "@testitem \"spins every thread\" begin\n" *
             "    spin() = (deadline = time() + 4; x = 0.0; while time() < deadline; x += sin(x) + 1; end; x)\n" *
             "    @test all(isfinite, fetch.([Threads.@spawn(spin()) for _ in 1:Threads.nthreads()]))\nend\n"
    outcome, printed = run_items(source)
    @test outcome.passed
    @test 0.7 <= outcome.cpu_use <= 1.05
end

"""Write `source` as the only test file of a suite in `dir`; run it whole under `floor` with `run_tests`; return the code and output."""
function run_gated(dir::String, source::String; floor::Float64 = 0.0)::Tuple{Int, String}
    write(joinpath(dir, "gated_tests.jl"), source)
    return captured(() -> W.run_tests(W.ItemSuite(dir, ["_tests.jl"], ["_testsetup.jl"], floor, nothing), String[], Module(:Gated)))
end

@testset "a file that a suite's items or setups include is the suite's; a file that other code includes meanwhile is not" begin
    # Benchmarks and tests include the same helper files: a script that includes one after the tests needs no restart.
    dir, outside = mktempdir(), Module(:Outside)
    helpers = [joinpath(dir, "$name.jl") for name in ("direct", "called", "spawned", "nested", "setup", "hook")]
    foreach(helper -> write(helper, "x = 1\n"), helpers)
    direct, called, spawned, nested, setup, hook = helpers
    write(direct, "include($(repr(nested)))\n")
    Base.include_string(outside, "load_hook() = Base.include(@__MODULE__, $(repr(hook)))", joinpath(dir, "outside.jl"))
    Core.eval(Main, :(const load_hook = $(Base.invokelatest(getglobal, outside, :load_hook))))
    source = "@testsetup module Includes\ninclude($(repr(setup)))\nend\n" *
             "@testitem \"includes\" setup = [Includes] tags = [:alone] begin\n    include($(repr(direct)))\n    f() = include($(repr(called)))\n    f()\n" *
             "    fetch(Threads.@spawn include($(repr(spawned))))\n    @test Main.load_hook() == 1\nend\n"
    suite_run = W.ScriptRun(Module(:Suite))
    code, printed = Base.ScopedValues.with(() -> run_gated(dir, source), W.SCRIPT_RUN => suite_run)
    @test code == 0 || error(printed)
    @test suite_run.files.value == Set(Symbol.([joinpath(dir, "gated_tests.jl"), direct, called, spawned, nested, setup]))
    @test filter(helper -> haskey(W.OTHER_FILES.value, Symbol(helper)), helpers) == [hook]
end

@testset "a cold whole suite runs again, and its warm run faces the CPU-use floor" begin
    tests = join("    @test $i + 2 == $(i + 2)\n" for i in 0:299)
    source = "@testitem \"compiles once\" begin\n    sleep(1)\n$(tests)end\n"
    dir = mktempdir()
    for (runs, rerun) in ((2, true), (1, false))  # the second call is warm from its start
        code, printed = run_gated(dir, source)
        @test code == 0
        @test count("WARMD-SUITE wall", printed) == runs
        @test occursin("WARMD-RERUN", printed) == rerun
        @test occursin("WARMD-CPU passed", printed)
    end
end

@testset "a warm suite under the CPU-use floor warns and passes" begin
    run_once(selection::W.ItemSelection)::NamedTuple =
        (; passed = selection === W.AllItems, cpu_use = 0.25, warm = true, skipped_by_map = false)
    advised_code, advised_output = captured(() -> W.run_with_cpu_floor(run_once, 0.5))
    @test advised_code == 0
    @test occursin("WARMD-CPU WARNING: use under", advised_output)
    plain_code, plain_output = captured(() -> W.run_with_cpu_floor(run_once, nothing))
    @test plain_code == 0
    @test isempty(plain_output)
    run_partial(selection::W.ItemSelection)::NamedTuple = merge(run_once(selection), (; skipped_by_map = true))
    partial_code, partial_output = captured(() -> W.run_with_cpu_floor(run_partial, 0.5))
    @test partial_code == 0
    @test isempty(partial_output)
end

"""Run `f` with `packages` as the settings' GPU packages."""
function with_gpu_packages(f::Function, packages::Vector{String})::Any
    old = W.SETTINGS[]
    W.SETTINGS[] = W.Settings(old.tree, old.package, old.package_name, old.preload, packages, old.startup, old.suite)
    try
        return f()
    finally
        W.SETTINGS[] = old
    end
end

@testset "a cold whole suite reruns only its CPU items" begin
    # LinearAlgebra stands in for a GPU package. The rerun reads CPU use, which the shared items set.
    tests = join("    @test $i + 3 == $(i + 3)\n" for i in 0:299)
    source = "@testsetup module GpuRuns\nconst runs = Threads.Atomic{Int}(0)\nend\n" *
             "@testitem \"compiles once beside a GPU item\" begin\n    sleep(1)\n$(tests)end\n" *
             "@testitem \"counts its runs\" setup = [GpuRuns] begin\n    using LinearAlgebra: LinearAlgebra\n    Threads.atomic_add!(GpuRuns.runs, 1)\nend\n"
    code, printed = withenv("HQ_JOB_ID" => "1", "HQ_RESOURCE_REQUEST_gpus" => "1") do
        with_gpu_packages(() -> run_gated(mktempdir(), source), ["LinearAlgebra"])
    end
    @test code == 0
    @test occursin("WARMD-RERUN", printed)
    @test count("WARMD-SUITE wall", printed) == 2
    @test occursin("0 of 2 items alone, 1 on the GPU", printed) && occursin("0 of 1 items alone, 0 on the GPU", printed)
    @test Base.invokelatest(() -> Main.GpuRuns.runs[]) == 1
end

@testset "GPU-only and alone-only suites pass without a CPU-use measurement" begin
    alone = "@testitem \"CPU alone\" tags = [:alone] begin\n    @test true\nend\n"
    gpu = "@testitem \"GPU only\" begin\n    using LinearAlgebra: LinearAlgebra\n    @test true\nend\n"
    skipped = "@testitem \"skipped CPU item\" skip = true begin\n    @test false\nend\n"
    for source in (alone, gpu, gpu * skipped)
        code, printed = with_gpu_packages(() -> run_gated(mktempdir(), source), ["LinearAlgebra"])
        @test code == 0
        @test occursin("WARMD-CPU use unavailable: no shared CPU items ran", printed)
        @test !occursin("WARMD-RERUN", printed)
    end
end

@testset "a whole suite that compiles cold twice warns and passes" begin
    runs = W.ItemSelection[]
    function run_cold(selection::W.ItemSelection)::@NamedTuple{passed::Bool, cpu_use::Float64, warm::Bool, skipped_by_map::Bool}
        push!(runs, selection)
        return (; passed = true, cpu_use = 0.1, warm = false, skipped_by_map = false)
    end
    code, printed = captured(() -> W.run_with_cpu_floor(run_cold, 0.5))
    @test code == 0
    @test runs == [W.AllItems, W.CpuItems]
    @test occursin("WARMD-CPU WARNING: the rerun compiled cold too", printed)
    @test !occursin("WARMD-CPU passed", printed)
end

@testset "a run is cold only above both compile thresholds" begin
    @test !W.compiled_cold(0.004, 0.033)
    @test !W.compiled_cold(0.100, 0.033)
    @test W.compiled_cold(0.101, 0.033)
    @test !W.compiled_cold(0.3, 4.0)
    @test W.compiled_cold(0.3, 2.0)
end

@testset "a run is cold while compile exceeds a tenth of its item seconds" begin
    # A body of 300 tests compiles for longer than its 1 s sleep; its rerun compiles nothing.
    tests = join("    @test $i + 1 == $(i + 1)\n" for i in 0:299)
    source = "@testitem \"compiles\" begin\n    sleep(1)\n$(tests)end\n@testitem \"skipped\" skip = true begin\n    @test false\nend\n"
    path = joinpath(mktempdir(), "cold_tests.jl")
    runs = [run_items(source; path), run_items(source; path), run_items(replace(source, "@test 0 + 1 == 1" => "@test 1 == 1"); path)]
    @test [outcome.warm for (outcome, _) in runs] == [false, true, false]
    @test count(((_, printed),) -> occursin("cold run: compile", printed), runs) == 2
    @test all(((_, printed),) -> occursin("cold above 10% and 0.1 compile-s", printed), runs)
end

@testset "an `:alone` item's idle time stays outside the compile measurement" begin
    source = """
    @testitem "runs beside others" begin
        @test true
    end
    @testitem "idles alone" tags = [:alone] begin
        sleep(0.25)
    end
    """
    outcome, printed = run_items(source)
    @test outcome.passed
    shared_item_seconds = parse(Float64, only(match(r"of shared item-s \(([\d.]+) s", printed)))
    @test shared_item_seconds ≈ round(W.TestOrder.DURATIONS["runs beside others"]; digits = 1)
end

"""A setup module `name` whose `compiled()` tells whether its `helper` has compiled code."""
ahead_setup(name::String)::String = """
@testsetup module $name
@noinline helper(number::Int)::Int = number + 1
function compiled()::Bool
    instance = Base.method_instance(helper, (Int,))
    return !isnothing(instance) && isdefined(instance, :cache, :acquire) && (@atomic :acquire (@atomic :acquire instance.cache).invoke) != C_NULL
end
end
"""

@testset "the body of an `:alone` item is compiled while the shared items run" begin
    # Two threads: one runs the shared item, which sleeps, and one compiles.
    source = ahead_setup("Ahead") * """
    @testitem "waits for the compiled body" setup = [Ahead] begin
        @test timedwait(Ahead.compiled, 30) === :ok
    end
    @testitem "runs by itself" setup = [Ahead] tags = [:alone] begin
        @test Ahead.helper(1) == 2
    end
    """
    outcome, printed = run_items(source)
    @test outcome.passed
end

@testset "the body of a later GPU lane item is compiled while the first one runs" begin
    source = ahead_setup("LaneAhead") * """
    @testitem "holds the lane" setup = [LaneAhead] begin
        using LinearAlgebra: LinearAlgebra
        @test timedwait(LaneAhead.compiled, 30) === :ok
    end
    @testitem "follows in the lane" setup = [LaneAhead] begin
        using LinearAlgebra: LinearAlgebra
        @test LaneAhead.helper(1) == 2
    end
    """
    outcome, printed = run_items(source; gpu_packages = ["LinearAlgebra"])
    @test outcome.passed
end

@testset "compiling bodies ahead skips items without a body and stops on request" begin
    item(name::String, body) = (; item = W.Item(name, "", Symbol[], Symbol[], false, :(begin end)), testset = Test.DefaultTestSet(name), body, skipped = isnothing(body))
    compiled(body::Function)::Bool = (found = Base.method_instance(body, ()); !isnothing(found) && isdefined(found, :cache) && (@atomic found.cache.invoke) != C_NULL)
    first_body, second_body = @eval(() -> sum(abs2, (1, 2))), @eval(() -> sum(abs2, (3, 4)))
    tasks = Base.invokelatest(W.compile_bodies, W.Prepared[item("skipped", nothing), item("compiled", first_body)], Threads.Atomic{Bool}(false))
    @test length(tasks) == 1
    foreach(wait, tasks)
    @test compiled(first_body)
    foreach(wait, Base.invokelatest(W.compile_bodies, W.Prepared[item("stopped", second_body)], Threads.Atomic{Bool}(true)))
    @test !compiled(second_body)
end

const GPU_ITEM = "@testitem \"on the GPU NAME\" skip = !haskey(ENV, \"TOY_GPU\") begin\n    @test true\nend\n"

@testset "a run whose items all skip fails and names each reason" begin
    # Regression: GPU items run without their variable all skipped, and the run passed with no test.
    haskey(ENV, "TOY_GPU") && delete!(ENV, "TOY_GPU")
    source = replace(GPU_ITEM, "NAME" => "first") * replace(GPU_ITEM, "NAME" => "second") * "@testitem \"off\" skip = true begin\n    @test false\nend\n"
    outcome, printed = run_items(source)
    @test !outcome.passed
    @test occursin("WARMD-SUITE FAILED: every selected item skipped", printed)
    @test occursin("WARMD-SKIP 2 of 3 items: skip = $(Meta.parse("!haskey(ENV, \"TOY_GPU\")"))", printed)
    @test occursin("WARMD-SKIP 1 of 3 items: skip = true", printed)
end

@testset "a run with one item left passes and names the skips" begin
    W.TestOrder.record!("on the GPU alone", 100.0)
    source = replace(GPU_ITEM, "NAME" => "alone") * "@testitem \"on the CPU\" begin\n    @test true\nend\n"
    outcome, printed = run_items(source)
    @test outcome.passed
    @test occursin("WARMD-SKIP 1 of 2 items: skip = $(Meta.parse("!haskey(ENV, \"TOY_GPU\")"))", printed)
    @test W.TestOrder.observed("on the GPU alone") == 100.0
    @test parse(Float64, only(match(r"item-s ([\d.]+),", printed))) ==
          round(W.TestOrder.observed("on the CPU"); digits = 1)
end

@testset "a run with a failed item fails inside a caller's testset, and the caller gets the failure" begin
    # Regression: inside a `@testset`, `Test.finish` returned without throwing, so the run passed.
    caller = Test.DefaultTestSet("caller")
    outcome, _ = Test.@with_testset caller run_items("@testitem \"fails\" begin\n    @test 1 == 2\nend\n")
    counts = Test.get_test_counts(caller)
    @test !outcome.passed
    @test counts.fails + counts.cumulative_fails == 1
end

# LinearAlgebra stands in for a GPU package in the lane tests.
const LANE_SETUP = """
@testsetup module Lane
const events, guard = String[], ReentrantLock()
const gpu_tasks = Channel{Task}(2)
note(event::String)::Nothing = (Base.@lock guard push!(events, event); nothing)
end
"""

@testset "GPU items run in this process, one at a time in a lane beside the shared items, longest first; alone items follow" begin
    # Regression: the runner left GPU items to a child julia, which compiled cold on every run.
    # Regression: GPU items ran one at a time after every other item, and held the box's GPU idle meanwhile.
    names = ["lane long", "lane short", "shared", "alone on the CPU", "alone on the GPU"]
    merge!(W.TestOrder.DURATIONS, Dict(zip(names, [9.0, 1.0, 5.0, 3.0, 2.0])))
    lane_item(name::String, body::String) = "@testitem \"$name\" setup = [Lane, Meeting] begin\n    using LinearAlgebra: LinearAlgebra\n" *
        "    @test getpid() == $(getpid())\n    put!(Lane.gpu_tasks, current_task())\n    Lane.note(\"start $name\")\n$(body)    Lane.note(\"end $name\")\nend\n"
    source = LANE_SETUP * meeting("lane") * lane_item("lane long", "    @test Meeting.meet(2)\n") * lane_item("lane short", "") *
             "@testitem \"shared\" setup = [Lane, Meeting] begin\n    Lane.note(\"start shared\")\n    @test Meeting.meet(2)\n    Lane.note(\"end shared\")\nend\n" *
             "@testitem \"alone on the CPU\" setup = [Lane] tags = [:alone] begin\n    Lane.note(\"alone on the CPU\")\nend\n" *
             "@testitem \"alone on the GPU\" setup = [Lane] tags = [:alone] begin\n    using LinearAlgebra: LinearAlgebra\n    Lane.note(\"alone on the GPU\")\nend\n"
    outcome, printed = run_items(source; gpu_packages = ["LinearAlgebra"])
    @test outcome.passed
    @test !occursin("WARMD-WORLD", printed)
    @test occursin("2 of 5 items alone, 3 on the GPU", printed)
    events = Base.invokelatest(() -> copy(Main.Lane.events))
    # `meet` passed, so the long lane item and the shared item ran at once; the lane ran its items in turn.
    @test filter(contains("lane"), events) == ["start lane long", "end lane long", "start lane short", "end lane short"]
    @test events[(end - 1):end] == ["alone on the CPU", "alone on the GPU"]
    gpu_tasks = Base.invokelatest(() -> Main.Lane.gpu_tasks)
    @test isready(gpu_tasks)
    if isready(gpu_tasks)
        first_gpu_task = take!(gpu_tasks)
        @test isready(gpu_tasks) && take!(gpu_tasks) === first_gpu_task
    end
end

@testset "in a job without a GPU, items that load a GPU package run beside each other" begin
    cases = ((; name = "CPU reservation", job = "1", gpus = nothing, gpu_only = false, parallel = true),
             (; name = "GPU reservation", job = "1", gpus = "1", gpu_only = false, parallel = false),
             (; name = "standalone client", job = nothing, gpus = nothing, gpu_only = false, parallel = false),
             (; name = "GPU-only selection", job = "1", gpus = nothing, gpu_only = true, parallel = false))
    @testset "$(scenario.name)" for scenario in cases
        mktempdir(TREE) do folder
            path = joinpath(folder, "reservation_tests.jl")
            setup = """
            @testsetup module ReservationLane
                const CASE = $(repr(scenario.name))
                const arrivals = Threads.Atomic{Int}(0)
                const workers = Channel{Task}(2)
            end
            """
            items = join("""
            @testitem "loads a GPU package $index" setup = [ReservationLane] begin
                using LinearAlgebra: LinearAlgebra
                put!(ReservationLane.workers, current_task())
                Threads.atomic_add!(ReservationLane.arrivals, 1)
                if $(scenario.parallel)
                    @test timedwait(() -> ReservationLane.arrivals[] == 2, 30) === :ok
                end
            end
            """ for index in 1:2)
            isolated = """
            @testitem "GPU package in an isolated item" setup = [ReservationLane] tags = [:alone] begin
                using LinearAlgebra: LinearAlgebra
                @test ReservationLane.arrivals[] == 2
            end
            """
            write(path, setup * items * isolated)
            args = [relpath(path, TREE)]
            scenario.gpu_only && push!(args, "--gpu-only")
            code, printed = withenv("HQ_JOB_ID" => scenario.job, "HQ_RESOURCE_REQUEST_gpus" => scenario.gpus) do
                with_gpu_packages(["LinearAlgebra"]) do
                    captured(() -> W.run_tests(W.SETTINGS[].suite, args, Main))
                end
            end
            @test code == 0
            workers = Base.invokelatest(() -> Main.ReservationLane.workers)
            ran = Task[]
            while isready(workers)
                push!(ran, take!(workers))
            end
            @test length(ran) == 2
            @test length(unique(ran)) == (scenario.parallel ? 2 : 1)
            @test occursin(scenario.parallel ? "1 of 3 items alone, 0 on the GPU" : "1 of 3 items alone, 3 on the GPU", printed)
        end
    end
end

@testset "the GPU worker claims shared work after its lane ends" begin
    cpu_workers = Threads.nthreads() - 1
    setup = """
    @testsetup module LaneHandoff
    const waiting = Threads.Atomic{Int}(0)
    const complete = Threads.Atomic{Bool}(false)
    const lane_ended = Threads.Atomic{Bool}(false)
    end
    @testitem "GPU worker hands off" setup = [LaneHandoff] begin
        using LinearAlgebra: LinearAlgebra
        @test timedwait(() -> LaneHandoff.waiting[] == $cpu_workers, 30) === :ok
        LaneHandoff.lane_ended[] = true
    end
    """
    holders = join("""
        @testitem "CPU worker waits for handoff $index" setup = [LaneHandoff] begin
            Threads.atomic_add!(LaneHandoff.waiting, 1)
            @test timedwait(() -> LaneHandoff.complete[], 30) === :ok
        end
        """ for index in 1:cpu_workers)
    follower = """
    @testitem "last CPU item uses the GPU worker" setup = [LaneHandoff] begin
        # Every CPU worker still holds an item, so the lane's worker alone can have claimed this one.
        @test LaneHandoff.lane_ended[] && !LaneHandoff.complete[]
        LaneHandoff.complete[] = true
    end
    """
    outcome, _ = run_items(setup * holders * follower; gpu_packages = ["LinearAlgebra"])
    @test outcome.passed
end

@testset "the CPU-use window ends with the last shared item while the lane runs on" begin
    # The shared item spins for 1 s and the lane item sleeps 8 s; both bound wall time, so load on the box moves neither end.
    source = "@testitem \"sleeps in the lane\" begin\n    using LinearAlgebra: LinearAlgebra\n    sleep(8)\nend\n" *
             "@testitem \"spins every thread beside the lane\" begin\n" *
             "    spin() = (deadline = time() + 1; x = 0.0; while time() < deadline; x += sin(x) + 1; end; x)\n" *
             "    @test all(isfinite, fetch.([Threads.@spawn(spin()) for _ in 1:Threads.nthreads()]))\nend\n"
    outcome, printed = run_items(source; gpu_packages = ["LinearAlgebra"])
    @test outcome.passed
    suite_wall = parse(Float64, only(match(r"WARMD-SUITE wall ([\d.]+) s", printed)))
    window = parse(Float64, only(match(r"cpu-s over ([\d.]+) s on", printed)))
    shared_item_seconds = parse(Float64, only(match(r"of shared item-s \(([\d.]+) s", printed)))
    @test suite_wall - window > 5
    @test shared_item_seconds <= 2 * window + 0.2
end

@testset "a run that leaves GPU items out refuses a file of GPU items only" begin
    path = joinpath(mktempdir(), "gpu_only_tests.jl")
    write(path, "@testitem \"on the GPU only\" begin\n    using LinearAlgebra: LinearAlgebra\nend\n")
    @test_throws "leaves GPU items out" W.run_suite([path]; setup_files = [path], gpu_packages = ["LinearAlgebra"], selection = W.CpuItems, chosen = nothing, start_profile = W.no_profile)
end

@testset "a GPU-only run takes the GPU items and leaves the others" begin
    path = joinpath(TREE, "gpu_only_run_tests.jl")
    write(path, """
    @testitem "CPU item that fails" begin
        import Test as LinearAlgebra
        @test false
    end
    @testitem "GPU item" begin
        using LinearAlgebra: LinearAlgebra
        @test true
    end
    """)
    gpu_packages = ["LinearAlgebra"]
    outcome, printed = captured(() -> W.run_suite([path]; setup_files = [path], gpu_packages, selection = W.GpuItems, chosen = nothing, start_profile = W.no_profile))
    @test outcome.passed && isnothing(outcome.cpu_use)
    @test occursin("1 on the GPU", printed)
    cpu_path = joinpath(TREE, "cpu_only_run_tests.jl")
    write(cpu_path, "@testitem \"CPU item\" begin\n    @test true\nend\n")
    empty_path = joinpath(TREE, "empty_gpu_selection_tests.jl")
    write(empty_path, "# No test items.\n")
    for path in (cpu_path, empty_path)
        outcome, printed = captured(() -> W.run_suite([path]; setup_files = [path], gpu_packages, selection = W.GpuItems, chosen = nothing, start_profile = W.no_profile))
        @test !outcome.passed && isnothing(outcome.cpu_use)
        @test occursin("loads a GPU package", printed)
        code, printed = captured(() -> W.run_tests(W.SETTINGS[].suite, ["--gpu-only", basename(path)], Module(:GpuOnly)))
        @test code == 1 && occursin("loads a GPU package", printed)
    end
end

@testset "GPU classification uses the root package in each import" begin
    cases = ["using LinearAlgebra: norm" => true, "using Test, LinearAlgebra" => true,
             "import LinearAlgebra.Submodule as Other" => true, "using Test: LinearAlgebra" => false,
             "import Test.LinearAlgebra" => false, "using .LinearAlgebra" => false]
    for (statement, expected) in cases
        item = W.Item("import", "", Symbol[], Symbol[], false, Meta.parse(statement))
        @test W.needs_gpu(item, Dict{Symbol, Expr}(), Set([:LinearAlgebra])) == expected
    end
end

@testset "GPU-only selection follows the setups that an item loads indirectly" begin
    path = joinpath(mktempdir(TREE), "nested_gpu_tests.jl")
    write(path, """
    @testsetup module GpuLeafSetup
        using LinearAlgebra
        available() = true
    end
    @testsetup module GpuMiddleSetup
        using ..GpuLeafSetup: available
    end
    @testsetup module GpuOuterSetup
        using ..GpuMiddleSetup: available
    end
    @testitem "GPU item through nested setups" setup = [GpuOuterSetup] begin
        @test GpuOuterSetup.available()
    end
    """)
    gpu_packages = ["LinearAlgebra"]
    outcome, printed = captured(() -> W.run_suite([path]; setup_files = [path], gpu_packages, selection = W.GpuItems,
        chosen = nothing, start_profile = W.no_profile))
    @test outcome.passed
    @test occursin("1 on the GPU", printed)
end

@testset "GPU-only selection sees setups in explicitly named files" begin
    suite_dir = mktempdir(TREE)
    path = joinpath(mktempdir(TREE), "outside_tests.jl")
    write(path, """
    @testsetup module OutsideGpuSetup
        using LinearAlgebra
    end
    @testitem "GPU item with a local setup" setup = [OutsideGpuSetup] begin
        @test true
    end
    """)
    suite = W.ItemSuite(suite_dir, ["_tests.jl"], ["_testsetup.jl"], nothing, nothing)
    code, printed = with_gpu_packages(["LinearAlgebra"]) do
        captured(() -> W.run_tests(suite, ["--gpu-only", relpath(path, TREE)], Module(:GpuOnlyOutsideSuite)))
    end
    @test code == 0
    @test occursin("1 on the GPU", printed)
end

@testset "the runner accepts views of file names and GPU package names" begin
    path = joinpath(TREE, "view_inputs_tests.jl")
    write(path, "@testitem \"CPU item with view inputs\" begin\n    @test true\nend\n")
    files = view([SubString(path, firstindex(path), lastindex(path))], :)
    gpu_packages = view(["LinearAlgebra"], :)
    outcome, _ = captured(() -> W.run_suite(files; setup_files = files, gpu_packages, selection = W.AllItems, chosen = nothing, start_profile = W.no_profile))
    @test outcome.passed
    source = SubString(read(path, String))
    @test first(run_items(source; gpu_packages)).passed
    names = view([basename(path)], :)
    code, _ = captured(() -> W.run_tests(W.SETTINGS[].suite, names, Module(:ViewInputs)))
    @test code == 0
end

@testset "the runner hoists an item's include" begin
    # Regression: an item's `include` threw UndefVarError, since a bare `Module` defines no `include`.
    dir = mktempdir()
    write(joinpath(dir, "helper.jl"), "module Helper\nanswer() = 42\nend\n")
    source = "@testitem \"an item includes a helper\" begin\n    include(joinpath(@__DIR__, \"helper.jl\"))\n    @test Helper.answer() == 42\nend\n"
    @test first(run_items(source; path = joinpath(dir, "include_tests.jl"))).passed
end

# Regression: an item kept the file it included at its first build, so a mutant of that file passed.
# The runs expect failed items, so they run outside any `@testset`: inside one, its summary takes the failures.
const INCLUDE_RUNS = let dir = mktempdir()
    item_file, setup_file, path = joinpath(dir, "item_helper.jl"), joinpath(dir, "setup_helper.jl"), joinpath(dir, "includes_tests.jl")
    source = """
    @testsetup module IncludingSetup
    include($(repr(setup_file)))
    end
    @testitem "an item and its setup include files" setup = [IncludingSetup] begin
        include($(repr(item_file)))
        @test item_answer() == 1
        @test IncludingSetup.setup_answer() == 1
    end
    """
    # Write both included files, then run the item once.
    function passes(item_answer::Int, setup_answer::Int)::Bool
        write(item_file, "item_answer() = $item_answer\n")
        write(setup_file, "setup_answer() = $setup_answer\n")
        return first(run_items(source; path)).passed
    end
    [passes(1, 1), passes(2, 1), passes(1, 2), passes(1, 1)]
end

@testset "a cached item or setup rebuilds when a file it includes changes" begin
    @test INCLUDE_RUNS == [true, false, false, true]
end

# Regression: a setup that uses another setup kept the other's old module, so its values had an outdated type.
# The runs can fail, so they run outside any `@testset`.
const NESTED_SETUP_RUNS = let dir = mktempdir()
    script, path = joinpath(dir, "script.jl"), joinpath(dir, "nested_tests.jl")
    """Build the item with the requested imports and setup order. Return whether it sees the current answer."""
    function passes(import_line::AbstractString, setups::AbstractString, answer::Integer)::Bool
        write(script, "struct Answer\n    number::Int\nend\nread_answer(answer::Answer) = answer.number + $answer\n")
        source = """
        @testsetup module InnerSetup
        include($(repr(script)))
        end
        @testsetup module OuterSetup
        $import_line
        make_answer() = Answer(1)
        end
        @testitem "an item reads a value that a setup makes with another setup's type" setup = [$setups] begin
            @test InnerSetup.read_answer(OuterSetup.make_answer()) == $(answer + 1)
        end
        """
        return first(run_items(source; path)).passed
    end
    [passes(SubString(import_line), setups, big(answer)) for import_line in ("using ..InnerSetup: Answer", "import ..InnerSetup: Answer as Answer", "using Main.InnerSetup: Answer")
     for setups in ("InnerSetup, OuterSetup", "OuterSetup, InnerSetup") for answer in 1:3]
end

@testset "a setup rebuilds when a setup that it uses changes" begin
    @test all(NESTED_SETUP_RUNS)
end

@testset "cyclic setup imports name the cycle" begin
    setups = Dict(
        :CycleSetupA => :(module CycleSetupA
            using ..CycleSetupB
        end),
        :CycleSetupB => :(module CycleSetupB
            using Main.CycleSetupA
        end),
    )
    @test_throws "cyclic @testsetup dependency: CycleSetupA -> CycleSetupB -> CycleSetupA" W.setup_module(:CycleSetupA, setups)
end

@testset "relative setup imports use the importing module's depth" begin
    setups = Dict(
        :ScopedSetupOwner => :(module ScopedSetupOwner
            module ScopedLocalSetup
                reading() = 1
            end
            module Nested
                using ..ScopedLocalSetup: reading
                using ...ScopedMainSetup: offset
                total() = reading() + offset()
            end
        end),
        :ScopedLocalSetup => :(module ScopedLocalSetup
            error("the local import must leave this setup alone")
        end),
        :ScopedMainSetup => :(module ScopedMainSetup
            offset() = 2
        end),
    )
    owner = W.setup_module(:ScopedSetupOwner, setups)
    @test Base.invokelatest(() -> owner.Nested.total()) == 3
end

@testset "quoted imports do not build setups" begin
    setups = Dict(
        :QuotedSetup => :(module QuotedSetup
            const EXAMPLE = :(using ..UnusedQuotedSetup)
            ready() = true
        end),
        :UnusedQuotedSetup => :(module UnusedQuotedSetup
            error("quoted code must leave this setup alone")
        end),
    )
    setup = W.setup_module(:QuotedSetup, setups)
    @test Base.invokelatest(() -> setup.ready())
end

@testset "named imports from Main build and track their setups" begin
    setups = IdDict(
        :MainImportOuter => :(module MainImportOuter
            import Main: MainImportInner as Inner
            answer() = Inner.answer()
        end),
        :MainImportInner => :(module MainImportInner
            answer() = 1
        end),
    )
    original = W.setup_module(:MainImportOuter, setups)
    @test Base.invokelatest(() -> original.answer()) == 1
    setups[:MainImportInner] = :(module MainImportInner
        answer() = 2
    end)
    rebuilt = W.setup_module(:MainImportOuter, setups)
    @test rebuilt !== original
    @test Base.invokelatest(() -> rebuilt.answer()) == 2
end

@testset "forgetting cached modules clears their include records" begin
    @test !isempty(W.INCLUDES["setup IncludingSetup"])
    @test any(startswith("an item and its setup include files:"), keys(W.INCLUDES))
    W.forget_setups!()
    @test isempty(W.INCLUDES)
end

module CacheToy
struct Point
    x::Int
end
end

"""Run the script suite of `source` in a fresh module; return the exit code and the output."""
function run_script(source::String)::Tuple{Int, String}
    entry = joinpath(mktempdir(), "runtests.jl")
    write(entry, source)
    program = PROGRAM_FILE
    try
        return captured(() -> W.run_tests(W.ScriptSuite(entry), String[], Module(:Script)))
    finally
        Core.eval(Base, :(PROGRAM_FILE = $program))
    end
end

# Outside any testset, as in the daemon's job task: a testset nested in another throws nothing at its end.
script_codes = [run_script("using Test\n@testset \"$name\" begin\n$body\nend\n") for (name, body) in (("passes", "    @test true"), ("fails", "    @test false"), ("empty", ""))]

@testset "a script suite exits by its tests" begin
    @test first.(script_codes) == [0, 1, 1]
    @test occursin("WARMD-SUITE FAILED: the run recorded no test", last(script_codes[3]))
end

@testset "a script suite refuses GPU-only selection before running its script" begin
    entry = joinpath(mktempdir(), "runtests.jl")
    marker = joinpath(dirname(entry), "ran")
    write(entry, "write($(repr(marker)), \"ran\")\n")
    @test W.run_tests(W.ScriptSuite(entry), ["--gpu-only"], Module(:GpuOnlyScript)) == 64
    @test !isfile(marker)
end

@testset "suite files are absolute paths in the tree, so a run in the job directory finds them" begin
    mkpath(joinpath(TREE, "sub"))
    foreach(name -> write(joinpath(TREE, "sub", name), ""), ("x_tests.jl", "s_testsetup.jl", "notes.jl"))
    (; test_files, setup_files) = cd(() -> W.suite_files(W.SETTINGS[].suite), mktempdir())
    @test all(isabspath, setup_files) && all(isfile, setup_files)
    test_file = joinpath(TREE, "sub", "x_tests.jl")
    setup_file = joinpath(TREE, "sub", "s_testsetup.jl")
    @test test_file in test_files && test_file in setup_files
    @test setup_file ∈ setup_files && setup_file ∉ test_files
    @test joinpath(TREE, "sub", "notes.jl") ∉ setup_files
end

@testset "run_tree loads a tree and runs its CPU items once, without a daemon" begin
    tree = mktempdir()
    package = joinpath(tree, "TreeUnderTest")
    mkpath(joinpath(package, "src"))
    mkpath(joinpath(package, "test"))
    write(joinpath(package, "Project.toml"), "name = \"TreeUnderTest\"\nuuid = \"9b2f6a1e-3c4d-4e5f-8a7b-1c2d3e4f5a6b\"\n")
    write(joinpath(package, "src", "TreeUnderTest.jl"), "module TreeUnderTest\nanswer() = 42\nend\n")
    addon = joinpath(package, "TreePreloadOnly")
    preload_env = joinpath(package, "preload")
    mkpath(joinpath(addon, "src"))
    mkpath(preload_env)
    preload_uuid = "c1e61577-4261-49c9-91e9-9496a99517b0"
    write(joinpath(addon, "Project.toml"), "name = \"TreePreloadOnly\"\nuuid = \"$preload_uuid\"\n")
    write(joinpath(addon, "src", "TreePreloadOnly.jl"), "module TreePreloadOnly\nloaded() = true\nend\n")
    write(joinpath(preload_env, "Project.toml"), "[deps]\nTreePreloadOnly = \"$preload_uuid\"\n")
    write(joinpath(preload_env, "Manifest.toml"), """
        manifest_format = "2.0"
        [[deps.TreePreloadOnly]]
        path = "../TreePreloadOnly"
        uuid = "$preload_uuid"
        """)
    write(joinpath(tree, "warmd.toml"), """
        package = "TreeUnderTest"
        preload = ["preload"]
        startup = "using TreePreloadOnly; global TREE_STARTUP_RUNS = isdefined(Main, :TREE_STARTUP_RUNS) ? Main.TREE_STARTUP_RUNS + 1 : 1"
        gpu_packages = ["LinearAlgebra"]
        [test]
        mode = "testitems"
        dir = "test"
        """)
    items = joinpath(package, "test", "items_tests.jl")
    passing = """
        @testsetup module StandaloneStartup
            const RUN = Main.TREE_STARTUP_RUNS
            const ITEMS_RUN = Threads.Atomic{Int}(0)
            Base.include_string(@__MODULE__, "setting() = 42")
        end
        @testitem "sees the package and the current startup" setup = [StandaloneStartup] begin
            Threads.atomic_add!(StandaloneStartup.ITEMS_RUN, 1)
            @test TreeUnderTest.answer() == StandaloneStartup.setting()
            @test Main.TreePreloadOnly.loaded()
            @test StandaloneStartup.RUN == Main.TREE_STARTUP_RUNS
        end
        @testitem "needs a GPU" begin
            using LinearAlgebra
            @test false
        end
        @testsetup module StandaloneGPU
            using LinearAlgebra
        end
        @testitem "needs a GPU through its setup" setup = [StandaloneGPU] begin
            @test false
        end
        """
    previous_settings = W.SETTINGS[]
    previous_skip_module = W.SKIP_MODULE[]
    push!(LOAD_PATH, package)
    previous_load_path = copy(LOAD_PATH)
    try
        write(items, passing)
        @test withenv(() -> W.run_tree(tree), "HQ_JOB_ID" => "1", "HQ_RESOURCE_REQUEST_gpus" => nothing)
        @test Base.invokelatest(() -> Main.StandaloneStartup.ITEMS_RUN[]) == 1
        script_run = W.ScriptRun(Module(:StandaloneRunner))
        @test Base.ScopedValues.with(() -> W.run_tree(tree), W.SCRIPT_RUN => script_run)
        @test all(isempty, W.given_methods(script_run))
        @test W.SETTINGS[] === previous_settings
        @test W.SKIP_MODULE[] === previous_skip_module
        @test LOAD_PATH == previous_load_path
        other_tree = joinpath(mktempdir(), "other_tree")
        cp(tree, other_tree)
        @test_throws "TreeUnderTest loaded from" W.run_tree(other_tree)
        @test W.SETTINGS[] === previous_settings
        @test W.SKIP_MODULE[] === previous_skip_module
        @test LOAD_PATH == previous_load_path
        write(items, passing * "@testitem \"fails\" begin\n    @test TreeUnderTest.answer() == 0\nend\n")
        caller = Test.DefaultTestSet("caller")
        failed = Test.@with_testset caller W.run_tree(tree)
        @test !failed
        write(items, passing * "@testitem \"unfinished item\" begin\n")
        @test_throws "cannot parse $items" W.run_tree(tree)

        write(items, passing * """
            @testitem "leaves an extension failed" begin
                extension = Base.ExtensionId(Base.PkgId(Base.UUID(1), "StandaloneFailedExt"), Base.PkgId(Test), 1, 0)
                @lock Base.require_lock push!(Base.EXT_DORMITORY_FAILED, extension)
                @test true
            end
            """)
        try
            @test !W.run_tree(tree)
            @test_throws "extension StandaloneFailedExt of Test failed to load" W.run_tree(tree)
        finally
            @lock Base.require_lock filter!(entry -> entry.id.name != "StandaloneFailedExt", Base.EXT_DORMITORY_FAILED)
        end
    finally
        pop!(LOAD_PATH)
    end
end

@testset "an interrupt in an alone item saves completed durations" begin
    path = joinpath(mktempdir(), "durations.toml")
    old = W.TestOrder.PATH[]
    try
        W.TestOrder.load!(path)
        source = """
        @testitem "completed before interrupt" begin
            @test true
        end
        @testitem "interrupted alone" tags = [:alone] begin
            throw(InterruptException())
        end
        """
        @test_throws TaskFailedException run_items(source)
        saved = W.read_runner_table(path)
        @test haskey(saved, "completed before interrupt")
        @test !haskey(saved, "interrupted alone")
    finally
        W.TestOrder.PATH[] = old
    end
end

@testset "an interrupt of the run reaches the alone item, and the run waits for the item's end" begin
    source = """
    @testitem "waits alone" tags = [:alone] begin
        Main.INTERRUPTED_RUN.item_started[] = true
        try
            wait(Base.Event())
        finally
            Main.INTERRUPTED_RUN.item_interrupted[] = true
            wait(Main.INTERRUPTED_RUN.item_may_end)
            Main.INTERRUPTED_RUN.item_ended[] = true
        end
    end
    @testitem "comes after the interrupted item" tags = [:alone] begin
        Main.INTERRUPTED_RUN.later_item_ran[] = true
    end
    """
    W.TestOrder.record!("waits alone", 2.0)
    W.TestOrder.record!("comes after the interrupted item", 1.0)
    run = Threads.@spawn run_items(source)
    @test timedwait(() -> INTERRUPTED_RUN.item_started[], 60) === :ok
    @test timedwait(() -> W.interrupt_job!(run), 10) === :ok
    @test timedwait(() -> INTERRUPTED_RUN.item_interrupted[], 10) === :ok
    @test timedwait(() -> istaskdone(run), 0.5) === :timed_out
    notify(INTERRUPTED_RUN.item_may_end)
    @test timedwait(() -> istaskdone(run), 10) === :ok
    @test run.result isa InterruptException
    @test INTERRUPTED_RUN.item_ended[] && !INTERRUPTED_RUN.later_item_ran[]
end

@testset "interrupt on $lane stops admissions on both lanes" for lane in (:cpu, :gpu)
    setup = """
    @testsetup module Interrupted
    const INTERRUPT_LANE = $(repr(lane))
    const failed_worker = Channel{Task}(1)
    const peer_started = Threads.Atomic{Bool}(false)
    const saw_failure = Threads.Atomic{Bool}(false)
    const pending_started = Threads.Atomic{Bool}(false)
    \"\"\"Interrupt this worker once a peer is holding another item.\"\"\"
    function interrupt()::Union{}
        put!(failed_worker, current_task())
        timedwait(() -> peer_started[], 30) === :ok || error("no peer started")
        throw(InterruptException())
    end
    \"\"\"Wait for the interrupted worker to finish publishing the failure.\"\"\"
    function hold()::Bool
        timedwait(() -> isready(failed_worker), 30) === :ok || return false
        worker = fetch(failed_worker)
        peer_started[] = true
        failed = timedwait(() -> istaskfailed(worker), 30) === :ok
        failed && (saw_failure[] = true)
        return failed
    end
    end
    """
    """Build an item on the selected lane. Include the interrupt lane in its timing key."""
    function item(name::AbstractString, body::AbstractString; gpu::Bool = false)::String
        import_gpu = gpu ? "    using LinearAlgebra: LinearAlgebra\n" : ""
        return "@testitem \"$lane $name\" setup = [Interrupted] begin\n$(import_gpu)    $body\nend\n"
    end
    interrupt = item("interrupts", "Interrupted.interrupt()"; gpu = lane === :gpu)
    gpu_hold = lane === :cpu ? item("GPU waits", "@test Interrupted.hold()"; gpu = true) : ""
    cpu_holders = Threads.nthreads() - (lane === :cpu ? 2 : 1)
    cpu_hold = join(item("CPU waits $index", "@test Interrupted.hold()") for index in 1:cpu_holders)
    pending = item("CPU pending", "Interrupted.pending_started[] = true") *
              item("GPU pending", "Interrupted.pending_started[] = true"; gpu = true)
    @test_throws TaskFailedException run_items(setup * interrupt * gpu_hold * cpu_hold * pending; gpu_packages = ["LinearAlgebra"])
    @test Base.invokelatest(() -> Main.Interrupted.saw_failure[])
    @test !Base.invokelatest(() -> Main.Interrupted.pending_started[])
end

@testset "an item queued before stop checks admissions when its task runs" begin
    ran = Ref(false)
    item = W.Item("queued item", "queued_tests.jl", Symbol[], Symbol[], false, :(begin nothing end))
    prepared = convert(W.Prepared, (; item, testset = Test.DefaultTestSet(item.name), body = () -> (ran[] = true), skipped = false))
    progress = W.Progress(Test.DefaultTestSet("suite"), nothing, Set{String}(), Ref(0), 1, Ref(0.0), ReentrantLock())
    stopping = Threads.Atomic{Bool}(false)
    start = Channel{Nothing}(1)
    task = Threads.@spawn begin
        take!(start)
        W.run_claimed!(progress, prepared, stopping)
    end
    stopping[] = true
    put!(start, nothing)
    @test isnothing(fetch(task))
    @test !ran[] && iszero(progress.finished[])
end

@testset "the last shared item closes the CPU-use window before its worker can resume" begin
    item = W.Item("last item", "last_tests.jl", Symbol[], Symbol[], false, :(begin nothing end))
    prepared = convert(W.Prepared, (; item, testset = Test.DefaultTestSet(item.name), body = Returns(nothing), skipped = false))
    progress = W.Progress(Test.DefaultTestSet("suite"), nothing, Set{String}(), Ref(0), 1, Ref(0.0), ReentrantLock())
    ended = Ref((; wall = 0.0, cpu = 0.0, compile_ns = UInt64(0)))
    left = Threads.Atomic{Int}(1)
    recorded, finish = Channel{Nothing}(1), Channel{Nothing}(1)
    task = Threads.@spawn begin
        W.run_shared_item!(progress, prepared, Threads.Atomic{Bool}(false), left, ended)
        put!(recorded, nothing)
        take!(finish)
    end
    try
        @test timedwait(() -> isready(recorded) || istaskfailed(task), 30) === :ok
        @test isready(recorded) && !istaskdone(task)
        @test ended[].wall > 0 && iszero(left[])
    finally
        put!(finish, nothing)
        wait(task)
    end
end

@testset "items without a body are recorded without starting a task" begin
    item = W.Item("no body", "skipped_tests.jl", Symbol[], Symbol[], true, :(begin nothing end))
    prepared = convert(W.Prepared, (; item, testset = Test.DefaultTestSet(item.name), body = nothing, skipped = true))
    progress = W.Progress(Test.DefaultTestSet("suite"), nothing, Set{String}(), Ref(0), 1, Ref(0.0), ReentrantLock())
    ended = Ref((; wall = 0.0, cpu = 0.0, compile_ns = UInt64(0)))
    left = Threads.Atomic{Int}(1)
    timing, printed = captured(() -> W.start_shared_item!(progress, prepared, Threads.Atomic{Bool}(false), left, ended))
    @test timing isa W.ItemTiming
    @test startswith(printed, "$(Libc.strftime("%H:%M:%S", timing.stopped)) DONE (1/1) ")
    @test progress.finished[] == 1 && progress.seconds[] == 0
    @test ended[].wall > 0 && iszero(left[])
end

"""Keep each write separate so tests can check write boundaries."""
struct RecordedWrites <: IO
    chunks::Vector{String}
end

"""Copy the bytes of one write into a new chunk."""
function Base.unsafe_write(output::RecordedWrites, bytes::Ptr{UInt8}, count::UInt)::Unsigned
    push!(output.chunks, unsafe_string(bytes, count))
    return count
end

@testset "one write holds the DONE line and its newline" begin
    output = RecordedWrites(String[])
    W.write_done(output, 1, 2, "one item"; seconds = 0.5, clock = "12:34:56")
    @test output.chunks == ["12:34:56 DONE (1/2) 0.5 secs one item\n"]
end

@testset "an item that calls @async pins no later item to its thread, with $tags" for tags in ("tags = []", "tags = [:alone]")
    # Regression: workers ran items in their own tasks, so pinned workers piled up on some threads and left others idle.
    # Regression: `:alone` items shared one task. An item that filled every other thread took that task's own thread, and waited for good.
    items = join("""
        @testitem "item $index starts unpinned" $tags begin
            pinned = current_task().sticky
            wait(@async nothing)
            @test !pinned && current_task().sticky
        end
        """ for index in 1:(3 * Threads.nthreads()))
    outcome, _ = run_items(items)
    @test outcome.passed
end

@testset "the runner refuses two items that share a name" begin
    dir = mktempdir()
    first_file, second_file = joinpath(dir, "first_tests.jl"), joinpath(dir, "second_tests.jl")
    write(first_file, "@testitem \"same name\" begin\n    @test true\nend\n")
    write(second_file, "@testitem \"same name\" begin\n    @test true\nend\n@testitem \"other\" begin\n    @test true\nend\n")
    problem = try
        W.discover([first_file, second_file])
        nothing
    catch caught
        caught
    end
    @test problem isa ErrorException
    @test occursin("same name", problem.msg) && occursin("first_tests.jl", problem.msg) && occursin("second_tests.jl", problem.msg)
    @test !occursin("other", problem.msg)
    @test length(first(W.discover([second_file]))) == 2
end

@testset "a test run profiles the items that run together, and only those" begin
    sampling = "Base.require(Base.PkgId(Base.UUID(\"9abbd945-dff8-562f-b5e8-e1ebf5ef1b79\"), \"Profile\")).is_running()"
    path = joinpath(TREE, "profiled_tests.jl")
    """Run a shared item and an alone item with `WARMD_SAMPLE` set to `choice`; return the exit code and the output."""
    function profiled(choice::AbstractString)::Tuple{Integer, AbstractString}
        write(path, """
        @testitem "together" begin
            @test $sampling == $(choice == "yes")
        end
        @testitem "by itself" tags = [:alone] begin
            @test !$sampling
        end
        """)
        return withenv(() -> captured(() -> W.run_tests(W.SETTINGS[].suite, ["profiled_tests.jl"], Main)), "WARMD_SAMPLE" => choice)
    end
    mktempdir() do job
        cd(job) do
            touch(".boxrun-files")
            code, printed = profiled(SubString("yes"))
            @test code == 0
            @test occursin("WARMD-USE threads", printed)
            @test isfile(joinpath("out", "profile", "AllItems-time.folded"))
            @test isfile(joinpath("out", "profile", "AllItems-allocations.folded")) ==
                  (W.Usage.ALLOC_PROFILE_STATE() != C_NULL)
            rm("out"; recursive = true)
            code, printed = profiled("no")
            @test code == 0
            @test !occursin("WARMD-USE", printed)
            @test readdir() == [".boxrun-files"]
            rm(".boxrun-files")
            state = mkdir("daemon")
            timings = mkdir("timings")
            saved_report, saved_timings = W.Usage.REPORT_PATH[], W.TestOrder.PATH[]
            try
                W.Usage.REPORT_PATH[] = abspath(state, "usage")
                W.TestOrder.PATH[] = abspath(timings, "durations.toml")
                @test first(profiled("yes")) == 0
                @test isfile(joinpath(state, "profile", "AllItems-time.folded"))
                @test !ispath(joinpath(timings, "profile"))
            finally
                W.Usage.REPORT_PATH[], W.TestOrder.PATH[] = saved_report, saved_timings
            end
        end
    end
    rm(path)
end

@testset "the arguments of a test run" begin
    request = W.test_request(["a_tests.jl", "--gpu-only", "--all"])
    @test (request.names, request.gpu_only, request.every_item) == (["a_tests.jl"], true, true)
    @test W.test_request(["--fast"]) == "unknown option --fast"
    @test W.run_tests(W.SETTINGS[].suite, ["--fast"], Main) == 64
end

@testset "selection keeps items without proven coverage" begin
    chosen = W.Skips.Selection(["edited" => "changed source"], Set(["untouched", "edited"]))
    @test W.skippable_items(chosen) == Set(["untouched"])
end

@testset "selection tallies repeated reasons" begin
    chosen = W.Skips.Selection(["first" => "changed", "second" => "edited", "third" => "changed"], Set{String}())
    _, printed = captured(() -> W.print_selection_rules(chosen, 0))
    @test split(chomp(printed), '\n') == ["WARMD-SKIPS keeps 2: changed", "WARMD-SKIPS keeps 1: edited"]
    @test endswith(last(captured(() -> W.print_selection_rules(chosen, 3))), "WARMD-SKIPS keeps 3: no recorded pass, or a failure since\n")
end

@testset "an item that reaches a setup that it does not list stays out of the map" begin
    path = joinpath(mktempdir(), "listed_tests.jl")
    write(path, """
    @testsetup module MapInner
    one_more(number) = number + 1
    end
    @testsetup module MapOuter
    using ..MapInner: one_more
    end
    @testitem "lists both setups" setup = [MapInner, MapOuter] begin
        @test MapOuter.one_more(1) == 2
    end
    @testitem "lists the outer setup alone" setup = [MapOuter] begin
        @test MapOuter.one_more(1) == 2
    end
    """)
    outcome, _ = captured(() -> W.run_suite([path]; setup_files = [path],
        gpu_packages = String[], selection = W.AllItems, chosen = nothing, start_profile = W.no_profile, collect_outcomes = true))
    @test outcome.passed
    @test Dict(each.name => isnothing(each.body) for each in outcome.outcomes) == Dict("lists both setups" => false, "lists the outer setup alone" => true)
end

@testset "ordinary suites do not collect map outcomes" begin
    outcome, _ = run_items("@testitem \"no map outcomes\" begin\n    @test true\nend\n")
    @test outcome.passed && isnothing(outcome.outcomes)
end

@testset "map runs record preparation errors" begin
    path = joinpath(mktempdir(), "map_fail_tests.jl")
    write(path, "@testitem \"cannot prepare\" skip = error(\"preparation failed\") begin\n    @test true\nend\n")
    caller = Test.DefaultTestSet("capture preparation failures")
    outcome, _ = Test.@with_testset caller captured(() -> W.run_suite([path]; setup_files = [path],
        gpu_packages = String[], selection = W.AllItems, chosen = nothing, start_profile = W.no_profile, collect_outcomes = true))
    failed = only(outcome.outcomes)
    @test !outcome.passed && failed.name == "cannot prepare" && !failed.passed && isnothing(failed.body)
end

"""A store with one test file, whose tests are called `known` and `other`, for the runner `code_hash`."""
function record_store(code_hash::AbstractString)::W.Skips.Store
    state = mktempdir()
    tree = mkpath(joinpath(state, "tree"))
    write(joinpath(tree, "tests.jl"), "@testset \"known\" begin\n    @test true # known\nend\n@testset \"other\" begin\n    @test true\nend\n")
    write(joinpath(state, "tree.files"), "tests.jl\n")
    return W.Skips.Store(joinpath(state, "records"), tree, joinpath(state, "tree.files"), joinpath(state, "digests.index"), code_hash)
end

"""Publish a record of the tree `commit`, written `age` seconds ago, whose items reach no source. Return its folder."""
function hold_record(store::W.Skips.Store, commit::AbstractString; passed::Vector{String} = String[], passed_without_gpu::Vector{String} = String[],
                     failed::Vector{String} = String[], age::Real = 0)::String
    sleep(0.002)  # a record's folder carries its millisecond
    return W.Skips.publish(W.Skips.records_folder(store.folder)) do staging
        entries = join("[testsets.$name]\nstatus = \"ok\"\nms = 1\n[testsets.$name.functions]\n" for name in [passed; passed_without_gpu])
        write(joinpath(staging, "map.toml"), "[meta]\ncommit = \"$commit\"\nlayout = \"entry\"\ntests = \"tests.jl\"\nrunner = \"tests.jl\"\nsources = []\n[definitions]\n[testsets]\n$entries")
        summary = Dict("commit" => commit, "producer" => W.Skips.map_producer(store), "written" => time() - age, "passed" => passed, "passed_without_gpu" => passed_without_gpu, "failed" => failed)
        open(io -> W.TOML.print(io, summary), joinpath(staging, "record.toml"), "w")
    end
end

@testset "each lane has its own map Git reference" begin
    root = mktempdir()
    folder = joinpath(root, "maps")
    lanes = map(("main", "side")) do name
        state = joinpath(root, name)
        tree = mkpath(joinpath(state, "tree"))
        listing = joinpath(state, "tree.files")
        write(joinpath(tree, "source.jl"), "# $name\n")
        write(listing, "source.jl\n")
        W.Skips.Store(folder, tree, listing, joinpath(state, "digests.index"), "runner")
    end
    main, side = lanes
    @test W.Skips.git_folder(main) != W.Skips.git_folder(side)
    W.Skips.index_tree!(main)
    W.Skips.index_tree!(side)
    main_commit = W.Skips.commit_tree!(main)
    side_commit = W.Skips.commit_tree!(side)
    W.Skips.git(main, "update-ref", "refs/heads/map", main_commit)
    W.Skips.git(side, "update-ref", "refs/heads/map", side_commit)
    @test chomp(W.Skips.git(main, "rev-parse", "refs/heads/map")) == main_commit != side_commit
end

@testset "a box with no record needs no Git index for selection" begin
    state = mktempdir()
    store = W.Skips.Store(joinpath(state, "maps"), state, joinpath(state, "missing.files"), joinpath(state, "digests.index"), "runner")
    @test isnothing(W.Skips.select(store, Set(["any"]); gpu = true))
    @test !isdir(W.Skips.git_folder(store))
end

@testset "the map initializes its repository with a caller's Git worktree set" begin
    state = mktempdir()
    tree = mkpath(joinpath(state, "tree"))
    listing = joinpath(state, "tree.files")
    store = W.Skips.Store(joinpath(state, "maps"), tree, listing, joinpath(state, "digests.index"), "runner")
    worktree = mkpath(joinpath(state, "caller"))
    write(listing, "source.jl\n")
    write(joinpath(tree, "source.jl"), "answer() = 1\n")
    commit = withenv("GIT_WORK_TREE" => worktree) do
        W.Skips.snapshot!(store)
    end
    @test W.Skips.git(store, "show", "$commit:source.jl") == "answer() = 1\n"
end

@testset "a link to an external file makes a tree unfit for coverage" begin
    state = mktempdir()
    tree = mkpath(joinpath(state, "tree"))
    listing = joinpath(state, "tree.files")
    store = W.Skips.Store(joinpath(state, "maps"), tree, listing, joinpath(state, "digests.index"), "runner")
    write(listing, "fixture.txt\n")
    symlink("../fixture.txt", joinpath(tree, "fixture.txt"))
    # The link can be dangling when the producer writes the map.
    commit = W.Skips.snapshot!(store)
    @test W.Skips.git(store, "show", "$commit:fixture.txt") == "../fixture.txt"
    hold_record(store, commit; passed = ["known"])
    write(joinpath(state, "fixture.txt"), "now visible outside the tree")
    chosen, printed = captured(() -> W.Skips.select(store, Set(["known"]); gpu = true))
    @test isnothing(chosen) && occursin("fixture.txt points outside the tree", printed)
    @test isnothing(W.Skips.snapshot!(store))
end

@testset "the map index keeps the bytes Julia sees despite Git attributes" begin
    state = mktempdir()
    tree = mkpath(joinpath(state, "tree"))
    listing = joinpath(state, "tree.files")
    store = W.Skips.Store(joinpath(state, "maps"), tree, listing, joinpath(state, "digests.index"), "runner")
    write(listing, ".gitattributes\nsource.jl\n")
    write(joinpath(tree, ".gitattributes"), "*.jl ident\n")
    source = joinpath(tree, "source.jl")
    original = "version() = raw\"\$Id: original\$\"\n"
    write(source, original)
    before = W.Skips.snapshot!(store)
    @test W.Skips.git(store, "show", "$before:source.jl") == original
    write(source, replace(original, "original" => "changed"))
    @test W.Skips.snapshot!(store) != before
end

@testset "the map's digest filter has its own Git driver name" begin
    state = mktempdir()
    tree = mkpath(joinpath(state, "tree"))
    listing = joinpath(state, "tree.files")
    store = W.Skips.Store(joinpath(state, "maps"), tree, listing, joinpath(state, "digests.index"), "runner")
    config = joinpath(state, "gitconfig")
    contents = "name,score\nalice,1\n"
    write(config, "[filter \"digest\"]\nprocess = false\n")
    write(listing, "table.csv\n")
    write(joinpath(tree, "table.csv"), contents)
    commit = withenv("GIT_CONFIG_GLOBAL" => config) do
        W.Skips.snapshot!(store)
    end
    @test W.Skips.git(store, "show", "$commit:table.csv") == W.Skips.git(store, "hash-object", "--stdin"; input = contents)
end

@testset "a record counts only once it is complete" begin
    state = mktempdir()
    store = W.Skips.Store(joinpath(state, "records"), state, joinpath(state, "tree.files"), joinpath(state, "digests.index"), "runner")
    folder = W.Skips.records_folder(store.folder)
    @test_throws "interrupted write" W.Skips.publish(folder) do staging
        write(joinpath(staging, "map.toml"), "partial map")
        error("interrupted write")
    end
    @test isempty(W.Skips.records(store)) && length(readdir(folder)) == 1
    # A record that the other lane deletes after the listing is gone.
    @test isnothing(W.Skips.read_record(joinpath(folder, "gone")))
end

@testset "the bundle holds a digest of a data file, and its changes still show" begin
    state = mktempdir()
    tree = mkpath(joinpath(state, "tree"))
    listing = joinpath(state, "tree.files")
    store = W.Skips.Store(joinpath(state, "maps"), tree, listing, joinpath(state, "digests.index"), "runner")
    code = (; path = "source.jl", contents = "answer() = 1\n")
    data = (; path = "table.csv", contents = rand(UInt8, 2^20))
    gone = (; path = "gone.csv", contents = rand(UInt8, 2^20))
    foreach(fixture -> write(joinpath(tree, fixture.path), fixture.contents), (code, data, gone))
    write(listing, "source.jl\ntable.csv\ngone.csv\n")
    before = W.Skips.snapshot!(store)
    @test W.Skips.git(store, "show", "$before:$(code.path)") == code.contents
    W.Skips.git(store, "update-ref", "refs/heads/map", before)
    bundle = joinpath(state, "map.bundle")
    W.Skips.git(store, "bundle", "create", "--quiet", bundle, "refs/heads/map")
    # The commit message lists the packages, so a small tree still needs some kilobytes.
    @test filesize(bundle) < 2^17

    # Another box imports the bundle, and its tree differs in both data files.
    other = W.Skips.Store(store.folder, mkpath(joinpath(state, "other", "tree")), joinpath(state, "other", "tree.files"), joinpath(state, "other", "digests.index"), "runner")
    write(joinpath(other.tree, code.path), code.contents)
    write(joinpath(other.tree, data.path), [data.contents; 0x00])
    write(other.listing, "source.jl\ntable.csv\n")
    W.Skips.index_tree!(other)
    W.Skips.git(other, "fetch", "--quiet", bundle, "+refs/heads/map:refs/warmd/imported-map")
    changes = W.Skips.git(other, "diff", "--no-ext-diff", "--cached", before)
    @test occursin("table.csv", changes) && occursin("gone.csv", changes) && !occursin("source.jl", changes)
end

@testset "publishing a digest repository reports a failed rename" begin
    folder = mkpath(joinpath(mktempdir(), "digests.git"))
    write(joinpath(folder, "old"), "keep me")
    @test_throws Base.IOError W.Skips.make_repository(folder)
    @test read(joinpath(folder, "old"), String) == "keep me"
    @test readdir(dirname(folder)) == ["digests.git"]
end

@testset "a record identifies its platform and runner" begin
    store = record_store("producer")
    other_runner = W.Skips.Store(store.folder, store.tree, store.listing, store.index, "consumer")
    @test startswith(W.Skips.map_producer(store), "$(Sys.MACHINE) ")
    hold_record(store, W.Skips.snapshot!(store); passed = ["known"])
    @test W.skippable_items(W.Skips.select(store, Set(["known", "absent"]); gpu = true)) == Set(["known"])
    @test isnothing(W.Skips.select(other_runner, Set(["known"]); gpu = true))
end

@testset "an item skips by any record that no change reaches it from" begin
    store = record_store("runner")
    source = joinpath(store.tree, "tests.jl")
    original = read(source, String)
    skipped() = W.skippable_items(W.Skips.select(store, Set(["known", "other"]); gpu = true))
    hold_record(store, W.Skips.snapshot!(store); passed = ["known", "other"])
    # Another branch's run is the newest and the closest to nothing here.
    write(source, replace(original, "@test true # known" => "@test 1 == 1"))
    @test skipped() == Set(["other"])
    hold_record(store, W.Skips.snapshot!(store); passed = ["known"])
    @test skipped() == Set(["known", "other"])
    write(source, original)
    @test skipped() == Set(["known", "other"])
    # After a failure, only a new pass counts.
    hold_record(store, W.Skips.snapshot!(store); failed = ["other"])
    @test skipped() == Set(["known"])
    hold_record(store, W.Skips.snapshot!(store); passed = ["other"])
    @test skipped() == Set(["known", "other"])
end

@testset "a GPU item's pass without a GPU counts only for runs without one" begin
    store = record_store("runner")
    source = joinpath(store.tree, "tests.jl")
    skipped(gpu::Bool) = W.skippable_items(W.Skips.select(store, Set(["known", "other"]); gpu))
    hold_record(store, W.Skips.snapshot!(store); passed = ["other"], passed_without_gpu = ["known"])
    @test (skipped(true), skipped(false)) == (Set(["other"]), Set(["known", "other"]))
    hold_record(store, W.Skips.snapshot!(store); passed = ["known"])
    @test skipped(true) == skipped(false) == Set(["known", "other"])
    # After a failure on a GPU, a pass without one leaves the item to the runs with a GPU.
    hold_record(store, W.Skips.snapshot!(store); failed = ["known"])
    hold_record(store, W.Skips.snapshot!(store); passed_without_gpu = ["known"])
    @test (skipped(true), skipped(false)) == (Set(["other"]), Set(["known", "other"]))
    write(source, replace(read(source, String), "@test true # known" => "@test 1 == 1"))
    @test skipped(false) == Set(["other"])
end

@testset "a run notes its GPU items when its job holds no GPU" begin
    path = joinpath(mktempdir(), "gpu_tests.jl")
    write(path, "@testitem \"on the GPU\" begin\n    using LinearAlgebra\n    @test true\nend\n@testitem \"on the CPU\" begin\n    @test true\nend\n")
    """Run the file in a job with the reservation `gpus`, and tell which items lacked a GPU."""
    function lacking(gpus::Union{Nothing, String})::Dict{String, Bool}
        outcome, _ = withenv("HQ_JOB_ID" => "1", "HQ_RESOURCE_REQUEST_gpus" => gpus) do
            captured(() -> W.run_suite([path]; setup_files = [path], gpu_packages = ["LinearAlgebra"], selection = W.AllItems, chosen = nothing,
                                       start_profile = W.no_profile, collect_outcomes = true, gpu_lane = !isnothing(gpus)))
        end
        return Dict(each.name => each.lacked_gpu for each in outcome.outcomes)
    end
    @test lacking(nothing) == Dict("on the GPU" => true, "on the CPU" => false)
    @test lacking("1") == Dict("on the GPU" => false, "on the CPU" => false)
end

@testset "old records go once newer ones hold their items" begin
    store = record_store("runner")
    commit = W.Skips.snapshot!(store)
    alone = hold_record(store, commit; passed = ["other"])
    failure = hold_record(store, commit; failed = ["flaky"])
    gpu_pass = hold_record(store, commit; passed = ["device"])
    passes = [hold_record(store, commit; passed = ["known"], passed_without_gpu = ["device"]) for _ in 1:(W.Skips.KEPT_PASSES + 2)]
    foreign = W.Skips.Store(store.folder, store.tree, store.listing, store.index, "other runner")
    recent = hold_record(foreign, commit; passed = ["known"])
    old = hold_record(foreign, commit; passed = ["known"], age = 4 * 86400)
    W.Skips.prune!(store)
    @test issetequal(filter(isdir, [alone; failure; gpu_pass; passes; recent; old]), [alone; failure; gpu_pass; passes[3:end]; recent])
end

"""The packages that the load path `environments` lists."""
function packages_with(environments::AbstractVector{<:AbstractString})::Dict{String, Vector{String}}
    saved = copy(LOAD_PATH)
    copy!(LOAD_PATH, environments)
    try
        return W.Skips.listed_packages()
    finally
        copy!(LOAD_PATH, saved)
    end
end

@testset "the packages of a map carry the preferences that Julia reads" begin
    state = mktempdir()
    root = mkpath(joinpath(state, "workspace"))
    stale, member = mkpath(joinpath(state, "stale")), mkpath(joinpath(root, "member"))
    fixture = "f1f1f1f1-0000-4000-8000-000000000001"
    write(joinpath(root, "Project.toml"), "[workspace]\nprojects = [\"member\"]\n[deps]\nFixture = \"$fixture\"\n")
    write(joinpath(root, "Manifest.toml"), "manifest_format = \"2.0\"\n[[deps.Fixture]]\ngit-tree-sha1 = \"$("a"^40)\"\nuuid = \"$fixture\"\nversion = \"1.0.0\"\n")
    write(joinpath(member, "Project.toml"), "[deps]\nFixture = \"$fixture\"\n")
    write(joinpath(stale, "Project.toml"), "[deps]\n")
    # Julia reads this entry for no package. In a merged lookup by name it hides the workspace's entry.
    write(joinpath(stale, "LocalPreferences.toml"), "[Fixture]\nbackend = \"stale\"\n")
    seen = [packages_with([member, stale])]
    for (folder, backend) in ((root, "of the workspace"), (member, "of the member"))
        write(joinpath(folder, "LocalPreferences.toml"), "[Fixture]\nbackend = \"$backend\"\n")
        push!(seen, packages_with([member, stale]))
        @test W.Skips.changed_packages(seen[end - 1], seen[end]) == ["Fixture"]
    end
    @test isempty(W.Skips.changed_packages(seen[end], packages_with([member, stale])))
end

@testset "a changed or dropped package counts, an added one does not" begin
    environment = mktempdir()
    write(joinpath(environment, "JuliaProject.toml"), "manifest = \"Pinned.toml\"\n[deps]\n")
    entry(name, number, tree) = "[[deps.$name]]\ngit-tree-sha1 = \"$(tree^40)\"\nuuid = \"f1f1f1f1-0000-4000-8000-00000000000$number\"\nversion = \"1.0.0\"\n"
    function listed(entries::AbstractString...)::Dict{String, Vector{String}}
        write(joinpath(environment, "Pinned.toml"), "manifest_format = \"2.0\"\nproject_hash = \"$(length(entries))\"\n", entries...)
        return packages_with([environment])
    end
    mapped = listed(entry("Kept", 1, "a"))
    @test isempty(W.Skips.changed_packages(mapped, listed(entry("Kept", 1, "a"), entry("Added", 2, "b"))))
    @test W.Skips.changed_packages(mapped, listed(entry("Kept", 1, "c"))) == ["Kept"]
    @test W.Skips.changed_packages(mapped, listed(entry("Added", 2, "b"))) == ["Kept"]
end

@testset "a dropped or changed extension counts, an added one does not" begin
    environment = mktempdir()
    package = mkpath(joinpath(environment, "Local"))
    identity = "name = \"Local\"\nuuid = \"f1f1f1f1-0000-4000-8000-000000000003\"\n"
    write(joinpath(environment, "Project.toml"), "[deps]\n")
    """The table when both files declare `extensions`, or the manifest declares `listed`."""
    function declaring(extensions::AbstractString, listed::AbstractString = extensions)::Dict{String, Vector{String}}
        write(joinpath(package, "Project.toml"), identity, "[extensions]\n", extensions)
        write(joinpath(environment, "Manifest.toml"), "manifest_format = \"2.0\"\n[[deps.Local]]\npath = \"Local\"\n",
              "uuid = \"f1f1f1f1-0000-4000-8000-000000000003\"\n[deps.Local.extensions]\n", listed)
        return packages_with([environment])
    end
    mapped = declaring("KeptExt = \"Kept\"\n")
    @test isempty(W.Skips.changed_packages(mapped, declaring("KeptExt = \"Kept\"\nAddedExt = [\"Kept\", \"Added\"]\n")))
    @test W.Skips.changed_packages(mapped, declaring("KeptExt = [\"Kept\", \"Other\"]\n")) == ["KeptExt"]
    @test W.Skips.changed_packages(mapped, declaring("")) == ["KeptExt"]
    # Julia reads the extensions of a dependency from the manifest, which a merge can leave behind.
    dropped = declaring("KeptExt = \"Kept\"\n", "")
    @test W.Skips.changed_packages(mapped, dropped) == ["KeptExt"]
    # A later environment that still declares it does not count, since Julia takes the package from the first.
    later = mktempdir()
    write(joinpath(later, "Project.toml"), "[deps]\n")
    write(joinpath(later, "Manifest.toml"), "manifest_format = \"2.0\"\n[[deps.Local]]\npath = $(repr(package))\n",
          "uuid = \"f1f1f1f1-0000-4000-8000-000000000003\"\n[deps.Local.extensions]\nKeptExt = \"Kept\"\n")
    @test packages_with([environment, later]) == dropped
end

@testset "an edit in a path package counts unless the package holds the tests" begin
    state = mktempdir()
    tree = joinpath(state, "tree")
    uuids = Dict("Tested" => "f1f1f1f1-0000-4000-8000-000000000004", "Beside" => "f1f1f1f1-0000-4000-8000-000000000005")
    sources = Dict(name => joinpath(mkpath(joinpath(tree, name, "src")), "$name.jl") for name in keys(uuids))
    foreach(source -> write(source, "1\n"), values(sources))
    write(joinpath(tree, "Project.toml"), "[deps]\n")
    write(joinpath(tree, "Manifest.toml"), "manifest_format = \"2.0\"\n",
          ("[[deps.$name]]\npath = \"$name\"\nuuid = \"$uuid\"\n" for (name, uuid) in uuids)...)
    listing = joinpath(state, "tree.files")
    write(listing, "Project.toml\nManifest.toml\nTested/src/Tested.jl\nBeside/src/Beside.jl\n")
    store = W.Skips.Store(joinpath(state, "maps"), tree, listing, joinpath(state, "digests.index"), "runner")
    commit = W.Skips.snapshot!(store)
    mapped = Dict("$name $uuid" => ["", ""] for (name, uuid) in uuids)
    """The packages counted as edited after a change of the package `name`."""
    function after_edit(name::AbstractString, mapped::AbstractDict)::Vector{String}
        write(sources[name], "2\n")
        W.Skips.index_tree!(store)
        saved = copy(LOAD_PATH)
        copy!(LOAD_PATH, [tree])
        try
            return W.Skips.edited_packages(store, "Tested/test", commit, mapped)
        finally
            copy!(LOAD_PATH, saved)
        end
    end
    @test isempty(after_edit("Tested", mapped))
    @test after_edit("Beside", mapped) == ["Beside"]
    @test isempty(after_edit("Beside", filter(!startswith("Beside") ∘ first, mapped)))  # the branch added it
end

@testset "reloading test options keeps the package identity loaded at startup" begin
    tree = mktempdir()
    package = mkpath(joinpath(tree, "Toy"))
    project = joinpath(package, "Project.toml")
    write(project, "name = \"Toy\"\n")
    config = joinpath(tree, "warmd.toml")
    original = """
        package = "Toy"
        startup = "const Ready = true"
        [test]
        mode = "testitems"
        dir = "test"
        """
    write(config, original)
    settings = W.read_settings(tree)
    previous = W.SETTINGS[]
    try
        W.SETTINGS[] = settings
        write(project, "name = \"Renamed\"\n")
        write(config, replace(original, "dir = \"test\"" => "dir = \"alternate\""))
        @test isnothing(W.reread_test_settings!(settings))
        @test W.SETTINGS[].package_name == "Toy"
        @test W.SETTINGS[].suite.dir == joinpath(package, "alternate")
    finally
        W.SETTINGS[] = previous
    end
end

@testset "a settings read failure keeps the previous suite" begin
    tree = mktempdir()
    suite = W.ItemSuite(tree, ["_tests.jl"], ["_testsetup.jl"], nothing, nothing)
    settings = W.Settings(tree, tree, "Toy", String[], String[], "", suite)
    previous = W.SETTINGS[]
    config = joinpath(tree, "warmd.toml")
    try
        W.SETTINGS[] = settings
        @test occursin("warmd.toml", W.reread_test_settings!(settings))
        write(config, "[test")
        @test occursin("warmd.toml", W.reread_test_settings!(settings))
        @test W.SETTINGS[] === settings
    finally
        W.SETTINGS[] = previous
    end
end

@testset "skip sources must be existing directories inside the tree" begin
    tree = mktempdir()
    source = mkpath(joinpath(tree, "Toy", "src"))
    test = Dict{String, Any}("dir" => "test", "skip_sources" => ["src"])
    settings = Dict("package" => "Toy", "test" => test, "project" => "test")
    @test W.skip_paths(settings, tree).sources == [joinpath("Toy", "src")]
    for invalid in (String[], ["scr"], [source], ["../.."])
        test["skip_sources"] = invalid
        @test_throws "test.skip_sources" W.skip_paths(settings, tree)
    end
end

@testset "a suite that skips items refuses startup code that reads a file" begin
    # An edit of the file changes every item of a fresh daemon, and no map shows it.
    tree = mktempdir()
    mkpath(joinpath(tree, "Toy", "src"))
    test = Dict{String, Any}("dir" => "test", "skip_sources" => ["src"])
    settings(startup::String)::Dict{String, Any} = Dict("package" => "Toy", "test" => test, "project" => "test", "startup" => startup)
    @test W.skip_paths(settings("using LinearAlgebra: BLAS\nBLAS.set_num_threads(1)\nget!(ENV, \"MODE\", \"fast\")\n# include(\"helper.jl\")\nready = println(\"read\")\n"), tree) isa W.Skips.Paths
    for startup in ("include(\"helper.jl\")", "foreach(include, [\"helper.jl\"])", "using Revise\nincludet(\"helper.jl\")", "using Revise\nRevise.@includet \"helper.jl\"", "Base.include_string(Main, \"include(raw\\\"helper.jl\\\")\")", "Base.include(Main, \"helper.jl\")", "ENV[\"MODE\"] = read(\"mode.txt\", String)", "const LIMITS = TOML.parsefile(\"limits.toml\")")
        @test_throws "startup" W.skip_paths(settings(startup), tree)
    end
    delete!(test, "skip_sources")
    @test isnothing(W.skip_paths(settings("include(\"helper.jl\")"), tree))
end
