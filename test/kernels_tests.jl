"""Run `f` with empty kernel lists and the compiler `compile`, then restore both."""
function with_kernels(f::Function, compile::Union{Nothing, Function} = nothing)::Any
    compiler, path = W.Kernels.COMPILER[], W.Kernels.PATH[]
    try
        W.Kernels.COMPILER[] = () -> compile
        return f()
    finally
        W.Kernels.COMPILER[], W.Kernels.PATH[] = compiler, path
        foreach(empty!, (W.Kernels.LISTED, W.Kernels.USES, W.Kernels.UNUSED, W.Kernels.MISSES))
        W.Kernels.DIRTY[] = false
    end
end

"""Note one launch of `callee` with `arguments` by `item`, which waited `seconds` for its kernel."""
launch(item::AbstractString, callee::Function, arguments::Type; seconds::Real = 0.0, options...)::Nothing =
    Base.ScopedValues.with(() -> W.Kernels.note_use!(typeof(callee), arguments, values(options), seconds), W.Kernels.ITEM => String(item))

"""List one kernel of the item `sums` and one of the item `sines`."""
function list_two()::Nothing
    launch("sums", sum, Tuple{Vector{Float32}, Val{12}}; name = nothing, always_inline = false)
    launch("sines", sin, Tuple{NamedTuple{(:left, :right), Tuple{Float32, Base.OneTo{Int}}}})
    return W.Kernels.record!(Set{String}())
end

@testset "a kernel's text reads back as the same types" begin
    parts = Any[typeof(sum), Tuple{Vector{Float32}, Val{12}}, typeof(W.TestOrder.load!), Tuple{W.TestRequest}, Tuple{Union{Int, Nothing}, Vector{<:Real}, Array{Float32}},
                Tuple{NamedTuple{(:left,), Tuple{Base.OneTo{Int}}}}, (; name = nothing, always_inline = false, maxthreads = 32)]
    for part in parts
        world = Base.get_world_counter()
        text = W.Kernels.written(part)
        @test text isa String
        @test isequal(W.Kernels.read_part(text), part)
        @test Base.get_world_counter() == world
    end
    # A test item's module is reachable by no name.
    hidden = Core.eval(Module(:Hidden), :(struct Local end; Local))
    @test W.Kernels.written(hidden) === nothing
    for text in ("identity(1)", "(threads = identity(32),)", "left_over = 1", "Val{(left_over = 1; 2)}", "(threads = (left_over = 1),)", "println.(1)", "Base.println.(1)", "NamedTuple(Base.ENV)")
        @test_throws ArgumentError W.Kernels.read_part(text)
    end
    # A property of an object can run code, so only a module may stand before a dot.
    @test_throws TypeError W.Kernels.read_part("Base.stdout.bytesavailable")
end

@testset "a new daemon compiles the kernels that its items launched before" begin
    path = joinpath(mktempdir(), "kernels.toml")
    built = Any[]
    """Record the fake compiler's inputs in order."""
    compile(callee::Type, arguments::Type, options::NamedTuple)::Bool = (push!(built, (; callee, arguments, options)); true)
    with_kernels(compile) do
        W.Kernels.load!(path)  # no file yet
        list_two()
        @test Set(keys(only(W.read_runner_table(path)["sums"]))) == Set(["callee", "arguments", "options"])
        empty!(W.Kernels.LISTED)
        W.Kernels.load!(path)
        @test W.Kernels.finish!(W.Kernels.compile_ahead(["sines", "sums", "unknown"])) == 2
    end
    @test built == [(; callee = typeof(sin), arguments = Tuple{NamedTuple{(:left, :right), Tuple{Float32, Base.OneTo{Int}}}}, options = (;)),
                    (; callee = typeof(sum), arguments = Tuple{Vector{Float32}, Val{12}}, options = (; name = nothing, always_inline = false))]
end

@testset "a run without a device or a listed kernel starts no task" begin
    with_kernels() do
        list_two()
        @test W.Kernels.compile_ahead(["sums"]) === nothing
        @test W.Kernels.finish!(nothing) == 0
    end
    with_kernels(Returns(true)) do
        W.Kernels.COMPILER[] = () -> error("CUDA must stay unprobed without work")
        @test W.Kernels.compile_ahead(["sums"]) === nothing
        list_two()
        @test W.Kernels.compile_ahead(String[]) === nothing
    end
end

@testset "ahead compilation sees methods built after the suite task started" begin
    previous_world = Base.get_world_counter()
    with_kernels((_, _, _) -> Base.tls_world_age() > previous_world) do
        list_two()
        Core.eval(Module(:KernelWorld), :(kernel() = nothing))
        ahead = Base.invoke_in_world(previous_world, W.Kernels.compile_ahead, ["sums"])
        @test W.Kernels.finish!(ahead) == 1
    end
end

@testset "a kernel that does not compile leaves the lists" begin
    path = joinpath(mktempdir(), "kernels.toml")
    broken = (_, _, _) -> error("no such method")
    with_kernels() do
        W.Kernels.load!(path)
        list_two()
        kernel = only(W.Kernels.LISTED["sums"])
        compiled, printed = captured(() -> W.Kernels.compile_listed!(broken, kernel))
        @test !compiled
        @test printed == "WARMD-KERNELS dropped typeof(Base.sum): no such method\n"
        @test isempty(W.Kernels.LISTED["sums"])
        @test length(W.Kernels.LISTED["sines"]) == 1
        W.Kernels.record!(Set{String}())
        empty!(W.Kernels.LISTED)
        W.Kernels.load!(path)
        @test Set(keys(W.Kernels.LISTED)) == Set(["sines"])
    end
end

@testset "a kernel that its item launches in few of its runs stays listed until many passing runs in a row lack it" begin
    path = joinpath(mktempdir(), "kernels.toml")
    """Act as a new daemon: read the saved lists, compile ahead, launch the kernel of `sines`, and that of `sums` if `draws` it."""
    function pass_once(; draws::Bool, passed::Set{String} = Set(["sums", "sines"]))::Int
        foreach(empty!, (W.Kernels.LISTED, W.Kernels.UNUSED, W.Kernels.MISSES))
        W.Kernels.load!(path)
        W.Kernels.finish!(W.Kernels.compile_ahead(["sums", "sines"]))
        launch("sines", sin, Tuple{NamedTuple{(:left, :right), Tuple{Float32, Base.OneTo{Int}}}})
        draws && launch("sums", sum, Tuple{Vector{Float32}, Val{12}}; name = nothing, always_inline = false)
        W.Kernels.record!(passed)
        return length(W.Kernels.LISTED["sums"])
    end
    with_kernels(Returns(true)) do
        W.Kernels.load!(path)
        list_two()
        @test all(_ -> pass_once(; draws = false) == 1, 2:W.Kernels.KEPT_RUNS)
        @test pass_once(; draws = true) == 1  # a launch starts the count again
        @test all(_ -> pass_once(; draws = false) == 1, 2:W.Kernels.KEPT_RUNS)
        @test pass_once(; draws = false, passed = Set(["sines"])) == 1  # `sums` failed, perhaps before its launch
        @test pass_once(; draws = false) == 0
        @test length(W.Kernels.LISTED["sines"]) == 1
        @test isempty(W.Kernels.MISSES)
    end
end

@testset "a run names the kernels that its items had to wait for" begin
    with_kernels() do
        launch("quick", sin, Tuple{Float32}; seconds = 0.9)
        @test isempty(W.Kernels.slow_launches())
        launch("sums", W.TestOrder.load!, Tuple{NamedTuple{(:by, :cap), Tuple{typeof(Base.Math.sincosd), Val{32}}}}; seconds = 83.96)
        @test W.Kernels.slow_launches() == ["WARMD-KERNELS \"sums\" waited 84.0 s for 1 kernel at first launch: load!(sincosd, Val{32}) 84.0 s"]
        foreach(seconds -> launch("sums", sin, Tuple{Float32}; seconds), 1:3)
        @test W.Kernels.slow_launches() == ["WARMD-KERNELS \"sums\" waited 90.0 s for 4 kernels at first launch: load!(sincosd, Val{32}) 84.0 s, sin() 3.0 s, sin() 2.0 s, and 1 more"]
        W.Kernels.record!(Set{String}())
        @test isempty(W.Kernels.slow_launches())
        launch("sums", Base.Fix1(+, 1), Tuple{Float32}; seconds = 2)
        @test endswith(only(W.Kernels.slow_launches()), " at first launch: Fix1() 2.0 s")
    end
end

@testset "the report names a kernel of a module that loaded during the run" begin
    source = """
        @testsetup module LoadedLate
        fill_late!() = nothing
        end
        @testitem "launches" setup = [LoadedLate] begin
            Kernels = Base.loaded_modules[Base.PkgId(Base.UUID("$(Base.PkgId(W).uuid)"), "WarmDaemon")].Kernels
            Kernels.note_use!(typeof(LoadedLate.fill_late!), Tuple{typeof(LoadedLate.fill_late!)}, (;), 2.0)
            @test true
        end
        """
    with_kernels(Returns(true)) do
        _, printed = run_items(source)
        @test occursin("waited 2.0 s for 1 kernel at first launch: fill_late!(fill_late!) 2.0 s", printed)
    end
end

@testset "a stop ends the compiles after the one in progress" begin
    entered, release = Base.Event(), Base.Event()
    """Hold one compile in progress until it receives the release event."""
    compile(::Type, ::Type, ::NamedTuple)::Bool = (notify(entered); wait(release); true)
    with_kernels(compile) do
        list_two()
        ahead = W.Kernels.compile_ahead(["sums", "sines"])
        wait(entered)
        W.Kernels.stop!(ahead)
        notify(release)
        @test W.Kernels.finish!(ahead) == 1
    end
end

@testset "a run compiles its GPU items' kernels beside its shared items and before an `:alone` item" begin
    """Make a GPU-marked item with the requested tags and body."""
    item(name::AbstractString, tags::AbstractString, body::AbstractString)::String =
        "@testitem \"$name\" tags = $tags begin\n    using Random\n    $body\nend\n"
    source = item("launches", "[]", "Kernels = Base.loaded_modules[Base.PkgId(Base.UUID(\"$(Base.PkgId(W).uuid)\"), \"WarmDaemon\")].Kernels\n    Kernels.note_use!(typeof(sum), Tuple{Vector{Float32}}, (;), 2.0)\n    @test true") *
             item("launches alone", "[:alone]", "@test Main.KERNELS_BUILT[] == Main.KERNELS_WANTED[]")
    built, wanted = Ref(0), Ref(0)
    Core.eval(Main, :(const KERNELS_BUILT = $built; const KERNELS_WANTED = $wanted))
    with_kernels((_, _, _) -> (sleep(0.2); built[] += 1; true)) do
        first_run, printed = run_items(source; gpu_packages = ["Random"])
        @test first_run.passed
        @test !occursin("WARMD-KERNELS compiled", printed)
        @test occursin("WARMD-KERNELS \"launches\" waited 2.0 s for 1 kernel at first launch: sum() 2.0 s", printed)
        wanted[] = 1
        second_run, printed = run_items(source; gpu_packages = ["Random"])
        @test second_run.passed
        @test occursin("WARMD-KERNELS compiled 1 GPU kernels ahead of their items", printed)
    end
end

@testset "a suite waits for its compilation task after profiling setup throws" begin
    path = joinpath(mktempdir(), "join_compilation_tests.jl")
    write(path, "@testitem \"sums\" begin\n    using Random\n    @test true\nend\n")
    entered, release, completed = Base.Event(), Base.Event(), Base.Event()
    finished = Threads.Atomic{Bool}(false)
    releaser = @task notify(release)
    """Release the in-flight compile and fail before starting any item."""
    function start_profile()::Union{}
        wait(entered)
        schedule(releaser)
        error("profiling setup failed")
    end
    """Wait for release before returning from the fake compile."""
    function compile(::Type, ::Type, ::NamedTuple)::Bool
        notify(entered)
        wait(release)
        finished[] = true
        notify(completed)
        return true
    end
    with_kernels(compile) do
        list_two()
        @test_throws "profiling setup failed" W.run_suite([path]; setup_files = [path], gpu_packages = ["Random"],
            selection = W.AllItems, chosen = nothing, start_profile)
        @test finished[]
        wait(completed)
        wait(releaser)
    end
end

@testset "skipping an item keeps its listed kernels" begin
    with_kernels(Returns(true)) do
        list_two()
        W.Kernels.finish!(W.Kernels.compile_ahead(["sums"]))
        result, _ = run_items("""
            @testitem "sums" skip = true begin
                @test false
            end
            @testitem "keeps the suite running" begin
                @test true
            end
            """)
        @test result.passed
        @test length(W.Kernels.LISTED["sums"]) == 1
    end
end

@testset "an interrupted suite leaves no launch records for the next job" begin
    with_kernels() do
        path = joinpath(mktempdir(), "interrupted_launch_tests.jl")
        write(path, """
            @testitem "interrupts after launch" begin
                runner = Base.loaded_modules[Base.PkgId(Base.UUID("$(Base.PkgId(W).uuid)"), "WarmDaemon")]
                runner.Kernels.note_use!(typeof(sum), Tuple{Int}, (;), 0.0)
                throw(InterruptException())
            end
            """)
        @test_throws TaskFailedException W.run_suite([path]; setup_files = [path], gpu_packages = String[],
            selection = W.AllItems, chosen = nothing, start_profile = W.no_profile)
        @test isempty(W.Kernels.USES)
        @test isempty(W.Kernels.LISTED)
    end
end

@testset "a script compiles the kernels of its earlier runs ahead, and keeps them when it fails" begin
    built = Ref(0)
    script = "fits/one.jl"
    """Launch a kernel once the earlier one is compiled."""
    function work()::Int
        @test timedwait(() -> built[] == length(get(W.Kernels.LISTED, script, [])), 10) === :ok
        W.Kernels.note_use!(typeof(sum), Tuple{Vector{Float32}}, (;), 0.0)
        return 7
    end
    with_kernels((_, _, _) -> (built[] += 1; true)) do
        result, printed = captured(() -> W.with_kernels_ahead(work, script, ["Random", "NoSuchPackage"]))
        @test (result, printed) == (7, "")
        @test length(W.Kernels.LISTED[script]) == 1
        result, printed = captured(() -> W.with_kernels_ahead(work, script, ["Random", "NoSuchPackage"]))
        @test (result, printed) == (7, "WARMD-KERNELS compiled 1 GPU kernels ahead of the script\n")
        withenv("HQ_JOB_ID" => "1", "HQ_RESOURCE_REQUEST_gpus" => nothing) do
            @test captured(() -> W.with_kernels_ahead(() -> 7, script, String[])) == (7, "")
        end
        @test length(W.Kernels.LISTED[script]) == 1
        @test_throws InterruptException captured() do
            W.with_kernels_ahead(script, String[]) do
                W.Kernels.note_use!(typeof(sin), Tuple{Float32}, (;), 0.0)
                throw(InterruptException())
            end
        end
        @test length(W.Kernels.LISTED[script]) == 2
        @test isempty(W.Kernels.USES)
        for run in 1:W.Kernels.KEPT_RUNS
            built[] = 0
            captured(() -> W.with_kernels_ahead(() -> timedwait(() -> built[] == 2, 10; pollint = 0.001), script, String[]))
            @test length(W.Kernels.LISTED[script]) == (run < W.Kernels.KEPT_RUNS ? 2 : 0)
        end
    end
end
